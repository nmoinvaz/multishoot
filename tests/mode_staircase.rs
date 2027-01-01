//! Checks of the mode matrix's elimination (`ModeMatrix::logdet`, `solve`, `times`) and of `ModeInterpolant`, on random
//! matrices of a shooting layout's shape and on matrices that are polynomials of the rate.
//!
//! Pass criteria, written before the first run:
//!
//! - `full_lu`: matrices whose rows reach two neighbouring blocks of 7, in 6 and in 12 blocks, real and complex: ln|det|
//!   and arg det within 1e-12 of multidouble's LU of the whole matrix, which the elimination inside the staircase does
//!   not share.
//! - `whole`: a matrix without a staircase gives the bits of multidouble's LU.
//! - `solves`: M times the solution of M x = v is v within 1e-27 of the largest row sum of |M| |x|, for two columns.
//! - `threads`: the same bits with and without `par` on 3 blocks of 140, where the updates do run in parallel, and ln|det|
//!   as in `full_lu`.
//! - `polynomial`: a matrix quadratic in the rate is its interpolant through 3 rates at complex rates, in and beside the
//!   span, within 1e-29 of its largest entry.
//! - `refusals`: a singular matrix, one that holds a NaN, a wrong shape and an empty span are errors.
//! - `bits`: ln|det| and arg det of a complex matrix of 12 blocks have the bits recorded on aarch64, on every backend.
//!
//! Controls: an entry changed by 1e-6 of itself misses `full_lu` and `solves`, 2 rates in place of 3 miss
//! `polynomial`, and a column left out of the parallel updates (feature `mutate`) misses `threads`.
use multishoot::mode::{ModeInterpolant, ModeMatrix};
use multishoot::multidouble::linalg::clu_logdet;
use multishoot::DD;

fn random(seed: &mut u64) -> DD {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let x = (*seed >> 11) as f64 / (1u64 << 52) as f64 - 1.0;
    DD::from_f64(x) + DD::from_f64(1e-17 * x * x)
}

/// random entries where the blocks of q rows and columns fit a multiple-shooting layout, or everywhere
fn matrix_of(q: usize, blocks: usize, real: bool, whole: bool, mut seed: u64) -> ModeMatrix {
    let n = q * blocks;
    let ld = n.next_multiple_of(8);
    let zeros = || vec![vec![0.0; ld * n]; 2];
    let mut m = ModeMatrix {
        n,
        ld,
        re: zeros(),
        im: zeros(),
    };
    for j in 0..n {
        let rows = if whole {
            0..n
        } else {
            (j / q).saturating_sub(1) * q..((j / q + 1) * q).min(n)
        };
        for i in rows {
            let at = j * ld + i;
            let x = random(&mut seed);
            (m.re[0][at], m.re[1][at]) = (x.hi, x.lo);
            if !real {
                let y = random(&mut seed);
                (m.im[0][at], m.im[1][at]) = (y.hi, y.lo);
            }
        }
    }
    m
}

fn matrix(blocks: usize, real: bool, whole: bool, seed: u64) -> ModeMatrix {
    matrix_of(7, blocks, real, whole, seed)
}

fn whole_lu(m: &ModeMatrix) -> (f64, f64) {
    let c = m.clone();
    let [a, b]: [Vec<f64>; 2] = c.re.try_into().unwrap();
    let [x, y]: [Vec<f64>; 2] = c.im.try_into().unwrap();
    let r = clu_logdet(m.n, m.ld, a, b, x, y, false).unwrap();
    (r.0, r.1)
}

fn apart(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0).abs().max(((a.1 - b.1) / 2.0).sin().abs())
}

fn cases() -> Vec<ModeMatrix> {
    [(6, true), (6, false), (12, true), (12, false)]
        .map(|(b, real)| matrix(b, real, false, 3))
        .to_vec()
}

#[test]
fn full_lu() {
    for m in cases() {
        let want = whole_lu(&m);
        let mut other = m.clone();
        let at = 2 * m.ld + 1;
        other.re[0][at] *= 1.0 + 1e-6;
        let (e, control) = (
            apart(m.clone().logdet(false).unwrap(), want),
            apart(other.logdet(false).unwrap(), want),
        );
        println!("{} unknowns: off by {e:.1e}, an entry changed {control:.1e}", m.n);
        assert!(e <= 1e-12 && control > 1e-12);
    }
}

#[test]
fn whole() {
    let m = matrix(5, false, true, 9);
    assert_eq!(m.clone().logdet(false).unwrap(), whole_lu(&m));
}

#[test]
fn solves() {
    let mut seed = 5;
    for m in cases() {
        let v: Vec<Vec<(DD, DD)>> = (0..2)
            .map(|_| (0..m.n).map(|_| (random(&mut seed), random(&mut seed))).collect())
            .collect();
        let miss = |x: &[(DD, DD)], m: &ModeMatrix, v: &[(DD, DD)]| {
            let (r, size) = m.times(x);
            let d = r
                .iter()
                .zip(v)
                .map(|(a, b)| (a.0 - b.0).hi.abs().max((a.1 - b.1).hi.abs()));
            d.fold(0.0, f64::max) / size
        };
        let x = m.clone().solve(&v, false).unwrap();
        let mut other = m.clone();
        other.re[0][2 * m.ld + 1] *= 1.0 + 1e-6;
        let (e, control) = (
            miss(&x[0], &m, &v[0]).max(miss(&x[1], &m, &v[1])),
            miss(&x[0], &other, &v[0]),
        );
        println!("{} unknowns: residual {e:.1e}, an entry changed {control:.1e}", m.n);
        assert!(e <= 1e-27 && control > 1e-27);
    }
}

/// three wide blocks, so that a step's window passes the 200 columns from which the updates run in parallel
fn wide(real: bool) -> ModeMatrix {
    matrix_of(140, 3, real, false, 11)
}

#[test]
fn threads() {
    for real in [true, false] {
        let m = wide(real);
        let v = vec![vec![(DD::ONE, DD::ZERO); m.n]];
        let one = m.clone().logdet(false).unwrap();
        assert!(apart(one, whole_lu(&m)) <= 1e-12);
        assert_eq!(m.clone().logdet(true).unwrap(), one);
        assert_eq!(m.clone().solve(&v, true).unwrap(), m.solve(&v, false).unwrap());
    }
}

#[cfg(feature = "mutate")]
#[test]
fn control_threads() {
    let m = wide(false);
    let one = m.clone().logdet(false).unwrap();
    assert_eq!(
        m.clone().logdet_skipping(false).unwrap(),
        one,
        "the error is in the parallel updates alone"
    );
    assert_ne!(m.logdet_skipping(true).unwrap(), one);
}

/// the largest difference of a quadratic matrix from its interpolant through `points` rates, over its largest entry
fn polynomial_error(points: usize) -> f64 {
    let c: Vec<ModeMatrix> = (1..4).map(|s| matrix(5, true, false, s)).collect();
    let (n, ld) = (c[0].n, c[0].ld);
    let value = |k: usize, at: usize| DD {
        hi: c[k].re[0][at],
        lo: c[k].re[1][at],
    };
    let real = |x: DD| {
        let v: Vec<DD> = (0..ld * n)
            .map(|at| value(0, at) + x * (value(1, at) + x * value(2, at)))
            .collect();
        Ok((
            vec![v.iter().map(|v| v.hi).collect(), v.iter().map(|v| v.lo).collect()],
            ld,
        ))
    };
    let p = ModeInterpolant::new(n, points, (0.2, 0.8), real).unwrap();
    assert_eq!(p.span(), (0.2, 0.8));
    let (mut worst, mut largest) = (0.0f64, 0.0f64);
    for (x, y) in [(0.5, 0.0), (0.3, 0.5), (1.0, -0.25)] {
        let (x, y) = (DD::from_f64(x), DD::from_f64(y));
        let m = p.at((x, y), false);
        assert_eq!(m.re, p.at((x, y), true).re);
        for j in 0..n {
            for i in 0..n {
                let (a, b, d) = (value(0, j * ld + i), value(1, j * ld + i), value(2, j * ld + i));
                let (re, im) = (a + x * b + (x * x - y * y) * d, y * b + (x * y).mul_pwr2(2.0) * d);
                let got = m.at(i, j);
                worst = worst.max((got.0 - re).hi.abs()).max((got.1 - im).hi.abs());
                largest = largest.max(re.hi.abs());
            }
        }
    }
    worst / largest
}

#[test]
fn polynomial() {
    let (e, control) = (polynomial_error(3), polynomial_error(2));
    println!("3 rates: {e:.1e}; 2 rates: {control:.1e}");
    assert!(e <= 1e-29 && control > 1e-29);
}

#[test]
fn refusals() {
    let m = matrix(6, false, false, 3);
    let mut empty = m.clone();
    for p in empty.re.iter_mut().chain(&mut empty.im) {
        p[9 * m.ld..10 * m.ld].fill(0.0);
    }
    assert!(empty.logdet(false).unwrap_err().contains("pivot"));
    let mut nan = m.clone();
    nan.re[0][9 * m.ld + 9] = f64::NAN;
    assert!(nan.logdet(false).is_err());
    let mut short = m.clone();
    short.im.pop();
    assert!(short.logdet(false).is_err());
    assert!(m.clone().solve(&[vec![(DD::ONE, DD::ZERO); 3]], false).is_err());
    let half = |_: DD| Ok((vec![m.re[0].clone(), Vec::new()], m.ld));
    assert!(ModeInterpolant::new(m.n, 1, (0.0, 1.0), half).is_err());
    let of = |_: DD| Ok((m.re.clone(), m.ld));
    assert!(
        ModeInterpolant::new(m.n, 3, (1.0, 1.0), of).is_err() && ModeInterpolant::new(m.n, 0, (0.0, 1.0), of).is_err()
    );
}

#[test]
fn bits() {
    let (ln, arg) = matrix(12, false, false, 3).logdet(false).unwrap();
    println!("bits {:#018x} {:#018x}", ln.to_bits(), arg.to_bits());
    assert_eq!((ln.to_bits(), arg.to_bits()), (0x4039596c1ff24d98, 0x3fe6328789d06000));
}
