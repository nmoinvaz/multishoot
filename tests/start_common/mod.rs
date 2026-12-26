//! Shared by `sign_rule.rs` and `start_plane.rs`: the lanes, the integer matrices and the planted families of the
//! sign iteration.
#![allow(dead_code)]
pub mod refs;
use multishoot::multidouble::dd::DD;
use multishoot::multidouble::qd::QD;
use multishoot::plane::{Complex, Real};

/// the lane's parts (every part of every component), and a lane value from (re, im) and from a decimal string
pub trait Lane: Real {
    const NAME: &'static str;
    const CPLX: bool;
    fn parts(self) -> Vec<f64>;
    fn from_ri(re: f64, im: f64) -> Self;
    fn parse_ri(re: &str, im: &str) -> Self;
}

impl Lane for f64 {
    const NAME: &'static str = "f64";
    const CPLX: bool = false;
    fn parts(self) -> Vec<f64> {
        vec![self]
    }
    fn from_ri(re: f64, im: f64) -> f64 {
        assert!(im == 0.0, "a real lane needs im = 0");
        re
    }
    fn parse_ri(re: &str, im: &str) -> f64 {
        assert!(im == "0");
        re.parse().unwrap()
    }
}

impl Lane for DD {
    const NAME: &'static str = "dd";
    const CPLX: bool = false;
    fn parts(self) -> Vec<f64> {
        vec![self.hi, self.lo]
    }
    fn from_ri(re: f64, im: f64) -> DD {
        assert!(im == 0.0, "a real lane needs im = 0");
        DD::from_f64(re)
    }
    fn parse_ri(re: &str, im: &str) -> DD {
        assert!(im == "0");
        QD::parse(re).unwrap().to_dd()
    }
}

impl Lane for QD {
    const NAME: &'static str = "qd";
    const CPLX: bool = false;
    fn parts(self) -> Vec<f64> {
        self.x.to_vec()
    }
    fn from_ri(re: f64, im: f64) -> QD {
        assert!(im == 0.0, "a real lane needs im = 0");
        QD::from_f64(re)
    }
    fn parse_ri(re: &str, im: &str) -> QD {
        assert!(im == "0");
        QD::parse(re).unwrap()
    }
}

impl<R: Lane> Lane for Complex<R> {
    const NAME: &'static str = R::NAME;
    const CPLX: bool = true;
    fn parts(self) -> Vec<f64> {
        let mut v = self.re.parts();
        v.extend(self.im.parts());
        v
    }
    fn from_ri(re: f64, im: f64) -> Self {
        Complex::new(R::from_ri(re, 0.0), R::from_ri(im, 0.0))
    }
    fn parse_ri(re: &str, im: &str) -> Self {
        Complex::new(R::parse_ri(re, "0"), R::parse_ri(im, "0"))
    }
}

pub const N: usize = 4;
/// P = L U, unimodular (as `tests/plane.rs`), and its inverse
pub const P: [[f64; N]; N] = [[1., 1., 0., 1.], [1., 2., 1., 1.], [0., 1., 2., 1.], [1., 1., 1., 3.]];
pub const PINV: [[f64; N]; N] = [
    [7., -4., 3., -2.],
    [-4., 3., -2., 1.],
    [3., -2., 2., -1.],
    [-2., 1., -1., 1.],
];

/// FNV-1a over the bits of every part of the values
pub fn digest<T: Lane>(xs: &[T]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for x in xs {
        for p in x.parts() {
            for b in p.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
    }
    h
}

/// A of the family at the dyadic real part `d` (scaled by the power of two `scale`), column-major, formed in the lane
/// from V B V^-1 (exact: every product and sum is of small dyadic numbers), and the exact projector onto the
/// eigenvalues with Re < 0, P[:, :2] PINV[:2, :], as the lane's integers. `cplx`: B = diag(-d + 3i, -2d - 5i, d + 7i,
/// 2d - 11i); otherwise B = blockdiag([[-d, 1], [-1, -d]], [[d, 2], [-2, d]]).
pub fn family<T: Lane>(cplx: bool, d: f64, scale: f64) -> (Vec<T>, Vec<T>) {
    let mut b = [[(0.0f64, 0.0f64); N]; N];
    if cplx {
        b[0][0] = (-d, 3.0);
        b[1][1] = (-2.0 * d, -5.0);
        b[2][2] = (d, 7.0);
        b[3][3] = (2.0 * d, -11.0);
    } else {
        b[0][0] = (-d, 0.0);
        b[0][1] = (1.0, 0.0);
        b[1][0] = (-1.0, 0.0);
        b[1][1] = (-d, 0.0);
        b[2][2] = (d, 0.0);
        b[2][3] = (2.0, 0.0);
        b[3][2] = (-2.0, 0.0);
        b[3][3] = (d, 0.0);
    }
    let mut a = vec![T::zero(); N * N];
    let mut pe = vec![T::zero(); N * N];
    for j in 0..N {
        for i in 0..N {
            let mut s = T::zero();
            for k in 0..N {
                for l in 0..N {
                    if b[k][l] != (0.0, 0.0) {
                        let w = T::from_f64(P[i][k] * PINV[l][j]);
                        s = s + w * T::from_ri(b[k][l].0, b[k][l].1);
                    }
                }
            }
            a[j * N + i] = s * T::from_f64(scale);
            let mut e = 0.0;
            for k in 0..2 {
                e += P[i][k] * PINV[k][j];
            }
            pe[j * N + i] = T::from_f64(e);
        }
    }
    (a, pe)
}

/// ||x||_F as f64 (the entries' moduli)
pub fn fro<T: Lane>(x: &[T]) -> f64 {
    x.iter().map(|v| v.mag() * v.mag()).sum::<f64>().sqrt()
}

pub fn matmul<T: Lane>(a: &[T], b: &[T], n: usize) -> Vec<T> {
    let mut o = vec![T::zero(); n * n];
    for j in 0..n {
        for i in 0..n {
            let mut s = T::zero();
            for k in 0..n {
                s = s + a[k * n + i] * b[j * n + k];
            }
            o[j * n + i] = s;
        }
    }
    o
}

/// the matrices of the sign iteration's planted case: (d, scale) of each
pub const GRID: [(f64, f64); 7] = [
    (0.25, 1.0),
    (0.0625, 1.0),
    (0.015625, 1.0),
    (0.00390625, 1.0),
    (0.0009765625, 1.0),
    (0.015625, 1024.0),
    (0.015625, 0.0009765625),
];
