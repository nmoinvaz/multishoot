//! Planted checks of the complex periodic solve ([`multishoot::series_c::PeriodicLuC`]): omega and kappa complex, the
//! solution a pair of real fields, in every lane type the real solve takes (not `Dc`).
//!
//! The planted system: f* = f_r + i f_i with f_r = a / (1 + b^2) and f_i = c / (1 + e^2) formed in the lane from
//! fields with derivative parts, kappa = kappa_r + i kappa_i likewise, omega = omega_r + i omega_i a lane scalar with
//! derivative parts, and the right-hand side (omega D + kappa) f* formed by the test's own complex product,
//!
//! ```text
//! r_r = (D f_r omega_r - D f_i omega_i) + (kappa_r f_r - kappa_i f_i),
//! r_i = (D f_r omega_i + D f_i omega_r) + (kappa_r f_i + kappa_i f_r),
//! ```
//!
//! whose grouping differs from the solve's. The test and the solve share the lane arithmetic and `DMat::apply`.
use common::field;
use common::probe::{rel_err, Probe};
use multidouble::native::{Dun, Oun, Qun};
use multidouble::od::OD;
use multishoot::lane::{DMat, Dc, Dtn, Du, Fu, Fun, Jet, Lane, OJet, Ou, QJet, Qu, DV, OV, QV};
use multishoot::periodic::{dmat, sin_cos_grid, Parity};
use multishoot::series::{PeriodicLu, Refine};
use multishoot::series_c::{series_lus_c, PeriodicLuC};
use multishoot::{Fl, DD};

mod common;

const B: usize = 2;
const M: usize = 8 * B;

/// the larger of two errors, NaN if either is (`f64::max` returns the other operand)
fn nan_max(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// cos and sin of k theta_j on the grid of the parity
fn sc(parity: Parity, j: usize, k: i64) -> (DD, DD) {
    let (s, c) = sin_cos_grid(parity, M, j, k);
    (c, s)
}

/// a lane scalar of value v whose derivative parts are t (zero for v = t = 0), divided by 3 in the lane, so that its
/// value and parts carry digits past double-double
fn scalar<T: Probe>(v: f64, t: f64) -> T {
    let np = T::parts().len();
    let ts: Vec<Fl<DV, B>> = (0..np)
        .map(|p| Fl::splat(DD::from_f64(t * (1.0 + 0.5 * p as f64))))
        .collect();
    (T::make(&Fl::<DV, B>::splat(DD::from_f64(v)), &ts) / Fl::<T, B>::splat(DD::from_f64(3.0))).0[0]
}

/// the planted problem in the lane T: the solution, omega, kappa and the right-hand side, as pairs
struct Problem<T: Probe> {
    d: DMat<B>,
    fs: [Fl<T, B>; 2],
    omega: [T; 2],
    kappa: [Fl<T, B>; 2],
    rhs: [Fl<T, B>; 2],
}

/// The problem on the grid of the parity; with `imag` false the imaginary parts of the solution, omega, kappa and the
/// right-hand side are zero, and the planted system is the real one's.
fn problem<T: Probe>(parity: Parity, imag: bool) -> Problem<T> {
    let d = dmat::<B>(parity);
    let np = T::parts().len();
    let parts =
        |f: &dyn Fn(usize, usize) -> DD| -> Vec<Fl<DV, B>> { (0..np).map(|p| field::<B>(|j| f(p, j))).collect() };
    let one = Fl::<T, B>::splat(DD::ONE);
    let f1 = T::make(
        &field::<B>(|j| sc(parity, j, 1).1 + sc(parity, j, 3).0.mul_f(0.3) + DD::from_f64(0.1)),
        &parts(&|p, j| sc(parity, j, 1).0.mul_f(0.2) + DD::from_f64(0.1 * (p + 1) as f64)),
    );
    let f2 = T::make(
        &field::<B>(|j| DD::from_f64(0.5) + sc(parity, j, 2).0.mul_f(0.2)),
        &parts(&|p, _| DD::from_f64(0.3 - 0.1 * p as f64)),
    );
    let fr = f1 / (one + f2 * f2);
    let k1 = T::make(
        &field::<B>(|j| DD::from_f64(2.0) + sc(parity, j, 1).0.mul_f(0.5) + sc(parity, j, 2).1.mul_f(0.3)),
        &parts(&|p, j| DD::from_f64(0.4 - 0.1 * p as f64) + sc(parity, j, 1).0.mul_f(0.2)),
    );
    let k2 = T::make(&Fl::splat(DD::ONE), &parts(&|_, _| DD::from_f64(0.2)));
    let kr = k1 + k2 / Fl::<T, B>::splat(DD::from_f64(7.0));
    let or = scalar::<T>(1.3, 0.7);
    let zero = Fl::<T, B>::zero();
    let (fi, ki, oi) = if imag {
        let g1 = T::make(
            &field::<B>(|j| sc(parity, j, 1).0.mul_f(0.6) + sc(parity, j, 2).1.mul_f(0.25) + DD::from_f64(0.15)),
            &parts(&|p, j| DD::from_f64(0.15 + 0.1 * p as f64) + sc(parity, j, 2).0.mul_f(0.1)),
        );
        let g2 = T::make(
            &field::<B>(|j| DD::from_f64(0.4) + sc(parity, j, 3).1.mul_f(0.15)),
            &parts(&|p, _| DD::from_f64(0.25 - 0.05 * p as f64)),
        );
        let ki = T::make(
            &field::<B>(|j| DD::from_f64(0.7) + sc(parity, j, 1).1.mul_f(0.3) + sc(parity, j, 2).0.mul_f(0.2)),
            &parts(&|p, j| DD::from_f64(0.3 - 0.05 * p as f64) + sc(parity, j, 1).1.mul_f(0.1)),
        );
        (
            g1 / (one + g2 * g2),
            ki / Fl::<T, B>::splat(DD::from_f64(3.0)),
            scalar::<T>(0.9, 0.4),
        )
    } else {
        (zero, zero, scalar::<T>(0.0, 0.0))
    };
    let (dr, di) = (d.apply(&fr), d.apply(&fi));
    let rhs = [
        (dr.mul_t(or) - di.mul_t(oi)) + (kr * fr - ki * fi),
        (dr.mul_t(oi) + di.mul_t(or)) + (kr * fi + ki * fr),
    ];
    Problem {
        d,
        fs: [fr, fi],
        omega: [or, oi],
        kappa: [kr, ki],
        rhs,
    }
}

/// the double-double values of a field
fn dd_values<T: Lane>(f: &Fl<T, B>) -> Vec<DD> {
    let v = f.val();
    (0..M).map(|i| v.get(i)).collect()
}

impl<T: Probe> Problem<T> {
    /// the factors at the double-double values
    fn factor(&self) -> PeriodicLuC {
        let (kr, ki) = (dd_values(&self.kappa[0]), dd_values(&self.kappa[1]));
        let om = [self.omega[0].val().lane(0), self.omega[1].val().lane(0)];
        PeriodicLuC::factor(&self.d, om, [&kr, &ki]).unwrap()
    }
}

/// the relative error of every part (value, then the derivative parts) of the solution against the planted one,
/// the larger of the real and the imaginary pair member (a NaN in either is kept)
fn errors<T: Probe>(f: &[Fl<T, B>; 2], fs: &[Fl<T, B>; 2]) -> Vec<f64> {
    (0..=T::parts().len())
        .map(|p| {
            let e = |k: usize| rel_err(&T::get(&f[k], p), &T::get(&fs[k], p));
            nan_max(e(0), e(1))
        })
        .collect()
}

/// The planted solve of one lane type on the grid of the parity; `setup` changes the factors before the solve (a
/// control).
fn planted<T: Probe>(parity: Parity, setup: &dyn Fn(&mut PeriodicLuC)) -> Vec<f64> {
    let p = problem::<T>(parity, true);
    let mut lu = p.factor();
    setup(&mut lu);
    let f = lu.solve(&p.d, p.omega, &p.kappa, &p.rhs);
    errors(&f, &p.fs)
}

/// whether the errors of a lane type's parts are within its precisions' bounds (NaN fails)
fn passes<T: Probe>(e: &[f64]) -> bool {
    e[0] <= T::VAL.bound() && e[1..].iter().all(|&x| x <= T::DER.bound())
}

/// (lane type, passes, errors) of `planted` on every lane type of the list
macro_rules! over_lanes {
    ($parity:expr, $setup:expr; $($t:ty),*) => {
        vec![$({
            let e = planted::<$t>($parity, $setup);
            (<$t as Probe>::NAME, passes::<$t>(&e), e)
        }),*]
    };
}

/// every lane type of the real solve's checks but `Dc`
fn all_lanes(parity: Parity, setup: &dyn Fn(&mut PeriodicLuC)) -> Vec<(&'static str, bool, Vec<f64>)> {
    over_lanes!(parity, setup;
        DV, QV, OV, Du, Qu, Ou, Dun<2>, Qun<2>, Oun<2>, Jet<4>, QJet<4>, OJet<4>, Fu, Fun<2>, Dtn<2>)
}

fn show(label: &str, r: &[(&'static str, bool, Vec<f64>)]) {
    for (name, ok, e) in r {
        let es: Vec<String> = e.iter().map(|x| format!("{x:.1e}")).collect();
        println!(
            "{label} {name:>7}: {} [{}]",
            if *ok { "pass" } else { "FAIL" },
            es.join(", ")
        );
    }
}

fn failed(r: &[(&'static str, bool, Vec<f64>)], name: &str) -> bool {
    !r.iter().find(|x| x.0 == name).unwrap().1
}

/// The planted complex solve on the odd, even and full grids (M = 16) in every lane type but `Dc`: values, tangents
/// (one, two in each precision, f64) and jet coefficients, with omega, kappa and the solution complex. Pass: each
/// part's error of both the real and the imaginary field, relative to the planted part's largest, within its
/// precision's bound (1e-27 double-double, 1e-57 quad-double, 1e-115 octo-double, 1e-11 f64), written before the
/// first run, as for the real solve's planted check; the systems' condition numbers are below 100.
#[test]
fn complex_solve_is_planted_in_every_lane() {
    for parity in [Parity::Odd, Parity::Even, Parity::Full] {
        let r = all_lanes(parity, &|_| {});
        show(&format!("{parity:?}"), &r);
        assert!(r.iter().all(|x| x.1), "{parity:?}: a lane type fails");
    }
}

/// Control of `complex_solve_is_planted_in_every_lane`: without refinement the quad- and octo-double values,
/// tangents and jets must fail (the double-double factors alone give 1e-31).
#[test]
fn complex_solve_control_unrefined_fails() {
    let r = all_lanes(Parity::Odd, &|lu| lu.refine = Refine { qd: 0, od: 0 });
    show("unrefined", &r);
    for name in ["QV", "OV", "Qu", "Ou", "Qun<2>", "Oun<2>", "QJet<4>", "OJet<4>"] {
        assert!(failed(&r, name), "control did not fire on {name}");
    }
}

/// bits of every part of a pair of fields, in octo-double parts
fn bits<T: Probe>(f: &[Fl<T, B>; 2]) -> [Vec<Vec<[f64; 8]>>; 2] {
    let one = |f: &Fl<T, B>| -> Vec<Vec<[f64; 8]>> {
        (0..=T::parts().len())
            .map(|p| T::get(f, p).iter().map(|v: &OD| v.x).collect())
            .collect()
    };
    [one(&f[0]), one(&f[1])]
}

/// (real parts that differ from the real solve's, imaginary entries that are not zero) for one lane type at zero
/// imaginary parts: the real solve `PeriodicLu` on the real parts against the complex one on the pair. `kick` puts
/// 1e-30 into the imaginary part of kappa, the control.
fn real_limit<T: Probe>(parity: Parity, kick: bool) -> (usize, usize) {
    let mut p = problem::<T>(parity, false);
    if kick {
        p.kappa[1] = Fl::<T, B>::splat(DD::from_f64(1e-30));
    }
    let kd = dd_values(&p.kappa[0]);
    let real = PeriodicLu::factor(&p.d, p.omega[0].val().lane(0), &kd).unwrap();
    let fr = real.solve(&p.d, p.omega[0], &p.kappa[0], &p.rhs[0]);
    let fc = p.factor().solve(&p.d, p.omega, &p.kappa, &p.rhs);
    let (a, b) = (bits(&[fr, Fl::zero()]), bits(&fc));
    let bad = a[0]
        .iter()
        .zip(&b[0])
        .flat_map(|(x, y)| x.iter().zip(y))
        .filter(|(x, y)| x != y)
        .count();
    let nonzero = b[1].iter().flatten().flatten().filter(|&&x| x != 0.0).count();
    (bad, nonzero)
}

macro_rules! real_limits {
    ($parity:expr, $kick:expr; $($t:ty),*) => {
        vec![$((<$t as Probe>::NAME, real_limit::<$t>($parity, $kick))),*]
    };
}

fn all_real_limits(parity: Parity, kick: bool) -> Vec<(&'static str, (usize, usize))> {
    real_limits!(parity, kick;
        DV, QV, OV, Du, Qu, Ou, Dun<2>, Qun<2>, Oun<2>, Jet<4>, QJet<4>, OJet<4>, Fu, Fun<2>, Dtn<2>)
}

/// At zero imaginary parts the complex solve reproduces the real `PeriodicLu::solve` bit for bit on the real part, in
/// every lane type, with every entry of the imaginary part and its derivative parts exactly zero (-0 equals +0),
/// since the factors of the 2M x 2M form hold the M x M factors in their diagonal blocks and every product the
/// imaginary parts enter is exactly zero. Pass: both counts zero on the odd, even and full grids. Written before the
/// first run; a lane type that differs is reported and the claim of bit identity is dropped for it.
#[test]
fn complex_solve_at_zero_imaginary_is_the_real_solve() {
    for parity in [Parity::Odd, Parity::Even, Parity::Full] {
        let r = all_real_limits(parity, false);
        for (name, (bad, nz)) in &r {
            println!("{parity:?} {name:>7}: real parts differing {bad}, nonzero imaginary entries {nz}");
        }
        assert!(r.iter().all(|x| x.1 == (0, 0)), "{parity:?}: a lane type differs");
    }
}

/// Control of `complex_solve_at_zero_imaginary_is_the_real_solve`: an imaginary part of kappa of 1e-30 must leave
/// nonzero imaginary entries in every lane type (a check of exact zeros that a perturbation does not break would
/// pass for any solve).
#[test]
fn complex_solve_real_limit_control_fires() {
    let r = all_real_limits(Parity::Odd, true);
    for (name, (bad, nz)) in &r {
        println!("kick {name:>7}: real parts differing {bad}, nonzero imaginary entries {nz}");
    }
    assert!(r.iter().all(|x| x.1 .1 > 0), "control did not fire on a lane type");
}

/// `solve_at` order by order into the jet's coefficients is `solve` bit for bit; `fewer` takes one refinement step
/// fewer in `solve_at`, the control. Returns the number of coefficients that differ.
fn solve_at_differs<T: Probe>(fewer: bool) -> usize {
    let p = problem::<T>(Parity::Odd, true);
    let lu = p.factor();
    let whole = lu.solve(&p.d, p.omega, &p.kappa, &p.rhs);
    let mut lu2 = lu.clone();
    if fewer {
        lu2.refine = Refine {
            qd: lu.refine.qd - 1,
            od: lu.refine.od - 1,
        };
    }
    let mut f = [Fl::<T, B>::zero(); 2];
    for j in 0..T::NJ {
        lu2.solve_at(&p.d, &p.omega, &p.kappa, &p.rhs, &mut f, j);
    }
    let (a, b) = (bits(&whole), bits(&f));
    (0..2)
        .map(|k| {
            a[k].iter()
                .zip(&b[k])
                .flat_map(|(x, y)| x.iter().zip(y))
                .filter(|(x, y)| x != y)
                .count()
        })
        .sum()
}

/// `solve_at` is `solve` bit for bit on the three jet lanes. Pass: no coefficient differs.
#[test]
fn complex_solve_at_is_solve_bitwise() {
    assert_eq!(solve_at_differs::<Jet<4>>(false), 0);
    assert_eq!(solve_at_differs::<QJet<4>>(false), 0);
    assert_eq!(solve_at_differs::<OJet<4>>(false), 0);
}

/// Control of `complex_solve_at_is_solve_bitwise`: one refinement step fewer in `solve_at` must change the
/// quad- and octo-double jets' coefficients.
#[test]
fn complex_solve_at_control_fewer_steps_differs() {
    assert!(solve_at_differs::<QJet<4>>(true) > 0, "control did not fire on QJet");
    assert!(solve_at_differs::<OJet<4>>(true) > 0, "control did not fire on OJet");
}

/// `series_lus_c` gives, at each order, the factors of `PeriodicLuC::factor` at that order's kappa (the solves'
/// bits equal), with and without `par`. `shift` takes the table's kappa one order late, the control.
fn table_differs(par: bool, shift: bool) -> usize {
    let d = dmat::<B>(Parity::Odd);
    let kap = |k: usize| -> [Vec<DD>; 2] {
        [
            (0..M)
                .map(|i| DD::from_f64(2.0 + 0.1 * k as f64 + 0.01 * i as f64))
                .collect(),
            (0..M)
                .map(|i| DD::from_f64(0.3 + 0.05 * k as f64 - 0.002 * i as f64))
                .collect(),
        ]
    };
    let om = [DD::from_f64(1.3), DD::from_f64(0.9)];
    let tab = series_lus_c(&d, om, 3, |k| kap(if shift { k + 1 } else { k }), par).unwrap();
    let rhs: Fl<DV, B> = field::<B>(|j| DD::from_f64(1.0 + 0.1 * j as f64));
    let mut n = 0;
    for (k, t) in tab.iter().enumerate() {
        let kp = kap(k);
        let one = PeriodicLuC::factor(&d, om, [&kp[0], &kp[1]]).unwrap();
        let (kr, ki) = (field::<B>(|j| kp[0][j]), field::<B>(|j| kp[1][j]));
        let (or, oi) = (DV::splat(om[0]), DV::splat(om[1]));
        let a = t.solve::<DV, B>(&d, [or, oi], &[kr, ki], &[rhs, rhs]);
        let b = one.solve::<DV, B>(&d, [or, oi], &[kr, ki], &[rhs, rhs]);
        n += (0..2)
            .map(|c| {
                (0..M)
                    .filter(|&i| (a[c].get(i).hi, a[c].get(i).lo) != (b[c].get(i).hi, b[c].get(i).lo))
                    .count()
            })
            .sum::<usize>();
    }
    n
}

/// The table of factors is the per-order factors, in parallel and in series. Pass: no solve differs.
#[test]
fn complex_table_is_per_order_factors() {
    assert_eq!(table_differs(false, false), 0);
    assert_eq!(table_differs(true, false), 0);
}

/// Control of `complex_table_is_per_order_factors`: a table whose kappa is one order late must differ.
#[test]
fn complex_table_control_shifted_differs() {
    assert!(table_differs(false, true) > 0, "control did not fire");
}

/// `errors` keeps a NaN in either member of the pair. Pass: the error is NaN and `passes` is false when the real or
/// the imaginary member of the solution is NaN.
#[test]
fn complex_errors_keep_nan_in_either_member() {
    let p = problem::<DV>(Parity::Odd, true);
    let nan = Fl::<DV, B>::splat(DD::from_f64(f64::NAN));
    for k in 0..2 {
        let mut f = p.fs;
        f[k] = nan;
        let e = errors(&f, &p.fs);
        assert!(e[0].is_nan() && !passes::<DV>(&e), "member {k}: {e:?}");
    }
    assert!(passes::<DV>(&errors(&p.fs, &p.fs)));
}

/// the solutions of the planted problem in one lane type (its odd grid, kappa_r moved by `shift`) into the hash
fn solution_hash<T: Probe>(h: &mut common::Fnv, shift: f64) {
    let mut p = problem::<T>(Parity::Odd, true);
    p.kappa[0] = p.kappa[0] + Fl::<T, B>::splat(DD::from_f64(shift));
    let f = p.factor().solve(&p.d, p.omega, &p.kappa, &p.rhs);
    f.iter().for_each(|f| common::probe::hash_parts(h, f));
}

/// the hash of the solutions over the lane types
fn solution_hashes(shift: f64) -> u64 {
    let mut h = common::Fnv::new();
    solution_hash::<DV>(&mut h, shift);
    solution_hash::<QV>(&mut h, shift);
    solution_hash::<OV>(&mut h, shift);
    solution_hash::<Du>(&mut h, shift);
    solution_hash::<Qu>(&mut h, shift);
    solution_hash::<Ou>(&mut h, shift);
    solution_hash::<Dun<2>>(&mut h, shift);
    solution_hash::<Qun<2>>(&mut h, shift);
    solution_hash::<Oun<2>>(&mut h, shift);
    solution_hash::<Jet<4>>(&mut h, shift);
    solution_hash::<QJet<4>>(&mut h, shift);
    solution_hash::<OJet<4>>(&mut h, shift);
    solution_hash::<Fu>(&mut h, shift);
    solution_hash::<Fun<2>>(&mut h, shift);
    solution_hash::<Dtn<2>>(&mut h, shift);
    h.0
}

/// the hash of `solution_hashes(0.0)` on every backend
const SOLUTION_REFERENCE: u64 = 0xe19848432e407f93;

/// The complex solutions' bytes (every part of both members in fifteen lane types) do not depend on multidouble's
/// SIMD backend. Pass: the hash equals the reference, which CI checks on SSE2, AVX2, portable and NEON.
#[test]
fn complex_solution_bytes_match_reference() {
    let h = solution_hashes(0.0);
    println!("complex solutions hash {h:#018x}");
    assert_eq!(
        h, SOLUTION_REFERENCE,
        "the complex solutions' bytes differ from the reference"
    );
}

/// The control of `complex_solution_bytes_match_reference`: kappa_r moved by 1e-30 must change the hash.
#[test]
fn complex_solution_bytes_control_differs() {
    assert_ne!(solution_hashes(1e-30), solution_hashes(0.0), "control did not fire");
}

/// A `Dc` lane carries a complex tangent of its own and is refused.
#[test]
#[should_panic(expected = "Dc lane")]
fn dc_lane_panics() {
    let p = problem::<Dc>(Parity::Odd, true);
    let lu = p.factor();
    let _ = lu.solve(&p.d, p.omega, &p.kappa, &p.rhs);
}

/// The controls of the complex solve (feature `mutate`), each against the check it breaks.
#[cfg(feature = "mutate")]
mod controls {
    use super::*;
    use multishoot::control::Control;

    /// the planted solve of one lane type by the factors formed with the control c
    fn controlled<T: Probe>(c: Control) -> Vec<f64> {
        let p = problem::<T>(Parity::Odd, true);
        let (kr, ki) = (dd_values(&p.kappa[0]), dd_values(&p.kappa[1]));
        let om = [p.omega[0].val().lane(0), p.omega[1].val().lane(0)];
        let lu = PeriodicLuC::factor_controlled(&p.d, om, [&kr, &ki], c).unwrap();
        errors(&lu.solve(&p.d, p.omega, &p.kappa, &p.rhs), &p.fs)
    }

    macro_rules! controlled_lanes {
        ($c:expr; $($t:ty),*) => {
            vec![$({
                let e = controlled::<$t>($c);
                (<$t as Probe>::NAME, passes::<$t>(&e), e)
            }),*]
        };
    }

    fn controlled_all(c: Control) -> Vec<(&'static str, bool, Vec<f64>)> {
        controlled_lanes!(c;
            DV, QV, OV, Du, Qu, Ou, Dun<2>, Qun<2>, Oun<2>, Jet<4>, QJet<4>, OJet<4>, Fu, Fun<2>, Dtn<2>)
    }

    /// the 2M x 2M form's off-diagonal blocks with swapped signs (the conjugate system's factors) fail
    /// `complex_solve_is_planted_in_every_lane` on every lane type that reads the factors' solution as its value
    #[test]
    fn block_sign_fails_every_lane() {
        let r = controlled_all(Control::ComplexBlockSign);
        show("block sign", &r);
        for (name, ok, _) in &r {
            assert!(!ok, "control did not fire on {name}");
        }
    }

    /// the factors without the imaginary part of kappa fail it on every lane type
    #[test]
    fn kappa_imag_dropped_fails_every_lane() {
        let r = controlled_all(Control::ComplexKappaImag);
        show("kappa imag dropped", &r);
        for (name, ok, _) in &r {
            assert!(!ok, "control did not fire on {name}");
        }
    }

    /// the sign of omega_i flipped in the residual and the couplings fails every lane type whose solve forms them
    /// (the refined values and tangents, the double-double tangents, the jets, the f64 tangents; not `DV`, whose
    /// solve is the factors alone)
    #[test]
    fn conjugate_omega_fails_the_couplings() {
        let r = all_lanes(Parity::Odd, &|lu| lu.set_control(Control::ComplexConjugate));
        show("conjugate omega", &r);
        for name in [
            "QV", "OV", "Du", "Qu", "Ou", "Dun<2>", "Qun<2>", "Oun<2>", "Jet<4>", "QJet<4>", "OJet<4>", "Fu", "Fun<2>",
            "Dtn<2>",
        ] {
            assert!(failed(&r, name), "control did not fire on {name}");
        }
    }

    /// the derivative of the matrix dropped from the right-hand sides of tangents and jet orders fails the
    /// double-double and f64 tangents and the jets (the refined duals correct it by refinement)
    #[test]
    fn coupling_dropped_fails_the_derivative_parts() {
        let r = all_lanes(Parity::Odd, &|lu| lu.set_control(Control::PeriodicCoupling));
        show("coupling dropped", &r);
        for name in ["Du", "Dun<2>", "Jet<4>", "QJet<4>", "OJet<4>", "Fu", "Fun<2>", "Dtn<2>"] {
            assert!(failed(&r, name), "control did not fire on {name}");
        }
    }
}
