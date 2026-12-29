//! The periodic solves of a series at a singular end (`series::PeriodicLu`) on planted systems in every lane type, with
//! the derivative's remainders (`DMatC`), a caller's own refinement residual and one formed by a team's threads
//! (`OnTeam`), the f64 lanes by the double-double
//! factors (`f64_dd`), and a series at a regular singular point with coefficients periodic in theta against its closed
//! form, alone and as the left end of a boundary-value problem solved by Newton's method.
mod common;

use common::field;
use common::probe::{rel_err, Probe};
use multidouble::field::FieldSolve;
use multidouble::native::{Dun, Oun, Qun, F8};
use multidouble::od::OD;
use multishoot::lane::{BaseLane, DMat, Dc, Dtn, Du, Fu, Fun, Jet, Lane, OJet, Ou, QJet, Qu, DV, OV, QV};
use multishoot::periodic::{dmat, dmat_c, sin_cos_grid, DMatC, Parity};
use multishoot::series::{Derivative, LaneDerivative, OnTeam, PeriodicLu, Refine};
use multishoot::team::Team;
use multishoot::{Fl, Rate, DD};
use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};

const B: usize = 2;
const M: usize = 8 * B;

/// cos and sin of k theta_j on the grid of the parity
fn sc(parity: Parity, j: usize, k: i64) -> (DD, DD) {
    let (s, c) = sin_cos_grid(parity, M, j, k);
    (c, s)
}

/// a lane scalar of value v whose derivative parts are t, divided by 3 in the lane, so that its value and parts carry
/// digits past double-double
fn scalar<T: Probe>(v: f64, t: f64) -> T {
    let np = T::parts().len();
    let ts: Vec<Fl<DV, B>> = (0..np)
        .map(|p| Fl::splat(DD::from_f64(t * (1.0 + 0.5 * p as f64))))
        .collect();
    (T::make(&Fl::<DV, B>::splat(DD::from_f64(v)), &ts) / Fl::<T, B>::splat(DD::from_f64(3.0))).0[0]
}

/// The planted system of one lane type on the grid of the parity: f* = f1 / (1 + f2^2) and kappa = kappa_1 + kappa_2 /
/// 7 formed in the lane from fields with derivative parts, omega a scalar, the right-hand side L f* = omega D f* +
/// kappa f* in the lane with the t-derivative shifted by the rate, then f from the factors of L at the double-double
/// values and the rate. `setup` changes the factors before the solve (a control). Returns the relative error of
/// every part of f (value, then the derivative parts).
fn planted_solve<T: Probe>(parity: Parity, rate: Rate, setup: &dyn Fn(&mut PeriodicLu)) -> Vec<f64> {
    let d = dmat::<B>(parity);
    planted_solve_by::<T>(parity, rate, setup, &d, &d, &d, PeriodicLu::factor_rate)
}

/// `planted_solve` by f64 factors (`PeriodicLu::factor_f64`)
fn planted_solve_f64<T: Probe>(parity: Parity, rate: Rate, setup: &dyn Fn(&mut PeriodicLu)) -> Vec<f64> {
    let d = dmat::<B>(parity);
    planted_solve_by::<T>(parity, rate, setup, &d, &d, &d, PeriodicLu::factor_f64)
}

/// the factorization of omega D + diag kappa at a rate
type Factorize = fn(&DMat<B>, DD, &[DD], Rate) -> Result<PeriodicLu, String>;

/// `planted_solve` on the system whose derivative is `truth` (the right-hand side L f*), by the factors `how` makes of
/// `factor` and the solve's derivative `solver`
fn planted_solve_by<T: Probe>(
    parity: Parity,
    rate: Rate,
    setup: &dyn Fn(&mut PeriodicLu),
    truth: &impl Derivative<B>,
    factor: &DMat<B>,
    solver: &impl Derivative<B>,
    how: Factorize,
) -> Vec<f64> {
    let np = T::parts().len();
    let parts =
        |f: &dyn Fn(usize, usize) -> DD| -> Vec<Fl<DV, B>> { (0..np).map(|p| field::<B>(|j| f(p, j))).collect() };
    let f1 = T::make(
        &field::<B>(|j| sc(parity, j, 1).1 + sc(parity, j, 3).0.mul_f(0.3) + DD::from_f64(0.1)),
        &parts(&|p, j| sc(parity, j, 1).0.mul_f(0.2) + DD::from_f64(0.1 * (p + 1) as f64)),
    );
    let f2 = T::make(
        &field::<B>(|j| DD::from_f64(0.5) + sc(parity, j, 2).0.mul_f(0.2)),
        &parts(&|p, _| DD::from_f64(0.3 - 0.1 * p as f64)),
    );
    let one = Fl::<T, B>::splat(DD::ONE);
    let fs = f1 / (one + f2 * f2);
    let k1 = T::make(
        &field::<B>(|j| DD::from_f64(2.0) + sc(parity, j, 1).0.mul_f(0.5) + sc(parity, j, 2).1.mul_f(0.3)),
        &parts(&|p, j| DD::from_f64(0.4 - 0.1 * p as f64) + sc(parity, j, 1).0.mul_f(0.2)),
    );
    let k2 = T::make(&Fl::splat(DD::ONE), &parts(&|_, _| DD::from_f64(0.2)));
    let kappa = k1 + k2 / Fl::<T, B>::splat(DD::from_f64(7.0));
    let omega = scalar::<T>(1.3, 0.7);
    let rhs = rate.shift(&fs, truth.apply(&fs).mul_t(omega)) + kappa * fs;
    let kv = kappa.val();
    let kd: Vec<DD> = (0..M).map(|i| kv.get(i)).collect();
    let mut lu = how(factor, omega.val().lane(0), &kd, rate).unwrap();
    setup(&mut lu);
    let f = lu.solve(solver, omega, &kappa, &rhs);
    (0..=np).map(|p| rel_err(&T::get(&f, p), &T::get(&fs, p))).collect()
}

/// whether the errors of a lane type's parts are within its precisions' bounds (NaN fails)
fn passes<T: Probe>(e: &[f64]) -> bool {
    e[0] <= T::VAL.bound() && e[1..].iter().all(|&x| x <= T::DER.bound())
}

/// (lane type, passes, errors) of `planted_solve`, or of the solve named first, on every lane type of the list
macro_rules! over_lanes {
    ($parity:expr, $rate:expr, $setup:expr; $($t:ty),*) => {
        over_lanes!(planted_solve => $parity, $rate, $setup; $($t),*)
    };
    ($solve:ident => $parity:expr, $rate:expr, $setup:expr; $($t:ty),*) => {
        vec![$({
            let e = $solve::<$t>($parity, $rate, $setup);
            (<$t as Probe>::NAME, passes::<$t>(&e), e)
        }),*]
    };
}

/// (lane type, passes, errors) of `planted_solve_by` on every lane type of the list
macro_rules! over_lanes_by {
    ($parity:expr, $truth:expr, $factor:expr, $solver:expr; $($t:ty),*) => {
        vec![$({
            let e = planted_solve_by::<$t>($parity, Rate::ZERO, &|_| {}, $truth, $factor, $solver, PeriodicLu::factor_rate);
            (<$t as Probe>::NAME, passes::<$t>(&e), e)
        }),*]
    };
}

/// every lane type the engine evaluates at rate zero
fn all_lanes(parity: Parity, setup: &dyn Fn(&mut PeriodicLu)) -> Vec<(&'static str, bool, Vec<f64>)> {
    over_lanes!(parity, Rate::ZERO, setup;
        DV, QV, OV, Du, Qu, Ou, Dun<2>, Qun<2>, Oun<2>, Dc, Jet<4>, QJet<4>, OJet<4>, Fu, Fun<2>, Dtn<2>)
}

/// `all_lanes` on the system of the derivative `truth`, by the factors of `factor` and the solve's derivative `solver`
fn all_lanes_by(
    parity: Parity,
    truth: &impl Derivative<B>,
    factor: &DMat<B>,
    solver: &impl Derivative<B>,
) -> Vec<(&'static str, bool, Vec<f64>)> {
    over_lanes_by!(parity, truth, factor, solver;
        DV, QV, OV, Du, Qu, Ou, Dun<2>, Qun<2>, Oun<2>, Dc, Jet<4>, QJet<4>, OJet<4>, Fu, Fun<2>, Dtn<2>)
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

/// The planted periodic solve on the odd, even and full grids (M = 16) in every lane type at rate zero: values,
/// tangents (one, two in each precision, f64, complex) and jet coefficients. Pass: each part's error, relative to
/// the planted part's largest, within its precision's bound (1e-27 double-double, 1e-57 quad-double, 1e-115
/// octo-double, 1e-11 f64), written before the first run; the systems' condition numbers are below 100.
#[test]
fn periodic_solve_is_planted_in_every_lane() {
    for parity in [Parity::Odd, Parity::Even, Parity::Full] {
        let r = all_lanes(parity, &|_| {});
        show(&format!("{parity:?}"), &r);
        assert!(r.iter().all(|x| x.1), "{parity:?}: a lane type fails");
    }
}

/// The control of `periodic_solve_is_planted_in_every_lane`: without refinement the quad- and octo-double values
/// and tangents and the quad- and octo-double jets must fail (the double-double factors alone give 1e-31).
#[test]
fn periodic_solve_control_unrefined_fails() {
    let r = all_lanes(Parity::Odd, &|lu| lu.refine = Refine { qd: 0, od: 0 });
    show("unrefined", &r);
    for name in ["QV", "OV", "Qu", "Ou", "Qun<2>", "Oun<2>", "QJet<4>", "OJet<4>"] {
        assert!(
            !r.iter().find(|x| x.0 == name).unwrap().1,
            "control did not fire on {name}"
        );
    }
}

/// the planted systems by f64 factors in every lane type at rate zero and at the rates its tangents carry
fn f64_factors(parity: Parity, setup: &dyn Fn(&mut PeriodicLu)) -> Vec<(&'static str, bool, Vec<f64>)> {
    let real = Rate::new(DD::from_f64(0.37), DD::ZERO);
    let complex = Rate::new(DD::from_f64(0.37), DD::from_f64(0.81));
    let mut r = over_lanes!(planted_solve_f64 => parity, Rate::ZERO, setup;
        DV, QV, OV, Du, Qu, Ou, Dun<2>, Qun<2>, Oun<2>, Dc, Jet<4>, QJet<4>, OJet<4>, Fu, Fun<2>, Dtn<2>);
    r.extend(over_lanes!(planted_solve_f64 => parity, real, setup; Du, Qu, Ou, Qun<2>, Oun<2>, Dc));
    r.extend(over_lanes!(planted_solve_f64 => parity, complex, setup; Dc, Qun<2>, Oun<2>));
    r
}

/// The planted solves by f64 factors (`PeriodicLu::factor_f64`) on the odd, even and full grids in every lane type,
/// at rate zero, a real rate and a complex one. Pass: as `periodic_solve_is_planted_in_every_lane`, written before the
/// first run.
#[test]
fn f64_factors_reach_every_lanes_precision() {
    for parity in [Parity::Odd, Parity::Even, Parity::Full] {
        let r = f64_factors(parity, &|_| {});
        show(&format!("f64 factors {parity:?}"), &r);
        assert!(r.iter().all(|x| x.1), "{parity:?}: a lane type fails");
    }
}

/// The control of `f64_factors_reach_every_lanes_precision`: with no step in double-double and the fewest in quad- and
/// octo-double (two for values and jets, four with tangents) every lane type must fail but the f64 ones, and `Qu` and
/// `Qun<2>`, which four steps bring to quad-double.
#[test]
fn f64_factors_control_unrefined_fails() {
    let r = f64_factors(Parity::Odd, &|lu| {
        lu.f64_steps = 0;
        lu.refine = Refine { qd: 0, od: 0 };
    });
    show("f64 factors unrefined", &r);
    for (name, ok, _) in &r {
        let enough = matches!(*name, "Fu" | "Fun<2>" | "Qu" | "Qun<2>");
        assert_eq!(*ok, enough, "control did not fire on {name}");
    }
}

/// The planted solve of the systems whose derivative carries its entries' remainders (`dmat_c`, hi + lo + c on the
/// quad- and octo-double lanes), by the factors of its double-double matrix and the `DMatC` as the solve's derivative,
/// on the odd, even and full grids in every lane type at rate zero. Pass: as `periodic_solve_is_planted_in_every_lane`.
#[test]
fn periodic_solve_with_remainders_is_planted() {
    for parity in [Parity::Odd, Parity::Even, Parity::Full] {
        let dc = dmat_c::<B>(parity);
        let r = all_lanes_by(parity, &dc, &dc.d, &dc);
        show(&format!("remainders {parity:?}"), &r);
        assert!(r.iter().all(|x| x.1), "{parity:?}: a lane type fails");
    }
}

/// The control of `periodic_solve_with_remainders_is_planted`: the same systems solved with the double-double matrix
/// as the derivative (the remainders dropped from the solve, kept in the system) must fail on the quad- and
/// octo-double lanes, whose refinement converges to the other matrix's solution, about 2^-106 away.
#[test]
fn periodic_solve_control_remainders_dropped_fails() {
    let dc = dmat_c::<B>(Parity::Odd);
    let r = all_lanes_by(Parity::Odd, &dc, &dc.d, &dc.d);
    show("remainders dropped", &r);
    for name in ["QV", "OV", "Qu", "Ou", "Qun<2>", "Oun<2>", "QJet<4>", "OJet<4>"] {
        assert!(
            !r.iter().find(|x| x.0 == name).unwrap().1,
            "control did not fire on {name}"
        );
    }
}

/// A derivative with the remainders whose refinement residual is formed one lane vector at a time
/// (`DMat::apply_lane`), as a caller that spreads the B lane vectors over threads forms it; at rate zero. `Off` adds
/// 2^-200 of the right-hand side to it, the control.
struct ByLane<'a> {
    dc: &'a DMatC<B>,
    off: bool,
}

impl Derivative<B> for ByLane<'_> {
    fn apply<T: Lane>(&self, f: &Fl<T, B>) -> Fl<T, B> {
        self.dc.apply(f)
    }

    fn residual<T: Lane>(&self, rhs: &Fl<T, B>, kappa: &Fl<T, B>, omega: T, f: &Fl<T, B>, rate: Rate) -> Fl<T, B> {
        assert!(rate.is_zero(), "ByLane: rate zero only");
        let r = Fl::<T, B>(std::array::from_fn(|b| {
            let df = if DMatC::<B>::wide::<T>() {
                self.dc.d.apply_lane(b, f) + self.dc.c.apply_lane(b, f)
            } else {
                self.dc.d.apply_lane(b, f)
            };
            rhs.0[b] - (df * omega + kappa.0[b] * f.0[b])
        }));
        if self.off {
            r + rhs.muls(DD::from_f64(2f64.powi(-200)))
        } else {
            r
        }
    }
}

/// the parts of f that differ in any bit between the solve with the `DMatC` and with `ByLane` on the planted system
/// of `planted_solve`, at rate zero, and the parts compared
fn by_lane_differs<T: Probe>(off: bool) -> (usize, usize) {
    let parity = Parity::Odd;
    let dc = dmat_c::<B>(parity);
    let np = T::parts().len();
    let ts: Vec<Fl<DV, B>> = (0..np)
        .map(|p| field::<B>(|j| sc(parity, j, 1).0.mul_f(0.1 * (p + 1) as f64)))
        .collect();
    let rhs =
        T::make(&field::<B>(|j| sc(parity, j, 1).1 + DD::from_f64(0.2)), &ts) / Fl::<T, B>::splat(DD::from_f64(3.0));
    let kappa = T::make(&field::<B>(|j| DD::from_f64(2.0) + sc(parity, j, 2).0.mul_f(0.3)), &ts)
        / Fl::<T, B>::splat(DD::from_f64(7.0));
    let omega = scalar::<T>(1.3, 0.7);
    let kv = kappa.val();
    let kd: Vec<DD> = (0..M).map(|i| kv.get(i)).collect();
    let lu = PeriodicLu::factor(&dc.d, omega.val().lane(0), &kd).unwrap();
    let whole = lu.solve(&dc, omega, &kappa, &rhs);
    let by = lu.solve(&ByLane { dc: &dc, off }, omega, &kappa, &rhs);
    let mut differ = 0;
    for p in 0..=np {
        let (a, b) = (T::get(&whole, p), T::get(&by, p));
        differ += a.iter().zip(&b).filter(|(x, y)| !same_od(x, y)).count();
    }
    (differ, (np + 1) * M)
}

/// whether two octo-doubles have the same bits in every part (a zero's sign included)
fn same_od(a: &OD, b: &OD) -> bool {
    a.x.iter().zip(&b.x).all(|(p, q)| p.to_bits() == q.to_bits())
}

/// A caller's refinement residual formed by lane vector gives the solve of the whole-field residual bit for bit on
/// the refined lanes (QV, OV, Qu, Ou, Qun<2>, Oun<2>). Pass: no part differs in any bit.
#[test]
fn residual_by_lane_vector_is_bitwise() {
    let r = [
        by_lane_differs::<QV>(false),
        by_lane_differs::<OV>(false),
        by_lane_differs::<Qu>(false),
        by_lane_differs::<Ou>(false),
        by_lane_differs::<Qun<2>>(false),
        by_lane_differs::<Oun<2>>(false),
    ];
    println!("parts that differ (QV, OV, Qu, Ou, Qun<2>, Oun<2>): {r:?}");
    assert!(r.iter().all(|x| x.0 == 0), "{r:?}");
}

/// The control of `residual_by_lane_vector_is_bitwise`: the caller's residual off by 2^-200 of the right-hand side
/// must change the octo-double solves, so the solve reads the caller's residual.
#[test]
fn residual_by_lane_vector_control_off_differs() {
    let r = [by_lane_differs::<OV>(true), by_lane_differs::<Ou>(true)];
    println!("control, residual off: parts that differ (OV, Ou): {r:?}");
    assert!(r.iter().all(|x| x.0 > 0), "control did not fire: {r:?}");
}

/// A `DMatC` whose lane vectors are formed apart, with two hooks: `off` adds 2^-200 of f to each (the control of the
/// bits), and with `pair` each waits up to 2 s for another one to be under way
struct Watched<'a> {
    dc: &'a DMatC<B>,
    off: bool,
    pair: Option<&'a Pair>,
}

/// lane vectors under way, and whether two ever were
#[derive(Default)]
struct Pair {
    now: AtomicUsize,
    met: AtomicBool,
}

impl Derivative<B> for Watched<'_> {
    fn apply<T: Lane>(&self, f: &Fl<T, B>) -> Fl<T, B> {
        self.dc.apply(f)
    }
}

impl LaneDerivative<B> for Watched<'_> {
    fn apply_lane<T: Lane>(&self, b: usize, f: &Fl<T, B>) -> T {
        if let Some(p) = self.pair {
            let t = std::time::Instant::now();
            if p.now.fetch_add(1, SeqCst) == 1 {
                p.met.store(true, SeqCst);
            }
            while !p.met.load(SeqCst) && t.elapsed() < std::time::Duration::from_secs(2) {
                std::thread::yield_now();
            }
            p.now.fetch_sub(1, SeqCst);
        }
        let df = self.dc.apply_lane(b, f);
        if self.off {
            df + f.0[b].muls(DD::from_f64(2f64.powi(-200)))
        } else {
            df
        }
    }
}

/// The parts that differ in any bit between the derivatives a and b: [of the product, of the solve on the planted
/// system of `planted_solve` at the rate]
fn derivatives_differ<T: Probe>(rate: Rate, a: &impl Derivative<B>, b: &impl Derivative<B>) -> [usize; 2] {
    let parity = Parity::Odd;
    let np = T::parts().len();
    let ts: Vec<Fl<DV, B>> = (0..np)
        .map(|p| field::<B>(|j| sc(parity, j, 1).0.mul_f(0.1 * (p + 1) as f64)))
        .collect();
    let rhs =
        T::make(&field::<B>(|j| sc(parity, j, 1).1 + DD::from_f64(0.2)), &ts) / Fl::<T, B>::splat(DD::from_f64(3.0));
    let kappa = T::make(&field::<B>(|j| DD::from_f64(2.0) + sc(parity, j, 2).0.mul_f(0.3)), &ts)
        / Fl::<T, B>::splat(DD::from_f64(7.0));
    let omega = scalar::<T>(1.3, 0.7);
    let kv = kappa.val();
    let kd: Vec<DD> = (0..M).map(|i| kv.get(i)).collect();
    let lu = PeriodicLu::factor_rate(&dmat::<B>(parity), omega.val().lane(0), &kd, rate).unwrap();
    let differ = |x: Fl<T, B>, y: Fl<T, B>| -> usize {
        (0..=np)
            .map(|p| {
                let (x, y) = (T::get(&x, p), T::get(&y, p));
                x.iter().zip(&y).filter(|(p, q)| !same_od(p, q)).count()
            })
            .sum()
    };
    [
        differ(a.apply(&rhs), b.apply(&rhs)),
        differ(lu.solve(a, omega, &kappa, &rhs), lu.solve(b, omega, &kappa, &rhs)),
    ]
}

/// `OnTeam` on a team of two threads gives the products and the solves of its derivative bit for bit: over a `DMatC`,
/// its view (`DMatRef`) and a `DMat`, at rate zero in every lane (the wide ones on the team, the others passed on), at
/// a real rate and at a complex one in the lanes with tangents. Pass: no part differs in any bit.
#[test]
fn on_team_is_the_derivative_bitwise() {
    let (dc, d) = (dmat_c::<B>(Parity::Odd), dmat::<B>(Parity::Odd));
    let view = dc.view();
    let team = RefCell::new(Team::new(1));
    macro_rules! differ {
        ($rate:expr; $($t:ty),*) => {
            [$((
                stringify!($t),
                [
                    derivatives_differ::<$t>($rate, &dc, &OnTeam { d: &dc, team: &team }),
                    derivatives_differ::<$t>($rate, &view, &OnTeam { d: &view, team: &team }),
                    derivatives_differ::<$t>($rate, &d, &OnTeam { d: &d, team: &team }),
                ],
            )),*]
        };
    }
    let zero = differ!(Rate::ZERO; DV, QV, OV, Du, Qu, Ou, Dun<2>, Qun<2>, Oun<2>, Dc, Jet<4>, QJet<4>, OJet<4>, Fu, Fun<2>, Dtn<2>);
    let real = differ!(Rate::new(DD::from_f64(0.37), DD::ZERO); Du, Qu, Ou, Qun<2>, Oun<2>, Dc);
    let complex = differ!(Rate::new(DD::from_f64(0.37), DD::from_f64(0.81)); Dc, Qun<2>, Oun<2>);
    println!("parts that differ: rate zero {zero:?}, real {real:?}, complex {complex:?}");
    assert!(zero.iter().chain(&real).chain(&complex).all(|x| x.1 == [[0; 2]; 3]));
}

/// The control of `on_team_is_the_derivative_bitwise`: lane vectors off by 2^-200 of the field must change the octo-
/// double products and, on a count of their own, the solves, so that both read the lane vectors the team forms.
#[test]
fn on_team_control_off_differs() {
    let dc = dmat_c::<B>(Parity::Odd);
    let team = RefCell::new(Team::new(1));
    let off = Watched {
        dc: &dc,
        off: true,
        pair: None,
    };
    let on = OnTeam { d: &off, team: &team };
    let r = [
        derivatives_differ::<OV>(Rate::ZERO, &dc, &on),
        derivatives_differ::<Ou>(Rate::ZERO, &dc, &on),
        derivatives_differ::<Oun<2>>(Rate::new(DD::from_f64(0.37), DD::ZERO), &dc, &on),
    ];
    println!("control, lane vectors off: parts that differ [product, solve] (OV, Ou, Oun<2> at a rate) {r:?}");
    assert!(r.iter().flatten().all(|&x| x > 0), "control did not fire: {r:?}");
}

/// The lane vectors are formed at the same time. Pass: with one helper beside the caller, two of a solve's lane
/// vectors, each waiting up to 2 s for the other, are under way together. Control, which must fail: with no helper
/// they never are.
#[test]
fn on_team_forms_lane_vectors_together() {
    let dc = dmat_c::<B>(Parity::Odd);
    let met = |helpers: usize| {
        let (team, pair) = (RefCell::new(Team::new(helpers)), Pair::default());
        let d = Watched {
            dc: &dc,
            off: false,
            pair: Some(&pair),
        };
        let f = Fl::<OV, B>::splat(DD::ONE);
        OnTeam { d: &d, team: &team }.apply(&f);
        pair.met.load(SeqCst)
    };
    let (one, none) = (met(1), met(0));
    println!("two lane vectors under way together: one helper {one}, none {none}");
    assert!(one, "the lane vectors were formed one after the other");
    assert!(!none, "control: they met without a helper");
}

/// the f64 parts of an f64 lane's solve (value, then tangents) that differ from the double-double factors' solves of
/// its right-hand sides rounded to f64 (the tangents' right-hand sides formed in f64 as the solve forms them), with or
/// without `f64_dd`, and the parts compared
fn f64_dd_differs<T: Probe>(f64_dd: bool) -> (usize, usize) {
    let parity = Parity::Odd;
    let d = dmat::<B>(parity);
    let np = T::parts().len();
    let ts: Vec<Fl<DV, B>> = (0..np)
        .map(|p| field::<B>(|j| sc(parity, j, 1).0.mul_f(0.1 * (p + 1) as f64) + DD::from_f64(0.05)))
        .collect();
    let rhs =
        T::make(&field::<B>(|j| sc(parity, j, 1).1 + DD::from_f64(0.2)), &ts) / Fl::<T, B>::splat(DD::from_f64(3.0));
    let kappa = T::make(&field::<B>(|j| DD::from_f64(0.3) + sc(parity, j, 2).0.mul_f(0.2)), &ts)
        / Fl::<T, B>::splat(DD::from_f64(7.0));
    let omega = scalar::<T>(1.3, 0.7);
    let kv = kappa.val();
    let kd: Vec<DD> = (0..M).map(|i| kv.get(i)).collect();
    let mut lu = PeriodicLu::factor(&d, omega.val().lane(0), &kd).unwrap();
    lu.f64_dd = f64_dd;
    let f = lu.solve(&d, omega, &kappa, &rhs);
    let fv = lu.lu().solve_lanes(&rhs.val());
    let mut want: Vec<Vec<f64>> = vec![(0..M).map(|i| fv.get(i).hi).collect()];
    let z = Fl::<DV, B>::zero();
    let fv8 = Fl::<F8, B>::from_vt(&fv, &z);
    let dfv = d.apply(&fv8);
    for k in 0..np {
        let r = (rhs.tan64(k) - dfv.mul_t(multidouble::dual::F8(omega.tan64(k)))) - kappa.tan64(k) * fv8;
        let fd = lu.lu().solve_lanes(&r.val());
        want.push((0..M).map(|i| fd.get(i).hi).collect());
    }
    let mut differ = 0;
    for (p, w) in want.iter().enumerate() {
        let got = T::get(&f, p);
        differ += got
            .iter()
            .zip(w)
            .filter(|(g, w)| g.x[0].to_bits() != w.to_bits())
            .count();
    }
    (differ, (np + 1) * M)
}

/// With `f64_dd` the f64 lanes (Fu, Fun<2>) solve by the double-double factors and round: each value and tangent is
/// the double-double solve of its right-hand side rounded to f64. Pass: no part differs in any bit.
#[test]
fn f64_dd_solves_by_the_double_double_factors() {
    let r = [f64_dd_differs::<Fu>(true), f64_dd_differs::<Fun<2>>(true)];
    println!("parts that differ (Fu, Fun<2>): {r:?}");
    assert!(r.iter().all(|x| x.0 == 0), "{r:?}");
}

/// The control of `f64_dd_solves_by_the_double_double_factors`: by the factors' hi parts (the default) the parts
/// must differ from the rounded double-double solves.
#[test]
fn f64_dd_control_hi_parts_differ() {
    let r = [f64_dd_differs::<Fu>(false), f64_dd_differs::<Fun<2>>(false)];
    println!("control, hi parts: parts that differ (Fu, Fun<2>): {r:?}");
    assert!(r.iter().all(|x| x.0 > 0), "control did not fire: {r:?}");
}

/// The planted solve at a real rate (Du, Qu, Ou, Qun<2>, Oun<2>, Dc) and a complex one (Dc, and Qun<2> and Oun<2>
/// whose two tangents are the real and imaginary parts), on the odd grid: the right-hand side's t-derivative shifted
/// by the rate in the lane (`Rate::shift`), the factors those of the rate. Pass: as
/// `periodic_solve_is_planted_in_every_lane`.
#[test]
fn periodic_solve_is_planted_at_a_rate() {
    let real = Rate::new(DD::from_f64(0.37), DD::ZERO);
    let complex = Rate::new(DD::from_f64(0.37), DD::from_f64(0.81));
    let r = over_lanes!(Parity::Odd, real, &|_| {}; Du, Qu, Ou, Qun<2>, Oun<2>, Dc);
    show("real rate", &r);
    let c = over_lanes!(Parity::Odd, complex, &|_| {}; Dc, Qun<2>, Oun<2>);
    show("complex rate", &c);
    assert!(r.iter().chain(&c).all(|x| x.1), "a lane type fails at a rate");
}

/// the parts of an octo-double field at each point
fn parts_of(f: &Fl<OV, B>) -> Vec<[f64; 8]> {
    (0..M).map(|i| f.get(i).x).collect()
}

/// whether two fields' parts have the same bits at every point (a zero's sign included)
fn same_bits(a: &[[f64; 8]], b: &[[f64; 8]]) -> bool {
    a.iter()
        .zip(b)
        .all(|(x, y)| x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
}

/// The order-by-order solve of a jet (`solve_at`) against `solve`, by the factors `how` makes: (coefficients that
/// differ in any part, of all)
fn solve_at_differs<T: Probe>(how: Factorize, setup: &dyn Fn(&mut PeriodicLu)) -> (usize, usize) {
    let parity = Parity::Even;
    let d = dmat::<B>(parity);
    let np = T::parts().len();
    let ts: Vec<Fl<DV, B>> = (0..np)
        .map(|p| field::<B>(|j| sc(parity, j, 2).0.mul_f(0.1 * (p + 1) as f64)))
        .collect();
    let v = T::make(&field::<B>(|j| DD::from_f64(1.0) + sc(parity, j, 2).1.mul_f(0.4)), &ts);
    let rhs = v / Fl::<T, B>::splat(DD::from_f64(3.0));
    let kappa = T::make(&field::<B>(|j| DD::from_f64(1.5) + sc(parity, j, 4).0.mul_f(0.2)), &ts)
        / Fl::<T, B>::splat(DD::from_f64(1.1));
    let omega = scalar::<T>(0.9, 0.4);
    let kv = kappa.val();
    let kd: Vec<DD> = (0..M).map(|i| kv.get(i)).collect();
    let lu = how(&d, omega.val().lane(0), &kd, Rate::ZERO).unwrap();
    let whole = lu.solve(&d, omega, &kappa, &rhs);
    let mut lu_at = lu.clone();
    setup(&mut lu_at);
    let mut f = Fl::<T, B>::zero();
    for j in 0..T::NJ {
        lu_at.solve_at(&d, &omega, &kappa, &rhs, &mut f, j);
    }
    let differ = (0..T::NJ)
        .filter(|&j| !same_bits(&parts_of(&whole.coef_od(j)), &parts_of(&f.coef_od(j))))
        .count();
    (differ, T::NJ)
}

/// `solve_at`, one jet order at a time, gives `solve`'s coefficients bit for bit on Jet, QJet and OJet, by
/// double-double and by f64 factors. Pass: no coefficient differs in any part.
#[test]
fn solve_at_is_solve_bitwise() {
    for (name, how) in [
        ("double-double", PeriodicLu::factor_rate as Factorize),
        ("f64", PeriodicLu::factor_f64),
    ] {
        let r = [
            solve_at_differs::<Jet<4>>(how, &|_| {}),
            solve_at_differs::<QJet<4>>(how, &|_| {}),
            solve_at_differs::<OJet<4>>(how, &|_| {}),
        ];
        println!("{name} factors: coefficients that differ (Jet, QJet, OJet): {r:?}");
        assert!(r.iter().all(|x| x.0 == 0), "{r:?}");
    }
}

/// The control of `solve_at_is_solve_bitwise`: with one refinement step fewer in the order-by-order solve, the
/// orders past 0 must differ on QJet and OJet, and on Jet a differing right-hand side (the coupling dropped, feature
/// `mutate`) is the control below. By f64 factors too few steps must differ on
/// all three.
#[test]
fn solve_at_control_fewer_steps_differs() {
    let fewer = |lu: &mut PeriodicLu| lu.refine = Refine { qd: 1, od: 3 };
    let low = |lu: &mut PeriodicLu| (lu.refine, lu.f64_steps) = (Refine { qd: 0, od: 1 }, 0);
    let (dd, f64s) = (
        PeriodicLu::factor_rate as Factorize,
        PeriodicLu::factor_f64 as Factorize,
    );
    let r = [
        solve_at_differs::<QJet<4>>(dd, &fewer),
        solve_at_differs::<OJet<4>>(dd, &fewer),
        solve_at_differs::<Jet<4>>(f64s, &low),
        solve_at_differs::<QJet<4>>(f64s, &low),
        solve_at_differs::<OJet<4>>(f64s, &low),
    ];
    println!("control, fewer steps: coefficients that differ (QJet, OJet; by f64 factors Jet, QJet, OJet): {r:?}");
    assert!(r.iter().all(|x| x.0 > 0), "control did not fire: {r:?}");
}

/// The control of the comparison of `solve_at_is_solve_bitwise`: a double-double jet coefficient read in octo-double,
/// whose parts past the second are zeros, against itself with one zero's sign flipped, must differ, where f64 equality
/// sees the two as equal.
#[test]
fn same_bits_control_zero_sign_differs() {
    let d = dmat::<B>(Parity::Even);
    let kd = vec![DD::from_f64(2.0); M];
    let lu = PeriodicLu::factor(&d, DD::from_f64(0.9), &kd).unwrap();
    let rhs = <Jet<4> as Probe>::make(&field::<B>(|j| DD::from_f64(1.0 + j as f64)), &[Fl::splat(DD::ONE)]);
    let kappa = Fl::<Jet<4>, B>::splat(DD::from_f64(2.0));
    let f = lu.solve(&d, <Jet<4> as BaseLane>::splat(DD::from_f64(0.9)), &kappa, &rhs);
    let a = parts_of(&f.coef_od(1));
    let mut b = a.clone();
    let (i, q) = (0..M)
        .flat_map(|i| (0..8).map(move |q| (i, q)))
        .find(|&(i, q)| a[i][q] == 0.0)
        .expect("a zero part");
    b[i][q] = -b[i][q];
    assert!(a == b, "the flipped zero is not equal as an f64");
    assert!(!same_bits(&a, &b), "control did not fire");
    assert!(same_bits(&a, &a.clone()));
}

/// one solve of omega D + 2 in the lane with the factors at the rate, the right-hand side a field with unit tangents
/// (formed without `Rate::shift`, which admits neither an f64 lane at a rate nor `Du` at a complex one)
fn solve_at_rate<T: Probe>(rate: Rate) -> Fl<T, B> {
    let d = dmat::<B>(Parity::Odd);
    let lu = PeriodicLu::factor_rate(&d, DD::from_f64(0.9), &vec![DD::from_f64(2.0); M], rate).unwrap();
    let np = T::parts().len();
    let rhs = T::make(
        &field::<B>(|j| DD::from_f64(1.0 + j as f64)),
        &vec![Fl::splat(DD::ONE); np],
    );
    lu.solve(&d, T::splat(DD::from_f64(0.9)), &Fl::splat(DD::from_f64(2.0)), &rhs)
}

/// An f64 lane at a nonzero rate panics: its f64 tangents carry no rate, and the solve would return the tangent of
/// another system. The check fails if the solve returns; at rate zero it returns (the first call).
#[test]
#[should_panic(expected = "an f64 lane at a nonzero rate")]
fn f64_lane_at_a_rate_panics() {
    solve_at_rate::<Fu>(Rate::ZERO);
    solve_at_rate::<Fu>(Rate::new(DD::from_f64(0.37), DD::ZERO));
}

/// A real tangent (`Du`) at a complex rate panics: its tangent cannot carry the imaginary part, and the solve would
/// return the tangent at rate zero. The check fails if the solve returns; at a real rate it returns, and `Dc` at the
/// complex rate (the first calls).
#[test]
#[should_panic(expected = "a complex rate needs complex tangents")]
fn real_tangent_at_a_complex_rate_panics() {
    let complex = Rate::new(DD::from_f64(0.37), DD::from_f64(0.81));
    solve_at_rate::<Du>(Rate::new(DD::from_f64(0.37), DD::ZERO));
    solve_at_rate::<Dc>(complex);
    solve_at_rate::<Du>(complex);
}

/// The controls of the periodic solve's derivative parts (feature `mutate`), each against the check it breaks.
#[cfg(feature = "mutate")]
mod controls {
    use super::*;
    use multishoot::control::Control;

    /// the right-hand sides of tangents and jet orders without the matrix's derivative fail
    /// `periodic_solve_is_planted_in_every_lane` on every lane type whose derivative parts the solve forms that way
    /// (Du, Dun<2>, Dc, the jets and the f64 tangents); the quad- and octo-double duals refine theirs, and the
    /// unrefined control fails them
    #[test]
    fn coupling_dropped_fails_the_derivative_parts() {
        let r = all_lanes(Parity::Odd, &|lu| lu.set_control(Control::PeriodicCoupling));
        show("coupling dropped", &r);
        for name in [
            "Du", "Dun<2>", "Dc", "Jet<4>", "QJet<4>", "OJet<4>", "Fu", "Fun<2>", "Dtn<2>",
        ] {
            assert!(
                !r.iter().find(|x| x.0 == name).unwrap().1,
                "control did not fire on {name}"
            );
        }
    }

    /// the tangents solved by the factors at rate zero fail `periodic_solve_is_planted_at_a_rate` on Du and Dc, and on
    /// Qun<2> and Oun<2> at the complex rate, whose refinement by the factors at rate zero does not converge there
    #[test]
    fn unshifted_factors_fail_the_rate() {
        let real = Rate::new(DD::from_f64(0.37), DD::ZERO);
        let complex = Rate::new(DD::from_f64(0.37), DD::from_f64(0.81));
        let set = |lu: &mut PeriodicLu| lu.set_control(Control::RateUnshifted);
        let r = over_lanes!(Parity::Odd, real, &set; Du, Dc);
        let c = over_lanes!(Parity::Odd, complex, &set; Dc, Qun<2>, Oun<2>);
        show("unshifted", &r);
        show("unshifted, complex", &c);
        assert!(r.iter().chain(&c).all(|x| !x.1), "control did not fire");
    }

    /// the refinement residual of Qu, Ou, Qun<2> and Oun<2>, at the real and at the complex rate, formed without the
    /// rate's shift fails `periodic_solve_is_planted_at_a_rate`: the refinement converges to the tangent at rate zero
    #[test]
    fn unshifted_residual_fails_the_rate() {
        let real = Rate::new(DD::from_f64(0.37), DD::ZERO);
        let complex = Rate::new(DD::from_f64(0.37), DD::from_f64(0.81));
        let set = |lu: &mut PeriodicLu| lu.set_control(Control::RateResidual);
        let r = over_lanes!(Parity::Odd, real, &set; Qu, Ou, Qun<2>, Oun<2>);
        let c = over_lanes!(Parity::Odd, complex, &set; Qun<2>, Oun<2>);
        show("residual unshifted", &r);
        show("residual unshifted, complex", &c);
        assert!(r.iter().chain(&c).all(|x| !x.1), "control did not fire");
    }

    /// the order-by-order solve with the coupling dropped differs from `solve` on Jet (`solve_at_is_solve_bitwise`)
    #[test]
    fn solve_at_coupling_dropped_differs() {
        let r = solve_at_differs::<Jet<4>>(PeriodicLu::factor_rate, &|lu| lu.set_control(Control::PeriodicCoupling));
        println!("control, coupling dropped: coefficients that differ (Jet): {r:?}");
        assert!(r.0 > 0, "control did not fire");
    }
}
