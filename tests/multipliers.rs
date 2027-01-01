//! Planted checks of `ClosedOrbit::multipliers`: orbits whose every disturbance is known in closed form.
//!
//! Those of the wave of `Ring` come from `Ring::multipliers`, whose comment has the formula. On `Circle` a disturbance of
//! the radius decays as e^(-2t).
//!
//! Pass criteria, written before the first run, at rtol 1e-22:
//!
//! - `circle`: 1 and e^(-2 pi), in 1 and in 3 pieces, within 1e-17 of their size.
//! - `ring`: the 9 largest of the stable wave, M = 8 in 2 pieces, and of an unstable one (nu = 1/20, b = 2, c = -2),
//!   M = 16 in 3 pieces, each within 1e-17 of its size of one of the formula's and the other way round; complex pairs
//!   and a multiplier above 1 are among the unstable one's.
//! - `neutral`: in all of them, 1 is met within 1e-17. It is None when only the largest multiplier of the unstable wave is
//!   wanted, since those carried with it do not settle down to 1.
//! - `refusals`: more multipliers than unknowns are an error, and one turn with a small basis is not converged.
//!
//! Controls: a list with a NaN, a multiplier twice or one left out, and a rate formed with a wrong time, fail the
//! comparisons (`control_lists`). With the feature `mutate`, predicted to miss `ring` and `neutral`: the last join left out of the matrices, which
//! turns every multiplier's sign, and the linearization at the first stage of each step. The coefficients in f64 miss
//! `neutral` by 1e-17 to 1e-14.
mod common;

use common::flows::{f, q, Circle, Ring};
use multishoot::flow::StepOpts;
use multishoot::multisolver::prec::nan_max;
use multishoot::orbit::{ClosedOrbit, Closing, MultiplierOpts, Multipliers, Orbit, OrbitOpts, Pieces, Uniform};
use multishoot::periodic::{sin_cos_pi, PI};
use multishoot::plane::{Complex, Real};
use multishoot::DD;

#[cfg(feature = "mutate")]
use multishoot::control::{FlowControl, OrbitControl};

type C = Complex<DD>;

fn tight() -> StepOpts {
    StepOpts {
        rtol: 1e-22,
        atol: 1e-24,
        ..StepOpts::default()
    }
}

fn of<P: Pieces>(p: &P, at: &Orbit, count: usize, set: impl Fn(&mut ClosedOrbit<P>)) -> Multipliers {
    let mut o = ClosedOrbit::new(p, at, tight()).unwrap();
    set(&mut o);
    o.multipliers(at, count, &MultiplierOpts::default()).unwrap()
}

fn near_one(m: &Multipliers) -> bool {
    m.neutral.is_some_and(|n| n <= 1e-17)
}

/// The largest distance of a multiplier found from the one of `want`, the largest first, that it is matched with, over
/// its size. Each of `want` is matched once, so that a multiplier found twice or left out shows. Of several of one
/// modulus at the end of the list any may be the ones found.
fn apart(found: &[C], want: &[C]) -> f64 {
    let size = |c: C| c.abs2().re.hi.sqrt();
    let least = size(want[found.len() - 1]) * (1.0 - 1e-9);
    let mut left: Vec<C> = want.iter().copied().take_while(|&w| size(w) >= least).collect();
    let sure = left.iter().filter(|&&w| size(w) > least * (1.0 + 1e-8)).count();
    let mut worst = 0.0;
    for &x in found {
        let near = |c: C| {
            if size(c - x).is_nan() {
                f64::INFINITY
            } else {
                size(c - x)
            }
        };
        let at = (0..left.len())
            .min_by(|&a, &b| near(left[a]).total_cmp(&near(left[b])))
            .unwrap();
        worst = nan_max(worst, size(left.swap_remove(at) - x) / size(x));
    }
    // those above the last modulus must all be used up
    let missed = left.iter().filter(|&&w| size(w) > least * (1.0 + 1e-8)).count();
    if missed > 0 {
        println!("{missed} of {sure} left out");
        return f64::INFINITY;
    }
    worst
}

fn values(m: &Multipliers) -> Vec<C> {
    m.values.iter().map(|v| C::new(v.re, v.im)).collect()
}

fn circle(count: usize, set: impl Fn(&mut ClosedOrbit<Uniform<Circle>>)) -> (Multipliers, f64) {
    let p = Uniform {
        flow: Circle,
        count,
        closing: Closing::Negative,
    };
    let start = |j: usize| {
        let (s, c) = sin_cos_pi(j as i64, count as i64);
        vec![c, s]
    };
    // the speed varies along the orbit, so that only the solve knows the points at equal times
    let about = Orbit {
        starts: (0..count).map(start).collect(),
        time: PI,
    };
    let (at, r) = ClosedOrbit::solve(
        &p,
        &about,
        &OrbitOpts {
            steps: tight(),
            ..OrbitOpts::default()
        },
    )
    .unwrap();
    assert!(r.converged);
    let m = of(&p, &at, 2, set);
    let e = apart(&values(&m), &[C::one(), C::new((PI * f(-2.0)).exp(), DD::ZERO)]);
    println!(
        "circle, {count} pieces: off by {e:.1e}, 1 by {:.1e}",
        m.neutral.unwrap_or(f64::NAN)
    );
    (m, e)
}

fn ring(
    m: usize,
    nu: DD,
    bc: (f64, f64),
    count: usize,
    set: impl Fn(&mut ClosedOrbit<Uniform<Ring>>),
) -> (Multipliers, f64) {
    ring_of(9, m, nu, bc, count, set)
}

/// the wave of a ring in `count` pieces: the `wanted` largest multipliers, and how far they are from the formula's
fn ring_of(
    wanted: usize,
    m: usize,
    nu: DD,
    bc: (f64, f64),
    count: usize,
    set: impl Fn(&mut ClosedOrbit<Uniform<Ring>>),
) -> (Multipliers, f64) {
    let flow = Ring::with(m, nu, bc.0, bc.1);
    let at = Orbit {
        starts: (0..count).map(|j| flow.wave_at(j, count)).collect(),
        time: flow.half_period(),
    };
    let want = flow.multipliers();
    let p = Uniform {
        flow,
        count,
        closing: Closing::Negative,
    };
    let found = of(&p, &at, wanted, set);
    let e = apart(&values(&found), &want);
    println!(
        "ring of {m}: {} turns, converged {}, off by {e:.1e}, 1 by {:.1e}; moduli {}",
        found.turns,
        found.converged,
        found.neutral.unwrap_or(f64::NAN),
        found
            .values
            .iter()
            .map(|v| format!("{:.4}{}", v.re.hi.hypot(v.im.hi), if v.im.hi != 0.0 { "i" } else { "" }))
            .collect::<Vec<_>>()
            .join(" ")
    );
    (found, e)
}

fn stable(set: impl Fn(&mut ClosedOrbit<Uniform<Ring>>)) -> (Multipliers, f64) {
    ring(8, q(1.0, 5.0), (1.0, 2.0), 2, set)
}

#[test]
fn circle_known() {
    for count in [1, 3] {
        let (m, e) = circle(count, |_| ());
        assert!(m.converged && e <= 1e-17 && near_one(&m));
        assert!((m.values[1].rate(PI) + f(2.0)).hi.abs() <= 1e-17);
    }
}

#[test]
fn ring_known() {
    let (m, e) = stable(|_| ());
    assert!(m.converged && e <= 1e-17 && near_one(&m));
    let (m, e) = ring(16, q(1.0, 20.0), (2.0, -2.0), 3, |_| ());
    assert!(m.converged && e <= 1e-17 && near_one(&m));
    assert!(m.values[0].rate(f(1.0)).hi > 0.0 && m.values.iter().any(|v| v.im.hi.abs() > 1e-3));
    let (m, _) = ring_of(1, 16, q(1.0, 20.0), (2.0, -2.0), 3, |_| ());
    assert!(m.values.len() == 1 && m.neutral.is_none());
}

#[test]
fn refusals() {
    let p = Uniform {
        flow: Ring::new(8),
        count: 1,
        closing: Closing::Negative,
    };
    let at = Orbit {
        starts: vec![Ring::wave(8, 1.0)],
        time: PI * q(5.0, 9.0),
    };
    let o = ClosedOrbit::new(&p, &at, StepOpts::default()).unwrap();
    assert!(o.multipliers(&at, 17, &MultiplierOpts::default()).is_err());
    assert!(o.multipliers(&at, 0, &MultiplierOpts::default()).is_err());
    let hasty = o
        .multipliers(
            &at,
            2,
            &MultiplierOpts {
                extra: 1,
                turns: 1,
                ..MultiplierOpts::default()
            },
        )
        .unwrap();
    assert!(!hasty.converged && hasty.turns == 1);
}

/// the lists that the comparison must refuse: a NaN, a multiplier twice, one left out, a rate off by 1e-16
#[test]
fn control_lists() {
    let want = Ring::new(8).multipliers();
    let good: Vec<C> = want[..9].to_vec();
    assert!(apart(&good, &want) == 0.0);
    let with = |k: usize, c: C| {
        let mut v = good.clone();
        v[k] = c;
        apart(&v, &want)
    };
    let nan = C::new(f(f64::NAN), DD::ZERO);
    for wrong in [
        with(8, nan),
        with(0, nan),
        with(1, good[0]),
        with(8, good[0]),
        with(3, good[3] * C::new(f(1.0 + 1e-15), DD::ZERO)),
    ] {
        assert!(wrong > 1e-17 || wrong.is_nan(), "{wrong:e}");
    }
    assert!(apart(&vec![good[0]; 9], &want) > 1e-17);
    let (m, _) = circle(1, |_| ());
    assert!((m.values[1].rate(PI * f(1.0 + 1e-15)) + f(2.0)).hi.abs() > 1e-17);
}

#[cfg(feature = "mutate")]
#[test]
fn controls() {
    let (m, e) = stable(|o| o.set_control(OrbitControl::TangentUnjoined));
    assert!(e > 1e-17 && !near_one(&m));
    let (m, e) = stable(|o| o.set_flow_control(FlowControl::FirstStage));
    assert!(e > 1e-17 && !near_one(&m));
    let (m, _) = stable(|o| o.set_flow_control(FlowControl::CoefficientsF64));
    assert!(!near_one(&m));
}
