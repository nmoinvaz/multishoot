//! Planted checks of `multishoot::flow` and `multishoot::orbit`: autonomous systems whose closed orbits and periods are
//! known in closed form.
//!
//! `Circle`: r' = r (1 - r^2), theta' = 1 / (1 + e cos 2 theta) in the plane, e = 0.4. The orbit is r = 1, its speed
//! varies along it, and it returns as its negative after pi exactly, since the integral of 1 + e cos 2 theta over half a
//! turn is pi. `Ring`: the complex Ginzburg-Landau equation A_t = A + nu (1 + ib) A_xx - (1 + ic) |A|^2 A on M points
//! of a ring with the spectral derivative, nu = 0.2, b = 1, c = 2. The wave R exp(i (x - Omega t)), R^2 = 1 - nu,
//! Omega = c R^2 + b nu = 1.8, solves the discrete system exactly, and returns as its negative after pi / Omega. Its
//! fastest decay rate grows as M^2.
//!
//! Pass criteria, written before the first run:
//!
//! - `order`: `Circle` over pi from (1, 0), uniform steps: the error falls by 2^7.5 to 2^8.5 from 64 to 128 and from 128
//!   to 256 steps, and is at most 1e-25 at 4096 steps.
//! - `replay`: the steps of `evolve`, replayed, give its bits.
//! - `derivatives`: `linearize` against central differences of `replay` with increments of 1e-10, on `Circle` and on
//!   `Ring` with M = 8, in every column and in the time: within 1e-16 of the largest entry.
//! - `period`: from starts with 5% on the values and the time 5% short or 5% long, in 1 and in 3 pieces, at rtol 1e-22:
//!   converged, and the time within 1e-20 of the exact one, on `Circle` and on `Ring` with M = 16.
//! - `quadratic`: on held steps of the loose tolerance 1e-6, from 1e-3 off their own solution, Newton's method brings
//!   max |F| below 1e-28 in at most 4 steps: the derivative is that of the steps, not of the flow.
//! - `elimination`: the correction of `factors` against a dense LU of `Problem::jacobian`: within 1e-24 of its size.
//! - `stiff`: `Ring` with M = 32 in 4 pieces at rtol 1e-8: no entry of a piece's matrix exceeds 10.
//! - `grids`: `Ring` in 4 pieces that alternate between M = 8 and M = 12, joined by trigonometric interpolation: as
//!   `period`.
//! - `far`: `Circle` in 3 pieces from the radii 1.35, 0.7 and 1.25, uneven angles and the time 20% short. The line
//!   through the first start at right angles to f there passes 1.02 from the center and misses the orbit: converged, the
//!   time within 1e-20.
//! - `refusals`: the documented errors, and no orbit reported as found by a run cut short.
//! - `floor`: with a tolerance of zero, on `Circle` and `Ring`, M = 8: converged at the floor, the time within 1e-20, a
//!   correction below 1e-27, and no more matrices than with the default tolerances, which do not end at the floor. Cut
//!   short after 1 to 16 steps, a run is at the floor only with a correction below 1e-27. From the orbit found at
//!   the floor it is found again, for one matrix.
//! - `waking`: a mode whose rate is zero at the start and 200 at the end: the spectral radius met is 190 to 210, and no
//!   single step multiplies the mode, which decays, by more than 1.
//! - `units`: y' = y over 1 and in a unit of time 2^660 times as long takes the same steps to the same bits.
//! - `run_settings`: `run` with the tight tolerances on equations set up with loose ones: the time within 1e-20.
//! - `at_rest`: from a time near zero, where every point returns to itself, and from near the center, its own negative at
//!   any time: no orbit reported, or the circle. From the solution itself: converged without a step.
//! - `extremes`: f from 2^-1074 to 2^1023 in size: a phase condition with normal numbers, met by its own point.
//! - `overflows`: a rate of 2^1023 on 101 unknowns is met within 1e-12, and a step whose error estimate has a square past
//!   the range of f64 is refused.
//! - `small_orbit`: `Circle` in a unit 2^100 times as long, with Newton's corrections scaled by the iterates: as `period`.
//! - `reuse`: from starts 5% off on both sides, on `Circle` and `Ring`, M = 8: no matrix is formed once the iterate is near,
//!   so at most 3 in all, and the time is within 1e-20.
//! - `transposed`: `factors` solves with its transpose as the transposed dense Jacobian does, within 1e-24 of the
//!   solution's size, on `Ring` in 3 pieces and on alternating grids. The solution of the matrix itself misses that.
//! - `time_drift`: the circle whose angular speed is 1 + a, with a' = -e a, has the orbit a = 0 alone. A residual r_j in a
//!   after each of S pieces moves a by sum_j r_j / (e T) and the time by sum_j r_j / e to leading order, so at most by
//!   sqrt(S) / e for a residual of norm 1. At e = 1e-8 in 3 pieces `most` is that within 1e-6, all of it along the
//!   weakest direction within 1e-6, and a solve to a residual below 1e-12 keeps an a of 1e-5 and misses the period by as
//!   much. At e = 1, `most` is below 10, too small to bound that miss. The matrix taken for its transpose, and the
//!   drift of another unknown, are not the planted one.
//! - `damping`: a rule of Newton's method without corrections to read is refused.
//! - `bits`: the solution of `Ring`, M = 8, in 2 pieces has the digest recorded on aarch64, on every backend.
//!
//! Controls (feature `mutate`), each of which must miss the criterion of the check it names, predicted before the run:
//! coefficients in f64 miss `order` at 4096 steps and `period`, with an error of 1e-18 to 1e-15; step lengths in f64
//! miss both and change the bits of `replay`; the linearization at the first stage misses `derivatives` and `quadratic`;
//! no time column misses `derivatives`; the last join left out of the Jacobian misses `elimination` and `quadratic`;
//! steps not bounded by the spectral radius miss `stiff` with an entry above 100; interpolation weights in f64 miss
//! `grids` although the solve converges (no feature needed, since the join is the test's); the phase condition kept as
//! the start gives it misses `far`; the spectral radius without the
//! trace of the first vectors, or not looked at after a step, misses `waking`. An entry that is not a number fails the
//! comparisons (`control_nan`). Four steps miss the bound on the step
//! error and loose tolerances the closed form of `refusals` (`control_steps`). The power iteration without its first scaling, and an
//! overflowing error estimate read as it is, miss `overflows`; the motion unweighted against a scaled correction misses
//! `small_orbit`. A matrix formed at every step misses `reuse`. A floor set at corrections of 1e-5, and a matrix
//! for every step, miss `floor`. The run that misses `far` is not at the floor.
mod common;

use common::flows::{f, Circle, Ring};
use multishoot::flow::{Flow, StepError, StepOpts, Stepper, Steps};
use multishoot::lane::DV;
use multishoot::multidouble::linalg::DDLu;
use multishoot::multisolver::newton::{newton_with, Damping, Factored, NewtonOpts, Scaling};
use multishoot::multisolver::prec::nan_max;
use multishoot::multisolver::subspace::{weak_pairs, Drift as TimeDrift, Inverse};
use multishoot::orbit::{ClosedOrbit, Closing, Condensed, Orbit, OrbitOpts, OrbitReport, Pieces, Uniform};
use multishoot::periodic::{sin_cos_pi, PI};
use multishoot::{Double, Problem, DD};

#[cfg(feature = "mutate")]
use multishoot::control::{FlowControl, OrbitControl};

fn apart(a: &[DD], b: &[DD]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(&a, &b)| (a - b).hi.abs()).fold(0.0, nan_max)
}

fn sci(v: &[f64]) -> String {
    v.iter().map(|v| format!("{v:.1e}")).collect::<Vec<_>>().join(" ")
}

fn ring_time() -> DD {
    PI * f(5.0) / f(9.0)
}

/// `Ring` on 8 points and on 12 points in turn, joined by trigonometric interpolation
struct Alternating {
    rings: [Ring; 2],
    /// the weights from each grid to the other, row-major
    to_other: [Vec<DD>; 2],
}

impl Alternating {
    fn new() -> Self {
        let weights = |m: usize, m2: usize| {
            let (h, den) = ((m / 2) as i64, (m * m2) as i64);
            // the cardinal function of the harmonics of m points, between the points i of m2 and p of m
            let entry = |i: usize, p: usize| {
                let num = 2 * (i * m) as i64 - 2 * (p * m2) as i64;
                let cos = |k: i64| sin_cos_pi((k * num) % (2 * den), den).1;
                (1 - h..=h).fold(DD::ZERO, |s, k| s + cos(k)) / f(m as f64)
            };
            (0..m * m2).map(|e| entry(e / m, e % m)).collect()
        };
        Alternating {
            rings: [Ring::new(8), Ring::new(12)],
            to_other: [weights(8, 12), weights(12, 8)],
        }
    }
}

impl Pieces for Alternating {
    type Flow = Ring;
    fn count(&self) -> usize {
        4
    }
    fn flow(&self, j: usize) -> &Ring {
        &self.rings[j % 2]
    }
    fn join(&self, j: usize, end: Vec<DD>) -> Vec<DD> {
        let (m, w) = (self.rings[j % 2].m, &self.to_other[j % 2]);
        let row = |v: &[DD], r: &[DD]| {
            let s = v.iter().zip(r).fold(DD::ZERO, |s, (&v, &r)| s + v * r);
            if j == 3 {
                -s
            } else {
                s
            }
        };
        end.chunks(m)
            .flat_map(|v| w.chunks(m).map(move |r| row(v, r)))
            .collect()
    }
}

fn tight() -> StepOpts {
    StepOpts {
        rtol: 1e-22,
        atol: 1e-24,
        ..StepOpts::default()
    }
}

/// a start `off` from the orbit in the values, uneven over the unknowns, with the time stretched
fn pushed<P: Pieces>(p: &P, exact: impl Fn(usize) -> Vec<DD>, time: DD, off: f64, stretch: f64) -> Orbit {
    let starts = (0..p.count())
        .map(|j| {
            let u = exact(j).into_iter().enumerate();
            u.map(|(i, v)| v * f(1.0 + off * (1.0 + 0.3 * ((7 * i + j) % 5) as f64 / 4.0)))
                .collect()
        })
        .collect();
    Orbit {
        starts,
        time: time * f(stretch),
    }
}

/// points on the orbit of `Circle` that the angle passes at the starts of `count` pieces of the uniform turn
fn on_circle(j: usize, count: usize) -> Vec<DD> {
    let (s, c) = sin_cos_pi(j as i64, count as i64);
    vec![c, s]
}

/// the wave on m points after j of `count` parts of the half period
fn on_ring(m: usize, j: usize, count: usize) -> Vec<DD> {
    let u = Ring::wave(m, 1.0);
    let (s, c) = sin_cos_pi(j as i64, count as i64);
    let (a, b) = u.split_at(m);
    let re = a.iter().zip(b).map(|(&a, &b)| a * c + b * s);
    re.chain(a.iter().zip(b).map(|(&a, &b)| b * c - a * s)).collect()
}

fn circle_error(n: usize, set: impl Fn(&mut Stepper<Circle>)) -> f64 {
    let mut s = Stepper::new(&Circle, StepOpts::default());
    set(&mut s);
    apart(
        &s.replay(&[DD::ONE, DD::ZERO], PI, &Steps::uniform(n)),
        &[-DD::ONE, DD::ZERO],
    )
}

#[test]
fn order() {
    let e: Vec<f64> = [64, 128, 256, 4096]
        .into_iter()
        .map(|n| circle_error(n, |_| ()))
        .collect();
    println!(
        "errors at 64, 128, 256 and 4096 steps: {}, falls 2^{:.2} 2^{:.2}",
        sci(&e),
        (e[0] / e[1]).log2(),
        (e[1] / e[2]).log2()
    );
    for w in e[..3].windows(2) {
        assert!((7.5..8.5).contains(&(w[0] / w[1]).log2()), "{e:?}");
    }
    assert!(e[3] <= 1e-25, "{e:?}");
}

#[test]
fn replay() {
    let ring = Ring::new(16);
    let s = Stepper::new(&ring, StepOpts::default());
    let u = Ring::wave(16, 1.07);
    let p = s.evolve(&u, ring_time()).unwrap();
    println!(
        "{} steps, {} refused, spectral radius {:.1}",
        p.steps.count(),
        p.refused,
        p.radius
    );
    assert_eq!(p.end, s.replay(&u, ring_time(), &p.steps));
    assert!(s.step_error(&u, ring_time(), &p.steps) < 1.0);
}

/// the worst difference of `linearize` from central differences, over the largest entry: in the start and in the time
fn off_differences<F: Flow>(flow: &F, u: &[DD], t: DD, set: impl Fn(&mut Stepper<F>)) -> (f64, f64) {
    let clean = Stepper::new(flow, StepOpts::default());
    let steps = clean.evolve(u, t).unwrap().steps;
    let mut s = Stepper::new(flow, StepOpts::default());
    set(&mut s);
    let l = s.linearize(u, t, &steps);
    assert_eq!(l.end, clean.replay(u, t, &steps));
    let h = 2f64.powi(-33);
    let slope = |a: Vec<DD>, b: Vec<DD>| -> Vec<DD> {
        a.iter()
            .zip(&b)
            .map(|(&a, &b)| (a - b).mul_pwr2(2f64.powi(32)))
            .collect()
    };
    let n = u.len();
    let (mut worst, mut size) = (0.0f64, 0.0f64);
    for j in 0..n {
        let moved = |d: f64| {
            let mut v = u.to_vec();
            v[j] = v[j] + f(d);
            clean.replay(&v, t, &steps)
        };
        let d = slope(moved(h), moved(-h));
        let col: Vec<DD> = (0..n)
            .map(|i| DD {
                hi: l.by_start.0[i * n + j],
                lo: l.by_start.1[i * n + j],
            })
            .collect();
        worst = nan_max(worst, apart(&d, &col));
        size = d.iter().fold(size, |a, v| a.max(v.hi.abs()));
    }
    let d = slope(clean.replay(u, t + f(h), &steps), clean.replay(u, t - f(h), &steps));
    let time = d.iter().fold(0.0f64, |a, v| a.max(v.hi.abs()));
    (worst / size, apart(&d, &l.by_time) / time)
}

#[test]
fn derivatives() {
    let c = off_differences(&Circle, &[f(0.9), f(0.3)], f(1.25), |_| ());
    let r = off_differences(&Ring::new(8), &Ring::wave(8, 1.1), f(0.5), |_| ());
    println!("circle {}, ring {}", sci(&[c.0, c.1]), sci(&[r.0, r.1]));
    for v in [c.0, c.1, r.0, r.1] {
        assert!(v <= 1e-16);
    }
}

fn solve<P: Pieces>(p: &P, start: &Orbit, steps: StepOpts) -> (Orbit, OrbitReport) {
    let opts = OrbitOpts {
        steps,
        ..OrbitOpts::default()
    };
    ClosedOrbit::solve(p, start, &opts).unwrap()
}

fn check_period<P: Pieces>(name: &str, p: &P, exact: impl Fn(usize) -> Vec<DD> + Copy, time: DD) {
    for (off, stretch) in [(0.05, 0.95), (-0.05, 1.05)] {
        let (o, r) = solve(p, &pushed(p, exact, time, off, stretch), tight());
        let miss = (o.time - time).hi;
        println!(
            "{name}, {} pieces, time x {stretch}: converged {}, off by {miss:.1e}, {} Newton steps on {} choices of {} \
             steps, step error {:.2}",
            p.count(),
            r.converged,
            r.newton.iter().map(|n| n.scale.len()).sum::<usize>(),
            r.newton.len(),
            r.steps,
            r.step_error
        );
        assert!(r.converged && miss.abs() <= 1e-20);
    }
}

#[test]
fn period() {
    for count in [1, 3] {
        let p = Uniform {
            flow: Circle,
            count,
            closing: Closing::Negative,
        };
        check_period("circle", &p, |j| on_circle(j, count), PI);
        let p = Uniform {
            flow: Ring::new(16),
            count,
            closing: Closing::Negative,
        };
        check_period("ring", &p, |j| on_ring(16, j, count), ring_time());
    }
    // the whole period, closed on itself
    let p = Uniform {
        flow: Circle,
        count: 4,
        closing: Closing::Same,
    };
    check_period("circle, whole", &p, |j| on_circle(2 * j, 4), PI.mul_f(2.0));
}

/// max |F| after each Newton step from 1e-3 off the solution of loose steps, with the matrix of `set`'s equations
fn contraction(set: impl Fn(&mut ClosedOrbit<Uniform<Circle>>)) -> Vec<f64> {
    let p = Uniform {
        flow: Circle,
        count: 2,
        closing: Closing::Negative,
    };
    let loose = StepOpts {
        rtol: 1e-6,
        atol: 1e-8,
        ..StepOpts::default()
    };
    let start = pushed(&p, |j| on_circle(j, 2), PI, 1e-3, 1.001);
    let clean = ClosedOrbit::new(&p, &start, loose).unwrap();
    let mut wrong = ClosedOrbit::new(&p, &start, loose).unwrap();
    wrong.hold_steps(clean.steps().to_vec());
    set(&mut wrong);
    let mut z = ClosedOrbit::<Uniform<Circle>>::pack(&start);
    let opts = NewtonOpts {
        tol: 1e-28,
        max_iter: 4,
        ..NewtonOpts::default()
    };
    newton_with::<Double, _, _>(&clean, &mut z, &opts, |z| wrong.factors(z))
        .unwrap()
        .fnorm
}

#[test]
fn quadratic() {
    let c = contraction(|_| ());
    println!("max |F| {}", sci(&c));
    assert!(*c.last().unwrap() <= 1e-28);
}

/// the correction by elimination, with the matrix of `set`'s equations, against a dense LU: the difference over the size
fn off_dense(set: impl Fn(&mut ClosedOrbit<Uniform<Ring>>)) -> f64 {
    let p = Uniform {
        flow: Ring::new(8),
        count: 3,
        closing: Closing::Negative,
    };
    let start = pushed(&p, |j| on_ring(8, j, 3), ring_time(), 0.05, 1.02);
    let clean = ClosedOrbit::new(&p, &start, StepOpts::default()).unwrap();
    let mut o = ClosedOrbit::new(&p, &start, StepOpts::default()).unwrap();
    set(&mut o);
    let z = ClosedOrbit::<Uniform<Ring>>::pack(&start);
    let z: Vec<&[f64]> = z.iter().map(Vec::as_slice).collect();
    let r = clean.residual(&z, true).unwrap();
    let dz = o.factors(&z).unwrap().solve_neg(&r);
    let (mut c, ld) = clean.jacobian(&z, true).unwrap();
    let (lo, hi) = (c.pop().unwrap(), c.pop().unwrap());
    let mut x: Vec<DD> = r.iter().map(|&v| -v).collect();
    DDLu::factor(r.len(), ld, hi, lo, true).unwrap().solve(&mut x);
    apart(&dz, &x) / x.iter().fold(0.0f64, |a, v| a.max(v.hi.abs()))
}

#[test]
fn elimination() {
    let e = off_dense(|_| ());
    println!("elimination against dense {e:.1e}");
    assert!(e <= 1e-24);
}

/// the largest entry of a matrix, NaN when one is in either part
fn largest((hi, lo): &(Vec<f64>, Vec<f64>)) -> f64 {
    hi.iter().chain(lo).map(|v| v.abs()).fold(0.0, nan_max)
}

/// the largest entry of the four pieces' matrices on 32 points, and the steps
fn largest_entry(stable: f64) -> (f64, usize) {
    let ring = Ring::new(32);
    let s = Stepper::new(
        &ring,
        StepOpts {
            rtol: 1e-8,
            atol: 1e-10,
            stable,
            ..StepOpts::default()
        },
    );
    let t = ring_time() / f(4.0);
    (0..4).fold((0.0, 0), |(m, n), j| {
        let u = on_ring(32, j, 4);
        let p = s.evolve(&u, t).unwrap();
        let l = s.linearize(&u, t, &p.steps);
        (nan_max(m, largest(&l.by_start)), n + p.steps.count())
    })
}

#[test]
fn stiff() {
    let e = largest_entry(StepOpts::default().stable);
    println!("largest entry {:.2e} on {} steps", e.0, e.1);
    assert!(e.0 <= 10.0);
}

fn on_two_grids(j: usize) -> Vec<DD> {
    on_ring([8, 12][j % 2], j, 4)
}

#[test]
fn grids() {
    check_period("two grids", &Alternating::new(), on_two_grids, ring_time());
}

#[test]
fn control_grids() {
    let mut p = Alternating::new();
    for w in p.to_other.iter_mut().flatten() {
        *w = f(w.hi);
    }
    let (o, r) = solve(&p, &pushed(&p, on_two_grids, ring_time(), 0.05, 0.95), tight());
    let miss = (o.time - ring_time()).hi.abs();
    println!("weights in f64: converged {}, off by {miss:.1e}", r.converged);
    assert!(miss > 1e-20);
}

fn from_far(set: impl Fn(&mut ClosedOrbit<Uniform<Circle>>)) -> (bool, f64) {
    let p = Uniform {
        flow: Circle,
        count: 3,
        closing: Closing::Negative,
    };
    let at = |(r, a): (f64, i64)| {
        let (s, c) = sin_cos_pi(a, 24);
        vec![c.mul_f(r), s.mul_f(r)]
    };
    let start = Orbit {
        starts: [(1.35, 0), (0.7, 9), (1.25, 15)].map(at).to_vec(),
        time: PI.mul_f(0.8),
    };
    let mut o = ClosedOrbit::new(&p, &start, tight()).unwrap();
    set(&mut o);
    let (x, r) = o
        .run(
            &start,
            &OrbitOpts {
                steps: tight(),
                ..OrbitOpts::default()
            },
        )
        .unwrap();
    assert!(r.converged || !r.at_floor);
    (r.converged, (x.time - PI).hi.abs())
}

#[test]
fn far() {
    let (converged, miss) = from_far(|_| ());
    println!("from far: converged {converged}, off by {miss:.1e}");
    assert!(converged && miss <= 1e-20);
}

#[cfg(feature = "mutate")]
#[test]
fn control_far() {
    let (converged, miss) = from_far(|o| o.set_control(OrbitControl::PhaseKept));
    println!("phase kept: converged {converged}, off by {miss:.1e}");
    assert!(!converged);
}

/// a clock x' = 1, a mode u' = -u and a mode v' = -200 x^2 v, whose rate is zero at the start
struct Waking;

impl Flow for Waking {
    type Stage = (DD, DD);
    fn len(&self) -> usize {
        3
    }
    fn rhs(&self, u: &[DD]) -> (Vec<DD>, (DD, DD)) {
        (vec![DD::ONE, -u[1], u[0] * u[0] * u[2] * f(-200.0)], (u[0], u[2]))
    }
    fn tangent(&self, at: &(DD, DD), z: &[DV], w: usize, out: &mut [DV]) {
        let (x, v) = (DV::splat(at.0), DV::splat(at.1));
        for l in 0..w {
            out[l] = DV::zero();
            out[w + l] = -z[w + l];
            out[2 * w + l] = (x * x * z[2 * w + l] + (x * v * z[l]).mul_pwr2(2.0)) * DV::splat(f(-200.0));
        }
    }
}

/// the spectral radius met, and the largest factor by which one step multiplies v, whose flow only decays
fn woken(set: impl Fn(&mut Stepper<Waking>)) -> (f64, f64) {
    let mut s = Stepper::new(&Waking, StepOpts::default());
    set(&mut s);
    // at rest but for the clock, so that the error estimate leaves the steps free to grow
    let p = s.evolve(&[DD::ZERO; 3], DD::ONE).unwrap();
    let factor = |w: &[f64]| {
        let l = s.linearize(&[f(w[0]), DD::ZERO, DD::ZERO], f(w[1]) - f(w[0]), &Steps::uniform(1));
        l.by_start.0[8].abs()
    };
    let v = p.steps.ends().windows(2).map(factor).fold(0.0, nan_max);
    println!(
        "waking mode: radius {:.0}, {} steps, {} refused, factor {v:.1e}",
        p.radius,
        p.steps.count(),
        p.refused
    );
    (p.radius, v)
}

#[test]
fn waking() {
    let (radius, v) = woken(|_| ());
    assert!((190.0..210.0).contains(&radius) && v <= 1.0);
}

#[cfg(feature = "mutate")]
#[test]
fn control_waking() {
    for c in [FlowControl::RadiusUntraced, FlowControl::RadiusAtStart] {
        assert!(woken(|s| s.set_control(c)).1 > 1.0, "{c:?}");
    }
}

/// y' = a y
struct Growth(f64);

impl Flow for Growth {
    type Stage = ();
    fn len(&self) -> usize {
        1
    }
    fn rhs(&self, y: &[DD]) -> (Vec<DD>, ()) {
        (vec![y[0].mul_f(self.0)], ())
    }
    fn tangent(&self, _: &(), z: &[DV], w: usize, out: &mut [DV]) {
        for l in 0..w {
            out[l] = z[l].mul_f(self.0);
        }
    }
}

#[test]
fn units() {
    // y' = y over 1, and the same in a unit of time 2^-660 as long, whose squares underflow
    let unit = 2f64.powi(660);
    let steps = |a: f64, t: f64, stable: f64| {
        let o = StepOpts {
            first: t,
            stable,
            ..StepOpts::default()
        };
        Stepper::new(&Growth(a), o).evolve(&[DD::ONE], f(t)).unwrap()
    };
    for stable in [f64::INFINITY, 0.1] {
        let (a, b) = (steps(1.0, 1.0, stable), steps(1.0 / unit, unit, stable));
        println!("stable {stable}: {} and {} steps", a.steps.count(), b.steps.count());
        assert_eq!((a.end, a.steps), (b.end, b.steps));
    }
}

#[test]
fn run_settings() {
    let p = Uniform {
        flow: Circle,
        count: 2,
        closing: Closing::Negative,
    };
    let start = pushed(&p, |j| on_circle(j, 2), PI, 0.05, 0.95);
    let opts = OrbitOpts {
        steps: tight(),
        ..OrbitOpts::default()
    };
    let mut loose = ClosedOrbit::new(
        &p,
        &start,
        StepOpts {
            rtol: 1e-6,
            ..StepOpts::default()
        },
    )
    .unwrap();
    let miss = (loose.run(&start, &opts).unwrap().0.time - PI).hi.abs();
    println!("run with its own settings: off by {miss:.1e}");
    assert!(miss <= 1e-20);
}

#[test]
fn at_rest() {
    // every point returns to itself after no time, and the center is its own negative after any time
    let still = Uniform {
        flow: Circle,
        count: 1,
        closing: Closing::Same,
    };
    let center = Uniform {
        flow: Circle,
        count: 1,
        closing: Closing::Negative,
    };
    for (name, p, u, t) in [
        ("short time", &still, [1.35, 0.0], 0.01),
        ("near the center", &center, [0.05, 0.0], 3.0),
    ] {
        let start = Orbit {
            starts: vec![u.map(f).to_vec()],
            time: f(t),
        };
        match ClosedOrbit::solve(
            p,
            &start,
            &OrbitOpts {
                steps: tight(),
                ..OrbitOpts::default()
            },
        ) {
            Ok((o, r)) => {
                let radius = (o.starts[0][0] * o.starts[0][0] + o.starts[0][1] * o.starts[0][1])
                    .hi
                    .sqrt();
                println!(
                    "{name}: converged {}, time {:.1e}, radius {radius:.1e}",
                    r.converged, o.time.hi
                );
                assert!(!r.converged || ((radius - 1.0).abs() < 1e-15 && o.time.hi.abs() > 1.0));
            }
            Err(e) => println!("{name}: {e}"),
        }
    }
    let (o, _) = solve(&center, &pushed(&center, |_| on_circle(0, 1), PI, 0.05, 1.0), tight());
    let (again, r) = solve(&center, &o, tight());
    println!(
        "from the solution: converged {}, {} steps",
        r.converged,
        r.newton[0].scale.len()
    );
    assert!(r.converged && !r.at_rest && r.newton[0].scale.is_empty() && again.time == o.time);
}

#[test]
fn control_nan() {
    let nan = f(f64::NAN);
    for v in [[nan, DD::ONE, DD::ONE], [DD::ONE, DD::ONE, nan]] {
        assert!(apart(&v, &[DD::ONE; 3]).is_nan() && apart(&[DD::ONE; 3], &v).is_nan());
    }
    for at in [0, 3] {
        let (ones, mut hole) = (vec![1.0; 4], vec![1.0; 4]);
        hole[at] = f64::NAN;
        assert_eq!(largest(&(ones.clone(), ones.clone())), 1.0);
        assert!(largest(&(hole.clone(), ones.clone())).is_nan() && largest(&(ones, hole)).is_nan());
    }
}

/// y' = y^2, which leaves every bound at t = 1 / y(0)
struct Blowup;

impl Flow for Blowup {
    type Stage = DD;
    fn len(&self) -> usize {
        1
    }
    fn rhs(&self, y: &[DD]) -> (Vec<DD>, DD) {
        (vec![y[0] * y[0]], y[0])
    }
    fn tangent(&self, y: &DD, z: &[DV], w: usize, out: &mut [DV]) {
        for v in 0..w {
            out[v] = (DV::splat(*y) * z[v]).mul_pwr2(2.0);
        }
    }
}

#[test]
fn refusals() {
    let s = Stepper::new(&Blowup, StepOpts::default());
    match s.evolve(&[DD::ONE], f(2.0)) {
        Err(StepError::TooSmall(at) | StepError::TooMany(at)) => assert!((at - 0.5).abs() < 1e-3, "{at}"),
        r => panic!("{r:?}"),
    }
    assert_eq!(s.evolve(&[f(f64::NAN)], f(1.0)).unwrap_err(), StepError::Start);
    let few = Stepper::new(
        &Circle,
        StepOpts {
            max_steps: 3,
            ..StepOpts::default()
        },
    );
    assert!(matches!(
        few.evolve(&[DD::ONE, DD::ZERO], PI),
        Err(StepError::TooMany(_))
    ));
    let still = s.evolve(&[DD::ONE], DD::ZERO).unwrap();
    assert_eq!((still.end, still.steps.count()), (vec![DD::ONE], 1));
    // the exact solution 1 / (1 - t), to the tolerance, forward and back
    assert!((s.evolve(&[DD::ONE], f(-1.0)).unwrap().end[0] - f(0.5)).hi.abs() < 1e-10);
    assert!((s.evolve(&[DD::ONE], f(0.5)).unwrap().end[0] - f(2.0)).hi.abs() < 1e-10);

    let p = Uniform {
        flow: Circle,
        count: 3,
        closing: Closing::Negative,
    };
    let start = pushed(&p, |j| on_circle(j, 3), PI, 0.05, 0.95);
    let short = Orbit {
        starts: start.starts[..2].to_vec(),
        time: PI,
    };
    assert!(ClosedOrbit::new(&p, &short, StepOpts::default()).is_err());
    let rest = Uniform {
        flow: Blowup,
        count: 1,
        closing: Closing::Same,
    };
    let zero = Orbit {
        starts: vec![vec![DD::ZERO]],
        time: DD::ONE,
    };
    assert!(ClosedOrbit::new(&rest, &zero, StepOpts::default()).is_err());
    let one = OrbitOpts {
        rounds: 1,
        ..OrbitOpts::default()
    };
    assert!(!ClosedOrbit::solve(&p, &start, &one).unwrap().1.converged);
}

/// the Newton matrices formed and the error of the time, from a start on each side, for both systems
fn matrices(each: bool) -> Vec<(usize, f64)> {
    fn of<P: Pieces>(p: &P, exact: impl Fn(usize) -> Vec<DD> + Copy, time: DD, each: bool) -> Vec<(usize, f64)> {
        let side = |(off, stretch): (f64, f64)| {
            let start = pushed(p, exact, time, off, stretch);
            #[allow(unused_mut)]
            let mut o = ClosedOrbit::new(p, &start, tight()).unwrap();
            #[cfg(feature = "mutate")]
            if each {
                o.set_control(OrbitControl::MatrixEach);
            }
            assert!(cfg!(feature = "mutate") || !each);
            let (x, r) = o
                .run(
                    &start,
                    &OrbitOpts {
                        steps: tight(),
                        ..OrbitOpts::default()
                    },
                )
                .unwrap();
            assert!(r.converged);
            println!(
                "{} matrices for {} steps",
                r.matrices,
                r.newton.iter().map(|n| n.scale.len()).sum::<usize>()
            );
            (r.matrices, (x.time - time).hi.abs())
        };
        [(0.05, 0.95), (-0.05, 1.05)].map(side).to_vec()
    }
    let circle = Uniform {
        flow: Circle,
        count: 3,
        closing: Closing::Negative,
    };
    let ring = Uniform {
        flow: Ring::new(8),
        count: 2,
        closing: Closing::Negative,
    };
    let mut all = of(&circle, |j| on_circle(j, 3), PI, each);
    all.extend(of(&ring, |j| on_ring(8, j, 2), ring_time(), each));
    all
}

#[test]
fn reuse() {
    assert!(matrices(false).iter().all(|&(n, miss)| n <= 3 && miss <= 1e-20));
}

#[cfg(feature = "mutate")]
#[test]
fn control_reuse() {
    assert!(matrices(true).iter().all(|&(n, _)| n > 3));
}

/// a run with the default tolerances and one with none: their reports and the error of the second one's time
fn to_floor<P: Pieces>(
    p: &P,
    start: &Orbit,
    time: DD,
    set: impl Fn(&mut OrbitOpts, &mut ClosedOrbit<P>),
) -> (OrbitReport, OrbitReport, f64) {
    let opts = OrbitOpts {
        steps: tight(),
        ..OrbitOpts::default()
    };
    let mut none = opts;
    (none.newton.tol, none.newton.tol_dz) = (0.0, 0.0);
    let mut o = ClosedOrbit::new(p, start, tight()).unwrap();
    let usual = o.run(start, &opts).unwrap().1;
    set(&mut none, &mut o);
    let (x, r) = o.run(start, &none).unwrap();
    let miss = (x.time - time).hi.abs();
    println!(
        "no tolerance: converged {}, at the floor {}, correction {:.1e}, {} matrices (usually {}), off by {miss:.1e}",
        r.converged, r.at_floor, r.correction, r.matrices, usual.matrices
    );
    (usual, r, miss)
}

fn circle_to_floor(set: impl Fn(&mut OrbitOpts, &mut ClosedOrbit<Uniform<Circle>>)) -> (OrbitReport, OrbitReport, f64) {
    let p = Uniform {
        flow: Circle,
        count: 3,
        closing: Closing::Negative,
    };
    to_floor(&p, &pushed(&p, |j| on_circle(j, 3), PI, 0.05, 0.95), PI, set)
}

#[test]
fn floor() {
    let p = Uniform {
        flow: Ring::new(8),
        count: 2,
        closing: Closing::Negative,
    };
    let ring = to_floor(
        &p,
        &pushed(&p, |j| on_ring(8, j, 2), ring_time(), 0.05, 0.95),
        ring_time(),
        |_, _| (),
    );
    for (usual, r, miss) in [circle_to_floor(|_, _| ()), ring] {
        assert!(usual.converged && !usual.at_floor);
        assert!(r.converged && r.at_floor && r.correction <= 1e-27 && r.step_error < 2.0);
        assert!(miss <= 1e-20 && r.matrices <= usual.matrices);
    }
}

/// a run cut short after any number of steps is at the floor only when it is
#[test]
fn floor_cut_short() {
    let p = Uniform {
        flow: Ring::new(8),
        count: 2,
        closing: Closing::Negative,
    };
    let start = pushed(&p, |j| on_ring(8, j, 2), ring_time(), 0.05, 0.95);
    let mut falling = 0;
    for steps in 1..=16 {
        for cut in [0.0, 10.0] {
            let (_, r, _) = to_floor(&p, &start, ring_time(), |o, _| {
                (o.newton.max_iter, o.newton.floor_cut) = (steps, cut);
            });
            assert!(!r.at_floor || r.correction <= 1e-27, "{steps} steps");
            falling += usize::from(!r.at_floor && r.correction <= 1e-12);
        }
    }
    assert!(falling > 0, "no run was cut short below 1e-12");
}

/// from an orbit that is already at the floor: still found, for one matrix
#[test]
fn floor_from_the_floor() {
    let p = Uniform {
        flow: Circle,
        count: 3,
        closing: Closing::Negative,
    };
    let mut none = OrbitOpts {
        steps: tight(),
        ..OrbitOpts::default()
    };
    (none.newton.tol, none.newton.tol_dz) = (0.0, 0.0);
    let (found, _) = ClosedOrbit::solve(&p, &pushed(&p, |j| on_circle(j, 3), PI, 0.05, 0.95), &none).unwrap();
    let (again, r) = ClosedOrbit::solve(&p, &found, &none).unwrap();
    println!(
        "again: converged {}, at the floor {}, {} matrices",
        r.converged, r.at_floor, r.matrices
    );
    assert!(r.converged && r.at_floor && r.matrices <= 1 && (again.time - PI).hi.abs() <= 1e-20);
}

#[test]
fn control_floor() {
    // a step that cuts max |F| by less than 1e9 taken for the floor: it is called one, and misses the time
    let (_, r, miss) = circle_to_floor(|o, _| (o.newton.floor_dz, o.newton.floor_cut) = (1e-5, 1e9));
    assert!(r.at_floor && miss > 1e-20);
}

#[cfg(feature = "mutate")]
#[test]
fn control_floor_matrices() {
    let (usual, r, _) = circle_to_floor(|_, o| o.set_control(OrbitControl::MatrixEach));
    assert!(r.matrices > usual.matrices);
}

/// y' = a, whatever y is
struct Drift(f64);

impl Flow for Drift {
    type Stage = ();
    fn len(&self) -> usize {
        1
    }
    fn rhs(&self, _: &[DD]) -> (Vec<DD>, ()) {
        (vec![f(self.0)], ())
    }
    fn tangent(&self, _: &(), _: &[DV], w: usize, out: &mut [DV]) {
        out[..w].fill(DV::zero());
    }
}

#[test]
fn extremes() {
    // the phase condition at the ends of the range of f64, where the inverse of the speed is none
    for speed in [2f64.powi(-1074), 2f64.powi(-1024), 1.0, 2f64.powi(1023)] {
        let p = Uniform {
            flow: Drift(speed),
            count: 1,
            closing: Closing::Same,
        };
        let still = Orbit {
            starts: vec![vec![DD::ONE]],
            time: DD::ZERO,
        };
        let o = ClosedOrbit::new(&p, &still, StepOpts::default()).unwrap();
        let z = ClosedOrbit::<Uniform<Drift>>::pack(&still);
        let (mut c, ld) = o.jacobian(&[&z[0], &z[1]], false).unwrap();
        let row = c.swap_remove(0)[1];
        println!("speed {speed:.1e}: phase row {row:.1e}");
        assert!(ld == 8 && row.is_normal() && o.residual(&[&z[0], &z[1]], false).unwrap()[1] == DD::ZERO);
    }
}

/// the largest difference of a solve with the transposed matrix from the dense Jacobian's, over the solution's size
fn off_transposed<P: Pieces>(p: &P, at: &Orbit, transposed: bool) -> f64 {
    let o = ClosedOrbit::new(p, at, StepOpts::default()).unwrap();
    let z = ClosedOrbit::<P>::pack(at);
    let z = [&z[0][..], &z[1][..]];
    let (c, ld) = o.jacobian(&z, false).unwrap();
    let n = c[0].len() / ld;
    let b: Vec<DD> = (0..n)
        .map(|i| f(1.0 + (7 * i % 5) as f64) / f(3.0 + i as f64))
        .collect();
    let (mut hi, mut lo) = (vec![0.0; ld * n], vec![0.0; ld * n]);
    for i in 0..n {
        for j in 0..n {
            (hi[i * ld + j], lo[i * ld + j]) = (c[0][j * ld + i], c[1][j * ld + i]);
        }
    }
    let mut want = b.clone();
    DDLu::factor(n, ld, hi, lo, false).unwrap().solve(&mut want);
    let m = o.factors(&z).unwrap();
    let got = if transposed { m.solve_t(&b) } else { m.solve(&b) };
    apart(&got, &want) / want.iter().fold(0.0, |a, v| nan_max(a, v.hi.abs()))
}

#[test]
fn transposed() {
    let ring = Uniform {
        flow: Ring::new(8),
        count: 3,
        closing: Closing::Negative,
    };
    let start = pushed(&ring, |j| on_ring(8, j, 3), ring_time(), 0.05, 0.95);
    let (off, wrong) = (
        off_transposed(&ring, &start, true),
        off_transposed(&ring, &start, false),
    );
    let two = Alternating::new();
    let grids = off_transposed(&two, &pushed(&two, on_two_grids, ring_time(), 0.05, 0.95), true);
    println!("transposed: off by {off:.1e}, on two grids {grids:.1e}, not transposed {wrong:.1e}");
    assert!(off <= 1e-24 && grids <= 1e-24);
    assert!(wrong > 1e-24);
}

/// the circle r = 1 at the angular speed 1 + a, with a' = -e a
struct Loose(f64);

impl Flow for Loose {
    type Stage = [DD; 3];
    fn len(&self) -> usize {
        3
    }
    fn rhs(&self, u: &[DD]) -> (Vec<DD>, [DD; 3]) {
        let (x, y, a) = (u[0], u[1], u[2]);
        let (s, w) = (DD::ONE - x * x - y * y, DD::ONE + a);
        (vec![x * s - y * w, y * s + x * w, a.mul_f(-self.0)], [x, y, a])
    }
    fn tangent(&self, at: &[DD; 3], z: &[DV], w: usize, out: &mut [DV]) {
        let [x, y, a] = at.map(DV::splat);
        let one = DV::splat(DD::ONE);
        let (s, speed) = (one - x * x - y * y, one + a);
        for v in 0..w {
            let (dx, dy, da) = (z[v], z[w + v], z[2 * w + v]);
            let ds = (x * dx + y * dy).mul_pwr2(-2.0);
            out[v] = dx * s + x * ds - dy * speed - y * da;
            out[w + v] = dy * s + y * ds + dx * speed + x * da;
            out[2 * w + v] = da * DV::splat(f(-self.0));
        }
    }
}

/// a matrix whose solves with its transpose are those with itself
struct Untransposed(Condensed);

impl Inverse<Double> for Untransposed {
    fn order(&self) -> usize {
        self.0.order()
    }
    fn solve(&self, b: &[DD]) -> Vec<DD> {
        self.0.solve(b)
    }
    fn solve_t(&self, b: &[DD]) -> Vec<DD> {
        self.0.solve(b)
    }
}

#[test]
fn time_drift() {
    let of = |e: f64| Uniform {
        flow: Loose(e),
        count: 3,
        closing: Closing::Same,
    };
    let at = |j: usize, a: f64| {
        let (s, c) = sin_cos_pi(2 * j as i64, 3);
        vec![c, s, f(a)]
    };
    let orbit = |a: f64| Orbit {
        starts: (0..3).map(|j| at(j, a)).collect(),
        time: PI.mul_f(2.0) / f(1.0 + a),
    };
    let drift = |e: f64| {
        let p = of(e);
        let o = ClosedOrbit::new(&p, &orbit(0.0), tight()).unwrap();
        o.time_drift(&orbit(0.0), 2).unwrap()
    };
    let (d, pairs) = drift(1e-8);
    let want = 3f64.sqrt() / 1e-8;
    println!(
        "drift {d:?}, sigma {:.2e}; at e = 1 {:?}",
        pairs.sigma[0].hi,
        drift(1.0).0
    );
    let planted = |d: &TimeDrift| (d.most / want - 1.0).abs() <= 1e-6 && (d.along[0] / want - 1.0).abs() <= 1e-6;
    assert!(planted(&d));
    // the same from the matrix taken for its transpose, and for the unknown before the time
    let p = of(1e-8);
    let z = ClosedOrbit::<Uniform<Loose>>::pack(&orbit(0.0));
    let o = ClosedOrbit::new(&p, &orbit(0.0), tight()).unwrap();
    let m = o.factors(&[&z[0], &z[1]]).unwrap();
    let unit = |k: usize| (0..10).map(|i| f(if i == k { 1.0 } else { 0.0 })).collect::<Vec<_>>();
    assert!(planted(&pairs.drift(&m, &unit(9))) && !planted(&pairs.drift(&m, &unit(8))));
    let turned = Untransposed(m);
    assert!(!planted(&weak_pairs(&turned, 2, 8, 1).drift(&turned, &unit(9))));
    assert!(drift(1.0).0.most < 10.0);
    // what the number warns of: a solve that ends at a small residual, with the time off
    let p = of(1e-8);
    let mut opts = OrbitOpts {
        steps: tight(),
        ..OrbitOpts::default()
    };
    opts.newton.tol = 1e-12;
    let (x, r) = ClosedOrbit::solve(&p, &orbit(1e-5), &opts).unwrap();
    let miss = (x.time - PI.mul_f(2.0)).hi.abs();
    let left = r.newton.last().unwrap().fnorm.last().copied().unwrap();
    println!(
        "residual {left:.1e}, the time off by {miss:.1e}, the drift allows {:.1e}",
        left * d.most
    );
    let bounds = |d: &TimeDrift| miss <= 3.0 * left * d.most;
    assert!(left <= 1e-12 && miss > 1e-6 && bounds(&d) && !bounds(&drift(1.0).0));
    assert!(ClosedOrbit::new(&p, &orbit(0.0), tight())
        .unwrap()
        .time_drift(&orbit(0.0), 11)
        .is_err());
}

#[test]
fn damping() {
    let p = Uniform {
        flow: Circle,
        count: 1,
        closing: Closing::Negative,
    };
    let start = pushed(&p, |_| on_circle(0, 1), PI, 0.05, 1.0);
    for rule in [Damping::Residual, Damping::Armijo, Damping::Own] {
        let mut o = OrbitOpts::default();
        o.newton.damping = rule;
        assert!(ClosedOrbit::solve(&p, &start, &o).unwrap_err().contains("Correction"));
    }
}

#[test]
fn control_steps() {
    // too few steps, and a loose tolerance
    let s = Stepper::new(&Circle, StepOpts::default());
    let e = s.step_error(&[DD::ONE, DD::ZERO], PI, &Steps::uniform(4));
    let loose = Stepper::new(
        &Blowup,
        StepOpts {
            rtol: 1e-4,
            atol: 1e-4,
            ..StepOpts::default()
        },
    );
    let end = |t: f64, exact: f64| (loose.evolve(&[DD::ONE], f(t)).unwrap().end[0] - f(exact)).hi.abs();
    let (ahead, back) = (end(0.5, 2.0), end(-1.0, 0.5));
    println!("step error of 4 steps {e:.1e}; loose steps miss by {ahead:.1e} and {back:.1e}");
    assert!(e > 1.0 && ahead > 1e-10 && back > 1e-10);
}

/// y_i' = -2^1023 y_i for 101 unknowns
struct Fastest;

impl Flow for Fastest {
    type Stage = ();
    fn len(&self) -> usize {
        101
    }
    fn rhs(&self, y: &[DD]) -> (Vec<DD>, ()) {
        (y.iter().map(|y| y.mul_pwr2(-(2f64.powi(1023)))).collect(), ())
    }
    fn tangent(&self, _: &(), z: &[DV], _: usize, out: &mut [DV]) {
        for (out, z) in out.iter_mut().zip(z) {
            *out = z.mul_pwr2(-(2f64.powi(1023)));
        }
    }
}

/// the spectral radius of `Fastest` over its rate, None when no step is found, and where a run of one step allowed with
/// an error estimate whose square does not fit stands after it
fn at_overflow(c: impl Fn(&mut Stepper<Fastest>), d: impl Fn(&mut Stepper<Growth>)) -> (Option<f64>, StepError) {
    let mut s = Stepper::new(&Fastest, StepOpts::default());
    c(&mut s);
    let p = s.evolve(&[DD::ZERO; 101], f(2f64.powi(-1022)));
    let o = StepOpts {
        rtol: 0.0,
        atol: 1e-165,
        stable: f64::INFINITY,
        max_steps: 1,
        ..StepOpts::default()
    };
    let growth = Growth(1.0);
    let mut g = Stepper::new(&growth, o);
    d(&mut g);
    let r = (
        p.ok().map(|p| p.radius / 2f64.powi(1023)),
        g.evolve(&[DD::ONE], DD::ONE).unwrap_err(),
    );
    println!("fastest: {:?} of its rate; atol 1e-165: {:?}", r.0, r.1);
    r
}

#[test]
fn overflows() {
    let (radius, refused) = at_overflow(|_| (), |_| ());
    assert!((radius.unwrap() - 1.0).abs() < 1e-12);
    assert_eq!(refused, StepError::TooMany(0.0));
}

#[cfg(feature = "mutate")]
#[test]
fn control_overflows() {
    let (radius, taken) = at_overflow(
        |s| s.set_control(FlowControl::RadiusUnscaled),
        |s| s.set_control(FlowControl::ErrorUnbounded),
    );
    assert!(radius.is_none_or(|r| (r - 1.0).abs() > 1e-12));
    assert_ne!(taken, StepError::TooMany(0.0));
}

/// `Circle` in a unit of length 2^100 times as long
struct Small;

const UNIT: f64 = (1u128 << 100) as f64;

impl Flow for Small {
    type Stage = [DD; 6];
    fn len(&self) -> usize {
        2
    }
    fn rhs(&self, u: &[DD]) -> (Vec<DD>, [DD; 6]) {
        let (out, at) = Circle.rhs(&[u[0].mul_pwr2(UNIT), u[1].mul_pwr2(UNIT)]);
        (out.iter().map(|v| v.mul_pwr2(1.0 / UNIT)).collect(), at)
    }
    fn tangent(&self, at: &[DD; 6], z: &[DV], w: usize, out: &mut [DV]) {
        Circle.tangent(at, z, w, out)
    }
}

/// whether the small circle is found, whether it is taken for one at rest, and by how much its time is off
fn small(set: impl Fn(&mut ClosedOrbit<Uniform<Small>>)) -> (bool, bool, f64) {
    let p = Uniform {
        flow: Small,
        count: 2,
        closing: Closing::Negative,
    };
    let exact = |j: usize| on_circle(j, 2).iter().map(|v| v.mul_pwr2(1.0 / UNIT)).collect();
    let steps = StepOpts {
        rtol: 1e-22,
        atol: 1e-24 / UNIT,
        ..StepOpts::default()
    };
    let mut opts = OrbitOpts {
        steps,
        ..OrbitOpts::default()
    };
    (opts.newton.tol, opts.newton.scaling) = (0.0, Scaling::Iterates { floor: 1e-3 / UNIT });
    let start = pushed(&p, exact, PI, 0.05, 0.95);
    let mut o = ClosedOrbit::new(&p, &start, steps).unwrap();
    set(&mut o);
    let (x, r) = o.run(&start, &opts).unwrap();
    let miss = (x.time - PI).hi.abs();
    println!(
        "small orbit: converged {}, at rest {}, off by {miss:.1e}",
        r.converged, r.at_rest
    );
    (r.converged, r.at_rest, miss)
}

#[test]
fn small_orbit() {
    let (converged, at_rest, miss) = small(|_| ());
    assert!(converged && !at_rest && miss <= 1e-20);
}

#[cfg(feature = "mutate")]
#[test]
fn control_small_orbit() {
    let (converged, at_rest, _) = small(|o| o.set_control(OrbitControl::RestUnweighted));
    assert!(!converged && at_rest);
}

fn digest(v: impl Iterator<Item = DD>) -> u64 {
    v.flat_map(|v| [v.hi, v.lo])
        .flat_map(|x| x.to_bits().to_le_bytes())
        .fold(0xcbf29ce484222325, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
}

#[test]
fn bits() {
    let p = Uniform {
        flow: Ring::new(8),
        count: 2,
        closing: Closing::Negative,
    };
    let start = pushed(&p, |j| on_ring(8, j, 2), ring_time(), 0.05, 0.95);
    let (o, r) = solve(&p, &start, StepOpts::default());
    assert!(r.converged);
    let d = digest(o.starts.into_iter().flatten().chain([o.time]));
    println!("digest {d:#018x}");
    assert_eq!(d, 0x589285dba463c576);
}

#[cfg(feature = "mutate")]
#[test]
fn control_order() {
    for c in [FlowControl::CoefficientsF64, FlowControl::LengthF64] {
        let e = circle_error(4096, |s| s.set_control(c));
        println!("{c:?}: error {e:.1e} at 4096 steps");
        assert!(e > 1e-25);
    }
}

#[cfg(feature = "mutate")]
#[test]
fn control_replay() {
    let ring = Ring::new(16);
    let mut s = Stepper::new(&ring, StepOpts::default());
    let u = Ring::wave(16, 1.07);
    let p = s.evolve(&u, ring_time()).unwrap();
    s.set_control(FlowControl::LengthF64);
    assert_ne!(p.end, s.replay(&u, ring_time(), &p.steps));
}

#[cfg(feature = "mutate")]
#[test]
fn control_derivatives() {
    let first = |s: &mut Stepper<Circle>| s.set_control(FlowControl::FirstStage);
    let a = off_differences(&Circle, &[f(0.9), f(0.3)], f(1.25), first);
    let b = off_differences(&Circle, &[f(0.9), f(0.3)], f(1.25), |s| {
        s.set_control(FlowControl::NoTimeColumn)
    });
    println!("first stage {}, no time column {}", sci(&[a.0, a.1]), sci(&[b.0, b.1]));
    assert!(a.0 > 1e-16 && b.1 > 1e-16);
    assert!(b.0 <= 1e-16, "the control reaches the time's column alone");
}

#[cfg(feature = "mutate")]
#[test]
fn control_period() {
    let p = Uniform {
        flow: Circle,
        count: 3,
        closing: Closing::Negative,
    };
    let start = pushed(&p, |j| on_circle(j, 3), PI, 0.05, 0.95);
    for c in [FlowControl::CoefficientsF64, FlowControl::LengthF64] {
        let mut o = ClosedOrbit::new(&p, &start, tight()).unwrap();
        o.set_flow_control(c);
        let (o, r) = o
            .run(
                &start,
                &OrbitOpts {
                    steps: tight(),
                    ..OrbitOpts::default()
                },
            )
            .unwrap();
        let miss = (o.time - PI).hi.abs();
        println!("{c:?}: converged {}, off by {miss:.1e}", r.converged);
        assert!(miss > 1e-20);
    }
}

#[cfg(feature = "mutate")]
#[test]
fn control_quadratic() {
    let a = contraction(|o| o.set_flow_control(FlowControl::FirstStage));
    let b = contraction(|o| o.set_control(OrbitControl::TangentUnjoined));
    println!("first stage {}, unjoined {}", sci(&a), sci(&b));
    assert!(*a.last().unwrap() > 1e-28 && *b.last().unwrap() > 1e-28);
}

#[cfg(feature = "mutate")]
#[test]
fn control_elimination() {
    let e = off_dense(|o| o.set_control(OrbitControl::TangentUnjoined));
    println!("unjoined: {e:.1e}");
    assert!(e > 1e-24);
}

#[cfg(feature = "mutate")]
#[test]
fn control_stiff() {
    let e = largest_entry(f64::INFINITY);
    println!("steps by the error alone: largest entry {:.2e} on {} steps", e.0, e.1);
    assert!(e.0 > 100.0);
}
