//! Explicit steps of an autonomous system y' = f(y) in double-double, with the exact linearization of the steps.
//!
//! The method is DOP853, of order 8 in 12 stages with an error estimate from two embedded methods (Hairer, Norsett and
//! Wanner, Solving Ordinary Differential Equations I, 2nd ed., Springer 1993, section II.10), with coefficients that
//! meet the order conditions beyond double-double. It suits systems too large or too coupled for a Taylor recursion,
//! such as a partial differential equation on a grid whose right-hand side solves a constraint.
//!
//! [`Stepper::evolve`] chooses the steps by the error estimate and returns them as [`Steps`], fractions of the time.
//! [`Stepper::replay`] takes given steps, and [`Stepper::linearize`] differentiates them: with the steps held, the end
//! is a smooth function of the start and of the time, and the matrix is its exact derivative, not that of the flow the
//! steps approximate. Newton's method then converges quadratically at any step tolerance.
//!
//! **The steps are also bounded by the spectral radius of f'** ([`StepOpts::stable`]). Steps chosen by the error alone
//! settle at the edge of the method's stability on a stiff system. The solution shows nothing there, since the error
//! estimate holds it, but the linearization has no such guard: the fast modes, which decay in the flow, grow in the
//! matrix of the steps, and its entries reach many orders of magnitude.
mod dop853;

use crate::bits::{ilog2, pow2};
#[cfg(feature = "mutate")]
use crate::control::FlowControl;
use crate::lane::DV;
use dop853::{A, B, E3, E5};
use multidouble::dd::{DdAcc, DD};
use multidouble::native::{DDotAcc, V8};
use multisolver::prec::nan_max;
use rayon::prelude::*;

const STAGES: usize = 12;
/// vectors of eight tangents carried together
const WIDTH: usize = 6;

/// An autonomous system y' = f(y) with its linearization
pub trait Flow: Sync {
    /// what the linearization reads of one evaluation of f: the products and factors formed there
    type Stage: Send + Sync;
    /// the number of unknowns
    fn len(&self) -> usize;
    /// whether the system has no unknowns
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// f(y), and what `tangent` needs of it
    fn rhs(&self, y: &[DD]) -> (Vec<DD>, Self::Stage);
    /// out = f'(y) z at the y of `at`, for w vectors of eight tangents each: entry i of vector v is `z[i * w + v]`, and
    /// the same place of `out`. Every entry of `out` is to be written.
    fn tangent(&self, at: &Self::Stage, z: &[DV], w: usize, out: &mut [DV]);
}

/// How [`Stepper::evolve`] chooses its steps
#[derive(Clone, Copy, Debug)]
pub struct StepOpts {
    /// the error allowed per step, relative to |y_i| (default 1e-12)
    pub rtol: f64,
    /// the error allowed per step, absolute (default 1e-14)
    pub atol: f64,
    /// The largest step times the spectral radius of f' at its start, estimated by power iteration (default 5; the method's
    /// interval of stability on the negative real axis ends near 6). A step is refused when its length times the radius
    /// at its end exceeds 1.2 of this. Infinity leaves the steps to the error alone.
    /// Where this bound sets the steps, a smaller `rtol` does not make them shorter: halve the bound to see their error.
    pub stable: f64,
    /// the first step tried (default 0.01)
    pub first: f64,
    /// a step whose result exceeds this in max |y_i| is refused (default infinity)
    pub bound: f64,
    /// steps at most, the refused ones included (default 20000)
    pub max_steps: usize,
}

impl Default for StepOpts {
    fn default() -> Self {
        StepOpts {
            rtol: 1e-12,
            atol: 1e-14,
            stable: 5.0,
            first: 0.01,
            bound: f64::INFINITY,
            max_steps: 20000,
        }
    }
}

/// Why [`Stepper::evolve`] stopped short of the end
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StepError {
    /// f is not finite at the start
    Start,
    /// the step fell below 1e-13 of the time at this fraction of it: the solution leaves every bound there
    TooSmall(f64),
    /// `max_steps` taken, at this fraction of the time
    TooMany(f64),
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            StepError::Start => write!(f, "the right-hand side is not finite at the start"),
            StepError::TooSmall(s) => write!(f, "the step vanishes at {s:.6} of the time"),
            StepError::TooMany(s) => write!(f, "too many steps, at {s:.6} of the time"),
        }
    }
}

impl std::error::Error for StepError {}

/// The ends of the steps as fractions of the time, 0 first and 1 last, increasing. A step's length is the exact
/// difference of two of them times the time, so that the steps add up to it.
#[derive(Clone, Debug, PartialEq)]
pub struct Steps(Vec<f64>);

impl Steps {
    /// n equal steps
    pub fn uniform(n: usize) -> Self {
        assert!(n > 0, "Steps::uniform: no steps");
        Steps((0..=n).map(|i| i as f64 / n as f64).collect())
    }
    /// The steps between the given fractions of the time, which start at 0, end at 1 and increase
    pub fn new(ends: Vec<f64>) -> Self {
        assert!(
            ends.first() == Some(&0.0) && ends.last() == Some(&1.0) && ends.windows(2).all(|w| w[0] < w[1]),
            "Steps::new: the fractions must run from 0 to 1 and increase"
        );
        Steps(ends)
    }
    /// the number of steps
    pub fn count(&self) -> usize {
        self.0.len() - 1
    }
    /// the ends of the steps, 0 and 1 included
    pub fn ends(&self) -> &[f64] {
        &self.0
    }
    fn fractions(&self) -> impl Iterator<Item = DD> + '_ {
        self.0.windows(2).map(|w| DD::from_f64(w[1]) - DD::from_f64(w[0]))
    }
}

/// What [`Stepper::evolve`] returns
#[derive(Clone, Debug)]
pub struct Path {
    pub end: Vec<DD>,
    pub steps: Steps,
    /// the steps tried and refused
    pub refused: usize,
    /// the largest spectral radius met (0 with [`StepOpts::stable`] infinite)
    pub radius: f64,
}

/// The end of given steps and its derivatives
#[derive(Clone, Debug)]
pub struct Linear {
    pub end: Vec<DD>,
    /// d end / d start, row-major, the hi and the lo parts
    pub by_start: (Vec<f64>, Vec<f64>),
    /// d end / d time
    pub by_time: Vec<DD>,
}

/// The stepper of one flow
pub struct Stepper<'a, F: Flow> {
    flow: &'a F,
    pub opts: StepOpts,
    #[cfg(feature = "mutate")]
    control: FlowControl,
}

struct Stages<S> {
    end: Vec<DD>,
    k: Vec<Vec<DD>>,
    at: Vec<S>,
}

fn largest(y: &[DD]) -> f64 {
    y.iter().fold(0.0, |a: f64, v| {
        if v.hi.is_finite() {
            a.max(v.hi.abs())
        } else {
            f64::INFINITY
        }
    })
}

/// y + dt sum_j c_j k_j
fn combine(y: &[DD], k: &[Vec<DD>], c: &[DD], dt: DD) -> Vec<DD> {
    let c: Vec<DD> = c.iter().map(|&c| c * dt).collect();
    (0..y.len())
        .map(|i| {
            let mut s = DdAcc::zero().add(y[i]);
            for (k, &c) in k.iter().zip(&c) {
                if c.hi != 0.0 {
                    s = s.add_prod(k[i], c);
                }
            }
            s.finish()
        })
        .collect()
}

impl<'a, F: Flow> Stepper<'a, F> {
    pub fn new(flow: &'a F, opts: StepOpts) -> Self {
        Stepper {
            flow,
            opts,
            #[cfg(feature = "mutate")]
            control: FlowControl::None,
        }
    }

    /// make a deliberate error, for the controls of the checks
    #[cfg(feature = "mutate")]
    pub fn set_control(&mut self, c: FlowControl) {
        self.control = c;
    }

    #[cfg(feature = "mutate")]
    fn is(&self, c: FlowControl) -> bool {
        self.control == c
    }

    fn trusts_start(&self) -> bool {
        #[cfg(feature = "mutate")]
        return self.is(FlowControl::RadiusAtStart);
        #[cfg(not(feature = "mutate"))]
        false
    }

    fn coefficients(&self, c: &[DD]) -> Vec<DD> {
        #[cfg(feature = "mutate")]
        if self.is(FlowControl::CoefficientsF64) {
            return c.iter().map(|c| DD::from_f64(c.hi)).collect();
        }
        c.to_vec()
    }

    fn length(&self, fraction: DD, t: DD) -> DD {
        #[cfg(feature = "mutate")]
        if self.is(FlowControl::LengthF64) {
            return DD::from_f64(fraction.hi * t.hi);
        }
        fraction * t
    }

    fn step(&self, y: &[DD], first: Option<Vec<DD>>, dt: DD, keep: bool) -> Stages<F::Stage> {
        let mut k: Vec<Vec<DD>> = Vec::with_capacity(STAGES + 1);
        let mut at = Vec::new();
        k.extend(first);
        for i in k.len()..STAGES {
            let (f, s) = if i == 0 {
                self.flow.rhs(y)
            } else {
                self.flow.rhs(&combine(y, &k, &self.coefficients(&A[i][..i]), dt))
            };
            k.push(f);
            if keep {
                at.push(s);
            }
        }
        Stages {
            end: combine(y, &k, &self.coefficients(&B), dt),
            k,
            at,
        }
    }

    fn unscaled(&self) -> bool {
        #[cfg(feature = "mutate")]
        return self.is(FlowControl::RadiusUnscaled);
        #[cfg(not(feature = "mutate"))]
        false
    }

    fn reads_overflow(&self) -> bool {
        #[cfg(feature = "mutate")]
        return self.is(FlowControl::ErrorUnbounded);
        #[cfg(not(feature = "mutate"))]
        false
    }

    /// Scale each of the eight vectors to norm 1, and return the norms they had: a first scaling by a power of two keeps the
    /// squares in range
    fn unit(&self, z: &mut [DV]) -> [f64; 8] {
        let first: [f64; 8] = std::array::from_fn(|l| {
            let m = z.iter().fold(0.0, |m, v| nan_max(m, v.lane(l).hi.abs()));
            if m > 0.0 && m.is_finite() && !self.unscaled() {
                pow2(-ilog2(m).clamp(-1022, 1022))
            } else {
                1.0
            }
        });
        let by = V8::load(&first);
        let mut sums = [0.0f64; 8];
        for z in z.iter_mut() {
            *z = z.mul_v(by);
            for (l, s) in sums.iter_mut().enumerate() {
                *s += z.lane(l).hi * z.lane(l).hi;
            }
        }
        let norms = sums.map(f64::sqrt);
        let by = V8::load(&norms.map(|n| if n > 0.0 { 1.0 / n } else { 0.0 }));
        for z in z.iter_mut() {
            *z = z.mul_v(by);
        }
        std::array::from_fn(|l| norms[l] / first[l])
    }

    /// The spectral radius of f'(y) by `rounds` of power iteration on eight vectors, which stay in z for the next call:
    /// the largest growth of any of them over the later half. Each call mixes a trace of the first vectors back in,
    /// since a mode whose rate was zero in an earlier f' has left z.
    fn radius(&self, y: &[DD], z: &mut Vec<DV>, rounds: usize) -> f64 {
        let at = self.flow.rhs(y).1;
        #[allow(unused_mut)]
        let mut trace = 1e-8 / (z.len() as f64).sqrt();
        #[cfg(feature = "mutate")]
        if self.is(FlowControl::RadiusUntraced) {
            trace = 0.0;
        }
        for (z, s) in z.iter_mut().zip(seeds(y.len())) {
            *z = *z + s.mul_f(trace);
        }
        self.unit(z);
        let mut r = 0.0f64;
        for q in 0..rounds {
            let mut o = vec![DV::zero(); z.len()];
            self.flow.tangent(&at, z, 1, &mut o);
            let growth = self.unit(&mut o);
            if q >= rounds / 2 {
                r = growth.iter().copied().fold(r, f64::max);
            }
            *z = o;
            if growth.contains(&0.0) {
                *z = seeds(z.len());
                self.unit(z);
            }
        }
        r
    }

    /// The error of a step over what the tolerances allow, from its 12 stages and f at its end: below 1 to be taken
    fn error(&self, y: &[DD], end: &[DD], k: &[Vec<DD>], dt: f64) -> f64 {
        let (mut fifth, mut third) = (0.0, 0.0);
        for i in 0..y.len() {
            let scale = self.opts.atol + self.opts.rtol * y[i].hi.abs().max(end[i].hi.abs());
            let part = |c: &[DD; STAGES]| {
                let s = c
                    .iter()
                    .zip(k)
                    .filter(|(c, _)| c.hi != 0.0)
                    .fold(DdAcc::zero(), |s, (c, k)| s.add_prod(k[i], *c));
                let e = dt * s.finish().hi / scale;
                e * e
            };
            fifth += part(&E5);
            third += part(&E3);
        }
        if fifth + third == 0.0 {
            return 0.0;
        }
        if !(fifth + third).is_finite() && !self.reads_overflow() {
            return f64::INFINITY;
        }
        fifth / ((fifth + 0.01 * third) * y.len() as f64).sqrt()
    }

    /// The end of the time t from y, by steps that keep the error estimate below the tolerances. A negative t goes back.
    pub fn evolve(&self, y: &[DD], t: DD) -> Result<Path, StepError> {
        assert_eq!(y.len(), self.flow.len(), "Stepper::evolve: the length of y");
        let total = t.hi.abs();
        let bounded = self.opts.stable.is_finite();
        let mut z = seeds(y.len());
        let mut path = Path {
            end: y.to_vec(),
            steps: Steps(vec![0.0]),
            refused: 0,
            radius: 0.0,
        };
        let mut first = self.flow.rhs(y).0;
        if !largest(&first).is_finite() {
            return Err(StepError::Start);
        }
        if total == 0.0 {
            path.steps.0.push(1.0);
            return Ok(path);
        }
        // the step and its bound as fractions of the time
        let mut q = self.opts.first / total;
        let mut cap = f64::INFINITY;
        if bounded {
            path.radius = self.radius(y, &mut z, 40);
            cap = self.opts.stable / (path.radius * total);
        }
        for _ in 0..self.opts.max_steps {
            let s = path.steps.0[path.steps.count()];
            q = q.min(cap);
            let left = 1.0 - s;
            let next = if q >= left * (1.0 - 1e-13) {
                1.0
            } else if 2.0 * q > left {
                s + left / 2.0
            } else {
                s + q
            };
            if next - s < 1e-13 {
                return Err(StepError::TooSmall(s));
            }
            let dt = self.length(DD::from_f64(next) - DD::from_f64(s), t);
            let st = self.step(&path.end, Some(first.clone()), dt, false);
            let size = largest(&st.end);
            let mut err = f64::INFINITY;
            if size.is_finite() && size <= self.opts.bound {
                err = self.error(&path.end, &st.end, &st.k, dt.hi);
            }
            if !err.is_finite() {
                path.refused += 1;
                q = 0.2 * (next - s);
                continue;
            }
            // 0.9 err^(-1/8), by square roots, which every platform rounds alike
            let grow = if err > 0.0 { 0.9 / err.sqrt().sqrt().sqrt() } else { 4.0 };
            if err >= 1.0 {
                path.refused += 1;
                q = (next - s) * grow.max(0.2);
                continue;
            }
            let after = self.flow.rhs(&st.end).0;
            if !largest(&after).is_finite() {
                path.refused += 1;
                q = 0.2 * (next - s);
                continue;
            }
            if bounded {
                let r = self.radius(&st.end, &mut z, 10);
                cap = self.opts.stable / (r * total);
                // the system grew stiffer within the step
                if next - s > 1.2 * cap && !self.trusts_start() {
                    path.refused += 1;
                    q = (0.5 * (next - s)).max(cap);
                    continue;
                }
                path.radius = path.radius.max(r);
            }
            q = (next - s) * grow.min(4.0);
            (first, path.end) = (after, st.end);
            path.steps.0.push(next);
            if next == 1.0 {
                return Ok(path);
            }
        }
        Err(StepError::TooMany(path.steps.0[path.steps.count()]))
    }

    /// The end of the time t from y by the given steps, the bits of the [`Stepper::evolve`] that chose them. It is not
    /// finite where the solution runs away.
    pub fn replay(&self, y: &[DD], t: DD, steps: &Steps) -> Vec<DD> {
        steps
            .fractions()
            .fold(y.to_vec(), |y, q| self.step(&y, None, self.length(q, t), false).end)
    }

    /// The largest error estimate of the given steps from y, over what the tolerances allow
    pub fn step_error(&self, y: &[DD], t: DD, steps: &Steps) -> f64 {
        let (mut y, mut worst) = (y.to_vec(), 0.0f64);
        for q in steps.fractions() {
            let dt = self.length(q, t);
            let st = self.step(&y, None, dt, false);
            let e = self.error(&y, &st.end, &st.k, dt.hi);
            worst = if e.is_finite() { worst.max(e) } else { f64::INFINITY };
            y = st.end;
        }
        worst
    }

    /// The end by the given steps and its exact derivatives in the start and in the time
    pub fn linearize(&self, y: &[DD], t: DD, steps: &Steps) -> Linear {
        let n = self.flow.len();
        assert_eq!(y.len(), n, "Stepper::linearize: the length of y");
        // columns 0..n are the start's, column n the time's
        let mut z: Vec<(usize, Vec<DV>)> = (0..=n)
            .step_by(8 * WIDTH)
            .map(|c| {
                let mut z = vec![DV::zero(); n * WIDTH];
                for j in c..(c + 8 * WIDTH).min(n) {
                    let mut unit = [0.0; 8];
                    unit[(j - c) % 8] = 1.0;
                    z[j * WIDTH + (j - c) / 8] = DV::load(&unit, &[0.0; 8]);
                }
                (c, z)
            })
            .collect();
        let (at_vector, at_lane) = ((n % (8 * WIDTH)) / 8, n % 8);
        let mut y = y.to_vec();
        for q in steps.fractions() {
            let dt = self.length(q, t);
            let st = self.step(&y, None, dt, true);
            let a: Vec<Vec<DD>> = (0..STAGES).map(|i| self.coefficients(&A[i][..i])).collect();
            let b = self.coefficients(&B);
            // the time's column: the stages also move with dt, by the fraction q
            let mut only = ([0.0; 8], [0.0; 8]);
            (only.0[at_lane], only.1[at_lane]) = (q.hi, q.lo);
            #[cfg(feature = "mutate")]
            if self.is(FlowControl::NoTimeColumn) {
                only = ([0.0; 8], [0.0; 8]);
            }
            let only = DV::load(&only.0, &only.1);
            z.par_iter_mut().for_each(|(c, z)| {
                let times = *c + 8 * WIDTH > n;
                let mut dk: Vec<Vec<DV>> = Vec::with_capacity(STAGES);
                let combine = |z: &[DV], dk: &[Vec<DV>], c: &[DD]| -> Vec<DV> {
                    let by: Vec<(DV, DV)> = c.iter().map(|&c| (DV::splat(c * dt), DV::splat(c) * only)).collect();
                    (0..z.len())
                        .map(|p| {
                            let mut s = DDotAcc::zero().add(z[p]);
                            for (j, dk) in dk.iter().enumerate().filter(|(j, _)| c[*j].hi != 0.0) {
                                s = s.add_prod(dk[p], by[j].0);
                                if times && p % WIDTH == at_vector {
                                    s = s.add_prod(DV::splat(st.k[j][p / WIDTH]), by[j].1);
                                }
                            }
                            s.finish()
                        })
                        .collect()
                };
                for (i, a) in a.iter().enumerate() {
                    let dy = combine(z, &dk, a);
                    let mut out = vec![DV::zero(); z.len()];
                    #[cfg(feature = "mutate")]
                    let i = if self.is(FlowControl::FirstStage) { 0 } else { i };
                    self.flow.tangent(&st.at[i], &dy, WIDTH, &mut out);
                    dk.push(out);
                }
                *z = combine(z, &dk, &b);
            });
            y = st.end;
        }
        let (mut hi, mut lo) = (vec![0.0; n * n], vec![0.0; n * n]);
        let mut by_time = vec![DD::ZERO; n];
        for (c, z) in &z {
            for i in 0..n {
                for j in *c..(c + 8 * WIDTH).min(n + 1) {
                    let v = z[i * WIDTH + (j - c) / 8].lane((j - c) % 8);
                    if j == n {
                        by_time[i] = v;
                    } else {
                        (hi[i * n + j], lo[i * n + j]) = (v.hi, v.lo);
                    }
                }
            }
        }
        Linear {
            end: y,
            by_start: (hi, lo),
            by_time,
        }
    }
}

/// eight start vectors of the power iteration, fixed so that every run takes the same steps
fn seeds(n: usize) -> Vec<DV> {
    let entry = |i: usize, l: usize| (((i * 31 + l * 17) * 7919 + 13) % 101) as f64 / 101.0 - 0.5;
    (0..n)
        .map(|i| DV::load(&std::array::from_fn::<f64, 8, _>(|l| entry(i, l)), &[0.0; 8]))
        .collect()
}
