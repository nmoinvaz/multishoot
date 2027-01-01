//! Closed orbits of an autonomous system y' = f(y): the start and the unknown time after which the solution returns,
//! or returns as a mirror image of itself, by multiple shooting around the orbit.
//!
//! The orbit is cut into S pieces in time. The unknowns are the values u_0, ..., u_(S-1) at the starts of the pieces
//! and the time T of the whole, and the equations are
//!
//! ```text
//! join_j( phi(u_j, T / S) ) - u_(j+1) = 0,   j = 0..S-1, with u_S = u_0
//! row . u_0 - rhs                     = 0
//! ```
//!
//! with phi the steps of [`crate::flow::Stepper`] and join_j a linear map ([`Pieces::join`]): the identity, a change of
//! grid between two pieces, or in the last piece the symmetry under which the orbit closes. An orbit that returns as
//! -u after half its period is closed by the sign, with T the half period. The last equation is the phase condition: a
//! solution shifted in time solves the others too, and the row, f at an earlier iterate's u_0, picks one of them.
//!
//! [`ClosedOrbit`] is a [`Problem`] in double-double with an exact Jacobian, for any solver of [`multisolver`]. The
//! matrix is never formed by [`ClosedOrbit::solve`]: [`ClosedOrbit::factors`] eliminates the pieces one after another
//! and factors one system in u_0 and T. The elimination multiplies the pieces' matrices, so a disturbance that grows by
//! a factor g around the orbit costs log10 g of the 32 digits.
//!
//! No term is added to that system to make it better conditioned. An orbit with a further neutral direction has a
//! singular matrix, and a damped matrix would hide it: the solve would report small corrections with the time left at
//! its start's value. A time found this way is a result only when starts on both sides of it return to it, and the
//! same on another grid: an error in the caller's equations or joins moves the time and leaves the residual at
//! roundoff. [`ClosedOrbit::time_drift`] says how far a small residual leaves the time free.
//!
//! The circle r = 1 of r' = r (1 - r^2), theta' = 1, which returns as its negative after pi:
//!
//! ```
//! use multishoot::flow::Flow;
//! use multishoot::lane::DV;
//! use multishoot::orbit::{ClosedOrbit, Closing, Orbit, OrbitOpts, Uniform};
//! use multishoot::DD;
//!
//! struct Circle;
//!
//! impl Flow for Circle {
//!     type Stage = (DD, DD);
//!     fn len(&self) -> usize {
//!         2
//!     }
//!     fn rhs(&self, u: &[DD]) -> (Vec<DD>, (DD, DD)) {
//!         let (x, y) = (u[0], u[1]);
//!         let s = DD::ONE - x * x - y * y;
//!         (vec![x * s - y, y * s + x], (x, y))
//!     }
//!     fn tangent(&self, at: &(DD, DD), z: &[DV], w: usize, out: &mut [DV]) {
//!         let (x, y) = (DV::splat(at.0), DV::splat(at.1));
//!         let s = DV::splat(DD::ONE) - x * x - y * y;
//!         for v in 0..w {
//!             let (dx, dy) = (z[v], z[w + v]);
//!             let ds = (x * dx + y * dy).mul_pwr2(-2.0);
//!             (out[v], out[w + v]) = (dx * s + x * ds - dy, dy * s + y * ds + dx);
//!         }
//!     }
//! }
//!
//! let f = DD::from_f64;
//! let half = Uniform { flow: Circle, count: 2, closing: Closing::Negative };
//! let start = Orbit { starts: vec![vec![f(1.2), f(0.0)], vec![f(0.1), f(0.9)]], time: f(3.0) };
//! let (orbit, report) = ClosedOrbit::solve(&half, &start, &OrbitOpts::default())?;
//! assert!(report.converged);
//! assert!((orbit.time.hi - std::f64::consts::PI).abs() < 1e-11);
//! # Ok::<(), String>(())
//! ```
mod multipliers;
pub use multipliers::{Multiplier, MultiplierOpts, Multipliers};

#[cfg(feature = "mutate")]
use crate::control::{FlowControl, OrbitControl};
use crate::flow::{Flow, StepOpts, Stepper, Steps};
use multidouble::dd::DD;
use multidouble::dot::{dd_matmul, dd_matvec};
use multidouble::linalg::{ld_for, DDLu};
use multidouble::precision::{Double, TransposeSolve};
use multisolver::newton::{
    newton_with_source, Damping, Factored, Hooks, NewtonOpts, NewtonReport, Scaling, Source, StepEvent, Stop,
};
use multisolver::prec::nan_max;
use multisolver::subspace::{weak_pairs, Drift, Inverse, WeakPairs};
use multisolver::{Native, Problem};
use rayon::prelude::*;
use std::cell::Cell;
use std::rc::Rc;

/// An orbit cut into pieces, each with its flow
pub trait Pieces: Sync {
    type Flow: Flow;
    /// the number of pieces, at least 1
    fn count(&self) -> usize;
    /// the flow of piece j
    fn flow(&self, j: usize) -> &Self::Flow;
    /// The linear map from the end of piece j to the start of piece j + 1, or of piece 0 after the last one. It is
    /// applied to values and to tangents alike, so a constant term makes the Jacobian wrong.
    fn join(&self, j: usize, end: Vec<DD>) -> Vec<DD>;
}

/// How an orbit closes
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Closing {
    /// u returns to itself: the time is the period
    Same,
    /// u returns as -u: the time is half the period
    Negative,
}

/// `count` pieces of one flow
pub struct Uniform<F> {
    pub flow: F,
    pub count: usize,
    pub closing: Closing,
}

impl<F: Flow> Pieces for Uniform<F> {
    type Flow = F;
    fn count(&self) -> usize {
        self.count
    }
    fn flow(&self, _j: usize) -> &F {
        &self.flow
    }
    fn join(&self, j: usize, end: Vec<DD>) -> Vec<DD> {
        if j + 1 == self.count && self.closing == Closing::Negative {
            end.into_iter().map(|v| -v).collect()
        } else {
            end
        }
    }
}

/// The values at the starts of the pieces, and the time of all pieces together
#[derive(Clone, Debug)]
pub struct Orbit {
    pub starts: Vec<Vec<DD>>,
    pub time: DD,
}

/// The settings of [`ClosedOrbit::solve`]
#[derive(Clone, Copy, Debug)]
pub struct OrbitOpts {
    pub steps: StepOpts,
    /// Newton's method on held steps. Its defaults here: max |F| at most 1e-26, or a correction at most 1e-24 in the
    /// 2-norm over all unknowns. A system that magnifies rounding has a floor above these, and a run that reaches it
    /// says so in [`OrbitReport::at_floor`]. The damping must be
    /// `Damping::Correction`, the default, whose corrections tell the solve how near it is.
    pub newton: NewtonOpts,
    /// The time steps are chosen anew before each Newton step until the correction left is at most this (default 1e-4),
    /// and are held from there on
    pub hold: f64,
    /// choices of the time steps at most (default 30)
    pub rounds: usize,
}

impl Default for OrbitOpts {
    fn default() -> Self {
        OrbitOpts {
            steps: StepOpts::default(),
            newton: NewtonOpts {
                tol: 1e-26,
                tol_dz: 1e-24,
                floor_cut: 10.0,
                ..NewtonOpts::default()
            },
            hold: 1e-4,
            rounds: 30,
        }
    }
}

/// What [`ClosedOrbit::solve`] did
#[derive(Clone, Debug)]
pub struct OrbitReport {
    /// whether Newton's method converged to its tolerance or to the floor of the precision, on steps that still meet the
    /// tolerances at the solution, to an orbit that moves
    pub converged: bool,
    /// Whether the run ended at the floor of the precision, above its tolerance: the corrections were at most
    /// [`NewtonOpts::floor_dz`] and a further step gained nothing. [`OrbitReport::correction`] is the floor.
    pub at_floor: bool,
    /// Whether the solution is none to the question: after no time every point returns to itself, and a point where f
    /// vanishes does after any time. It is so when the solution moves over the time by less than 1000 times the
    /// correction or the residual left.
    pub at_rest: bool,
    /// Newton's method on each choice of the time steps
    pub newton: Vec<NewtonReport>,
    /// The Newton matrices formed, which are nearly all of a solve's cost: one for each step far from the orbit, and
    /// near it a new one only after a step that cut max |F| by less than 10
    pub matrices: usize,
    /// the time steps of all pieces, in the last choice
    pub steps: usize,
    /// The largest error estimate of a time step at the solution, over what the tolerances allow: the steps were
    /// chosen at an earlier iterate, so it can exceed 1. A value above 2 has the steps chosen anew.
    pub step_error: f64,
    /// The size of the correction left at the solution, in the norm of `OrbitOpts::newton`'s scaling (the 2-norm over
    /// all unknowns by default): its error by Newton's method, apart from that of the time steps. Infinite when no step
    /// was taken.
    pub correction: f64,
}

/// The equations of an orbit on held time steps
pub struct ClosedOrbit<'a, P: Pieces> {
    pieces: &'a P,
    opts: StepOpts,
    steps: Vec<Steps>,
    row: Vec<DD>,
    rhs: DD,
    #[cfg(feature = "mutate")]
    flow_control: FlowControl,
    #[cfg(feature = "mutate")]
    control: OrbitControl,
}

fn dot(a: &[DD], b: &[DD]) -> DD {
    a.iter()
        .zip(b)
        .fold(multidouble::dd::DdAcc::zero(), |s, (&a, &b)| s.add_prod(a, b))
        .finish()
}

fn parts(v: &[DD]) -> (Vec<f64>, Vec<f64>) {
    v.iter().map(|v| (v.hi, v.lo)).unzip()
}

fn whole((hi, lo): (Vec<f64>, Vec<f64>)) -> Vec<DD> {
    hi.into_iter().zip(lo).map(|(hi, lo)| DD { hi, lo }).collect()
}

/// a piece's matrix, row-major, from the start of piece j to the start of the next
struct Block {
    rows: usize,
    cols: usize,
    a: (Vec<f64>, Vec<f64>),
    by_time: Vec<DD>,
}

impl Block {
    fn times(&self, v: &[DD]) -> Vec<DD> {
        let v = parts(v);
        whole(dd_matvec(
            self.rows,
            self.cols,
            (&self.a.0, &self.a.1),
            (&v.0, &v.1),
            false,
        ))
    }

    /// the transposed matrix times v
    fn transposed_times(&self, v: &[DD]) -> Vec<DD> {
        let (n, m) = (self.rows, self.cols);
        let turn = |a: &[f64]| (0..m * n).map(|k| a[(k % n) * m + k / n]).collect::<Vec<_>>();
        let (a, v) = ((turn(&self.a.0), turn(&self.a.1)), parts(v));
        whole(dd_matvec(m, n, (&a.0, &a.1), (&v.0, &v.1), false))
    }
}

/// The Newton matrix of a [`ClosedOrbit`] with the pieces eliminated: one system in u_0 and the time, factored
pub struct Condensed {
    blocks: Vec<Block>,
    lu: DDLu,
}

impl Factored<Double> for Condensed {
    fn solve_neg(&self, r: &[DD]) -> Vec<DD> {
        let n = self.blocks[0].cols;
        let mut at = 0;
        let rows: Vec<&[DD]> = self
            .blocks
            .iter()
            .map(|b| {
                at += b.rows;
                &r[at - b.rows..at]
            })
            .collect();
        // du_(j+1) = A_j du_j + g_j dT + r_j, from du_0 and dT
        let along = |start: Vec<DD>, time: DD| {
            let mut all = vec![start];
            for (j, b) in self.blocks.iter().enumerate() {
                let v = b.times(&all[j]);
                all.push((0..b.rows).map(|i| v[i] + b.by_time[i] * time + rows[j][i]).collect());
            }
            all
        };
        let open = along(vec![DD::ZERO; n], DD::ZERO);
        let mut x: Vec<DD> = open[self.blocks.len()].iter().map(|&v| -v).collect();
        x.push(-r[at]);
        self.lu.solve(&mut x);
        let time = x[n];
        x.truncate(n);
        let mut all = along(x, time);
        all.pop();
        let mut dz: Vec<DD> = all.into_iter().flatten().collect();
        dz.push(time);
        dz
    }
}

impl Inverse<Double> for Condensed {
    fn order(&self) -> usize {
        self.blocks.iter().map(|b| b.rows).sum::<usize>() + 1
    }
    fn solve(&self, b: &[DD]) -> Vec<DD> {
        self.solve_neg(b).into_iter().map(|x| -x).collect()
    }
    fn solve_t(&self, b: &[DD]) -> Vec<DD> {
        let last = self.blocks.len() - 1;
        let mut at = 0;
        let cols: Vec<&[DD]> = self
            .blocks
            .iter()
            .map(|k| (at, at += k.cols).0)
            .map(|i| &b[i..])
            .collect();
        // the column of du_j gives y_(j-1) = A_j^T y_j - b_j, from the y of the last piece
        let back = |y: Vec<DD>| {
            let mut all = vec![y];
            for j in (1..=last).rev() {
                let v = self.blocks[j].transposed_times(&all[last - j]);
                all.push(v.iter().zip(cols[j]).map(|(&v, &b)| v - b).collect());
            }
            all.reverse();
            all
        };
        let n = self.blocks[0].cols;
        let open = back(vec![DD::ZERO; n]);
        let first = self.blocks[0].transposed_times(&open[0]);
        let mut x: Vec<DD> = first.iter().zip(cols[0]).map(|(&v, &b)| b - v).collect();
        let by_time = self.blocks.iter().zip(&open).map(|(k, y)| dot(&k.by_time, y));
        x.push(by_time.fold(b[at], |s, v| s - v));
        <Double as TransposeSolve<Native>>::lu_solve_t(&self.lu, &mut x);
        let phase = x.pop();
        back(x).into_iter().flatten().chain(phase).collect()
    }
}

/// What a run's steps tell its matrix source
#[derive(Default)]
struct Watch {
    /// max |dz| of the last solve with a matrix: the correction left after a step, or that of a step refused
    size: Cell<f64>,
    /// the last step cut max |F| by less than [`KEEP_CUT`]
    slow: Cell<bool>,
    /// the last step did not even halve max |F|
    stalled: Cell<bool>,
    /// a step has cut it by more with the matrix in hand
    proven: Cell<bool>,
}

/// A Newton matrix that notes the size of each correction
struct Watched<'s>(Rc<Condensed>, &'s Watch);

impl Factored<Double> for Watched<'_> {
    fn solve_neg(&self, r: &[DD]) -> Vec<DD> {
        let dz = self.0.solve_neg(r);
        self.1.size.set(dz.iter().fold(0.0, |m, v| nan_max(m, v.hi.abs())));
        dz
    }
}

/// The Newton matrix of a run, kept until a step gains too little with it. When that happens with a matrix that has
/// served well and the correction is at most `floor`, the precision is at its end and not the matrix: it is handed out
/// again as a new one would be, so that the loop's own rules end the run without the cost of another.
struct Kept<'s, G> {
    form: G,
    matrix: Option<Rc<Condensed>>,
    watch: &'s Watch,
    floor: f64,
    /// form a matrix for every step, a control
    each: bool,
    refused: bool,
    formed: usize,
}

/// a step that cuts max |F| by less has a new matrix formed for the next one
const KEEP_CUT: f64 = 10.0;

impl<'s, G: Fn(&[&[f64]]) -> Result<Condensed, String>> Source<Double, Watched<'s>> for Kept<'s, G> {
    fn get(&mut self, z: &[&[f64]]) -> Result<(Watched<'s>, bool), String> {
        let slow = self.watch.slow.take() | std::mem::take(&mut self.refused);
        if let Some(m) = &self.matrix {
            let ended = self.watch.proven.get() && self.watch.size.get() <= self.floor && !self.each;
            if !slow || ended {
                return Ok((Watched(m.clone(), self.watch), slow));
            }
        }
        let m = Rc::new((self.form)(z)?);
        self.formed += 1;
        self.watch.proven.set(false);
        self.matrix = Some(m.clone());
        Ok((Watched(m, self.watch), true))
    }
    fn stale(&mut self) {
        self.refused = true;
    }
}

impl<'a, P: Pieces> ClosedOrbit<'a, P> {
    /// The equations about a start, with the time steps and the phase condition chosen there
    pub fn new(pieces: &'a P, start: &Orbit, opts: StepOpts) -> Result<Self, String> {
        let s = pieces.count();
        if s == 0 || start.starts.len() != s {
            return Err(format!("closed orbit: {} starts for {s} pieces", start.starts.len()));
        }
        if let Some(j) = (0..s).find(|&j| start.starts[j].len() != pieces.flow(j).len()) {
            return Err(format!("closed orbit: the start of piece {j} has the wrong length"));
        }
        let mut o = ClosedOrbit {
            pieces,
            opts,
            steps: Vec::new(),
            row: Vec::new(),
            rhs: DD::ZERO,
            #[cfg(feature = "mutate")]
            flow_control: FlowControl::None,
            #[cfg(feature = "mutate")]
            control: OrbitControl::None,
        };
        o.choose_phase(start)?;
        o.choose_steps(start)?;
        Ok(o)
    }

    /// make a deliberate error in the steps, for the controls of the checks
    #[cfg(feature = "mutate")]
    pub fn set_flow_control(&mut self, c: FlowControl) {
        self.flow_control = c;
    }

    /// make a deliberate error in the equations, for the controls of the checks
    #[cfg(feature = "mutate")]
    pub fn set_control(&mut self, c: OrbitControl) {
        self.control = c;
    }

    fn stepper(&self, j: usize) -> Stepper<'a, P::Flow> {
        #[allow(unused_mut)]
        let mut s = Stepper::new(self.pieces.flow(j), self.opts);
        #[cfg(feature = "mutate")]
        s.set_control(self.flow_control);
        s
    }

    fn ignores_scaling(&self) -> bool {
        #[cfg(feature = "mutate")]
        return self.control == OrbitControl::RestUnweighted;
        #[cfg(not(feature = "mutate"))]
        false
    }

    fn forms_each(&self) -> bool {
        #[cfg(feature = "mutate")]
        return self.control == OrbitControl::MatrixEach;
        #[cfg(not(feature = "mutate"))]
        false
    }

    fn keeps_phase(&self) -> bool {
        #[cfg(feature = "mutate")]
        return self.control == OrbitControl::PhaseKept;
        #[cfg(not(feature = "mutate"))]
        false
    }

    /// the time of one piece
    fn piece(&self, time: DD) -> DD {
        time / DD::from_f64(self.pieces.count() as f64)
    }

    /// Put the plane of the phase condition through u_0, at right angles to f there. The plane through a start far from
    /// the orbit need not meet the orbit at all.
    pub fn choose_phase(&mut self, at: &Orbit) -> Result<(), String> {
        let row = self.pieces.flow(0).rhs(&at.starts[0]).0;
        let size = row.iter().fold(0.0f64, |a, v| {
            if v.hi.is_finite() {
                a.max(v.hi.abs())
            } else {
                f64::INFINITY
            }
        });
        if !(size.is_finite() && size > 0.0) {
            return Err("closed orbit: f vanishes or is not finite at u_0, so it gives no phase condition".into());
        }
        // a power of two leaves the bits of the row
        let scale = crate::bits::pow2(-crate::bits::ilog2(size).clamp(-1022, 1022));
        self.row = row.iter().map(|v| v.mul_pwr2(scale)).collect();
        self.rhs = dot(&self.row, &at.starts[0]);
        Ok(())
    }

    /// Choose the time steps of every piece at these values, and hold them
    pub fn choose_steps(&mut self, at: &Orbit) -> Result<(), String> {
        let t = self.piece(at.time);
        let paths: Vec<_> = at
            .starts
            .par_iter()
            .enumerate()
            .map(|(j, u)| self.stepper(j).evolve(u, t).map(|p| p.steps))
            .collect();
        self.steps = paths
            .into_iter()
            .enumerate()
            .map(|(j, p)| p.map_err(|e| format!("closed orbit: piece {j}: {e}")))
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    /// Hold the given time steps, one [`Steps`] per piece
    pub fn hold_steps(&mut self, steps: Vec<Steps>) {
        assert_eq!(
            steps.len(),
            self.pieces.count(),
            "ClosedOrbit::hold_steps: one Steps per piece"
        );
        self.steps = steps;
    }

    /// the time steps held
    pub fn steps(&self) -> &[Steps] {
        &self.steps
    }

    /// How far any unknown moves at the starts of the pieces: the time at its speed there, over its weight
    fn motion(&self, at: &Orbit, weight: impl Fn(DD) -> f64) -> f64 {
        let speed = |(j, u): (usize, &Vec<DD>)| {
            let f = self.pieces.flow(j).rhs(u).0;
            f.iter()
                .zip(u)
                .fold(0.0, |a, (f, &u)| nan_max(a, f.hi.abs() / weight(u)))
        };
        at.time.hi.abs() * at.starts.iter().enumerate().map(speed).fold(0.0, nan_max)
    }

    /// The largest error estimate of the held steps at these values, over what the tolerances allow
    pub fn step_error(&self, at: &Orbit) -> f64 {
        let t = self.piece(at.time);
        let e: Vec<f64> = at
            .starts
            .par_iter()
            .enumerate()
            .map(|(j, u)| self.stepper(j).step_error(u, t, &self.steps[j]))
            .collect();
        e.into_iter().fold(0.0, f64::max)
    }

    /// an orbit as the part arrays of the unknown vector: the starts of the pieces, then the time
    pub fn pack(at: &Orbit) -> Vec<Vec<f64>> {
        let z: Vec<DD> = at.starts.iter().flatten().copied().chain([at.time]).collect();
        let (hi, lo) = parts(&z);
        vec![hi, lo]
    }

    /// the orbit of an unknown vector
    pub fn unpack(&self, z: &[&[f64]]) -> Orbit {
        assert_eq!(
            z[0].len(),
            Problem::<Double>::len(self),
            "ClosedOrbit::unpack: the length of z"
        );
        let get = |i: usize| DD {
            hi: z[0][i],
            lo: z[1][i],
        };
        let mut at = 0;
        let starts = (0..self.pieces.count())
            .map(|j| {
                at += self.pieces.flow(j).len();
                (at - self.pieces.flow(j).len()..at).map(get).collect()
            })
            .collect();
        Orbit { starts, time: get(at) }
    }

    fn join(&self, j: usize, end: Vec<DD>) -> Vec<DD> {
        self.pieces.join(j, end)
    }

    fn blocks(&self, at: &Orbit) -> Vec<Block> {
        let (t, count) = (self.piece(at.time), DD::from_f64(self.pieces.count() as f64));
        at.starts
            .par_iter()
            .enumerate()
            .map(|(j, u)| {
                let l = self.stepper(j).linearize(u, t, &self.steps[j]);
                let cols = u.len();
                let by_time: Vec<DD> = l.by_time.iter().map(|&v| v / count).collect();
                #[cfg(feature = "mutate")]
                if self.control == OrbitControl::TangentUnjoined && j + 1 == self.pieces.count() {
                    return Block {
                        rows: cols,
                        cols,
                        a: l.by_start,
                        by_time,
                    };
                }
                let by_time = self.join(j, by_time);
                let rows = by_time.len();
                let (mut hi, mut lo) = (vec![0.0; rows * cols], vec![0.0; rows * cols]);
                for c in 0..cols {
                    let v = (0..cols).map(|i| DD {
                        hi: l.by_start.0[i * cols + c],
                        lo: l.by_start.1[i * cols + c],
                    });
                    for (i, v) in self.join(j, v.collect()).into_iter().enumerate() {
                        (hi[i * cols + c], lo[i * cols + c]) = (v.hi, v.lo);
                    }
                }
                Block {
                    rows,
                    cols,
                    a: (hi, lo),
                    by_time,
                }
            })
            .collect()
    }

    /// The Newton matrix at z with the pieces eliminated, factored in double-double
    pub fn factors(&self, z: &[&[f64]]) -> Result<Condensed, String> {
        let blocks = self.blocks(&self.unpack(z));
        let n = blocks[0].cols;
        // the matrix from du_0, and the vector from dT, to du_S
        let (mut p, mut q) = (blocks[0].a.clone(), blocks[0].by_time.clone());
        for b in &blocks[1..] {
            p = dd_matmul(b.rows, b.cols, n, (&b.a.0, &b.a.1), (&p.0, &p.1), false);
            q = b.times(&q).iter().zip(&b.by_time).map(|(&a, &g)| a + g).collect();
        }
        let m = n + 1;
        let ld = ld_for(m);
        let (mut hi, mut lo) = (vec![0.0; ld * m], vec![0.0; ld * m]);
        let mut set = |i: usize, j: usize, v: DD| (hi[j * ld + i], lo[j * ld + i]) = (v.hi, v.lo);
        for i in 0..n {
            for j in 0..n {
                let v = DD {
                    hi: p.0[i * n + j],
                    lo: p.1[i * n + j],
                };
                set(i, j, if i == j { v - DD::ONE } else { v });
            }
            set(i, n, q[i]);
            set(n, i, self.row[i]);
        }
        let lu = DDLu::factor(m, ld, hi, lo, true).map_err(|e| format!("closed orbit: the condensed matrix: {e}"))?;
        Ok(Condensed { blocks, lu })
    }

    /// How far the time moves for a residual of 2-norm 1 at these values, and the `count` weakest directions of the
    /// equations, along which it moves most. The residual left times [`Drift::most`] bounds the time's error to
    /// first order. The bound is for the worst residual: [`OrbitReport::correction`] is the error that the actual one
    /// makes, and is often far smaller. Rounding in the residual counts as much as what a solve leaves of it, so a large
    /// `most` tells how many digits the arithmetic needs.
    pub fn time_drift(&self, at: &Orbit, count: usize) -> Result<(Drift, WeakPairs<Double>), String> {
        let z = Self::pack(at);
        let f = self.factors(&[&z[0], &z[1]])?;
        let n = f.order();
        if count == 0 || count > n {
            return Err(format!("closed orbit: {count} directions of {n}"));
        }
        let pairs = weak_pairs(&f, count, 8, 1);
        let mut time = vec![DD::ZERO; n];
        time[n - 1] = DD::ONE;
        Ok((pairs.drift(&f, &time), pairs))
    }

    /// Newton's method from a start, with the time steps and the phase condition chosen anew before each step until the
    /// iterate is near ([`OrbitOpts::hold`]). From there the steps reuse one matrix while each cuts max |F| 10 times.
    /// Returns the last iterate and the report, whether or not it converged; an error where no steps reach the end of a
    /// piece or the matrix is singular.
    pub fn solve(pieces: &'a P, start: &Orbit, opts: &OrbitOpts) -> Result<(Orbit, OrbitReport), String> {
        let mut o = ClosedOrbit::new(pieces, start, opts.steps)?;
        o.run(start, opts)
    }

    /// [`ClosedOrbit::solve`] on equations already set up, which take the settings of the steps from `opts`
    pub fn run(&mut self, start: &Orbit, opts: &OrbitOpts) -> Result<(Orbit, OrbitReport), String> {
        if opts.newton.damping != Damping::Correction {
            return Err(format!(
                "closed orbit: Newton's damping must be Correction, not {:?}",
                opts.newton.damping
            ));
        }
        self.opts = opts.steps;
        let mut z = Self::pack(start);
        let mut report = OrbitReport {
            converged: false,
            at_floor: false,
            at_rest: false,
            newton: Vec::new(),
            matrices: 0,
            steps: 0,
            step_error: f64::INFINITY,
            correction: f64::INFINITY,
        };
        let mut near = false;
        let mut matrix = None;
        let watch = Watch::default();
        for _ in 0..opts.rounds {
            let at = self.unpack(&[&z[0], &z[1]]);
            if !near && !self.keeps_phase() {
                self.choose_phase(&at)?;
            }
            self.choose_steps(&at)?;
            let newton = NewtonOpts {
                max_iter: if near { opts.newton.max_iter } else { 1 },
                ..opts.newton
            };
            // far from the orbit every step has its own matrix; the one of the step that arrives serves the last steps
            let floor = opts.newton.floor_dz;
            let mut source = Kept {
                form: |z: &[&[f64]]| self.factors(z),
                matrix: matrix.take().filter(|_| near && !self.forms_each()),
                watch: &watch,
                floor,
                each: self.forms_each(),
                refused: false,
                formed: 0,
            };
            let mut look = |e: &StepEvent<Double>| {
                let slow = e.fnorm < KEEP_CUT * e.fnorm_new;
                watch.slow.set(slow || self.forms_each());
                watch.stalled.set(e.fnorm < 2.0 * e.fnorm_new);
                if !slow {
                    watch.proven.set(true);
                }
                true
            };
            let hooks = Hooks {
                observe: Some(&mut look),
                ..Hooks::default()
            };
            let r = newton_with_source::<Double, _, _>(self, &mut z, &newton, &mut source, hooks)?;
            report.matrices += source.formed;
            matrix = source.matrix;
            let small = |v: Option<&f64>| v.is_some_and(|&v| v <= opts.hold);
            // a start at the floor ends the first round, whose small correction says that it is near
            let least = if near { floor } else { floor.min(opts.hold) };
            let ended = match r.stop {
                Stop::Floor { dz, .. } => dz <= least,
                Stop::Refused => watch.size.get() <= least,
                // out of steps, which says nothing while they still gain
                Stop::MaxIter => near && watch.size.get() <= least && watch.stalled.get(),
                _ => false,
            };
            report.at_floor = !r.converged && ended;
            let (converged, stop) = (r.converged || report.at_floor, r.stop);
            let left_over = r.fnorm.last().copied().unwrap_or(0.0);
            let arrived = r.scale.last() == Some(&1.0) && small(r.dz_bar.last());
            report.correction = r.dz_bar.last().copied().unwrap_or(report.correction);
            report.newton.push(r);
            if converged || near || stop != Stop::MaxIter {
                let at = self.unpack(&[&z[0], &z[1]]);
                report.step_error = self.step_error(&at);
                // the correction is in the norm of the scaling, the residual in the unknowns as they are
                let weight = |u: DD| match opts.newton.scaling {
                    _ if self.ignores_scaling() => 1.0,
                    Scaling::None => 1.0,
                    Scaling::Iterates { floor } => floor.max(u.hi.abs()),
                };
                let left = if report.correction.is_finite() {
                    report.correction
                } else {
                    0.0
                };
                report.at_rest = self.motion(&at, weight) <= 1e3 * left || self.motion(&at, |_| 1.0) <= 1e3 * left_over;
            }
            if converged {
                if report.step_error <= 2.0 || report.at_rest {
                    report.converged = !report.at_rest;
                    break;
                }
            } else if near || stop != Stop::MaxIter {
                break;
            }
            near = converged || arrived;
        }
        report.steps = self.steps.iter().map(Steps::count).sum();
        Ok((self.unpack(&[&z[0], &z[1]]), report))
    }
}

impl<P: Pieces> Problem<Double> for ClosedOrbit<'_, P> {
    fn len(&self) -> usize {
        (0..self.pieces.count())
            .map(|j| self.pieces.flow(j).len())
            .sum::<usize>()
            + 1
    }

    fn residual(&self, z: &[&[f64]], _par: bool) -> Result<Vec<DD>, String> {
        let at = self.unpack(z);
        let t = self.piece(at.time);
        let ends: Vec<Vec<DD>> = at
            .starts
            .par_iter()
            .enumerate()
            .map(|(j, u)| self.join(j, self.stepper(j).replay(u, t, &self.steps[j])))
            .collect();
        let mut f = Vec::with_capacity(z[0].len());
        for (j, e) in ends.iter().enumerate() {
            let next = &at.starts[(j + 1) % ends.len()];
            if e.len() != next.len() {
                return Err(format!("closed orbit: the join after piece {j} gives the wrong length"));
            }
            f.extend(e.iter().zip(next).map(|(&a, &b)| a - b));
        }
        f.push(dot(&self.row, &at.starts[0]) - self.rhs);
        Ok(f)
    }

    fn jacobian(&self, z: &[&[f64]], _par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        let blocks = self.blocks(&self.unpack(z));
        let n = Problem::<Double>::len(self);
        let ld = ld_for(n);
        let (mut hi, mut lo) = (vec![0.0; ld * n], vec![0.0; ld * n]);
        let first = blocks[0].cols;
        let (mut row, mut col) = (0, 0);
        for (j, b) in blocks.iter().enumerate() {
            let next = if j + 1 == blocks.len() { 0 } else { col + b.cols };
            for i in 0..b.rows {
                for c in 0..b.cols {
                    let p = (col + c) * ld + row + i;
                    (hi[p], lo[p]) = (b.a.0[i * b.cols + c], b.a.1[i * b.cols + c]);
                }
                // with one piece the diagonal is the block's own
                let p = (next + i) * ld + row + i;
                let v = DD { hi: hi[p], lo: lo[p] } - DD::ONE;
                (hi[p], lo[p]) = (v.hi, v.lo);
                let p = (n - 1) * ld + row + i;
                (hi[p], lo[p]) = (b.by_time[i].hi, b.by_time[i].lo);
            }
            (row, col) = (row + b.rows, col + b.cols);
        }
        for i in 0..first {
            (hi[i * ld + n - 1], lo[i * ld + n - 1]) = (self.row[i].hi, self.row[i].lo);
        }
        Ok((vec![hi, lo], ld))
    }
}
