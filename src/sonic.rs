//! The series of a solution about a singular point of a pointwise first-order system, F(s, y, y') = 0 with y(0)
//! given: a sonic point, where one equation's coefficient of y' vanishes, formed order by order in any number type
//! of the lanes.
//!
//! With y = sum_k y_k s^k and N unknowns, equation e is regular when its coefficient of y' is nonsingular at s = 0,
//! so that y_k first enters its residual at order k - 1, and singular when that coefficient vanishes there, so that
//! y_k first enters at order k. Level k of the recursion is the regular equations' order k - 1 and the singular ones'
//! order k:
//!
//! * level 0 is the singular equations' order 0, a condition on y_0 alone (the sonic condition), which the caller's
//!   y_0 meets;
//! * level 1 is quadratic in y_1 (for F = a(s, y) y' + b(s, y): a_1 y_1 with a_1 linear in y_1), and its roots are the
//!   branches through the point; Newton's method from the caller's guess of y_1 picks one;
//! * every level k >= 2 is affine in y_k, J_k y_k + r_k = 0, with J_k growing with k (k times the s-derivative of the
//!   singular coefficient), and singular where k is a resonance of the point, where the series needs logarithms.
//!
//! A singular coefficient that is a combination of rows (a matrix coefficient of y' that loses rank) must be brought to
//! one row by the caller, whose equations are then rows of the rotated system.
//!
//! The number type is double-double ([`DD`], for constants formed once) or a field of lanes ([`Fl`], inside an endpoint
//! map), through [`SeriesNum`]: the four operations and constants only. In a field the series carries the tangents or
//! jets of what y_0 and the system depend on, so an endpoint map that sums it differentiates through the point.
//! Level 1's Jacobian is formed by central differences of step 1, exact for its quadratic; each later level's by steps
//! of y_k, exact for an affine level, and one step of refinement against the level's residual corrects the rounding of
//! those differences. A level's step is its residual's largest value over the equations and lanes, rounded down to a
//! power of two and at least 1. Where the coefficients grow like C^k the residual at y_k = 0 is of size C^k, and the
//! change J_k t of a unit step would keep only about 32 - k log10 C of its digits; a step of the residual's size keeps
//! the change above the residual's rounding. A level's system is solved by elimination with one row order for every
//! lane, each pivot the row whose smallest value over the lanes is largest.
use crate::bits::pow2;
use crate::lane::Lane;
use multidouble::dd::DD;
use multidouble::field::Fl;
use multidouble::precision::Precision;
use multidouble::simd::Native;
use multisolver::singularity::Cx;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// A number of the series: the four operations, constants, and the size that chooses a pivot
pub trait SeriesNum:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    /// a constant
    fn cst(c: DD) -> Self;
    /// the smallest |value| over the lanes (|x| for a scalar), by which a level's elimination picks its pivots: a row
    /// whose pivot is far from zero on every lane
    fn pivot_size(&self) -> f64;
    /// the largest |value| over the lanes (|x| for a scalar), by which a level sizes its difference steps; NaN where
    /// any lane is NaN
    fn scale_size(&self) -> f64;
}

impl SeriesNum for DD {
    fn cst(c: DD) -> Self {
        c
    }
    fn pivot_size(&self) -> f64 {
        self.hi.abs()
    }
    fn scale_size(&self) -> f64 {
        self.hi.abs()
    }
}

impl<T: Lane, const B: usize> SeriesNum for Fl<T, B> {
    fn cst(c: DD) -> Self {
        Fl::splat(c)
    }
    fn pivot_size(&self) -> f64 {
        // NaN where any lane is NaN, so that such a pivot is never chosen over a finite one and a NaN level fails
        self.val()
            .0
            .iter()
            .flat_map(|v| v.hi.to_array())
            .fold(f64::INFINITY, |m, x| {
                if x.is_nan() || m.is_nan() {
                    f64::NAN
                } else {
                    m.min(x.abs())
                }
            })
    }
    fn scale_size(&self) -> f64 {
        self.val().0.iter().flat_map(|v| v.hi.to_array()).fold(0.0, |m, x| {
            if x.is_nan() || m.is_nan() {
                f64::NAN
            } else {
                m.max(x.abs())
            }
        })
    }
}

impl<P: Precision<Native>> SeriesNum for Cx<P> {
    fn cst(c: DD) -> Self {
        Cx::real(P::from_dd(c))
    }
    fn pivot_size(&self) -> f64 {
        cx_size(*self)
    }
    fn scale_size(&self) -> f64 {
        cx_size(*self)
    }
}

/// |z| from the parts rounded to f64, NaN where either part is NaN
fn cx_size<P: Precision<Native>>(z: Cx<P>) -> f64 {
    let (re, im) = z.to_f64();
    if re.is_nan() || im.is_nan() {
        f64::NAN
    } else {
        z.abs()
    }
}

/// A pointwise first-order system F(s, y, y') = 0 about s = 0 ([`sonic_series`])
pub trait SonicSystem<S: SeriesNum> {
    /// the number of unknowns and of equations, N
    fn n(&self) -> usize;
    /// whether equation e's coefficient of y' vanishes at s = 0
    fn singular(&self, e: usize) -> bool;
    /// the residual series of every equation to order m (N series of m + 1 terms), from the N series of y to order m
    /// + 1; the orders of y not yet formed are zero
    fn residual(&self, y: &[Vec<S>], m: usize) -> Vec<Vec<S>>;
}

/// the settings of [`sonic_series`]
#[derive(Clone, Copy, Debug)]
pub struct SonicOpts {
    /// the last order of the series
    pub order: usize,
    /// Newton steps on level 1 from the guess of y_1: enough for the values (quadratic convergence from a guess near
    /// the branch) and for the tangents or jet orders of the lanes, which a step carries with the values
    pub newton: usize,
}

/// The coefficients y_0, ..., y_order of every unknown's series about the singular point s = 0 of `sys`, from y_0
/// and the guess `y1` of y_1, whose nearest root of level 1 is the branch (the module's documentation). An error names
/// the level whose system has no pivot on every lane: a branch whose level 1 is singular there, or a resonance.
pub fn sonic_series<S: SeriesNum, P: SonicSystem<S>>(
    sys: &P,
    y0: &[S],
    y1: &[S],
    opts: &SonicOpts,
) -> Result<Vec<Vec<S>>, String> {
    series(sys, y0, y1, opts, true)
}

/// [`sonic_series`] under a control (feature `mutate`)
#[cfg(feature = "mutate")]
pub fn sonic_series_with<S: SeriesNum, P: SonicSystem<S>>(
    sys: &P,
    y0: &[S],
    y1: &[S],
    opts: &SonicOpts,
    control: crate::control::SonicControl,
) -> Result<Vec<Vec<S>>, String> {
    series(sys, y0, y1, opts, control != crate::control::SonicControl::UnitStep)
}

/// the exponent e of the step 2^e of y_k at level k, from the level's residual r: its largest value rounded down to a
/// power of two, at least 1, and 1 where that value is not finite; `scaled` false gives 1 (`SonicControl::UnitStep`)
fn step_exponent<S: SeriesNum>(r: &[S], scaled: bool) -> i32 {
    let m = r.iter().map(S::scale_size).fold(
        0.0f64,
        |m, x| if x.is_nan() || m.is_nan() { f64::NAN } else { m.max(x) },
    );
    // 2^960 leaves room for the step's change J_k t below f64::MAX where |J_k| < 2^63
    if scaled && m.is_finite() && m >= 2.0 {
        crate::bits::ilog2(m).min(960)
    } else {
        0
    }
}

fn series<S: SeriesNum, P: SonicSystem<S>>(
    sys: &P,
    y0: &[S],
    y1: &[S],
    opts: &SonicOpts,
    scaled: bool,
) -> Result<Vec<Vec<S>>, String> {
    let nv = sys.n();
    if y0.len() != nv || y1.len() != nv || opts.order < 1 {
        return Err(format!(
            "sonic_series: y0 of {}, y1 of {} for {nv} unknowns, order {}",
            y0.len(),
            y1.len(),
            opts.order
        ));
    }
    let zero = S::cst(DD::ZERO);
    let one = S::cst(DD::ONE);
    // one order above the last, for the residual of the last level, which reads y' to its order
    let mut y: Vec<Vec<S>> = (0..nv)
        .map(|i| {
            let mut v = vec![zero; opts.order + 2];
            v[0] = y0[i];
            v[1] = y1[i];
            v
        })
        .collect();
    let level = |y: &[Vec<S>], k: usize| -> Vec<S> {
        let r = sys.residual(y, k);
        (0..nv).map(|e| r[e][if sys.singular(e) { k } else { k - 1 }]).collect()
    };
    // the change of level k's residual by a step t of y_k in each unknown j: column j of the level's Jacobian times t
    let column = |y: &[Vec<S>], k: usize, j: usize, t: S| -> Vec<S> {
        let mut yp = y.to_vec();
        yp[j][k] = yp[j][k] + t;
        level(&yp, k)
    };
    for _ in 0..opts.newton {
        let r = level(&y, 1);
        let jac: Vec<Vec<S>> = (0..nv)
            .map(|j| {
                let (p, m) = (column(&y, 1, j, one), column(&y, 1, j, -one));
                p.iter()
                    .zip(&m)
                    .map(|(&a, &b)| (a - b) * S::cst(DD::from_f64(0.5)))
                    .collect()
            })
            .collect();
        let d = solve(&jac, &r).map_err(|e| format!("sonic_series: level 1: {e}"))?;
        for i in 0..nv {
            y[i][1] = y[i][1] - d[i];
        }
    }
    for k in 2..=opts.order {
        let r = level(&y, k);
        let e = step_exponent(&r, scaled);
        // powers of two, so that the step and the division by it are exact on every lane and tangent
        let (t, inv) = (S::cst(DD::from_f64(pow2(e))), S::cst(DD::from_f64(pow2(-e))));
        let jac: Vec<Vec<S>> = (0..nv)
            .map(|j| {
                column(&y, k, j, t)
                    .iter()
                    .zip(&r)
                    .map(|(&a, &b)| (a - b) * inv)
                    .collect()
            })
            .collect();
        let d = solve(&jac, &r).map_err(|e| format!("sonic_series: level {k}: {e}"))?;
        for i in 0..nv {
            y[i][k] = -d[i];
        }
        // one refinement: the level's residual at y_k is its rounding and the Jacobian's, both small
        let r = level(&y, k);
        let d = solve(&jac, &r).map_err(|e| format!("sonic_series: level {k}: {e}"))?;
        for i in 0..nv {
            y[i][k] = y[i][k] - d[i];
        }
    }
    for v in &mut y {
        v.truncate(opts.order + 1);
    }
    Ok(y)
}

/// x with J x = r, J by columns (`jac[j][e]`, the change of equation e by unknown j), by elimination with one row
/// order for every lane: each pivot the remaining row of the largest `pivot_size`, an error when it is zero or NaN
fn solve<S: SeriesNum>(jac: &[Vec<S>], r: &[S]) -> Result<Vec<S>, String> {
    let n = r.len();
    // rows of [J | r]
    let mut a: Vec<Vec<S>> = (0..n)
        .map(|e| (0..n).map(|j| jac[j][e]).chain([r[e]]).collect())
        .collect();
    for c in 0..n {
        let (p, size) = (c..n)
            .map(|i| (i, a[i][c].pivot_size()))
            .fold(
                (c, f64::NAN),
                |best, x| if x.1 > best.1 || best.1.is_nan() { x } else { best },
            );
        if size.is_nan() || size <= 0.0 {
            return Err(format!(
                "no pivot in column {c} (smallest |value| over the lanes {size:e})"
            ));
        }
        a.swap(c, p);
        let (top, rest) = a.split_at_mut(c + 1);
        let piv = &top[c];
        for row in rest.iter_mut() {
            let f = row[c] / piv[c];
            for (x, &pv) in row[c..].iter_mut().zip(&piv[c..]) {
                *x = *x - f * pv;
            }
        }
    }
    let mut x = vec![S::cst(DD::ZERO); n];
    for c in (0..n).rev() {
        let mut s = a[c][n];
        for j in c + 1..n {
            s = s - a[c][j] * x[j];
        }
        x[c] = s / a[c][c];
    }
    Ok(x)
}
