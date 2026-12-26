//! The start plane of a decaying (or growing) solution and the determinant that matches two planes.
//!
//! Matrices are column-major `n x n` slices over the plane's scalar ([`Real`]: `f64`, `DD`, `QD`, `OD` or
//! [`Complex`](super::Complex)), as [`Plane::columns`] is. [`det`] and [`inverse`] eliminate with partial pivoting on
//! [`Real::mag`] and report a zero pivot instead of dividing by it. [`matrix_sign`] is the scaled Newton iteration
//! for the matrix sign function, [`stable_plane_framed`] and [`stable_plane`] the basis of the invariant subspace of
//! a frozen matrix J0 with Re lambda < 0 (the decaying plane) or > 0 that the sign gives, and [`det_join`] the
//! determinant `det[Q_1 | Q_2 | ...]` of the planes' orthonormal bases, which carries the phase of a complex system.
//!
//! The orientation of a plane (the sign of a determinant built from it) is that of its basis: a start plane taken
//! from a fixed frame has a determinant whose sign cannot change with a parameter unless the plane meets a zero of
//! it, where a plane of arbitrary fixed columns changes the sign at a parameter where the planes do not meet at all.
use super::{Plane, Real};
use multidouble::dd::DD;
use multisolver::prec::nan_max;
use std::fmt;

/// What the helpers of the start plane report instead of a result
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StartError {
    /// the pivot of elimination step `step` is zero in the lane: the matrix is singular, and nothing was divided by
    /// it
    ZeroPivot { step: usize },
    /// a candidate pivot of step `step` is not finite
    NotFinite { step: usize },
    /// the sign iteration did not settle in `iterations` steps; `change` is the last relative change (an eigenvalue
    /// on or too near the imaginary axis for the lane)
    NoConvergence { iterations: usize, change: f64 },
    /// the frame has `k` columns where the projector has rank `rank` (read from its trace, which must be within 0.25
    /// of an integer)
    Dimension { rank: f64, k: usize },
    /// the sign changes by `change` (relative, more than 0.1) between A + eta R and A - eta R, eta = eps^(3/4)
    /// ||A||_F and R a fixed generic matrix: an eigenvalue on the imaginary axis or within eta of it, whose side the
    /// lane cannot tell
    NearAxis { change: f64 },
    /// the arguments do not fit: a slice of the wrong length, a plane of another size, or planes whose k do not sum
    /// to n
    Shape(&'static str),
}

impl fmt::Display for StartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            StartError::ZeroPivot { step } => write!(f, "zero pivot at elimination step {step}"),
            StartError::NotFinite { step } => write!(f, "pivot column not finite at elimination step {step}"),
            StartError::NoConvergence { iterations, change } => {
                write!(
                    f,
                    "the sign iteration did not settle in {iterations} steps (last change {change:e})"
                )
            }
            StartError::NearAxis { change } => {
                write!(f, "an eigenvalue on or too near the imaginary axis for the lane (the sign moves by {change:e} under a roundoff perturbation)")
            }
            StartError::Dimension { rank, k } => write!(f, "frame of {k} columns for a projector of rank {rank}"),
            StartError::Shape(what) => write!(f, "shape: {what}"),
        }
    }
}

impl std::error::Error for StartError {}

/// Which invariant subspace of a matrix a start plane spans
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    /// Re lambda < 0: the solutions that decay as x grows (the start of a plane integrated inward from a far end)
    Decaying,
    /// Re lambda > 0
    Growing,
}

/// The deliberate errors, as the code reads them; without the feature only `None` is ever built
#[derive(Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "mutate"), allow(dead_code))]
enum Ctl {
    None,
    NoPivot,
    NoPivotCheck,
    WrongSide,
    EarlyStop,
    NoScale,
    NoReport,
    LowCap,
    NoGuard,
    SwapCols,
    DropPhase,
    JoinReverse,
    WrongJ0,
}

#[cfg(feature = "mutate")]
impl From<crate::control::StartControl> for Ctl {
    fn from(c: crate::control::StartControl) -> Ctl {
        use crate::control::StartControl as S;
        match c {
            S::None => Ctl::None,
            S::NoPivot => Ctl::NoPivot,
            S::NoPivotCheck => Ctl::NoPivotCheck,
            S::WrongSide => Ctl::WrongSide,
            S::EarlyStop => Ctl::EarlyStop,
            S::NoScale => Ctl::NoScale,
            S::NoReport => Ctl::NoReport,
            S::LowCap => Ctl::LowCap,
            S::NoGuard => Ctl::NoGuard,
            S::SwapCols => Ctl::SwapCols,
            S::DropPhase => Ctl::DropPhase,
            S::JoinReverse => Ctl::JoinReverse,
            S::WrongJ0 => Ctl::WrongJ0,
        }
    }
}

const NONE: Ctl = Ctl::None;

fn has(c: Ctl, want: Ctl) -> bool {
    c == want
}

fn check_square<T: Real>(a: &[T], n: usize) -> Result<(), StartError> {
    if n == 0 || a.len() != n * n {
        return Err(StartError::Shape("a matrix of n x n entries, n >= 1"));
    }
    Ok(())
}

/// The row of elimination step `c` to pivot on: the largest `mag` among rows c.. of column c (the first on a tie).
fn pivot_row<T: Real>(m: &[T], n: usize, c: usize, ctl: Ctl) -> Result<usize, StartError> {
    let mut p = c;
    let mut best = -1.0f64;
    for r in c..n {
        let v = m[c * n + r].mag();
        if !v.is_finite() {
            return Err(StartError::NotFinite { step: c });
        }
        if has(ctl, Ctl::NoPivot) {
            if v != 0.0 && best < 0.0 {
                best = v;
                p = r;
            }
        } else if v > best {
            best = v;
            p = r;
        }
    }
    if best < 0.0 {
        p = c;
    }
    if m[c * n + p].mag() == 0.0 && !has(ctl, Ctl::NoPivotCheck) {
        return Err(StartError::ZeroPivot { step: c });
    }
    Ok(p)
}

fn swap_rows<T: Real>(m: &mut [T], n: usize, a: usize, b: usize, from: usize) {
    for k in from..n {
        m.swap(k * n + a, k * n + b);
    }
}

/// Gaussian elimination of the column-major `m` in place with partial pivoting; each pivot goes to `on_pivot`.
/// Returns whether an odd number of rows were exchanged.
fn eliminate<T: Real>(m: &mut [T], n: usize, ctl: Ctl, mut on_pivot: impl FnMut(T)) -> Result<bool, StartError> {
    let mut odd = false;
    for c in 0..n {
        let p = pivot_row(m, n, c, ctl)?;
        if p != c {
            swap_rows(m, n, p, c, c);
            odd = !odd;
        }
        on_pivot(m[c * n + c]);
        let inv = m[c * n + c].recip();
        for r in c + 1..n {
            let f = m[c * n + r] * inv;
            for k in c..n {
                m[k * n + r] = m[k * n + r] - f * m[k * n + c];
            }
        }
    }
    Ok(odd)
}

fn det_in<T: Real>(a: &[T], n: usize, ctl: Ctl) -> Result<T, StartError> {
    check_square(a, n)?;
    let mut m = a.to_vec();
    let mut d = T::one();
    let odd = eliminate(&mut m, n, ctl, |p| d = d * p)?;
    Ok(if odd { -d } else { d })
}

fn inverse_in<T: Real>(a: &[T], n: usize, ctl: Ctl) -> Result<Vec<T>, StartError> {
    check_square(a, n)?;
    let mut m = a.to_vec();
    let mut b = vec![T::zero(); n * n];
    for i in 0..n {
        b[i * n + i] = T::one();
    }
    for c in 0..n {
        let p = pivot_row(&m, n, c, ctl)?;
        if p != c {
            swap_rows(&mut m, n, p, c, 0);
            swap_rows(&mut b, n, p, c, 0);
        }
        let iv = m[c * n + c].recip();
        for k in 0..n {
            m[k * n + c] = m[k * n + c] * iv;
            b[k * n + c] = b[k * n + c] * iv;
        }
        for r in 0..n {
            if r == c {
                continue;
            }
            let f = m[c * n + r];
            if f.mag() == 0.0 {
                continue;
            }
            for k in 0..n {
                m[k * n + r] = m[k * n + r] - f * m[k * n + c];
                b[k * n + r] = b[k * n + r] - f * b[k * n + c];
            }
        }
    }
    Ok(b)
}

/// The determinant of the column-major `n x n` matrix `a`, by elimination with partial pivoting on `mag`.
///
/// # Errors
/// [`StartError::ZeroPivot`] where the largest candidate of a step is exactly zero (the matrix is singular in the
/// lane; the determinant is zero, and no division was made), [`StartError::NotFinite`] for a NaN or infinite
/// candidate, and [`StartError::Shape`] for a slice that is not `n x n`.
pub fn det<T: Real>(a: &[T], n: usize) -> Result<T, StartError> {
    det_in(a, n, NONE)
}

/// The inverse of the column-major `n x n` matrix `a`, by Gauss-Jordan elimination with partial pivoting on `mag`.
///
/// # Errors
/// As [`det`].
pub fn inverse<T: Real>(a: &[T], n: usize) -> Result<Vec<T>, StartError> {
    inverse_in(a, n, NONE)
}

/// The determinant `det[Q_1 | Q_2 | ...]` of the columns of the planes' orthonormal bases in the order given. A
/// plane's basis has R positive (the unique one), so the determinant carries the phase of the determinant of the
/// unnormalized columns of a complex system, and the volumes only its modulus: the matching determinant of a regular
/// plane and a decaying plane.
///
/// # Errors
/// [`StartError::Shape`] unless the planes share n and their k sum to n; [`StartError::ZeroPivot`] when the planes
/// share a vector in the lane (the determinant is zero), and [`StartError::NotFinite`] as [`det`].
pub fn det_join<T: Real>(planes: &[&Plane<T>]) -> Result<T, StartError> {
    det_join_in(planes, NONE)
}

fn det_join_in<T: Real>(planes: &[&Plane<T>], ctl: Ctl) -> Result<T, StartError> {
    let Some(first) = planes.first() else {
        return Err(StartError::Shape("at least one plane"));
    };
    let n = first.n();
    if planes.iter().any(|p| p.n() != n) || planes.iter().map(|p| p.k()).sum::<usize>() != n {
        return Err(StartError::Shape("planes of one n whose k sum to n"));
    }
    let order: Vec<&&Plane<T>> = if has(ctl, Ctl::JoinReverse) {
        planes.iter().rev().collect()
    } else {
        planes.iter().collect()
    };
    let mut m = Vec::with_capacity(n * n);
    for p in order {
        m.extend_from_slice(p.columns());
    }
    let d = det_in(&m, n, ctl)?;
    if has(ctl, Ctl::DropPhase) {
        return Ok(T::from_f64(d.mag()));
    }
    Ok(d)
}

/// the Frobenius norm as an `f64`, formed from the entries scaled by the largest (no overflow or underflow of the
/// squares)
fn fro<T: Real>(a: &[T]) -> f64 {
    let m = a.iter().fold(0.0, |m, x| nan_max(m, x.mag()));
    if !(m > 0.0 && m.is_finite()) {
        return m;
    }
    m * a
        .iter()
        .map(|x| {
            let v = x.mag() / m;
            v * v
        })
        .sum::<f64>()
        .sqrt()
}

/// the matrix sign function S of a matrix and the number of iterations that formed it
#[derive(Clone, Debug)]
pub struct Sign<T: Real> {
    /// column-major `n x n`; S^2 = I, with the eigenvalues of Re lambda > 0 sent to +1 and those of Re lambda < 0 to
    /// -1
    pub s: Vec<T>,
    pub iterations: usize,
}

/// iterations of the sign function at most
const SIGN_CAP: usize = 60;
/// the iterations that are scaled
const SIGN_SCALED: usize = 8;

/// g = |det X|^(-1/n) as an `f64`: the sum of the logarithms of the pivots in double-double, which has no libm call,
/// then its exponential (1 where that is not a positive finite number: a determinant out of range scales nothing)
fn det_scale<T: Real>(x: &[T], n: usize, ctl: Ctl) -> Result<f64, StartError> {
    let mut m = x.to_vec();
    let mut l = DD::ZERO;
    eliminate(&mut m, n, ctl, |p| l = l + DD::from_f64(p.mag()).ln())?;
    let g = (-(l * DD::from_f64(1.0 / n as f64))).exp().to_f64();
    Ok(if g.is_finite() && g > 0.0 { g } else { 1.0 })
}

/// The matrix sign function of `a` by the scaled Newton iteration X <- (g X + (g X)^-1) / 2. For the first 8
/// iterations g is |det X|^(-1/n), which pulls the geometric mean of the moduli of the eigenvalues to 1; then g = 1.
/// The iteration stops when, after the scaled ones, the relative Frobenius change is at most 10 sqrt(eps), and one
/// more step is taken (the error squares), at most 60 iterations in all.
///
/// # Errors
/// [`StartError::NearAxis`] when the signs of `a + eta R` and `a - eta R` differ by more than 0.1 (eta = eps^(3/4)
/// ||a||_F, R a fixed matrix of small integers over 5 n, entries at most 1/n in modulus). An eigenvalue on the
/// imaginary axis, or within eta of it, has no side the lane can tell: the first steps of such a matrix turn it into
/// rounding noise, and the iteration settles on the sign of a nearby matrix (S^2 = I, commuting with `a`, nothing
/// else to distinguish it), so it would be returned as a result; the two shifts put it on opposite sides, unless R
/// happens to leave it on the axis (a measure-zero coincidence that the check does not see). The sign returned is
/// that of `a` itself. [`StartError::NoConvergence`] at the cap; an iterate that is singular in the lane returns
/// [`StartError::ZeroPivot`]; a NaN or infinite entry returns [`StartError::NotFinite`].
pub fn matrix_sign<T: Real>(a: &[T], n: usize) -> Result<Sign<T>, StartError> {
    sign_in(a, n, NONE)
}

fn sign_in<T: Real>(a: &[T], n: usize, ctl: Ctl) -> Result<Sign<T>, StartError> {
    let sg = sign_core(a, n, ctl)?;
    if has(ctl, Ctl::NoGuard) {
        return Ok(sg);
    }
    let eta = T::EPS.sqrt() * T::EPS.sqrt().sqrt() * fro(a);
    let r = |i: usize| (((7 * (i % n) + 3 * (i / n) + 1) % 11) as f64 - 5.0) / (5.0 * n as f64);
    let (mut plus, mut minus) = (a.to_vec(), a.to_vec());
    for i in 0..n * n {
        let e = T::from_f64(eta * r(i));
        plus[i] = plus[i] + e;
        minus[i] = minus[i] - e;
    }
    let (sp, sm) = (sign_core(&plus, n, ctl), sign_core(&minus, n, ctl));
    let change = match (sp, sm) {
        (Ok(p), Ok(m)) => {
            let d: Vec<T> = p.s.iter().zip(&m.s).map(|(&x, &y)| x - y).collect();
            fro(&d) / fro(&p.s)
        }
        _ => f64::INFINITY,
    };
    if change.is_nan() || change > 0.1 {
        return Err(StartError::NearAxis { change });
    }
    Ok(sg)
}

fn sign_core<T: Real>(a: &[T], n: usize, ctl: Ctl) -> Result<Sign<T>, StartError> {
    check_square(a, n)?;
    let half = T::from_f64(0.5);
    let mut x = a.to_vec();
    if has(ctl, Ctl::WrongJ0) && n > 1 {
        x[n] = x[n] * T::from_f64(1.001);
    }
    let tol = if has(ctl, Ctl::EarlyStop) {
        0.1
    } else {
        10.0 * T::EPS.sqrt()
    };
    let mut change = f64::INFINITY;
    let cap = if has(ctl, Ctl::LowCap) || has(ctl, Ctl::NoReport) {
        4
    } else {
        SIGN_CAP
    };
    for it in 0..cap {
        let xi = inverse_in(&x, n, ctl)?;
        let scaled = it < SIGN_SCALED && !has(ctl, Ctl::NoScale);
        let mut xn = vec![T::zero(); n * n];
        if scaled {
            let g = T::from_f64(det_scale(&x, n, ctl)?);
            let gi = g.recip();
            for i in 0..n * n {
                xn[i] = (g * x[i] + xi[i] * gi) * half;
            }
        } else {
            for i in 0..n * n {
                xn[i] = half * (x[i] + xi[i]);
            }
        }
        let diff: Vec<T> = xn.iter().zip(&x).map(|(&p, &q)| p - q).collect();
        change = fro(&diff) / fro(&xn);
        x = xn;
        let past_scaling = it + 1 >= SIGN_SCALED || has(ctl, Ctl::NoScale) || has(ctl, Ctl::EarlyStop);
        if past_scaling && change <= tol {
            if has(ctl, Ctl::EarlyStop) {
                return Ok(Sign {
                    s: x,
                    iterations: it + 1,
                });
            }
            let xi = inverse_in(&x, n, ctl)?;
            for i in 0..n * n {
                x[i] = half * (x[i] + xi[i]);
            }
            return Ok(Sign {
                s: x,
                iterations: it + 2,
            });
        }
    }
    if has(ctl, Ctl::NoReport) {
        return Ok(Sign { s: x, iterations: cap });
    }
    Err(StartError::NoConvergence {
        iterations: cap,
        change,
    })
}

/// P = (I -+ S) / 2, the projector on the invariant subspace of `side`
fn projector<T: Real>(s: &[T], n: usize, side: Side, ctl: Ctl) -> Vec<T> {
    let half = T::from_f64(0.5);
    let decaying = (side == Side::Decaying) != has(ctl, Ctl::WrongSide);
    (0..n * n)
        .map(|i| {
            let id = if i % n == i / n { T::one() } else { T::zero() };
            if decaying {
                (id - s[i]) * half
            } else {
                (id + s[i]) * half
            }
        })
        .collect()
}

/// the rank of the projector: (n -+ Re tr S) / 2 rounded, which the trace must show to 0.25
fn projector_rank<T: Real>(s: &[T], n: usize, side: Side) -> Result<usize, f64> {
    let tr: f64 = (0..n).map(|i| s[i * n + i].re_f64()).sum();
    let r = match side {
        Side::Decaying => (n as f64 - tr) / 2.0,
        Side::Growing => (n as f64 + tr) / 2.0,
    };
    let k = r.round();
    if (r - k).abs() <= 0.25 && k >= 0.0 {
        Ok(k as usize)
    } else {
        Err(r)
    }
}

/// The basis `P F` of the start plane of `side` of the frozen matrix `j0`: P = (I -+ S) / 2 the projector on its
/// invariant subspace of Re lambda < 0 ([`Side::Decaying`]) or > 0, S = [`matrix_sign`]`(j0)`, and `frame` a fixed
/// column-major `n x k` matrix, k the rank of P. The columns span the subspace when no combination of the frame's
/// columns lies in the kernel of P, and are not orthonormal ([`Plane::new`] orthonormalizes them). The frame fixes
/// the orientation: with a frame that does not depend on `j0` the basis varies continuously with `j0`, so the sign of
/// a determinant built from the plane changes only where the planes meet.
///
/// # Errors
/// As [`matrix_sign`]; [`StartError::Dimension`] when the trace of S does not give an integer rank (an eigenvalue
/// near the imaginary axis) or the frame's k is not that rank; [`StartError::Shape`] for slices of the wrong length.
pub fn stable_plane_framed<T: Real>(j0: &[T], n: usize, side: Side, frame: &[T]) -> Result<Vec<T>, StartError> {
    start_in(j0, n, side, Some(frame), NONE)
}

/// [`stable_plane_framed`] with the frame chosen from the projector: the k unit columns that a pivoted Gram-Schmidt
/// of P picks (the largest remaining norm first), taken in increasing order of index, so the basis is columns of P
/// itself. The columns picked can change with `j0`, and then the orientation of the plane changes with them: use
/// [`stable_plane_framed`] where the sign of a determinant matters.
///
/// # Errors
/// As [`stable_plane_framed`].
pub fn stable_plane<T: Real>(j0: &[T], n: usize, side: Side) -> Result<Vec<T>, StartError> {
    start_in(j0, n, side, None, NONE)
}

fn start_in<T: Real>(j0: &[T], n: usize, side: Side, frame: Option<&[T]>, ctl: Ctl) -> Result<Vec<T>, StartError> {
    if let Some(f) = frame {
        if n > 0 && f.len() % n != 0 {
            return Err(StartError::Shape("a frame of n x k entries"));
        }
    }
    let sg = sign_in(j0, n, ctl)?;
    let frame_k = frame.map_or(0, |f| f.len() / n);
    let k = projector_rank(&sg.s, n, side).map_err(|rank| StartError::Dimension { rank, k: frame_k })?;
    if k == 0 {
        return Err(StartError::Dimension { rank: 0.0, k: frame_k });
    }
    let p = projector(&sg.s, n, side, ctl);
    let mut basis = match frame {
        Some(f) => {
            if f.len() / n != k {
                return Err(StartError::Dimension {
                    rank: k as f64,
                    k: f.len() / n,
                });
            }
            let mut b = vec![T::zero(); n * k];
            for c in 0..k {
                for i in 0..n {
                    let mut t = T::zero();
                    for j in 0..n {
                        t = t + p[j * n + i] * f[c * n + j];
                    }
                    b[c * n + i] = t;
                }
            }
            b
        }
        None => {
            let cols = pivoted_columns(&p, n, k);
            cols.iter()
                .flat_map(|&c| p[c * n..(c + 1) * n].iter().copied())
                .collect()
        }
    };
    if has(ctl, Ctl::SwapCols) && k >= 2 {
        for i in 0..n {
            basis.swap(i, n + i);
        }
    }
    Ok(basis)
}

/// the indices, in increasing order, of the k columns of the column-major `n x n` matrix `p` that a Gram-Schmidt
/// picking the largest remaining norm each time chooses
fn pivoted_columns<T: Real>(p: &[T], n: usize, k: usize) -> Vec<usize> {
    let mut w = p.to_vec();
    let mut chosen: Vec<usize> = vec![];
    for _ in 0..k {
        let mut best = (-1.0f64, 0usize);
        for c in (0..n).filter(|c| !chosen.contains(c)) {
            let v = fro(&w[c * n..(c + 1) * n]);
            if v > best.0 {
                best = (v, c);
            }
        }
        let j = best.1;
        chosen.push(j);
        let nrm = (0..n).fold(T::zero(), |s, i| s + w[j * n + i].abs2()).sqrt();
        let inv = nrm.recip();
        let q: Vec<T> = (0..n).map(|i| w[j * n + i] * inv).collect();
        for c in (0..n).filter(|c| !chosen.contains(c)) {
            let d = (0..n).fold(T::zero(), |s, i| s + q[i].conj() * w[c * n + i]);
            for i in 0..n {
                w[c * n + i] = w[c * n + i] - d * q[i];
            }
        }
    }
    chosen.sort_unstable();
    chosen
}

/// [`det`] under a deliberate error
#[cfg(feature = "mutate")]
pub fn det_controlled<T: Real>(a: &[T], n: usize, c: crate::control::StartControl) -> Result<T, StartError> {
    det_in(a, n, c.into())
}

/// [`inverse`] under a deliberate error
#[cfg(feature = "mutate")]
pub fn inverse_controlled<T: Real>(a: &[T], n: usize, c: crate::control::StartControl) -> Result<Vec<T>, StartError> {
    inverse_in(a, n, c.into())
}

/// [`matrix_sign`] under a deliberate error
#[cfg(feature = "mutate")]
pub fn matrix_sign_controlled<T: Real>(
    a: &[T],
    n: usize,
    c: crate::control::StartControl,
) -> Result<Sign<T>, StartError> {
    sign_in(a, n, c.into())
}

/// [`stable_plane_framed`] under a deliberate error
#[cfg(feature = "mutate")]
pub fn stable_plane_framed_controlled<T: Real>(
    j0: &[T],
    n: usize,
    side: Side,
    frame: &[T],
    c: crate::control::StartControl,
) -> Result<Vec<T>, StartError> {
    start_in(j0, n, side, Some(frame), c.into())
}

/// [`stable_plane`] under a deliberate error
#[cfg(feature = "mutate")]
pub fn stable_plane_controlled<T: Real>(
    j0: &[T],
    n: usize,
    side: Side,
    c: crate::control::StartControl,
) -> Result<Vec<T>, StartError> {
    start_in(j0, n, side, None, c.into())
}

/// [`det_join`] under a deliberate error
#[cfg(feature = "mutate")]
pub fn det_join_controlled<T: Real>(planes: &[&Plane<T>], c: crate::control::StartControl) -> Result<T, StartError> {
    det_join_in(planes, c.into())
}
