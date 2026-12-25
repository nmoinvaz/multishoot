//! Taylor tables: the series of a problem's coefficient functions about the start of each step of a path, every step
//! cut by the width at which the *stored* series have converged, and a lookup that shifts a step's series to any point
//! inside it.
//!
//! A system `y' = J(x) y` whose coefficients are known only numerically (a background that was itself integrated) needs
//! the Taylor coefficients of every entry of J about the start of each of the integrator's steps. The caller supplies
//! them at any point ([`SeriesSource`]); the table keeps them at chosen points and serves any point in between by
//! shifting. The library knows nothing of any one problem.
//!
//! # The step rule
//!
//! The series of a function about a point converge only within the distance to its nearest singularity, and the
//! functions the table stores can have singularities that the source's own data lack: a product of a regular background
//! with `1/r^2` has a pole at `r = 0` where the background is regular, so a step as long as the background's runs past
//! the radius of the stored function and the shifted series are wrong (by hundreds of percent near the pole).
//! The table therefore cuts each step by the stored functions' own series.
//!
//! With the coefficients `c_0 ..= c_(nb-1)` of one function about the step start, `t_k(h) = |c_k| h^k` and
//! `S(h) = sum_j t_j(h)`, the **width** `w` of the step is the largest `h <= cap` with
//!
//! ```text
//! t_k(h) <= tail * S(h) + atol    for k = nb - last ..= nb - 1, for every stored function,
//! ```
//!
//! and the step is `min(fraction * w, limit)`, `limit` the least of the distance to the end of the path, to the end of
//! the source's piece ([`SeriesSource::series`] returns it) and [`Opts::hmax`], and `cap = limit / fraction`. The
//! fraction leaves the rest of the width for a consumer's own step from inside the table step: its reach is
//! `|x0 - start| + h`, at most `fraction * w + h`. **A fraction that is right for one consumer is wrong for a looser
//! one**: the consumer's longest step must stay within `(1 - fraction) w`, or the series it sums are past `tail`. The
//! plane stepper does not depend on the fraction for this: [`TableJets`] is a [`JetSource`] with a
//! [`limit`](JetSource::limit), which caps each plane step at the width. Another consumer of [`Table::shifted`] has to
//! keep its own steps within [`Table::headroom`].
//!
//! The test measures the dropped tail by the last `last` terms, as the planner of [`crate::taylor`] does. It is blind to
//! a series whose last `last` coefficients vanish by a symmetry of the function about the step start: `1 / (1 - x^3)`
//! about 0 has `c_k = 0` unless `k` is a multiple of 3, and with `last` = 2 the test sees only zeros and passes at
//! any h. A function with a symmetry of period p needs `last` > p; the default is 4.
//!
//! **Why a bisection.** With `k_bar(h)` the mean order of the terms weighted by `t_j(h)`,
//! `d ln(t_k / S) / d ln h = k - k_bar(h)`. `k_bar <= nb - 1`, so the ratio of the term of order `nb - 1` is
//! nondecreasing and the set where it is at most `tail` is an interval `(0, h_1]`; the ratio of order `nb - 2` is
//! nondecreasing while `k_bar <= nb - 2`, and so on. That is all that is shown: where `k_bar` exceeds `nb - j` the test of
//! order `nb - j` can pass again beyond a failure (a series dominated by its last terms). The search halves `h` down
//! from `cap` until the test passes at some `h` and fails at `2h`, then bisects between them (53 steps), so the step
//! ends at a point where the test passed and the one just beyond it failed, whether or not the passing set is an
//! interval, and its resolution is relative to `w`. It is **not** a bound on the truncation error: the test reads the
//! last terms of series that are only as good as the source's, and `tail` is the share of the sum they may carry.
//!
//! The terms are formed from a mantissa and a power of two (aligned to the largest), so `|c_k| h^k` neither overflows
//! nor underflows where `c_k` and `h^k` are in range of `f64` and their product is not; the plain products would give
//! zero last terms, and a step to the end of the path, for a function with `c_58` of order `1e290` (the control
//! `TableControl::Unscaled` of the feature `mutate`). Only IEEE operations are used, so the step points are the same
//! bits on every platform and backend.
//!
//! # Scaled steps
//!
//! A pole at distance d gives coefficients of size `d^-(k+1)`, and every part of a multidouble shares `f64`'s range, so
//! the series of order `nb - 1` overflows at `d = f64::MAX^(-1/nb)` times the function's scale. A source that overrides
//! [`SeriesSource::series_scaled`] gets past it. Where `series` returns a coefficient that is not finite, the table asks
//! for the coefficients `c_k 2^(q k)` instead, the series in the variable `t 2^-q`. It tries `q` the exponent of the
//! previous step's width (of `limit` on the first step), then lowers it by `max(1, 512 / nb)` until every coefficient is
//! finite, down to -1000, and returns [`Error::NotFinite`] from the last attempt where none is. A source that does not
//! override the method gets the plain attempt's [`Error::NotFinite`], as before.
//!
//! The rule is exactly invariant under the scaling (it reads mantissas and powers of two), so the step is the one the
//! unscaled series would have given: the search runs on the scaled coefficients with the cap `limit / fraction 2^q`, and
//! the width is its result times `2^q`. Where that cap is itself beyond 2^1000 (a `fraction` near 2^-1074, or a deep
//! `q`), the variable is raised by the power of two that brings it back, with the same exact covariance. A width beyond
//! `f64`'s range is stored as infinite, and the step is still `fraction` times it, formed with the powers of two last.
//! The step stores `q` ([`Table::scale`]) and the scaled coefficients ([`Table::series`]). [`Table::shifted_scaled`]
//! shifts them in the scaled variable; [`Table::shifted`] would have to unscale them, and panics where that overflows.
//!
//! The step points and widths are the plain table's bit for bit. A stored part whose scaled value is below `f64`'s normal
//! range is not: the subnormal spacing rounds it, and the lane's renormalization can carry that into the part above, so
//! the scaled series equals the plain one times `2^(q k)` there to within 2^-1070 in value, not in bits.
//!
//! # Limits
//!
//! * **A singularity on or near the path, for a source without `series_scaled`.** A pole at distance d gives
//!   coefficients of size `d^-(k+1)`, so the series of order `nb - 1` overflows at `d = f64::MAX^(-1/nb)` times the
//!   function's scale: 5.3e-11 at nb 30 and 7.3e-6 at nb 60 by the formula, and `NotFinite` is returned there (measured
//!   on a march toward the pole of `1/(x - 5)`: at 5.27e-11 in `DD` and 7.13e-6 in `QD`); in `f64`, where the step stops
//!   moving `x` first, [`Error::Stall`].
//! * **A singularity on the path, for a source with it.** The table reaches `Error::Stall`: the step no longer moves `x`.
//!   For `1/(x - 5)` that is 8.9e-15 below the pole in `f64` and 1.3e-14 in `DD` and `QD`, 10 and 15 ulps.
//! * **A plane over a scaled step.** [`TableJets`] reads [`Table::shifted`], which panics on a scaled step whose unscaled
//!   coefficients overflow: a plane stepper cannot run over one. The plane stepper has no scaled variable.
//! * **Underflow.** The stored coefficients are in `f64`'s range too. Where `d^-(k+1)` underflows to zero (a pole far from
//!   the path, a function of tiny scale) the rule sees no tail and the table takes the cap step `limit`, silently. A pole
//!   at `p = 5 2^100` to `5 2^900` with the path `[0, p / 2]` gives one step of `p / 2` in `f64`, `DD` and `QD`, where a
//!   pole at 5 gives 15, 21 and 22 steps. The ladder only lowers `q`; no scaled step is tried to raise small coefficients.
//! * **The consumer's reach**, above: the table does not know the consumer's step. [`TableJets`] caps the plane's; any
//!   other consumer must read [`Table::headroom`].
//! * **`last`**, above: a symmetry of the function about a step start.
//!
//! # The lookup
//!
//! [`Table::shifted`] takes the stored series of the step that holds `x0` (a boundary belongs to the step that starts
//! there) and shifts it by `delta = x0 - start`, formed in the lane's own type: the difference of two `f64` numbers is
//! exact in `DD`, `QD` and `OD`, and rounded in `f64` where the two are not within a factor of 2 of each other.
//! [`Table::shifted_scaled`] does the same for a scaled step, by `delta 2^-q`, and gives the jets in the scaled variable.
//!
//! [`Table::headroom`] gives `width - |x0 - start|`, how far a step from `x0` stays inside the converged width.
use crate::bits::{ilog2, pow2};
use crate::plane::{JetSource, Jets, Real};
use std::fmt;

#[cfg(feature = "mutate")]
use crate::control::TableControl;

/// What the caller supplies: the Taylor series of its functions about any point of the path
pub trait SeriesSource<T: Real> {
    /// the number of functions F
    fn functions(&self) -> usize;
    /// The coefficients `0..nb` of every function about `x0`, `out[f * nb + k]` (`out.len() == F nb`), for a path that
    /// runs in the direction `dir` (+1 or -1). At a boundary of the source's own pieces, the piece that starts at `x0`
    /// in that direction is read. Returns the farthest point, in that direction, up to which these series hold (the end
    /// of the piece), or `dir` times infinity where they hold without limit.
    fn series(&self, x0: f64, dir: f64, nb: usize, out: &mut [T]) -> f64;
    /// The same series in the variable `t 2^-q`, for a source whose coefficients overflow `f64`'s range near a
    /// singularity: `out[f * nb + k]` is `c_k 2^(q k)`, `c_k` the coefficient of `series`, and the return is `series`'s.
    /// The table calls it only where `series` returned a coefficient that is not finite ([module docs](self)). The
    /// source forms each scaled coefficient without the overflowing intermediate (for a pole at distance d,
    /// `(c_(k-1) 2^q) / d` and not `(c_(k-1) / d) 2^q`); a coefficient that is the exact power of two times the plain one
    /// gives the step the plain series would have given. The default is `None`: no scaled form, and the table returns
    /// [`Error::NotFinite`] as it does for any source that does not override this.
    fn series_scaled(&self, _x0: f64, _dir: f64, _nb: usize, _q: i32, _out: &mut [T]) -> Option<f64> {
        None
    }
}

/// The settings of [`Table::build`]
#[derive(Clone, Debug)]
pub struct Opts {
    /// coefficients stored per function, 2 ..= 1000
    pub nb: usize,
    /// the share of the sum that the last `last` terms may carry, positive
    pub tail: f64,
    /// how many of the last coefficients the test reads, 1 ..= nb (a `last` of nb reads `c_0`, which no tail passes).
    /// The default is 4, or nb - 1 where nb is smaller: a series whose last three coefficients vanish by a symmetry of
    /// period 3 is still seen
    pub last: usize,
    /// a step is this share of the width, in (0, 1]
    pub fraction: f64,
    /// the longest step
    pub hmax: f64,
    /// an absolute floor under the test, in the units of the function (0: none), for a function that is zero up to
    /// noise
    pub atol: f64,
    /// the most steps before `Error::TooManySteps`
    pub max_steps: usize,
    /// the deliberate error of a control
    #[cfg(feature = "mutate")]
    pub control: TableControl,
}

impl Opts {
    /// `nb` coefficients and `tail`, with `last` 4 (nb - 1 where that is less), `fraction` 0.3, no `hmax`, no `atol` and a
    /// million steps at most
    pub fn new(nb: usize, tail: f64) -> Opts {
        Opts {
            nb,
            tail,
            last: 4.min(nb.saturating_sub(1).max(1)),
            fraction: 0.3,
            hmax: f64::INFINITY,
            atol: 0.0,
            max_steps: 1_000_000,
            #[cfg(feature = "mutate")]
            control: TableControl::None,
        }
    }
}

/// Why a table could not be built
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Error {
    /// the series of function `f` at `x` has a coefficient of order `k` that is NaN or infinite: a source that is wrong, or
    /// a singularity so near that the coefficient overflows `f64` (see the module's limits)
    NotFinite { x: f64, f: usize, k: usize },
    /// no step from `x` moves it: a singularity at `x` (or within rounding of it), or a source that ends its piece there
    Stall { x: f64 },
    /// `Opts::max_steps` steps were taken and the path was not at its end, at `x`
    TooManySteps { x: f64 },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Error::NotFinite { x, f: func, k } => {
                write!(
                    f,
                    "table: coefficient {k} of function {func} about x = {x} is not finite"
                )
            }
            Error::Stall { x } => write!(f, "table: no step from x = {x} moves it (a singularity there)"),
            Error::TooManySteps { x } => write!(f, "table: too many steps, at x = {x}"),
        }
    }
}

impl std::error::Error for Error {}

/// `x` times 2^e, by exact powers: an IEEE product at every stage, saturating at 0 and infinity
fn scale2(mut x: f64, e: i64) -> f64 {
    let mut e = e.clamp(-2300, 2300);
    while e > 1000 {
        x *= pow2(1000);
        e -= 1000;
    }
    while e < -1000 {
        x *= pow2(-1000);
        e += 1000;
    }
    x * pow2(e as i32)
}

/// the mantissa in [1, 2) and the exponent of a positive finite `a`, exactly (a subnormal is normalized first)
fn frexp2(a: f64) -> (f64, i32) {
    let (a, adj) = if a < f64::MIN_POSITIVE {
        (a * pow2(64), -64)
    } else {
        (a, 0)
    };
    let bits = a.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i32 - 1023;
    (
        f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52)),
        e + adj,
    )
}

/// The coefficients of one function as mantissas in [1, 2) (0 for a zero coefficient) and exponents
struct Terms {
    m: Vec<f64>,
    e: Vec<i32>,
}

impl Terms {
    fn of<T: Real>(c: &[T]) -> Terms {
        let mut m = Vec::with_capacity(c.len());
        let mut e = Vec::with_capacity(c.len());
        for x in c {
            let a = x.to_f64().abs();
            if a == 0.0 {
                m.push(0.0);
                e.push(0);
            } else {
                let (mm, ee) = frexp2(a);
                m.push(mm);
                e.push(ee);
            }
        }
        Terms { m, e }
    }

    /// the terms in the variable `2^s` times as large: the coefficient `k` times `2^(s k)`
    fn raised(&mut self, s: i64) {
        for (k, e) in self.e.iter_mut().enumerate() {
            if self.m[k] != 0.0 {
                *e += (s * k as i64) as i32;
            }
        }
    }

    /// whether `t_k(h) <= tail S(h) + atol` for the last `last` orders, the terms scaled by the power of two of the
    /// largest
    fn passes(&self, h: f64, last: usize, tail: f64, atol: f64) -> bool {
        let nb = self.m.len();
        let (mh, q) = frexp2(h);
        let q = q as i64;
        let mut emax = i64::MIN;
        for k in 0..nb {
            if self.m[k] != 0.0 {
                emax = emax.max(self.e[k] as i64 + q * k as i64);
            }
        }
        if emax == i64::MIN {
            return true;
        }
        let mut hk = 1.0;
        let mut sum = 0.0;
        let mut worst = 0.0f64;
        for k in 0..nb {
            if self.m[k] != 0.0 {
                let t = scale2(self.m[k] * hk, self.e[k] as i64 + q * k as i64 - emax);
                sum += t;
                if k + last >= nb {
                    worst = worst.max(t);
                }
            }
            hk *= mh;
        }
        let floor = if atol > 0.0 { scale2(atol, -emax) } else { 0.0 };
        worst <= tail * sum + floor
    }

    /// the same test in plain `f64` products, which underflow (a control)
    #[cfg(feature = "mutate")]
    fn passes_plain(&self, h: f64, last: usize, tail: f64, atol: f64) -> bool {
        let nb = self.m.len();
        let mut hk = 1.0;
        let mut sum = 0.0;
        let mut worst = 0.0f64;
        for k in 0..nb {
            let t = if self.m[k] == 0.0 {
                0.0
            } else {
                scale2(self.m[k], self.e[k] as i64) * hk
            };
            sum += t;
            if k + last >= nb {
                worst = worst.max(t);
            }
            hk *= h;
        }
        worst <= tail * sum + atol
    }
}

/// The power of two by which the variable of a scaled step's width search must be raised for its cap, `limit / fraction`
/// in the variable of `2^q`, to be an `f64` there: 0 where it is
fn cap_shift(limit: f64, fraction: f64, q: i32) -> i64 {
    let top = i64::from(frexp2(limit).1) - i64::from(frexp2(fraction).1) + 1 - i64::from(q);
    (top - 1000).max(0)
}

/// The width of a step: the end of the search for the largest `h` up to `cap` at which every function passes (module
/// docs); 0 where no positive `h` passes or `cap` is not a positive number
fn width_of(terms: &[Terms], cap: f64, o: &Opts, tail: f64) -> f64 {
    // a cap past f64's range (`limit / fraction` overflowing) is f64::MAX; the search never halves an infinity
    let cap = cap.min(f64::MAX);
    if cap.is_nan() || cap <= 0.0 {
        return 0.0;
    }
    let ok = |h: f64| {
        #[cfg(feature = "mutate")]
        if o.control == TableControl::Unscaled {
            return terms.iter().all(|t| t.passes_plain(h, o.last, tail, o.atol));
        }
        terms.iter().all(|t| t.passes(h, o.last, tail, o.atol))
    };
    if ok(cap) {
        return cap;
    }
    let mut hi = cap;
    let mut lo = 0.5 * cap;
    while !ok(lo) {
        hi = lo;
        lo *= 0.5;
        if lo == 0.0 {
            return 0.0;
        }
    }
    for _ in 0..53 {
        let mid = lo + 0.5 * (hi - lo);
        if ok(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo
}

/// the function and order of the first coefficient of `buf` (`nf` rows of `nb`) that is not finite
fn non_finite<T: Real>(buf: &[T], nb: usize) -> Option<(usize, usize)> {
    buf.iter()
        .position(|v| !v.to_f64().is_finite())
        .map(|i| (i / nb, i % nb))
}

/// `x` times 2^e, by exact powers in steps that stay in range: infinite where the product overflows
fn scale_by<T: Real>(mut x: T, mut e: i64) -> T {
    e = e.clamp(-2300, 2300);
    while e > 1000 {
        x = x * T::from_f64(pow2(1000));
        e -= 1000;
    }
    while e < -1000 {
        x = x * T::from_f64(pow2(-1000));
        e += 1000;
    }
    x * T::from_f64(pow2(e as i32))
}

/// The scaled series at `x` for a step whose plain series (`plain`, the error for its first coefficient that is not
/// finite) is not: the first rung of the ladder ([module docs](self)) whose coefficients are all finite, as `(valid, q)`.
/// `first` is the distance the rung `q` is taken from, the previous step's width or the reach of the first step. The error
/// is `plain` where the source has no scaled form, and the last rung's first coefficient that is not finite where none is.
fn scaled_series<T: Real, S: SeriesSource<T>>(
    src: &S,
    x: f64,
    dir: f64,
    opts: &Opts,
    first: f64,
    plain: Error,
    buf: &mut [T],
) -> Result<(f64, i32), Error> {
    let nb = opts.nb;
    let rung = (512 / nb).max(1) as i32;
    let mut q = if first > 0.0 && first.is_finite() {
        ilog2(first)
    } else {
        0
    }
    .clamp(-1000, 1000);
    loop {
        let Some(valid) = src.series_scaled(x, dir, nb, q, buf) else {
            return Err(plain);
        };
        let Some((f, k)) = non_finite(buf, nb) else {
            return Ok((valid, q));
        };
        if q == -1000 {
            return Err(Error::NotFinite { x, f, k });
        }
        #[cfg(feature = "mutate")]
        if opts.control == TableControl::NoLadder {
            return Err(Error::NotFinite { x, f, k });
        }
        q = (q - rung).max(-1000);
    }
}

/// The first `kj` coefficients of the polynomial `c` (about its start) about the point `delta` from it: the repeated
/// synthetic division, `c.len() kj` multiply-adds. Entries of `c` past `kj` hold intermediate values on return.
pub fn shift<T: Real>(c: &mut [T], delta: T, kj: usize) {
    let nb = c.len();
    if nb == 0 {
        return;
    }
    for i in 0..kj.min(nb) {
        for m in (i..nb - 1).rev() {
            c[m] = c[m] + delta * c[m + 1];
        }
    }
}

/// The series of F functions about the start of each step of a path, every step cut by the stored functions' own width
#[derive(Clone, Debug)]
pub struct Table<T: Real> {
    dir: f64,
    nb: usize,
    nf: usize,
    start: Vec<f64>,
    end: Vec<f64>,
    width: Vec<f64>,
    /// the exponent of each step's scaling, 0 for a plain step ([module docs](self))
    q: Vec<i32>,
    /// `c[(step * nf + f) * nb + k]`
    c: Vec<T>,
    #[cfg(feature = "mutate")]
    control: TableControl,
}

impl<T: Real> Table<T> {
    /// The table of `src`'s functions along the path from `xa` to `xb` (either order): each step starts where the last
    /// ended, its series is the source's about the start, and it ends at `min(fraction w, limit)` ([module docs](self)).
    ///
    /// # Panics
    /// A path that is not finite or has no length, `nb` outside 2..=1000, `last` outside 1..=nb, a `tail` that is not in
    /// (0, 1], `fraction` outside (0, 1], an `hmax` that is not positive, a source with no function.
    pub fn build<S: SeriesSource<T>>(src: &S, xa: f64, xb: f64, opts: &Opts) -> Result<Table<T>, Error> {
        assert!(
            xa.is_finite() && xb.is_finite() && xa != xb,
            "Table::build: the path {xa} to {xb} has no length"
        );
        let nb = opts.nb;
        assert!((2..=1000).contains(&nb), "Table::build: nb = {nb} must be in 2..=1000");
        assert!(
            (1..=nb).contains(&opts.last),
            "Table::build: last = {} must be in 1..={nb}",
            opts.last
        );
        assert!(
            opts.tail > 0.0 && opts.tail <= 1.0,
            "Table::build: tail {:e} must be in (0, 1]",
            opts.tail
        );
        assert!(
            opts.atol >= 0.0,
            "Table::build: atol {:e} must not be negative",
            opts.atol
        );
        assert!(
            opts.fraction > 0.0 && opts.fraction <= 1.0,
            "Table::build: fraction {} must be in (0, 1]",
            opts.fraction
        );
        assert!(opts.hmax > 0.0, "Table::build: hmax {:e} must be positive", opts.hmax);
        let nf = src.functions();
        assert!(nf >= 1, "Table::build: the source has no function");
        #[allow(unused_mut)]
        let mut fraction = opts.fraction;
        #[allow(unused_mut)]
        let mut tail = opts.tail;
        #[cfg(feature = "mutate")]
        {
            if opts.control == TableControl::FractionOne {
                fraction = 1.0;
            }
            if opts.control == TableControl::LooseTail {
                tail = 1e-5;
            }
        }
        let dir = if xb > xa { 1.0 } else { -1.0 };
        let mut t = Table {
            dir,
            nb,
            nf,
            start: Vec::new(),
            end: Vec::new(),
            width: Vec::new(),
            q: Vec::new(),
            c: Vec::new(),
            #[cfg(feature = "mutate")]
            control: opts.control,
        };
        let mut buf = vec![T::zero(); nf * nb];
        let mut x = xa;
        while (xb - x) * dir > 0.0 {
            if t.start.len() >= opts.max_steps {
                return Err(Error::TooManySteps { x });
            }
            let mut valid = src.series(x, dir, nb, &mut buf);
            let mut q = 0;
            let mut scaled = false;
            if let Some((f, k)) = non_finite(&buf, nb) {
                scaled = true;
                let ahead = ((valid - x) * dir).min((xb - x).abs());
                let reach = if ahead > 0.0 { ahead } else { (xb - x).abs() };
                let first = t.width.last().copied().unwrap_or_else(|| reach.min(opts.hmax));
                (valid, q) = scaled_series(src, x, dir, opts, first, Error::NotFinite { x, f, k }, &mut buf)?;
                #[cfg(feature = "mutate")]
                if opts.control == TableControl::NoExponent {
                    q = 0;
                }
            }
            let to_valid = (valid - x) * dir;
            if to_valid.is_nan() || to_valid <= 0.0 {
                return Err(Error::Stall { x });
            }
            // the nearer of the source's piece end and the path's end, compared by coordinate in the path's direction (a
            // tie: the path's end), not by the rounded distances
            #[allow(unused_mut)]
            let mut stop = if (valid - xb) * dir < 0.0 { valid } else { xb };
            #[cfg(feature = "mutate")]
            if opts.control == TableControl::IgnoreValidTo {
                stop = xb;
            }
            let to_stop = (stop - x).abs();
            let limit = to_stop.min(opts.hmax);
            let mut terms: Vec<Terms> = (0..nf).map(|f| Terms::of(&buf[f * nb..(f + 1) * nb])).collect();
            let cap = limit / fraction;
            #[allow(unused_mut)]
            let mut cap_q = q;
            #[cfg(feature = "mutate")]
            if opts.control == TableControl::CapUnscaled {
                cap_q = 0;
            }
            let mut cap_s = scale2(cap, -i64::from(cap_q));
            let mut qw = i64::from(q);
            #[allow(unused_mut)]
            let mut up = if scaled { cap_shift(limit, fraction, cap_q) } else { 0 };
            #[cfg(feature = "mutate")]
            if opts.control == TableControl::NoCapShift {
                up = 0;
            }
            if up > 0 {
                terms.iter_mut().for_each(|t| t.raised(up));
                cap_s = scale2(limit, -(i64::from(cap_q) + up)) / fraction;
                qw += up;
            }
            let w_s = width_of(&terms, cap_s, opts, tail);
            let w = scale2(w_s, qw);
            #[allow(unused_mut)]
            let mut split = !w.is_finite();
            #[cfg(feature = "mutate")]
            if opts.control == TableControl::NoStepScale {
                split = false;
            }
            #[allow(unused_mut)]
            let mut h = if split {
                let (m, e) = frexp2(fraction);
                scale2(w_s * (m / 2.0), i64::from(e) + 1 + qw).min(limit)
            } else {
                (fraction * w).min(limit)
            };
            #[cfg(feature = "mutate")]
            if opts.control == TableControl::Wide {
                h = limit;
            }
            let at_stop = h >= to_stop;
            let mut x1 = if at_stop { stop } else { x + dir * h };
            // the endpoint is rounded to an f64: a step that came out longer than `hmax` is moved inward
            while !at_stop && x1 != x && (x1 - x).abs() > opts.hmax {
                x1 = if dir > 0.0 { x1.next_down() } else { x1.next_up() };
            }
            if x1 == x || (x1 - x) * dir <= 0.0 {
                return Err(Error::Stall { x });
            }
            t.start.push(x);
            t.end.push(x1);
            t.width.push(w);
            t.q.push(q);
            t.c.extend_from_slice(&buf);
            x = x1;
        }
        Ok(t)
    }

    /// the number of steps
    pub fn steps(&self) -> usize {
        self.start.len()
    }

    /// the number of functions
    pub fn functions(&self) -> usize {
        self.nf
    }

    /// the coefficients stored per function
    pub fn nb(&self) -> usize {
        self.nb
    }

    /// the direction of the path: +1 or -1
    pub fn direction(&self) -> f64 {
        self.dir
    }

    /// the start (the series' centre) and the end of step `i`, in path order
    pub fn bounds(&self, i: usize) -> (f64, f64) {
        (self.start[i], self.end[i])
    }

    /// The width found at the start of step `i`: the end of the search, a distance at which every stored series passes
    /// the tail test and, unless it is the search cap `limit / fraction`, twice which fails. Where the passing set is an
    /// interval (the cases the module's derivation covers) every shorter distance passes too; where it is not (a series
    /// dominated by its last terms) only this point is certain, and the width is a point, not an interval. A scaled
    /// step's width beyond `f64`'s range is infinite.
    pub fn width(&self, i: usize) -> f64 {
        self.width[i]
    }

    /// The exponent `q` of step `i`: 0 for a plain step; otherwise the stored coefficients are `c_k 2^(q k)`, those of the
    /// series in `t 2^-q` ([module docs](self))
    ///
    /// # Panics
    /// A step outside the table.
    pub fn scale(&self, i: usize) -> i32 {
        assert!(i < self.steps(), "Table::scale: step {i} of {}", self.steps());
        self.q[i]
    }

    /// The stored coefficients `0..nb` of function `f` about the start of step `i`, scaled where [`Table::scale`] is not 0
    ///
    /// # Panics
    /// A step or function outside the table.
    pub fn series(&self, i: usize, f: usize) -> &[T] {
        assert!(i < self.steps(), "Table::series: step {i} of {}", self.steps());
        assert!(f < self.nf, "Table::series: function {f} of {}", self.nf);
        let o = (i * self.nf + f) * self.nb;
        &self.c[o..o + self.nb]
    }

    /// The step that holds `x`, a boundary belonging to the step that starts there; `None` outside the path (and for a
    /// NaN)
    pub fn find(&self, x: f64) -> Option<usize> {
        let d = self.dir;
        let k = self.start.partition_point(|&s| (x - s) * d >= 0.0);
        let n = self.start.len();
        if k == 0 || (self.end[n - 1] - x) * d < 0.0 {
            return None;
        }
        Some(k - 1)
    }

    /// The distance from the start of step `i` to `x0`, in the lane
    fn delta(&self, i: usize, x0: f64) -> T {
        #[cfg(feature = "mutate")]
        match self.control {
            TableControl::NoShift => return T::zero(),
            TableControl::ShiftF64 => return T::from_f64(x0 - self.start[i]),
            _ => {}
        }
        T::from_f64(x0) - T::from_f64(self.start[i])
    }

    /// The step that holds `x0` for a lookup of `kj` coefficients of function `f` into `out`
    fn lookup(&self, name: &str, x0: f64, f: usize, kj: usize, out: &[T]) -> usize {
        assert!(f < self.nf, "{name}: function {f} of {}", self.nf);
        assert!(
            (1..=self.nb).contains(&kj),
            "{name}: kj = {kj} must be in 1..={}",
            self.nb
        );
        assert!(
            out.len() >= kj,
            "{name}: out holds {} coefficients, not {kj}",
            out.len()
        );
        self.find(x0)
            .unwrap_or_else(|| panic!("{name}: x0 = {x0} is outside the table"))
    }

    /// The jets of function `f` about `x0`: coefficients `0..kj` of the stored series of the step that holds `x0`,
    /// shifted by `x0 - start` (exact in the lane's type where the lane is wider than `f64`) into `out[..kj]`.
    ///
    /// # Panics
    /// `x0` outside the path, `f` outside the functions, `kj` outside 1..=nb, `out` shorter than `kj`; a scaled step
    /// ([`Table::scale`] not 0) where one of the `kj` coefficients is beyond `f64`'s range once unscaled, which is where
    /// the step was scaled for. [`Table::shifted_scaled`] gives them in the scaled variable.
    pub fn shifted(&self, x0: f64, f: usize, kj: usize, out: &mut [T]) {
        let i = self.lookup("Table::shifted", x0, f, kj, out);
        let q = self.shifted_in(i, x0, f, kj, out);
        if q != 0 {
            for (k, v) in out[..kj].iter_mut().enumerate() {
                *v = scale_by(*v, -i64::from(q) * k as i64);
                assert!(
                    v.to_f64().is_finite(),
                    "Table::shifted: coefficient {k} of function {f} at x0 = {x0} is beyond f64's range unscaled (step \
                     {i} is scaled by 2^{q}); use Table::shifted_scaled"
                );
            }
        }
    }

    /// The jets of function `f` about `x0` in the variable of the step that holds `x0`: `out[k]` is `c_k 2^(q k)` for the
    /// `c_k` of [`Table::shifted`], the series in `t 2^-q`, and the return is `q` ([`Table::scale`]; 0 on a plain step,
    /// where this is `shifted`). The coefficients of a scaled step are finite where `shifted` panics, unless their value in
    /// the scaled variable is itself beyond `f64`'s range. A product of the shift beyond the range with a result inside it
    /// is formed again on the series scaled down by a power of two, and scaled back.
    ///
    /// # Panics
    /// `x0` outside the path, `f` outside the functions, `kj` outside 1..=nb, `out` shorter than `kj`.
    pub fn shifted_scaled(&self, x0: f64, f: usize, kj: usize, out: &mut [T]) -> i32 {
        let i = self.lookup("Table::shifted_scaled", x0, f, kj, out);
        self.shifted_in(i, x0, f, kj, out)
    }

    /// The first `kj` coefficients of function `f` of step `i` shifted to `x0` in the step's own variable, and its `q`
    fn shifted_in(&self, i: usize, x0: f64, f: usize, kj: usize, out: &mut [T]) -> i32 {
        let q = self.q[i];
        let mut buf = self.series(i, f).to_vec();
        #[allow(unused_mut)]
        let mut e = -i64::from(q);
        #[cfg(feature = "mutate")]
        if self.control == TableControl::ShiftNoExponent {
            e = 0;
        }
        let delta = scale_by(self.delta(i, x0), e);
        shift(&mut buf, delta, kj);
        out[..kj].copy_from_slice(&buf[..kj]);
        #[allow(unused_mut)]
        let mut retry = out[..kj].iter().any(|v| !v.to_f64().is_finite());
        #[cfg(feature = "mutate")]
        if self.control == TableControl::ShiftNoRescale {
            retry = false;
        }
        if retry {
            // a product of the shift beyond f64's range with a result in it: the same shift on the series scaled down
            // so that its largest coefficient is about 1, for the entries that were not finite
            let c = self.series(i, f);
            let top = c
                .iter()
                .map(|v| v.to_f64().abs())
                .filter(|&a| a > 0.0)
                .map(|a| frexp2(a).1)
                .max();
            let m = i64::from(top.unwrap_or(0));
            let mut low: Vec<T> = c.iter().map(|&v| scale_by(v, -m)).collect();
            shift(&mut low, delta, kj);
            for (o, l) in out[..kj].iter_mut().zip(&low) {
                if !o.to_f64().is_finite() {
                    *o = scale_by(*l, m);
                }
            }
        }
        q
    }

    /// How far a step from `x0` stays inside the width of its table step: `width - |x0 - start|`, at least 0. It is a
    /// distance to the point [`Table::width`] names, with the same limit: it says the tail test passes at the end of the
    /// reach, and at every point of it only where the passing set is an interval.
    ///
    /// # Panics
    /// `x0` outside the path.
    pub fn headroom(&self, x0: f64) -> f64 {
        let i = self
            .find(x0)
            .unwrap_or_else(|| panic!("Table::headroom: x0 = {x0} is outside the table"));
        (self.width[i] - (x0 - self.start[i]).abs()).max(0.0)
    }

    /// The same table in another scalar, each coefficient through `conv` (a table built in `DD` and used in `f64`:
    /// `|x| f64::from_dd(x)`)
    pub fn map<U: Real>(&self, conv: impl Fn(T) -> U) -> Table<U> {
        Table {
            dir: self.dir,
            nb: self.nb,
            nf: self.nf,
            start: self.start.clone(),
            end: self.end.clone(),
            width: self.width.clone(),
            q: self.q.clone(),
            c: self.c.iter().map(|&x| conv(x)).collect(),
            #[cfg(feature = "mutate")]
            control: self.control,
        }
    }

    /// Sets the deliberate error of the lookup (`NoShift`, `ShiftF64`, `ShiftNoExponent`, `ShiftNoRescale`; the others act
    /// when the table is built).
    #[cfg(feature = "mutate")]
    pub fn set_control(&mut self, c: TableControl) {
        self.control = c;
    }
}

/// A table as the jets of a plane stepper: function `e` of the table is the entry `pattern[e]` of J
#[derive(Clone, Debug)]
pub struct TableJets<'a, T: Real> {
    table: &'a Table<T>,
    pattern: Vec<(usize, usize)>,
}

impl<'a, T: Real> TableJets<'a, T> {
    /// # Panics
    /// A pattern that does not have one entry per function of the table, or that has an entry twice (`JetSource` takes
    /// each entry once).
    pub fn new(table: &'a Table<T>, pattern: Vec<(usize, usize)>) -> Self {
        assert_eq!(
            pattern.len(),
            table.functions(),
            "TableJets::new: {} pattern entries for {} functions",
            pattern.len(),
            table.functions()
        );
        let mut sorted = pattern.clone();
        sorted.sort_unstable();
        assert!(
            sorted.windows(2).all(|w| w[0] != w[1]),
            "TableJets::new: an entry occurs twice in the pattern"
        );
        TableJets { table, pattern }
    }
}

impl<T: Real> JetSource<T> for TableJets<'_, T> {
    fn pattern(&self) -> Vec<(usize, usize)> {
        self.pattern.clone()
    }

    /// # Panics
    /// `kj` above the table's `nb`: the orders past it are not stored, and a stepper that was handed zeros for them would
    /// integrate a different system without saying so.
    fn jets(&self, x0: f64, kj: usize, out: &mut Jets<T>) {
        assert!(
            kj <= self.table.nb(),
            "TableJets::jets: the plan asks for {kj} coefficients, which exceeds the table's nb = {}",
            self.table.nb()
        );
        for (e, en) in out.ent.iter_mut().enumerate() {
            self.table.shifted(x0, e, kj, &mut en.c[..kj]);
            en.n = kj;
        }
    }

    /// The longest step from `x0` that stays inside the width of the table step holding `x0`: with `a = (x0 - start) dir`,
    /// `width - a`, which along the table's direction is [`Table::headroom`] (`width - |x0 - start|`) and against it
    /// `width + |x0 - start|`, the series converging out to the width on both sides of its centre. It is at least the
    /// distance from `x0` to the end of that table step in `dir` (to its end along the table's direction, to its start
    /// against it), which is positive: at a fraction of 1 the step ends at the width, and `width - a` for the last f64
    /// before the end can be zero or below it by the rounding of the end. The limit therefore exceeds the width only by
    /// that rounding of the end (at most 2 ulps). At the end of a table step `find` gives the next step, whose own width
    /// is the limit. At fractions below 1 it is more than `(1 - fraction) width`.
    ///
    /// # Panics
    /// `x0` outside the table.
    fn limit(&self, x0: f64, dir: f64) -> f64 {
        let t = self.table;
        let i = t
            .find(x0)
            .unwrap_or_else(|| panic!("TableJets::limit: x0 = {x0} is outside the table"));
        let (start, end) = t.bounds(i);
        let along = (dir > 0.0) == (t.direction() > 0.0);
        let sign = if dir > 0.0 { 1.0 } else { -1.0 };
        let room = t.width(i) - (x0 - start) * sign;
        let to_edge = ((if along { end } else { start }) - x0).abs();
        room.max(to_edge)
    }
}
