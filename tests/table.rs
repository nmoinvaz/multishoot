//! Taylor tables (`multishoot::table`) on planted functions with known singularities, in f64, double-double and
//! quad-double (octo-double: one smoke case). The references are the functions' closed forms in the lane (rational
//! functions, so a quotient or a power by repeated multiplication) and their exact coefficients by recurrences; none
//! shares code with the table. Pass criteria, written before the first run (the planted cases, their lanes and the
//! prototype that fixed the step lists are in negative-mass-raw `I192-mac`: README.md, design.md, proto_table.py), with
//! `tail` the lane's table setting (f64 (nb 20, 1e-13), dd (30, 1e-25), qd (60, 1e-55), od (100, 1e-115)), `last` 4,
//! `fraction` 0.3:
//!
//! * **C1, the jets.** For every step, every function, x0 = start + t len (t in 0, 1/4, 1/2, 3/4 and the last f64 before
//!   the end) and h = u max(0, min(0.7 w, V - x0)) (u in 0, 1/4, 1/2, 3/4, 1; w the width the table reports, V the
//!   source's `valid_to` at the step start; V - x0 in the path's direction): with the jets of the function about x0
//!   from `Table::shifted`, `|sum_k jets_k h^k - f(x0 + h)| / sum_k |jets_k| h^k <= 10 tail`.
//! * **C2, the structure.** The steps are contiguous (end == next start, bitwise), the first starts at xa and the last
//!   ends at xb, each runs in the path's direction, none ends past `valid_to`, and with w recomputed from the stored
//!   series by a bisection of its own (logarithms, not the library's scaled products) at the nominal fraction, tail and
//!   `last`: `len <= 0.3 w (1 + 1e-12)` always and `len >= 0.3 w (1 - 1e-6)` unless the step is cut by `valid_to`,
//!   `hmax` or xb.
//! * **C3, an independent step list.** The count and every 20th step start of each case and lane equal those of the
//!   prototype (`table_steps.in`, 90-digit decimal arithmetic) to 1e-9 relative.
//! * **C4, a plane through the table (PH).** `y' = (M / x) y`, M = P diag(-1, -2, -3, -4) P^-1 (integer), the plane
//!   P[:, :2], x from 1e-3 to 40, the table of the entries of M / x with nb = kt + 12 and tail = eps, `Plane::advance` at
//!   its default plan (tol 100 eps, kt = `Plan::optimal_kt`, kj = kt): `||(I - Pi) Y||_F <= 1e4 eps` and
//!   `|ln_vol - exact| <= 1e4 eps max(1, |exact|)`, exact = (1/2) ln 5 - 3 ln(40 / 1e-3).
//! * **C5, the errors.** `1/(x-5)` on [0, 10] gives `Err(Stall)` at an x within 1e-9 of 5 and below it (**met in f64 only**:
//!   in dd and qd the coefficient of order nb - 1 overflows first and `NotFinite` is returned, recorded in its own test);
//!   with the pole moved to 15 the table is built; a NaN coefficient (function 2, order 7) gives `NotFinite { f: 2, k: 7 }`.
//!   A source that gives the scaled series (`SeriesSource::series_scaled`) meets it in dd and qd too: the tests T1 to T7
//!   at the end of the file, their criteria written before the first run in negative-mass-raw `I265-dh170/stage2/criteria.md`.
//!
//! The planted cases: PA `1/x^2, 1/x, 1/(30-x)` on [1e-3, 25] with source pieces of length 6; PB `1/(30-x) + 3 (x-5)_+^2`
//! on [0, 20] (`valid_to` 5, a piece boundary the series cannot cross); PC `1/((x-12)^2 + 0.04)` on [10, 14] (a conjugate
//! pair ahead); PD `(1 + x/4)^40` on [0, 3] (no singularity: the width is set by nb); PE `1/(1-x^3)` on [0, 0.9] with
//! `hmax` 0.5 (the first series has c_k = 0 unless k is a multiple of 3: `last` 2 sees only zeros); PF PA backward; PP
//! `1 + 2x + 3x^2 - x^4` on [0.1, 3] (one step: an exact polynomial from a start that is not dyadic); PS `1/(1 + 1e5 x)`
//! on [0, 1] in qd (c_58 = 1e290 and h^58 underflows in plain f64 products).
//!
//! The controls (feature `mutate`; each is run once and must fail its targets, the targets having been declared from the
//! prototype's development runs): `Wide`, `FractionOne`, `LooseTail`, `IgnoreValidTo`, `Unscaled`, `NoShift`, `ShiftF64`
//! (silent on every case but PP in dd and qd, where the shift is longer than the start: the f64 difference of two f64
//! numbers within a factor of 2 is exact), and the wrong inputs `ref_scale` (the reference times 1 + 1e-4) and
//! `pole_off_path` (C5's).
use multishoot::multidouble::dd::DD;
use multishoot::multidouble::od::OD;
use multishoot::multidouble::qd::QD;
use multishoot::plane::{JetSource, Jets, Plane, Real};
use multishoot::table::{shift, Error, Opts, SeriesSource, Table, TableJets};
use multishoot::taylor::Plan;
use std::cell::{Cell, RefCell};
use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(feature = "mutate")]
use multishoot::control::TableControl;

include!("table_steps.in");

/// the lane's parts, and a number from a decimal string
trait Lane: Real {
    const NAME: &'static str;
    /// coefficients per function, the tail test's `tail`
    const NB: usize;
    const TAIL: f64;
    fn parts(self) -> Vec<f64>;
    fn parse(s: &str) -> Self;
}

impl Lane for f64 {
    const NAME: &'static str = "f64";
    const NB: usize = 20;
    const TAIL: f64 = 1e-13;
    fn parts(self) -> Vec<f64> {
        vec![self]
    }
    fn parse(s: &str) -> f64 {
        s.parse().unwrap()
    }
}

impl Lane for DD {
    const NAME: &'static str = "dd";
    const NB: usize = 30;
    const TAIL: f64 = 1e-25;
    fn parts(self) -> Vec<f64> {
        vec![self.hi, self.lo]
    }
    fn parse(s: &str) -> DD {
        QD::parse(s).unwrap().to_dd()
    }
}

impl Lane for QD {
    const NAME: &'static str = "qd";
    const NB: usize = 60;
    const TAIL: f64 = 1e-55;
    fn parts(self) -> Vec<f64> {
        self.x.to_vec()
    }
    fn parse(s: &str) -> QD {
        QD::parse(s).unwrap()
    }
}

impl Lane for OD {
    const NAME: &'static str = "od";
    const NB: usize = 100;
    const TAIL: f64 = 1e-115;
    fn parts(self) -> Vec<f64> {
        self.x.to_vec()
    }
    fn parse(s: &str) -> OD {
        OD::parse(s).unwrap()
    }
}

/// (1/2) ln 5 to 140 digits (mpmath)
const HALF_LN5: &str = "0.80471895621705018730037966661309381976280067713425886095632394573708949385382888231506693904658980539998315151085778144986200261466233809982";

// ---------------------------------------------------------------- the planted functions

/// A planted function: its coefficients about any point and its value, in the lane
#[derive(Clone, Copy, Debug, PartialEq)]
enum Func {
    /// 1 / x^2
    Inv2,
    /// 1 / x
    Inv1,
    /// 1 / (30 - x)
    Far30,
    /// 1 / (30 - x) + 3 max(x - 5, 0)^2
    Ramp,
    /// 1 / ((x - 12)^2 + 0.04)
    Pair,
    /// (1 + x / 4)^40
    Poly40,
    /// 1 / (1 - x^3)
    Cube,
    /// 1 / (x - 5)
    Pole5,
    /// 1 + 2 x + 3 x^2 - x^4
    Pp,
    /// 1 / (1 + 1e5 x)
    Ps,
    /// m / x
    Scaled(f64),
}

impl Func {
    fn coef<T: Lane>(self, x0: f64, out: &mut [T]) {
        let nb = out.len();
        let c = T::from_f64;
        let x = c(x0);
        match self {
            Func::Inv2 => {
                out[0] = (x * x).recip();
                for k in 0..nb - 1 {
                    out[k + 1] = -out[k] * c((k + 2) as f64) / (c((k + 1) as f64) * x);
                }
            }
            Func::Inv1 => {
                out[0] = x.recip();
                for k in 0..nb - 1 {
                    out[k + 1] = -out[k] / x;
                }
            }
            Func::Scaled(m) => {
                out[0] = c(m) * x.recip();
                for k in 0..nb - 1 {
                    out[k + 1] = -out[k] / x;
                }
            }
            Func::Far30 | Func::Ramp => {
                let d = c(30.0) - x;
                out[0] = d.recip();
                for k in 0..nb - 1 {
                    out[k + 1] = out[k] / d;
                }
                if self == Func::Ramp && x0 >= 5.0 {
                    let r = x - c(5.0);
                    out[0] = out[0] + c(3.0) * r * r;
                    out[1] = out[1] + c(6.0) * r;
                    out[2] = out[2] + c(3.0);
                }
            }
            Func::Pair => {
                let d = x - c(12.0);
                let q = d * d + c(0.04);
                out[0] = q.recip();
                out[1] = -(c(2.0) * d * out[0]) / q;
                for k in 2..nb {
                    out[k] = (-(c(2.0) * d * out[k - 1]) - out[k - 2]) / q;
                }
            }
            Func::Poly40 => {
                let u = c(1.0) + x / c(4.0);
                let mut p = c(1.0);
                for _ in 0..40 {
                    p = p * u;
                }
                out[0] = p;
                for k in 0..nb - 1 {
                    out[k + 1] = out[k] * c((40.0 - k as f64).max(0.0)) / (c((k + 1) as f64) * c(4.0) * u);
                }
            }
            Func::Cube => {
                let den = c(1.0) - x * x * x;
                for k in 0..nb {
                    let mut r = if k == 0 { c(1.0) } else { c(0.0) };
                    if k >= 1 {
                        r = r + c(3.0) * x * x * out[k - 1];
                    }
                    if k >= 2 {
                        r = r + c(3.0) * x * out[k - 2];
                    }
                    if k >= 3 {
                        r = r + out[k - 3];
                    }
                    out[k] = r / den;
                }
            }
            Func::Pole5 => {
                let d = x - c(5.0);
                out[0] = d.recip();
                for k in 0..nb - 1 {
                    out[k + 1] = -out[k] / d;
                }
            }
            Func::Pp => {
                out.iter_mut().for_each(|v| *v = c(0.0));
                out[0] = c(1.0) + c(2.0) * x + c(3.0) * x * x - x * x * x * x;
                out[1] = c(2.0) + c(6.0) * x - c(4.0) * x * x * x;
                out[2] = c(3.0) - c(6.0) * x * x;
                out[3] = -(c(4.0) * x);
                out[4] = -c(1.0);
            }
            Func::Ps => {
                let den = c(1.0) + c(1e5) * x;
                out[0] = den.recip();
                for k in 0..nb - 1 {
                    out[k + 1] = -(c(1e5) * out[k]) / den;
                }
            }
        }
    }

    fn val<T: Lane>(self, x: T) -> T {
        let c = T::from_f64;
        match self {
            Func::Inv2 => (x * x).recip(),
            Func::Inv1 => x.recip(),
            Func::Scaled(m) => c(m) * x.recip(),
            Func::Far30 => (c(30.0) - x).recip(),
            Func::Ramp => {
                let base = (c(30.0) - x).recip();
                if x.to_f64() > 5.0 {
                    let r = x - c(5.0);
                    base + c(3.0) * r * r
                } else {
                    base
                }
            }
            Func::Pair => ((x - c(12.0)) * (x - c(12.0)) + c(0.04)).recip(),
            Func::Poly40 => {
                let u = c(1.0) + x / c(4.0);
                (0..40).fold(c(1.0), |p, _| p * u)
            }
            Func::Cube => (c(1.0) - x * x * x).recip(),
            Func::Pole5 => (x - c(5.0)).recip(),
            Func::Pp => c(1.0) + c(2.0) * x + c(3.0) * x * x - x * x * x * x,
            Func::Ps => (c(1.0) + c(1e5) * x).recip(),
        }
    }
}

/// Where a source's series stop holding
#[derive(Clone, Copy, Debug, PartialEq)]
enum Valid {
    /// nowhere
    Never,
    /// at the ends of pieces of length 6
    Pieces6,
    /// at 5, before which the ramp's jets are zero
    Ramp5,
}

#[derive(Clone, Debug)]
struct Src {
    funcs: Vec<Func>,
    valid: Valid,
    /// a NaN in function f at order k (C5)
    nan: Option<(usize, usize)>,
}

impl Src {
    fn valid_to(&self, x0: f64, dir: f64) -> f64 {
        match self.valid {
            Valid::Never => dir * f64::INFINITY,
            Valid::Pieces6 => {
                if dir > 0.0 {
                    (x0 / 6.0).floor() * 6.0 + 6.0
                } else {
                    (x0 / 6.0).ceil() * 6.0 - 6.0
                }
            }
            Valid::Ramp5 => {
                assert!(dir > 0.0);
                if x0 < 5.0 {
                    5.0
                } else {
                    f64::INFINITY
                }
            }
        }
    }
}

impl<T: Lane> SeriesSource<T> for Src {
    fn functions(&self) -> usize {
        self.funcs.len()
    }
    fn series(&self, x0: f64, dir: f64, nb: usize, out: &mut [T]) -> f64 {
        for (f, fun) in self.funcs.iter().enumerate() {
            fun.coef(x0, &mut out[f * nb..(f + 1) * nb]);
        }
        if let Some((f, k)) = self.nan {
            out[f * nb + k] = T::from_f64(f64::NAN);
        }
        self.valid_to(x0, dir)
    }
}

// ---------------------------------------------------------------- the cases

struct Case {
    name: &'static str,
    funcs: Vec<Func>,
    valid: Valid,
    xa: f64,
    xb: f64,
    hmax: f64,
    lanes: &'static [&'static str],
}

impl Case {
    fn src(&self) -> Src {
        Src {
            funcs: self.funcs.clone(),
            valid: self.valid,
            nan: None,
        }
    }
}

const ALL: &[&str] = &["f64", "dd", "qd"];

fn pa_funcs() -> Vec<Func> {
    vec![Func::Inv2, Func::Inv1, Func::Far30]
}

fn cases() -> Vec<Case> {
    let case = |name, funcs, valid, xa, xb, hmax, lanes| Case {
        name,
        funcs,
        valid,
        xa,
        xb,
        hmax,
        lanes,
    };
    let inf = f64::INFINITY;
    vec![
        case("PA", pa_funcs(), Valid::Pieces6, 1e-3, 25.0, inf, ALL),
        case("PB", vec![Func::Ramp], Valid::Ramp5, 0.0, 20.0, inf, ALL),
        case("PC", vec![Func::Pair], Valid::Never, 10.0, 14.0, inf, ALL),
        case("PD", vec![Func::Poly40], Valid::Never, 0.0, 3.0, inf, ALL),
        case("PE", vec![Func::Cube], Valid::Never, 0.0, 0.9, 0.5, &["dd", "qd"]),
        case("PF", pa_funcs(), Valid::Pieces6, 25.0, 1e-3, inf, ALL),
        case("PP", vec![Func::Pp], Valid::Never, 0.1, 3.0, inf, ALL),
        case("PS", vec![Func::Ps], Valid::Never, 0.0, 1.0, inf, &["qd"]),
    ]
}

fn case_named(name: &str) -> Case {
    cases().into_iter().find(|c| c.name == name).unwrap()
}

/// The deliberate errors, with the library's under the feature `mutate`
#[derive(Clone, Copy, Debug, PartialEq)]
#[allow(dead_code)]
enum Ctl {
    None,
    Wide,
    FractionOne,
    LooseTail,
    IgnoreValidTo,
    Unscaled,
    NoShift,
    ShiftF64,
}

#[cfg(feature = "mutate")]
impl Ctl {
    fn lib(self) -> TableControl {
        match self {
            Ctl::None => TableControl::None,
            Ctl::Wide => TableControl::Wide,
            Ctl::FractionOne => TableControl::FractionOne,
            Ctl::LooseTail => TableControl::LooseTail,
            Ctl::IgnoreValidTo => TableControl::IgnoreValidTo,
            Ctl::Unscaled => TableControl::Unscaled,
            Ctl::NoShift => TableControl::NoShift,
            Ctl::ShiftF64 => TableControl::ShiftF64,
        }
    }
}

/// The options of a lane for a case; the control goes to the build or, for the two of the lookup, to the table
fn opts_for<T: Lane>(case: &Case, last: usize, ctl: Ctl) -> Opts {
    let mut o = Opts::new(T::NB, T::TAIL);
    o.last = last;
    o.hmax = case.hmax;
    #[cfg(feature = "mutate")]
    {
        o.control = ctl.lib();
    }
    #[cfg(not(feature = "mutate"))]
    assert_eq!(ctl, Ctl::None);
    o
}

fn build<T: Lane>(case: &Case, last: usize, ctl: Ctl) -> Table<T> {
    let o = opts_for::<T>(case, last, ctl);
    #[allow(unused_mut)]
    let mut t = Table::<T>::build(&case.src(), case.xa, case.xb, &o)
        .unwrap_or_else(|e| panic!("{} {}: {e}", case.name, T::NAME));
    #[cfg(feature = "mutate")]
    t.set_control(ctl.lib());
    t
}

// ---------------------------------------------------------------- C1

const T_SAMPLES: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// the largest E of C1 (NaN if any is) and where; `scale` multiplies the reference (the wrong input `ref_scale`)
fn c1<T: Lane>(case: &Case, tab: &Table<T>, scale: f64) -> (f64, String) {
    let src = case.src();
    let nb = tab.nb();
    let dir = tab.direction();
    let mut worst = 0.0f64;
    let mut at = String::from("-");
    let mut jets = vec![T::zero(); nb];
    for i in 0..tab.steps() {
        let (s, e) = tab.bounds(i);
        let v = src.valid_to(s, dir);
        let w = tab.width(i);
        for &ts in &T_SAMPLES {
            let x0 = if ts == 0.0 {
                s
            } else if ts == 1.0 {
                // the last f64 inside the step
                if dir > 0.0 {
                    e.next_down()
                } else {
                    e.next_up()
                }
            } else {
                s + ts * (e - s)
            };
            for (f, fun) in case.funcs.iter().enumerate() {
                tab.shifted(x0, f, nb, &mut jets);
                let room = ((v - x0) * dir).max(0.0);
                let hm = (0.7 * w).min(room);
                for &us in &T_SAMPLES {
                    let h = us * hm;
                    let tt = T::from_f64(dir * h);
                    let p = jets.iter().rev().fold(T::zero(), |p, &c| p * tt + c);
                    let mut sc = 0.0;
                    let mut hk = 1.0;
                    for c in &jets {
                        sc += c.to_f64().abs() * hk;
                        hk *= h;
                    }
                    let r = fun.val(T::from_f64(x0) + tt) * T::from_f64(scale);
                    let d = (p - r).to_f64().abs();
                    let err = if sc != 0.0 { d / sc } else { d };
                    if err.is_nan() {
                        worst = f64::NAN;
                        at = format!("step {i} f {f} x0 {x0} h {h}: NaN");
                    } else if !worst.is_nan() && err > worst {
                        worst = err;
                        at = format!("step {i} f {f} x0 {x0:.17e} h {h:.3e}");
                    }
                }
            }
        }
    }
    (worst, at)
}

// ---------------------------------------------------------------- C2

/// the width by the test's own bisection, in logarithms: the largest h up to `cap` with `t_k <= tail S` for the last
/// `last` orders of every series
fn width_log(series: &[Vec<f64>], cap: f64, tail: f64, last: usize) -> f64 {
    let ok = |h: f64| {
        let lh = h.ln();
        series.iter().all(|c| {
            let nb = c.len();
            let lt: Vec<f64> = c
                .iter()
                .enumerate()
                .map(|(k, x)| {
                    if *x == 0.0 {
                        f64::NEG_INFINITY
                    } else {
                        x.abs().ln() + k as f64 * lh
                    }
                })
                .collect();
            let lmax = lt.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            if lmax == f64::NEG_INFINITY {
                return true;
            }
            let sum: f64 = lt.iter().map(|l| (l - lmax).exp()).sum();
            let worst = lt[nb - last..].iter().map(|l| (l - lmax).exp()).fold(0.0, f64::max);
            worst <= tail * sum
        })
    };
    if ok(cap) {
        return cap;
    }
    let mut hi = cap.ln();
    let mut lo = hi - 1.0;
    while !ok(lo.exp()) {
        hi = lo;
        lo -= 1.0;
        if lo < -700.0 {
            return 0.0;
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if ok(mid.exp()) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo.exp()
}

/// the violations of C2 (none: the structure is right), at the nominal fraction 0.3, `tail` and `last`
fn c2<T: Lane>(case: &Case, tab: &Table<T>, last: usize) -> Vec<String> {
    let src = case.src();
    let dir = tab.direction();
    let n = tab.steps();
    let mut v = vec![];
    for i in 0..n {
        let (s, e) = tab.bounds(i);
        if i == 0 && s != case.xa {
            v.push(format!("first start {s} is not xa"));
        }
        if i + 1 < n && e != tab.bounds(i + 1).0 {
            v.push(format!(
                "step {i} ends at {e}, the next starts at {}",
                tab.bounds(i + 1).0
            ));
        }
        if i == n - 1 && e != case.xb {
            v.push(format!("last end {e} is not xb"));
        }
        if (e - s) * dir <= 0.0 {
            v.push(format!("step {i} [{s}, {e}] runs against the path"));
            continue;
        }
        let vt = src.valid_to(s, dir);
        if (e - vt) * dir > 0.0 {
            v.push(format!("step {i} ends at {e}, past valid_to {vt}"));
        }
        let limit = (case.xb - s).abs().min(case.hmax).min((vt - s) * dir);
        let cap = limit / 0.3;
        let series: Vec<Vec<f64>> = (0..tab.functions())
            .map(|f| tab.series(i, f).iter().map(|x| x.to_f64()).collect())
            .collect();
        let w = width_log(&series, cap, T::TAIL, last).min(cap);
        let len = (e - s).abs();
        if len > 0.3 * w * (1.0 + 1e-12) {
            v.push(format!("step {i}: length {len:e} > 0.3 w = {:e} (w {w:e})", 0.3 * w));
        }
        let cut = e == case.xb || e == vt || len >= case.hmax * (1.0 - 1e-12);
        if !cut && len < 0.3 * w * (1.0 - 1e-6) {
            v.push(format!(
                "step {i}: length {len:e} < 0.3 w = {:e} (w {w:e}), not cut",
                0.3 * w
            ));
        }
    }
    v
}

// ---------------------------------------------------------------- C3 and the digest

/// the violations of C3 against the records `rows` (a missing record is one: C3 requires a record for every case and lane
/// it covers)
fn c3_rows<T: Lane>(rows: &[StepRow], name: &str, tab: &Table<T>) -> Vec<String> {
    let mut v = vec![];
    let Some(&(_, _, count, samples)) = rows.iter().find(|r| r.0 == name && r.1 == T::NAME) else {
        v.push(format!("{name} {}: no record in the prototype's step lists", T::NAME));
        return v;
    };
    if tab.steps() != count {
        v.push(format!(
            "{name} {}: {} steps, the prototype's list has {count}",
            T::NAME,
            tab.steps()
        ));
        return v;
    }
    for &(i, x) in samples {
        let s = tab.bounds(i).0;
        let err = if x == 0.0 { s.abs() } else { ((s - x) / x).abs() };
        if err > 1e-9 {
            v.push(format!(
                "{name} {}: step {i} starts at {s:.17e}, the prototype's {x:.17e}",
                T::NAME
            ));
        }
    }
    v
}

/// C3 against `table_steps.in`
fn c3<T: Lane>(name: &str, tab: &Table<T>) -> Vec<String> {
    c3_rows(STEPS, name, tab)
}

/// FNV-1a over the bits of every step point and every part of every coefficient
fn digest<T: Lane>(tab: &Table<T>) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mut eat = |x: f64| {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    for i in 0..tab.steps() {
        let (s, e) = tab.bounds(i);
        eat(s);
        eat(e);
        eat(tab.width(i));
        for f in 0..tab.functions() {
            for c in tab.series(i, f) {
                c.parts().into_iter().for_each(&mut eat);
            }
        }
    }
    h
}

/// the digests of the planted tables at `last` 4, as printed on aarch64 NEON; the same bits on every backend
const DIGESTS: &[(&str, &str, u64)] = &[
    ("PA", "dd", 0x40b7725bcba807b5),
    ("PA", "f64", 0x280f62a3ab45ae7a),
    ("PA", "qd", 0x99dd9cdd3388f413),
    ("PB", "dd", 0x0e6d5d223965ee30),
    ("PB", "f64", 0x899abaa14b883dc3),
    ("PB", "qd", 0xc935bb03e2f73308),
    ("PC", "dd", 0x293d7cd4a0c538a2),
    ("PC", "f64", 0xd151afba86408879),
    ("PC", "qd", 0x00f9d0debaa7beaf),
    ("PD", "dd", 0xd5dfda665f34b30d),
    ("PD", "f64", 0x799052772125188b),
    ("PD", "qd", 0x8af916f973af2bc8),
    ("PE", "dd", 0x1a15b09ea36061e0),
    ("PE", "qd", 0xa0ad7484339700bf),
    ("PF", "dd", 0x3af66a801c3a3ea4),
    ("PF", "f64", 0xaa43a114b56a5755),
    ("PF", "qd", 0x6dc23007f314e877),
    ("PP", "dd", 0x014221d6d8a975d8),
    ("PP", "f64", 0x366eaf099a2e72de),
    ("PP", "qd", 0xd3ad435d9866e420),
    ("PS", "qd", 0x23dd2db7c8ba1e3f),
];

// ---------------------------------------------------------------- one run

struct Run {
    steps: usize,
    c1: f64,
    c1_at: String,
    c2: Vec<String>,
    c3: Vec<String>,
    digest: u64,
}

fn run<T: Lane>(case: &Case, last: usize, ctl: Ctl) -> Run {
    let tab = build::<T>(case, last, ctl);
    let (c1v, c1_at) = c1(case, &tab, 1.0);
    Run {
        steps: tab.steps(),
        c1: c1v,
        c1_at,
        c2: c2(case, &tab, last),
        c3: if last == 4 && ctl == Ctl::None {
            c3(case.name, &tab)
        } else {
            vec![]
        },
        digest: digest(&tab),
    }
}

fn bar<T: Lane>() -> f64 {
    10.0 * T::TAIL
}

/// whether E is above the bar, or not a number
fn exceeds(e: f64, bar: f64) -> bool {
    e.is_nan() || e > bar
}

fn report<T: Lane>(case: &Case, last: usize, r: &Run) {
    println!(
        "{} {} last={last}: steps {}, C1 maxE {:.3e} (bar {:.1e}) at {}, C2 violations {}, C3 violations {}, digest {:016x}",
        case.name,
        T::NAME,
        r.steps,
        r.c1,
        bar::<T>(),
        r.c1_at,
        r.c2.len(),
        r.c3.len(),
        r.digest
    );
}

/// every planted case of the lane at the default `last`: C1, C2 and C3 pass; returns the digests
fn planted<T: Lane>() -> Vec<(String, u64)> {
    let mut out = vec![];
    for case in cases().iter().filter(|c| c.lanes.contains(&T::NAME)) {
        let r = run::<T>(case, 4, Ctl::None);
        report::<T>(case, 4, &r);
        assert!(
            r.c1 <= bar::<T>(),
            "{} {}: C1 {:e} > {:e} at {}",
            case.name,
            T::NAME,
            r.c1,
            bar::<T>(),
            r.c1_at
        );
        assert!(
            r.c2.is_empty(),
            "{} {}: C2 {:?}",
            case.name,
            T::NAME,
            &r.c2[..r.c2.len().min(5)]
        );
        assert!(
            r.c3.is_empty(),
            "{} {}: C3 {:?}",
            case.name,
            T::NAME,
            &r.c3[..r.c3.len().min(5)]
        );
        out.push((case.name.to_string(), r.digest));
    }
    out
}

fn check_digests<T: Lane>(got: &[(String, u64)]) {
    for (name, d) in got {
        let &(_, _, want) = DIGESTS
            .iter()
            .find(|r| r.0 == name && r.1 == T::NAME)
            .unwrap_or_else(|| panic!("{name} {}: no digest recorded", T::NAME));
        assert_eq!(*d, want, "{name} {}: digest {d:016x}, expected {want:016x}", T::NAME);
    }
}

#[test]
fn planted_f64() {
    check_digests::<f64>(&planted::<f64>());
}

#[test]
fn planted_dd() {
    check_digests::<DD>(&planted::<DD>());
}

#[test]
fn planted_qd() {
    check_digests::<QD>(&planted::<QD>());
}

/// PC in octo-double, a smoke test of the lane (nb 100, tail 1e-115)
#[test]
fn planted_od_pc() {
    let case = case_named("PC");
    let r = run::<OD>(&case, 4, Ctl::None);
    report::<OD>(&case, 4, &r);
    assert!(r.c1 <= bar::<OD>(), "PC od: C1 {:e} at {}", r.c1, r.c1_at);
    assert!(r.c2.is_empty(), "PC od: C2 {:?}", &r.c2[..r.c2.len().min(5)]);
}

/// PE: the first series has c_k = 0 unless k is a multiple of 3, so `last` 2 sees zeros and steps to `hmax`, past the
/// pole (C1 fails, or is not a number at x = 1); `last` 3 and 4 see c_27 and pass
fn pe<T: Lane>() {
    let case = case_named("PE");
    for last in [2usize, 3, 4] {
        let r = run::<T>(&case, last, Ctl::None);
        report::<T>(&case, last, &r);
        let pass = r.c1 <= bar::<T>();
        assert_eq!(pass, last >= 3, "PE {} last {last}: C1 {:e}", T::NAME, r.c1);
        assert!(
            r.c2.is_empty(),
            "PE {} last {last}: C2 {:?}",
            T::NAME,
            &r.c2[..r.c2.len().min(5)]
        );
    }
}

#[test]
fn pe_last_dd() {
    pe::<DD>();
}

#[test]
fn pe_last_qd() {
    pe::<QD>();
}

// ---------------------------------------------------------------- C5

/// `1/(x-5)` on [0, 10]: the table runs into the pole
fn pg<T: Lane>() -> Result<Table<T>, Error> {
    let src = Src {
        funcs: vec![Func::Pole5],
        valid: Valid::Never,
        nan: None,
    };
    Table::<T>::build(&src, 0.0, 10.0, &Opts::new(T::NB, T::TAIL))
}

/// C5 as written: `Err(Stall)` at an x below 5 and within 1e-9 of it. It holds in f64, whose coefficients of order 19
/// are finite where a step no longer moves x; **in dd and qd it is not met** (below): the coefficient of order nb - 1
/// leaves the range of f64 first.
#[test]
fn pole_on_the_path_f64() {
    match pg::<f64>() {
        Err(Error::Stall { x }) => {
            println!("PG f64: Stall at {x:.17}");
            assert!(x < 5.0 && 5.0 - x < 1e-9, "stalled at {x}");
        }
        other => panic!("PG f64: {other:?}"),
    }
}

/// What dd and qd do instead (a recorded result, not the criterion): the series about x holds `d^-(k+1)` at order k for
/// a pole at distance d, so the coefficient of order nb - 1 overflows `f64` (the range every part of a multidouble
/// shares) at d = f64::MAX^(-1/nb): 5.6e-11 at nb 30, 7.4e-6 at nb 60, and `NotFinite` is returned there, before a step
/// fails to move x. The error names the function and the order; x is below the pole within ten times that distance.
#[test]
fn pole_on_the_path_wide_lanes_recorded() {
    fn go<T: Lane>() {
        let d_ovf = f64::MAX.powf(-1.0 / T::NB as f64);
        match pg::<T>() {
            Err(Error::NotFinite { x, f: 0, k }) => {
                println!(
                    "PG {}: NotFinite at x = {x:.17}, order {k}; 5 - x = {:.3e}, overflow distance {d_ovf:.3e}",
                    T::NAME,
                    5.0 - x
                );
                assert!(x < 5.0 && 5.0 - x <= 10.0 * d_ovf, "{}: stopped at {x}", T::NAME);
                assert_eq!(k, T::NB - 1);
            }
            other => panic!("PG {}: {other:?}", T::NAME),
        }
    }
    go::<DD>();
    go::<QD>();
}

/// the check's input broken once (the pole moved to 15: no error), and a NaN coefficient
#[test]
fn pole_off_the_path_and_nan() {
    struct Moved;
    impl<U: Lane> SeriesSource<U> for Moved {
        fn functions(&self) -> usize {
            1
        }
        fn series(&self, x0: f64, dir: f64, nb: usize, out: &mut [U]) -> f64 {
            let d = U::from_f64(x0 - 15.0);
            out[0] = d.recip();
            for k in 0..nb - 1 {
                out[k + 1] = -out[k] / d;
            }
            dir * f64::INFINITY
        }
    }
    fn go<T: Lane>() {
        let t = Table::<T>::build(&Moved, 0.0, 10.0, &Opts::new(T::NB, T::TAIL)).expect("pole at 15: no error");
        println!("PG {} with the pole at 15: {} steps", T::NAME, t.steps());
        // a NaN at function 2, order 7
        let nan = Src {
            funcs: vec![Func::Inv1, Func::Far30, Func::Pp],
            valid: Valid::Never,
            nan: Some((2, 7)),
        };
        match Table::<T>::build(&nan, 1.0, 2.0, &Opts::new(T::NB, T::TAIL)) {
            Err(Error::NotFinite { f: 2, k: 7, .. }) => {}
            other => panic!("NaN {}: {other:?}", T::NAME),
        }
    }
    go::<f64>();
    go::<DD>();
    go::<QD>();
}

// ---------------------------------------------------------------- the API

#[test]
fn shift_of_a_polynomial_is_exact() {
    // (1 + t)^5 shifted by 2 is (3 + t)^5: coefficients C(5, k) 3^(5 - k)
    let mut c = vec![1.0, 5.0, 10.0, 10.0, 5.0, 1.0f64];
    shift(&mut c, 2.0, 6);
    assert_eq!(c, vec![243.0, 405.0, 270.0, 90.0, 15.0, 1.0]);
    // only the first kj are final
    let mut d = vec![1.0, 5.0, 10.0, 10.0, 5.0, 1.0f64];
    shift(&mut d, 2.0, 2);
    assert_eq!(&d[..2], &[243.0, 405.0]);
    let mut dd = vec![
        DD::from_f64(1.0),
        DD::from_f64(5.0),
        DD::from_f64(10.0),
        DD::from_f64(10.0),
    ];
    shift(&mut dd, DD::from_f64(-0.5), 4);
    // the cubic 1 + 5 t + 10 t^2 + 10 t^3 about -0.5, summed at u = 1, is its value at t = 0.5
    let direct = |x: f64| 1.0 + 5.0 * x + 10.0 * x * x + 10.0 * x * x * x;
    let sum: f64 = dd.iter().map(|c| c.to_f64()).sum();
    assert_eq!(sum, direct(0.5));
}

/// the lookup of a table of an exact polynomial: boundaries, direction, outside, NaN
#[test]
fn find_and_headroom() {
    for (xa, xb) in [(0.1, 3.0), (3.0, 0.1)] {
        let src = Src {
            funcs: vec![Func::Far30],
            valid: Valid::Pieces6,
            nan: None,
        };
        let mut o = Opts::new(20, 1e-13);
        o.hmax = 0.4;
        let t = Table::<f64>::build(&src, xa, xb, &o).unwrap();
        let n = t.steps();
        assert!(n > 5);
        assert_eq!(t.direction(), if xb > xa { 1.0 } else { -1.0 });
        for i in 0..n {
            let (s, e) = t.bounds(i);
            // a boundary belongs to the step that starts there
            assert_eq!(t.find(s), Some(i));
            if i + 1 < n {
                assert_eq!(t.find(e), Some(i + 1));
            } else {
                assert_eq!(t.find(e), Some(i), "the end of the path belongs to the last step");
            }
            let mid = 0.5 * (s + e);
            assert_eq!(t.find(mid), Some(i));
            assert!(t.headroom(mid) <= t.width(i));
            assert!(t.headroom(s) == t.width(i));
        }
        assert_eq!(t.find(f64::NAN), None);
        assert_eq!(t.find(xb + (xb - xa).signum()), None);
        assert_eq!(t.find(xa - (xb - xa).signum()), None);
        // the lane change keeps the steps and rounds the coefficients
        let d = t.map(DD::from_f64);
        assert_eq!(d.steps(), n);
        assert_eq!(d.series(0, 0)[3].to_f64(), t.series(0, 0)[3]);
    }
}

// ---------------------------------------------------------------- C4: a plane through the table

const N: usize = 4;
type Mat = [[f64; N]; N];
const P: Mat = [[1., 1., 0., 1.], [1., 2., 1., 1.], [0., 1., 2., 1.], [1., 1., 1., 3.]];
const PINV: Mat = [
    [7., -4., 3., -2.],
    [-4., 3., -2., 1.],
    [3., -2., 2., -1.],
    [-2., 1., -1., 1.],
];
/// the exponents a of the solutions x^a P[:, j] of y' = (M / x) y: the plane P[:, :2] carries the two slowest decaying
/// modes, the dominant plane, so that rounding in the lane does not grow against it (a plane of (1, -2) among (3, -1)
/// amplifies it by x^5 over the path: see amendment A2 of the raw README)
const EXPONENTS: [f64; N] = [-1., -2., -3., -4.];

fn matmul(a: &Mat, b: &Mat) -> Mat {
    let mut c = [[0.0; N]; N];
    for (i, ci) in c.iter_mut().enumerate() {
        for (j, cij) in ci.iter_mut().enumerate() {
            *cij = (0..N).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    c
}

/// M = P diag(1, -2, 3, -1) P^-1, an integer matrix
fn m_matrix() -> Mat {
    let mut pd = P;
    for row in pd.iter_mut() {
        for (j, x) in row.iter_mut().enumerate() {
            *x *= EXPONENTS[j];
        }
    }
    matmul(&pd, &PINV)
}

/// ||(I - Pi) Y||_F for the plane's columns Y and Pi the projector onto span P[:, :2], formed in the lane
fn off_plane<T: Lane>(p: &Plane<T>) -> f64 {
    let cols: Vec<[T; N]> = (0..2).map(|c| std::array::from_fn(|i| T::from_f64(P[i][c]))).collect();
    let g = |a: usize, b: usize| (0..N).fold(T::zero(), |s, i| s + cols[a][i] * cols[b][i]);
    let (g00, g01, g11) = (g(0, 0), g(0, 1), g(1, 1));
    let det = (g00 * g11 - g01 * g01).recip();
    let mut sum = 0.0f64;
    for c in 0..p.k() {
        let y = p.column(c);
        let t: Vec<T> = (0..2)
            .map(|a| (0..N).fold(T::zero(), |s, i| s + cols[a][i] * y[i]))
            .collect();
        let w = [(g11 * t[0] - g01 * t[1]) * det, (g00 * t[1] - g01 * t[0]) * det];
        for i in 0..N {
            let r = (y[i] - (cols[0][i] * w[0] + cols[1][i] * w[1])).to_f64();
            sum += r * r;
        }
    }
    sum.sqrt()
}

struct Ph {
    plane: f64,
    ln_err: f64,
    ln_bar: f64,
    table_steps: usize,
    plane_steps: usize,
    c3: Vec<String>,
    /// the plane steps' start points as the plane asked for them (xb ends the last); read by the controls
    #[allow(dead_code)]
    x0s: Vec<f64>,
    /// the plane steps that end past the width of the table step that holds their start
    past: usize,
    /// the largest reach: |x1 - start| / width of the table step that holds the step's start
    reach: f64,
    /// FNV-1a over the plane's columns and log-volume
    digest: u64,
}

/// A source that gives its inner source's pattern and jets and nothing else: a caller that does not override `limit`
struct Bare<'a, S>(&'a S);

impl<T: Real, S: JetSource<T>> JetSource<T> for Bare<'_, S> {
    fn pattern(&self) -> Vec<(usize, usize)> {
        self.0.pattern()
    }
    fn jets(&self, x0: f64, kj: usize, out: &mut Jets<T>) {
        self.0.jets(x0, kj, out)
    }
}

/// A source that logs each point the plane asks its jets at
struct Recorder<'a, S> {
    inner: &'a S,
    log: std::cell::RefCell<Vec<f64>>,
}

impl<T: Real, S: JetSource<T>> JetSource<T> for Recorder<'_, S> {
    fn pattern(&self) -> Vec<(usize, usize)> {
        self.inner.pattern()
    }
    fn jets(&self, x0: f64, kj: usize, out: &mut Jets<T>) {
        self.log.borrow_mut().push(x0);
        self.inner.jets(x0, kj, out)
    }
    fn limit(&self, x0: f64, dir: f64) -> f64 {
        self.inner.limit(x0, dir)
    }
}

/// FNV-1a over the bits of every part of the plane's columns and of its log-volume
fn plane_digest<T: Lane>(p: &Plane<T>) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    let mut eat = |x: f64| {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    };
    for &x in p.columns() {
        x.parts().into_iter().for_each(&mut eat);
    }
    p.ln_vol().parts().into_iter().for_each(&mut eat);
    h
}

/// The steps of a plane that end past the width of their table step, and the largest reach: step j runs from `x0s[j]` to
/// `x0s[j + 1]` (the last to `xb`), the table step `i` holds `x0s[j]`, the reach is |x1 - start_i| / width_i. A step is past
/// the width where |x1 - start_i| - width_i > 4 2^-52 max(|x1|, |start_i|): the table's endpoint is a rounded f64.
fn reach_of<T: Lane>(tab: &Table<T>, x0s: &[f64], xb: f64) -> (usize, f64) {
    let mut past = 0;
    let mut worst = 0.0f64;
    for (j, &x0) in x0s.iter().enumerate() {
        let x1 = x0s.get(j + 1).copied().unwrap_or(xb);
        let i = tab.find(x0).expect("a plane step starts inside the table");
        let (s, _) = tab.bounds(i);
        let w = tab.width(i);
        let d = (x1 - s).abs();
        worst = worst.max(d / w);
        if d - w > 4.0 * f64::EPSILON * x1.abs().max(s.abs()) {
            past += 1;
        }
    }
    (past, worst)
}

/// How the plane reaches the table: through `TableJets` itself, or through `Bare`, which hides everything but the jets
#[derive(Clone, Copy, PartialEq, Debug)]
enum Via {
    Jets,
    Bare,
    /// `TableJets` with the plane's control `NoLimit` (feature `mutate`)
    #[allow(dead_code)]
    NoLimit,
}

/// PH at a fraction and `last` (None: the default) through `via`
fn ph_run<T: Lane>(ctl: Ctl, fraction: f64, last: Option<usize>, via: Via) -> Ph {
    let (xa, xb) = (1e-3, 40.0);
    let m = m_matrix();
    let mut pattern = vec![];
    let mut funcs = vec![];
    for (i, row) in m.iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            if v != 0.0 {
                pattern.push((i, j));
                funcs.push(Func::Scaled(v));
            }
        }
    }
    let tol = 100.0 * T::EPS;
    let kt = Plan::optimal_kt(tol);
    #[allow(unused_mut)]
    let mut o = Opts::new(kt + 12, T::EPS);
    o.fraction = fraction;
    if let Some(l) = last {
        o.last = l;
    }
    #[cfg(feature = "mutate")]
    {
        o.control = ctl.lib();
    }
    #[cfg(not(feature = "mutate"))]
    assert_eq!(ctl, Ctl::None);
    let src = Src {
        funcs,
        valid: Valid::Never,
        nan: None,
    };
    let tab = Table::<T>::build(&src, xa, xb, &o).unwrap();
    let jets = TableJets::new(&tab, pattern);
    let basis: Vec<T> = (0..2).flat_map(|c| (0..N).map(move |i| T::from_f64(P[i][c]))).collect();
    let mut pl = Plane::<T>::new(N, 2, &basis);
    let plan = Plan { kt, tol, hmax: 1.0 };
    let (st, x0s) = match via {
        Via::Jets => {
            let rec = Recorder {
                inner: &jets,
                log: Default::default(),
            };
            let st = pl.advance(&rec, xa, xb, &plan, kt);
            (st, rec.log.into_inner())
        }
        Via::NoLimit => {
            #[cfg(feature = "mutate")]
            pl.set_control(multishoot::control::PlaneControl::NoLimit);
            #[cfg(not(feature = "mutate"))]
            panic!("Via::NoLimit needs the feature mutate");
            #[cfg(feature = "mutate")]
            {
                let rec = Recorder {
                    inner: &jets,
                    log: Default::default(),
                };
                let st = pl.advance(&rec, xa, xb, &plan, kt);
                (st, rec.log.into_inner())
            }
        }
        Via::Bare => {
            let bare = Bare(&jets);
            let rec = Recorder {
                inner: &bare,
                log: Default::default(),
            };
            let st = pl.advance(&rec, xa, xb, &plan, kt);
            (st, rec.log.into_inner())
        }
    };
    let plane = off_plane(&pl);
    // the plane's volume gains (-1 - 2) ln(xb / xa) from the basis' (1/2) ln 5
    let exact = T::parse(HALF_LN5) - T::from_f64(3.0) * (T::from_f64(xb) / T::from_f64(xa)).ln();
    let ln_err = (pl.ln_vol() - exact).to_f64().abs();
    let c3 = if ctl == Ctl::None && fraction == 0.3 && last.is_none() {
        // the prototype's table of M / x has the same widths as the table of 1/x (the entries only scale it)
        c3::<T>("PH", &tab)
    } else {
        vec![]
    };
    let (past, reach) = reach_of(&tab, &x0s, xb);
    assert_eq!(x0s.len(), st.steps);
    Ph {
        plane,
        ln_err,
        ln_bar: 1e4 * T::EPS * exact.to_f64().abs().max(1.0),
        table_steps: tab.steps(),
        plane_steps: st.steps,
        c3,
        x0s,
        past,
        reach,
        digest: plane_digest(&pl),
    }
}

fn ph<T: Lane>(ctl: Ctl) -> Ph {
    ph_run::<T>(ctl, 0.3, None, Via::Jets)
}

fn ph_passes<T: Lane>(o: &Ph) -> bool {
    o.plane <= 1e4 * T::EPS && o.ln_err <= o.ln_bar
}

fn ph_report<T: Lane>(ctl: &str, o: &Ph) {
    println!(
        "PH {} {ctl}: table steps {}, plane steps {}, plane error {:.3e} (bar {:.3e}), ln_vol error {:.3e} (bar {:.3e}), C3 violations {}",
        T::NAME,
        o.table_steps,
        o.plane_steps,
        o.plane,
        1e4 * T::EPS,
        o.ln_err,
        o.ln_bar,
        o.c3.len()
    );
}

fn ph_pass<T: Lane>() {
    let o = ph::<T>(Ctl::None);
    ph_report::<T>("clean", &o);
    assert!(
        ph_passes::<T>(&o),
        "PH {}: plane {:e}, ln_vol {:e} (bar {:e})",
        T::NAME,
        o.plane,
        o.ln_err,
        o.ln_bar
    );
    assert!(o.c3.is_empty(), "PH {}: C3 {:?}", T::NAME, &o.c3[..o.c3.len().min(5)]);
}

#[test]
fn ph_f64() {
    ph_pass::<f64>();
}

#[test]
fn ph_dd() {
    ph_pass::<DD>();
}

#[test]
fn ph_qd() {
    ph_pass::<QD>();
}

/// One row of the reach table: the plane steps past the table's width and the largest reach
fn reach_row<T: Lane>(via: Via, fraction: f64, last: usize, o: &Ph) {
    println!(
        "REACH {} {via:?} last {last} fraction {fraction}: table steps {}, plane steps {}, past w {}, max reach/w {:.4}, plane error {:.3e} (bar {:.3e}), ln_vol error {:.3e} (bar {:.3e}), bars {}, digest {:016x}",
        T::NAME,
        o.table_steps,
        o.plane_steps,
        o.past,
        o.reach,
        o.plane,
        1e4 * T::EPS,
        o.ln_err,
        o.ln_bar,
        if ph_passes::<T>(o) { "pass" } else { "FAIL" },
        o.digest
    );
}

const FRACTIONS: [f64; 4] = [0.3, 0.5, 0.7, 1.0];

/// L5's check on a plane's steps: none past the width, and the largest reach at most the width
fn within_width(past: usize, reach: f64) -> bool {
    past == 0 && reach <= 1.0 + 1e-12
}

/// L5's check fed known steps through `reach_of`: from the start of PH's first table step to half its width (reach 0.5),
/// to its width (1) and to 1.5 times it, which must fail
#[test]
fn reach_check_controls() {
    let m = m_matrix();
    let funcs = m
        .iter()
        .flatten()
        .filter(|&&v| v != 0.0)
        .map(|&v| Func::Scaled(v))
        .collect();
    let src = Src {
        funcs,
        valid: Valid::Never,
        nan: None,
    };
    let o = Opts::new(Plan::optimal_kt(100.0 * f64::EPSILON) + 12, f64::EPSILON);
    let tab = Table::<f64>::build(&src, 1e-3, 40.0, &o).unwrap();
    let (s, _) = tab.bounds(0);
    let w = tab.width(0);
    for (frac, past, ok) in [(0.5, 0, true), (1.0, 0, true), (1.5, 1, false)] {
        let (p, reach) = reach_of(&tab, &[s], s + frac * w);
        println!("L5 control: a step to {frac} w gives {p} past, reach {reach}");
        assert_eq!(p, past, "steps past w for a step to {frac} w");
        assert!((reach - frac).abs() <= 1e-12, "reach {reach} for a step to {frac} w");
        assert_eq!(within_width(p, reach), ok, "the check on a step to {frac} w");
    }
}

/// L5. PH at the fractions 0.3, 0.5, 0.7 and 1.0, at `last` 2 (the setting of #192's reach table) and 4 (the default), in the
/// lane, through `TableJets` with its limit: no plane step ends past the width of the table step that holds its start
/// (more than 4 ulps) and the bars of C4 pass; the uncapped rows are printed beside.
fn ph_limit<T: Lane>() {
    for last in [2usize, 4] {
        for fraction in FRACTIONS {
            let o = ph_run::<T>(Ctl::None, fraction, Some(last), Via::Jets);
            let free = ph_run::<T>(Ctl::None, fraction, Some(last), Via::Bare);
            reach_row::<T>(Via::Jets, fraction, last, &o);
            reach_row::<T>(Via::Bare, fraction, last, &free);
            assert!(
                within_width(o.past, o.reach),
                "PH {} last {last} fraction {fraction}: {} steps past w, reach {}",
                T::NAME,
                o.past,
                o.reach
            );
            assert!(
                ph_passes::<T>(&o),
                "PH {} last {last} fraction {fraction}: plane {:e}, ln_vol {:e} (bar {:e})",
                T::NAME,
                o.plane,
                o.ln_err,
                o.ln_bar
            );
        }
    }
}

#[test]
fn ph_limit_f64() {
    ph_limit::<f64>();
}

#[test]
fn ph_limit_dd() {
    ph_limit::<DD>();
}

#[test]
fn ph_limit_qd() {
    ph_limit::<QD>();
}

/// D0. A caller that does not override `limit` (`Bare`) gets the bits it got before the method existed: the digest of the
/// plane (every part of its columns and of its log-volume) after PH at fraction 0.3, default `last`, and the step count,
/// as recorded on multishoot main 46fe659 (x86_64, default build; the same on every backend). In f64 the cap never binds
/// at 0.3 (no step reaches the width), so `TableJets` gives the same digest; in dd and qd it binds, and the capped digest
/// and step count are pinned as recorded on aarch64 (NEON) and equal on x86_64, so they must match on every backend.
fn ph_digest<T: Lane>(want: u64, steps: usize, jets_want: u64, jets_steps: usize) {
    let b = ph_run::<T>(Ctl::None, 0.3, None, Via::Bare);
    println!(
        "D0 {} Bare: digest {:016x}, plane steps {}",
        T::NAME,
        b.digest,
        b.plane_steps
    );
    assert_eq!(
        (b.digest, b.plane_steps),
        (want, steps),
        "PH {}: the uncapped plane changed",
        T::NAME
    );
    let j = ph_run::<T>(Ctl::None, 0.3, None, Via::Jets);
    println!(
        "D0 {} Jets: digest {:016x}, plane steps {}",
        T::NAME,
        j.digest,
        j.plane_steps
    );
    assert_eq!(
        (j.digest, j.plane_steps),
        (jets_want, jets_steps),
        "PH {}: the capped plane changed",
        T::NAME
    );
}

#[test]
fn ph_uncapped_digest_f64() {
    ph_digest::<f64>(0xced1c61be47262de, 86, 0xced1c61be47262de, 86);
}

#[test]
fn ph_uncapped_digest_dd() {
    ph_digest::<DD>(0xe00b4ed3f3c78276, 90, 0x0d1beb3e29f708bc, 91);
}

#[test]
fn ph_uncapped_digest_qd() {
    ph_digest::<QD>(0x96c9a0ca84fa7d58, 95, 0xcebdf13dd442dce5, 98);
}

/// The control `NoLimit` (feature `mutate`) through `TableJets`: its plane steps are those of `Bare` bit for bit (the
/// identity), so it reproduces the uncapped reach table, declared from the record of main (before the cap existed): steps past
/// w in f64 at 0.5, 0.7 and 1.0 and in dd and qd at every fraction; the bars fail in dd at 0.7 and 1.0 and in qd at 0.5, 0.7
/// and 1.0, and pass in f64 at every fraction. Each cell of the plane's check "no step past w" and of the bars must come out
/// as declared, so the check fires where it should and is silent where the steps do not reach.
#[cfg(feature = "mutate")]
fn ph_nolimit<T: Lane>() {
    // (fraction, steps past w expected > 0, bars expected to fail)
    let declared = |fraction: f64| -> (bool, bool) {
        match (T::NAME, fraction) {
            ("f64", f) => (f > 0.3, false),
            ("dd", f) => (true, f >= 0.7),
            ("qd", f) => (true, f >= 0.5),
            _ => unreachable!(),
        }
    };
    for last in [2usize, 4] {
        for fraction in FRACTIONS {
            let o = ph_run::<T>(Ctl::None, fraction, Some(last), Via::NoLimit);
            let free = ph_run::<T>(Ctl::None, fraction, Some(last), Via::Bare);
            reach_row::<T>(Via::NoLimit, fraction, last, &o);
            assert_eq!(
                o.x0s,
                free.x0s,
                "NoLimit {} fraction {fraction}: the steps are not the uncapped ones",
                T::NAME
            );
            assert_eq!(o.digest, free.digest);
            let (past, fails) = declared(fraction);
            assert_eq!(
                o.past > 0,
                past,
                "NoLimit {} fraction {fraction}: {} past w",
                T::NAME,
                o.past
            );
            assert_eq!(
                !ph_passes::<T>(&o),
                fails,
                "NoLimit {} fraction {fraction}: the bars",
                T::NAME
            );
        }
    }
}

#[cfg(feature = "mutate")]
#[test]
fn ph_nolimit_f64() {
    ph_nolimit::<f64>();
}

#[cfg(feature = "mutate")]
#[test]
fn ph_nolimit_dd() {
    ph_nolimit::<DD>();
}

#[cfg(feature = "mutate")]
#[test]
fn ph_nolimit_qd() {
    ph_nolimit::<QD>();
}

// ---------------------------------------------------------------- L4: TableJets::limit

/// The limit of a step from `x0` along `dir` as §3 of the note defines it, from the table's bounds and width only:
/// `max(width - (x0 - start) dir, |far edge - x0|)`, the far edge the end along the table's direction and the start against it
fn limit_formula<T: Lane>(tab: &Table<T>, i: usize, x0: f64, dir: f64) -> f64 {
    let (s, e) = tab.bounds(i);
    let far = if dir == tab.direction() { e } else { s };
    (tab.width(i) - (x0 - s) * dir).max((far - x0).abs())
}

/// A claimed limit: from the table, its `TableJets`, `x0` and `dir`
type Claim<T> = dyn Fn(&Table<T>, &TableJets<T>, f64, f64) -> f64;

/// L4. The violations of `claimed(x0, dir)` against the formula at the samples of every step of the table of PA: the start,
/// a quarter, a half and three quarters of the step, the last f64 before its end, and the end (which belongs to the next
/// step), in both directions. Also, in the direction of the table: the value is positive, the
/// reach `|x0 - start| + limit` exceeds the width by at most 4 ulps, the start's limit is the width (at least it at a fraction
/// of 1, where the floor can raise it by the rounding of the end), and at fractions below 1 the limit is `Table::headroom`.
/// The number of samples where the claimed value is not the formula's (bitwise) is returned with the properties' violations.
fn limit_violations<T: Lane>(fraction: f64, claimed: &Claim<T>) -> (Vec<String>, usize) {
    let case = case_named("PA");
    let mut o = opts_for::<T>(&case, 4, Ctl::None);
    o.fraction = fraction;
    let tab = Table::<T>::build(&case.src(), case.xa, case.xb, &o).unwrap();
    let jets = TableJets::new(&tab, vec![(0, 0), (1, 1), (2, 2)]);
    let td = tab.direction();
    let mut bad = vec![];
    let mut floor_matters = 0;
    for i in 0..tab.steps() {
        let (s, e) = tab.bounds(i);
        let before_end = if td > 0.0 { e.next_down() } else { e.next_up() };
        let mut xs = vec![s, s + 0.25 * (e - s), s + 0.5 * (e - s), s + 0.75 * (e - s), before_end];
        if i + 1 < tab.steps() {
            xs.push(e);
        }
        for x0 in xs {
            let at = tab.find(x0).unwrap();
            for dir in [td, -td] {
                let got = claimed(&tab, &jets, x0, dir);
                let want = limit_formula(&tab, at, x0, dir);
                if got.to_bits() != want.to_bits() {
                    bad.push(format!("step {i} x0 {x0:e} dir {dir}: limit {got:e}, formula {want:e}"));
                }
                if dir == td {
                    let (st, _) = tab.bounds(at);
                    let w = tab.width(at);
                    let a = (x0 - st).abs();
                    if got.is_nan() || got <= 0.0 {
                        bad.push(format!("step {i} x0 {x0:e}: limit {got:e} is not positive"));
                    }
                    if a + got - w > 4.0 * f64::EPSILON * e.abs().max(s.abs()) {
                        bad.push(format!("step {i} x0 {x0:e}: reach {} past the width {w:e}", a + got));
                    }
                    if x0 == st && (got < w || (fraction < 1.0 && got != w)) {
                        bad.push(format!("step {i}: limit at the start {got:e} is not the width {w:e}"));
                    }
                    if fraction < 1.0 && got.to_bits() != tab.headroom(x0).to_bits() {
                        bad.push(format!(
                            "step {i} x0 {x0:e}: limit {got:e}, headroom {:e}",
                            tab.headroom(x0)
                        ));
                    }
                    if (w - a) < (e - x0).abs() {
                        floor_matters += 1;
                    }
                }
            }
        }
    }
    println!(
        "L4 {} fraction {fraction}: {} steps, the floor is the limit at {floor_matters} samples",
        T::NAME,
        tab.steps()
    );
    (bad, floor_matters)
}

fn limit_pass<T: Lane>() {
    for fraction in [0.3, 1.0] {
        let (bad, floor) = limit_violations::<T>(fraction, &|_, j, x0, dir| JetSource::<T>::limit(j, x0, dir));
        assert!(
            bad.is_empty(),
            "{} fraction {fraction}: {:#?}",
            T::NAME,
            &bad[..bad.len().min(6)]
        );
        // the floor decides only where the rounded end of a step lies past start + width: fraction 1 only
        assert_eq!(
            floor > 0,
            fraction == 1.0,
            "{} fraction {fraction}: floor at {floor} samples",
            T::NAME
        );
    }
}

#[test]
fn tablejets_limit_f64() {
    limit_pass::<f64>();
}

#[test]
fn tablejets_limit_dd() {
    limit_pass::<DD>();
}

/// The wrong inputs of L4, each reported: a limit that ignores `dir` (the table's direction always), one that is the
/// headroom without the floor (at fraction 1, where the floor decides), one scaled by 1.001
#[test]
fn tablejets_limit_wrong_inputs() {
    fn go<T: Lane>() {
        let cases: [(&str, f64, Box<Claim<T>>); 3] = [
            (
                "ignores dir",
                0.3,
                Box::new(|_, j, x0, _| JetSource::<T>::limit(j, x0, 1.0)),
            ),
            (
                "no floor",
                1.0,
                Box::new(|t, _, x0, dir| {
                    // the room in the width, without the floor at the far edge of the table step
                    let i = t.find(x0).unwrap();
                    let (s, _) = t.bounds(i);
                    t.width(i) - (x0 - s) * dir
                }),
            ),
            (
                "scaled",
                0.3,
                Box::new(|_, j, x0, dir| 1.001 * JetSource::<T>::limit(j, x0, dir)),
            ),
        ];
        for (name, fraction, f) in cases {
            let (bad, _) = limit_violations::<T>(fraction, &*f);
            println!(
                "L4 wrong input '{name}' {} fraction {fraction}: {} violations",
                T::NAME,
                bad.len()
            );
            assert!(!bad.is_empty(), "the wrong input '{name}' passed L4 in {}", T::NAME);
        }
    }
    go::<f64>();
    go::<DD>();
}

// ---------------------------------------------------------------- the controls

/// The wrong input `ref_scale`: the reference function times 1 + 1e-4; C1 fails in every lane
#[test]
fn ref_scale_fires() {
    fn go<T: Lane>() {
        let case = case_named("PC");
        let tab = build::<T>(&case, 4, Ctl::None);
        let (e, _) = c1(&case, &tab, 1.0 + 1e-4);
        println!("ref_scale PC {}: C1 maxE {e:.3e} (bar {:.1e})", T::NAME, bar::<T>());
        assert!(exceeds(e, bar::<T>()));
    }
    go::<f64>();
    go::<DD>();
    go::<QD>();
}

/// what a library control must do on a case and lane: Some((C1 fires, C2 fires)), None where not declared
#[cfg(feature = "mutate")]
fn declared(ctl: Ctl, case: &str, lane: &str) -> Option<(bool, bool)> {
    // PD in qd and PP have no radius to cut by: their width is the cap (an exact polynomial), so the controls that act on
    // the width leave them as they are
    let exact_poly = (case == "PD" && lane == "qd") || case == "PP";
    // PD at `last` 4 has room: a fraction of 1 stays within the bar in C1 and fires C2 only (below, FractionOne)
    match ctl {
        Ctl::Wide => match case {
            "PA" | "PB" | "PC" | "PF" => Some((true, true)),
            "PD" | "PP" => Some(if exact_poly { (false, false) } else { (true, true) }),
            _ => None,
        },
        Ctl::FractionOne => match case {
            "PA" | "PB" | "PC" | "PF" => Some((true, true)),
            "PD" | "PP" => Some((false, !exact_poly)),
            _ => None,
        },
        Ctl::LooseTail => match case {
            "PA" | "PB" | "PC" | "PF" => Some((true, true)),
            "PD" | "PP" => Some(if exact_poly { (false, false) } else { (true, true) }),
            _ => None,
        },
        Ctl::IgnoreValidTo => match case {
            "PB" => Some((true, true)),
            "PA" | "PF" => Some((false, true)),
            _ => None,
        },
        Ctl::NoShift => match case {
            "PA" | "PB" | "PC" | "PD" | "PF" | "PP" => Some((true, false)),
            _ => None,
        },
        Ctl::ShiftF64 => match case {
            "PP" => Some((lane != "f64", false)),
            "PA" | "PB" | "PC" | "PD" | "PF" => Some((false, false)),
            _ => None,
        },
        Ctl::Unscaled => match case {
            "PS" => Some((true, true)),
            _ => None,
        },
        Ctl::None => None,
    }
}

#[cfg(feature = "mutate")]
fn control_cells<T: Lane>() {
    let ctls = [
        Ctl::Wide,
        Ctl::FractionOne,
        Ctl::LooseTail,
        Ctl::IgnoreValidTo,
        Ctl::NoShift,
        Ctl::ShiftF64,
        Ctl::Unscaled,
    ];
    let mut wrong = vec![];
    for ctl in ctls {
        for case in cases().iter().filter(|c| c.lanes.contains(&T::NAME)) {
            let Some((f1, f2)) = declared(ctl, case.name, T::NAME) else {
                continue;
            };
            let r = run::<T>(case, 4, ctl);
            let c1_fires = exceeds(r.c1, bar::<T>());
            let c2_fires = !r.c2.is_empty();
            println!(
                "control {ctl:?} on {} {}: C1 maxE {:.3e} ({}), C2 violations {} ({}), steps {}",
                case.name,
                T::NAME,
                r.c1,
                if c1_fires { "fires" } else { "silent" },
                r.c2.len(),
                if c2_fires { "fires" } else { "silent" },
                r.steps
            );
            if (c1_fires, c2_fires) != (f1, f2) {
                wrong.push(format!(
                    "{ctl:?} on {} {}: C1 fires {c1_fires} (declared {f1}), C2 fires {c2_fires} (declared {f2})",
                    case.name,
                    T::NAME
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[cfg(feature = "mutate")]
#[test]
fn controls_f64() {
    control_cells::<f64>();
}

#[cfg(feature = "mutate")]
#[test]
fn controls_dd() {
    control_cells::<DD>();
}

#[cfg(feature = "mutate")]
#[test]
fn controls_qd() {
    control_cells::<QD>();
}

/// the controls through the plane (PH): `FractionOne` and `LooseTail` fail the log-volume bar in dd and qd and are
/// silent in f64, where the bar (1e4 eps = 1e-12) is above their effect; `Wide` is not run (the plane's steps collapse
/// on the table's garbage and the integration does not finish). `FractionOne` is run through the plane without its cap
/// (`Via::NoLimit`): with the cap (`TableJets::limit`) the plane stays inside the width whatever the fraction, and the
/// control is silent there (`ph_fraction_one_is_capped`). `LooseTail` is a wrong width, which the cap does not repair.
#[cfg(feature = "mutate")]
fn ph_controls<T: Lane>(fires: bool) {
    for (ctl, via) in [(Ctl::FractionOne, Via::NoLimit), (Ctl::LooseTail, Via::Jets)] {
        let o = ph_run::<T>(ctl, 0.3, None, via);
        ph_report::<T>(&format!("{ctl:?} {via:?}"), &o);
        assert_eq!(
            !ph_passes::<T>(&o),
            fires,
            "PH {} {ctl:?}: plane {:e}, ln_vol {:e} (bar {:e})",
            T::NAME,
            o.plane,
            o.ln_err,
            o.ln_bar
        );
    }
}

/// `FractionOne` (the table's steps are the whole width) through the capped plane: no step past the width and the bars pass
/// in every lane, which is the cap's effect (the uncapped plane fails them in dd and qd: `ph_controls_dd`)
#[cfg(feature = "mutate")]
fn ph_fraction_one_is_capped<T: Lane>() {
    let o = ph_run::<T>(Ctl::FractionOne, 0.3, None, Via::Jets);
    ph_report::<T>("FractionOne Jets", &o);
    assert_eq!(o.past, 0, "PH {} FractionOne: {} steps past w", T::NAME, o.past);
    assert!(
        ph_passes::<T>(&o),
        "PH {} FractionOne with the cap: ln_vol {:e}",
        T::NAME,
        o.ln_err
    );
}

#[cfg(feature = "mutate")]
#[test]
fn ph_fraction_one_is_capped_all() {
    ph_fraction_one_is_capped::<f64>();
    ph_fraction_one_is_capped::<DD>();
    ph_fraction_one_is_capped::<QD>();
}

#[cfg(feature = "mutate")]
#[test]
fn ph_controls_f64() {
    ph_controls::<f64>(false);
}

#[cfg(feature = "mutate")]
#[test]
fn ph_controls_dd() {
    ph_controls::<DD>(true);
}

#[cfg(feature = "mutate")]
#[test]
fn ph_controls_qd() {
    ph_controls::<QD>(true);
}

// ---------------------------------------------------------------- the review's edge cases, and C3's control

/// C3's control: the comparator is fed a wrong prototype (a count one too many, a start moved by 1e-6, no record) and
/// must report each
#[test]
fn c3_fires() {
    let case = case_named("PA");
    let tab = build::<DD>(&case, 4, Ctl::None);
    assert!(c3::<DD>("PA", &tab).is_empty());
    let count: Vec<StepRow> = STEPS.iter().map(|&(a, b, n, s)| (a, b, n + 1, s)).collect();
    assert_eq!(c3_rows::<DD>(&count, "PA", &tab).len(), 1);
    let moved: Vec<StepRow> = STEPS
        .iter()
        .map(|&(a, b, n, s)| {
            let v: Vec<StepStart> = s
                .iter()
                .map(|&(i, x)| (i, if i == 20 { x * (1.0 + 1e-6) } else { x }))
                .collect();
            (a, b, n, &*Box::leak(v.into_boxed_slice()))
        })
        .collect();
    assert_eq!(c3_rows::<DD>(&moved, "PA", &tab).len(), 1);
    assert_eq!(c3_rows::<DD>(&[], "PA", &tab).len(), 1);
}

/// a source of one function with given coefficients (the rest zero) about every point, whose series stop holding at
/// `valid_fwd` when the path runs forward from below it
struct Fixed {
    c: Vec<f64>,
    valid_fwd: f64,
}

impl<T: Lane> SeriesSource<T> for Fixed {
    fn functions(&self) -> usize {
        1
    }
    fn series(&self, x0: f64, dir: f64, nb: usize, out: &mut [T]) -> f64 {
        for (k, o) in out[..nb].iter_mut().enumerate() {
            *o = T::from_f64(self.c.get(k).copied().unwrap_or(0.0));
        }
        if dir > 0.0 && x0 < self.valid_fwd {
            self.valid_fwd
        } else {
            dir * f64::INFINITY
        }
    }
}

/// two coefficients per function and `last` 1 set outright (`last` 2 would read c_0, which no tail passes; the default
/// is tested by itself)
fn opts2(tail: f64) -> Opts {
    let mut o = Opts::new(2, tail);
    o.last = 1;
    o
}

fn fixed(c: &[f64]) -> Fixed {
    Fixed {
        c: c.to_vec(),
        valid_fwd: f64::INFINITY,
    }
}

/// `Opts::new(2, ..)` is a valid setting: the default `last` is at most nb - 1 (a `last` of nb reads c_0, which no tail passes)
#[test]
fn default_last_fits_small_nb() {
    let o = Opts::new(2, 1e-6);
    assert!(o.last <= 1);
    let t = Table::<f64>::build(&fixed(&[1.0, 0.0]), 0.0, 1.0, &o).unwrap();
    assert_eq!(t.bounds(t.steps() - 1).1, 1.0);
}

/// a path shorter than the widths the search used to give up at: coefficients [1, 1e300] on [0, 1e-300], where the test
/// fails at 5e-301 and passes at 6.25e-302
#[test]
fn tiny_path_is_not_a_stall() {
    let mut o = Opts::new(2, 0.1);
    o.last = 1;
    o.fraction = 1.0;
    let t = Table::<f64>::build(&fixed(&[1.0, 1e300]), 0.0, 1e-300, &o).expect("a step of 6e-302 moves x");
    assert_eq!(t.bounds(t.steps() - 1).1, 1e-300);
    assert!(t.steps() > 1);
}

/// a path of 1e308 with fraction 0.5: `limit / fraction` overflows, and the search must still end
#[test]
fn huge_path_ends() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let mut o = Opts::new(2, 0.1);
        o.last = 1;
        o.fraction = 0.5;
        // the function 1 + x: its series about x0 is [1 + x0, 1]
        struct Linear;
        impl SeriesSource<f64> for Linear {
            fn functions(&self) -> usize {
                1
            }
            fn series(&self, x0: f64, dir: f64, nb: usize, out: &mut [f64]) -> f64 {
                out[..nb].iter_mut().for_each(|o| *o = 0.0);
                out[0] = 1.0 + x0;
                out[1] = 1.0;
                dir * f64::INFINITY
            }
        }
        let r = Table::<f64>::build(&Linear, 0.0, 1e308, &o).map(|t| (t.steps(), t.bounds(t.steps() - 1).1));
        let _ = tx.send(r);
    });
    let r = rx
        .recv_timeout(std::time::Duration::from_secs(20))
        .expect("the width search does not end");
    let (steps, end) = r.unwrap();
    println!("path of 1e308: {steps} steps");
    assert_eq!(end, 1e308);
}

/// the source's piece ends at 0, the path at 1, and x = -2^54: both distances round to 2^54, and the step must end at the
/// nearer, 0
#[test]
fn piece_end_before_path_end() {
    let x = -(2.0f64.powi(54));
    let src = Fixed {
        c: vec![1.0, 0.0],
        valid_fwd: 0.0,
    };
    let mut o = opts2(1e-6);
    o.fraction = 1.0;
    let t = Table::<f64>::build(&src, x, 1.0, &o).unwrap();
    assert_eq!(t.bounds(0), (x, 0.0), "the first step ends at the piece end");
    assert_eq!(t.bounds(t.steps() - 1).1, 1.0);
}

/// `hmax` bounds the stored endpoint: from 1 to the next f64, one ulp of 2^-52, with `hmax` 3 2^-54 no step fits
#[test]
fn hmax_bounds_the_stored_step() {
    let ulp = 2.0f64.powi(-52);
    let mut o = opts2(1e-6);
    o.hmax = 3.0 * 2.0f64.powi(-54);
    match Table::<f64>::build(&fixed(&[1.0, 0.0]), 1.0, 1.0 + ulp, &o) {
        Err(Error::Stall { x }) => assert_eq!(x, 1.0),
        other => panic!("{other:?}"),
    }
    // and with room for the ulp the step is the ulp
    o.hmax = 2.0 * ulp;
    let t = Table::<f64>::build(&fixed(&[1.0, 0.0]), 1.0, 1.0 + ulp, &o).unwrap();
    assert_eq!(t.bounds(0), (1.0, 1.0 + ulp));
}

/// a step or function index outside the table is not read as another step's series
#[test]
#[should_panic(expected = "function")]
fn series_index_is_checked() {
    let mut o = opts2(1e-6);
    o.hmax = 0.25;
    let t = Table::<f64>::build(&fixed(&[1.0, 0.0]), 0.0, 1.0, &o).unwrap();
    assert!(t.steps() >= 4);
    let _ = t.series(0, 1);
}

#[test]
#[should_panic(expected = "twice")]
fn tablejets_rejects_a_repeated_entry() {
    struct Two;
    impl<T: Lane> SeriesSource<T> for Two {
        fn functions(&self) -> usize {
            2
        }
        fn series(&self, _x0: f64, dir: f64, nb: usize, out: &mut [T]) -> f64 {
            out.iter_mut().for_each(|o| *o = T::zero());
            out[0] = T::one();
            out[nb] = T::one();
            dir * f64::INFINITY
        }
    }
    let t = Table::<f64>::build(&Two, 0.0, 1.0, &opts2(1e-6)).unwrap();
    let _ = TableJets::new(&t, vec![(0, 0), (0, 0)]);
}

/// a request for more coefficients than the table stores stops with a message, not by silently dropping orders
#[test]
#[should_panic(expected = "exceeds the table's nb")]
fn tablejets_names_an_order_beyond_nb() {
    use multishoot::plane::{JetSource, Jets};
    let t = Table::<f64>::build(&fixed(&[1.0, 0.0]), 0.0, 1.0, &opts2(1e-6)).unwrap();
    let j = TableJets::new(&t, vec![(0, 0)]);
    let mut out = Jets::<f64>::new(&[(0, 0)], 3);
    j.jets(0.5, 3, &mut out);
}

/// The width is where the search ended, not an interval: a series [1, 0, 10, 1] with `last` 2 and tail 0.6 passes at 10
/// (the last two terms are 1000 and 1000 of 2001) and fails at 2 (40 and 8 of 49). With fraction 1 the width is 10, and
/// `headroom` is the distance to it; the module's docs say this is pointwise outside the cases they derive.
#[test]
fn width_is_a_point_where_the_test_passes() {
    let mut o = Opts::new(4, 0.6);
    o.last = 2;
    o.fraction = 1.0;
    let t = Table::<f64>::build(&fixed(&[1.0, 0.0, 10.0, 1.0]), 0.0, 10.0, &o).unwrap();
    assert_eq!(t.width(0), 10.0);
    assert_eq!(t.headroom(0.0), 10.0);
    let c = [vec![1.0, 0.0, 10.0, 1.0]];
    assert_eq!(width_log(&c, 10.0, 0.6, 2), 10.0);
    assert!(width_log(&c, 2.0, 0.6, 2) < 2.0, "the test fails at 2");
}

// ---------------------------------------------------------------- scaled coefficients
//
// A source that gives its series in a scaled variable (`SeriesSource::series_scaled`) lets the table go on where the
// plain coefficients leave f64's range. The criteria below were written before the first run of the code (negative-mass-raw
// `I265-dh170/stage2/criteria.md`, which also holds the independent 90-digit prototype's step counts and Stall points).
// `1/(x-5)` is PG as above, `Stall x` the point where its step stops moving x: 4.99999999999999111821580299874767661094665527343750
// in f64 and 4.99999999999998667732370449812151491641998291015625 in dd and qd.

/// 2^q as an f64, q in -1022..=1023
fn p2(q: i32) -> f64 {
    assert!((-1022..=1023).contains(&q), "2^{q} is not a normal f64");
    f64::from_bits(((q + 1023) as u64) << 52)
}

/// `x` times 2^e by exact powers in steps that stay in range
fn times_pow2<T: Lane>(mut x: T, mut e: i64) -> T {
    while e > 1000 {
        x = x * T::from_f64(p2(1000));
        e -= 1000;
    }
    while e < -1000 {
        x = x * T::from_f64(p2(-1000));
        e += 1000;
    }
    x * T::from_f64(p2(e as i32))
}

/// `x` in the lane `W`, which holds it exactly where it has at least as many parts
fn widen<T: Lane, W: Lane>(x: T) -> W {
    x.parts().iter().rev().fold(W::zero(), |a, &p| a + W::from_f64(p))
}

/// `1/(x - p)`, its series about x0 with the coefficient k scaled by `l^k`: `(c_k l) / d` from `c_(k-1)`, which is bit
/// for bit the plain coefficient times `l^k` where nothing under- or overflows
fn pole_series<T: Lane>(x0: f64, p: f64, l: f64, nb: usize, out: &mut [T]) {
    let d = T::from_f64(x0) - T::from_f64(p);
    let l = T::from_f64(l);
    out[0] = d.recip();
    for k in 0..nb - 1 {
        out[k + 1] = -(out[k] * l) / d;
    }
}

/// `1/(x - p)` as a source, with the scaled series where `opt_in`
struct Pole {
    p: f64,
    opt_in: bool,
}

impl<T: Lane> SeriesSource<T> for Pole {
    fn functions(&self) -> usize {
        1
    }
    fn series(&self, x0: f64, dir: f64, nb: usize, out: &mut [T]) -> f64 {
        pole_series(x0, self.p, 1.0, nb, out);
        dir * f64::INFINITY
    }
    fn series_scaled(&self, x0: f64, dir: f64, nb: usize, q: i32, out: &mut [T]) -> Option<f64> {
        self.opt_in.then(|| {
            pole_series(x0, self.p, p2(q), nb, out);
            dir * f64::INFINITY
        })
    }
}

/// A source seen from outside: the calls to `series`, and the (x0, q) of each call to `series_scaled`
struct Spy<S> {
    inner: S,
    plain: Cell<usize>,
    scaled: RefCell<Vec<(f64, i32)>>,
}

impl<S> Spy<S> {
    fn new(inner: S) -> Self {
        Spy {
            inner,
            plain: Cell::new(0),
            scaled: RefCell::new(vec![]),
        }
    }
}

impl<T: Lane, S: SeriesSource<T>> SeriesSource<T> for Spy<S> {
    fn functions(&self) -> usize {
        self.inner.functions()
    }
    fn series(&self, x0: f64, dir: f64, nb: usize, out: &mut [T]) -> f64 {
        self.plain.set(self.plain.get() + 1);
        self.inner.series(x0, dir, nb, out)
    }
    fn series_scaled(&self, x0: f64, dir: f64, nb: usize, q: i32, out: &mut [T]) -> Option<f64> {
        self.scaled.borrow_mut().push((x0, q));
        self.inner.series_scaled(x0, dir, nb, q, out)
    }
}

/// PG's source with its scaled series, and the table built from `xa` to `xb`
fn pg_from<T: Lane>(xa: f64, xb: f64, o: &Opts) -> (Result<Table<T>, Error>, Spy<Pole>) {
    let spy = Spy::new(Pole { p: 5.0, opt_in: true });
    (Table::<T>::build(&spy, xa, xb, o), spy)
}

fn outcome<T: Lane>(r: &Result<Table<T>, Error>) -> String {
    match r {
        Ok(t) => format!("Ok, {} steps", t.steps()),
        Err(e) => format!("{e:?}"),
    }
}

fn stall_x<T: Lane>() -> f64 {
    let s = if T::NAME == "f64" {
        "4.99999999999999111821580299874767661094665527343750"
    } else {
        "4.99999999999998667732370449812151491641998291015625"
    };
    s.parse().unwrap()
}

/// the table of `Opts::new` of the lane
fn lane_opts<T: Lane>() -> Opts {
    Opts::new(T::NB, T::TAIL)
}

/// Whether the march of PG from `xa` ends in `Err(Stall)` at `Stall x` after `calls` calls to `series`; prints the bits
/// that must not depend on the backend
fn stall_check<T: Lane>(label: &str, xa: f64, calls: usize, o: &Opts) -> Result<Spy<Pole>, String> {
    let (r, spy) = pg_from::<T>(xa, 10.0, o);
    println!(
        "{label} {}: {}, series calls {}, scaled calls {}",
        T::NAME,
        outcome(&r),
        spy.plain.get(),
        spy.scaled.borrow().len()
    );
    let Err(Error::Stall { x }) = r else {
        return Err(outcome(&r));
    };
    println!("{label} {}: Stall x bits {:016x}", T::NAME, x.to_bits());
    if !(x < 5.0 && 5.0 - x < 1e-9) {
        return Err(format!("stalled at {x:.17}, not within 1e-9 below 5"));
    }
    if x.to_bits() != stall_x::<T>().to_bits() {
        return Err(format!("stalled at {x:.50}, not at {:.50}", stall_x::<T>()));
    }
    if spy.plain.get() != calls {
        return Err(format!("{} calls to series, expected {calls}", spy.plain.get()));
    }
    Ok(spy)
}

/// **T1, C5 as worded.** PG on [0, 10] in f64, dd and qd passes iff `Err(Stall { x })` with `0 < 5 - x < 1e-9`, x equal
/// to `Stall x` bit for bit, and 708 (f64), 999 (dd) and 1051 (qd) calls to `series` (the prototype's 707, 998 and 1050
/// steps and the call that stalls). In f64 the plain series never leaves the range, so `series_scaled` is not called.
fn t1_check<T: Lane>(o: &Opts) -> Result<(), String> {
    let calls = match T::NAME {
        "f64" => 708,
        "dd" => 999,
        _ => 1051,
    };
    let spy = stall_check::<T>("T1", 0.0, calls, o)?;
    if T::NAME == "f64" && !spy.scaled.borrow().is_empty() {
        return Err("f64 called series_scaled".to_string());
    }
    Ok(())
}

#[test]
fn t1_c5_f64() {
    t1_check::<f64>(&lane_opts::<f64>()).unwrap();
}

#[test]
fn t1_c5_dd() {
    t1_check::<DD>(&lane_opts::<DD>()).unwrap();
}

#[test]
fn t1_c5_qd() {
    t1_check::<QD>(&lane_opts::<QD>()).unwrap();
}

/// the largest relative error of the scaled jets `got` about x0 at rung `q` against `(-2^q / d)^k / d`, `d = x0 - 5`,
/// formed in the lane `W` (infinity where a coefficient is not finite); not a pass criterion, since a shifted truncated
/// series is not accurate coefficient by coefficient at the high orders, on a plain step either
fn coefficient_error<T: Lane, W: Lane>(got: &[T], x0: f64, q: i32) -> f64 {
    let d = W::from_f64(x0) - W::from_f64(5.0);
    let r = -(W::from_f64(p2(q)) / d);
    let mut p = W::one();
    let mut worst = 0.0f64;
    for g in got {
        if !g.to_f64().is_finite() {
            return f64::INFINITY;
        }
        let want = p / d;
        worst = worst.max(((widen::<T, W>(*g) - want) / want).to_f64().abs());
        p = p * r;
    }
    worst
}

/// C1 for jets `got` in the scaled variable `t = h 2^-q` about x0 (q 0 on a plain step): the largest over h = u 0.7 w
/// (u in 0, 1/4, 1/2, 3/4, 1) of `|sum_k got_k t^k - 1/(x0 + h - 5)| / sum_k |got_k| t^k`, infinity where a coefficient
/// is not finite, and NaN where the error is
fn scaled_c1<T: Lane>(got: &[T], x0: f64, q: i32, w: f64) -> f64 {
    if got.iter().any(|c| !c.to_f64().is_finite()) {
        return f64::INFINITY;
    }
    let mut worst = 0.0f64;
    for u in T_SAMPLES {
        let h = u * 0.7 * w;
        let t = times_pow2(T::from_f64(h), -i64::from(q));
        let p = got.iter().rev().fold(T::zero(), |p, &c| p * t + c);
        let (mut sc, mut tk) = (0.0, 1.0);
        for c in got {
            sc += c.to_f64().abs() * tk;
            tk *= t.to_f64();
        }
        let r = (T::from_f64(x0) + T::from_f64(h) - T::from_f64(5.0)).recip();
        let e = (p - r).to_f64().abs() / sc;
        if e.is_nan() {
            return f64::NAN;
        }
        worst = worst.max(e);
    }
    worst
}

/// **T2a, the lookup on a scaled step.** PG from 0 to 5 - 2e-14 in dd and qd; `shifted_scaled` at x0 = 5 - 1e-12 and
/// 5 - 3e-14 with kj = nb passes iff every coefficient is finite, `scaled_c1` (C1 in the scaled variable) is at most
/// `bar` = 10 tail, its `q` is the `Table::scale` of the step that holds x0 and is not 0, and `shifted` on that step
/// panics.
fn t2a_check<T: Lane, W: Lane>(o: &Opts) -> Result<(), String> {
    let (r, _) = pg_from::<T>(0.0, 5.0 - 2e-14, o);
    #[allow(unused_mut)]
    let mut tab = r.map_err(|e| format!("build: {e}"))?;
    #[cfg(feature = "mutate")]
    tab.set_control(o.control);
    for x0 in [5.0 - 1e-12, 5.0 - 3e-14] {
        let i = tab.find(x0).ok_or(format!("{x0} is outside the table"))?;
        let mut out = vec![T::zero(); T::NB];
        let q = tab.shifted_scaled(x0, 0, T::NB, &mut out);
        let e = scaled_c1(&out, x0, q, tab.width(i));
        println!(
            "T2a {}: x0 = 5 - {:.3e}, step {i}, q {q}, C1 {e:.3e}, coefficient error {:.3e}",
            T::NAME,
            5.0 - x0,
            coefficient_error::<T, W>(&out, x0, q)
        );
        if q != tab.scale(i) || q == 0 {
            return Err(format!("q = {q}, the step's scale {}", tab.scale(i)));
        }
        if exceeds(e, bar::<T>()) {
            return Err(format!("x0 = {x0}: C1 {e:e} above {:e}", bar::<T>()));
        }
        let mut plain = vec![T::zero(); T::NB];
        if catch_unwind(AssertUnwindSafe(|| tab.shifted(x0, 0, T::NB, &mut plain))).is_ok() {
            return Err(format!("x0 = {x0}: shifted returned on a scaled step"));
        }
    }
    Ok(())
}

#[test]
fn t2a_scaled_lookup_dd() {
    t2a_check::<DD, QD>(&lane_opts::<DD>()).unwrap();
}

#[test]
fn t2a_scaled_lookup_qd() {
    t2a_check::<QD, OD>(&lane_opts::<QD>()).unwrap();
}

/// **T2b, at the rung the ladder accepts.** The pole behind the start: PG from `xa` to 10, where the plain series
/// overflows and the ladder descends from the exponent of `limit` (2). The closed form of the first step's order nb - 1
/// puts the accepted rung at -14 in qd from `xa = 5 + 5.2269e-10` (that coefficient 0.003 decades below f64::MAX) and at
/// -15 in dd from `xa = 5 + 24 ulp` (29 decades below). Passes iff `Table::scale(0)` is that rung and, at each distinct
/// x0 of start + t len of step 0 (t = 0, 1/4, 1/2, 3/4, and the last f64 before its end; dd's step is one ulp long and
/// has the start alone), `shifted_scaled` gives finite coefficients with `scaled_c1` at most `bar` = 10 tail. A miss is
/// reported, not repaired: no margin rung is added and no bar loosened.
fn t2b_check<T: Lane, W: Lane>(xa: f64, rung: i32, o: &Opts) -> Result<(), String> {
    let (r, spy) = pg_from::<T>(xa, 10.0, o);
    #[allow(unused_mut)]
    let mut tab = r.map_err(|e| format!("build: {e}"))?;
    #[cfg(feature = "mutate")]
    tab.set_control(o.control);
    let q = tab.scale(0);
    println!(
        "T2b {}: xa = 5 + {:.4e}, rungs tried {:?}, accepted {q}, step 0 is {:.3e} long",
        T::NAME,
        xa - 5.0,
        spy.scaled
            .borrow()
            .iter()
            .filter(|r| r.0 == xa)
            .map(|r| r.1)
            .collect::<Vec<_>>(),
        tab.bounds(0).1 - tab.bounds(0).0
    );
    if q != rung {
        return Err(format!("accepted rung {q}, predicted {rung}"));
    }
    let (s, e) = tab.bounds(0);
    let mut xs = vec![
        s,
        s + 0.25 * (e - s),
        s + 0.5 * (e - s),
        s + 0.75 * (e - s),
        e.next_down(),
    ];
    xs.retain(|&x| tab.find(x) == Some(0));
    xs.dedup_by_key(|x| x.to_bits());
    println!("T2b {}: {} distinct points in step 0", T::NAME, xs.len());
    for x0 in xs {
        let mut out = vec![T::zero(); T::NB];
        let got = tab.shifted_scaled(x0, 0, T::NB, &mut out);
        let err = scaled_c1(&out, x0, got, tab.width(0));
        println!(
            "T2b {}: x0 = start + {:.3e}, C1 {err:.3e}, coefficient error {:.3e}",
            T::NAME,
            x0 - s,
            coefficient_error::<T, W>(&out, x0, got)
        );
        if got != q || exceeds(err, bar::<T>()) {
            return Err(format!("x0 = {x0}: q {got}, C1 {err:e} above {:e}", bar::<T>()));
        }
    }
    Ok(())
}

fn t2b_dd_start() -> f64 {
    f64::from_bits(5.0f64.to_bits() + 24)
}

fn t2b_qd_start() -> f64 {
    f64::from_bits(0x401400000008fb0a)
}

#[test]
fn t2b_accepted_rung_dd() {
    t2b_check::<DD, QD>(t2b_dd_start(), -15, &lane_opts::<DD>()).unwrap();
}

#[test]
fn t2b_accepted_rung_qd() {
    t2b_check::<QD, OD>(t2b_qd_start(), -14, &lane_opts::<QD>()).unwrap();
}

/// **T3a, covariance of the rule.** A pole at 15 2^e on [0, 10 2^e] in dd with the plain source: step points and widths
/// equal those of e = 0 times 2^e bit for bit, stored coefficient k equal to the e = 0 one times `2^(-e (k + 1))`. The
/// comparison against the table of e + 1 must fail.
fn t3a_compare(tab: &Table<DD>, base: &Table<DD>, e: i32) -> Result<(), String> {
    if tab.steps() != base.steps() {
        return Err(format!("{} steps, expected {}", tab.steps(), base.steps()));
    }
    let s = p2(e);
    for i in 0..base.steps() {
        let (bs, be) = base.bounds(i);
        let (ts, te) = tab.bounds(i);
        if ts.to_bits() != (bs * s).to_bits() || te.to_bits() != (be * s).to_bits() {
            return Err(format!("step {i}: [{ts}, {te}] against [{}, {}]", bs * s, be * s));
        }
        if tab.width(i).to_bits() != (base.width(i) * s).to_bits() {
            return Err(format!(
                "step {i}: width {} against {}",
                tab.width(i),
                base.width(i) * s
            ));
        }
        for (k, (a, b)) in tab.series(i, 0).iter().zip(base.series(i, 0)).enumerate() {
            for (pa, pb) in a.parts().iter().zip(b.parts()) {
                let want = times_pow2::<f64>(pb, -i64::from(e) * (k as i64 + 1));
                if pa.to_bits() != want.to_bits() {
                    return Err(format!("step {i}, c_{k}: {pa:e} against {want:e}"));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn t3a_the_rule_is_covariant() {
    let at = |e: i32| {
        let src = Pole {
            p: 15.0 * p2(e),
            opt_in: false,
        };
        Table::<DD>::build(&src, 0.0, 10.0 * p2(e), &lane_opts::<DD>()).expect("a pole at 15 2^e is off the path")
    };
    let base = at(0);
    println!("T3a: {} steps at e = 0", base.steps());
    for e in [-12, -9, 9, 12] {
        let tab = at(e);
        t3a_compare(&tab, &base, e).unwrap_or_else(|m| panic!("e = {e}: {m}"));
        assert!(
            t3a_compare(&tab, &base, e + 1).is_err(),
            "e = {e}: the table of e + 1 matches"
        );
    }
}

/// a source whose plain series is not finite and whose scaled series is the case's plain series times `2^(q k)`
struct Always<S>(S);

impl<T: Lane, S: SeriesSource<T>> SeriesSource<T> for Always<S> {
    fn functions(&self) -> usize {
        self.0.functions()
    }
    fn series(&self, x0: f64, dir: f64, nb: usize, out: &mut [T]) -> f64 {
        let valid = self.0.series(x0, dir, nb, out);
        out[0] = T::from_f64(f64::INFINITY);
        valid
    }
    fn series_scaled(&self, x0: f64, dir: f64, nb: usize, q: i32, out: &mut [T]) -> Option<f64> {
        let valid = self.0.series(x0, dir, nb, out);
        for (j, c) in out.iter_mut().enumerate() {
            *c = times_pow2(*c, i64::from(q) * (j % nb) as i64);
        }
        Some(valid)
    }
}

/// a source that has the scaled form and must never be asked for it
struct Quiet<S>(S);

impl<T: Lane, S: SeriesSource<T>> SeriesSource<T> for Quiet<S> {
    fn functions(&self) -> usize {
        self.0.functions()
    }
    fn series(&self, x0: f64, dir: f64, nb: usize, out: &mut [T]) -> f64 {
        self.0.series(x0, dir, nb, out)
    }
    fn series_scaled(&self, _: f64, _: f64, _: usize, _: i32, _: &mut [T]) -> Option<f64> {
        panic!("series_scaled called where the plain series is finite")
    }
}

/// the planted cases of the lane
fn cells<T: Lane>() -> Vec<Case> {
    cases().into_iter().filter(|c| c.lanes.contains(&T::NAME)).collect()
}

fn recorded<T: Lane>(case: &Case) -> u64 {
    DIGESTS.iter().find(|r| r.0 == case.name && r.1 == T::NAME).unwrap().2
}

/// whether the parts `got` equal `want` in value to within 2^-1070 (16 of f64's smallest steps), false for a NaN
fn underflow_matches(got: &[f64], want: &[f64]) -> bool {
    let diff: f64 = got.iter().zip(want).map(|(x, w)| x - w).sum();
    diff.abs() <= 16.0 * f64::from_bits(1)
}

/// The comparison of T3b for a coefficient with a subnormal part, on planted parts: parts equal and parts 2^-1073 apart
/// match, parts 2^-1060 apart and a NaN do not
#[test]
fn the_underflow_comparison_can_fail() {
    let want = [f64::from_bits(1 << 20), f64::from_bits(5)];
    assert!(underflow_matches(&want, &want));
    assert!(underflow_matches(&[want[0], f64::from_bits(5 + 2)], &want));
    assert!(!underflow_matches(&[want[0], f64::from_bits(5 + (1 << 14))], &want));
    assert!(!underflow_matches(&[f64::NAN, want[1]], &want));
}

/// **T3b, covariance through the new code.** The always-scaled wrapper on a planted case, built with `o`: step points and
/// widths equal the plain table's bit for bit, and every stored part equal to the plain part times `2^(q k)` with `q` the
/// step's `Table::scale`, bit for bit where every part's product is a normal f64 or zero and, where one is not (the lane's
/// renormalization then carries a rounding), equal in value to within 2^-1070. Returns the number of steps with `q` not
/// 0.
fn t3b_check<T: Lane>(case: &Case, o: &Opts) -> Result<usize, String> {
    let plain = build::<T>(case, 4, Ctl::None);
    let tab = Table::<T>::build(&Always(case.src()), case.xa, case.xb, o).map_err(|e| format!("build: {e}"))?;
    if tab.steps() != plain.steps() {
        return Err(format!("{} steps, expected {}", tab.steps(), plain.steps()));
    }
    let (mut scaled, mut underflow) = (0, 0);
    for i in 0..plain.steps() {
        let (ps, pe) = plain.bounds(i);
        let (ts, te) = tab.bounds(i);
        if ts.to_bits() != ps.to_bits() || te.to_bits() != pe.to_bits() {
            return Err(format!("step {i}: [{ts}, {te}] against [{ps}, {pe}]"));
        }
        if tab.width(i).to_bits() != plain.width(i).to_bits() {
            return Err(format!("step {i}: width {} against {}", tab.width(i), plain.width(i)));
        }
        let q = tab.scale(i);
        scaled += usize::from(q != 0);
        for f in 0..plain.functions() {
            for (k, (a, b)) in tab.series(i, f).iter().zip(plain.series(i, f)).enumerate() {
                let want: Vec<f64> = b
                    .parts()
                    .iter()
                    .map(|&x| times_pow2::<f64>(x, i64::from(q) * k as i64))
                    .collect();
                if b.parts()
                    .iter()
                    .zip(&want)
                    .any(|(&x, w)| x != 0.0 && w.abs() < f64::MIN_POSITIVE)
                {
                    if !underflow_matches(&a.parts(), &want) {
                        return Err(format!(
                            "step {i}, function {f}, c_{k}: {:?} against {want:?}",
                            a.parts()
                        ));
                    }
                    underflow += 1;
                } else if a.parts().iter().zip(&want).any(|(x, w)| x.to_bits() != w.to_bits()) {
                    let (pa, pb) = (a.parts(), b.parts());
                    return Err(format!(
                        "step {i}, function {f}, c_{k}: {pa:?} is not {pb:?} 2^({q} {k})"
                    ));
                }
            }
        }
    }
    println!(
        "T3b {} {}: {underflow} coefficients with a part below f64's normal range",
        case.name,
        T::NAME
    );
    Ok(scaled)
}

fn t3b<T: Lane>() {
    for case in cells::<T>() {
        let o = opts_for::<T>(&case, 4, Ctl::None);
        let n = t3b_check::<T>(&case, &o).unwrap_or_else(|m| panic!("{} {}: {m}", case.name, T::NAME));
        println!("T3b {} {}: {n} steps scaled", case.name, T::NAME);
    }
}

#[test]
fn t3b_always_scaled_f64() {
    t3b::<f64>();
}

#[test]
fn t3b_always_scaled_dd() {
    t3b::<DD>();
}

#[test]
fn t3b_always_scaled_qd() {
    t3b::<QD>();
}

/// **T4, opting in changes nothing where the plain series is finite.** Each planted case behind a source whose
/// `series_scaled` panics gives the recorded digest bit for bit, and `Table::scale` is 0 for every step. The input broken
/// once: the always-scaled wrapper changes the digest in every cell.
fn t4<T: Lane>() {
    for case in cells::<T>() {
        let o = opts_for::<T>(&case, 4, Ctl::None);
        let tab = Table::<T>::build(&Quiet(case.src()), case.xa, case.xb, &o).unwrap();
        assert_eq!(digest(&tab), recorded::<T>(&case), "{} {}", case.name, T::NAME);
        assert!(
            (0..tab.steps()).all(|i| tab.scale(i) == 0),
            "{} {}: a scaled step",
            case.name,
            T::NAME
        );
        let tab = Table::<T>::build(&Always(case.src()), case.xa, case.xb, &o).unwrap();
        println!(
            "T4 {} {}: always-scaled digest {:016x}",
            case.name,
            T::NAME,
            digest(&tab)
        );
        assert_ne!(
            digest(&tab),
            recorded::<T>(&case),
            "{} {}: the broken input leaves the digest",
            case.name,
            T::NAME
        );
    }
}

#[test]
fn t4_opt_in_is_quiet_f64() {
    t4::<f64>();
}

#[test]
fn t4_opt_in_is_quiet_dd() {
    t4::<DD>();
}

#[test]
fn t4_opt_in_is_quiet_qd() {
    t4::<QD>();
}

/// **T5, the first step starts past the overflow distance.** PG from 5 - 1e-12 (dd) and 5 - 1e-9 (qd), both inside the
/// distance at which the plain series overflows (5.3e-11, 7.3e-6): passes iff `Err(Stall { x })` at `Stall x` after 126
/// (dd) and 349 (qd) calls to `series`, the prototype's 125 and 348 steps and the call that stalls.
fn t5_check<T: Lane>(o: &Opts) -> Result<(), String> {
    let (xa, calls) = if T::NAME == "dd" {
        (5.0 - 1e-12, 126)
    } else {
        (5.0 - 1e-9, 349)
    };
    stall_check::<T>("T5", xa, calls, o).map(|_| ())
}

#[test]
fn t5_first_step_scaled_dd() {
    t5_check::<DD>(&lane_opts::<DD>()).unwrap();
}

#[test]
fn t5_first_step_scaled_qd() {
    t5_check::<QD>(&lane_opts::<QD>()).unwrap();
}

/// **T6, the ladder.** PG from 5 - 3e-14 in dd and qd passes iff `Err(Stall { x })` at `Stall x` after 20 calls to
/// `series` (19 steps and the stall) and the first step asked `series_scaled` for exactly the rungs 2, -15 (dd) and
/// 2, -6, -14, -22, -30 (qd).
fn t6_check<T: Lane>(o: &Opts) -> Result<(), String> {
    let xa = 5.0 - 3e-14;
    let spy = stall_check::<T>("T6", xa, 20, o)?;
    let rungs: Vec<i32> = spy.scaled.borrow().iter().filter(|r| r.0 == xa).map(|r| r.1).collect();
    println!("T6 {}: rungs of the first step {rungs:?}", T::NAME);
    let want: &[i32] = if T::NAME == "dd" {
        &[2, -15]
    } else {
        &[2, -6, -14, -22, -30]
    };
    if rungs != want {
        return Err(format!("rungs {rungs:?}, expected {want:?}"));
    }
    Ok(())
}

#[test]
fn t6_the_ladder_dd() {
    t6_check::<DD>(&lane_opts::<DD>()).unwrap();
}

#[test]
fn t6_the_ladder_qd() {
    t6_check::<QD>(&lane_opts::<QD>()).unwrap();
}

/// **T6b, a start inside the stall region.** PG from `5.0 - 1e-14` (11 ulps below the pole) in dd and qd passes iff
/// `Err(Stall { x })` with x the start, after one call to `series`: the step of 0.3 of the width is under half an ulp.
fn t6b_check<T: Lane>(o: &Opts) -> Result<(), String> {
    let xa = 5.0 - 1e-14;
    assert_eq!(
        xa,
        "4.99999999999999023003738329862244427204132080078125"
            .parse::<f64>()
            .unwrap()
    );
    let (r, spy) = pg_from::<T>(xa, 10.0, o);
    println!("T6b {}: {}, series calls {}", T::NAME, outcome(&r), spy.plain.get());
    match r {
        Err(Error::Stall { x }) if x.to_bits() == xa.to_bits() && spy.plain.get() == 1 => Ok(()),
        _ => Err(format!("{}, {} calls to series", outcome(&r), spy.plain.get())),
    }
}

#[test]
fn t6b_start_inside_the_stall_dd() {
    t6b_check::<DD>(&lane_opts::<DD>()).unwrap();
}

#[test]
fn t6b_start_inside_the_stall_qd() {
    t6b_check::<QD>(&lane_opts::<QD>()).unwrap();
}

/// two functions: the plain series has an infinity at (function 0, order 5), the scaled one at (1, 3) at every rung, or
/// only above `finite_from` where that is set
struct Dead {
    finite_from: Option<i32>,
}

impl<T: Lane> SeriesSource<T> for Dead {
    fn functions(&self) -> usize {
        2
    }
    fn series(&self, _: f64, dir: f64, nb: usize, out: &mut [T]) -> f64 {
        out.iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = T::from_f64(f64::from(i % nb == 0)));
        out[5] = T::from_f64(f64::INFINITY);
        dir * f64::INFINITY
    }
    fn series_scaled(&self, _: f64, dir: f64, nb: usize, q: i32, out: &mut [T]) -> Option<f64> {
        out.iter_mut()
            .enumerate()
            .for_each(|(i, v)| *v = T::from_f64(f64::from(i % nb == 0)));
        if !self.finite_from.is_some_and(|f| q <= f) {
            out[nb + 3] = T::from_f64(f64::INFINITY);
        }
        Some(dir * f64::INFINITY)
    }
}

/// **T7, no finite rung.** The source above on [0, 10] passes iff `Err(NotFinite { f: 1, k: 3, .. })` (the last attempt's,
/// not the plain one's), after one call to `series` and `1 + ceil((q0 + 1000) / W)` calls to `series_scaled`, `q0` = 3
/// the exponent of the path's length and `W = max(1, 512 / nb)`: 42 (f64), 60 (dd) and 127 (qd), the first at rung 3 and
/// the last at -1000. A source finite at every rung `q <= -500` returns `Ok`, so the check fails on it.
fn t7_check<T: Lane>(src: Dead, o: &Opts) -> Result<(), String> {
    let spy = Spy::new(src);
    let r = Table::<T>::build(&spy, 0.0, 10.0, o);
    let rungs: Vec<i32> = spy.scaled.borrow().iter().map(|r| r.1).collect();
    println!(
        "T7 {}: {}, series calls {}, scaled calls {}",
        T::NAME,
        outcome(&r),
        spy.plain.get(),
        rungs.len()
    );
    let want = match T::NAME {
        "f64" => 42,
        "dd" => 60,
        _ => 127,
    };
    match r {
        Err(Error::NotFinite { f: 1, k: 3, .. })
            if spy.plain.get() == 1 && rungs.len() == want && rungs[0] == 3 && rungs[want - 1] == -1000 =>
        {
            Ok(())
        }
        _ => Err(format!(
            "{}, {} calls to series, {} to series_scaled",
            outcome(&r),
            spy.plain.get(),
            rungs.len()
        )),
    }
}

fn t7<T: Lane>() {
    t7_check::<T>(Dead { finite_from: None }, &lane_opts::<T>()).unwrap();
    assert!(
        t7_check::<T>(
            Dead {
                finite_from: Some(-500)
            },
            &lane_opts::<T>()
        )
        .is_err(),
        "{}: a source finite at q <= -500 passes",
        T::NAME
    );
}

#[test]
fn t7_no_finite_rung_f64() {
    t7::<f64>();
}

#[test]
fn t7_no_finite_rung_dd() {
    t7::<DD>();
}

#[test]
fn t7_no_finite_rung_qd() {
    t7::<QD>();
}

/// PG in dd to 5 - 2e-14: its steps near the pole are scaled
fn scaled_table() -> Table<DD> {
    pg_from::<DD>(0.0, 5.0 - 2e-14, &lane_opts::<DD>()).0.unwrap()
}

/// `shifted` returns the unscaled coefficients where they are in range and panics, naming `shifted_scaled`, where the
/// step was scaled because they are not
#[test]
#[should_panic(expected = "shifted_scaled")]
fn shifted_panics_on_a_scaled_step() {
    let mut out = vec![DD::zero(); DD::NB];
    scaled_table().shifted(5.0 - 1e-12, 0, DD::NB, &mut out);
}

/// a plane over a scaled step: `TableJets` reads `Table::shifted` and panics with it (the plane stepper has no scaled
/// variable)
#[test]
#[should_panic(expected = "shifted_scaled")]
fn tablejets_panics_over_a_scaled_step() {
    let tab = scaled_table();
    let jets = TableJets::new(&tab, vec![(0, 0)]);
    let mut out = Jets::<DD>::new(&[(0, 0)], DD::NB);
    jets.jets(5.0 - 1e-12, DD::NB, &mut out);
}

/// the same two calls on a plain step of the same table return the unscaled coefficients: `TableJets` gives the same
/// parts as `shifted`, and `scaled_c1` of them (q 0) is at most `bar` = 10 tail. The coefficient error of the same jets
/// is printed: a shifted truncated series is not accurate coefficient by coefficient at the high orders, on a plain step
/// either
#[test]
fn lookups_on_a_plain_step_return() {
    let tab = scaled_table();
    let x0 = 1.0;
    let i = tab.find(x0).unwrap();
    assert_eq!(tab.scale(i), 0);
    let mut out = vec![DD::zero(); DD::NB];
    tab.shifted(x0, 0, DD::NB, &mut out);
    let jets = TableJets::new(&tab, vec![(0, 0)]);
    let mut j = Jets::<DD>::new(&[(0, 0)], DD::NB);
    jets.jets(x0, DD::NB, &mut j);
    for (k, c) in out.iter().enumerate() {
        assert_eq!(c.parts(), j.ent[0].c[k].parts(), "order {k}");
    }
    let e = scaled_c1(&out, x0, 0, tab.width(i));
    println!(
        "plain step {i}: C1 {e:.3e}, coefficient error {:.3e}",
        coefficient_error::<DD, QD>(&out, x0, 0)
    );
    assert!(e <= bar::<DD>(), "C1 {e:e}");
}

/// the options of lane `T` with the library's control `ctl`
#[cfg(feature = "mutate")]
fn broken<T: Lane>(ctl: TableControl) -> Opts {
    let mut o = lane_opts::<T>();
    o.control = ctl;
    o
}

/// Prints whether a control's run of a check fired (the check returned an error) and records it in `wrong` where that
/// differs from `declared`
#[cfg(feature = "mutate")]
fn fired(what: &str, ran: Result<(), String>, declared: bool, wrong: &mut Vec<String>) {
    match &ran {
        Ok(()) => println!("control {what}: silent"),
        Err(m) => println!("control {what}: fires ({m})"),
    }
    if ran.is_err() != declared {
        wrong.push(format!("{what}: fires {}, declared {declared}", ran.is_err()));
    }
}

/// `NoExponent` fires T1 in dd and qd (f64 never retries, so it is silent there) and T5 in dd and qd
#[cfg(feature = "mutate")]
#[test]
fn control_no_exponent() {
    let c = TableControl::NoExponent;
    let mut wrong = vec![];
    fired(
        "NoExponent T1 f64",
        t1_check::<f64>(&broken::<f64>(c)),
        false,
        &mut wrong,
    );
    fired("NoExponent T1 dd", t1_check::<DD>(&broken::<DD>(c)), true, &mut wrong);
    fired("NoExponent T1 qd", t1_check::<QD>(&broken::<QD>(c)), true, &mut wrong);
    fired("NoExponent T5 dd", t5_check::<DD>(&broken::<DD>(c)), true, &mut wrong);
    fired("NoExponent T5 qd", t5_check::<QD>(&broken::<QD>(c)), true, &mut wrong);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `ShiftNoExponent` fires T2a in dd and qd and T2b in qd; T2b in dd has the start of its one-ulp step as its only
/// point, where the shift is 0 either way
#[cfg(feature = "mutate")]
#[test]
fn control_shift_no_exponent() {
    let c = TableControl::ShiftNoExponent;
    let mut wrong = vec![];
    fired(
        "ShiftNoExponent T2a dd",
        t2a_check::<DD, QD>(&broken::<DD>(c)),
        true,
        &mut wrong,
    );
    fired(
        "ShiftNoExponent T2a qd",
        t2a_check::<QD, OD>(&broken::<QD>(c)),
        true,
        &mut wrong,
    );
    let dd = t2b_check::<DD, QD>(t2b_dd_start(), -15, &broken::<DD>(c));
    fired("ShiftNoExponent T2b dd", dd, false, &mut wrong);
    let qd = t2b_check::<QD, OD>(t2b_qd_start(), -14, &broken::<QD>(c));
    fired("ShiftNoExponent T2b qd", qd, true, &mut wrong);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `CapUnscaled` on T3b's always-scaled wrapper fires in every cell of the lane: a step of `q < 0` is capped too soon and a
/// cap-bound step of `q > 0` too late
#[cfg(feature = "mutate")]
fn cap_unscaled<T: Lane>() {
    let mut wrong = vec![];
    for case in cells::<T>() {
        let mut o = opts_for::<T>(&case, 4, Ctl::None);
        o.control = TableControl::CapUnscaled;
        let ran = t3b_check::<T>(&case, &o).map(|_| ());
        fired(
            &format!("CapUnscaled T3b {} {}", case.name, T::NAME),
            ran,
            true,
            &mut wrong,
        );
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

#[cfg(feature = "mutate")]
#[test]
fn control_cap_unscaled_f64() {
    cap_unscaled::<f64>();
}

#[cfg(feature = "mutate")]
#[test]
fn control_cap_unscaled_dd() {
    cap_unscaled::<DD>();
}

#[cfg(feature = "mutate")]
#[test]
fn control_cap_unscaled_qd() {
    cap_unscaled::<QD>();
}

/// `NoLadder` makes T6 and T6b return `NotFinite` in dd and qd
#[cfg(feature = "mutate")]
#[test]
fn control_no_ladder() {
    let c = TableControl::NoLadder;
    let mut wrong = vec![];
    fired("NoLadder T6 dd", t6_check::<DD>(&broken::<DD>(c)), true, &mut wrong);
    fired("NoLadder T6 qd", t6_check::<QD>(&broken::<QD>(c)), true, &mut wrong);
    fired("NoLadder T6b dd", t6b_check::<DD>(&broken::<DD>(c)), true, &mut wrong);
    fired("NoLadder T6b qd", t6b_check::<QD>(&broken::<QD>(c)), true, &mut wrong);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `2^1100 x`: its plain series has an infinity at order 1, and its scaled one is finite from `q` = -77 down. The
/// series is exact at order 1, so nothing but the path bounds a step
struct Steep;

impl SeriesSource<f64> for Steep {
    fn functions(&self) -> usize {
        1
    }
    fn series(&self, x0: f64, dir: f64, _: usize, out: &mut [f64]) -> f64 {
        out.fill(0.0);
        out[0] = times_pow2(x0, 1100);
        out[1] = times_pow2(1.0, 1100);
        dir * f64::INFINITY
    }
    fn series_scaled(&self, x0: f64, dir: f64, _: usize, q: i32, out: &mut [f64]) -> Option<f64> {
        out.fill(0.0);
        out[0] = times_pow2(x0, 1100);
        out[1] = times_pow2(1.0, 1100 + i64::from(q));
        Some(dir * f64::INFINITY)
    }
}

/// **T8, a cap past the scaled variable's range.** `Steep` on [0, 2^-100], nb 3, `last` 1, with `fraction` 2^-1074: the
/// cap `limit / fraction` is 2^974, and 2^1074 in the variable of the first rung (`q` = -100), which is not an `f64`.
/// The series is exact at order 1, so the rule passes at every `h` and the step is the limit. Passes iff the table is
/// `Ok` with one step from 0 to 2^-100, the same step as at `fraction` 0.3, where the scaled cap is in range.
fn t8_check(o: &Opts) -> Result<(), String> {
    let mut o = o.clone();
    o.last = 1;
    let want = (0.0, p2(-100));
    let run = |fraction: f64, o: &Opts| {
        let mut o = o.clone();
        o.fraction = fraction;
        Table::<f64>::build(&Steep, 0.0, p2(-100), &o)
    };
    let mid = run(0.3, &o).map_err(|e| format!("fraction 0.3: {e:?}"))?;
    println!(
        "T8 f64: fraction 0.3: {}, step 0 {:?}",
        outcome(&Ok(mid.clone())),
        mid.bounds(0)
    );
    if mid.steps() != 1 || mid.bounds(0) != want {
        return Err(format!("fraction 0.3 is not one step {want:?}"));
    }
    let r = run(f64::from_bits(1), &o);
    println!("T8 f64: fraction 2^-1074: {}", outcome(&r));
    match r {
        Ok(t) if t.steps() == 1 && t.bounds(0) == want => {
            println!("T8 f64: scale {}", t.scale(0));
            Ok(())
        }
        Ok(t) => Err(format!("{} steps, the first {:?}", t.steps(), t.bounds(0))),
        Err(e) => Err(format!("{e:?}")),
    }
}

#[test]
fn t8_a_cap_past_the_scaled_range() {
    t8_check(&Opts::new(3, 1e-13)).unwrap();
}

/// `M (4 x^2 - 2 x)`, `M` = `f64::MAX`: its plain series has infinities at orders 1 and 2, and at `q` = -1 the scaled
/// one is `-M t + M t^2`, finite. The shift by 0.75 (1.5 in the scaled variable) gives `M (4 * 0.5625 - 1.5)` = 0.75 `M`,
/// and its first Horner step forms `1.5 M`
struct Edge;

impl SeriesSource<f64> for Edge {
    fn functions(&self) -> usize {
        1
    }
    fn series(&self, _: f64, dir: f64, _: usize, out: &mut [f64]) -> f64 {
        out.copy_from_slice(&[0.0, f64::NEG_INFINITY, f64::INFINITY, 0.0]);
        dir * f64::INFINITY
    }
    fn series_scaled(&self, _: f64, dir: f64, _: usize, q: i32, out: &mut [f64]) -> Option<f64> {
        let q = i64::from(q);
        out.copy_from_slice(&[0.0, -times_pow2(f64::MAX, q + 1), times_pow2(f64::MAX, 2 * q + 2), 0.0]);
        Some(dir * f64::INFINITY)
    }
}

/// **T9, a shift whose products overflow where its result does not.** `Edge` on [0, 0.875] (one step, `q` = -1), nb 4:
/// `shifted_scaled` at 0.75 for one order passes iff the result is within 1e-15 of 0.75 `M` (relative), and for two
/// orders iff order 0 is that and order 1, whose value `2 M` is beyond `f64`, is infinite. `shifted` of one order is the
/// same 0.75 `M`: order 0 is not rescaled by `q`
fn t9_check(tab: &Table<f64>) -> Result<(), String> {
    if tab.steps() != 1 || tab.scale(0) != -1 {
        return Err(format!("{} steps, scale {}", tab.steps(), tab.scale(0)));
    }
    let want = 0.5 * f64::MAX + 0.25 * f64::MAX;
    let near = |v: f64| v.is_finite() && ((v - want) / want).abs() <= 1e-15;
    let mut out = [0.0; 4];
    let q = tab.shifted_scaled(0.75, 0, 1, &mut out);
    println!(
        "T9 f64: shifted_scaled one order: q {q}, out0/M {:e}",
        out[0] / f64::MAX
    );
    if q != -1 || !near(out[0]) {
        return Err(format!("one order: q {q}, out0 {:e}", out[0]));
    }
    tab.shifted_scaled(0.75, 0, 2, &mut out);
    println!(
        "T9 f64: shifted_scaled two orders: out0/M {:e}, out1 {:e}",
        out[0] / f64::MAX,
        out[1]
    );
    if !near(out[0]) || out[1] != f64::INFINITY {
        return Err(format!("two orders: out0 {:e}, out1 {:e}", out[0], out[1]));
    }
    tab.shifted(0.75, 0, 1, &mut out);
    if !near(out[0]) {
        return Err(format!("shifted: out0 {:e}", out[0]));
    }
    Ok(())
}

/// the table of `Edge`
fn edge_table() -> Table<f64> {
    let mut o = Opts::new(4, 1e-13);
    o.last = 1;
    Table::build(&Edge, 0.0, 0.875, &o).unwrap()
}

#[test]
fn t9_a_shift_whose_products_overflow() {
    t9_check(&edge_table()).unwrap();
}

/// `NoCapShift` fires T8, at `fraction` 2^-1074 and not at 0.3, and is silent in the first-step and ladder checks, whose
/// scaled caps are in range
#[cfg(feature = "mutate")]
#[test]
fn control_no_cap_shift() {
    let c = TableControl::NoCapShift;
    let mut wrong = vec![];
    let mut o = Opts::new(3, 1e-13);
    o.control = c;
    let ran = t8_check(&o);
    assert!(
        ran.as_ref().is_err_and(|m| m.starts_with("Stall")),
        "T8 under NoCapShift: {ran:?}"
    );
    fired("NoCapShift T8", ran, true, &mut wrong);
    fired("NoCapShift T1 dd", t1_check::<DD>(&broken::<DD>(c)), false, &mut wrong);
    fired("NoCapShift T1 qd", t1_check::<QD>(&broken::<QD>(c)), false, &mut wrong);
    fired("NoCapShift T5 qd", t5_check::<QD>(&broken::<QD>(c)), false, &mut wrong);
    fired("NoCapShift T6 qd", t6_check::<QD>(&broken::<QD>(c)), false, &mut wrong);
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `ShiftNoRescale` fires T9, and is silent in T2a and T2b, whose shifts are all finite
#[cfg(feature = "mutate")]
#[test]
fn control_shift_no_rescale() {
    let c = TableControl::ShiftNoRescale;
    let mut wrong = vec![];
    let mut tab = edge_table();
    tab.set_control(c);
    fired("ShiftNoRescale T9", t9_check(&tab), true, &mut wrong);
    fired(
        "ShiftNoRescale T2a dd",
        t2a_check::<DD, QD>(&broken::<DD>(c)),
        false,
        &mut wrong,
    );
    fired(
        "ShiftNoRescale T2b qd",
        t2b_check::<QD, OD>(t2b_qd_start(), -14, &broken::<QD>(c)),
        false,
        &mut wrong,
    );
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// `2^1100 t + 2^70 t^2` about every point: with `last` 1 and `tail` 0.5 the rule passes iff `2^70 h <= 2^1100`, so the
/// width is 2^1030, which is not an `f64`, and its plain series has an infinity at order 1
struct Thin;

impl SeriesSource<f64> for Thin {
    fn functions(&self) -> usize {
        1
    }
    fn series(&self, _: f64, dir: f64, _: usize, out: &mut [f64]) -> f64 {
        out.copy_from_slice(&[0.0, times_pow2(1.0, 1100), times_pow2(1.0, 70)]);
        dir * f64::INFINITY
    }
    fn series_scaled(&self, _: f64, dir: f64, _: usize, q: i32, out: &mut [f64]) -> Option<f64> {
        let q = i64::from(q);
        out.copy_from_slice(&[0.0, times_pow2(1.0, 1100 + q), times_pow2(1.0, 70 + 2 * q)]);
        Some(dir * f64::INFINITY)
    }
}

/// **T10, a width past `f64`'s range with a step inside it.** `Thin` on [0, 2^-40], nb 3, `last` 1, `tail` 0.5, with
/// `fraction` 2^-1074: the width is 2^1030 and the step `fraction` times it, 2^-44, so the path takes 16 or 17 steps.
/// Passes iff the table is `Ok`, the first step is 2^-44 to within 1e-9 (relative) and none is longer
fn t10_check(o: &Opts) -> Result<(), String> {
    let mut o = o.clone();
    o.last = 1;
    o.tail = 0.5;
    o.fraction = f64::from_bits(1);
    let r = Table::<f64>::build(&Thin, 0.0, p2(-40), &o);
    println!("T10 f64: {}", outcome(&r));
    let t = r.map_err(|e| format!("{e:?}"))?;
    let step = p2(-44);
    let len = |i: usize| t.bounds(i).1 - t.bounds(i).0;
    let first = len(0);
    let longest = (0..t.steps()).map(len).fold(0.0, f64::max);
    println!(
        "T10 f64: width 0 {}, first step / 2^-44 {:e}, longest / 2^-44 {:e}",
        t.width(0),
        first / step,
        longest / step
    );
    if !(16..=17).contains(&t.steps())
        || ((first - step) / step).abs() > 1e-9
        || longest > step * (1.0 + 1e-9)
    {
        return Err(format!("{} steps, first {first:e}, longest {longest:e}", t.steps()));
    }
    Ok(())
}

#[test]
fn t10_a_width_past_the_range() {
    t10_check(&Opts::new(3, 0.5)).unwrap();
}

/// `NoStepScale` fires T10, as one step of the whole path, and is silent in T8 and in the first-step and ladder checks,
/// whose widths are inside `f64`'s range
#[cfg(feature = "mutate")]
#[test]
fn control_no_step_scale() {
    let c = TableControl::NoStepScale;
    let mut wrong = vec![];
    let mut o = Opts::new(3, 0.5);
    o.control = c;
    let ran = t10_check(&o);
    assert!(
        ran.as_ref().is_err_and(|m| m.starts_with("1 steps")),
        "T10 under NoStepScale: {ran:?}"
    );
    fired("NoStepScale T10", ran, true, &mut wrong);
    let mut o = Opts::new(3, 1e-13);
    o.control = c;
    fired("NoStepScale T8", t8_check(&o), false, &mut wrong);
    fired("NoStepScale T1 dd", t1_check::<DD>(&broken::<DD>(c)), false, &mut wrong);
    fired("NoStepScale T1 qd", t1_check::<QD>(&broken::<QD>(c)), false, &mut wrong);
    fired("NoStepScale T5 qd", t5_check::<QD>(&broken::<QD>(c)), false, &mut wrong);
    fired("NoStepScale T6 qd", t6_check::<QD>(&broken::<QD>(c)), false, &mut wrong);
    assert!(wrong.is_empty(), "{wrong:#?}");
}
