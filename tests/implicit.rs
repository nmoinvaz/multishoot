//! Planted checks of `multishoot::implicit`: implicit second-order ODEs N(x, y, y', y'') = 0, a polynomial in y'', whose
//! solutions are known in closed form, in f64, double-double and quad-double.
//!
//! Pass criteria, written before the first run (the unit roundoff eps of the lane: f64 1.1e-16, dd 1.2e-32, qd 1.5e-64;
//! bar = 1e6 eps; Taylor order kt = `Plan::optimal_kt(tol)`: f64 22 at tol 1e-14, dd 42 at 1e-30, qd 80 at 1e-62;
//! err = max_f |computed_f - exact_f| / max_f |exact_f| over (y, y', y'')):
//!
//! - `coeffs`: Q-A's series about x0 = 0.7, scaled by l = 1 and l = 1/4, against the Taylor coefficients of exp(x^2 / 2):
//!   gated, sum_k |dc_k| <= bar sum_k |c_k| for each of y, y', y'' (the series summed at s = 1); observed and not gated
//!   (NOT MET, README): every c_k within bar, relative, `coeffs_each`.
//! - `closed_form`: nine branches, from x = 0 to 3, hmax 0.3, landing on 0.5, 1.5 and 3, in both branch modes: err <= bar
//!   at each landing, the walk ends with `Stop::End`, and `n_rel_max` <= bar.
//! - `crossings`: the sign changes of A0 equal the exact list in number and each is located within bar max(1, x):
//!   Q-B {1}, K-A {1}, K-B {1, sqrt 3}, K-C {x_C}, R-A {1}, R-B {1, sqrt 3}, R-C {x_C}, u tanh u = 1 at u = sqrt 2 x_C.
//! - `fold`: from x0 = -1 with pivot_abs 1e-4 (F1) and 1e-9 (F2), hmax 1: `Stop::Pivot`, x < 0, and the estimate of the zero
//!   x* = 0 within 1e-3 (-x) of it (the trivial estimate x_zero = x misses by the full distance).
//! - `zero_pivot`: a walk from (1, -1, 0) of N1 at x = 1 stops with `Stop::ZeroPivot` at x = 1.
//! - `planner`: `planned()` equals the planner's rule applied to the series' own coefficients, bitwise, at five steps of F1.
//! - `lanes`: the series on the lane field `Fl<DV, 1>` and the dual lane `Fl<Du, 1>` (value part) equals double-double's
//!   within 1e2 eps_dd per coefficient (Q-A and K-C from x0 = 0.7).
//!
//! Controls (feature `mutate`, plus two that need none): each must fail the check it names; the targets are declared after
//! a development run (raw README, amendment), the prediction being the name's own check. `println!` lines are the log.
use multishoot::implicit::*;
use multishoot::lane::{Du, DV};
use multishoot::multidouble::od::OD;
use multishoot::multidouble::qd::QD;
use multishoot::taylor::{step_from_norms, Plan};
use multishoot::{Fl, DD};

/// the number types of the planted checks, with the closed forms' functions
trait TestReal: Real {
    const NAME: &'static str;
    const KT: usize;
    const TOL: f64;
    /// how many f64 parts of a value the digests hash: its whole value, which is four for f64, dd and qd (hashed with
    /// four from the first version of the digests, which #190 and #214 quote) and eight for od
    const PARTS: usize;
    /// the `digests` of the lane's planted cells: [base, full], as printed on aarch64 NEON, both backends of multidouble
    /// there agreeing (README, SIMD backends); a different value on any backend or target is a failure of the engine's
    /// claim that results do not depend on it, and a deliberate change of the numerics changes these
    const DIGEST: [u64; 2];
    fn exp(self) -> Self;
    fn sqrt(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
}

impl TestReal for f64 {
    const NAME: &'static str = "f64";
    const KT: usize = 22;
    const TOL: f64 = 1e-14;
    const PARTS: usize = 4;
    const DIGEST: [u64; 2] = [0xb124d44e9758f1a1, 0x50775575530f4fa9];
    fn exp(self) -> f64 {
        f64::exp(self)
    }
    fn sqrt(self) -> f64 {
        f64::sqrt(self)
    }
    fn sin(self) -> f64 {
        f64::sin(self)
    }
    fn cos(self) -> f64 {
        f64::cos(self)
    }
}

macro_rules! test_real {
    ($t:ty, $name:expr, $kt:expr, $tol:expr, $parts:expr, $digest:expr) => {
        impl TestReal for $t {
            const NAME: &'static str = $name;
            const KT: usize = $kt;
            const TOL: f64 = $tol;
            const PARTS: usize = $parts;
            const DIGEST: [u64; 2] = $digest;
            fn exp(self) -> $t {
                <$t>::exp(self)
            }
            fn sqrt(self) -> $t {
                <$t>::sqrt(self)
            }
            fn sin(self) -> $t {
                <$t>::sin(self)
            }
            fn cos(self) -> $t {
                <$t>::cos(self)
            }
        }
    };
}
test_real!(DD, "dd", 42, 1e-30, 4, [0x75f098e8ac39031e, 0xdebfc379074bbd3b]);
test_real!(QD, "qd", 80, 1e-62, 4, [0x30db698711068c6c, 0xa0b2a98978b601c8]);
// the digests of `od_digests`' cells, not of all of them
test_real!(OD, "od", 154, 1e-126, 8, [0x10f1b89a823ad3c3, 0x1d9549c94134d037]);

fn bar<T: TestReal>() -> f64 {
    1e6 * T::EPS
}

/// N = sum_g A_g(x) y^a y'^b y''^c with integer polynomial coefficients A_g
#[derive(Clone)]
struct PolyEq {
    pat: Vec<Mono>,
    polys: Vec<Vec<i64>>,
}

impl PolyEq {
    fn new(terms: &[(Mono, &[i64])]) -> Self {
        PolyEq {
            pat: terms.iter().map(|t| t.0).collect(),
            polys: terms.iter().map(|t| t.1.to_vec()).collect(),
        }
    }
    /// N1 = y''^2 - (y + x y')^2
    fn q() -> Self {
        Self::new(&[
            ((0, 0, 2), &[1]),
            ((2, 0, 0), &[-1]),
            ((1, 1, 0), &[0, -2]),
            ((0, 2, 0), &[0, 0, -1]),
        ])
    }
    /// N3 = N1 (y'' - 2 y)
    fn k() -> Self {
        Self::new(&[
            ((0, 0, 3), &[1]),
            ((1, 0, 2), &[-2]),
            ((2, 0, 1), &[-1]),
            ((1, 1, 1), &[0, -2]),
            ((0, 2, 1), &[0, 0, -1]),
            ((3, 0, 0), &[2]),
            ((2, 1, 0), &[0, 4]),
            ((1, 2, 0), &[0, 0, 2]),
        ])
    }
    /// N4 = N1 (y''^2 - 4 y^2)
    fn r() -> Self {
        Self::new(&[
            ((0, 0, 4), &[1]),
            ((2, 0, 2), &[-5]),
            ((1, 1, 2), &[0, -2]),
            ((0, 2, 2), &[0, 0, -1]),
            ((4, 0, 0), &[4]),
            ((3, 1, 0), &[0, 8]),
            ((2, 2, 0), &[0, 0, 4]),
        ])
    }
    /// 16 y''^2 + 4 y'^2 + 225 x + 25 x^3
    fn f1() -> Self {
        Self::new(&[((0, 0, 2), &[16]), ((0, 2, 0), &[4]), ((0, 0, 0), &[0, 225, 0, 25])])
    }
    /// 3 y' + 2 y''^3
    fn f2() -> Self {
        Self::new(&[((0, 1, 0), &[3]), ((0, 0, 3), &[2])])
    }
}

impl<T: Scalar> Coefficients<T> for PolyEq {
    fn pattern(&self) -> Vec<Mono> {
        self.pat.clone()
    }
    fn jets(&self, x0: f64, _kt: usize, out: &mut Jets<T>) {
        for (g, p) in self.polys.iter().enumerate() {
            let poly: Vec<T> = p.iter().map(|&c| T::from_f64(c as f64)).collect();
            taylor_shift(&poly, x0, &mut out.ent[g].c);
            out.ent[g].n = poly.len();
        }
    }
}

/// N with `f64` coefficients, for the equations whose coefficients are beyond `PolyEq`'s integers (2^1000, 2^-1030)
struct RealEq {
    pat: Vec<Mono>,
    polys: Vec<Vec<f64>>,
}

impl RealEq {
    fn new(terms: &[(Mono, &[f64])]) -> Self {
        RealEq {
            pat: terms.iter().map(|t| t.0).collect(),
            polys: terms.iter().map(|t| t.1.to_vec()).collect(),
        }
    }
}

impl<T: Scalar> Coefficients<T> for RealEq {
    fn pattern(&self) -> Vec<Mono> {
        self.pat.clone()
    }
    fn jets(&self, x0: f64, _kt: usize, out: &mut Jets<T>) {
        for (g, p) in self.polys.iter().enumerate() {
            let poly: Vec<T> = p.iter().map(|&c| T::from_f64(c)).collect();
            taylor_shift(&poly, x0, &mut out.ent[g].c);
            out.ent[g].n = poly.len();
        }
    }
}

/// 2^e exactly, for -1074 <= e <= 1023
fn pow2(e: i32) -> f64 {
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (e + 1074))
    }
}

/// the branches of the planted equations
#[derive(Clone, Copy, Debug, PartialEq)]
enum Br {
    QA,
    QB,
    KA,
    KB,
    KC,
    RA,
    RB,
    RC,
    RD,
}

const BRANCHES: [Br; 9] = [Br::QA, Br::QB, Br::KA, Br::KB, Br::KC, Br::RA, Br::RB, Br::RC, Br::RD];

fn eq_of(b: Br) -> PolyEq {
    match b {
        Br::QA | Br::QB => PolyEq::q(),
        Br::KA | Br::KB | Br::KC => PolyEq::k(),
        _ => PolyEq::r(),
    }
}

fn sqrt2<T: TestReal>() -> T {
    T::from_f64(2.0).sqrt()
}

/// (cosh u, sinh u)
fn cosh_sinh<T: TestReal>(u: T) -> (T, T) {
    let (a, b) = (u.exp(), (-u).exp());
    ((a + b).mulf(0.5), (a - b).mulf(0.5))
}

/// (y, y', y'') of a branch at x in the lane
fn exact<T: TestReal>(b: Br, x: T) -> [T; 3] {
    let one = T::one();
    match b {
        Br::QA | Br::KA | Br::RA => {
            let e = (x * x).mulf(0.5).exp();
            [e, x * e, (one + x * x) * e]
        }
        Br::QB | Br::KB | Br::RB => {
            let e = (-(x * x).mulf(0.5)).exp();
            [e, -(x * e), (x * x - one) * e]
        }
        Br::KC | Br::RC => {
            let r = sqrt2::<T>();
            let (c, s) = cosh_sinh(r * x);
            [c, r * s, c.mulf(2.0)]
        }
        Br::RD => {
            let r = sqrt2::<T>();
            let u = r * x;
            let (c, s) = (u.cos(), u.sin());
            [c, -(r * s), -c.mulf(2.0)]
        }
    }
}

/// the root of u tanh u = 1 over sqrt 2, by Newton on u sinh u - cosh u in the lane
fn x_c<T: TestReal>() -> T {
    let mut u = T::from_f64(1.2);
    for _ in 0..14 {
        let (c, s) = cosh_sinh(u);
        u = u - (u * s - c) / (u * c);
    }
    u / sqrt2::<T>()
}

/// where the branch meets another root of N in y''
fn crossing_list<T: TestReal>(b: Br) -> Vec<T> {
    let one = T::one();
    match b {
        Br::QB | Br::KA | Br::RA => vec![one],
        Br::KB | Br::RB => vec![one, T::from_f64(3.0).sqrt()],
        Br::KC | Br::RC => vec![x_c::<T>()],
        _ => vec![],
    }
}

/// the lanes of `lanes`: `Fl<DV, 1>` and the value part of `Fl<Du, 1>`
#[derive(Clone, Copy, Debug, PartialEq)]
enum Lane {
    V,
    U,
}

/// a deliberate error of a control
#[derive(Clone, Copy, Debug, PartialEq)]
enum Ctl {
    None,
    #[cfg(feature = "mutate")]
    Lib(ImplicitControl),
    /// K-A started on K-B's root
    WrongStart,
    /// K-A with y'' replaced by K-C's root at x = 0.6
    SwitchMid,
    /// the walk compared with another branch's closed form
    WrongForm,
    /// one computed coefficient of the series replaced by a NaN
    NanCoeff,
    /// one coefficient of the series off by 10 bar of the series' size
    BadCoeff,
    /// the position of every crossing found replaced by a NaN
    NanPos,
    /// the end state of the walk replaced by a NaN
    NanState,
    /// the planned step of `planner` with its last bit flipped, before the comparison
    FlipBit,
    /// one coefficient of one lane of `lanes` off by 1e-20
    LanePerturb(Lane),
    /// one coefficient of one lane of `lanes` a NaN
    NanLane(Lane),
    /// the step number of every crossing of a walk's result one too high
    WrongStep,
    /// a planted path that ends after n accepted steps, with `Stop::StepLimit` (n = 0: its first `form` fails)
    Cut(usize),
}

/// the larger of two numbers, NaN if either is: `f64::max` returns the other number, which hides a NaN measurement
fn nanmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
}

/// max_f |a_f - b_f| / max_f |b_f|
fn rel_err<T: TestReal>(a: &[T; 3], b: &[T; 3]) -> f64 {
    let d = (0..3).map(|f| (a[f] - b[f]).to_f64().abs()).fold(0.0, nanmax);
    let n = (0..3).map(|f| b[f].to_f64().abs()).fold(0.0, nanmax);
    d / n
}

struct Case<T: TestReal> {
    out: WalkOut<T>,
    /// err at each landing (0.5, 1.5, 3)
    errs: Vec<f64>,
}

const CPS: [f64; 2] = [0.5, 1.5];

fn opts<T: TestReal>(mode: Branch, hmax: f64) -> WalkOpts {
    let mut o = WalkOpts::new(T::KT, T::TOL);
    o.plan.hmax = hmax;
    o.branch = mode;
    o
}

/// the walk of a branch from x = 0 to 3, with a control
fn run_case<T: TestReal>(br: Br, mode: Branch, ctl: Ctl) -> Case<T> {
    let eq = eq_of(br);
    let y0 = exact::<T>(br, T::zero());
    let mut w = Walker::<T, _>::new(&eq, 0.0, y0, opts::<T>(mode, 0.3));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    if ctl == Ctl::WrongStart {
        w.set_y([y0[0], y0[1], -y0[2]]);
    }
    let mut cps = Vec::new();
    let mut out = if ctl == Ctl::SwitchMid {
        let o1 = w.run(0.6, &CPS);
        cps.extend(o1.cps.iter().cloned());
        let y = o1.y;
        w.set_y([y[0], y[1], y[0].mulf(2.0)]);
        w.run(3.0, &CPS)
    } else {
        w.run(3.0, &CPS)
    };
    cps.extend(out.cps.iter().cloned());
    if ctl == Ctl::NanState {
        out.y[0] = T::from_f64(f64::NAN);
    }
    let against = if ctl == Ctl::WrongForm { Br::KB } else { br };
    let mut errs = Vec::new();
    for (x, y, _) in &cps {
        errs.push(rel_err(y, &exact::<T>(against, T::from_f64(*x))));
    }
    errs.push(rel_err(&out.y, &exact::<T>(against, T::from_f64(out.x))));
    Case { out, errs }
}

struct Check {
    pass: bool,
    detail: String,
}

fn closed_form<T: TestReal>(br: Br, mode: Branch, ctl: Ctl) -> Check {
    let c = run_case::<T>(br, mode, ctl);
    let b = bar::<T>();
    let worst = c.errs.iter().cloned().fold(0.0, nanmax);
    let pass = c.out.stop == Stop::End && c.errs.len() == 3 && worst <= b && c.out.n_rel_max <= b;
    Check {
        pass,
        detail: format!(
            "{} {:?} {:?} {:?}: stop {:?}, {} steps, err {:.2e} (bar {:.1e}), n_rel_max {:.2e}",
            T::NAME,
            br,
            mode,
            ctl,
            c.out.stop,
            c.out.steps,
            worst,
            b,
            c.out.n_rel_max
        ),
    }
}

fn crossings<T: TestReal>(br: Br, mode: Branch, ctl: Ctl) -> Check {
    let mut c = run_case::<T>(br, mode, ctl);
    if ctl == Ctl::NanPos {
        for k in c.out.crossings.iter_mut() {
            k.x = T::from_f64(f64::NAN);
        }
    }
    let list = crossing_list::<T>(br);
    let b = bar::<T>();
    let found: Vec<T> = c.out.crossings.iter().map(|k| k.x).collect();
    let mut worst = 0.0f64;
    for (a, e) in found.iter().zip(&list) {
        worst = nanmax(worst, (*a - *e).to_f64().abs() / e.to_f64().abs().max(1.0));
    }
    let pass = found.len() == list.len() && c.out.crossings.iter().all(|k| k.located) && worst <= b;
    Check {
        pass,
        detail: format!(
            "{} {:?} {:?} {:?}: {} crossings found, {} expected, worst position error {:.2e} (bar {:.1e})",
            T::NAME,
            br,
            mode,
            ctl,
            found.len(),
            list.len(),
            worst,
            b
        ),
    }
}

/// 'F1' (exponent 1/2) and 'F2' (exponent 1)
fn fold<T: TestReal>(which: u8, mode: Branch, ctl: Ctl) -> Check {
    let (eq, y0, pivot) = if which == 1 {
        (PolyEq::f1(), [T::one(), T::from_f64(-2.5), T::from_f64(3.75)], 1e-4)
    } else {
        let (a, c) = (
            T::from_f64(4.0) / T::from_f64(15.0),
            T::from_f64(-2.0) / T::from_f64(3.0),
        );
        (PolyEq::f2(), [a, c, T::one()], 1e-9)
    };
    let mut o = opts::<T>(mode, 1.0);
    o.pivot_abs = pivot;
    let mut w = Walker::<T, _>::new(&eq, -1.0, y0, o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(1.0, &[]);
    let (pass, extra) = match (&out.stop, &out.zero) {
        (Stop::Pivot, Some(z)) => {
            let e = z.x.to_f64().abs();
            (
                out.x < 0.0 && e <= 1e-3 * (-out.x),
                format!("x_last {:.3e}, |x_zero| {:.2e}, beta {:.4}", out.x, e, z.beta),
            )
        }
        _ => (false, format!("no estimate, x_last {:.3e}", out.x)),
    };
    Check {
        pass,
        detail: format!(
            "{} F{} {:?} {:?}: stop {:?}, {} steps, {}",
            T::NAME,
            which,
            mode,
            ctl,
            out.stop,
            out.steps,
            extra
        ),
    }
}

fn zero_pivot<T: TestReal>(ctl: Ctl) -> Check {
    let eq = PolyEq::q();
    let mut w = Walker::<T, _>::new(
        &eq,
        1.0,
        [T::one(), -T::one(), T::zero()],
        opts::<T>(Branch::Project, 0.3),
    );
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(2.0, &[]);
    let finite = out.y.iter().all(|v| v.to_f64().is_finite());
    Check {
        pass: out.stop == Stop::ZeroPivot && out.x == 1.0 && finite,
        detail: format!(
            "{} {:?}: stop {:?} at x = {}, state finite {}",
            T::NAME,
            ctl,
            out.stop,
            out.x,
            finite
        ),
    }
}

fn planner<T: TestReal>(ctl: Ctl) -> Check {
    let eq = PolyEq::f1();
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.h_scale = 0.5;
    let y0 = [T::one(), T::from_f64(-2.5), T::from_f64(3.75)];
    let mut w = Walker::<T, _>::new(&eq, -1.0, y0, o.clone());
    let kt = T::KT;
    let mut bad = 0;
    for _ in 0..5 {
        w.form().expect("form");
        let h = w.planned();
        let s = w.series();
        let e = |k: usize| {
            (0..3)
                .map(|f| {
                    s.c[f][k].to_f64().abs()
                        / if s.c[f][0].to_f64() != 0.0 {
                            s.c[f][0].to_f64().abs()
                        } else {
                            1.0
                        }
                })
                .fold(0.0, f64::max)
        };
        let plan = Plan {
            kt,
            tol: T::TOL,
            hmax: 1.0 / s.l,
        };
        let want = step_from_norms(e(kt - 1), e(kt), kt, &plan) * s.l * 0.5;
        let got = if ctl == Ctl::FlipBit {
            f64::from_bits(h.to_bits() ^ 1)
        } else {
            h
        };
        if got.to_bits() != want.to_bits() {
            bad += 1;
        }
        w.advance(h, 1.0).expect("advance");
    }
    Check {
        pass: bad == 0,
        detail: format!("{} F1 planner {:?}: {} of 5 steps differ in bits", T::NAME, ctl, bad),
    }
}

/// Q-A's series about x0 = 0.7 in the variable s = (x - x0) / l, and the Taylor coefficients of exp(x^2 / 2) in the same
/// variable: y, y', y'' by order
fn coeffs_data<T: TestReal>(l: f64, ctl: Ctl) -> (Series<T>, [Vec<T>; 3]) {
    let eq = PolyEq::q();
    let kt = T::KT;
    let x0 = 0.7;
    let y0 = exact::<T>(Br::QA, T::from_f64(x0));
    let mut rec = Recursion::<T>::new(&eq.pat, kt);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        rec.set_control(c);
    }
    let mut jets = Jets::<T>::new(eq.pat.len(), kt);
    eq.jets(x0, kt, &mut jets);
    let mut s = rec.form(&jets, l, y0).clone();
    // exp(x0^2/2) exp(x0 h) exp(h^2/2): a_k = e0 sum_(2i + j = k) x0^j / (j! 2^i i!)
    let n = kt + 3;
    let mut fact = vec![T::one(); n + 1];
    for k in 1..=n {
        fact[k] = fact[k - 1] * T::from_f64(k as f64);
    }
    let xt = T::from_f64(x0);
    let e0 = (xt * xt).mulf(0.5).exp();
    let a: Vec<T> = (0..=n)
        .map(|k| {
            let mut t = T::zero();
            for i in 0..=k / 2 {
                let j = k - 2 * i;
                let xj = (0..j).fold(T::one(), |r, _| r * xt);
                t = t + xj / (fact[j] * fact[i] * T::from_f64(2f64.powi(i as i32)));
            }
            e0 * t
        })
        .collect();
    let ex = [
        (0..=kt).map(|k| a[k].mulf(l.powi(k as i32))).collect::<Vec<T>>(),
        (0..=kt)
            .map(|k| (a[k + 1] * T::from_f64((k + 1) as f64)).mulf(l.powi(k as i32)))
            .collect(),
        (0..=kt)
            .map(|k| (a[k + 2] * T::from_f64(((k + 1) * (k + 2)) as f64)).mulf(l.powi(k as i32)))
            .collect(),
    ];
    if ctl == Ctl::BadCoeff {
        // an error of 10 bar of the series' size in one coefficient of y
        let size: f64 = ex[0].iter().map(|e| e.to_f64().abs()).sum();
        s.c[0][kt / 2] = s.c[0][kt / 2] + T::from_f64(10.0 * bar::<T>() * size);
    }
    (s, ex)
}

/// The gated criterion of `coeffs`: for each field, sum_k |dc_k| <= bar sum_k |c_k| (the series summed at s = 1, the step
/// the scale l is for, with its terms' signs dropped): the accuracy a step uses, which `step_sum` measures on planned
/// steps. The relative error of each c_k is `coeffs_each`'s observation.
fn coeffs<T: TestReal>(l: f64, ctl: Ctl) -> Check {
    let (s, ex) = coeffs_data::<T>(l, ctl);
    let mut worst = 0.0f64;
    for (cf, ef) in s.c.iter().zip(ex.iter()) {
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for (c, e) in cf.iter().zip(ef.iter()) {
            num += (*c - *e).to_f64().abs();
            den += c.to_f64().abs();
        }
        worst = nanmax(worst, num / (T::EPS * den));
    }
    Check {
        pass: worst <= 1e6,
        detail: format!(
            "{} Q-A l = {} {:?}: worst sum|dc_k| / (eps sum|c_k|) {:.2e} (bar 1e6)",
            T::NAME,
            l,
            ctl,
            worst
        ),
    }
}

/// An observation, not a gated check: Q-A's series against the Taylor coefficients of exp(x^2 / 2), the relative error of
/// every c_k, met when the worst is within the bar. It is NOT MET in every lane (README, the coordinator's ruling): the
/// relative error of c_k grows about threefold per order, as order k of N is a cancelling convolution.
fn coeffs_each<T: TestReal>(l: f64) -> Check {
    let (s, ex) = coeffs_data::<T>(l, Ctl::None);
    let mut worst = 0.0f64;
    for k in 0..=T::KT {
        for (cf, ef) in s.c.iter().zip(ex.iter()) {
            worst = worst.max(((cf[k] - ef[k]) / ef[k]).to_f64().abs());
        }
    }
    let b = bar::<T>();
    Check {
        pass: worst <= b,
        detail: format!(
            "{} Q-A l = {}: observation, worst relative error of c_k, k <= {}: {:.2e} (bar {:.1e})",
            T::NAME,
            l,
            T::KT,
            worst,
            b
        ),
    }
}

/// a planted path: a branch of N1, N3 or N4 from x = 0, or the fold F1 or F2 from x = -1
#[derive(Clone, Copy, Debug, PartialEq)]
enum Pth {
    B(Br),
    F1,
    F2,
}

/// the Taylor coefficients about x0 of the closed form's y in the variable s = (x - x0) / l, A_j = a_j l^j, j = 0..=n,
/// without forming a_j (which overflows near a fold) when the path is a fold
fn exact_a<T: TestReal>(p: Pth, x0: f64, l: f64, n: usize) -> Vec<T> {
    let x = T::from_f64(x0);
    let mut fact = vec![T::one(); n + 1];
    for k in 1..=n {
        fact[k] = fact[k - 1] * T::from_f64(k as f64);
    }
    let lp = |k: usize| (0..k).fold(1.0f64, |r, _| r * l);
    match p {
        Pth::B(br @ (Br::QA | Br::KA | Br::RA | Br::QB | Br::KB | Br::RB)) => {
            let neg = matches!(br, Br::QB | Br::KB | Br::RB);
            let sg = if neg { -1.0 } else { 1.0 };
            let e0 = (x * x).mulf(0.5 * sg).exp();
            // exp(sg x0^2 / 2) exp(sg x0 h) exp(sg h^2 / 2)
            (0..=n)
                .map(|k| {
                    let mut t = T::zero();
                    for i in 0..=k / 2 {
                        let j = k - 2 * i;
                        let xj = (0..j).fold(T::one(), |r, _| r * x.mulf(sg));
                        let term = xj / (fact[j] * fact[i] * T::from_f64(2f64.powi(i as i32)));
                        t = t + if (sg < 0.0) && i % 2 == 1 { -term } else { term };
                    }
                    (e0 * t).mulf(lp(k))
                })
                .collect()
        }
        Pth::B(Br::KC | Br::RC) => {
            let r = sqrt2::<T>();
            let (c0, s0) = cosh_sinh(r * x);
            (0..=n)
                .map(|k| {
                    let rk = (0..k).fold(T::one(), |q, _| q * r);
                    (if k % 2 == 0 { c0 } else { s0 } * rk / fact[k]).mulf(lp(k))
                })
                .collect()
        }
        Pth::B(Br::RD) => {
            let r = sqrt2::<T>();
            let u = r * x;
            let (c0, s0) = (u.cos(), u.sin());
            (0..=n)
                .map(|k| {
                    let rk = (0..k).fold(T::one(), |q, _| q * r);
                    let base = if k % 2 == 0 { c0 } else { -s0 };
                    let sgn = if (k / 2) % 2 == 1 { -1.0 } else { 1.0 };
                    (base * rk / fact[k]).mulf(sgn * lp(k))
                })
                .collect()
        }
        Pth::F1 | Pth::F2 => {
            // c (u0 - h)^(5/2), u0 = -x0: c u0^(5/2) b_k (-l / u0)^k, b_k = C(5/2, k)
            let u0 = -x;
            let q = T::from_f64(-l) / u0;
            let c = if p == Pth::F2 {
                T::from_f64(4.0) / T::from_f64(15.0)
            } else {
                T::one()
            };
            let lead = c * u0 * u0 * u0.sqrt();
            let mut b = T::one();
            let mut qk = T::one();
            (0..=n)
                .map(|k| {
                    if k > 0 {
                        b = b * (T::from_f64(2.5 - (k - 1) as f64) / T::from_f64(k as f64));
                        qk = qk * q;
                    }
                    lead * b * qk
                })
                .collect()
        }
    }
}

/// the Taylor series of (y, y', y'') in s from A_j = a_j l^j: y_k = A_k, y'_k = (k + 1) A_(k+1) / l, y''_k = (k + 1) (k + 2) A_(k+2) / l^2
fn exact_series<T: TestReal>(p: Pth, x0: f64, l: f64, kt: usize) -> [Vec<T>; 3] {
    let a = exact_a::<T>(p, x0, l, kt + 2);
    let il = 1.0 / l;
    [
        (0..=kt).map(|k| a[k]).collect(),
        (0..=kt).map(|k| a[k + 1].mulf((k + 1) as f64).mulf(il)).collect(),
        (0..=kt)
            .map(|k| a[k + 2].mulf(((k + 1) * (k + 2)) as f64).mulf(il).mulf(il))
            .collect(),
    ]
}

/// The accepted steps of a planted path, (x_i, l_i, planned h_i) at each step start, the equation, and the stop that ended
/// the path: `Stop::End` for a branch, the `Stop::Pivot` of a fold
fn path_steps<T: TestReal>(p: Pth, ctl: Ctl) -> (Vec<(f64, f64, f64)>, PolyEq, Stop) {
    let (eq, x0, y0, x1, o) = match p {
        Pth::B(br) => (
            eq_of(br),
            0.0,
            exact::<T>(br, T::zero()),
            3.0,
            opts::<T>(Branch::Project, 0.3),
        ),
        Pth::F1 => {
            let mut o = opts::<T>(Branch::Project, 1.0);
            o.pivot_abs = 1e-4;
            (
                PolyEq::f1(),
                -1.0,
                [T::one(), T::from_f64(-2.5), T::from_f64(3.75)],
                1.0,
                o,
            )
        }
        Pth::F2 => {
            let mut o = opts::<T>(Branch::Project, 1.0);
            o.pivot_abs = 1e-9;
            let (a, c) = (
                T::from_f64(4.0) / T::from_f64(15.0),
                T::from_f64(-2.0) / T::from_f64(3.0),
            );
            (PolyEq::f2(), -1.0, [a, c, T::one()], 1.0, o)
        }
    };
    let mut w = Walker::<T, _>::new(&eq, x0, y0, o);
    let mut pts = Vec::new();
    let mut stop = Stop::End;
    while (x1 - w.x()) > 0.0 {
        if ctl == Ctl::Cut(pts.len()) {
            stop = Stop::StepLimit;
            break;
        }
        if let Err(s) = w.form() {
            stop = s;
            break;
        }
        let h = w.planned();
        let at = (w.x(), w.series().l, h);
        if let Err(s) = w.advance(h, x1) {
            stop = s;
            break;
        }
        pts.push(at);
    }
    (pts, eq, stop)
}

/// The recursion's series against the closed form's at the planned step of each step of a path, started from the exact
/// state at the step's start: sum_k |dc_k| h^k <= 1e6 eps sum_k |c_k| h^k for each field (README, amendment A1). The
/// path must have ended where it is planned to (a branch with `Stop::End`, a fold with `Stop::Pivot`) after at least one
/// accepted step: a path that stopped early has been measured on a prefix, or on nothing.
fn step_sum<T: TestReal>(p: Pth, ctl: Ctl) -> Check {
    step_sum_run::<T>(p, ctl, false).0
}

/// `step_sum` and what it measured, for the digests: the stop and the step count, then for each planned step its x, l, the
/// planned step h and every coefficient of the series (all parts), and last `worst`. `flip_h` is a control of the digests:
/// it flips the last bit of the first step's h in what is returned, and nowhere in what is measured.
fn step_sum_run<T: TestReal>(p: Pth, ctl: Ctl, flip_h: bool) -> (Check, Vec<f64>) {
    let (pts, eq, stop) = path_steps::<T>(p, ctl);
    let mut data = vec![stop as u8 as f64, pts.len() as f64];
    let want = if matches!(p, Pth::B(_)) { Stop::End } else { Stop::Pivot };
    let kt = T::KT;
    let mut rec = Recursion::<T>::new(&eq.pat, kt);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        rec.set_control(c);
    }
    let mut jets = Jets::<T>::new(eq.pat.len(), kt);
    let mut worst = 0.0f64;
    for &(x, l, h) in &pts {
        let ex = exact_series::<T>(p, x, l, kt);
        let y0 = [ex[0][0], ex[1][0], ex[2][0]];
        eq.jets(x, kt, &mut jets);
        let mut s = rec.form(&jets, l, y0).clone();
        if ctl == Ctl::NanCoeff {
            s.c[1][kt / 2] = T::from_f64(f64::NAN);
        }
        let sh = h / l;
        let h_hashed = if flip_h && data.len() == 2 {
            f64::from_bits(h.to_bits() ^ 1)
        } else {
            h
        };
        data.extend([x, l, h_hashed]);
        for c in s.c.iter().flatten() {
            data.extend(parts(*c));
        }
        for (cf, ef) in s.c.iter().zip(ex.iter()) {
            let (mut num, mut den, mut sk) = (0.0f64, 0.0f64, 1.0f64);
            for (c, e) in cf.iter().zip(ef.iter()).take(kt + 1) {
                num += (*c - *e).to_f64().abs() * sk;
                den += c.to_f64().abs() * sk;
                sk *= sh;
            }
            worst = nanmax(worst, num / (T::EPS * den));
        }
    }
    data.push(worst);
    let check = Check {
        pass: stop == want && !pts.is_empty() && worst <= 1e6,
        detail: format!(
            "{} {:?} {:?}: stop {:?} (wanted {:?}), {} steps, worst sum|dc_k| h^k / (eps sum|c_k| h^k) {:.2e} (bar 1e6)",
            T::NAME,
            p,
            ctl,
            stop,
            want,
            pts.len(),
            worst
        ),
    };
    (check, data)
}

fn show(c: &Check) {
    println!("[{}] {}", if c.pass { "PASS" } else { "FAIL" }, c.detail);
}

fn all_modes() -> [Branch; 2] {
    [Branch::Project, Branch::Conserve]
}

/// every cell is run and printed; the test fails if any is not met
fn finish(bad: Vec<String>) {
    assert!(bad.is_empty(), "{} cells not met:\n{}", bad.len(), bad.join("\n"));
}

/// the cells that are NOT MET by the criteria as written and are recorded, not gated (README, rulings of the coordinator):
/// `Conserve` on a branch that meets a double root with its mirror or with another root (K-B, R-B, R-D), where N = eps
/// splits the double root and the walk follows an avoided crossing; `Project` crosses
fn recorded(br: Br, mode: Branch) -> bool {
    mode == Branch::Conserve && matches!(br, Br::KB | Br::RB | Br::RD)
}

/// a cell that is gated must be met; a recorded one is printed and may be either
fn tally(bad: &mut Vec<String>, c: Check, recorded: bool) {
    if recorded {
        println!(
            "[{}] (recorded, not gated) {}",
            if c.pass { "met" } else { "NOT MET" },
            c.detail
        );
    } else {
        show(&c);
        if !c.pass {
            bad.push(c.detail);
        }
    }
}

fn closed_form_lane<T: TestReal>() {
    let mut bad = Vec::new();
    for br in BRANCHES {
        for mode in all_modes() {
            tally(&mut bad, closed_form::<T>(br, mode, Ctl::None), recorded(br, mode));
        }
    }
    finish(bad);
}

fn crossings_lane<T: TestReal>() {
    let mut bad = Vec::new();
    for br in [Br::QB, Br::KA, Br::KB, Br::KC, Br::RA, Br::RB, Br::RC] {
        for mode in all_modes() {
            tally(&mut bad, crossings::<T>(br, mode, Ctl::None), recorded(br, mode));
        }
    }
    finish(bad);
}

fn fold_lane<T: TestReal>() {
    let mut bad = Vec::new();
    for which in [1, 2] {
        for mode in all_modes() {
            // N drifts by about eps (sum |terms|) per step and moves the fold of N = const by that over dN/dx
            let rec = T::NAME == "f64" && which == 1 && mode == Branch::Conserve;
            tally(&mut bad, fold::<T>(which, mode, Ctl::None), rec);
        }
    }
    finish(bad);
}

fn misc_lane<T: TestReal>() {
    let mut bad = Vec::new();
    for l in [1.0, 0.25] {
        tally(&mut bad, coeffs::<T>(l, Ctl::None), false);
        // as worded (the relative error of every c_k) it is NOT MET in every lane: recorded, not gated
        tally(&mut bad, coeffs_each::<T>(l), true);
    }
    tally(&mut bad, zero_pivot::<T>(Ctl::None), false);
    tally(&mut bad, planner::<T>(Ctl::None), false);
    for br in BRANCHES {
        tally(&mut bad, step_sum::<T>(Pth::B(br), Ctl::None), false);
    }
    tally(&mut bad, step_sum::<T>(Pth::F1, Ctl::None), false);
    tally(&mut bad, step_sum::<T>(Pth::F2, Ctl::None), false);
    finish(bad);
}

/// Pass: `closed_form` on every branch, both modes (f64)
#[test]
fn closed_form_f64() {
    closed_form_lane::<f64>();
}

#[test]
fn closed_form_dd() {
    closed_form_lane::<DD>();
}

#[test]
fn closed_form_qd() {
    closed_form_lane::<QD>();
}

#[test]
fn crossings_f64() {
    crossings_lane::<f64>();
}

#[test]
fn crossings_dd() {
    crossings_lane::<DD>();
}

#[test]
fn crossings_qd() {
    crossings_lane::<QD>();
}

#[test]
fn fold_f64() {
    fold_lane::<f64>();
}

#[test]
fn fold_dd() {
    fold_lane::<DD>();
}

#[test]
fn fold_qd() {
    fold_lane::<QD>();
}

/// Pass, octo-double smoke (bar 1e6 eps = 2.3e-122, order 154 at tol 1e-126): K-A on both modes, K-B on `Project` with its
/// two crossings, the step sum of K-A, and F1 with its estimate
#[test]
fn octo_double() {
    let mut bad = Vec::new();
    for mode in all_modes() {
        tally(&mut bad, closed_form::<OD>(Br::KA, mode, Ctl::None), false);
    }
    tally(&mut bad, closed_form::<OD>(Br::KB, Branch::Project, Ctl::None), false);
    tally(&mut bad, crossings::<OD>(Br::KB, Branch::Project, Ctl::None), false);
    tally(&mut bad, step_sum::<OD>(Pth::B(Br::KA), Ctl::None), false);
    tally(&mut bad, fold::<OD>(1, Branch::Project, Ctl::None), false);
    finish(bad);
}

#[test]
fn misc_f64() {
    misc_lane::<f64>();
}

#[test]
fn misc_dd() {
    misc_lane::<DD>();
}

#[test]
fn misc_qd() {
    misc_lane::<QD>();
}

fn coeff_vec<T: Scalar>(eq: &PolyEq, x0: f64, y0: [T; 3], kt: usize, l: f64) -> [Vec<T>; 3] {
    let mut rec = Recursion::<T>::new(&eq.pat, kt);
    let mut jets = Jets::<T>::new(eq.pat.len(), kt);
    Coefficients::<T>::jets(eq, x0, kt, &mut jets);
    rec.form(&jets, l, y0).c.clone()
}

/// Pass: the recursion on `Fl<DV, 1>` and on the dual lane `Fl<Du, 1>` (value part) gives double-double's coefficients to
/// 1e2 eps_dd, for Q-A and K-C from x0 = 0.7. Every coefficient must be within it: a NaN is not.
fn lanes_check(br: Br, ctl: Ctl) -> Check {
    let kt = <DD as TestReal>::KT;
    let x0 = 0.7;
    let tol = 1e2 * <DD as Real>::EPS;
    let eq = eq_of(br);
    let y = exact::<DD>(br, DD::from_f64(x0));
    let c0 = coeff_vec::<DD>(&eq, x0, y, kt, 0.25);
    let yv = [
        Fl::<DV, 1>::splat(y[0]),
        Fl::<DV, 1>::splat(y[1]),
        Fl::<DV, 1>::splat(y[2]),
    ];
    let yu = [
        Fl::<Du, 1>::splat(y[0]),
        Fl::<Du, 1>::splat(y[1]),
        Fl::<Du, 1>::splat(y[2]),
    ];
    let mut cv = coeff_vec::<Fl<DV, 1>>(&eq, x0, yv, kt, 0.25);
    let mut cu = coeff_vec::<Fl<Du, 1>>(&eq, x0, yu, kt, 0.25);
    match ctl {
        // an error far above the tolerance in one coefficient of one lane
        Ctl::LanePerturb(Lane::V) => cv[0][kt / 2] = cv[0][kt / 2] + Fl::<DV, 1>::splat(DD::from_f64(1e-20)),
        Ctl::LanePerturb(Lane::U) => cu[0][kt / 2] = cu[0][kt / 2] + Fl::<Du, 1>::splat(DD::from_f64(1e-20)),
        Ctl::NanLane(Lane::V) => cv[1][kt / 2] = cv[1][kt / 2] + Fl::<DV, 1>::splat(DD::from_f64(f64::NAN)),
        Ctl::NanLane(Lane::U) => cu[2][kt / 2] = cu[2][kt / 2] + Fl::<Du, 1>::splat(DD::from_f64(f64::NAN)),
        _ => {}
    }
    let (mut wv, mut wu) = (0.0f64, 0.0f64);
    for f in 0..3 {
        for k in 0..=kt {
            let r = c0[f][k];
            let sc = r.to_f64().abs().max(1e-300);
            wv = nanmax(wv, ((cv[f][k].get(0) - r).to_f64()).abs() / sc);
            wu = nanmax(wu, ((cu[f][k].val().get(0) - r).to_f64()).abs() / sc);
        }
    }
    Check {
        pass: wv <= tol && wu <= tol,
        detail: format!(
            "lanes {:?} {:?}: Fl<DV,1> {:.2e}, Fl<Du,1> value {:.2e} (bar {:.1e})",
            br, ctl, wv, wu, tol
        ),
    }
}

#[test]
fn lanes() {
    let mut bad = Vec::new();
    for br in [Br::QA, Br::KC] {
        tally(&mut bad, lanes_check(br, Ctl::None), false);
    }
    finish(bad);
}

/// A coefficient of one lane off by 1e-20, or a NaN, fails the lane check, for each lane alone: a check that stopped
/// looking at one lane would pass its control
#[test]
fn lanes_controls() {
    for br in [Br::QA, Br::KC] {
        for lane in [Lane::V, Lane::U] {
            for ctl in [Ctl::LanePerturb(lane), Ctl::NanLane(lane)] {
                let c = lanes_check(br, ctl);
                show(&c);
                assert!(!c.pass, "control {ctl:?} did not fire: {}", c.detail);
            }
        }
    }
}

/// the `n` leading parts of a lane value: each is the leading f64 of what the ones before leave
fn parts_n<T: TestReal>(v: T, n: usize) -> Vec<f64> {
    let mut r = v;
    (0..n)
        .map(|_| {
            let o = r.to_f64();
            // not `from_f64`: the measurement must not go through the method that the control of
            // `digest_sees_a_perturbed_shared_method` perturbs
            r = r - T::from_dd(DD::from_f64(o));
            o
        })
        .collect()
}

/// all the parts of a lane value that the digests hash
fn parts<T: TestReal>(v: T) -> Vec<f64> {
    parts_n(v, T::PARTS)
}

/// FNV-1a over the bits of f64s
struct Fnv(u64);

impl Fnv {
    fn new() -> Self {
        Fnv(0xcbf29ce484222325)
    }
    fn put(&mut self, x: f64) {
        for b in x.to_bits().to_le_bytes() {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x100000001b3);
        }
    }
    fn put_all(&mut self, xs: &[f64]) {
        xs.iter().for_each(|&x| self.put(x));
    }
}

/// What a control of `digests` changes in the result before it is hashed
#[derive(Clone, Copy, Debug, PartialEq)]
enum Poke {
    None,
    /// the last bit of the first checkpoint's y: `full` must change, and `base` does not
    Checkpoint,
    /// the first cell's end y[0] times (1 + 2^-300), a change below its fourth part: `base` and `full` must change
    EndLower,
    /// the last bit of the last part of the first coefficient of the first step-sum series: `full` must change, and
    /// `base` does not
    SumLast,
    /// the last bit of the first step-sum step's planned length h, as hashed: `full` must change, and `base` does not
    SumStep,
}

/// The digests of the planted results of some cells, folds and step-sum paths, two of them, to compare across the SIMD
/// backends bit for bit:
/// - `base` hashes the end state, the crossings' positions and the step count of each cell, and the end, step count and
///   zero estimate of each fold, all parts of a value (`TestReal::PARTS`): the first version of this check, whose values
///   #190 and #214 quote for f64, dd and qd;
/// - `full` hashes those too, and what `base` leaves out: the state and step count at every checkpoint, each stop, each
///   crossing's step and whether it was located, `n_rel_max` and `n_rel_pre_max`, a fold's `beta` and stop, and for each
///   path of `sums` what `step_sum_run` measured, every coefficient of every planned step's series included.
///
/// `poke` is a control: it changes one thing in the result.
fn digests<T: TestReal>(cells: &[(Br, Branch)], folds: &[u8], sums: &[Pth], poke: Poke) -> (u64, u64) {
    let (mut base, mut full) = (Fnv::new(), Fnv::new());
    for (ci, &(br, mode)) in cells.iter().enumerate() {
        let c = run_case::<T>(br, mode, Ctl::None);
        let mut y = c.out.y;
        if poke == Poke::EndLower && ci == 0 {
            y[0] = y[0] + y[0].mulf(2f64.powi(-300));
        }
        for h in [&mut base, &mut full] {
            for v in y {
                h.put_all(&parts(v));
            }
            for k in &c.out.crossings {
                h.put_all(&parts(k.x));
            }
            h.put(c.out.steps as f64);
        }
        full.put(c.out.stop as u8 as f64);
        full.put_all(&[c.out.n_rel_max, c.out.n_rel_pre_max]);
        for k in &c.out.crossings {
            full.put_all(&[k.step as f64, k.located as u8 as f64]);
        }
        for (i, (x, y, n)) in c.out.cps.iter().enumerate() {
            full.put(*x);
            for (f, v) in y.iter().enumerate() {
                let mut p = parts(*v);
                if poke == Poke::Checkpoint && i == 0 && f == 0 {
                    p[0] = f64::from_bits(p[0].to_bits() ^ 1);
                }
                full.put_all(&p);
            }
            full.put(*n as f64);
        }
    }
    for &which in folds {
        let (eq, y0, pivot) = if which == 1 {
            (PolyEq::f1(), [T::one(), T::from_f64(-2.5), T::from_f64(3.75)], 1e-4)
        } else {
            let (a, c) = (
                T::from_f64(4.0) / T::from_f64(15.0),
                T::from_f64(-2.0) / T::from_f64(3.0),
            );
            (PolyEq::f2(), [a, c, T::one()], 1e-9)
        };
        let mut o = opts::<T>(Branch::Project, 1.0);
        o.pivot_abs = pivot;
        let out = Walker::<T, _>::new(&eq, -1.0, y0, o).run(1.0, &[]);
        for h in [&mut base, &mut full] {
            h.put(out.x);
            h.put(out.steps as f64);
            if let Some(z) = &out.zero {
                h.put_all(&parts(z.x));
            }
        }
        full.put(out.stop as u8 as f64);
        if let Some(z) = &out.zero {
            full.put(z.beta);
        }
    }
    for &p in sums {
        let (_, mut data) = step_sum_run::<T>(p, Ctl::None, poke == Poke::SumStep);
        if poke == Poke::SumLast {
            // data: stop, steps, then x, l, h and the parts of c[0][0] of the first step
            let at = 4 + T::PARTS;
            data[at] = f64::from_bits(data[at].to_bits() ^ 1);
        }
        full.put_all(&data);
    }
    (base.0, full.0)
}

/// every cell of the planted walks, and both folds
fn all_cells() -> Vec<(Br, Branch)> {
    BRANCHES
        .iter()
        .flat_map(|&br| all_modes().into_iter().map(move |m| (br, m)))
        .collect()
}

/// Pass: the two digests of a lane (`digest NAME base`, `digest-full NAME full`) equal `TestReal::DIGEST`, on every backend
/// and target the suite runs on (the CI's SSE2, portable, AVX2 with `-C target-feature=+avx2,+fma`, NEON and MSVC jobs)
fn digest_lane<T: TestReal>() {
    let (base, full) = digests::<T>(&all_cells(), &[1, 2], &[], Poke::None);
    println!("digest {} {:016x}", T::NAME, base);
    println!("digest-full {} {:016x}", T::NAME, full);
    check_digests::<T>(base, full);
}

fn check_digests<T: TestReal>(base: u64, full: u64) {
    assert!(
        [base, full] == T::DIGEST,
        "{}: digests {base:016x} {full:016x}, pinned {:016x} {:016x}",
        T::NAME,
        T::DIGEST[0],
        T::DIGEST[1]
    );
}

#[test]
fn digest_f64() {
    digest_lane::<f64>();
}

#[test]
fn digest_dd() {
    digest_lane::<DD>();
}

#[test]
fn digest_qd() {
    digest_lane::<QD>();
}

/// the octo-double results of `octo_double`: the cells K-A on both modes and K-B on `Project`, the fold F1 and the step
/// sum of K-A
fn od_digests(poke: Poke) -> (u64, u64) {
    let cells = [
        (Br::KA, Branch::Project),
        (Br::KA, Branch::Conserve),
        (Br::KB, Branch::Project),
    ];
    digests::<OD>(&cells, &[1], &[Pth::B(Br::KA)], poke)
}

/// Pass: the two digests of the octo-double results, all eight parts of each value, equal `TestReal::DIGEST`
#[test]
fn digest_od() {
    let (base, full) = od_digests(Poke::None);
    println!("digest {} {:016x}", <OD as TestReal>::NAME, base);
    println!("digest-full {} {:016x}", <OD as TestReal>::NAME, full);
    check_digests::<OD>(base, full);
}

/// Control of the pinned digests: the flipped checkpoint bit makes the comparison with the pinned `full` fail, and the
/// pinned `base` still matches
#[test]
fn digest_pinned_fails_on_a_flip() {
    let (base, full) = digests::<DD>(&all_cells(), &[1, 2], &[], Poke::Checkpoint);
    assert_eq!(base, <DD as TestReal>::DIGEST[0]);
    assert_ne!(
        full,
        <DD as TestReal>::DIGEST[1],
        "the pinned digest does not see one flipped bit"
    );
}

/// Control of the shared number trait (feature `mutate`): multidouble's `real::Real::from_f64` one unit of f64 up, which
/// every walk reaches through `Scalar::from_f64` (the digests' own decomposition of a value does not), moves both pinned
/// digests of f64 and dd
#[cfg(feature = "mutate")]
#[test]
fn digest_sees_a_perturbed_shared_method() {
    use multishoot::multidouble::real::mutate;
    mutate::set(mutate::FROM_F64);
    let f = std::panic::catch_unwind(|| digests::<f64>(&all_cells(), &[1, 2], &[], Poke::None));
    let d = std::panic::catch_unwind(|| digests::<DD>(&all_cells(), &[1, 2], &[], Poke::None));
    mutate::set(0);
    let (f, d) = (f.expect("f64 walk panicked"), d.expect("dd walk panicked"));
    println!(
        "from_f64 up: f64 {:016x} {:016x}, dd {:016x} {:016x}",
        f.0, f.1, d.0, d.1
    );
    assert!(
        [f.0, f.1] != <f64 as TestReal>::DIGEST,
        "the pinned f64 digests do not see from_f64"
    );
    assert!(
        [d.0, d.1] != <DD as TestReal>::DIGEST,
        "the pinned dd digests do not see from_f64"
    );
    assert!(f.0 != <f64 as TestReal>::DIGEST[0] && d.0 != <DD as TestReal>::DIGEST[0]);
}

/// Control of the digests: one flipped bit of one checkpoint's state changes `full` and not `base`, which cannot see a
/// checkpoint; it is the case `full` was added for
#[test]
fn digest_sees_a_checkpoint() {
    let cells = [(Br::KA, Branch::Project)];
    let (b0, f0) = digests::<DD>(&cells, &[], &[], Poke::None);
    let (b1, f1) = digests::<DD>(&cells, &[], &[], Poke::Checkpoint);
    println!("flipped bit of a checkpoint: base {b0:016x} -> {b1:016x}, full {f0:016x} -> {f1:016x}");
    assert_eq!(b0, b1, "base hashes a checkpoint");
    assert_ne!(f0, f1, "full does not see a checkpoint");
}

/// Control of `parts` for an octo-double: a value changed below its fourth part has the same first four parts and
/// different eight (`TestReal::PARTS`), and the eight are the whole value (the ninth is 0, the eighth is not)
#[test]
fn parts_see_a_lower_part() {
    let v = OD::one() / OD::from_f64(3.0);
    let w = v + v.mulf(2f64.powi(-300));
    assert_eq!(parts_n(v, 4), parts_n(w, 4), "the change reaches the first four parts");
    assert_ne!(
        parts(v),
        parts(w),
        "the parts hashed do not see a change below the fourth"
    );
    let all = parts_n(w, 9);
    assert!(all[7] != 0.0 && all[8] == 0.0, "an od is not its eight parts: {all:?}");
}

/// Control of the octo-double digests, from one run to the next: a change below the fourth part of an end state changes
/// `base` and `full`, and one bit of a step-sum series' coefficient or of a planned step's length changes `full` and not
/// `base`
#[test]
fn digest_od_sees_the_lower_parts() {
    let (b0, f0) = od_digests(Poke::None);
    let (b1, f1) = od_digests(Poke::EndLower);
    let (b2, f2) = od_digests(Poke::SumLast);
    let (b3, f3) = od_digests(Poke::SumStep);
    println!("lower part of an end state: base {b0:016x} -> {b1:016x}, full {f0:016x} -> {f1:016x}");
    println!("last part of a step-sum coefficient: base {b0:016x} -> {b2:016x}, full {f0:016x} -> {f2:016x}");
    println!("last bit of a step-sum step length: base {b0:016x} -> {b3:016x}, full {f0:016x} -> {f3:016x}");
    assert_ne!(b0, b1, "base does not see a lower part of an end state");
    assert_ne!(f0, f1, "full does not see a lower part of an end state");
    assert_eq!(b0, b2, "base hashes a step sum");
    assert_ne!(f0, f2, "full does not see a step sum");
    assert_eq!(b0, b3, "base hashes a step length");
    assert_ne!(f0, f3, "full does not see a planned step length");
}

/// Pass (review of `Recursion::form`, `l^j` in `f64`): N = y'' - 2^1000 x^2 about x0 = 0 with l = 2^-600 has
/// `y''_2 = 2^1000 l^2 = 2^-200` within the bar of f64, though `l^2 = 2^-1200` is not an `f64`
fn underflow(ctl: Ctl) -> Check {
    let eq = RealEq::new(&[((0, 0, 1), &[1.0]), ((0, 0, 0), &[0.0, 0.0, -pow2(1000)])]);
    let kt = 4;
    let mut rec = Recursion::<f64>::new(&eq.pat, kt);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        rec.set_control(c);
    }
    let mut jets = Jets::<f64>::new(eq.pat.len(), kt);
    Coefficients::<f64>::jets(&eq, 0.0, kt, &mut jets);
    let got = rec.form(&jets, pow2(-600), [0.0; 3]).c[2][2];
    let want = pow2(-200);
    let err = ((got - want) / want).abs();
    Check {
        pass: err <= bar::<f64>(),
        detail: format!("f64 {ctl:?}: y''_2 = {got:e} for 2^-200 = {want:e}, relative error {err:.2e}"),
    }
}

/// y'' = 1
fn unit_eq() -> PolyEq {
    PolyEq::new(&[((0, 0, 1), &[1]), ((0, 0, 0), &[-1])])
}

/// N = y''^2 - x^2, whose branch y'' = x meets its mirror y'' = -x at x = 0 (a double root of N in y'' there)
fn mirror_eq() -> PolyEq {
    PolyEq::new(&[((0, 0, 2), &[1]), ((0, 0, 0), &[0, 0, -1])])
}

/// the state of its branch y'' = x at x: y = x^3 / 6, y' = x^2 / 2
fn mirror_state<T: TestReal>(x: f64) -> [T; 3] {
    let x = T::from_f64(x);
    [x * x * x / T::from_f64(6.0), (x * x).mulf(0.5), x]
}

/// whether two states are equal in every part
fn same<T: TestReal>(a: &[T; 3], b: &[T; 3]) -> bool {
    (0..3).all(|f| parts(a[f]) == parts(b[f]))
}

/// Pass (review of `Walker::advance`): a step uses the series of the `form` for its state and no other. For y'' = 1 from
/// [0, 0, 1] at x = 0: `form`, `advance` to 1, and `advance` again without a `form` is `Stop::NotFormed` and leaves
/// the walk where it was (a stale series would sum the series about 0 from 1 to 2 and give [1/2, 1, 1], not the state at
/// 2); with a `form` before each `advance` the walk reaches [2, 2, 1] within the bar. `advance` after `set_y`, and after
/// a `form` that stopped at a pivot, is `NotFormed` as well.
fn stale<T: TestReal>(ctl: Ctl) -> Check {
    let eq = unit_eq();
    let mut w = Walker::<T, _>::new(
        &eq,
        0.0,
        [T::zero(), T::zero(), T::one()],
        opts::<T>(Branch::Project, 1.0),
    );
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let mut ok = w.form().is_ok() && w.advance(1.0, 3.0).is_ok();
    let (x1, y1) = (w.x(), w.y());
    let refused = w.advance(1.0, 3.0) == Err(Stop::NotFormed) && w.x() == x1 && same(&w.y(), &y1);
    ok &= w.form().is_ok() && w.advance(1.0, 3.0).is_ok();
    let want = [T::from_f64(2.0), T::from_f64(2.0), T::one()];
    let err = rel_err(&w.y(), &want);
    ok &= w.form().is_ok();
    w.set_y(w.y());
    let after_set = w.advance(1.0, 3.0) == Err(Stop::NotFormed);
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.pivot_abs = 1e-4;
    let y0 = [T::one(), T::from_f64(-2.5), T::from_f64(3.75)];
    let f1 = PolyEq::f1();
    let mut f = Walker::<T, _>::new(&f1, -1.0, y0, o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        f.set_control(c);
    }
    let stopped = f.run(1.0, &[]).stop == Stop::Pivot;
    let h = f.planned();
    let after_stop = stopped && f.advance(h, 1.0) == Err(Stop::NotFormed);
    Check {
        pass: ok && refused && err <= bar::<T>() && after_set && after_stop,
        detail: format!(
            "{} {:?}: advance without form refused {}, walk to 2 off by {:.2e}, refused after set_y {}, after a stop {}",
            T::NAME,
            ctl,
            refused,
            err,
            after_set,
            after_stop
        ),
    }
}

/// Pass (review of `Walker::form`, a crossing once per step): on the branch y'' = x of N = y''^2 - x^2 a single step from -1
/// to 1 crosses the double root at 0. After `form`, `advance`, then `form` twice at x = 1, the walk reports one crossing,
/// located at 0 within the bar.
fn repeat_form<T: TestReal>(ctl: Ctl) -> Check {
    let eq = mirror_eq();
    let mut w = Walker::<T, _>::new(&eq, -1.0, mirror_state::<T>(-1.0), opts::<T>(Branch::Project, 4.0));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let mut ok = w.form().is_ok();
    let h = w.planned();
    ok &= w.advance(h, 1.0).is_ok() && w.steps() == 1;
    ok &= w.form().is_ok() && w.form().is_ok();
    let out = w.run(1.0, &[]);
    let n = out.crossings.len();
    let pos = out.crossings.first().map_or(f64::NAN, |k| k.x.to_f64().abs());
    Check {
        pass: ok && n == 1 && out.crossings[0].located && pos <= bar::<T>(),
        detail: format!(
            "{} {:?}: {} crossings after two forms at the end of one step, the first at {:.2e} from 0",
            T::NAME,
            ctl,
            n,
            pos
        ),
    }
}

/// Pass (review of `Walker::check_end`, a preview): on `last_crossing`'s walk, whose last step crosses the double root at
/// 0, `run(1)` reports that crossing (located within the bar); the same walk resumed by `run(2)` reports it once, from
/// the `form` that resumes it; and after a restart on the end state (`set_y` forgets the step before) `run(2)` reports
/// none, as the end of the first run recorded nothing in the walk.
fn end_preview<T: TestReal>(ctl: Ctl) -> Check {
    let eq = mirror_eq();
    let new = || {
        #[allow(unused_mut)]
        let mut w = Walker::<T, _>::new(&eq, -1.0, mirror_state::<T>(-1.0), opts::<T>(Branch::Project, 4.0));
        #[cfg(feature = "mutate")]
        if let Ctl::Lib(c) = ctl {
            w.set_control(c);
        }
        w
    };
    let at_zero = |k: &Crossing<T>| k.located && k.x.to_f64().abs() <= bar::<T>();
    let mut w = new();
    let first = w.run(1.0, &[]);
    let resumed = w.run(2.0, &[]);
    let mut r = new();
    let end = r.run(1.0, &[]);
    r.set_y(end.y);
    let restarted = r.run(2.0, &[]);
    let (n1, n2, n3) = (
        first.crossings.len(),
        resumed.crossings.len(),
        restarted.crossings.len(),
    );
    Check {
        pass: first.stop == Stop::End
            && n1 == 1
            && at_zero(&first.crossings[0])
            && resumed.stop == Stop::End
            && n2 == 1
            && at_zero(&resumed.crossings[0])
            && restarted.stop == Stop::End
            && n3 == 0,
        detail: format!(
            "{} {:?}: {} crossings after run(1) (one expected), {} after it resumed to 2 (one), {} after a restart at 1 (none)",
            T::NAME,
            ctl,
            n1,
            n2,
            n3
        ),
    }
}

/// Pass (review of `Walker::run`, the last step): the step of `repeat_form`'s walk from -1 to 1 is the last one. `run`
/// ends with `Stop::End` in one step, to the state of the branch within the bar, and reports the crossing at 0 (located,
/// within the bar), which no step start sees.
fn last_crossing<T: TestReal>(ctl: Ctl) -> Check {
    let eq = mirror_eq();
    let mut w = Walker::<T, _>::new(&eq, -1.0, mirror_state::<T>(-1.0), opts::<T>(Branch::Project, 4.0));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(1.0, &[]);
    let err = rel_err(&out.y, &mirror_state::<T>(1.0));
    let n = out.crossings.len();
    let pos = out.crossings.first().map_or(f64::NAN, |k| k.x.to_f64().abs());
    Check {
        pass: out.stop == Stop::End
            && out.steps == 1
            && out.x == 1.0
            && err <= bar::<T>()
            && n == 1
            && out.crossings[0].located
            && pos <= bar::<T>(),
        detail: format!(
            "{} {:?}: stop {:?} after {} steps, state off by {:.2e}, {} crossings, the first {:.2e} from 0",
            T::NAME,
            ctl,
            out.stop,
            out.steps,
            err,
            n,
            pos
        ),
    }
}

/// Pass (review of `Walker::run`, equal checkpoints): `run(2, [1, 1])` of y'' = 1 from x = 0 ends with `Stop::End`, lands
/// once on 1 and gives the state and the step count of `run(2, [1])`, bit for bit.
fn dup_checkpoints<T: TestReal>(ctl: Ctl) -> Check {
    let eq = unit_eq();
    let run = |cps: &[f64]| {
        let y0 = [T::zero(), T::zero(), T::one()];
        let mut w = Walker::<T, _>::new(&eq, 0.0, y0, opts::<T>(Branch::Project, 0.3));
        #[cfg(feature = "mutate")]
        if let Ctl::Lib(c) = ctl {
            w.set_control(c);
        }
        w.run(2.0, cps)
    };
    let (twice, once) = (run(&[1.0, 1.0]), run(&[1.0]));
    Check {
        pass: twice.stop == Stop::End
            && twice.x == 2.0
            && twice.cps.len() == 1
            && twice.cps[0].0 == 1.0
            && twice.steps == once.steps
            && same(&twice.y, &once.y),
        detail: format!(
            "{} {:?}: stop {:?} at {}, {} landings, {} steps against {} with the checkpoint once",
            T::NAME,
            ctl,
            twice.stop,
            twice.x,
            twice.cps.len(),
            twice.steps,
            once.steps
        ),
    }
}

/// Pass (review of `Walker::run`, the estimate of the zero): the fold F1 stops with `Stop::Pivot` and the estimate; a second
/// `run` from where it stopped, to the same x, ends with `Stop::End` and no estimate.
fn zero_only_pivot<T: TestReal>(ctl: Ctl) -> Check {
    let eq = PolyEq::f1();
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.pivot_abs = 1e-4;
    let y0 = [T::one(), T::from_f64(-2.5), T::from_f64(3.75)];
    let mut w = Walker::<T, _>::new(&eq, -1.0, y0, o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let first = w.run(1.0, &[]);
    let again = w.run(w.x(), &[]);
    Check {
        pass: first.stop == Stop::Pivot && first.zero.is_some() && again.stop == Stop::End && again.zero.is_none(),
        detail: format!(
            "{} {:?}: first run {:?} with an estimate {}, second run {:?} with one {}",
            T::NAME,
            ctl,
            first.stop,
            first.zero.is_some(),
            again.stop,
            again.zero.is_some()
        ),
    }
}

/// Pass (review of `taylor_shift`): an empty polynomial writes nothing and does not panic, a constant keeps its value, and
/// 1 + 2x + 3x^2 about 2 is 17 + 14 h + 3 h^2
fn shift_edges<T: TestReal>(ctl: Ctl) -> Check {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    let call = |poly: &[T], x0: f64, out: &mut [T]| {
        #[cfg(feature = "mutate")]
        if let Ctl::Lib(c) = ctl {
            return taylor_shift_with(poly, x0, out, c);
        }
        taylor_shift(poly, x0, out)
    };
    let empty = catch_unwind(AssertUnwindSafe(|| call(&[], 0.5, &mut []))).is_ok();
    let mut one = [T::from_f64(-1.0)];
    call(&[T::from_f64(7.0)], 3.0, &mut one);
    let mut quad = [T::zero(); 3];
    call(&[T::one(), T::from_f64(2.0), T::from_f64(3.0)], 2.0, &mut quad);
    let want = [17.0, 14.0, 3.0];
    let (const_ok, quad_ok) = (one[0].to_f64() == 7.0, (0..3).all(|j| quad[j].to_f64() == want[j]));
    Check {
        pass: empty && const_ok && quad_ok,
        detail: format!(
            "{} {:?}: empty polynomial returns {}, constant kept {}, 1 + 2x + 3x^2 about 2 exact {}",
            T::NAME,
            ctl,
            empty,
            const_ok,
            quad_ok
        ),
    }
}

/// Pass (review of `taylor_shift`, a shift by 0): [0, 0, 2^1023] about 0 and about -0 is itself, not a NaN from the
/// binomial 2 times 2^1023 times 0
fn shift_zero_point<T: TestReal>(ctl: Ctl) -> Check {
    let poly = [T::zero(), T::zero(), T::from_f64(pow2(1023))];
    let ok: Vec<bool> = [0.0, -0.0]
        .iter()
        .map(|&x0| {
            let mut out = [T::from_f64(-1.0); 3];
            taylor_shift(&poly, x0, &mut out);
            if ctl == Ctl::NanCoeff {
                out[1] = T::from_f64(f64::NAN);
            }
            (0..3).all(|j| out[j].to_f64() == poly[j].to_f64())
        })
        .collect();
    Check {
        pass: ok.iter().all(|&b| b),
        detail: format!(
            "{} {:?}: [0, 0, 2^1023] kept about 0 {} and about -0 {}",
            T::NAME,
            ctl,
            ok[0],
            ok[1]
        ),
    }
}

/// N = A(x) y'' with A = -1 before x = 1 and +inf from there: the pole of a pivot -1/(1 - x) read at 1, where the pivot
/// has been negative throughout
struct PoleEq;

impl<T: Scalar> Coefficients<T> for PoleEq {
    fn pattern(&self) -> Vec<Mono> {
        vec![(0, 0, 1)]
    }
    fn jets(&self, x0: f64, _kt: usize, out: &mut Jets<T>) {
        out.ent[0].c[0] = T::from_f64(if x0 < 1.0 { -1.0 } else { f64::INFINITY });
        out.ent[0].n = 1;
    }
}

/// Pass (review of `Walker::check_end`, a non-finite pivot at the end): the zero branch of N = A(x) y'' with `PoleEq`'s A
/// from 0 to 1 is one step to the pole. The pivot is negative throughout, so the walk ends with `Stop::End` at 1 and
/// reports no crossing.
fn end_pole<T: TestReal>(ctl: Ctl) -> Check {
    let mut w = Walker::<T, _>::new(&PoleEq, 0.0, [T::zero(); 3], opts::<T>(Branch::Project, 4.0));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(1.0, &[]);
    Check {
        pass: out.stop == Stop::End && out.x == 1.0 && out.steps == 1 && out.crossings.is_empty(),
        detail: format!(
            "{} {:?}: stop {:?} at {} after {} steps, {} crossings (none expected)",
            T::NAME,
            ctl,
            out.stop,
            out.x,
            out.steps,
            out.crossings.len()
        ),
    }
}

/// Pass (review of `Walker::estimate_zero`, a linear pivot with a tiny slope): N = (1 + 2^-550 x) y'' from the zero state
/// at 0 with `pivot_abs` 2 stops with `Stop::Pivot` and the estimate x = -2^550 with beta = 1 (exact for a linear A0),
/// though the slope squared is not an `f64`
fn linear_pivot<T: TestReal>(ctl: Ctl) -> Check {
    let eq = RealEq::new(&[((0, 0, 1), &[1.0, pow2(-550)])]);
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.pivot_abs = 2.0;
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(1.0, &[]);
    let want = -pow2(550);
    let (err, beta) = out
        .zero
        .as_ref()
        .map_or((f64::NAN, f64::NAN), |z| (((z.x.to_f64() - want) / want).abs(), z.beta));
    Check {
        pass: out.stop == Stop::Pivot && err <= bar::<T>() && beta == 1.0,
        detail: format!(
            "{} {:?}: stop {:?}, estimate off by {:.2e} of -2^550 with beta {}",
            T::NAME,
            ctl,
            out.stop,
            err,
            beta
        ),
    }
}

/// Pass (review of `Walker::estimate_zero`, a small quadratic coefficient): N = (2^1000 + x + 2^-1000 x^2) y'' from the
/// zero state at 0 with `pivot_abs` 2^1001 stops with `Stop::Pivot` and no estimate: the formula gives rho = 2 and
/// beta = -1, which is no exponent. The coefficient 2^-1000 is not zero, though it is below the scale of the pivot.
fn quad_small_coeff<T: TestReal>(ctl: Ctl) -> Check {
    let eq = RealEq::new(&[((0, 0, 1), &[pow2(1000), 1.0, pow2(-1000)])]);
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.pivot_abs = pow2(1001);
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(1.0, &[]);
    Check {
        pass: out.stop == Stop::Pivot && out.zero.is_none(),
        detail: format!(
            "{} {:?}: stop {:?}, estimate {:?} (none expected)",
            T::NAME,
            ctl,
            out.stop,
            out.zero.as_ref().map(|z| (z.x.to_f64(), z.beta))
        ),
    }
}

/// Pass (review of `Walker::estimate_zero`, an overflowing coordinate): N = (1 + 2^-1030 x) y'' from the zero state at 0
/// with `pivot_abs` 2 stops with `Stop::Pivot`, and the zero at -2^1030 is not an `f64`: no estimate, not one at infinity.
fn overflow_coordinate<T: TestReal>(ctl: Ctl) -> Check {
    let eq = RealEq::new(&[((0, 0, 1), &[1.0, pow2(-1030)])]);
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.pivot_abs = 2.0;
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(1.0, &[]);
    Check {
        pass: out.stop == Stop::Pivot && out.zero.is_none(),
        detail: format!(
            "{} {:?}: stop {:?}, estimate {:?} (none expected)",
            T::NAME,
            ctl,
            out.stop,
            out.zero.as_ref().map(|z| (z.x.to_f64(), z.beta))
        ),
    }
}

/// Pass (review of `Walker::locate_crossing`, a bracket that did not converge): N = (1 - x)^3 y'' from the zero state at
/// 0 to 2^100 in one forced step has A0 = (1 - x)^3, a triple zero at 1 that the step brackets. The crossing is reported and
/// is either not located or located within 1e-3 of 1: 80 bisections of a bracket 2^100 long leave 2^20.
fn located_far<T: TestReal>(ctl: Ctl) -> Check {
    let eq = PolyEq::new(&[((0, 0, 1), &[1, -3, 3, -1])]);
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], opts::<T>(Branch::Project, pow2(100)));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let stepped = w.form().is_ok() && w.advance(pow2(100), pow2(100)).is_ok();
    let out = w.run(pow2(100), &[]);
    let (located, err) = out
        .crossings
        .first()
        .map_or((false, f64::NAN), |k| (k.located, (k.x.to_f64() - 1.0).abs()));
    Check {
        pass: stepped && out.stop == Stop::End && out.crossings.len() == 1 && (!located || err <= 1e-3),
        detail: format!(
            "{} {:?}: stop {:?}, {} crossings, located {}, {:.2e} from 1",
            T::NAME,
            ctl,
            out.stop,
            out.crossings.len(),
            located,
            err
        ),
    }
}

/// Pass (review of `Walker::locate_crossing`, an overflowing midpoint): N = (1 - 2^-1023 x) y'' from the zero state at 0 to
/// 1.75 2^1023 in one forced step has A0 = 1 - 2^-1023 x, a simple zero at 2^1023 that the step brackets. The crossing is
/// reported and is either not located or located at a finite x within 1e-3 of 2^1023 (relative): half the sum of two
/// ends of the bracket overflows.
fn midpoint_overflow<T: TestReal>(ctl: Ctl) -> Check {
    let eq = RealEq::new(&[((0, 0, 1), &[1.0, -pow2(-1023)])]);
    let end = 1.75 * pow2(1023);
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], opts::<T>(Branch::Project, end));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let stepped = w.form().is_ok() && w.advance(end, end).is_ok();
    let out = w.run(end, &[]);
    let (located, x) = out
        .crossings
        .first()
        .map_or((false, f64::NAN), |k| (k.located, k.x.to_f64()));
    let err = (x / pow2(1023) - 1.0).abs();
    Check {
        pass: stepped && out.stop == Stop::End && out.crossings.len() == 1 && (!located || err <= 1e-3),
        detail: format!(
            "{} {:?}: stop {:?}, {} crossings, located {}, x = {:e} for 2^1023 = {:e}",
            T::NAME,
            ctl,
            out.stop,
            out.crossings.len(),
            located,
            x,
            pow2(1023)
        ),
    }
}

/// Pass (review of `Walker::locate_crossing`, a zero midpoint): N = (x - 2)^2 (3 - x) y'' from the zero state at 0 to 4 in
/// one forced step has A0 = (x - 2)^2 (3 - x), positive up to 3 and negative after, with a tangent zero at 2 that the
/// first midpoint hits exactly. The crossing is reported and is either not located or located within 1e-3 of 3.
fn tangent_midpoint<T: TestReal>(ctl: Ctl) -> Check {
    let eq = PolyEq::new(&[((0, 0, 1), &[12, -16, 7, -1])]);
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], opts::<T>(Branch::Project, 4.0));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let stepped = w.form().is_ok() && w.advance(4.0, 4.0).is_ok();
    let out = w.run(4.0, &[]);
    let (located, err) = out
        .crossings
        .first()
        .map_or((false, f64::NAN), |k| (k.located, (k.x.to_f64() - 3.0).abs()));
    Check {
        pass: stepped && out.stop == Stop::End && out.crossings.len() == 1 && (!located || err <= 1e-3),
        detail: format!(
            "{} {:?}: stop {:?}, {} crossings, located {}, {:.2e} from 3",
            T::NAME,
            ctl,
            out.stop,
            out.crossings.len(),
            located,
            err
        ),
    }
}

/// Pass (review of `Walker::locate_crossing`, a backward step): N = z^2 - (3x - 1)^2 on its branch z = 3x - 1 walked from
/// x = 1 to -1 in one step crosses the double root at 1/3, which is located within the bar of the lane: the refinement
/// in the lane's precision works in both directions, not only forward.
fn backward_crossing<T: TestReal>(ctl: Ctl) -> Check {
    let eq = PolyEq::new(&[((0, 0, 2), &[1]), ((0, 0, 0), &[-1, 6, -9])]);
    let y0 = [T::zero(), T::zero(), T::from_f64(2.0)];
    #[allow(unused_mut)]
    let mut w = Walker::<T, _>::new(&eq, 1.0, y0, opts::<T>(Branch::Project, 4.0));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let mut out = w.run(-1.0, &[]);
    if ctl == Ctl::NanPos {
        out.crossings.iter_mut().for_each(|k| k.x = T::from_f64(f64::NAN));
    }
    let third = T::one() / T::from_f64(3.0);
    let (located, err) = out
        .crossings
        .first()
        .map_or((false, f64::NAN), |k| (k.located, (k.x - third).to_f64().abs()));
    Check {
        pass: out.stop == Stop::End && out.steps == 1 && out.crossings.len() == 1 && located && err <= bar::<T>(),
        detail: format!(
            "{} {:?}: stop {:?}, {} crossings, located {}, {:.2e} from 1/3 (bar {:.1e})",
            T::NAME,
            ctl,
            out.stop,
            out.crossings.len(),
            located,
            err,
            bar::<T>()
        ),
    }
}

/// Pass (review of `Walker::locate_crossing`, a zero midpoint with the sign change just beyond): N = (x - 2)^2 (2.5 - x)
/// y'' from the zero state at 0 to 4 in one forced step has A0 positive up to 2.5 and negative after, with a tangent zero
/// at 2 that the first midpoint hits exactly. The crossing is reported and is either not located or located within 1e-3
/// of 2.5.
fn tangent_near_root<T: TestReal>(ctl: Ctl) -> Check {
    let eq = PolyEq::new(&[((0, 0, 1), &[20, -28, 13, -2])]);
    #[allow(unused_mut)]
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], opts::<T>(Branch::Project, 4.0));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let stepped = w.form().is_ok() && w.advance(4.0, 4.0).is_ok();
    let out = w.run(4.0, &[]);
    let (located, err) = out
        .crossings
        .first()
        .map_or((false, f64::NAN), |k| (k.located, (k.x.to_f64() - 2.5).abs()));
    Check {
        pass: stepped && out.stop == Stop::End && out.crossings.len() == 1 && (!located || err <= 1e-3),
        detail: format!(
            "{} {:?}: stop {:?}, {} crossings, located {}, {:.2e} from 2.5",
            T::NAME,
            ctl,
            out.stop,
            out.crossings.len(),
            located,
            err
        ),
    }
}

/// Pass (review of `Walker::estimate_zero`, an underflowing numerator): N = 2^-1074 (1 + x - x^2) y'' from the zero state
/// at 0 with `pivot_abs` 1 stops with `Stop::Pivot` and the estimate rho = -2, beta = 1/3, x = -1/3: beta times 2^-1074 is
/// not a nonzero `f64`, though the displacement is.
fn zero_numerator_underflow<T: TestReal>(ctl: Ctl) -> Check {
    let m = pow2(-1074);
    let eq = RealEq::new(&[((0, 0, 1), &[m, m, -m])]);
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.pivot_abs = 1.0;
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(1.0, &[]);
    let (err, beta) = out
        .zero
        .as_ref()
        .map_or((f64::NAN, f64::NAN), |z| ((z.x.to_f64() + 1.0 / 3.0).abs(), z.beta));
    Check {
        pass: out.stop == Stop::Pivot && err <= 1e-9 && (beta - 1.0 / 3.0).abs() <= 1e-9,
        detail: format!(
            "{} {:?}: stop {:?}, estimate {:.2e} from -1/3 with beta {}",
            T::NAME,
            ctl,
            out.stop,
            err,
            beta
        ),
    }
}

/// Pass (review of `Walker::estimate_zero`, an overflowing product): N = (1 + 2^-1023 x) y'' from the zero state at
/// x = 2^1023 with `pivot_abs` 2 stops with `Stop::Pivot` and the estimate beta = 1, x = -2^1023: the step in s is -2 and
/// the scale l is 2^1023, whose product is not an `f64` though the coordinate is.
fn coordinate_overflow<T: TestReal>(ctl: Ctl) -> Check {
    let eq = RealEq::new(&[((0, 0, 1), &[1.0, pow2(-1023)])]);
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.pivot_abs = 2.0;
    let mut w = Walker::<T, _>::new(&eq, pow2(1023), [T::zero(); 3], o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(1.5 * pow2(1023), &[]);
    let (err, beta) = out.zero.as_ref().map_or((f64::NAN, f64::NAN), |z| {
        ((((z.x - T::from_f64(-pow2(1023))).to_f64()) / pow2(1023)).abs(), z.beta)
    });
    Check {
        pass: out.stop == Stop::Pivot && err <= bar::<T>() && (beta - 1.0).abs() <= bar::<T>(),
        detail: format!(
            "{} {:?}: stop {:?}, estimate off by {:.2e} of -2^1023 with beta {}",
            T::NAME,
            ctl,
            out.stop,
            err,
            beta
        ),
    }
}

/// Pass (review of `Walker::estimate_zero`, an overflowing fallback): N = (2^1023 + x - 2^-1023 x^2) y'' from the zero state
/// at 0 with `pivot_abs` `f64::MAX` stops with `Stop::Pivot` and the estimate rho = -2, beta = 1/3, x = -2^1023 / 3: twice
/// 2^1023 is not an `f64`, though the product with 2^-1023 is.
fn rho_fallback_overflow<T: TestReal>(ctl: Ctl) -> Check {
    let eq = RealEq::new(&[((0, 0, 1), &[pow2(1023), 1.0, -pow2(-1023)])]);
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.pivot_abs = f64::MAX;
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(1.0, &[]);
    let want = -pow2(1023) / 3.0;
    let (err, beta) = out
        .zero
        .as_ref()
        .map_or((f64::NAN, f64::NAN), |z| (((z.x.to_f64() - want) / want).abs(), z.beta));
    Check {
        pass: out.stop == Stop::Pivot && err <= bar::<T>() && (beta - 1.0 / 3.0).abs() <= bar::<T>(),
        detail: format!(
            "{} {:?}: stop {:?}, estimate off by {:.2e} of -2^1023 / 3 with beta {}",
            T::NAME,
            ctl,
            out.stop,
            err,
            beta
        ),
    }
}

/// Pass (review of `Walker::estimate_zero`, an overflowing numerator): N = 2^1023 (1 + x + 3 x^2 / 8) y'' from the zero
/// state at 0 with `pivot_abs` `f64::MAX` stops with `Stop::Pivot` and the estimate rho = 3/4, beta = 4, x = -4: beta times
/// 2^1023 is not an `f64`, though the displacement is.
fn zero_numerator_overflow<T: TestReal>(ctl: Ctl) -> Check {
    let eq = RealEq::new(&[((0, 0, 1), &[pow2(1023), pow2(1023), 0.375 * pow2(1023)])]);
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.pivot_abs = f64::MAX;
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(1.0, &[]);
    let (err, beta) = out
        .zero
        .as_ref()
        .map_or((f64::NAN, f64::NAN), |z| (((z.x.to_f64() + 4.0) / 4.0).abs(), z.beta));
    Check {
        pass: out.stop == Stop::Pivot && err <= bar::<T>() && (beta - 4.0).abs() <= 4.0 * bar::<T>(),
        detail: format!(
            "{} {:?}: stop {:?}, estimate off by {:.2e} of -4 with beta {}",
            T::NAME,
            ctl,
            out.stop,
            err,
            beta
        ),
    }
}

/// N = A(x) y'' with A = +1 before 0 and -1 after, and at 0 it reads +1 the first time and -1 after: the second sample
/// of a pivot that a projection between two `form`s of one state moved across zero
struct TwoSampleEq {
    last: std::cell::Cell<f64>,
    reads: std::cell::Cell<usize>,
}

impl<T: Scalar> Coefficients<T> for TwoSampleEq {
    fn pattern(&self) -> Vec<Mono> {
        vec![(0, 0, 1)]
    }
    fn jets(&self, x0: f64, _kt: usize, out: &mut Jets<T>) {
        let n = if x0 == self.last.get() { self.reads.get() + 1 } else { 0 };
        self.last.set(x0);
        self.reads.set(n);
        let a = if x0 < 0.0 || (x0 == 0.0 && n == 0) { 1.0 } else { -1.0 };
        out.ent[0].c[0] = T::from_f64(a);
        out.ent[0].n = 1;
    }
}

/// Pass (review of `Walker::form`, the sign a crossing is compared with): on `TwoSampleEq`, a walk from -1 forms twice at
/// 0, the first sample +1 as at -1 and the second -1, then steps to 1 where A is -1. The sign compared and the sign stored
/// for the next comparison are one sample, the first, so the change from +1 to -1 is reported once, in the last step
/// (the second).
fn two_samples<T: TestReal>(ctl: Ctl) -> Check {
    let eq = TwoSampleEq {
        last: std::cell::Cell::new(f64::NAN),
        reads: std::cell::Cell::new(0),
    };
    let mut w = Walker::<T, _>::new(&eq, -1.0, [T::zero(); 3], opts::<T>(Branch::Project, 4.0));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let ok = w.form().is_ok()
        && w.advance(1.0, 0.0).is_ok()
        && w.form().is_ok()
        && w.form().is_ok()
        && w.advance(1.0, 1.0).is_ok();
    let mut out = w.run(1.0, &[]);
    if ctl == Ctl::WrongStep {
        out.crossings.iter_mut().for_each(|k| k.step += 1);
    }
    let step = out.crossings.first().map_or(0, |k| k.step);
    Check {
        pass: ok && out.crossings.len() == 1 && step == 2,
        detail: format!(
            "{} {:?}: steps taken {}, {} crossings (one expected), in step {} (the second)",
            T::NAME,
            ctl,
            ok,
            out.crossings.len(),
            step
        ),
    }
}

/// `v 2^e` for |e| <= 2046, in two pieces that are each an `f64`
fn scale2<T: TestReal>(v: T, e: i32) -> T {
    v.mulf(pow2(e / 2)).mulf(pow2(e - e / 2))
}

/// N = A(x) y'' with `A(h) = p0 + p1 h + p2 h^2` about x = 0 and the constant `f64::MAX` about any other point: a walk
/// that steps onto 0 from -2^k has the scale 2^k there, and `pivot_abs` of `f64::MAX / 2` stops it at 0 only
struct LocalEq {
    p: [f64; 3],
}

impl<T: Scalar> Coefficients<T> for LocalEq {
    fn pattern(&self) -> Vec<Mono> {
        vec![(0, 0, 1)]
    }
    fn jets(&self, x0: f64, _kt: usize, out: &mut Jets<T>) {
        if x0 == 0.0 {
            for (c, &p) in out.ent[0].c.iter_mut().zip(&self.p) {
                *c = T::from_f64(p);
            }
            out.ent[0].n = 3;
        } else {
            out.ent[0].c[0] = T::from_f64(f64::MAX);
            out.ent[0].n = 1;
        }
    }
}

/// The stop and the estimate of the zero of `LocalEq { p }` at 0 after a step of 2^k from -2^k (the step the first
/// `form` plans is replaced by 2^k, so the series about 0 has the scale 2^k)
fn zero_after_step<T: TestReal>(p: [f64; 3], k: i32, ctl: Ctl) -> (bool, Stop, Option<(T, f64)>) {
    let eq = LocalEq { p };
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.pivot_abs = f64::MAX / 2.0;
    o.tiny = 0.0;
    let mut w = Walker::<T, _>::new(&eq, -pow2(k), [T::zero(); 3], o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let stepped = w.form().is_ok() && w.advance(pow2(k), 0.0).is_ok();
    let out = w.run(1.0, &[]);
    let _ = ctl;
    (stepped, out.stop, out.zero.map(|z| (z.x, z.beta)))
}

/// Pass (open thread of multishoot#73, the scale after the displacement rounds): N = (2^-1000 + x) y'' walked from -2^100
/// to 0 in one step has the scale 2^100 at 0 and the pivot 2^-1000, with slope 1: A0's series in the step is
/// 2^-1000 + 2^100 s, and the walk stops there with `Stop::Pivot` and the estimate x = -2^-1000 (beta = 1). The
/// quotient a0 / a1 in step units is 2^-1100, which is not an `f64`, though the displacement is: the estimate is within
/// bar of it (relative; the lane's parts below 2^-1074 are not representable, so also within 2^-1070).
fn zero_restart<T: TestReal>(ctl: Ctl) -> Check {
    let (stepped, stop, z) = zero_after_step::<T>([pow2(-1000), 1.0, 0.0], 100, ctl);
    let want = -pow2(-1000);
    let (err, beta) = z.map_or((f64::NAN, f64::NAN), |(x, b)| ((x.to_f64() - want).abs(), b));
    Check {
        pass: stepped
            && stop == Stop::Pivot
            && err <= bar::<T>() * want.abs() + pow2(-1070)
            && (beta - 1.0).abs() <= bar::<T>(),
        detail: format!(
            "{} {:?}: stop {:?}, estimate off by {:.2e} of -2^-1000 with beta {}",
            T::NAME,
            ctl,
            stop,
            err / want.abs(),
            beta
        ),
    }
}

/// Pass (the two answered threads of multishoot#73, a0 / a1 more than 2^1000 apart): N = (2^1022 + 2^97 x - 2^-873 x^2) y''
/// walked from -2^-100 to 0 in one step has the scale 2^-100 at 0, and A0's series in the step has a0 = 2^1022, a1 = 2^-3 and
/// a2 = -2^-1073 (a subnormal), so rho = -2^-44, beta = 1 / (1 + 2^-44) and the zero is x = -beta 2^925. The quotient a0 / a1
/// is 2^1025, which is not an `f64`, though the zero is a coordinate: the estimate is returned and is within bar of it.
fn zero_far_apart<T: TestReal>(ctl: Ctl) -> Check {
    let (stepped, stop, z) = zero_after_step::<T>([pow2(1022), pow2(97), -pow2(-873)], -100, ctl);
    let beta = T::one() / (T::one() + T::from_f64(pow2(-44)));
    let want = scale2(-beta, 925);
    let (err, got) = z.map_or((f64::NAN, f64::NAN), |(x, b)| (((x - want) / want).to_f64().abs(), b));
    Check {
        pass: stepped && stop == Stop::Pivot && err <= bar::<T>() && (got - beta.to_f64()).abs() <= bar::<T>(),
        detail: format!(
            "{} {:?}: stop {:?}, estimate off by {:.2e} of -beta 2^925 with beta {}",
            T::NAME,
            ctl,
            stop,
            err,
            got
        ),
    }
}

/// Pass (planted truth over the ends of the range): A0(h) = 2^e0 + 2^e1 h (+ p2 h^2 with rho = 2 p0 p2 / p1^2 = -1) after
/// a step of 2^k, for e0 from -1000 to 1000, e1 from -1000 to 1000 and k from -900 to 900, over the combinations whose
/// series coefficients a0, a1, a2 are normal `f64`s. The zero is x = -beta 2^(e0 - e1) with beta 1 (linear) or 1/2. Each
/// estimate returned is within bar of it (relative; within 2^-1070 where the lane has no parts below), and none is
/// returned where it is not a coordinate (above 2^1024) or the walk does not stop on the pivot: an estimate is right or
/// absent, never wrong. The cells that must give an estimate, at least one for each of the two ends, are counted.
fn zero_sweep<T: TestReal>(ctl: Ctl) -> Check {
    let normal = |e: i32| (-1022..=1023).contains(&e);
    let (mut cells, mut got, mut wrong) = (0, 0, Vec::new());
    for e0 in [-1000, -600, 0, 600, 1000] {
        for e1 in [-1000, -600, -100, 0, 100, 600, 1000] {
            for k in [-900, -500, -100, 0, 100, 500, 900] {
                for quad in [false, true] {
                    let e2 = 2 * e1 - e0 - 1;
                    if !(normal(e0) && normal(e1 + k) && (!quad || (normal(e2) && normal(e2 + 2 * k)))) {
                        continue;
                    }
                    let p2 = if quad { -pow2(e2) } else { 0.0 };
                    let (beta, d_exp) = if quad { (0.5, e0 - e1 - 1) } else { (1.0, e0 - e1) };
                    cells += 1;
                    let (_, stop, z) = zero_after_step::<T>([pow2(e0), pow2(e1), p2], k, ctl);
                    let Some((x, b)) = z else { continue };
                    got += 1;
                    let want = scale2(-T::one(), d_exp);
                    let err = (x - want).to_f64().abs();
                    let ok = stop == Stop::Pivot
                        && d_exp <= 1023
                        && err <= bar::<T>() * pow2(d_exp.max(-1074)) + pow2(-1070)
                        && (b - beta).abs() <= bar::<T>();
                    if !ok {
                        wrong.push(format!(
                            "(e0 {e0}, e1 {e1}, k {k}, quad {quad}: {:e} for {:e})",
                            x.to_f64(),
                            want.to_f64()
                        ));
                    }
                }
            }
        }
    }
    Check {
        pass: wrong.is_empty() && got >= cells / 2,
        detail: format!(
            "{} {:?}: {} cells, {} estimates, {} wrong {}",
            T::NAME,
            ctl,
            cells,
            got,
            wrong.len(),
            wrong.iter().take(3).cloned().collect::<Vec<_>>().join(" ")
        ),
    }
}

/// Pass (the signs of a bracket's ends near the top of the range): N = 0.9 MAX (x^2 + x - 1) y'' from the zero state at 0 to
/// 0.9 in one forced step, MAX = `f64::MAX`. A0 changes sign once, at (sqrt 5 - 1) / 2. Its series about 0 is
/// [-0.9 MAX, 0.9 MAX, 0.9 MAX]: the Horner sum 0.9 MAX s + 0.9 MAX overflows for s > 0.11, where the sum is still finite
/// after the last term (-0.225 MAX at s = 1/2), so the sign read from the overflow is the wrong one for s from 0.11 to
/// 0.618. The crossing is located within bar of (sqrt 5 - 1) / 2.
fn bracket_sign<T: TestReal>(ctl: Ctl) -> Check {
    let m = 0.9 * f64::MAX;
    let eq = RealEq::new(&[((0, 0, 1), &[-m, m, m])]);
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], opts::<T>(Branch::Project, 0.9));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let stepped = w.form().is_ok() && w.advance(0.9, 0.9).is_ok();
    let out = w.run(0.9, &[]);
    let want = (T::from_f64(5.0).sqrt() - T::one()) / T::from_f64(2.0);
    let (located, err) = out
        .crossings
        .first()
        .map_or((false, f64::NAN), |k| (k.located, (k.x - want).to_f64().abs()));
    Check {
        pass: stepped && out.stop == Stop::End && out.crossings.len() == 1 && located && err <= bar::<T>(),
        detail: format!(
            "{} {:?}: stop {:?}, {} crossings, located {}, {:.2e} from (sqrt 5 - 1) / 2",
            T::NAME,
            ctl,
            out.stop,
            out.crossings.len(),
            located,
            err
        ),
    }
}

/// Pass (a small coefficient kept by the scaling of a bracket's series): N = (2^-1000 - 2^100 x^2) y'' from the zero state
/// at 0 to 1 in one forced step. A0 changes sign once, at 2^-550. Its series about 0 is [2^-1000, 0, -2^100]: scaled by the
/// power of two of its largest coefficient alone, the constant 2^-1100 flushes to zero and the bracket's start has no sign.
/// The crossing is located within bar of 2^-550, relative to it.
fn small_coeff_sign<T: TestReal>(ctl: Ctl) -> Check {
    let (c0, c2) = (2f64.powi(-1000), -(2f64.powi(100)));
    let eq = RealEq::new(&[((0, 0, 1), &[c0, 0.0, c2])]);
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], opts::<T>(Branch::Project, 1.0));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let stepped = w.form().is_ok() && w.advance(1.0, 1.0).is_ok();
    let out = w.run(1.0, &[]);
    let want = 2f64.powi(-550);
    let (located, rel) = out.crossings.first().map_or((false, f64::NAN), |k| {
        (k.located, ((k.x - T::from_f64(want)).to_f64() / want).abs())
    });
    Check {
        pass: stepped && out.stop == Stop::End && out.crossings.len() == 1 && located && rel <= bar::<T>(),
        detail: format!(
            "{} {:?}: stop {:?}, {} crossings, located {}, {:.2e} from 2^-550 relative",
            T::NAME,
            ctl,
            out.stop,
            out.crossings.len(),
            located,
            rel
        ),
    }
}

/// Pass (interior crossings of a step whose end reads A0 as not finite): N = 2^1022 (x - 1/4)(x - 1/2)(x + 1)^2 y'' at
/// order 4 from the zero state at 0, one forced step to 2 with 8 interior points. A0 overflows at the end, which then has
/// no sign, and the points read +, -, + at 2/9, 4/9 and 6/9 of the step. The two zeros, 1/4 and 1/2, are crossings in
/// step 1, each located within bar of its exact value.
fn nonfinite_end_samples<T: TestReal>(ctl: Ctl) -> Check {
    let k = 2f64.powi(1022);
    let eq = RealEq::new(&[((0, 0, 1), &[0.125 * k, -0.5 * k, -0.375 * k, 1.25 * k, k])]);
    let mut o = opts::<T>(Branch::Project, 2.0);
    o.plan.kt = 4;
    o.step_samples = 8;
    let mut w = Walker::<T, _>::new(&eq, 0.0, [T::zero(); 3], o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let stepped = w.form().is_ok() && w.advance(2.0, 2.0).is_ok();
    let out = w.run(2.0, &[]);
    let want = [0.25, 0.5];
    let errs: Vec<f64> = out
        .crossings
        .iter()
        .zip(want)
        .map(|(k, e)| (k.x.to_f64() - e).abs())
        .collect();
    let pass = stepped
        && out.crossings.len() == 2
        && out.crossings.iter().all(|k| k.located && k.step == 1)
        && errs.iter().all(|&e| e <= bar::<T>());
    Check {
        pass,
        detail: format!(
            "{} {:?}: stop {:?}, {} crossings of 2 at {:?}, located {:?}",
            T::NAME,
            ctl,
            out.stop,
            out.crossings.len(),
            out.crossings.iter().map(|k| k.x.to_f64()).collect::<Vec<_>>(),
            out.crossings.iter().map(|k| k.located).collect::<Vec<_>>()
        ),
    }
}

/// Pass (a forced step longer than its series holds): N = (1 - 10 y^3 + 10 y^4) y'' at order 2 from (0, 1, 0) at 0, so
/// y = x and A0 = 1 - 10 x^3 + 10 x^4, with zeros near 0.68 and 0.85. One forced step to 1 with 8 interior points reads A0
/// as +, -, + at 6/9, 7/9 and 8/9, while A0's series of order 2 in the step is the constant 1. Each of the two changes is
/// a crossing in step 1, not located, at the start of its bracket.
fn forced_step_signs<T: TestReal>(ctl: Ctl) -> Check {
    let eq = PolyEq::new(&[((0, 0, 1), &[1]), ((3, 0, 1), &[-10]), ((4, 0, 1), &[10])]);
    let mut o = opts::<T>(Branch::Project, 1.0);
    o.plan.kt = 2;
    o.step_samples = 8;
    let y0 = [T::zero(), T::one(), T::zero()];
    let mut w = Walker::<T, _>::new(&eq, 0.0, y0, o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let stepped = w.form().is_ok() && w.advance(1.0, 1.0).is_ok();
    let out = w.run(1.0, &[]);
    let xs: Vec<f64> = out.crossings.iter().map(|k| k.x.to_f64()).collect();
    let at = [6.0 / 9.0, 7.0 / 9.0];
    let pass = stepped
        && out.stop == Stop::End
        && out.crossings.len() == 2
        && out.crossings.iter().all(|k| !k.located && k.step == 1)
        && xs.iter().zip(at).all(|(x, e)| (x - e).abs() <= 1e-12);
    Check {
        pass,
        detail: format!(
            "{} {:?}: stop {:?}, {} crossings of 2 at {:?}, located {:?}",
            T::NAME,
            ctl,
            out.stop,
            out.crossings.len(),
            xs,
            out.crossings.iter().map(|k| k.located).collect::<Vec<_>>()
        ),
    }
}

/// p's coefficients from x^0 up, the walk's start and end, the interior points and the crossings expected
type StepCase = (&'static [i64], f64, f64, usize, &'static [f64]);

/// Pass (several sign changes of A0 in one step): on the branch z = 0 of N = z (z - p(x)), A0 = dN/dz = -p(x), and a
/// walk with no coefficient to plan by takes one step over the whole interval, reading A0 at 8 interior points. The
/// crossings are the zeros of p, each located within bar of its exact value, all in step 1, in the order of the walk, and
/// the walk ends with `Stop::End`:
/// - p = x^2 - 1 from -2 to 2: -1 and 1 (A0 = -3 at both ends, so no sign differs between the step starts);
/// - the same from 2 to -2: 1 and -1;
/// - p = x^3 - x from -2 to 2: -1, 0 and 1 (A0 = 6 and -6 at the ends: the three zeros are all in one step);
/// - p = x^2 + 1 from -2 to 2: none;
/// - p = (x - 1)^2 from -1 to 2: none (a tangent zero with an interior point exactly on it, where A0 reads 0 and has no sign);
/// - p = x^2 - 1 from -2 to 1: -1 (one change among the interior points, and A0 = 0 exactly at the end, so the end has no
///   sign to compare);
/// - p = x^2 - 1 from -2 to 2 with the default of no interior points: none.
fn step_crossings<T: TestReal>(ctl: Ctl) -> Check {
    let cases: [StepCase; 7] = [
        (&[-1, 0, 1], -2.0, 2.0, 8, &[-1.0, 1.0]),
        (&[-1, 0, 1], 2.0, -2.0, 8, &[1.0, -1.0]),
        (&[0, -1, 0, 1], -2.0, 2.0, 8, &[-1.0, 0.0, 1.0]),
        (&[1, 0, 1], -2.0, 2.0, 8, &[]),
        (&[1, -2, 1], -1.0, 2.0, 8, &[]),
        (&[-1, 0, 1], -2.0, 1.0, 8, &[-1.0]),
        (&[-1, 0, 1], -2.0, 2.0, 0, &[]),
    ];
    let (mut pass, mut detail) = (true, String::new());
    for (p, x0, x1, samples, want) in cases {
        let neg: Vec<i64> = p.iter().map(|c| -c).collect();
        let eq = PolyEq::new(&[((0, 0, 2), &[1]), ((0, 0, 1), &neg)]);
        let mut o = opts::<T>(Branch::Project, 1e300);
        o.step_samples = samples;
        let mut w = Walker::<T, _>::new(&eq, x0, [T::zero(); 3], o);
        #[cfg(feature = "mutate")]
        if let Ctl::Lib(c) = ctl {
            w.set_control(c);
        }
        let out = w.run(x1, &[]);
        let errs: Vec<f64> = out
            .crossings
            .iter()
            .zip(want)
            .map(|(k, &e)| (k.x - T::from_f64(e)).to_f64().abs())
            .collect();
        let ok = out.stop == Stop::End
            && out.steps == 1
            && out.crossings.len() == want.len()
            && out.crossings.iter().all(|k| k.located && k.step == 1)
            && errs.iter().all(|&e| e <= bar::<T>());
        pass &= ok;
        detail += &format!(
            " [{x0} to {x1}, {samples} points: {} crossings of {} at {:?}, {} steps, {}]",
            out.crossings.len(),
            want.len(),
            out.crossings.iter().map(|k| k.x.to_f64()).collect::<Vec<_>>(),
            out.steps,
            if ok { "met" } else { "not met" }
        );
    }
    Check {
        pass,
        detail: format!("{} {:?}:{detail}", T::NAME, ctl),
    }
}

/// the edge cases of the review of multishoot#73 that hold in every lane
fn edges_lane<T: TestReal>() {
    let mut bad = Vec::new();
    tally(&mut bad, stale::<T>(Ctl::None), false);
    tally(&mut bad, repeat_form::<T>(Ctl::None), false);
    tally(&mut bad, last_crossing::<T>(Ctl::None), false);
    tally(&mut bad, dup_checkpoints::<T>(Ctl::None), false);
    tally(&mut bad, zero_only_pivot::<T>(Ctl::None), false);
    tally(&mut bad, shift_edges::<T>(Ctl::None), false);
    tally(&mut bad, end_preview::<T>(Ctl::None), false);
    tally(&mut bad, shift_zero_point::<T>(Ctl::None), false);
    tally(&mut bad, end_pole::<T>(Ctl::None), false);
    tally(&mut bad, linear_pivot::<T>(Ctl::None), false);
    tally(&mut bad, quad_small_coeff::<T>(Ctl::None), false);
    tally(&mut bad, overflow_coordinate::<T>(Ctl::None), false);
    tally(&mut bad, located_far::<T>(Ctl::None), false);
    tally(&mut bad, two_samples::<T>(Ctl::None), false);
    tally(&mut bad, midpoint_overflow::<T>(Ctl::None), false);
    tally(&mut bad, tangent_midpoint::<T>(Ctl::None), false);
    tally(&mut bad, rho_fallback_overflow::<T>(Ctl::None), false);
    tally(&mut bad, zero_numerator_overflow::<T>(Ctl::None), false);
    tally(&mut bad, zero_numerator_underflow::<T>(Ctl::None), false);
    tally(&mut bad, coordinate_overflow::<T>(Ctl::None), false);
    tally(&mut bad, tangent_near_root::<T>(Ctl::None), false);
    tally(&mut bad, backward_crossing::<T>(Ctl::None), false);
    tally(&mut bad, zero_restart::<T>(Ctl::None), false);
    tally(&mut bad, zero_far_apart::<T>(Ctl::None), false);
    tally(&mut bad, zero_sweep::<T>(Ctl::None), false);
    tally(&mut bad, bracket_sign::<T>(Ctl::None), false);
    tally(&mut bad, small_coeff_sign::<T>(Ctl::None), false);
    tally(&mut bad, forced_step_signs::<T>(Ctl::None), false);
    tally(&mut bad, nonfinite_end_samples::<T>(Ctl::None), false);
    tally(&mut bad, step_crossings::<T>(Ctl::None), false);
    finish(bad);
}

/// Pass (review of `Recursion::form`, an overflowing reciprocal): N = 2^-1030 (y'' - x) about x0 = 0, l = 1, from the zero
/// state. The pivot 2^-1030 is a finite f64 whose reciprocal is not; the series of y'' = x (y''_1 = 1, y'_2 = 1/2,
/// y_3 = 1/6, the rest 0) is found within the bar of f64.
fn reciprocal(ctl: Ctl) -> Check {
    let c = pow2(-1030);
    let eq = RealEq::new(&[((0, 0, 1), &[c]), ((0, 0, 0), &[0.0, -c])]);
    let kt = 4;
    let mut rec = Recursion::<f64>::new(&eq.pat, kt);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        rec.set_control(c);
    }
    let mut jets = Jets::<f64>::new(eq.pat.len(), kt);
    Coefficients::<f64>::jets(&eq, 0.0, kt, &mut jets);
    let s = rec.form(&jets, 1.0, [0.0; 3]).clone();
    let want = [
        [0.0, 0.0, 0.0, 1.0 / 6.0, 0.0],
        [0.0, 0.0, 0.5, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0],
    ];
    let mut worst = 0.0f64;
    for (cf, wf) in s.c.iter().zip(want.iter()) {
        for (c, w) in cf.iter().zip(wf.iter()) {
            worst = nanmax(worst, (c - w).abs());
        }
    }
    Check {
        pass: worst <= bar::<f64>(),
        detail: format!(
            "f64 {ctl:?}: pivot 2^-1030, y''_1 = {:e}, worst difference from y'' = x's series {worst:.2e}",
            s.c[2][1]
        ),
    }
}

/// Pass (review of `Walker::form`, the zero estimate's exponent): N = 2^-550 (1 - x)^2 y'' from the zero state at x = 0
/// has A0 = 2^-550 (1 - x)^2, a pure power with beta = 2 and its zero at x = 1. With `pivot_abs` 1e-100 the walk stops at
/// once with `Stop::Pivot`; the estimate is x = 1 with beta = 2, though the square of A0's slope, 2^-1098, is not an
/// `f64`. A linear A0 has rho = 0 and needs no scaling (`linear_pivot`), so this one is quadratic.
fn rho_scale(ctl: Ctl) -> Check {
    let c = pow2(-550);
    let eq = RealEq::new(&[((0, 0, 1), &[c, -2.0 * c, c])]);
    let mut o = opts::<f64>(Branch::Project, 1.0);
    o.pivot_abs = 1e-100;
    let mut w = Walker::<f64, _>::new(&eq, 0.0, [0.0; 3], o);
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let out = w.run(0.5, &[]);
    let (x, beta) = out.zero.as_ref().map_or((f64::NAN, f64::NAN), |z| (z.x, z.beta));
    Check {
        pass: out.stop == Stop::Pivot && (x - 1.0).abs() <= bar::<f64>() && (beta - 2.0).abs() <= bar::<f64>(),
        detail: format!(
            "f64 {ctl:?}: stop {:?}, estimate x = {x}, beta = {beta} for x = 1, beta = 2",
            out.stop
        ),
    }
}

/// the edge cases of the review of multishoot#73 whose exponents are beyond what the multi-doubles' splits take: f64 only
#[test]
fn edges_f64() {
    edges_lane::<f64>();
    let mut bad = Vec::new();
    tally(&mut bad, underflow(Ctl::None), false);
    tally(&mut bad, reciprocal(Ctl::None), false);
    tally(&mut bad, rho_scale(Ctl::None), false);
    finish(bad);
}

#[test]
fn edges_dd() {
    edges_lane::<DD>();
}

#[test]
fn edges_qd() {
    edges_lane::<QD>();
}

/// a NaN coefficient fails the step sum, on a branch and on a fold
fn nan_coeff_fires<T: TestReal>() {
    for p in [Pth::B(Br::KA), Pth::F1] {
        let c = step_sum::<T>(p, Ctl::NanCoeff);
        show(&c);
        assert!(!c.pass, "control NanCoeff did not fire: {}", c.detail);
        assert!(step_sum::<T>(p, Ctl::None).pass);
    }
}

/// a path that stops early, at its first `form` or after three steps, fails the step sum, on a branch and on a fold
fn cut_fires<T: TestReal>() {
    for p in [Pth::B(Br::KA), Pth::F1] {
        for n in [0, 3] {
            let c = step_sum::<T>(p, Ctl::Cut(n));
            show(&c);
            assert!(!c.pass, "control Cut({n}) did not fire: {}", c.detail);
        }
    }
}

/// the gated `coeffs` fails on a coefficient that is off by 10 bar of the series' size
fn bad_coeff_fires<T: TestReal>() {
    for l in [1.0, 0.25] {
        let c = coeffs::<T>(l, Ctl::BadCoeff);
        show(&c);
        assert!(!c.pass, "control BadCoeff did not fire: {}", c.detail);
    }
}

/// the planner check fails when the planned step differs from the rule's in the last bit, in every step
fn flip_bit_fires<T: TestReal>() {
    let c = planner::<T>(Ctl::FlipBit);
    show(&c);
    assert!(
        !c.pass && c.detail.contains("5 of 5"),
        "control FlipBit did not fire: {}",
        c.detail
    );
    assert!(planner::<T>(Ctl::None).pass);
}

/// a crossing tagged with the wrong step fails `two_samples`, though the count is right
fn wrong_step_fires<T: TestReal>() {
    let c = two_samples::<T>(Ctl::WrongStep);
    show(&c);
    assert!(!c.pass, "control WrongStep did not fire: {}", c.detail);
    assert!(two_samples::<T>(Ctl::None).pass);
}

/// a NaN in the shifted coefficients, which is what the overflowing binomial wrote, fails `shift_zero_point`
fn shift_nan_fires<T: TestReal>() {
    let c = shift_zero_point::<T>(Ctl::NanCoeff);
    show(&c);
    assert!(!c.pass, "control NanCoeff did not fire: {}", c.detail);
    assert!(shift_zero_point::<T>(Ctl::None).pass);
}

/// a NaN position of a crossing fails `backward_crossing` in every lane, f64 included
fn backward_nan_fires<T: TestReal>() {
    let c = backward_crossing::<T>(Ctl::NanPos);
    show(&c);
    assert!(!c.pass, "control NanPos did not fire: {}", c.detail);
    assert!(backward_crossing::<T>(Ctl::None).pass);
}

/// a NaN position of a crossing fails `crossings`, and a NaN end state fails `closed_form`
fn nan_position_fires<T: TestReal>() {
    for (c, name) in [
        (crossings::<T>(Br::KA, Branch::Project, Ctl::NanPos), "NanPos"),
        (closed_form::<T>(Br::KA, Branch::Project, Ctl::NanState), "NanState"),
    ] {
        show(&c);
        assert!(!c.pass, "control {name} did not fire: {}", c.detail);
    }
    assert!(crossings::<T>(Br::KA, Branch::Project, Ctl::None).pass);
    assert!(closed_form::<T>(Br::KA, Branch::Project, Ctl::None).pass);
}

/// The controls that need no hook: the check must fail on its stated case
/// A step of 1.5 2^1023 in units of `h_scale` = 2^-1023: y'' = 1 from (0, 0, 1), formed and stepped by 1.5 toward 3,
/// lands at x = 1.5 with one step taken. The power of two nearest the step is 2^1024, which multidouble's `pow2_near`
/// rejects in debug builds; the walk holds the next scale to 2^1023.
#[test]
fn step_past_the_largest_scale() {
    let eq = PolyEq::new(&[((0, 0, 1), &[1]), ((0, 0, 0), &[-1])]);
    let mut o = WalkOpts::new(f64::KT, f64::TOL);
    o.h_scale = pow2(-1023);
    let mut w = Walker::<f64, _>::new(&eq, 0.0, [0.0, 0.0, 1.0], o);
    w.form().expect("form at x = 0");
    let a = w.advance(1.5, 3.0).expect("the step of 1.5");
    assert!(
        !a.landed && a.h == 1.5 && w.x() == 1.5 && w.steps() == 1,
        "{a:?} at x = {}",
        w.x()
    );
}

#[test]
fn controls_without_hooks() {
    backward_nan_fires::<f64>();
    backward_nan_fires::<DD>();
    backward_nan_fires::<QD>();
    wrong_step_fires::<f64>();
    wrong_step_fires::<DD>();
    wrong_step_fires::<QD>();
    shift_nan_fires::<f64>();
    shift_nan_fires::<DD>();
    shift_nan_fires::<QD>();
    flip_bit_fires::<f64>();
    flip_bit_fires::<DD>();
    flip_bit_fires::<QD>();
    nan_position_fires::<f64>();
    nan_position_fires::<DD>();
    nan_position_fires::<QD>();
    bad_coeff_fires::<f64>();
    bad_coeff_fires::<DD>();
    bad_coeff_fires::<QD>();
    cut_fires::<f64>();
    cut_fires::<DD>();
    nan_coeff_fires::<f64>();
    nan_coeff_fires::<DD>();
    for mode in all_modes() {
        for ctl in [Ctl::WrongStart, Ctl::SwitchMid, Ctl::WrongForm] {
            let c = closed_form::<DD>(Br::KA, mode, ctl);
            show(&c);
            assert!(!c.pass, "control {ctl:?} did not fire: {}", c.detail);
        }
    }
}

#[cfg(feature = "mutate")]
mod controls {
    use super::*;

    /// the checks a control is run against, in the order of the declared rows
    const CHECKS: [&str; 6] = [
        "step_sum",
        "closed_form",
        "crossings",
        "fold F1",
        "fold F2",
        "zero_pivot",
    ];

    /// whether each check fails with the control (K-A, R-D, K-B on `Project`, the folds on `Project`)
    fn fires<T: TestReal>(c: ImplicitControl) -> [bool; 6] {
        let l = Ctl::Lib(c);
        [
            !step_sum::<T>(Pth::B(Br::KA), l).pass,
            !closed_form::<T>(Br::KA, Branch::Project, l).pass || !closed_form::<T>(Br::RD, Branch::Project, l).pass,
            !crossings::<T>(Br::KB, Branch::Project, l).pass,
            !fold::<T>(1, Branch::Project, l).pass,
            !fold::<T>(2, Branch::Project, l).pass,
            !zero_pivot::<T>(l).pass,
        ]
    }

    /// The rows declared after the development run `dev_03_implicit` (README, amendment A2): the checks each control must
    /// fail, and no others. `RecipDD` rounds to double-double: a no-op in f64 and double-double, an error in quad-double.
    fn declared<T: TestReal>(c: ImplicitControl) -> [bool; 6] {
        match c {
            ImplicitControl::SkipOrder(_) => [true, true, true, true, true, false],
            ImplicitControl::RecipDD => {
                if T::NAME == "qd" {
                    [true, true, true, false, false, false]
                } else {
                    [false; 6]
                }
            }
            ImplicitControl::NoPivotCheck => [false, false, false, false, false, true],
            ImplicitControl::NoCrossing => [false, false, true, false, false, false],
            ImplicitControl::ExponentHalf => [false, false, false, false, true, false],
            ImplicitControl::NoPivotStop => [false, false, false, true, true, false],
            ImplicitControl::None
            | ImplicitControl::PlainScale
            | ImplicitControl::StaleSeries
            | ImplicitControl::RepeatCrossing
            | ImplicitControl::NoEndCrossing
            | ImplicitControl::RecordEnd
            | ImplicitControl::NoDedup
            | ImplicitControl::KeepZero
            | ImplicitControl::EmptyShift
            | ImplicitControl::PlainReciprocal
            | ImplicitControl::PlainRho
            | ImplicitControl::ScaledQuad
            | ImplicitControl::NoFiniteZero
            | ImplicitControl::DoubleFirst
            | ImplicitControl::ProductFirst
            | ImplicitControl::OpenBracket
            | ImplicitControl::ZeroMid
            | ImplicitControl::SumMidpoint
            | ImplicitControl::ProductX
            | ImplicitControl::LostScale
            | ImplicitControl::RawSign
            | ImplicitControl::ScaleToLargest
            | ImplicitControl::SeriesSigns
            | ImplicitControl::EndDropsSamples
            | ImplicitControl::NoStepCrossings
            | ImplicitControl::BackwardBracket
            | ImplicitControl::LastSign
            | ImplicitControl::NoFiniteEnd
            | ImplicitControl::AutoNoReform
            | ImplicitControl::AutoRawQuad => [false; 6],
        }
    }

    /// Pass: every control fails exactly the checks declared for it, in each lane
    fn controls_lane<T: TestReal>() {
        let mut bad = Vec::new();
        for c in [
            ImplicitControl::SkipOrder(3),
            ImplicitControl::RecipDD,
            ImplicitControl::NoPivotCheck,
            ImplicitControl::NoCrossing,
            ImplicitControl::ExponentHalf,
            ImplicitControl::NoPivotStop,
        ] {
            let (got, want) = (fires::<T>(c), declared::<T>(c));
            let on: Vec<&str> = (0..6).filter(|&i| got[i]).map(|i| CHECKS[i]).collect();
            let ok = got == want;
            println!(
                "[{}] control {:?} in {}: fails {:?}",
                if ok { "FIRED" } else { "MISMATCH" },
                c,
                T::NAME,
                on
            );
            if !ok {
                let w: Vec<&str> = (0..6).filter(|&i| want[i]).map(|i| CHECKS[i]).collect();
                bad.push(format!("{c:?} in {}: fails {on:?}, declared {w:?}", T::NAME));
            }
        }
        finish(bad);
    }

    /// a control, the name of the check it is run against, and the check
    type EdgeRow<'a> = (ImplicitControl, &'a str, fn(Ctl) -> Check);

    /// Pass: each edge check is met without its control and fails with it
    fn edge_controls(rows: &[EdgeRow]) {
        let mut bad = Vec::new();
        for &(c, name, f) in rows {
            let (clean, wrong) = (f(Ctl::None), f(Ctl::Lib(c)));
            let ok = clean.pass && !wrong.pass;
            println!(
                "[{}] control {:?} against {}: met without {}, with: {}",
                if ok { "FIRED" } else { "MISMATCH" },
                c,
                name,
                clean.pass,
                wrong.detail
            );
            if !ok {
                bad.push(format!(
                    "{c:?} against {name}: met without it {}, met with it {}",
                    clean.pass, wrong.pass
                ));
            }
        }
        finish(bad);
    }

    /// the controls of the edge cases that hold in every lane
    fn edge_rows<T: TestReal>() -> Vec<EdgeRow<'static>> {
        vec![
            (ImplicitControl::StaleSeries, "stale", stale::<T>),
            (ImplicitControl::RepeatCrossing, "repeat_form", repeat_form::<T>),
            (ImplicitControl::NoEndCrossing, "last_crossing", last_crossing::<T>),
            (ImplicitControl::RecordEnd, "end_preview", end_preview::<T>),
            (ImplicitControl::PlainRho, "linear_pivot", linear_pivot::<T>),
            (ImplicitControl::ScaledQuad, "quad_small_coeff", quad_small_coeff::<T>),
            (
                ImplicitControl::NoFiniteZero,
                "overflow_coordinate",
                overflow_coordinate::<T>,
            ),
            (
                ImplicitControl::DoubleFirst,
                "rho_fallback_overflow",
                rho_fallback_overflow::<T>,
            ),
            (
                ImplicitControl::ProductFirst,
                "zero_numerator_overflow",
                zero_numerator_overflow::<T>,
            ),
            (
                ImplicitControl::ProductFirst,
                "zero_numerator_underflow",
                zero_numerator_underflow::<T>,
            ),
            (
                ImplicitControl::ProductX,
                "coordinate_overflow",
                coordinate_overflow::<T>,
            ),
            (ImplicitControl::LostScale, "zero_restart", zero_restart::<T>),
            (ImplicitControl::LostScale, "zero_far_apart", zero_far_apart::<T>),
            (ImplicitControl::DoubleFirst, "zero_far_apart", zero_far_apart::<T>),
            (ImplicitControl::LostScale, "zero_sweep", zero_sweep::<T>),
            (ImplicitControl::RawSign, "bracket_sign", bracket_sign::<T>),
            (
                ImplicitControl::ScaleToLargest,
                "small_coeff_sign",
                small_coeff_sign::<T>,
            ),
            (
                ImplicitControl::SeriesSigns,
                "forced_step_signs",
                forced_step_signs::<T>,
            ),
            (
                ImplicitControl::EndDropsSamples,
                "nonfinite_end_samples",
                nonfinite_end_samples::<T>,
            ),
            (ImplicitControl::NoStepCrossings, "step_crossings", step_crossings::<T>),
            (ImplicitControl::OpenBracket, "located_far", located_far::<T>),
            (ImplicitControl::ZeroMid, "tangent_midpoint", tangent_midpoint::<T>),
            (ImplicitControl::ZeroMid, "tangent_near_root", tangent_near_root::<T>),
            (
                ImplicitControl::SumMidpoint,
                "midpoint_overflow",
                midpoint_overflow::<T>,
            ),
            (ImplicitControl::LastSign, "two_samples", two_samples::<T>),
            (ImplicitControl::NoDedup, "dup_checkpoints", dup_checkpoints::<T>),
            (ImplicitControl::KeepZero, "zero_only_pivot", zero_only_pivot::<T>),
            (ImplicitControl::EmptyShift, "shift_edges", shift_edges::<T>),
        ]
    }

    #[test]
    fn edge_controls_f64() {
        let mut rows = edge_rows::<f64>();
        rows.push((ImplicitControl::PlainScale, "underflow", underflow));
        rows.push((ImplicitControl::PlainReciprocal, "reciprocal", reciprocal));
        rows.push((ImplicitControl::PlainRho, "rho_scale", rho_scale));
        // dd and qd turn an infinite pivot into a NaN, which has no sign: only f64 reads one
        rows.push((ImplicitControl::NoFiniteEnd, "end_pole", end_pole::<f64>));
        edge_controls(&rows);
    }

    #[test]
    fn edge_controls_dd() {
        let mut rows = edge_rows::<DD>();
        // f64 reads the bisection's midpoint, which is within its bar: only dd and qd can lose the refinement
        rows.push((
            ImplicitControl::BackwardBracket,
            "backward_crossing",
            backward_crossing::<DD>,
        ));
        edge_controls(&rows);
    }

    #[test]
    fn edge_controls_qd() {
        let mut rows = edge_rows::<QD>();
        rows.push((
            ImplicitControl::BackwardBracket,
            "backward_crossing",
            backward_crossing::<QD>,
        ));
        edge_controls(&rows);
    }

    /// the gated `coeffs` fails on a recursion that skips order 3 of N
    fn skip_order_fires<T: TestReal>() {
        for l in [1.0, 0.25] {
            let c = coeffs::<T>(l, Ctl::Lib(ImplicitControl::SkipOrder(3)));
            show(&c);
            assert!(!c.pass, "control SkipOrder did not fire: {}", c.detail);
        }
    }

    #[test]
    fn coeffs_controls() {
        skip_order_fires::<f64>();
        skip_order_fires::<DD>();
        skip_order_fires::<QD>();
    }

    #[test]
    fn controls_f64() {
        controls_lane::<f64>();
    }

    #[test]
    fn controls_dd() {
        controls_lane::<DD>();
    }

    #[test]
    fn controls_qd() {
        controls_lane::<QD>();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// `Branch::Auto`. Pass criteria, written before the first run of the rule: the lanes, kt, tol and bar are those above;
// `AUTO` is `Auto { reach: 4 }`, the walks are those of `run_case`:
//
// - rule A (`auto_met`): under `AUTO`, `closed_form` is met on all nine branches and `crossings` on the seven that have
//   some, in f64, dd and qd; that includes K-B, R-B and R-D (9 cells) and the crossings of K-B and R-B (6 cells), which
//   `recorded` leaves ungated under `Conserve`.
// - rule B (`auto_steps`): on the branches without a double root (Q-A, E-up and the decay D, each with hmax 0.3 and with no
//   cap) `Auto` and `Conserve` both end `Stop::End` with the closed form's error within bar and the step count of `Auto`
//   within 5 % of `Conserve`'s; and `Auto` makes no correction there (no zero of A0 ahead).
// - rule C, the control (`auto_low_reach`): `Auto { reach: 1e-3 }` fails exactly `recorded`'s cells of rule A (K-B, R-B, R-D
//   `closed_form`; K-B, R-B `crossings`) in every lane and no other.
// - rule D (`auto_digests`): `Auto { reach: 0 }` has `Conserve`'s digests and not `Project`'s on the nine branches; the
//   digests of `AUTO` are pinned (`auto_pin`).
// - rule S (`auto_scale`): K-B under `AUTO` with every coefficient of N times 2^-540, 2^-100, 2^100 and 2^520 is bit for bit the
//   unscaled walk (end state, step count, crossings, corrections). Control (feature `mutate`, `AutoRawQuad`): the walk
//   differs from the unscaled one at 2^520 and 2^-540, and does not at 2^-100 and 2^100.
// - control C5 (feature `mutate`, `AutoNoReform`, `auto_no_reform`): fails exactly the cells of rule C.
// - rule X (`auto_open_question`), report only: for each branch the corrections of `Auto`, whether its walk is `Conserve`'s
//   and `Project`'s bit for bit, and the smallest |A0| / (largest |A0| so far) of `Conserve`'s step starts.
// - controls of the step rule: `Auto` with `h_scale` 0.5 fails rule B on every case (C4); `closed_form`'s own controls fail on
//   `Auto` (C6).
// ---------------------------------------------------------------------------------------------------------------------

impl PolyEq {
    /// (y'' - y)(y'' - 2 y): the roots y and 2 y meet where y = 0 only
    fn e() -> Self {
        Self::new(&[((0, 0, 2), &[1]), ((1, 0, 1), &[-3]), ((2, 0, 0), &[2])])
    }
    /// (y'' + 3 y' + 2 y)(y'' + 3 y' + 3 y): the roots -3 y' - 2 y and -3 y' - 3 y meet where y = 0 only
    fn decay() -> Self {
        Self::new(&[
            ((0, 0, 2), &[1]),
            ((0, 1, 1), &[6]),
            ((1, 0, 1), &[5]),
            ((0, 2, 0), &[9]),
            ((1, 1, 0), &[15]),
            ((2, 0, 0), &[6]),
        ])
    }
}

const LOW: Branch = Branch::Auto { reach: 1e-3 };

/// the planted walks of rule B: no double root on the branch
#[derive(Clone, Copy, Debug, PartialEq)]
enum Nd {
    /// Q-A, y = exp(x^2 / 2)
    QA,
    /// E, y = exp(x)
    EUp,
    /// D, y = exp(-x): |A0| = y
    Decay,
}

fn nd_eq(n: Nd) -> PolyEq {
    match n {
        Nd::QA => PolyEq::q(),
        Nd::EUp => PolyEq::e(),
        Nd::Decay => PolyEq::decay(),
    }
}

fn nd_exact<T: TestReal>(n: Nd, x: T) -> [T; 3] {
    match n {
        Nd::QA => exact::<T>(Br::QA, x),
        Nd::EUp => {
            let e = x.exp();
            [e, e, e]
        }
        Nd::Decay => {
            let e = (-x).exp();
            [e, -e, e]
        }
    }
}

/// the cases of rule B: (branch, end, hmax)
const NO_ROOT: [(Nd, f64, f64); 6] = [
    (Nd::QA, 3.0, 0.3),
    (Nd::QA, 3.0, 1e300),
    (Nd::EUp, 6.0, 0.3),
    (Nd::EUp, 6.0, 1e300),
    (Nd::Decay, 5.0, 0.3),
    (Nd::Decay, 5.0, 1e300),
];

/// a walk of a rule B case from x = 0: the result and its error against the closed form at the end
fn nd_walk<T: TestReal>(n: Nd, x1: f64, hmax: f64, mode: Branch, h_scale: f64) -> (WalkOut<T>, f64) {
    let eq = nd_eq(n);
    let mut o = opts::<T>(mode, hmax);
    o.h_scale = h_scale;
    let out = Walker::<T, _>::new(&eq, 0.0, nd_exact::<T>(n, T::zero()), o).run(x1, &[]);
    let err = rel_err(&out.y, &nd_exact::<T>(n, T::from_f64(out.x)));
    (out, err)
}

/// rule B on one case (dropped, and passing, where `Conserve` misses the closed form): both end, both within bar, `Auto`'s step count within 5 % of `Conserve`'s, no correction. The
/// relative difference of the step counts is returned.
fn auto_steps<T: TestReal>(n: Nd, x1: f64, hmax: f64, h_scale: f64) -> (Check, f64, bool) {
    let (c, ec) = nd_walk::<T>(n, x1, hmax, Branch::Conserve, 1.0);
    let (a, ea) = nd_walk::<T>(n, x1, hmax, Branch::AUTO, h_scale);
    let (p, ep) = nd_walk::<T>(n, x1, hmax, Branch::Project, 1.0);
    let b = bar::<T>();
    let ratio = a.steps as f64 / c.steps as f64 - 1.0;
    // a case that `Conserve` itself misses is not a case of the comparison: dropped and printed
    let dropped = c.stop != Stop::End || ec > b;
    let pass = dropped || (a.stop == Stop::End && ea <= b && ratio.abs() <= 0.05 && a.corrections == 0);
    let check = Check {
        pass,
        detail: format!(
            "{}{} {:?} to {} hmax {:e} h_scale {}: Conserve {} steps (err {:.1e}), Auto {} steps ({:+.2}%, {} corrections, err {:.1e}), \
             Project {} steps (err {:.1e}, stop {:?}), bar {:.1e}",
            if dropped { "(dropped: Conserve misses the closed form) " } else { "" },
            T::NAME,
            n,
            x1,
            hmax,
            h_scale,
            c.steps,
            ec,
            a.steps,
            100.0 * ratio,
            a.corrections,
            ea,
            p.steps,
            ep,
            p.stop,
            b
        ),
    };
    (check, ratio, dropped)
}

fn auto_steps_lane<T: TestReal>() {
    let mut bad = Vec::new();
    for (n, x1, hmax) in NO_ROOT {
        tally(&mut bad, auto_steps::<T>(n, x1, hmax, 1.0).0, false);
    }
    finish(bad);
}

/// rule A, and the corrections each cell took
fn auto_met_lane<T: TestReal>() {
    let mut bad = Vec::new();
    for br in BRANCHES {
        let c = closed_form::<T>(br, Branch::AUTO, Ctl::None);
        let k = run_case::<T>(br, Branch::AUTO, Ctl::None).out;
        println!(
            "{} {:?} Auto: {} corrections in {} steps",
            T::NAME,
            br,
            k.corrections,
            k.steps
        );
        tally(&mut bad, c, false);
    }
    for br in [Br::QB, Br::KA, Br::KB, Br::KC, Br::RA, Br::RB, Br::RC] {
        tally(&mut bad, crossings::<T>(br, Branch::AUTO, Ctl::None), false);
    }
    finish(bad);
}

/// the cells of rule A that a mode (with a control) fails against `recorded`'s set: K-B, R-B, R-D `closed_form` and K-B, R-B
/// `crossings`. Every cell is printed with what was declared; a cell that differs is returned.
fn fire_set<T: TestReal>(mode: Branch, ctl: Ctl) -> Vec<String> {
    let mut bad = Vec::new();
    let mut fired = 0;
    let mut line = |c: Check, want_fail: bool| {
        println!(
            "[{}] (declared {}) {}",
            if c.pass { "met" } else { "NOT MET" },
            if want_fail { "NOT MET" } else { "met" },
            c.detail
        );
        fired += usize::from(!c.pass);
        if c.pass == want_fail {
            bad.push(c.detail);
        }
    };
    for br in BRANCHES {
        line(closed_form::<T>(br, mode, ctl), recorded(br, Branch::Conserve));
    }
    for br in [Br::QB, Br::KA, Br::KB, Br::KC, Br::RA, Br::RB, Br::RC] {
        line(crossings::<T>(br, mode, ctl), matches!(br, Br::KB | Br::RB));
    }
    println!("{}: {} cells fail (declared 5)", T::NAME, fired);
    bad
}

/// rule C
fn auto_low_lane<T: TestReal>() {
    finish(fire_set::<T>(LOW, Ctl::None));
}

fn auto_cells(mode: Branch) -> Vec<(Br, Branch)> {
    BRANCHES.iter().map(|&br| (br, mode)).collect()
}

fn auto_digest<T: TestReal>(mode: Branch) -> (u64, u64) {
    digests::<T>(&auto_cells(mode), &[], &[], Poke::None)
}

/// the pinned digests of `AUTO` on the nine branches: [base, full] of `digests`, from run 2 and equal on the default, `portable` and
/// `+avx2,+fma` builds of an x86_64 machine (a regression pin of this implementation; aarch64 is the coordinator's to compare)
fn auto_pin<T: TestReal>() -> (u64, u64) {
    match T::NAME {
        "f64" => (0x82760bdc8ad8fd79, 0x9b52397bd0948894),
        "dd" => (0xeac3efdd0c5149a6, 0x3f3887e34d74c29f),
        _ => (0x28c74f1ffae6bc95, 0x760d92a146403304),
    }
}

/// rule D
fn auto_digests_lane<T: TestReal>() {
    let (conserve, project) = (auto_digest::<T>(Branch::Conserve), auto_digest::<T>(Branch::Project));
    let zero = auto_digest::<T>(Branch::Auto { reach: 0.0 });
    let auto = auto_digest::<T>(Branch::AUTO);
    println!("digest-auto {} {:016x} {:016x}", T::NAME, auto.0, auto.1);
    println!(
        "{}: Conserve {conserve:x?}, Project {project:x?}, Auto 0 {zero:x?}",
        T::NAME
    );
    assert_ne!(
        conserve,
        project,
        "{}: Conserve and Project have one digest: the identity below sees nothing",
        T::NAME
    );
    assert_eq!(zero, conserve, "{}: Auto 0 is not Conserve", T::NAME);
    assert_ne!(zero, project, "{}: Auto 0 is Project", T::NAME);
    assert_eq!(auto, auto_pin::<T>(), "{}: Auto digests {auto:x?}", T::NAME);
}

/// the bit patterns of the parts of `v`, so that a comparison sees the sign of a zero
fn part_bits<T: TestReal>(v: T) -> impl Iterator<Item = u64> {
    parts(v).into_iter().map(f64::to_bits)
}

/// the K-B walk of `eq` (every coefficient of N scaled): end state parts, steps, crossings' parts, corrections
fn kb_bits<T: TestReal, S: Coefficients<T>>(eq: &S, mode: Branch, ctl: Ctl) -> Vec<u64> {
    let mut w = Walker::<T, _>::new(eq, 0.0, exact::<T>(Br::KB, T::zero()), opts::<T>(mode, 0.3));
    #[cfg(feature = "mutate")]
    if let Ctl::Lib(c) = ctl {
        w.set_control(c);
    }
    let _ = ctl;
    let out = w.run(3.0, &CPS);
    let mut v = Vec::new();
    for y in out.y {
        v.extend(part_bits(y));
    }
    for k in &out.crossings {
        v.extend(part_bits(k.x));
    }
    v.extend([out.steps as u64, out.corrections as u64, out.stop as u8 as u64]);
    v
}

fn scaled(eq: &PolyEq, e: i32) -> RealEq {
    let s = pow2(e);
    RealEq {
        pat: eq.pat.clone(),
        polys: eq
            .polys
            .iter()
            .map(|p| p.iter().map(|&c| c as f64 * s).collect())
            .collect(),
    }
}

const SCALES: [i32; 4] = [-540, -100, 100, 520];

/// rule S
fn auto_scale_lane<T: TestReal>() {
    let eq = PolyEq::k();
    let base = kb_bits::<T, _>(&eq, Branch::AUTO, Ctl::None);
    assert!(base[base.len() - 2] > 0, "{}: Auto corrects nowhere on K-B", T::NAME);
    for e in SCALES {
        let v = kb_bits::<T, _>(&scaled(&eq, e), Branch::AUTO, Ctl::None);
        println!(
            "{} K-B N times 2^{e}: {} corrections (unscaled {}), bits equal {}",
            T::NAME,
            v[v.len() - 2],
            base[base.len() - 2],
            v == base
        );
        assert_eq!(
            v,
            base,
            "{}: Auto on K-B with N times 2^{e} is not the unscaled walk",
            T::NAME
        );
    }
}

macro_rules! lane_tests {
    ($f:ident, $a:ident, $b:ident, $c:ident) => {
        #[test]
        fn $a() {
            $f::<f64>();
        }
        #[test]
        fn $b() {
            $f::<DD>();
        }
        #[test]
        fn $c() {
            $f::<QD>();
        }
    };
}

lane_tests!(auto_met_lane, auto_met_f64, auto_met_dd, auto_met_qd);
lane_tests!(auto_steps_lane, auto_steps_f64, auto_steps_dd, auto_steps_qd);
lane_tests!(auto_low_lane, auto_low_reach_f64, auto_low_reach_dd, auto_low_reach_qd);
lane_tests!(auto_digests_lane, auto_digests_f64, auto_digests_dd, auto_digests_qd);
lane_tests!(auto_scale_lane, auto_scale_f64, auto_scale_dd, auto_scale_qd);

/// Control of rule B: `Auto` with every step halved fails it on every case (the step count about doubles)
fn auto_steps_fires<T: TestReal>() {
    for (n, x1, hmax) in NO_ROOT {
        let (c, ratio, dropped) = auto_steps::<T>(n, x1, hmax, 0.5);
        show(&c);
        if dropped {
            continue;
        }
        assert!(
            !c.pass && ratio > 0.05,
            "control h_scale 0.5 did not fire: {}",
            c.detail
        );
    }
}

#[test]
fn auto_steps_controls() {
    auto_steps_fires::<f64>();
    auto_steps_fires::<DD>();
    auto_steps_fires::<QD>();
}

/// Control of rule A: the wrong start, the wrong root and the wrong closed form fail on `Auto` as on the other modes
#[test]
fn auto_closed_form_controls() {
    for ctl in [Ctl::WrongStart, Ctl::SwitchMid, Ctl::WrongForm] {
        let c = closed_form::<DD>(Br::KA, Branch::AUTO, ctl);
        show(&c);
        assert!(!c.pass, "control {ctl:?} did not fire on Auto: {}", c.detail);
    }
}

#[test]
#[should_panic(expected = "Auto reach")]
fn auto_nan_reach_panics() {
    let o = opts::<f64>(Branch::Auto { reach: f64::NAN }, 0.3);
    let _ = Walker::<f64, _>::new(&PolyEq::q(), 0.0, [1.0, 0.0, 1.0], o);
}

#[test]
#[should_panic(expected = "Auto reach")]
fn auto_negative_reach_panics() {
    let o = opts::<f64>(Branch::Auto { reach: -1.0 }, 0.3);
    let _ = Walker::<f64, _>::new(&PolyEq::q(), 0.0, [1.0, 0.0, 1.0], o);
}

/// Rule X, report only: the double roots that `Conserve` meets, under `Auto`. For each lane and branch: the corrections of
/// `Auto` and `Project` in their steps, whether `Auto`'s end state, steps and crossings equal `Conserve`'s and `Project`'s bit
/// for bit, and the smallest |A0| / (largest |A0| so far) of `Conserve`'s step starts (a loop of `form`, `planned` and
/// `advance`, the walk of `run`).
fn closest<T: TestReal>(br: Br) -> f64 {
    let eq = eq_of(br);
    let mut w = Walker::<T, _>::new(&eq, 0.0, exact::<T>(br, T::zero()), opts::<T>(Branch::Conserve, 0.3));
    let targets = [0.5, 1.5, 3.0];
    let (mut ti, mut a0_ref, mut best) = (0, 0.0f64, f64::INFINITY);
    while w.x() < 3.0 {
        if w.form().is_err() {
            break;
        }
        let a = w.series().a0.to_f64().abs();
        a0_ref = a0_ref.max(a);
        best = best.min(a / a0_ref);
        match w.advance(w.planned(), targets[ti]) {
            Ok(adv) => ti += usize::from(adv.landed && ti + 1 < targets.len()),
            Err(_) => break,
        }
    }
    best
}

fn same_bits<T: TestReal>(a: &WalkOut<T>, b: &WalkOut<T>) -> bool {
    let bits = |o: &WalkOut<T>| {
        let mut v = Vec::new();
        for y in o.y {
            v.extend(part_bits(y));
        }
        for k in &o.crossings {
            v.extend(part_bits(k.x));
        }
        v.extend([o.steps as u64, o.stop as u8 as u64]);
        v
    };
    bits(a) == bits(b)
}

/// Control of the bitwise comparisons of rule S and `same_bits`: values that differ only in the sign of a zero compare
/// equal as numbers and differ as bits
#[test]
fn part_bits_see_the_sign_of_a_zero() {
    assert_eq!(parts(0.0f64), parts(-0.0f64));
    assert_ne!(
        part_bits(0.0f64).collect::<Vec<_>>(),
        part_bits(-0.0f64).collect::<Vec<_>>()
    );
}

fn auto_open_lane<T: TestReal>() {
    for br in [Br::QB, Br::KA, Br::KC, Br::RA, Br::RC, Br::KB, Br::RB, Br::RD, Br::QA] {
        let c = run_case::<T>(br, Branch::Conserve, Ctl::None).out;
        let a = run_case::<T>(br, Branch::AUTO, Ctl::None).out;
        let p = run_case::<T>(br, Branch::Project, Ctl::None).out;
        println!(
            "open {} {:?}: Auto {} corrections of {} steps ({:?}), Project {} of {}, Conserve {} steps ({:?}); Auto = Conserve bits {}, Auto = Project bits {}; closest |A0|/ref of Conserve {:.3e}",
            T::NAME,
            br,
            a.corrections,
            a.steps,
            a.stop,
            p.corrections,
            p.steps,
            c.steps,
            c.stop,
            same_bits(&a, &c),
            same_bits(&a, &p),
            closest::<T>(br)
        );
    }
}

lane_tests!(
    auto_open_lane,
    auto_open_question_f64,
    auto_open_question_dd,
    auto_open_question_qd
);

/// Report only: the decay D to x = 40, where |A0| = y falls by 4e-18 and the terms of N by exp(-80). The conserved residual of
/// N overtakes the terms, so `Conserve` and `Auto` (which corrects nowhere here) miss the closed form; `Project` does not,
/// except by a factor 1.5 against the bar in dd with no cap on the step.
fn auto_decay_long_lane<T: TestReal>() {
    for hmax in [0.3, 1e300] {
        let mut line = Vec::new();
        for mode in [Branch::Conserve, Branch::AUTO, Branch::Project] {
            let (o, e) = nd_walk::<T>(Nd::Decay, 40.0, hmax, mode, 1.0);
            line.push(format!(
                "{mode:?}: {} steps, {} corrections, stop {:?}, err {e:.1e}",
                o.steps, o.corrections, o.stop
            ));
        }
        println!(
            "decay-long {} hmax {hmax:e} (bar {:.1e}): {}",
            T::NAME,
            bar::<T>(),
            line.join("; ")
        );
    }
}

lane_tests!(
    auto_decay_long_lane,
    auto_decay_long_f64,
    auto_decay_long_dd,
    auto_decay_long_qd
);

/// Report only: the reaches of the grid, the cells of rule A met
fn auto_grid_lane<T: TestReal>() {
    for reach in [1e-3, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 64.0, f64::INFINITY] {
        let mode = Branch::Auto { reach };
        let cf = BRANCHES
            .iter()
            .filter(|&&br| closed_form::<T>(br, mode, Ctl::None).pass)
            .count();
        let cr = [Br::QB, Br::KA, Br::KB, Br::KC, Br::RA, Br::RB, Br::RC]
            .iter()
            .filter(|&&br| crossings::<T>(br, mode, Ctl::None).pass)
            .count();
        let worst = NO_ROOT
            .iter()
            .map(|&(n, x1, hmax)| {
                let (c, _) = nd_walk::<T>(n, x1, hmax, Branch::Conserve, 1.0);
                let (a, _) = nd_walk::<T>(n, x1, hmax, mode, 1.0);
                (a.steps as f64 / c.steps as f64 - 1.0).abs()
            })
            .fold(0.0, f64::max);
        println!(
            "grid {} reach {reach:e}: closed_form {cf}/9, crossings {cr}/7, worst step deviation on rule B {:.2}%",
            T::NAME,
            100.0 * worst
        );
    }
}

lane_tests!(auto_grid_lane, auto_grid_f64, auto_grid_dd, auto_grid_qd);

/// Report only: the folds (a fold is a double root; not part of rule B) under each mode
#[test]
fn auto_folds() {
    for which in [1, 2] {
        for mode in [Branch::Conserve, Branch::AUTO, Branch::Project] {
            show(&fold::<f64>(which, mode, Ctl::None));
            show(&fold::<DD>(which, mode, Ctl::None));
            show(&fold::<QD>(which, mode, Ctl::None));
        }
    }
}

/// Octo-double smoke, as `octo_double` is for `Project`: K-B on `Auto` with its two crossings
#[test]
fn auto_octo_double() {
    let mut bad = Vec::new();
    tally(&mut bad, closed_form::<OD>(Br::KB, Branch::AUTO, Ctl::None), false);
    tally(&mut bad, crossings::<OD>(Br::KB, Branch::AUTO, Ctl::None), false);
    finish(bad);
}

#[cfg(feature = "mutate")]
mod auto_controls {
    use super::*;

    /// Control of rule S: with the quadratic of A0 formed from the coefficients as they are, a1^2 overflows at 2^520 and flushes
    /// to zero at 2^-540: the walk differs from the unscaled one there, and not at 2^-100 and 2^100
    fn raw_quad_fires<T: TestReal>() {
        let eq = PolyEq::k();
        let l = Ctl::Lib(ImplicitControl::AutoRawQuad);
        let base = kb_bits::<T, _>(&eq, Branch::AUTO, Ctl::None);
        for e in SCALES {
            let v = kb_bits::<T, _>(&scaled(&eq, e), Branch::AUTO, l);
            let want_differ = e == 520 || e == -540;
            println!(
                "{} AutoRawQuad, N times 2^{e}: bits equal the unscaled Auto walk {} (declared {})",
                T::NAME,
                v == base,
                !want_differ
            );
            assert_eq!(v != base, want_differ, "{}: AutoRawQuad at 2^{e}", T::NAME);
        }
    }

    #[test]
    fn auto_raw_quad_fires() {
        raw_quad_fires::<f64>();
        raw_quad_fires::<DD>();
        raw_quad_fires::<QD>();
    }

    /// Control C5: the correction lost (the series not formed again) fails the cells of rule C and no other
    fn no_reform_lane<T: TestReal>() {
        finish(fire_set::<T>(Branch::AUTO, Ctl::Lib(ImplicitControl::AutoNoReform)));
    }

    lane_tests!(no_reform_lane, auto_no_reform_f64, auto_no_reform_dd, auto_no_reform_qd);
}

/// Report only (A3): the steps of `Conserve` around each crossing: the start `x_s` of the step that contains it, the step taken
/// `h` and the distance `D = x* - x_s`, and for the crossings that stop the walk (K-B and R-B at sqrt 3) the last start
/// before it. Declared: h / D >= 1 where the crossing is passed, h / D < 1 where the walk stalls.
fn crossing_steps<T: TestReal>(br: Br) {
    let eq = eq_of(br);
    let mut w = Walker::<T, _>::new(&eq, 0.0, exact::<T>(br, T::zero()), opts::<T>(Branch::Conserve, 0.3));
    let targets = [0.5, 1.5, 3.0];
    let (mut ti, mut steps) = (0, Vec::new());
    while w.x() < 3.0 {
        let x = w.x();
        if w.form().is_err() {
            break;
        }
        let h = w.planned();
        match w.advance(h, targets[ti]) {
            Ok(adv) => {
                ti += usize::from(adv.landed && ti + 1 < targets.len());
                steps.push((x, w.x() - x));
            }
            Err(_) => {
                steps.push((x, h));
                break;
            }
        }
    }
    for xs in crossing_list::<T>(br) {
        let xs = xs.to_f64();
        let passed = steps.iter().find(|&&(x, h)| x < xs && xs <= x + h);
        let line = match passed {
            Some(&(x, h)) => format!(
                "passed by the step from {x:.6} of {h:.4e}: D {:.4e}, h / D {:.3}",
                xs - x,
                h / (xs - x)
            ),
            None => {
                let &(x, h) = steps.last().unwrap();
                format!(
                    "not passed; the last start {x:.12} has D {:.4e}, planned h {h:.4e}, h / D {:.3}",
                    xs - x,
                    h / (xs - x)
                )
            }
        };
        println!("crossing-step {} {:?} x* {xs:.6}: {line}", T::NAME, br);
    }
}

fn auto_open_steps_lane<T: TestReal>() {
    for br in [Br::QB, Br::KA, Br::KC, Br::RA, Br::RC, Br::KB, Br::RB] {
        crossing_steps::<T>(br);
    }
}

lane_tests!(
    auto_open_steps_lane,
    auto_open_steps_f64,
    auto_open_steps_dd,
    auto_open_steps_qd
);
