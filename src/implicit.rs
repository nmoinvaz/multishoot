//! Taylor steps for an implicit second-order ODE `N(x, y, y', y'') = 0`, a polynomial in y'', with the root branch tracked
//! by continuity and the places where `dN/dy''` vanishes reported.
//!
//! `N = sum_g A_g(x) y^a y'^b y''^c`: the caller gives the monomials (a, b, c) and, at the start x0 of each step, the Taylor
//! coefficients of every A_g about x0 ([`Coefficients`]); the library knows nothing of any one problem. About x0 the fields
//! are series in `s = (x - x0) / l`, l a power of two. Order k >= 1 of N is set to zero and solved for the coefficient
//! `y''_k`, which enters it linearly with the factor `A0 = dN/dy''` at the order-0 values: `y''_k = -N_k / A0`, one division
//! per step ([`Recursion`]). `y_k` and `y'_k` follow from `y'_(k-1)` and `y''_(k-1)`. Order 0 of N is not imposed, so N is
//! constant along the flow and the data's `N = 0` carries through.
//!
//! The branch is chosen once, by the data (y, y', y'') at the start, and carried: no root is ever re-selected by its
//! order among the roots. [`Branch::Project`] makes one Newton correction of y'' at each step's start,
//! [`Branch::Conserve`] none. Two branches can be confused only where roots meet, which is where `A0 = 0`, and there the
//! walk reports: a step that starts at `A0 = 0` is [`Stop::ZeroPivot`], one that starts with `|A0| <= pivot_abs` is
//! [`Stop::Pivot`] with an estimate of the zero of A0 ([`Zero`], none where A0's series has no slope, `beta` is not
//! a positive normal number or the zero is not a finite coordinate), and a sign change of A0 between two step starts, as
//! the first `form` at each reads it, is a [`Crossing`]: the walk steps over it and, where A0's series in the step brackets
//! a zero and the bracket closes, locates it (`located`), else the crossing's `x` is the step's start and not a zero. A
//! crossing says nothing of the multiplicity of the root of N in y'' there: for `N = z^3 - x z` on the branch `z = 0`,
//! `A0 = -x` changes sign at `x = 0`. Inside a step A0 is read at [`WalkOpts::step_samples`] interior points, so that a step
//! across two zeros, ending with the sign it started with, reports both. A pair of zeros with no point between them is not
//! seen, and one closer than `1 / (step_samples + 1)` of the step may not be. The default is 0, so a step across two zeros
//! reports none.
//!
//! Near a double root of N in y'' use [`Branch::Project`], or [`Branch::Auto`] to take `Conserve`'s steps away from it;
//! `Conserve` turns the crossing into an avoided one (see [`Branch`]).
//!
//! The scalar is [`Scalar`]: `f64`, double-, quad- and octo-double, and a field of any lane (`Fl<T, 1>`, with duals).
//! A walk ([`Walker`]) plans each step by multishoot's rule ([`Plan`], [`crate::taylor::step_from_norms`]) on the largest
//! coefficients of orders kt - 1 and kt, relative to each field's own size by default, and sums the series by Horner's rule.
use crate::bits::{ilog2, pow2, powi};
use crate::lane::Lane;
use crate::taylor::{step_from_norms, Plan};
use multidouble::dd::{pow2_near, DD};
use multidouble::field::Fl;
use multidouble::od::OD;
use multidouble::qd::QD;
use multidouble::real::Real as MdReal;
use std::fmt::Debug;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// The monomial `y^a y'^b y''^c`
pub type Mono = (usize, usize, usize);

/// The numbers a recursion runs on
pub trait Scalar:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self>
{
    fn zero() -> Self;
    fn one() -> Self;
    /// an `f64`, exactly
    fn from_f64(x: f64) -> Self;
    /// a double-double, exactly (rounded in `f64`)
    fn from_dd(x: DD) -> Self;
    /// times an `f64`, exact for a power of two
    fn mulf(self, s: f64) -> Self;
    /// rounded to double-double and back: the identity on `f64`, double-double and the lanes' fields (a control's tool)
    fn round_dd(self) -> Self;
    /// whether the leading part is finite
    fn is_finite(self) -> bool;
    /// `sum_(j = 0..=k) a[j] b[k - j]`, the Cauchy product's coefficient. The default is the plain sum of products; the
    /// multi-double scalars and the lanes' fields accumulate in multidouble's dot accumulators (`Lane::acc`), as
    /// `field::cs` does, which keeps the rounding of a sum that cancels (as the orders of N do) below the plain sum's.
    fn cauchy(a: &[Self], b: &[Self], k: usize) -> Self {
        plain_cauchy(a, b, k)
    }
}

/// The scalars of a walk: a number with a leading `f64` and a unit roundoff
pub trait Real: Scalar + Debug + Send + Sync + 'static {
    /// the unit roundoff
    const EPS: f64;
    /// the leading part
    fn to_f64(self) -> f64;
}

impl Scalar for f64 {
    fn zero() -> f64 {
        <f64 as MdReal>::ZERO
    }
    fn one() -> f64 {
        <f64 as MdReal>::ONE
    }
    fn from_f64(x: f64) -> f64 {
        <f64 as MdReal>::from_f64(x)
    }
    fn from_dd(x: DD) -> f64 {
        <f64 as MdReal>::from_dd(x)
    }
    fn mulf(self, s: f64) -> f64 {
        MdReal::mul_f(self, s)
    }
    fn round_dd(self) -> f64 {
        self
    }
    fn is_finite(self) -> bool {
        MdReal::is_finite(self)
    }
    fn cauchy(a: &[f64], b: &[f64], k: usize) -> f64 {
        <f64 as MdReal>::cauchy(a, b, k)
    }
}

/// the multi-double scalars through multidouble's `real::Real`
macro_rules! scalar_multidouble {
    ($t:ty, $from_dd:expr, $to_dd:expr) => {
        impl Scalar for $t {
            fn zero() -> $t {
                <$t as MdReal>::ZERO
            }
            fn one() -> $t {
                <$t as MdReal>::ONE
            }
            fn from_f64(x: f64) -> $t {
                <$t as MdReal>::from_f64(x)
            }
            fn from_dd(x: DD) -> $t {
                <$t as MdReal>::from_dd(x)
            }
            fn mulf(self, s: f64) -> $t {
                MdReal::mul_f(self, s)
            }
            fn round_dd(self) -> $t {
                $from_dd($to_dd(self))
            }
            fn is_finite(self) -> bool {
                MdReal::is_finite(self)
            }
            fn cauchy(a: &[$t], b: &[$t], k: usize) -> $t {
                <$t as MdReal>::cauchy(a, b, k)
            }
        }
    };
}

scalar_multidouble!(DD, |x| x, |x| x);
scalar_multidouble!(QD, QD::from_dd, QD::to_dd);
scalar_multidouble!(OD, OD::from_dd, OD::to_dd);

/// every scalar that is also a number type of multidouble's `real::Real`, with its `ROUNDOFF` as the unit roundoff. A
/// field of a lane (`Fl<T, 1>`) is a [`Scalar`] only: it is no `real::Real`, so that `Scalar` itself keeps its
/// impls for the field and the four number types, which a blanket impl over `real::Real` would make overlap.
impl<T: Scalar + MdReal> Real for T {
    const EPS: f64 = T::ROUNDOFF;
    fn to_f64(self) -> f64 {
        MdReal::to_f64(self)
    }
}

impl<T: Lane> Scalar for Fl<T, 1> {
    fn zero() -> Self {
        Fl::zero()
    }
    fn one() -> Self {
        Fl::splat(DD::ONE)
    }
    fn from_f64(x: f64) -> Self {
        Fl::splat(DD::from_f64(x))
    }
    fn from_dd(x: DD) -> Self {
        Fl::splat(x)
    }
    fn mulf(self, s: f64) -> Self {
        Fl::mulf(self, s)
    }
    fn round_dd(self) -> Self {
        self
    }
    fn is_finite(self) -> bool {
        self.0[0].val().lane(0).to_f64().is_finite()
    }
    fn cauchy(a: &[Self], b: &[Self], k: usize) -> Self {
        multidouble::field::cs(a, b, k)
    }
}

/// The Taylor coefficients about x0 of one A_g: `c[..n]` are those that may be nonzero (`n <= c.len()`), the rest of `c`
/// is scratch
#[derive(Clone, Debug)]
pub struct Entry<T> {
    pub n: usize,
    pub c: Vec<T>,
}

/// The jets of the coefficients A_g about a step's start, one entry per monomial of the pattern
#[derive(Clone, Debug)]
pub struct Jets<T> {
    pub ent: Vec<Entry<T>>,
}

impl<T: Scalar> Jets<T> {
    /// jets of `groups` coefficients with room for `kt + 1` coefficients each, all zero
    pub fn new(groups: usize, kt: usize) -> Self {
        Jets {
            ent: (0..groups)
                .map(|_| Entry {
                    n: 0,
                    c: vec![T::zero(); kt + 1],
                })
                .collect(),
        }
    }
}

/// The problem's side: the monomials of N and the Taylor coefficients of their factors A_g(x) about any point
pub trait Coefficients<T: Scalar> {
    /// the monomials (a, b, c) of `N = sum_g A_g(x) y^a y'^b y''^c`, each once, fixed for the source; at least one has c >= 1
    fn pattern(&self) -> Vec<Mono>;
    /// `A_g(x0 + h) = sum_j out.ent[g].c[j] h^j`, g in the order of `pattern`: set `c[..n]` and `n` of every entry
    /// (`n <= kt + 1`; the entries past `n` are taken as zero)
    fn jets(&self, x0: f64, kt: usize, out: &mut Jets<T>);
}

/// The coefficients of `p(x0 + h)` for `p(x) = sum_m poly[m] x^m`, in the scalar's precision, into `out[..poly.len()]`:
/// `out[j] = sum_(m >= j) poly[m] C(m, j) x0^(m - j)`. Binomials are exact in `f64` up to degree 56. An empty `poly` writes
/// nothing.
pub fn taylor_shift<T: Scalar>(poly: &[T], x0: f64, out: &mut [T]) {
    shift(poly, x0, out, true)
}

/// [`taylor_shift`] under a control (feature `mutate`)
#[cfg(feature = "mutate")]
pub fn taylor_shift_with<T: Scalar>(poly: &[T], x0: f64, out: &mut [T], control: ImplicitControl) {
    shift(poly, x0, out, control != ImplicitControl::EmptyShift)
}

fn shift<T: Scalar>(poly: &[T], x0: f64, out: &mut [T], empty_returns: bool) {
    if empty_returns && poly.is_empty() {
        return;
    }
    let deg = poly.len().saturating_sub(1);
    const MAX_DEGREE: usize = 56;
    assert!(deg <= MAX_DEGREE, "taylor_shift: degree {deg} > {MAX_DEGREE}");
    assert!(
        out.len() >= poly.len(),
        "taylor_shift: out holds {} < {}",
        out.len(),
        poly.len()
    );
    if x0 == 0.0 {
        // the binomial times a zero power would be 0 * inf where a coefficient is within a factor of deg of overflow
        out[..poly.len()].copy_from_slice(poly);
        return;
    }
    let mut pw = Vec::with_capacity(deg + 1);
    pw.push(T::one());
    for i in 1..=deg {
        pw.push(pw[i - 1] * T::from_f64(x0));
    }
    for o in out.iter_mut().take(poly.len()) {
        *o = T::zero();
    }
    // Update Pascal's row from the right so each sum reads the previous row.
    let mut row = [1u64; MAX_DEGREE + 1];
    for m in 0..=deg {
        for j in (1..m).rev() {
            row[j] += row[j - 1];
        }
        for (j, &b) in row[..=m].iter().enumerate() {
            out[j] = out[j] + poly[m] * T::from_f64(b as f64) * pw[m - j];
        }
    }
}

/// A deliberate error of the recursion or the walk (feature `mutate`): each of the planted checks is run once with one of
/// these and must fail
#[cfg(feature = "mutate")]
pub use crate::control::ImplicitControl;

/// `sum_(j = 0..=k) a[j] b[k - j]` by the plain sum of products
fn plain_cauchy<T: Scalar>(a: &[T], b: &[T], k: usize) -> T {
    let mut s = a[0] * b[k];
    for j in 1..=k {
        s = s + a[j] * b[k - j];
    }
    s
}

/// `x * base^n`, with `base^n` applied in pieces that stay normal in `f64` where it does not: the pieces move `x` the
/// same way, so none leaves the range that `x` and the product are in
fn mul_pow<T: Scalar>(x: T, base: f64, n: usize) -> T {
    let f = powi(base, n as u32);
    if n <= 1 || f.is_normal() {
        x.mulf(f)
    } else {
        mul_pow(mul_pow(x, base, n / 2), base, n - n / 2)
    }
}

/// `v 2^e`, in pieces that stay in range where the product does
fn scale_exp<T: Scalar>(v: T, e: i64) -> T {
    match e {
        0 => v,
        1.. => mul_pow(v, 2.0, e as usize),
        _ => mul_pow(v, 0.5, e.unsigned_abs() as usize),
    }
}

/// `v` without the power of two of its leading part: `(n, e)` with `v = n 2^e` and `|n|` in [1, 2), exactly. A zero or a
/// leading part that is not finite is returned as it is, with `e = 0`.
fn unit_scale<T: Real>(v: T) -> (T, i32) {
    let a = v.to_f64().abs();
    if a == 0.0 || !a.is_finite() {
        return (v, 0);
    }
    let e = ilog2(a);
    (scale_exp(v, -(e as i64)), e)
}

/// `2 a0 a2 / a1^2` formed as the product of two quotients of significands and a power of two, in range wherever the
/// result is
fn quotient_rho<T: Real>(a0: T, a1: T, a2: T) -> T {
    let ((n0, e0), (n1, e1), (n2, e2)) = (unit_scale(a0), unit_scale(a1), unit_scale(a2));
    scale_exp(((n0 / n1) * (n2 / n1)).mulf(2.0), (e0 + e2 - 2 * e1) as i64)
}

/// The series of one step: the fields in `s = (x - x0) / l` to order kt, and `A0 = dN/dy''` at order 0
#[derive(Clone, Debug)]
pub struct Series<T> {
    /// `c[f][k]`, f = y, y', y''; k = 0..=kt (entries kt + 1 and beyond are scratch)
    pub c: [Vec<T>; 3],
    /// the scale of the step variable
    pub l: f64,
    /// `dN/dy''` at the step's start, from the data in `c[.][0]`
    pub a0: T,
}

/// Where a monomial's `y^a y'^b` series is held
#[derive(Clone, Copy, Debug)]
enum Base {
    Unit,
    P0(usize),
    P1(usize),
    Pair(usize),
}

/// The Taylor recursion of the implicit equation about one point, with its work arrays kept between steps
#[derive(Clone, Debug)]
pub struct Recursion<T: Scalar> {
    pat: Vec<Mono>,
    kt: usize,
    amax: usize,
    bmax: usize,
    cmax: usize,
    base: Vec<Base>,
    pair_keys: Vec<(usize, usize)>,
    /// 1 / k, k = 0..=kt + 1 (index 0 unused)
    rk: Vec<T>,
    pw0: Vec<Vec<T>>,
    pw1: Vec<Vec<T>>,
    pw2: Vec<Vec<T>>,
    unit: Vec<T>,
    pairs: Vec<Vec<T>>,
    q: Vec<Vec<T>>,
    ex: Vec<Vec<T>>,
    nex: Vec<usize>,
    /// the series formed by the last [`Recursion::form`]
    pub series: Series<T>,
    #[cfg(feature = "mutate")]
    control: ImplicitControl,
}

impl<T: Scalar> Recursion<T> {
    /// A recursion of order `kt >= 1` for the monomials of `pattern`.
    ///
    /// # Panics
    /// `kt = 0`, a monomial twice, or no monomial with c >= 1.
    pub fn new(pattern: &[Mono], kt: usize) -> Self {
        assert!(kt >= 1, "Recursion::new: order kt = 0");
        for (i, p) in pattern.iter().enumerate() {
            assert!(!pattern[..i].contains(p), "Recursion::new: monomial {p:?} twice");
        }
        assert!(
            pattern.iter().any(|&(_, _, c)| c >= 1),
            "Recursion::new: no monomial with c >= 1"
        );
        let amax = pattern.iter().map(|m| m.0).max().unwrap();
        let bmax = pattern.iter().map(|m| m.1).max().unwrap();
        let cmax = pattern.iter().map(|m| m.2).max().unwrap();
        let len = kt + 2;
        let z = || vec![T::zero(); len];
        let mut pair_keys: Vec<(usize, usize)> = Vec::new();
        let mut base = Vec::new();
        for &(a, b, _) in pattern {
            base.push(match (a, b) {
                (0, 0) => Base::Unit,
                (a, 0) => Base::P0(a),
                (0, b) => Base::P1(b),
                (a, b) => {
                    let i = pair_keys.iter().position(|&k| k == (a, b)).unwrap_or_else(|| {
                        pair_keys.push((a, b));
                        pair_keys.len() - 1
                    });
                    Base::Pair(i)
                }
            });
        }
        let mut unit = z();
        unit[0] = T::one();
        let mut rk = vec![T::zero(); kt + 2];
        for (k, r) in rk.iter_mut().enumerate().skip(1) {
            *r = T::one() / T::from_f64(k as f64);
        }
        Recursion {
            pat: pattern.to_vec(),
            kt,
            amax,
            bmax,
            cmax,
            base,
            pairs: pair_keys.iter().map(|_| z()).collect(),
            pair_keys,
            rk,
            pw0: (0..=amax).map(|_| z()).collect(),
            pw1: (0..=bmax).map(|_| z()).collect(),
            pw2: (0..=cmax.max(1)).map(|_| z()).collect(),
            unit,
            q: pattern.iter().map(|m| if m.2 > 0 { z() } else { Vec::new() }).collect(),
            ex: pattern.iter().map(|_| z()).collect(),
            nex: vec![0; pattern.len()],
            series: Series {
                c: [z(), z(), z()],
                l: 1.0,
                a0: T::zero(),
            },
            #[cfg(feature = "mutate")]
            control: ImplicitControl::None,
        }
    }

    /// the order kt
    pub fn kt(&self) -> usize {
        self.kt
    }

    /// the monomials, in the order of the jets
    pub fn pattern(&self) -> &[Mono] {
        &self.pat
    }

    #[cfg(feature = "mutate")]
    pub fn set_control(&mut self, c: ImplicitControl) {
        self.control = c;
    }

    fn base_of(&self, g: usize) -> &[T] {
        match self.base[g] {
            Base::Unit => &self.unit,
            Base::P0(a) => &self.pw0[a],
            Base::P1(b) => &self.pw1[b],
            Base::Pair(i) => &self.pairs[i],
        }
    }

    /// orders k of the powers, the products and the y'' power products, with `y''_k` as it stands (zero for k >= 1)
    fn partial(&mut self, k: usize) {
        for a in 1..=self.amax {
            self.pw0[a][k] = if a == 1 {
                self.series.c[0][k]
            } else {
                T::cauchy(&self.pw0[a - 1], &self.series.c[0], k)
            };
        }
        for b in 1..=self.bmax {
            self.pw1[b][k] = if b == 1 {
                self.series.c[1][k]
            } else {
                T::cauchy(&self.pw1[b - 1], &self.series.c[1], k)
            };
        }
        self.pw2[1][k] = self.series.c[2][k];
        for c in 2..=self.cmax {
            let v = T::cauchy(&self.pw2[c - 1], &self.series.c[2], k);
            self.pw2[c][k] = v;
        }
        for i in 0..self.pair_keys.len() {
            let (a, b) = self.pair_keys[i];
            let v = T::cauchy(&self.pw0[a], &self.pw1[b], k);
            self.pairs[i][k] = v;
        }
        for g in 0..self.pat.len() {
            let c = self.pat[g].2;
            if c > 0 {
                let v = T::cauchy(self.base_of(g), &self.pw2[c], k);
                self.q[g][k] = v;
            }
        }
    }

    /// order k of N from the current series
    fn n_order(&self, k: usize) -> T {
        let mut r = T::zero();
        for g in 0..self.pat.len() {
            let src: &[T] = if self.pat[g].2 > 0 { &self.q[g] } else { self.base_of(g) };
            let n = self.nex[g].min(k + 1);
            if n == 1 {
                r = r + src[k] * self.ex[g][0];
            } else if n > 1 {
                let terms = &src[k + 1 - n..=k];
                for (&x, &a) in terms.iter().rev().zip(&self.ex[g][..n]) {
                    r = r + x * a;
                }
            }
        }
        r
    }

    /// `dN/dy''` at order 0
    fn a0(&self) -> T {
        let mut a0 = T::zero();
        for g in 0..self.pat.len() {
            let c = self.pat[g].2;
            if c == 0 || self.nex[g] == 0 {
                continue;
            }
            let pc = if c == 1 { T::one() } else { self.pw2[c - 1][0] };
            a0 = a0 + (self.base_of(g)[0] * pc * self.ex[g][0]).mulf(c as f64);
        }
        a0
    }

    /// set `y''_k = dk` and add the part of the y'' powers and their products that holds it
    fn fix(&mut self, k: usize, dk: T, corr: &mut [T]) {
        self.series.c[2][k] = dk;
        let y0 = self.series.c[2][0];
        // d(y''^c)_k / d y''_k = c y''_0^(c - 1)
        let mut t = dk;
        corr[1] = dk;
        for (c, cc) in corr.iter_mut().enumerate().skip(2) {
            t = t * y0;
            *cc = t.mulf(c as f64);
        }
        self.pw2[1][k] = dk;
        for (c, &cc) in corr.iter().enumerate().skip(2) {
            self.pw2[c][k] = self.pw2[c][k] + cc;
        }
        for g in 0..self.pat.len() {
            let c = self.pat[g].2;
            if c > 0 {
                let b0 = self.base_of(g)[0];
                self.q[g][k] = self.q[g][k] + b0 * corr[c];
            }
        }
    }

    /// Taylor coefficients 1..=kt of (y, y', y'') in `s = (x - x0) / l` from the data `y0` and the jets of the coefficients
    /// about x0 (`l` a power of two, so the scaling of the jets is exact, and `l^j` is applied in pieces where it is not an
    /// `f64`). Returns the series; `a0` is zero or not finite
    /// where the division fails, and the coefficients are then not finite.
    pub fn form(&mut self, jets: &Jets<T>, l: f64, y0: [T; 3]) -> &Series<T> {
        let kt = self.kt;
        assert_eq!(
            jets.ent.len(),
            self.pat.len(),
            "Recursion::form: {} jets for {} monomials",
            jets.ent.len(),
            self.pat.len()
        );
        #[cfg(feature = "mutate")]
        let plain = self.control == ImplicitControl::PlainScale;
        #[cfg(not(feature = "mutate"))]
        let plain = false;
        let mut lp = 1.0f64;
        let mut lps = vec![1.0f64; kt + 2];
        for v in lps.iter_mut().skip(1) {
            lp *= l;
            *v = lp;
        }
        for g in 0..self.pat.len() {
            let n = jets.ent[g].n.min(kt + 1).min(jets.ent[g].c.len());
            self.nex[g] = n;
            for (j, e) in self.ex[g].iter_mut().enumerate().take(n) {
                let c = jets.ent[g].c[j];
                // `l^j` itself may underflow or overflow where `c l^j` does not
                *e = if j == 0 {
                    c
                } else if plain || lps[j].is_normal() {
                    c.mulf(lps[j])
                } else {
                    mul_pow(c, l, j)
                };
            }
        }
        for (cf, &y) in self.series.c.iter_mut().zip(y0.iter()) {
            for v in cf.iter_mut() {
                *v = T::zero();
            }
            cf[0] = y;
        }
        self.series.l = l;
        for v in self
            .pw0
            .iter_mut()
            .chain(self.pw1.iter_mut())
            .chain(self.pw2.iter_mut())
            .chain(self.pairs.iter_mut())
        {
            for e in v.iter_mut() {
                *e = T::zero();
            }
        }
        for v in self.q.iter_mut() {
            for e in v.iter_mut() {
                *e = T::zero();
            }
        }
        self.pw0[0][0] = T::one();
        self.pw1[0][0] = T::one();
        self.pw2[0][0] = T::one();
        self.partial(0);
        let a0 = self.a0();
        self.series.a0 = a0;
        #[allow(unused_mut)]
        let mut inv = T::one() / a0;
        #[cfg(feature = "mutate")]
        if self.control == ImplicitControl::RecipDD {
            inv = inv.round_dd();
        }
        // a pivot so small that its reciprocal overflows divides instead, once per order
        #[cfg(feature = "mutate")]
        let cached = inv.is_finite() || self.control == ImplicitControl::PlainReciprocal;
        #[cfg(not(feature = "mutate"))]
        let cached = inv.is_finite();
        let mut corr = vec![T::zero(); self.cmax + 1];
        for k in 1..=kt {
            #[allow(unused_mut)]
            let mut ik = self.rk[k].mulf(l);
            #[cfg(feature = "mutate")]
            if self.control == ImplicitControl::RecipDD {
                ik = ik.round_dd();
            }
            self.series.c[0][k] = self.series.c[1][k - 1] * ik;
            self.series.c[1][k] = self.series.c[2][k - 1] * ik;
            self.series.c[2][k] = T::zero();
            self.partial(k);
            let r = self.n_order(k);
            #[allow(unused_mut)]
            let mut dk = if cached { -(r * inv) } else { -(r / a0) };
            #[cfg(feature = "mutate")]
            if self.control == ImplicitControl::SkipOrder(k) {
                dk = T::zero();
            }
            self.fix(k, dk, &mut corr);
        }
        &self.series
    }

    /// Orders 0..=nmax of `A0 = dN/dy''` along the branch, in `s`, from the series formed last (`nmax <= kt`):
    /// `sum_g c A_g y^a y'^b y''^(c - 1)`.
    pub fn a0_series(&self, nmax: usize) -> Vec<T> {
        assert!(nmax <= self.kt, "a0_series: order {nmax} > kt = {}", self.kt);
        let mut out = vec![T::zero(); nmax + 1];
        for g in 0..self.pat.len() {
            let c = self.pat[g].2;
            if c == 0 || self.nex[g] == 0 {
                continue;
            }
            let low: &[T] = &self.pw2[c - 1];
            let base = self.base_of(g);
            for (k, o) in out.iter_mut().enumerate() {
                let mut t = T::zero();
                // (ex * base * y''^(c-1))_k as the double Cauchy sum
                for (j, &e) in self.ex[g].iter().enumerate().take(self.nex[g].min(k + 1)) {
                    t = t + T::cauchy(base, low, k - j) * e;
                }
                *o = *o + t.mulf(c as f64);
            }
        }
        out
    }
}

/// How the walk keeps the state on its branch at each step's start.
///
/// Which one near a double root of N in y'' (where the branch meets another root and `A0 = 0`): `Project`. `Conserve`
/// keeps N at its start value, a rounding eps and not 0, and for N = eps a double root is two roots: the analytic
/// branch becomes an avoided crossing (or a fold). A Taylor series about a point at distance d from the crossing then
/// has radius about d, the planner's steps shrink toward it and the walk ends with [`Stop::Tiny`], or it follows the
/// other branch. `Project` makes one Newton correction at each step's start, which reduces the residual of N when the
/// state is near the branch and so may let the walk cross. It is one correction, not a projection onto N = 0 (for
/// `N = y''^2 - 1` at `y'' = 2` it gives `y'' = 1.25`, where N is still 0.5625), and a residual that stays nonzero, at
/// roundoff too, can give an avoided crossing (for `N = z^2 - x^2` the level `N = eps > 0` has the branch
/// `z = sqrt(x^2 + eps)`, which does not cross zero): it promises neither a zero of N nor a crossing. Where the start
/// is on the branch to roundoff (N small against `A0`) and `|A0|` stays away from 0, both give the branch to roundoff;
/// `Conserve` is then the cheaper (no evaluation of N per step) and its drift of N is bounded by the roundoff of the
/// steps (`WalkOut::n_rel_max`). `Auto` is `Conserve` there and `Project` where a step approaches a zero of A0.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Branch {
    /// one Newton correction of y'': `y'' -= N / A0` at the values of the state
    Project,
    /// none: the recursion keeps N constant along the flow
    Conserve,
    /// `Conserve`, except at a step start where the step approaches a zero of A0: with `hs` the planned step in the
    /// step variable, A0's series in the step `a0 + a1 s + a2 s^2` has a real root `s_r` ahead with
    /// `0 < dir s_r <= reach hs` (`dir` is the walk's direction). There y'' is corrected once, as `Project` does, and
    /// the series is formed again from the corrected state. `reach` is in planned steps, so the rule has no scale of N,
    /// of x or of the number type in it.
    ///
    /// A level `N = eps` of a double root splits it into an avoided crossing whose singular pair of the branch lies
    /// next to the crossing: the series radius is about the distance to it, and a `Conserve` step stops short of the
    /// crossing, then every step shortens (see above). Once N is corrected to about eps squared the singular part of
    /// the series is below the tolerance and the planner takes the whole step across. That has to happen at the start
    /// of the step before, when |A0| is still far from 0, which is why the rule looks ahead along A0's series and not
    /// at |A0|. [`Branch::AUTO`] has `reach` 4. `reach = 0` is `Conserve`, bit for bit. A `reach` that is NaN or
    /// negative panics in [`Walker::new`].
    ///
    /// A start that is formed again costs a second Taylor recursion, so a step that triggers costs about two `Project`
    /// steps and any other a `Conserve` step ([`WalkOut::corrections`] counts the triggers). There is no hysteresis:
    /// either mode is valid at any A0. A start whose A0 is exactly 0 is [`Stop::ZeroPivot`], as under every mode.
    /// The direction is that of the last [`Walker::run`] or [`Walker::advance`] (forward until the first of them).
    Auto { reach: f64 },
}

impl Branch {
    /// the `reach` of [`Branch::AUTO`], in planned steps
    pub const AUTO_REACH: f64 = 4.0;
    /// `Auto` with `reach` [`Branch::AUTO_REACH`]
    pub const AUTO: Branch = Branch::Auto {
        reach: Branch::AUTO_REACH,
    };
}

/// What the step planner compares with the tolerance
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepNorm {
    /// each field's coefficients divided by the field's |c_0| (by 1 where c_0 = 0)
    Rel,
    /// the coefficients as they are
    Abs,
}

/// The settings of a walk
#[derive(Clone, Debug)]
pub struct WalkOpts {
    /// order, tolerance on the last two terms, largest step (x units)
    pub plan: Plan,
    pub branch: Branch,
    pub norm: StepNorm,
    /// every planned step is multiplied by this (0.5 halves every step)
    pub h_scale: f64,
    /// a step shorter than `tiny * max(|x|, 1e-6)` stops the walk ([`Stop::Tiny`])
    pub tiny: f64,
    pub max_steps: usize,
    /// a step that starts with `|A0| <= pivot_abs` stops the walk ([`Stop::Pivot`]); 0 stops at `A0 = 0` only
    pub pivot_abs: f64,
    /// a step whose start has `|N| / sum |terms| > drift_tol` before the correction stops the walk ([`Stop::Drift`])
    pub drift_tol: f64,
    /// the interior points of a step at which A0 is read (in `f64`) for sign changes between step starts: with `m` points
    /// a pair of zeros of A0 in one step is seen where a point lies between them, that is where they are more than
    /// `1 / (m + 1)` of the step apart. A point whose reading is not finite in `f64` has no sign. A change that A0's series
    /// in the step does not bracket is a crossing that is not located. 0, the default, reads none: only a step whose start
    /// and end differ in sign has a crossing, and a step over two zeros of A0 reports none
    pub step_samples: usize,
}

impl WalkOpts {
    /// order `kt`, tolerance `tol`, no cap on the step, `Project`, `Rel`, no guards but `A0 = 0`, no interior points
    pub fn new(kt: usize, tol: f64) -> Self {
        WalkOpts {
            plan: Plan { kt, tol, hmax: 1e300 },
            branch: Branch::Project,
            norm: StepNorm::Rel,
            h_scale: 1.0,
            tiny: 1e-13,
            max_steps: 1_000_000,
            pivot_abs: 0.0,
            drift_tol: f64::INFINITY,
            step_samples: 0,
        }
    }
}

/// Why a walk ended
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
    /// reached the end of the interval
    End,
    /// `|A0| <= pivot_abs` at a step's start: `WalkOut::zero` holds the estimate of the zero, if there is one
    Pivot,
    /// `A0 = 0` at a step's start
    ZeroPivot,
    /// `|N| / sum |terms|` at a step's start above `drift_tol`
    Drift,
    /// a coefficient, the step or the state is not finite
    NonFinite,
    /// a step shorter than `tiny * max(|x|, 1e-6)`
    Tiny,
    StepLimit,
    /// [`Walker::advance`] without a [`Walker::form`] that succeeded for the current state
    NotFormed,
}

/// A sign change of A0 between two step starts or two of a step's interior points ([`WalkOpts::step_samples`]), with no
/// claim of the multiplicity of the root of N in y'' there (for `N = z^3 - x z` on `z = 0`, `A0 = -x` changes sign at the
/// triple root `x = 0`). `x` is the zero of A0's series inside the step (`located`: the bracket of the sign change closed),
/// else the start of the bracket, which is not a zero. A step across two zeros has both, each with the step's number,
/// where an interior point lies between them. The sign of a start is the first `form`'s at it; the zero
/// is found in the series of the state the step left from, the last one formed (under `Branch::Project` each `form`
/// corrects the state again), so a start formed twice can give a location from a state other than the one whose sign
/// was read.

#[derive(Clone, Debug)]
pub struct Crossing<T> {
    pub x: T,
    pub step: usize,
    pub located: bool,
}

/// An estimate of the zero of A0 from its first three Taylor coefficients: for `A0 ~ c |x* - x|^beta`,
/// `beta = 1 / (1 - rho)` with `rho = A0 A0'' / A0'^2`, and `x* = x - beta A0 / A0'`. Exact for a pure power; an
/// estimate otherwise, whose error is the departure of A0 from a power. None where A0's series has no slope (a constant
/// pivot), `beta` is not a positive normal number or the zero is not a finite coordinate. The quotient `a0 / a1` is
/// formed with its powers of two apart, so the estimate is returned wherever the zero is a coordinate.
#[derive(Clone, Debug)]
pub struct Zero<T> {
    pub x: T,
    pub beta: f64,
}

/// What one step did
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Advance {
    /// the step landed on the target
    pub landed: bool,
    /// the step taken (x units), after the landing rule
    pub h: f64,
}

/// A walk's result
#[derive(Clone, Debug)]
pub struct WalkOut<T> {
    /// the end point and the state there
    pub x: f64,
    pub y: [T; 3],
    pub steps: usize,
    pub stop: Stop,
    /// the state on each checkpoint passed, with the step count
    pub cps: Vec<(f64, [T; 3], usize)>,
    /// the sign changes of A0 between step starts and at the interior points of each step, in order of the walk (a pair of
    /// zeros in one step with no interior point between them is not seen)
    pub crossings: Vec<Crossing<T>>,
    /// with [`Stop::Pivot`]: the estimate of the zero of A0, if there is one (none for any other stop, including a
    /// later run's)
    pub zero: Option<Zero<T>>,
    /// the largest `|N| / sum |terms|` at a step's start after the correction (before it for `Conserve`), the first step
    /// excluded: the start data's own residual is not the walk's
    pub n_rel_max: f64,
    /// the same before the correction
    pub n_rel_pre_max: f64,
    /// the step starts at which `form` corrected y'' (every one under `Project`, none under `Conserve`; a start formed
    /// twice counts twice)
    pub corrections: usize,
}

/// The step before: what a crossing's location needs
#[derive(Clone, Debug)]
struct Prev<T> {
    x: f64,
    y: [T; 3],
    l: f64,
    /// the step in s
    hs: T,
    a0_sign: f64,
    /// the signs of A0 at the interior points, 0 where a reading is zero or not finite
    signs: Vec<f64>,
    /// the sign changes among the start's sign and the signs of the interior points that read finite and nonzero
    flips: usize,
    /// the last of those signs (the start's where none is)
    last: f64,
}

/// A walk along x of an implicit equation from the state (y, y', y'') at x0
pub struct Walker<'a, T: Real, S: Coefficients<T>> {
    src: &'a S,
    opts: WalkOpts,
    rec: Recursion<T>,
    scratch: Option<Recursion<T>>,
    jets: Jets<T>,
    jets_prev: Jets<T>,
    x: f64,
    y: [T; 3],
    l: f64,
    steps: usize,
    first: bool,
    /// the series is that of the last successful `form` at the current state: `advance`, `set_y` and a `form` that stops
    /// clear it
    ready: bool,
    /// the crossing of the step before has been looked for (reported or not): once per step, however many times `form` runs
    checked: bool,
    /// the sign of A0 at the current step's start: its first `form`'s, the one a crossing is compared with and the one
    /// `advance` stores for the next comparison
    cur_sign: f64,
    /// `cur_sign` is that of a `form` of the current state
    sampled: bool,
    prev: Option<Prev<T>>,
    crossings: Vec<Crossing<T>>,
    zero: Option<Zero<T>>,
    n_rel_max: f64,
    n_rel_pre_max: f64,
    corrections: usize,
    /// the direction of the walk, 1 or -1
    dir: f64,
    #[cfg(feature = "mutate")]
    control: ImplicitControl,
}

fn sign(v: f64) -> f64 {
    if v > 0.0 {
        1.0
    } else if v < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// `sum_k c[k] h^k` by Horner's rule
fn horner_t<T: Scalar>(c: &[T], h: T) -> T {
    c.iter().rev().fold(T::zero(), |r, &ck| r * h + ck)
}

/// `d/dh sum_k c[k] h^k`
fn horner_d<T: Scalar>(c: &[T], h: T) -> T {
    let mut r = T::zero();
    for k in (1..c.len()).rev() {
        r = r * h + c[k].mulf(k as f64);
    }
    r
}

/// The i-th of `m` interior points of a step of `hs`, in steps of `hs / (m + 1)`
fn sample_at(hs: f64, i: usize, m: usize) -> f64 {
    hs * (i as f64 / (m + 1) as f64)
}

/// The power of two nearest r, at least 1e-300 and at most 2^1023: r from 2^1023 up, infinity included, gets 2^1023
/// (`pow2_near` would round r from 2^1023.5 up to 2^1024), and r up to 1e-300 or NaN gets 1e-300
fn step_scale(r: f64) -> f64 {
    if r >= pow2(1023) {
        pow2(1023)
    } else if r > 1e-300 {
        pow2_near(r).max(1e-300)
    } else {
        1e-300
    }
}

impl<'a, T: Real, S: Coefficients<T>> Walker<'a, T, S> {
    /// A walk from `x0` with the state `y0`. The first step's scale is the power of two at or below |x0| (1 below 1).
    ///
    /// # Panics
    /// order below 2, tolerance or `h_scale` not positive, or a [`Branch::Auto`] `reach` that is NaN or negative.
    pub fn new(src: &'a S, x0: f64, y0: [T; 3], opts: WalkOpts) -> Self {
        assert!(opts.plan.kt >= 2, "Walker::new: order {} < 2", opts.plan.kt);
        assert!(
            opts.plan.tol > 0.0 && opts.h_scale > 0.0,
            "Walker::new: tol and h_scale must be positive"
        );
        if let Branch::Auto { reach } = opts.branch {
            assert!(reach >= 0.0, "Walker::new: Auto reach {reach} is negative or NaN");
        }
        let pat = src.pattern();
        let rec = Recursion::new(&pat, opts.plan.kt);
        let jets = Jets::new(pat.len(), opts.plan.kt);
        let l = if x0.abs() >= 1.0 { pow2(ilog2(x0.abs())) } else { 1.0 };
        Walker {
            src,
            opts,
            rec,
            scratch: None,
            jets_prev: jets.clone(),
            jets,
            x: x0,
            y: y0,
            l,
            steps: 0,
            first: true,
            ready: false,
            checked: true,
            cur_sign: 0.0,
            sampled: false,
            prev: None,
            crossings: Vec::new(),
            zero: None,
            n_rel_max: 0.0,
            n_rel_pre_max: 0.0,
            corrections: 0,
            dir: 1.0,
            #[cfg(feature = "mutate")]
            control: ImplicitControl::None,
        }
    }

    #[cfg(feature = "mutate")]
    pub fn set_control(&mut self, c: ImplicitControl) {
        self.control = c;
        self.rec.set_control(c);
    }

    pub fn x(&self) -> f64 {
        self.x
    }

    /// the state, taken onto the branch by the last [`Walker::form`] under [`Branch::Project`]
    pub fn y(&self) -> [T; 3] {
        self.y
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    /// the series formed by the last [`Walker::form`]
    pub fn series(&self) -> &Series<T> {
        &self.rec.series
    }

    /// Replace the state (the data of a restart on a given root); the step before is forgotten, so no crossing is
    /// reported across the change.
    pub fn set_y(&mut self, y: [T; 3]) {
        self.y = y;
        self.prev = None;
        self.checked = true;
        self.sampled = false;
        self.ready = false;
    }

    /// N, `sum |terms|` (leading parts) and A0 at the state from the jets' order 0
    fn eval(&self, y: &[T; 3]) -> (T, f64, T) {
        let (mut v, mut sm, mut d) = (T::zero(), 0.0f64, T::zero());
        let pw = |x: T, n: usize| (0..n).fold(T::one(), |r, _| r * x);
        for (g, &(a, b, c)) in self.rec.pat.iter().enumerate() {
            if self.jets.ent[g].n == 0 {
                continue;
            }
            let base = pw(y[0], a) * pw(y[1], b);
            let co = self.jets.ent[g].c[0];
            let t = co * base * pw(y[2], c);
            v = v + t;
            sm += t.to_f64().abs();
            if c >= 1 {
                d = d + (co * base * pw(y[2], c - 1)).mulf(c as f64);
            }
        }
        (v, sm, d)
    }

    /// The jets about the current point, the state taken onto the branch (`Project`), and the series about the point.
    /// A stop leaves the state as the projection made it, and [`Walker::advance`] then refuses until a `form` succeeds.
    /// A `form` of a state already formed corrects it again under `Project`; the sign of A0 that a crossing is compared
    /// with is that of the first, and the step that leaves is taken from the last.
    pub fn form(&mut self) -> Result<&Series<T>, Stop> {
        self.ready = false;
        let kt = self.opts.plan.kt;
        self.src.jets(self.x, kt, &mut self.jets);
        let (nv, sm, a0v) = self.eval(&self.y);
        let n_pre = if sm == 0.0 { 0.0 } else { nv.to_f64().abs() / sm };
        if n_pre.is_nan() {
            return Err(Stop::NonFinite);
        }
        if n_pre > self.opts.drift_tol {
            return Err(Stop::Drift);
        }
        if !self.first {
            self.n_rel_pre_max = self.n_rel_pre_max.max(n_pre);
        }
        let nonzero = a0v.to_f64() != 0.0;
        let mut y = self.y;
        let mut corrected = self.opts.branch == Branch::Project && nonzero;
        if corrected {
            y[2] = y[2] - nv / a0v;
        }
        self.y = y;
        self.rec.form(&self.jets, self.l, y);
        if let Branch::Auto { reach } = self.opts.branch {
            #[cfg(feature = "mutate")]
            let stale = self.control == ImplicitControl::AutoNoReform;
            #[cfg(not(feature = "mutate"))]
            let stale = false;
            if nonzero && self.approaches_zero(reach) {
                y[2] = y[2] - nv / a0v;
                corrected = true;
                self.y = y;
                if !stale {
                    self.rec.form(&self.jets, self.l, y);
                }
            }
        }
        if corrected {
            self.corrections += 1;
        }
        if !self.first {
            let n_post = if corrected {
                let (nv2, sm2, _) = self.eval(&y);
                if sm2 == 0.0 {
                    0.0
                } else {
                    nv2.to_f64().abs() / sm2
                }
            } else {
                n_pre
            };
            self.n_rel_max = self.n_rel_max.max(n_post);
        }
        let a0 = self.rec.series.a0;
        let a0h = a0.to_f64();
        #[cfg(feature = "mutate")]
        let check_zero = self.control != ImplicitControl::NoPivotCheck;
        #[cfg(not(feature = "mutate"))]
        let check_zero = true;
        if check_zero && a0h == 0.0 {
            return Err(Stop::ZeroPivot);
        }
        if a0h.is_nan()
            || a0h.is_infinite()
            || self
                .rec
                .series
                .c
                .iter()
                .any(|cf| cf[..=kt].iter().any(|v| !v.to_f64().is_finite()))
        {
            return Err(Stop::NonFinite);
        }
        let sg = sign(a0h);
        #[cfg(feature = "mutate")]
        let crossings_on = self.control != ImplicitControl::NoCrossing;
        #[cfg(not(feature = "mutate"))]
        let crossings_on = true;
        if crossings_on {
            self.check_crossing(sg);
        }
        #[cfg(feature = "mutate")]
        let last = self.control == ImplicitControl::LastSign;
        #[cfg(not(feature = "mutate"))]
        let last = false;
        if !self.sampled || last {
            self.cur_sign = sg;
            self.sampled = true;
        }
        #[cfg(feature = "mutate")]
        let pivot_on = self.control != ImplicitControl::NoPivotStop;
        #[cfg(not(feature = "mutate"))]
        let pivot_on = true;
        if pivot_on && a0h.abs() <= self.opts.pivot_abs {
            self.zero = self.estimate_zero();
            return Err(Stop::Pivot);
        }
        self.ready = true;
        Ok(&self.rec.series)
    }

    /// Whether the step about to be taken (the series just formed, planned by [`Walker::planned`]) approaches a zero of
    /// A0: the quadratic `a0 + a1 s + a2 s^2` of A0's series in the step has a real root `s_r` ahead with
    /// `0 < dir s_r <= reach hs`, `hs` the planned step in `s`. The coefficients are divided by the largest, which the
    /// roots do not see, so that `a1^2` neither overflows nor flushes. No real root, a coefficient that is not finite,
    /// or a planned step that is not a positive finite number: no. A coefficient more than `f64`'s range below the
    /// largest flushes to zero in that division, and `Auto` then takes the step as `Conserve` does.
    fn approaches_zero(&self, reach: f64) -> bool {
        let a = self.rec.a0_series(2);
        let big = a.iter().map(|v| v.to_f64().abs()).fold(0.0f64, f64::max);
        #[cfg(feature = "mutate")]
        let big = if self.control == ImplicitControl::AutoRawQuad {
            1.0
        } else {
            big
        };
        let hs = self.planned() / self.l;
        if !(big.is_finite() && big > 0.0 && hs.is_finite() && hs > 0.0) {
            return false;
        }
        let (a0, a1, a2) = (a[0].to_f64() / big, a[1].to_f64() / big, a[2].to_f64() / big);
        let lim = reach * hs;
        let ahead = |r: f64| {
            let d = r * self.dir;
            d > 0.0 && d <= lim
        };
        if a2 == 0.0 {
            return a1 != 0.0 && ahead(-a0 / a1);
        }
        let disc = a1 * a1 - 4.0 * a2 * a0;
        if disc.is_nan() || disc < 0.0 {
            return false;
        }
        let q = -0.5 * (a1 + if a1 < 0.0 { -disc.sqrt() } else { disc.sqrt() });
        ahead(q / a2) || (q != 0.0 && ahead(a0 / q))
    }

    /// The crossings of the step before, if A0 (of sign `sg` here) changed sign in it: located and recorded once per step
    fn check_crossing(&mut self, sg: f64) {
        #[cfg(feature = "mutate")]
        let again = self.control == ImplicitControl::RepeatCrossing;
        #[cfg(not(feature = "mutate"))]
        let again = false;
        if self.checked && !again {
            return;
        }
        self.checked = true;
        let found = self.crossings_before(sg);
        self.crossings.extend(found);
    }

    /// The crossings of the last accepted step when no `form` has looked at its end (the walk ended there), as a preview:
    /// A0 at the end state as it stands, with the jets about the end. The state is not projected, no step is taken and
    /// nothing is recorded, so a `form` that resumes the walk looks at the end again, after its own correction.
    fn check_end(&mut self) -> Vec<Crossing<T>> {
        #[cfg(feature = "mutate")]
        if matches!(
            self.control,
            ImplicitControl::NoEndCrossing | ImplicitControl::NoCrossing
        ) {
            return Vec::new();
        }
        if self.checked || self.prev.is_none() {
            return Vec::new();
        }
        let kt = self.opts.plan.kt;
        self.src.jets(self.x, kt, &mut self.jets);
        let (_, _, a0) = self.eval(&self.y);
        let a0 = a0.to_f64();
        #[cfg(feature = "mutate")]
        let read_any = self.control == ImplicitControl::NoFiniteEnd;
        #[cfg(not(feature = "mutate"))]
        let read_any = false;
        #[cfg(feature = "mutate")]
        if self.control == ImplicitControl::EndDropsSamples && !a0.is_finite() {
            return Vec::new();
        }
        let sg = if read_any || a0.is_finite() { sign(a0) } else { 0.0 };
        #[cfg(feature = "mutate")]
        if self.control == ImplicitControl::RecordEnd {
            self.check_crossing(sg);
            return Vec::new();
        }
        self.crossings_before(sg)
    }

    /// The sign of A0 at `s` (step units) in the step about to be taken, from the series just formed, in `f64`: 0 where it
    /// is zero or not finite
    fn a0_sign_at(&self, s: f64) -> f64 {
        let rec = &self.rec;
        let horner = |c: &[T]| c.iter().rev().fold(0.0f64, |r, v| r * s + v.to_f64());
        let kt = rec.kt;
        let y = [
            horner(&rec.series.c[0][..=kt]),
            horner(&rec.series.c[1][..=kt]),
            horner(&rec.series.c[2][..=kt]),
        ];
        let mut a0 = 0.0f64;
        for (g, &(a, b, c)) in rec.pat.iter().enumerate() {
            if c == 0 || rec.nex[g] == 0 {
                continue;
            }
            let ex = horner(&rec.ex[g][..rec.nex[g]]);
            a0 += c as f64 * ex * powi(y[0], a as u32) * powi(y[1], b as u32) * powi(y[2], (c - 1) as u32);
        }
        if a0.is_finite() {
            sign(a0)
        } else {
            0.0
        }
    }

    /// The signs of A0 at the interior points of the step about to be taken, the number of changes among them and the
    /// start's sign `cur_sign`, and the last nonzero sign
    fn screen(&self, hs: f64) -> (Vec<f64>, usize, f64) {
        let m = self.opts.step_samples;
        #[cfg(feature = "mutate")]
        let off = self.control == ImplicitControl::NoStepCrossings;
        #[cfg(not(feature = "mutate"))]
        let off = false;
        let (mut flips, mut last) = (0, self.cur_sign);
        if off || !hs.is_finite() {
            return (Vec::new(), flips, last);
        }
        let signs: Vec<f64> = (1..=m).map(|i| self.a0_sign_at(sample_at(hs, i, m))).collect();
        for &sg in signs.iter().filter(|&&sg| sg != 0.0) {
            flips += usize::from(last != 0.0 && sg != last);
            last = sg;
        }
        (signs, flips, last)
    }

    /// The crossings in the step before, given the sign `sg` of A0 at its end. One sign change between the start's sign,
    /// the signs of the interior points and `sg` is one crossing, located in the whole step; two or more, or one among the
    /// interior points of a step whose end reads zero, are located each between the neighbors of opposite sign, by the
    /// signs of the series of A0 in the step.
    fn crossings_before(&mut self, sg: f64) -> Vec<Crossing<T>> {
        let Some(p) = self.prev.clone() else {
            return Vec::new();
        };
        let at_end = usize::from(p.last != 0.0 && sg != 0.0 && p.last != sg);
        if p.flips + at_end >= 2 || (p.flips >= 1 && sg == 0.0) {
            return self.locate_each(&p, sg);
        }
        if p.a0_sign != 0.0 && sg != 0.0 && p.a0_sign != sg {
            let a = self.step_series(&p);
            return vec![self.locate_in(&a, &p, T::zero(), p.hs)];
        }
        Vec::new()
    }

    /// A0's series in the step `p`, formed again from its start, scaled by the power of two of its largest coefficient so
    /// that a Horner sum at |s| <= 1 cannot overflow and one at |s| > 1 that does has the sign of the sum: a partial sum
    /// that overflowed and cancelled later would otherwise give the sign of the overflow. Where the coefficients span more
    /// than 510 binades the power is lowered so that the smallest nonzero one keeps every part in range, but never so far
    /// that the largest passes 2^1000. Past 1510 binades the smallest scales below 2^-510, past 2022 it becomes
    /// subnormal, and past 2074 it flushes to zero.
    fn step_series(&mut self, p: &Prev<T>) -> Vec<T> {
        let kt = self.opts.plan.kt;
        let pat = self.rec.pat.clone();
        let scratch = self.scratch.get_or_insert_with(|| Recursion::new(&pat, kt));
        self.src.jets(p.x, kt, &mut self.jets_prev);
        scratch.form(&self.jets_prev, p.l, p.y);
        let mut a = scratch.a0_series(kt);
        #[cfg(feature = "mutate")]
        let (raw_sign, to_largest) = (
            self.control == ImplicitControl::RawSign,
            self.control == ImplicitControl::ScaleToLargest,
        );
        #[cfg(not(feature = "mutate"))]
        let (raw_sign, to_largest) = (false, false);
        let (big, small) = a
            .iter()
            .map(|v| v.to_f64().abs())
            .filter(|&v| v > 0.0)
            .fold((0.0f64, f64::INFINITY), |(b, s), v| (b.max(v), s.min(v)));
        if big.is_finite() && big > 0.0 && !raw_sign {
            let top = ilog2(big) as i64;
            let e = if to_largest {
                top
            } else {
                top.min(ilog2(small) as i64 + 510).max(top - 1000)
            };
            a.iter_mut().for_each(|v| *v = scale_exp(*v, -e));
        }
        a
    }

    /// Each sign change of A0 in the step `p` between the start (sign `p.a0_sign`), the interior points (the signs the
    /// screen read) and the end (sign `sg`), points whose sign does not read as nonzero left out: one crossing per pair of
    /// neighbors of opposite sign, in the order of the walk, located by A0's series in the step where it brackets the pair
    fn locate_each(&mut self, p: &Prev<T>, sg: f64) -> Vec<Crossing<T>> {
        let a = self.step_series(p);
        let hs = p.hs.to_f64();
        let m = p.signs.len();
        #[cfg(feature = "mutate")]
        let series_signs = self.control == ImplicitControl::SeriesSigns;
        #[cfg(not(feature = "mutate"))]
        let series_signs = false;
        let mut pts = vec![(T::zero(), p.a0_sign)];
        for (i, &screened) in (1..=m).zip(&p.signs) {
            let s = T::from_f64(sample_at(hs, i, m));
            pts.push((
                s,
                if series_signs {
                    sign(horner_t(&a, s).to_f64())
                } else {
                    screened
                },
            ));
        }
        pts.push((p.hs, sg));
        pts.retain(|q| q.1 != 0.0);
        let mut found = Vec::new();
        for w in pts.windows(2) {
            if w[0].1 != w[1].1 {
                found.push(self.locate_in(&a, p, w[0].0, w[1].0));
            }
        }
        found
    }

    /// The zero of A0's series `a` in the step `p` between `lo_t` and `hi_t` (steps in s), where A0 changes sign. Not
    /// located, with `x` at `lo_t`, where the signs of the series at the two ends do not bracket a zero or the bisection does
    /// not close
    fn locate_in(&self, a: &[T], p: &Prev<T>, lo_t: T, hi_t: T) -> Crossing<T> {
        let at = |s: T| horner_t(a, s).to_f64();
        let (mut lo, mut hi) = (lo_t.to_f64(), hi_t.to_f64());
        let s_lo = sign(at(lo_t));
        let bracketed = s_lo != 0.0 && sign(at(hi_t)) == -s_lo && lo.is_finite() && hi.is_finite();
        let step = self.steps;
        let start = if lo == 0.0 {
            T::from_f64(p.x)
        } else {
            T::from_f64(p.x) + lo_t.mulf(p.l)
        };
        let unlocated = |step| Crossing {
            x: start,
            step,
            located: false,
        };
        if !bracketed {
            return unlocated(step);
        }
        // bisect until the bracket is two neighboring floats, however long the step: a bracket that has not closed is
        // not a location
        #[cfg(feature = "mutate")]
        let (open, sum_mid, zero_hi, backward_old) = (
            self.control == ImplicitControl::OpenBracket,
            self.control == ImplicitControl::SumMidpoint,
            self.control == ImplicitControl::ZeroMid,
            self.control == ImplicitControl::BackwardBracket,
        );
        #[cfg(not(feature = "mutate"))]
        let (open, sum_mid, zero_hi, backward_old) = (false, false, false, false);
        let mut closed = open;
        for _ in 0..(if open { 80 } else { 2200 }) {
            let mid = if sum_mid { 0.5 * (lo + hi) } else { lo.midpoint(hi) };
            if !open && (mid == lo || mid == hi) {
                closed = true;
                break;
            }
            let sg = sign(at(T::from_f64(mid)));
            if sg == s_lo {
                lo = mid;
            } else if sg != 0.0 || zero_hi || sum_mid || open || (hi - lo).abs() <= 1e-3 * hi.abs() {
                // a midpoint of a bracket that has narrowed to where the pivot is rounding noise reads zero by chance:
                // it ends the bracket like any other that is not of the sign of the start
                hi = mid;
            } else {
                // a midpoint of a wide bracket that evaluates to exactly zero (or to a NaN): the signs a hundredth of a
                // half-bracket to either side say whether the sign changes here (a bracket ending at it) or beyond
                // it (a zero that the pivot touches)
                let below = sign(at(T::from_f64(lo + 0.99 * (mid - lo))));
                let above = sign(at(T::from_f64(mid + 0.01 * (hi - mid))));
                if below == s_lo && above == s_lo {
                    lo = mid;
                } else if above == -s_lo {
                    hi = mid;
                } else {
                    return unlocated(step);
                }
            }
        }
        if !closed {
            return unlocated(step);
        }
        let mut s = T::from_f64(lo.midpoint(hi));
        for _ in 0..6 {
            let d = horner_d(a, s);
            if d.to_f64() == 0.0 {
                break;
            }
            let next = s - horner_t(a, s) / d;
            // the refinement stays in the bracket, which runs from `lo` to `hi` whichever is the greater
            let n = next.to_f64();
            let within = if backward_old {
                n >= lo && n <= hi
            } else {
                n >= lo.min(hi) && n <= lo.max(hi)
            };
            if !(open || within) {
                break;
            }
            s = next;
        }
        Crossing {
            x: T::from_f64(p.x) + s.mulf(p.l),
            step,
            located: true,
        }
    }

    /// The estimate of the zero of A0 from its orders 0 to 2 in the series just formed
    fn estimate_zero(&self) -> Option<Zero<T>> {
        let a = self.rec.a0_series(2);
        if a[1].to_f64() == 0.0 {
            return None;
        }
        // in s: A0' = a1, A0'' = 2 a2. The three scaled by one power of two, which a quotient of products does not see,
        // so that `a1 * a1` does not underflow where `a1` is representable
        let big = a.iter().map(|v| v.to_f64().abs()).fold(0.0f64, f64::max);
        if !big.is_finite() {
            return None;
        }
        let e = ilog2(big);
        let sc = |v: T| match e {
            0 => v,
            1.. => mul_pow(v, 0.5, e as usize),
            _ => mul_pow(v, 2.0, e.unsigned_abs() as usize),
        };
        let (s0, s1, s2) = (sc(a[0]), sc(a[1]), sc(a[2]));
        // rho = 2 s0 s2 / s1^2 of the scaled coefficients where both products are normal; a linear A0 (a2 = 0) has
        // rho = 0; where the scale of the coefficients differs by more than the scaling holds, 2 (a0 / a1) (a2 / a1)
        let normal = |v: T| v.to_f64().abs() >= f64::MIN_POSITIVE;
        let (num, den) = ((s0 * s2).mulf(2.0), s1 * s1);
        #[cfg(feature = "mutate")]
        let (scaled_quad, double_first, any_zero) = (
            self.control == ImplicitControl::ScaledQuad,
            self.control == ImplicitControl::DoubleFirst,
            self.control == ImplicitControl::NoFiniteZero,
        );
        #[cfg(not(feature = "mutate"))]
        let (scaled_quad, double_first, any_zero) = (false, false, false);
        let no_quad = if scaled_quad {
            s2.to_f64() == 0.0
        } else {
            a[2].to_f64() == 0.0
        };
        #[allow(unused_mut)]
        let mut rho = if no_quad {
            T::zero()
        } else if scaled_quad || (normal(num) && normal(den)) {
            num / den
        } else if double_first {
            (a[0] / a[1]).mulf(2.0) * (a[2] / a[1])
        } else {
            quotient_rho(a[0], a[1], a[2])
        };
        #[cfg(feature = "mutate")]
        if self.control == ImplicitControl::PlainRho {
            rho = (a[0] * a[2]).mulf(2.0) / (a[1] * a[1]);
        }
        #[allow(unused_mut)]
        let mut beta = T::one() / (T::one() - rho);
        #[cfg(feature = "mutate")]
        if self.control == ImplicitControl::ExponentHalf {
            beta = T::from_f64(0.5);
        }
        let b = beta.to_f64();
        if !(b.is_finite() && b >= f64::MIN_POSITIVE) {
            return None;
        }
        #[cfg(feature = "mutate")]
        let x = match self.control {
            ImplicitControl::ProductFirst | ImplicitControl::ProductX | ImplicitControl::LostScale => {
                self.legacy_zero_x(beta, &a)
            }
            _ => self.zero_x(beta, &a),
        };
        #[cfg(not(feature = "mutate"))]
        let x = self.zero_x(beta, &a);
        if !any_zero && !x.to_f64().is_finite() {
            return None;
        }
        Some(Zero { x, beta: b })
    }

    /// `x - beta a0 l / a1`, the zero in x, from the series of A0 about the step's start. The three factors and `l` are taken
    /// apart into a significand and a power of two, so that the quotient and the power are formed separately and the
    /// displacement is as small as its own value, not as the quotient `a0 / a1` in step units, which is out of range where
    /// `a0` and `a1` are more than 2^1000 apart. The power is applied in pieces; where the displacement alone is not an
    /// `f64`, the two halves of the sum are, so a finite coordinate is not lost to the product.
    fn zero_x(&self, beta: T, a: &[T]) -> T {
        let (nb, eb) = unit_scale(beta);
        let (n0, e0) = unit_scale(a[0]);
        let (n1, e1) = unit_scale(a[1]);
        let el = ilog2(self.l);
        let lam = self.l / pow2(el);
        let q = -((nb * n0) / n1);
        let q = if lam == 1.0 { q } else { q.mulf(lam) };
        let e = (eb + e0 - e1 + el) as i64;
        let step = scale_exp(q, e);
        if step.to_f64().is_finite() {
            T::from_f64(self.x) + step
        } else {
            (T::from_f64(self.x).mulf(0.5) + scale_exp(q, e - 1)).mulf(2.0)
        }
    }

    /// [`Walker::zero_x`] as it was before the scale was carried (feature `mutate`): `s = -beta a0 / a1` in step units, times
    /// `l`. `ProductFirst` forms `beta a0` first, which overflows or underflows; `ProductX` forms `x + s l` with the product
    /// whole, which overflows; `LostScale` is the rest of it, a quotient in step units that is out of range where `s l` is not.
    #[cfg(feature = "mutate")]
    fn legacy_zero_x(&self, beta: T, a: &[T]) -> T {
        let (product_first, product_x) = (
            self.control == ImplicitControl::ProductFirst,
            self.control == ImplicitControl::ProductX,
        );
        let top = beta * a[0];
        let t = top.to_f64().abs();
        let s = if product_first || (t.is_finite() && t >= f64::MIN_POSITIVE) {
            -(top / a[1])
        } else {
            -(beta * (a[0] / a[1]))
        };
        let step = s.mulf(self.l);
        if product_x || step.to_f64().is_finite() {
            T::from_f64(self.x) + step
        } else {
            (T::from_f64(self.x).mulf(0.5) + s.mulf(0.5 * self.l)).mulf(2.0)
        }
    }

    /// The planner's step in x from the series just formed: [`step_from_norms`] on the largest coefficient of orders kt - 1
    /// and kt (each field relative to its |c_0| under [`StepNorm::Rel`]), in the step variable, times l and `h_scale`.
    /// NaN where a coefficient is NaN.
    pub fn planned(&self) -> f64 {
        let kt = self.opts.plan.kt;
        let c = &self.rec.series.c;
        let norm = |k: usize| {
            let mut e = 0.0f64;
            for cf in c.iter() {
                let sc = match self.opts.norm {
                    StepNorm::Rel => {
                        let s0 = cf[0].to_f64().abs();
                        if s0 > 0.0 {
                            s0
                        } else {
                            1.0
                        }
                    }
                    StepNorm::Abs => 1.0,
                };
                let v = cf[k].to_f64().abs() / sc;
                if v.is_nan() {
                    return f64::NAN;
                }
                e = e.max(v);
            }
            e
        };
        let plan = Plan {
            kt,
            tol: self.opts.plan.tol,
            hmax: self.opts.plan.hmax / self.l,
        };
        step_from_norms(norm(kt - 1), norm(kt), kt, &plan) * self.l * self.opts.h_scale
    }

    /// Take a step of `h` (as planned) toward `target`, no further: a step that would leave less than 40% of the rest
    /// becomes half the rest, and one that reaches it lands on it. The state is summed by Horner's rule in s. Returns
    /// the step taken and whether it landed on `target`.
    ///
    /// The series must be the one [`Walker::form`] returned for the current state: [`Stop::NotFormed`] after a step, a
    /// [`Walker::set_y`] or a `form` that stopped, with the walk unchanged.
    pub fn advance(&mut self, h: f64, target: f64) -> Result<Advance, Stop> {
        let kt = self.opts.plan.kt;
        #[cfg(feature = "mutate")]
        let stale_ok = self.control == ImplicitControl::StaleSeries;
        #[cfg(not(feature = "mutate"))]
        let stale_ok = false;
        if !self.ready && !stale_ok {
            return Err(Stop::NotFormed);
        }
        if !(h.is_finite() && h > 0.0) {
            return Err(Stop::NonFinite);
        }
        let dir = if target > self.x { 1.0 } else { -1.0 };
        self.dir = dir;
        let rest = (target - self.x) * dir;
        let mut h = h;
        if h >= rest {
            h = rest;
        } else if h > 0.6 * rest {
            h = 0.5 * rest;
        }
        let xn = if h == rest { target } else { self.x + dir * h };
        if xn == self.x || h < self.opts.tiny * self.x.abs().max(1e-6) {
            return Err(Stop::Tiny);
        }
        let hd = (T::from_f64(xn) - T::from_f64(self.x)).mulf(1.0 / self.l);
        let c = &self.rec.series.c;
        let ns = [
            horner_t(&c[0][..=kt], hd),
            horner_t(&c[1][..=kt], hd),
            horner_t(&c[2][..=kt], hd),
        ];
        if ns.iter().any(|v| !v.to_f64().is_finite()) {
            return Err(Stop::NonFinite);
        }
        let (signs, flips, last) = self.screen(hd.to_f64());
        self.prev = Some(Prev {
            x: self.x,
            y: self.y,
            l: self.l,
            hs: hd,
            a0_sign: self.cur_sign,
            signs,
            flips,
            last,
        });
        self.y = ns;
        self.x = xn;
        // the next step's scale: the power of two nearest this step's length (the series' radius is a few of them)
        self.l = step_scale(h / self.opts.h_scale);
        self.steps += 1;
        self.first = false;
        self.ready = false;
        self.checked = false;
        self.sampled = false;
        Ok(Advance {
            landed: xn == target,
            h,
        })
    }

    /// Walk to `x1`, landing on each checkpoint between on the way, until the end or a stop. The end of the last step
    /// is checked for a crossing too, whether the walk ended there or stopped on a guard, without projecting it: that
    /// crossing is in the result and not recorded in the walk, which a `form` that resumes it looks for again.
    pub fn run(&mut self, x1: f64, cps: &[f64]) -> WalkOut<T> {
        let x0 = self.x;
        let dir = if x1 > x0 { 1.0 } else { -1.0 };
        self.dir = dir;
        let mut targets: Vec<f64> = cps
            .iter()
            .copied()
            .filter(|&c| (c - x0) * dir > 0.0 && (x1 - c) * dir > 0.0)
            .collect();
        targets.sort_by(|a, b| (a * dir).partial_cmp(&(b * dir)).unwrap());
        // a checkpoint given twice is one landing: the second would ask for a step of length 0
        #[cfg(feature = "mutate")]
        let dedup = self.control != ImplicitControl::NoDedup;
        #[cfg(not(feature = "mutate"))]
        let dedup = true;
        if dedup {
            targets.dedup();
        }
        targets.push(x1);
        let mut ti = 0;
        let mut cp = Vec::new();
        let mut stop = Stop::End;
        loop {
            if (x1 - self.x) * dir <= 0.0 {
                break;
            }
            if self.steps >= self.opts.max_steps {
                stop = Stop::StepLimit;
                break;
            }
            if let Err(s) = self.form() {
                stop = s;
                break;
            }
            let h = self.planned();
            match self.advance(h, targets[ti]) {
                Err(s) => {
                    stop = s;
                    break;
                }
                Ok(adv) => {
                    if adv.landed && ti + 1 < targets.len() {
                        cp.push((self.x, self.y, self.steps));
                        ti += 1;
                    }
                }
            }
        }
        let end = self.check_end();
        let mut crossings = self.crossings.clone();
        crossings.extend(end);
        // the estimate belongs to the stop that made it: a later run that ends otherwise has none
        #[cfg(feature = "mutate")]
        let keep_zero = self.control == ImplicitControl::KeepZero;
        #[cfg(not(feature = "mutate"))]
        let keep_zero = false;
        WalkOut {
            x: self.x,
            y: self.y,
            steps: self.steps,
            stop,
            cps: cp,
            crossings,
            zero: if stop == Stop::Pivot || keep_zero {
                self.zero.clone()
            } else {
                None
            },
            n_rel_max: self.n_rel_max,
            n_rel_pre_max: self.n_rel_pre_max,
            corrections: self.corrections,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// step_scale from below 1e-300 to past 2^1023, infinity and NaN included: each scale finite, from 1e-300 to
    /// 2^1023, within a factor sqrt 2 of r for r from 1e-300 to 2^1023, and 2^1023 for 1.5 2^1023, whose nearest power
    /// of two is 2^1024. Control: the scale of the rounded log2, 2^round(log2 r), fails the range at r = 1.5 2^1023.
    #[test]
    fn step_scale_held_to_the_range() {
        let in_range = |l: f64| (1e-300..=pow2(1023)).contains(&l);
        let top = pow2(1023);
        let rs = [
            0.0,
            pow2(-1074),
            1e-300,
            1.000001e-300,
            1e-200,
            0.75,
            1.0,
            1.5,
            3.0,
            top / 1.5,
            top,
            top * 1.4,
            top * 1.5,
            f64::MAX,
            f64::INFINITY,
            f64::NAN,
        ];
        for r in rs {
            let l = step_scale(r);
            assert!(in_range(l), "step_scale({r:e}) = {l:e}");
            if (1e-300..=top).contains(&r) {
                assert!(
                    (r / l).max(l / r) <= std::f64::consts::SQRT_2,
                    "step_scale({r:e}) = {l:e}"
                );
            }
        }
        assert_eq!(step_scale(top * 1.5), top);
        let rounded_log2 = |r: f64| 2f64.powi(r.log2().round() as i32).max(1e-300);
        assert!(
            !in_range(rounded_log2(top * 1.5)),
            "control: the scale of the rounded log2 was not caught"
        );
    }
}
