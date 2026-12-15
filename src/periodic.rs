//! The periodic direction: collocation grids in theta, the spectral derivative d/dtheta on them, and sines and
//! cosines in double-double, and in octo-double for constants that must be exact in every precision.
//!
//! A field is held on M = 8 B points. Without symmetry ([`Parity::Full`]) the grid is theta_j = 2 pi j / M over the
//! period. A field odd under theta -> theta + pi (odd harmonics only) or even (even harmonics only) is held on the
//! half grid theta_j = pi j / M, j < M, of the 2M-point grid; the other half follows from the symmetry, and the
//! derivative matrix is the full one folded with it. Pointwise products keep the parities (odd times odd is even).
//!
//! The derivative matrix of the N-point grid (N even) is D_ij = (-1)^(i-j) cot((i-j) pi / N) / 2, i != j, and zero
//! on the diagonal: the derivative of the trigonometric interpolant, exact for harmonics below N/2 (Trefethen,
//! Spectral Methods in MATLAB, SIAM 2000, ch. 3).
//!
//! [`dmat`] holds it in double-double, to about 2^-106 relative per entry. The quad- and octo-double lanes then apply
//! a fixed perturbation of the operator of that size, which near-null directions of a solve can amplify. [`dmat_c`]
//! forms the entries in octo-double and keeps the f64 remainder of each beside its nearest double-double
//! ([`DMatC`]): those lanes apply hi + lo + c, good to about 2^-159.
use crate::lane::{DMat, Lane};
use multidouble::dd::DD;
use multidouble::field::Fl;
use multidouble::od::OD;

/// pi in double-double
pub const PI: DD = DD {
    hi: std::f64::consts::PI,
    lo: 1.2246467991473532e-16,
};

/// pi / 2 in double-double
const PI_2: DD = DD {
    hi: std::f64::consts::FRAC_PI_2,
    lo: 6.123233995736766e-17,
};

/// The symmetry of a field under theta -> theta + pi, which fixes its grid and derivative matrix
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parity {
    /// odd harmonics only, on the half grid
    Odd,
    /// even harmonics only, on the half grid
    Even,
    /// all harmonics, on the full grid
    Full,
}

/// sin and cos of r by their Taylor series, |r| <= pi / 4 (+ rounding): terms to below 2^-115 of the first
fn sin_cos_series(r: DD) -> (DD, DD) {
    let r2 = r * r;
    let (mut s, mut c) = (r, DD::ONE);
    let (mut ts, mut tc) = (r, DD::ONE);
    for k in 1..30 {
        let kf = k as f64;
        ts = -(ts * r2) / DD::from_f64((2.0 * kf) * (2.0 * kf + 1.0));
        tc = -(tc * r2) / DD::from_f64((2.0 * kf - 1.0) * (2.0 * kf));
        s = s + ts;
        c = c + tc;
        if tc.hi.abs() < 2e-35 && ts.hi.abs() < 2e-35 * r.hi.abs().max(1e-300) {
            break;
        }
    }
    (s, c)
}

/// (sin, cos) of r + n pi / 2 from those of r
fn quadrant(n: i64, (s, c): (DD, DD)) -> (DD, DD) {
    match n.rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// sin x and cos x in double-double: x reduced by the nearest multiple of pi / 2 (an absolute error of about
/// |x| 2^-106 from pi's rounding), then the Taylor series
pub fn sin_cos(x: DD) -> (DD, DD) {
    let n = (x.hi / std::f64::consts::FRAC_PI_2).round();
    let r = x - PI_2.mul_f(n);
    quadrant(n as i64, sin_cos_series(r))
}

/// The reduction of the angle (p / q) pi, q > 0, in integers without overflow: p modulo 2q (a period), then
/// (n, num, 2q) with n = round(2p / q), the nearest multiple of pi / 2, and the remainder (p / q) pi - n pi / 2 =
/// num pi / 2q, -q <= 2 num < q, so in [-pi / 4, pi / 4) (proved with `quadrant` in lean/Multishoot/ReducePi.lean).
/// The results are those of the unreduced p wherever its products fit in i64.
fn reduce_pi(p: i64, q: i64) -> (i64, i128, i128) {
    let (p, q) = (p as i128, q as i128);
    let p = p.rem_euclid(2 * q);
    let n = (4 * p + q).div_euclid(2 * q);
    (n as i64, 2 * p - n * q, 2 * q)
}

/// whether the integer is an f64 exactly (|x| <= 2^53)
fn f64_exact(x: i128) -> bool {
    x.unsigned_abs() <= 1 << 53
}

/// x as an exact sum of two f64s, |x| < 2^106: its nearest f64 and the integer remainder (below 2^53)
fn split_int(x: i128) -> (f64, f64) {
    let hi = x as f64;
    (hi, (x - hi as i128) as f64)
}

/// the remainder num pi / 2q in double-double: by f64 operations where num and 2q are f64s exactly, as before, and
/// otherwise from their exact double-double values
fn remainder_dd(num: i128, q2: i128) -> DD {
    if f64_exact(num) && f64_exact(q2) {
        return PI.mul_f(num as f64) / DD::from_f64(q2 as f64);
    }
    let dd = |x: i128| {
        let (hi, lo) = split_int(x);
        DD { hi, lo }
    };
    PI * dd(num) / dd(q2)
}

/// sin and cos of (p / q) pi, q > 0, with the reduction in integers: the remainder (2p - n q) pi / (2q) after the
/// nearest multiple n of pi / 2 is formed from an exact integer, and divided exactly, so the result is accurate to
/// about 2^-106 relative for every p and q
pub fn sin_cos_pi(p: i64, q: i64) -> (DD, DD) {
    assert!(q > 0, "sin_cos_pi: q = {q}");
    let (n, num, q2) = reduce_pi(p, q);
    quadrant(n, sin_cos_series(remainder_dd(num, q2)))
}

/// pi in octo-double: the parts of its greedy round-to-nearest expansion, from 150 decimal digits (checked against
/// `OD::parse` and Machin's formula in the tests, and proved in lean/Multishoot/PiOD.lean)
pub const PI_OD: OD = OD {
    x: [
        std::f64::consts::PI,
        1.2246467991473532e-16,
        -2.9947698097183397e-33,
        1.1124542208633653e-49,
        5.672231979640316e-66,
        1.7449862161352486e-83,
        6.02937273224954e-100,
        1.91012354687999e-116,
    ],
};

/// sin and cos of r in octo-double by their Taylor series, |r| <= pi / 4 (+ rounding): terms to below tol (1e-136
/// for octo-double)
fn sin_cos_series_od(r: OD, tol: f64) -> (OD, OD) {
    let r2 = r * r;
    let (mut s, mut c) = (r, OD::from_f64(1.0));
    let (mut ts, mut tc) = (r, OD::from_f64(1.0));
    for k in 1..80 {
        let kf = k as f64;
        ts = -(ts * r2) / OD::from_f64((2.0 * kf) * (2.0 * kf + 1.0));
        tc = -(tc * r2) / OD::from_f64((2.0 * kf - 1.0) * (2.0 * kf));
        s = s + ts;
        c = c + tc;
        if tc.to_f64().abs() < tol && ts.to_f64().abs() < tol {
            break;
        }
    }
    (s, c)
}

/// sin and cos of (p / q) pi, q > 0, in octo-double, reduced in integers as [`sin_cos_pi`]: accurate to about 2^-424
/// relative for every p and q, so the constants made from them are exact in every precision of the solve
pub fn sin_cos_pi_od(p: i64, q: i64) -> (OD, OD) {
    assert!(q > 0, "sin_cos_pi_od: q = {q}");
    let (n, num, q2) = reduce_pi(p, q);
    let r = if f64_exact(num) && f64_exact(q2) {
        PI_OD.mul_f(num as f64) / OD::from_f64(q2 as f64)
    } else {
        let od = |x: i128| {
            let (hi, lo) = split_int(x);
            OD::new([hi, lo, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        };
        PI_OD * od(num) / od(q2)
    };
    let (s, c) = sin_cos_series_od(r, 1e-136);
    match n.rem_euclid(4) {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

/// The number of grid points per period: 2M on the half grids, M on the full one
fn period_points(parity: Parity, m: usize) -> i64 {
    match parity {
        Parity::Full => m as i64,
        _ => 2 * m as i64,
    }
}

/// theta_j of the grid with m points: 2 pi j / m on the full grid, pi j / m on the half grids
pub fn theta(parity: Parity, m: usize, j: usize) -> DD {
    PI.mul_f(2.0 * j as f64) / DD::from_f64(period_points(parity, m) as f64)
}

/// sin and cos of k theta_j on the grid with m points, from the integer multiple of pi
pub fn sin_cos_grid(parity: Parity, m: usize, j: usize, k: i64) -> (DD, DD) {
    sin_cos_pi(2 * k * j as i64, period_points(parity, m))
}

/// Trigonometric interpolation of a field from the grid of m points to the grid of m2 points of the same parity, in
/// double-double: the field's harmonics up to the old grid's Nyquist (A_k = (1/N) sum_j f_j cos k theta_j and B_k for
/// sin, over the N points of the period, the half grids' other half by their symmetry), summed on the new grid. On a
/// coarser grid the harmonics past its Nyquist are dropped, and at its Nyquist only the cosine part is kept, the sine
/// vanishing on its points. A field whose harmonics both grids resolve is moved to rounding. The sines and cosines of
/// both grids are formed once ([`sin_cos_grid`]), so one `Resampler` serves every field of its parity.
pub struct Resampler {
    m2: usize,
    /// per harmonic used: k, the analysis factor 1 / N (2 / N on a half grid) in double-double, the synthesis
    /// weights of the cosine and sine parts
    ks: Vec<(i64, DD, f64, f64)>,
    /// analysis: (sin, cos) of k theta_j on the old grid, by harmonic then point
    old: Vec<Vec<(DD, DD)>>,
    /// synthesis: (sin, cos) of k theta_j on the new grid, by harmonic then point
    new: Vec<Vec<(DD, DD)>>,
}

impl Resampler {
    pub fn new(parity: Parity, m: usize, m2: usize) -> Self {
        let (n, n2) = (period_points(parity, m), period_points(parity, m2));
        let allowed = |k: i64| match parity {
            Parity::Full => true,
            Parity::Odd => k % 2 == 1,
            Parity::Even => k % 2 == 0,
        };
        // the half grids hold M of the period's 2M points; the other half doubles the allowed harmonics' sums. The
        // factor is formed in double-double: 1 / N is not an f64 unless N is a power of two.
        let fac = match parity {
            Parity::Full => DD::ONE,
            _ => DD::from_f64(2.0),
        } / DD::from_f64(n as f64);
        let kcut = n.min(n2) / 2;
        let ks: Vec<(i64, DD, f64, f64)> = (0..=kcut)
            .filter(|&k| allowed(k))
            .map(|k| {
                let (wc, ws) = if k == 0 {
                    (1.0, 0.0)
                } else if 2 * k == n {
                    // the old grid's Nyquist (n <= n2 here), its symmetric interpolant c cos(N theta / 2)
                    (1.0, 0.0)
                } else if 2 * k == n2 {
                    // the new grid's Nyquist: its sine is zero on the new points
                    (2.0, 0.0)
                } else {
                    // below both grids' Nyquist (an odd grid has none): both parts
                    (2.0, 2.0)
                };
                (k, fac, wc, ws)
            })
            .collect();
        let old = ks
            .iter()
            .map(|&(k, ..)| (0..m).map(|j| sin_cos_grid(parity, m, j, k)).collect())
            .collect();
        let new = ks
            .iter()
            .map(|&(k, ..)| (0..m2).map(|j| sin_cos_grid(parity, m2, j, k)).collect())
            .collect();
        Resampler { m2, ks, old, new }
    }

    /// the field f (m values) on the new grid (m2 values)
    pub fn apply(&self, f: &[DD]) -> Vec<DD> {
        let coef: Vec<(DD, DD)> = self
            .ks
            .iter()
            .zip(&self.old)
            .map(|(&(_, fac, ..), sc)| {
                let (mut a, mut b) = (DD::ZERO, DD::ZERO);
                for (&fj, &(sn, cs)) in f.iter().zip(sc) {
                    a = a + fj * cs;
                    b = b + fj * sn;
                }
                (a * fac, b * fac)
            })
            .collect();
        (0..self.m2)
            .map(|j| {
                self.ks
                    .iter()
                    .zip(&coef)
                    .zip(&self.new)
                    .fold(DD::ZERO, |t, ((&(_, _, wc, ws), &(a, b)), sc)| {
                        let (sn, cs) = sc[j];
                        t + (a * cs).mul_f(wc) + (b * sn).mul_f(ws)
                    })
            })
            .collect()
    }
}

/// The Fourier coefficients of a field on the grid of `f.len()` points of `parity`, in double-double: for each harmonic
/// k the grid holds (k up to its Nyquist, of the parity's), (k, a_k, b_k) with the interpolant sum_k a_k cos k theta +
/// b_k sin k theta. a_k = w_k (c / N) sum_j f_j cos k theta_j, b_k likewise for the sine, over the N points of the
/// period (the half grids' other half by their symmetry, c = 2 there, else 1), w_k = 1 at k = 0 and the Nyquist
/// harmonic, else 2.
pub fn spectrum(parity: Parity, f: &[DD]) -> Vec<(i64, DD, DD)> {
    let m = f.len();
    let n = period_points(parity, m);
    let fac = match parity {
        Parity::Full => DD::ONE,
        _ => DD::from_f64(2.0),
    } / DD::from_f64(n as f64);
    (0..=n / 2)
        .filter(|&k| match parity {
            Parity::Full => true,
            Parity::Odd => k % 2 == 1,
            Parity::Even => k % 2 == 0,
        })
        .map(|k| {
            let (mut a, mut b) = (DD::ZERO, DD::ZERO);
            for (j, &fj) in f.iter().enumerate() {
                let (sn, cs) = sin_cos_grid(parity, m, j, k);
                a = a + fj * cs;
                b = b + fj * sn;
            }
            let w = if k == 0 || 2 * k == n { 1.0 } else { 2.0 };
            (k, (a * fac).mul_f(w), (b * fac).mul_f(w))
        })
        .collect()
}

/// The resolution of a field on its grid: the largest amplitude hypot(a_k, b_k) of its `top` highest harmonics
/// ([`spectrum`]) over its largest amplitude, in f64, NaN when any is
pub fn tail(parity: Parity, f: &[DD], top: usize) -> f64 {
    let amp: Vec<f64> = spectrum(parity, f)
        .iter()
        .map(|&(_, a, b)| multidouble::real::hypot(a.hi, b.hi))
        .collect();
    let big = amp.iter().copied().fold(0.0, multisolver::prec::nan_max);
    let hi = amp[amp.len().saturating_sub(top)..]
        .iter()
        .copied()
        .fold(0.0, multisolver::prec::nan_max);
    hi / big
}

/// entry (i, j) of the N-point derivative matrix, i != j mod N: (-1)^(i-j) cot((i-j) pi / N) / 2
fn d_full(d: i64, n: i64) -> DD {
    let (s, c) = sin_cos_pi(d, n);
    let v = (c / s).mul_f(0.5);
    if d.rem_euclid(2) == 0 {
        v
    } else {
        -v
    }
}

/// d/dtheta on the M = 8 B points of the grid of `parity`, in double-double: on the half grids the 2M-point matrix
/// folded with the symmetry, `D_ij = D2M_ij -+ D2M_i,j+M`
pub fn dmat<const B: usize>(parity: Parity) -> DMat<B> {
    let m = 8 * B;
    let n = period_points(parity, m);
    // an entry depends on i - jj only, which runs over -(2m - 1)..m: one d_full per offset (none at 0)
    let off = 2 * m as i64 - 1;
    let tab: Vec<DD> = (-off..m as i64)
        .map(|d| if d == 0 { DD::ZERO } else { d_full(d, n) })
        .collect();
    let mut hi = vec![0.0; m * m];
    let mut lo = vec![0.0; m * m];
    for i in 0..m {
        for j in 0..m {
            let mut v = DD::ZERO;
            let images: &[(usize, f64)] = match parity {
                Parity::Full => &[(j, 1.0)],
                Parity::Odd => &[(j, 1.0), (j + m, -1.0)],
                Parity::Even => &[(j, 1.0), (j + m, 1.0)],
            };
            for &(jj, sgn) in images {
                if jj != i {
                    v = v + tab[(i as i64 - jj as i64 + off) as usize].mul_f(sgn);
                }
            }
            hi[i * m + j] = v.hi;
            lo[i * m + j] = v.lo;
        }
    }
    DMat::<B>::from_rows(&hi, &lo)
}

/// A constant (8 B) x (8 B) matrix A as a double-double matrix and the f64 remainders of its entries,
/// c = RN(A - (hi + lo)): with the nearest double-double, hi + lo + c holds each entry to about 2^-159 relative where
/// hi + lo holds it to 2^-106. [`DMatC::apply`] adds c f on the quad- and octo-double lanes and applies hi + lo alone
/// on the others, whose arithmetic does not see c.
#[derive(Clone)]
pub struct DMatC<const B: usize> {
    /// the double-double matrix, the matrix to factor
    pub d: DMat<B>,
    /// the remainders, as a matrix with zero lo parts
    pub c: DMat<B>,
}

/// A borrowed derivative matrix with an optional remainder for quad- and octo-double lanes.
#[derive(Clone, Copy)]
pub struct DMatRef<'a, const B: usize> {
    pub d: &'a DMat<B>,
    pub c: Option<&'a DMat<B>>,
}

impl<const B: usize> DMatRef<'_, B> {
    /// Apply the matrix to one lane vector of the output.
    #[inline(always)]
    pub fn apply_lane<T: Lane>(&self, b: usize, f: &Fl<T, B>) -> T {
        match self.c {
            Some(c) if DMatC::<B>::wide::<T>() => self.d.apply_lane(b, f) + c.apply_lane(b, f),
            _ => self.d.apply_lane(b, f),
        }
    }

    /// Apply the matrix to the whole field.
    #[inline(always)]
    pub fn apply<T: Lane>(&self, f: &Fl<T, B>) -> Fl<T, B> {
        match self.c {
            Some(c) if DMatC::<B>::wide::<T>() => self.d.apply(f) + c.apply(f),
            _ => self.d.apply(f),
        }
    }

    /// Apply the matrix to coefficient j alone, leaving the other coefficients of out unchanged.
    pub fn apply_at<T: Lane>(&self, x: &Fl<T, B>, j: usize, out: &mut Fl<T, B>) {
        assert!(T::NJ > 0, "DMatC::apply_at: a lane without jet coefficients");
        if T::VAL_OD {
            out.set_coef_od(j, &self.apply(&x.coef_od(j)));
        } else if T::VAL_QD {
            out.set_coef_qd(j, &self.apply(&x.coef_qd(j)));
        } else {
            out.set_coef(j, &self.apply(&x.coef(j)));
        }
    }
}

impl<const B: usize> DMatC<B> {
    /// Borrow both parts without copying matrix storage.
    pub fn view(&self) -> DMatRef<'_, B> {
        DMatRef {
            d: &self.d,
            c: Some(&self.c),
        }
    }

    /// from the entries in octo-double, row-major (8 B)^2: hi = RN(A), lo = RN(A - hi), c = RN(A - hi - lo)
    pub fn from_od(a: &[OD]) -> Self {
        let m = 8 * B;
        assert_eq!(a.len(), m * m, "DMatC::from_od: entries for M = {m}");
        let (mut hi, mut lo) = (vec![0.0; m * m], vec![0.0; m * m]);
        for (k, x) in a.iter().enumerate() {
            hi[k] = x.to_f64();
            lo[k] = (*x - OD::from_f64(hi[k])).to_f64();
        }
        Self::with_remainder(DMat::<B>::from_rows(&hi, &lo), a)
    }

    /// the double-double matrix d as it is, with the remainders c = RN(A - (hi + lo)) of its entries against the
    /// entries A in octo-double, row-major: for a double-double matrix formed elsewhere whose bits are to be kept
    pub fn with_remainder(d: DMat<B>, a: &[OD]) -> Self {
        let m = 8 * B;
        assert_eq!(a.len(), m * m, "DMatC::with_remainder: entries for M = {m}");
        let mut c = vec![0.0; m * m];
        for i in 0..m {
            for j in 0..m {
                c[i * m + j] = (a[i * m + j] - OD::from_dd(d.cols[j].get(i))).to_f64();
            }
        }
        DMatC {
            d,
            c: DMat::<B>::from_rows(&c, &vec![0.0; m * m]),
        }
    }

    /// whether the lane T applies the remainders: its values are in quad- or octo-double
    #[inline(always)]
    pub fn wide<T: Lane>() -> bool {
        T::VAL_QD || T::VAL_OD
    }

    /// A f in the lane T: `d.apply(f)` on the f64 and double-double lanes, `d.apply(f) + c.apply(f)` on the quad- and
    /// octo-double lanes, each product in the lane's arithmetic (`MatLane::dmat_apply`)
    #[inline(always)]
    pub fn apply<T: Lane>(&self, f: &Fl<T, B>) -> Fl<T, B> {
        self.view().apply(f)
    }

    /// coefficient j of A x into coefficient j of out, on a jet lane (`Lane::NJ` > 0): [`DMatC::apply`] on the
    /// coefficient's values in the jet's own coefficient arithmetic (octo-, quad- or double-double), bitwise
    /// coefficient j of `apply(x)`; the other coefficients of out are left as they are
    pub fn apply_at<T: Lane>(&self, x: &Fl<T, B>, j: usize, out: &mut Fl<T, B>) {
        self.view().apply_at(x, j, out)
    }

    /// A 1, the row sums of the matrix as the lane T applies it ([`DMatC::apply`] of the constant 1). For a matrix
    /// meant to annihilate constants they are its entries' rounding, unless its entries cancel in pairs as
    /// [`dmat_c`]'s do, so a solve split as f = 1 + X, (A + K) X = r - (A + K) 1, is exact for the matrix applied
    /// only with this A 1 on the right side.
    pub fn row_sums<T: Lane>(&self) -> Fl<T, B> {
        self.apply(&Fl::<T, B>::splat(DD::ONE))
    }
}

/// below this fraction of an entry's scale a part of its expansion is the rounding of its evaluation (octo-double,
/// about 2^-410 of the scale), not of its value: an entry that its leading parts hold exactly gets zero parts after
/// them (a cotangent of an odd multiple of pi / 2 or of pi / 4, images that sum to a dyadic rational)
const PART_FLOOR: f64 = f64::from_bits((1023 - 300) << 52);

/// x as its greedy round-to-nearest expansion, the parts from the first below `PART_FLOOR` scale on set to zero
fn flush(x: OD, scale: f64) -> OD {
    let floor = PART_FLOOR * scale;
    let mut parts = [0.0; 8];
    let mut r = x;
    for p in parts.iter_mut() {
        let v = r.to_f64();
        if v.abs() <= floor {
            break;
        }
        *p = v;
        r = r - OD::from_f64(v);
    }
    OD::new(parts)
}

/// entry (i, j) of the N-point derivative matrix in octo-double, i != j mod N, as [`d_full`]: odd in the offset d
/// bit for bit, as the reduction of [`sin_cos_pi_od`] maps -d to the negated remainder
fn d_full_od(d: i64, n: i64) -> OD {
    let (s, c) = sin_cos_pi_od(d, n);
    let v = (c / s).mul_f(0.5);
    if d.rem_euclid(2) == 0 {
        v
    } else {
        -v
    }
}

/// The entries of d/dtheta on the M = 8 B points of the grid of `parity` in octo-double, row-major: [`dmat`]'s sums
/// over the images with cotangents from [`sin_cos_pi_od`], to about 2^-410 of each entry's scale (the sum of
/// max(|t|, 1) over its terms t), each expansion cut where its parts fall below 2^-300 of that scale, so that an entry
/// with a dyadic value is exactly it. The entries at offsets d and -d are negatives of each other bit for bit, so the
/// rows of the even and full grids' matrices sum to zero exactly.
pub fn dmat_od<const B: usize>(parity: Parity) -> Vec<OD> {
    let m = 8 * B;
    let n = period_points(parity, m);
    let off = 2 * m as i64 - 1;
    let tab: Vec<OD> = (-off..m as i64)
        .map(|d| if d == 0 { OD::ZERO } else { d_full_od(d, n) })
        .collect();
    let mut a = vec![OD::ZERO; m * m];
    for i in 0..m {
        for j in 0..m {
            let images: &[(usize, f64)] = match parity {
                Parity::Full => &[(j, 1.0)],
                Parity::Odd => &[(j, 1.0), (j + m, -1.0)],
                Parity::Even => &[(j, 1.0), (j + m, 1.0)],
            };
            let (mut v, mut s) = (OD::ZERO, 0.0);
            for &(jj, sgn) in images {
                if jj != i {
                    let t = tab[(i as i64 - jj as i64 + off) as usize].mul_f(sgn);
                    v = v + t;
                    s += t.to_f64().abs().max(1.0);
                }
            }
            a[i * m + j] = flush(v, s);
        }
    }
    a
}

/// d/dtheta on the M = 8 B points of the grid of `parity` with the remainders of its double-double entries:
/// [`DMatC::from_od`] of [`dmat_od`]. hi + lo is the round-to-nearest double-double of each entry, which [`dmat`]'s
/// double-double arithmetic can miss in the last bit of lo; `DMatC::with_remainder(dmat(parity), &dmat_od(parity))`
/// keeps [`dmat`]'s bits instead.
pub fn dmat_c<const B: usize>(parity: Parity) -> DMatC<B> {
    DMatC::from_od(&dmat_od::<B>(parity))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A constant field (1, its lo part 1e-17) moved from 24 points to 48 keeps its value to 1e-30. The control: with
    /// the analysis factor rounded to the f64 1 / 24, as before, it misses by more than 1e-17.
    #[test]
    fn resampler_factor_in_double_double() {
        let f = vec![DD::new(1.0, 1e-17); 24];
        let err = |r: &Resampler| {
            r.apply(&f)
                .iter()
                .map(|&v| (v - DD::new(1.0, 1e-17)).hi.abs())
                .fold(0.0, multisolver::prec::nan_max)
        };
        let mut r = Resampler::new(Parity::Full, 24, 48);
        let e = err(&r);
        assert!(e <= 1e-30, "{e:e}");
        r.ks.iter_mut().for_each(|k| k.1 = DD::from_f64(1.0 / 24.0));
        let c = err(&r);
        assert!(c > 1e-17, "control did not fire: {c:e}");
    }
    use crate::lane::DV;
    use multidouble::field::Fl;
    use multisolver::prec::nan_max;

    /// sin_cos against sin_cos_pi at multiples of pi / 7 and against f64 at random points; pass: 1e-30 and 1e-15
    #[test]
    fn sin_cos_agree() {
        for p in -30..30 {
            let x = PI.mul_f(p as f64) / DD::from_f64(7.0);
            let (s, c) = sin_cos(x);
            let (s2, c2) = sin_cos_pi(p, 7);
            assert!((s - s2).hi.abs() < 1e-30 && (c - c2).hi.abs() < 1e-30, "p {p}");
            assert!((s.hi - x.hi.sin()).abs() < 1e-15 && (c.hi - x.hi.cos()).abs() < 1e-15);
            // sin^2 + cos^2 = 1
            assert!((s * s + c * c - DD::ONE).hi.abs() < 1e-31);
        }
    }

    /// D applied to sin(k theta) and cos(k theta), k below the Nyquist harmonic, against k cos and -k sin; pass:
    /// 1e-29 (D's entries are O(M), each rounded to 2^-106)
    #[test]
    fn dmat_differentiates_harmonics() {
        const B: usize = 2;
        let m = 8 * B;
        for (parity, ks) in [
            (Parity::Odd, vec![1i64, 3, 5, 15]),
            (Parity::Even, vec![0i64, 2, 8, 14]),
            (Parity::Full, vec![0i64, 1, 4, 7]),
        ] {
            let d = dmat::<B>(parity);
            for &k in &ks {
                let samples = |f: &dyn Fn(usize) -> DD| {
                    let v: Vec<DD> = (0..m).map(f).collect();
                    let (h, l) = multidouble::dd::split(&v);
                    Fl::<DV, B>::load(&h, &l)
                };
                let s = samples(&|j| sin_cos_grid(parity, m, j, k).0);
                let c = samples(&|j| sin_cos_grid(parity, m, j, k).1);
                let ds = d.apply(&s);
                let dc = d.apply(&c);
                for j in 0..m {
                    let kf = k as f64;
                    let e1 = (ds.get(j) - c.get(j).mul_f(kf)).hi.abs();
                    let e2 = (dc.get(j) + s.get(j).mul_f(kf)).hi.abs();
                    assert!(e1 < 1e-29 && e2 < 1e-29, "{parity:?} k {k} j {j}: {e1:e} {e2:e}");
                }
            }
        }
    }

    /// |a - b| in octo-double, as an f64
    fn od_diff(a: OD, b: OD) -> f64 {
        (a - b).to_f64().abs()
    }

    /// arctan(1 / n) in octo-double by its series, n >= 5: terms to below 1e-140
    fn atan_inv(n: f64) -> OD {
        let x = OD::from_f64(1.0) / OD::from_f64(n);
        let x2 = x * x;
        let (mut s, mut p) = (x, x);
        for k in 1..200 {
            p = -(p * x2);
            let t = p / OD::from_f64((2 * k + 1) as f64);
            s = s + t;
            if t.to_f64().abs() < 1e-140 {
                break;
            }
        }
        s
    }

    /// PI_OD against the parse of its 150 decimal digits (every part), and against Machin's formula
    /// pi = 16 arctan(1/5) - 4 arctan(1/239) in octo-double; pass: equal parts, and 1e-125
    #[test]
    fn pi_od_is_pi() {
        let parsed = OD::parse(
            "3.14159265358979323846264338327950288419716939937510582097494459230781640628620899862803482534211706798214808651328230664709384460955058223172535940813",
        )
        .unwrap();
        assert_eq!(parsed.x, PI_OD.x);
        let machin = atan_inv(5.0).mul_f(16.0) - atan_inv(239.0).mul_f(4.0);
        let e = od_diff(machin, PI_OD);
        println!("|Machin - PI_OD| = {e:.3e}");
        assert!(e < 1e-125, "{e:e}");
    }

    /// The control of `pi_od_is_pi`: pi in quad-double (its first four parts) must fail Machin's bound.
    #[test]
    fn pi_od_control_quad_parts_fail() {
        let mut q = PI_OD;
        q.x[4..].iter_mut().for_each(|v| *v = 0.0);
        let machin = atan_inv(5.0).mul_f(16.0) - atan_inv(239.0).mul_f(4.0);
        assert!(od_diff(machin, q) > 1e-125);
    }

    /// sin_cos_pi_od against sin_cos_pi in double-double (1e-31), sin^2 + cos^2 = 1 (1e-126), and the double angle
    /// sin 2x = 2 sin x cos x against the value at 2p (1e-125), for p / q over three periods and three q
    #[test]
    fn sin_cos_pi_od_agrees() {
        let mut worst = 0.0f64;
        for q in [7i64, 16, 40] {
            for p in -3 * q..3 * q {
                let (s, c) = sin_cos_pi_od(p, q);
                let (sd, cd) = sin_cos_pi(p, q);
                assert!(
                    (s.to_dd() - sd).hi.abs() < 1e-31 && (c.to_dd() - cd).hi.abs() < 1e-31,
                    "{p}/{q}"
                );
                let one = od_diff(s * s + c * c, OD::from_f64(1.0));
                let (s2, _) = sin_cos_pi_od(2 * p, q);
                let dbl = od_diff((s * c).mul_f(2.0), s2);
                worst = worst.max(one).max(dbl);
                assert!(one < 1e-126 && dbl < 1e-125, "{p}/{q}: {one:e} {dbl:e}");
            }
        }
        println!("sin_cos_pi_od: worst identity error {worst:.3e}");
    }

    /// The reduction modulo 2q: pass, sin and cos of (p / q) pi in octo-double and double-double equal those of the
    /// reduced p bit for bit for p near i64::MAX and i64::MIN and q up to 10^15, where 4p + q would overflow.
    #[test]
    fn sin_cos_pi_reduces_large_p() {
        for q in [7i64, 40, 1_000_000_000_000_000] {
            for p in [i64::MAX, i64::MAX - 5, i64::MIN, i64::MIN + 3] {
                let pr = (p as i128).rem_euclid(2 * q as i128) as i64;
                assert_eq!(sin_cos_pi_od(p, q), sin_cos_pi_od(pr, q), "{p}/{q}");
                assert_eq!(sin_cos_pi(p, q), sin_cos_pi(pr, q), "{p}/{q}");
            }
        }
    }

    /// The control of `sin_cos_pi_reduces_large_p`: the angle half a period on (p + q) must differ, its sine and
    /// cosine negated, in octo-double and in double-double.
    #[test]
    fn sin_cos_pi_reduction_control_half_period_differs() {
        let (p, q) = (i64::MAX - 5, 40);
        let pr = (p as i128).rem_euclid(2 * q as i128) as i64;
        let (s, c) = sin_cos_pi_od(pr + q, q);
        assert_ne!(sin_cos_pi_od(p, q), (s, c));
        assert_eq!(sin_cos_pi_od(p, q), (-s, -c));
        let (s, c) = sin_cos_pi(pr + q, q);
        assert_ne!(sin_cos_pi(p, q), (s, c));
        assert_eq!(sin_cos_pi(p, q), (-s, -c));
    }

    /// sin and cos of x, |x| <= 2^-50, in octo-double by their Taylor series to x^21 (the next term is below 2^-1100
    /// relative), formed here from x alone
    fn small_angle(x: OD) -> (OD, OD) {
        let (mut s, mut c) = (OD::from_f64(0.0), OD::from_f64(0.0));
        let mut t = OD::from_f64(1.0);
        for k in 0..22 {
            if k % 2 == 0 {
                c = c + if k % 4 == 0 { t } else { -t };
            } else {
                s = s + if k % 4 == 1 { t } else { -t };
            }
            t = t * x / OD::from_f64((k + 1) as f64);
        }
        (s, c)
    }

    /// the denominators past f64's integers: 2^53 + 1 (2q is not an f64), 2^62 (2q = 2^63 overflows i64) and
    /// i64::MAX, with p = 1, 3 and -5
    const LARGE_Q: [i64; 3] = [(1 << 53) + 1, 1 << 62, i64::MAX];

    /// the largest error of a (sin, cos) evaluation of p pi / q against `small_angle`, relative, for each large q
    fn large_q_error(f: impl Fn(i64, i64) -> (OD, OD)) -> [f64; 3] {
        LARGE_Q.map(|q| {
            let mut worst = 0.0f64;
            for p in [1i64, 3, -5] {
                let qd = OD::new([
                    q as f64,
                    (q as i128 - (q as f64) as i128) as f64,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ]);
                let x = PI_OD.mul_f(p as f64) / qd;
                let (s0, c0) = small_angle(x);
                let (s, c) = f(p, q);
                worst = worst.max((od_diff(s, s0) / s0.to_f64().abs()).max(od_diff(c, c0)));
            }
            worst
        })
    }

    /// Large denominators: pass, sin_cos_pi_od within 1e-125 and sin_cos_pi within 1e-31 of the small-angle series
    /// at p / q for q = 2^53 + 1, 2^62 and i64::MAX (relative for sin).
    #[test]
    fn sin_cos_pi_takes_large_denominators() {
        let eo = large_q_error(sin_cos_pi_od);
        let ed = large_q_error(|p, q| {
            let (s, c) = sin_cos_pi(p, q);
            (OD::from_dd(s), OD::from_dd(c))
        });
        println!("large q: od {eo:?}, dd {ed:?}");
        assert!(
            eo.iter().all(|&e| e < 1e-125) && ed.iter().all(|&e| e < 1e-31),
            "{eo:?} {ed:?}"
        );
    }

    /// The controls of `sin_cos_pi_takes_large_denominators`: the former remainder, num and 2q rounded to f64 (and 2q
    /// formed in i64, wrapping where it overflows), must fail both bounds at every q: by the rounding of 2q at
    /// 2^53 + 1, by the overflow at 2^62 and i64::MAX.
    #[test]
    fn sin_cos_pi_large_q_control_former_remainder_fails() {
        let former = |p: i64, q: i64| {
            let (n, num, _) = reduce_pi(p, q);
            let r = PI_OD.mul_f(num as f64) / OD::from_f64(q.wrapping_mul(2) as f64);
            let (s, c) = sin_cos_series_od(r, 1e-136);
            match n.rem_euclid(4) {
                0 => (s, c),
                1 => (c, -s),
                2 => (-s, -c),
                _ => (-c, s),
            }
        };
        let eo = large_q_error(former);
        let ed = large_q_error(|p, q| {
            let (n, num, _) = reduce_pi(p, q);
            let r = PI.mul_f(num as f64) / DD::from_f64(q.wrapping_mul(2) as f64);
            let (s, c) = quadrant(n, sin_cos_series(r));
            (OD::from_dd(s), OD::from_dd(c))
        });
        println!("control, former remainder: od {eo:?}, dd {ed:?}");
        assert!(
            eo.iter().all(|&e| e >= 1e-125) && ed.iter().all(|&e| e >= 1e-31),
            "control did not fire: {eo:?} {ed:?}"
        );
    }

    /// The control of `sin_cos_pi_od_agrees`: the series stopped at terms below 1e-90 must fail sin^2 + cos^2 = 1 at
    /// some angle p pi / 160.
    #[test]
    fn sin_cos_pi_od_control_short_series_fails() {
        let worst = (1..40)
            .map(|p| {
                let (s, c) = sin_cos_series_od(PI_OD.mul_f(p as f64) / OD::from_f64(160.0), 1e-90);
                od_diff(s * s + c * c, OD::from_f64(1.0))
            })
            .fold(0.0f64, f64::max);
        println!("control, short series: sin^2 + cos^2 - 1 up to {worst:.3e}");
        assert!(worst > 1e-126, "{worst:e}");
    }

    /// the control: a harmonic of the wrong parity is not differentiated by the folded matrix (cos 2 theta on the
    /// odd grid)
    #[test]
    fn dmat_control_wrong_parity_fails() {
        const B: usize = 1;
        let m = 8 * B;
        let d = dmat::<B>(Parity::Odd);
        let v: Vec<DD> = (0..m).map(|j| sin_cos_grid(Parity::Odd, m, j, 2).1).collect();
        let (h, l) = multidouble::dd::split(&v);
        let c = Fl::<DV, B>::load(&h, &l);
        let s: Vec<DD> = (0..m).map(|j| sin_cos_grid(Parity::Odd, m, j, 2).0).collect();
        let dc = d.apply(&c);
        let err = (0..m)
            .map(|j| (dc.get(j) + s[j].mul_f(2.0)).hi.abs())
            .fold(0.0, nan_max);
        assert!(err > 1e-3, "{err:e}");
    }

    /// entry (i, j) of the folded matrix as the direct sum of d_full over its images, j's and j + M's
    fn direct(parity: Parity, m: usize, i: usize, j: usize) -> DD {
        let n = period_points(parity, m);
        let images: &[(usize, f64)] = match parity {
            Parity::Full => &[(j, 1.0)],
            Parity::Odd => &[(j, 1.0), (j + m, -1.0)],
            Parity::Even => &[(j, 1.0), (j + m, 1.0)],
        };
        images
            .iter()
            .filter(|&&(jj, _)| jj != i)
            .fold(DD::ZERO, |v, &(jj, sgn)| v + d_full(i as i64 - jj as i64, n).mul_f(sgn))
    }

    /// the number of entries of dmat::<B> whose hi or lo bits differ from `direct` at (i, j), or at (j, i) when
    /// `transposed`, over the three grids
    fn differing<const B: usize>(transposed: bool) -> usize {
        let m = 8 * B;
        let mut n = 0;
        for parity in [Parity::Odd, Parity::Even, Parity::Full] {
            let d = dmat::<B>(parity);
            for i in 0..m {
                for (j, col) in d.cols.iter().enumerate() {
                    let (a, b) = (
                        col.get(i),
                        if transposed {
                            direct(parity, m, j, i)
                        } else {
                            direct(parity, m, i, j)
                        },
                    );
                    n += usize::from(a.hi.to_bits() != b.hi.to_bits() || a.lo.to_bits() != b.lo.to_bits());
                }
            }
        }
        n
    }

    /// dmat forms each offset's d_full once; pass: every entry equals the direct sum over its images, hi and lo bits,
    /// on the three grids at M = 8, 16 and 32
    #[test]
    fn dmat_equals_direct_sums() {
        assert_eq!(
            (differing::<1>(false), differing::<2>(false), differing::<4>(false)),
            (0, 0, 0)
        );
    }

    /// The control of `dmat_equals_direct_sums`: against the direct sums of the transposed matrix the entries must
    /// differ at every M.
    #[test]
    fn dmat_control_transposed_differs() {
        assert!(differing::<1>(true) > 0 && differing::<2>(true) > 0 && differing::<4>(true) > 0);
    }
}
