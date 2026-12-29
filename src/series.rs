//! Series at a regular singular point whose coefficients are periodic in theta: each order is one periodic linear
//! system, solved in every lane type the engine evaluates.
//!
//! A field f(x, theta) = sum_k f_k(theta) x^k that is slaved at a regular singular point x = 0 meets at order k a
//! system
//!
//! ```text
//! L_k f_k = (omega D + diag kappa_k) f_k = r_k,
//! ```
//!
//! D the derivative of the field's parity sector on the M points ([`crate::periodic::dmat`]), omega a frequency, and
//! kappa_k the field that multiplies f_k: k from x d/dx, times that term's coefficient at x = 0, plus the field's own
//! coefficient at x = 0. r_k holds the orders below. The same system is a slaved field's order k when kappa depends on
//! x: with kappa(x) = kappa_0 + sum_j kappa_j x^j, order k of (omega D + kappa(x)) f = r(x) is
//! L_0 f_k = r_k - sum_{j=1..k} kappa_j f_(k-j).
//!
//! The factors are formed once per evaluation from the double-double values ([`PeriodicLu::factor`],
//! [`series_lus`], in `Equations::prepare`), and [`PeriodicLu::solve`] solves the lane's own system with them:
//!
//! * values in double-double by the factors, in quad- and octo-double refined with the residual in the lane's
//!   precision (Moler, J. ACM 14, 316 (1967));
//! * a tangent (`Du`, `Qu`, `Ou`, `Oun`, `Dc`, the f64 tangents of `Fu`, `Fun`, `Dtn`) by the differentiated system,
//!   L f_d = r_d - (omega_d D + diag kappa_d) f_v;
//! * a jet (`Jet`, `QJet`, `OJet`) order by order, L f_j = r_j - sum_{i=1..j} (omega_i D + diag kappa_i) f_(j-i);
//! * at the growth rate lambda of a mode-matrix evaluation ([`crate::mode`]), whose t-derivative omega D shifts a
//!   tangent by lambda times itself, the tangents by L + lambda (a real rate) or by the real form of the complex
//!   system (a complex one, on `Dc` and on the two tangents of `Qun<2>` and `Oun<2>`, its real and imaginary parts).
//!
//! With f64 factors ([`PeriodicLu::factor_f64`], [`series_lus_f64`]) the double-double solves are refined as well, by
//! f64 solves with the residual in double-double. A factorization in double-double costs about M^3 / 3 operations of
//! that precision and an evaluation of the values solves with it once, so there the f64 factors take most of the work
//! away.
//!
//! The solves apply D through a [`Derivative`]: the double-double matrix the factors were formed from ([`DMat`]), the
//! same with the remainders of its entries on the quad- and octo-double lanes ([`DMatC`]), either of them on a team's
//! threads ([`OnTeam`]), or the caller's own. The f64 lanes solve by the factors' hi parts, or by the
//! double-double factors and round ([`PeriodicLu::f64_dd`]).
//!
//! The lanes' constants that are not exact in double-double (1/k, the coefficients of a change of variable) enter
//! through [`crate::lane::LaneConst`]; the scaled variable x / 2^s that keeps a series' coefficients near one
//! (multidouble's `dd::pow2_near`) and Horner's rule (`horner`) are multidouble's.
#[cfg(feature = "mutate")]
use crate::control::Control;
use crate::lane::{BaseLane, DMat, Dc, Lane, DV, OV, QV};
use crate::mode::Rate;
use crate::periodic::{DMatC, DMatRef};
use crate::team::{Slots, Team};
use multidouble::dd::DD;
use multidouble::field::{FieldSolve, Fl};
use multidouble::linalg::{ld_for, DDLu};
use multidouble::native::F8;
use rayon::prelude::*;
use std::any::Any;
use std::cell::RefCell;

/// Refinement steps of a periodic solve: `qd` for quad-double values and jets, `od` for octo-double ones, one more
/// for a tangent, whose first solve leaves out the matrix's derivative. With factors to double-double each step
/// gains about cond(L) 2^-104, so the defaults reach the lane's precision where cond(L) is below about 10^10
/// (quad-double) and 10^6 (octo-double).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Refine {
    pub qd: usize,
    pub od: usize,
}

impl Default for Refine {
    fn default() -> Self {
        Refine { qd: 2, od: 4 }
    }
}

/// The derivative D that a periodic solve applies to its iterates ([`PeriodicLu::solve`], [`PeriodicLu::solve_at`]),
/// in each lane's own arithmetic: the right-hand sides of tangents and jet orders, and the refinement residuals. The
/// factors are those of its double-double matrix. [`DMat`] applies itself, and [`DMatC`] adds its remainders on the
/// quad- and octo-double lanes.
pub trait Derivative<const B: usize> {
    /// D f in the lane T
    fn apply<T: Lane>(&self, f: &Fl<T, B>) -> Fl<T, B>;

    /// The residual rhs - (rate.shift(f, omega D f) + kappa f) of the refinement of quad- and octo-double values and
    /// tangents (not jets). An implementation may form it another way, each lane vector on its own thread, say, but
    /// must give these bits.
    #[inline(always)]
    fn residual<T: Lane>(&self, rhs: &Fl<T, B>, kappa: &Fl<T, B>, omega: T, f: &Fl<T, B>, rate: Rate) -> Fl<T, B> {
        *rhs - (rate.shift(f, self.apply(f).mul_t(omega)) + *kappa * *f)
    }
}

impl<const B: usize> Derivative<B> for DMat<B> {
    #[inline(always)]
    fn apply<T: Lane>(&self, f: &Fl<T, B>) -> Fl<T, B> {
        DMat::<B>::apply(self, f)
    }
}

impl<const B: usize> Derivative<B> for DMatC<B> {
    #[inline(always)]
    fn apply<T: Lane>(&self, f: &Fl<T, B>) -> Fl<T, B> {
        DMatC::<B>::apply(self, f)
    }
}

impl<const B: usize> Derivative<B> for DMatRef<'_, B> {
    #[inline(always)]
    fn apply<T: Lane>(&self, f: &Fl<T, B>) -> Fl<T, B> {
        DMatRef::<B>::apply(self, f)
    }
}

/// A derivative whose lane vectors can be formed apart, for [`OnTeam`]
pub trait LaneDerivative<const B: usize>: Derivative<B> {
    /// lane vector b of `apply(f)`, bit for bit
    fn apply_lane<T: Lane>(&self, b: usize, f: &Fl<T, B>) -> T;
}

impl<const B: usize> LaneDerivative<B> for DMat<B> {
    #[inline(always)]
    fn apply_lane<T: Lane>(&self, b: usize, f: &Fl<T, B>) -> T {
        DMat::<B>::apply_lane(self, b, f)
    }
}

impl<const B: usize> LaneDerivative<B> for DMatC<B> {
    #[inline(always)]
    fn apply_lane<T: Lane>(&self, b: usize, f: &Fl<T, B>) -> T {
        self.view().apply_lane(b, f)
    }
}

impl<const B: usize> LaneDerivative<B> for DMatRef<'_, B> {
    #[inline(always)]
    fn apply_lane<T: Lane>(&self, b: usize, f: &Fl<T, B>) -> T {
        DMatRef::<B>::apply_lane(self, b, f)
    }
}

/// The derivative d with its products and refinement residuals on the quad- and octo-double lanes formed by a team,
/// one job per lane vector, bit for bit d's. The other lanes' products are too short to share and are d's own.
///
/// The solves of an endpoint series follow one another, so a series that is evaluated alone, as in a residual, has no
/// other work for the threads. One team serves one evaluation at a time: `OnTeam` is not `Sync`, and evaluations that
/// run together, as a Jacobian's columns do, each need a team of their own.
pub struct OnTeam<'a, D> {
    pub d: &'a D,
    pub team: &'a RefCell<Team>,
}

impl<D> OnTeam<'_, D> {
    /// the field whose lane vector b is f(b), each formed by one job
    fn lanes<T: Lane, const B: usize>(&self, f: impl Fn(usize) -> T + Sync) -> Fl<T, B> {
        let out = Slots::new(B, T::zero());
        // SAFETY: job b writes slot b alone
        self.team.borrow_mut().run(B, &|b| unsafe { out.set(b, f(b)) });
        // SAFETY: the run that wrote the slots has returned
        Fl(std::array::from_fn(|b| unsafe { out.get(b) }))
    }
}

impl<D: LaneDerivative<B> + Sync, const B: usize> Derivative<B> for OnTeam<'_, D> {
    fn apply<T: Lane>(&self, f: &Fl<T, B>) -> Fl<T, B> {
        if !DMatC::<B>::wide::<T>() {
            return self.d.apply(f);
        }
        let d = self.d;
        self.lanes(|b| d.apply_lane(b, f))
    }

    fn residual<T: Lane>(&self, rhs: &Fl<T, B>, kappa: &Fl<T, B>, omega: T, f: &Fl<T, B>, rate: Rate) -> Fl<T, B> {
        if !DMatC::<B>::wide::<T>() {
            return self.d.residual(rhs, kappa, omega, f, rate);
        }
        let d = self.d;
        self.lanes(|b| {
            let df = Fl::<T, 1>([d.apply_lane(b, f) * omega]);
            rhs.0[b] - (rate.shift(&Fl::<T, 1>([f.0[b]]), df).0[0] + kappa.0[b] * f.0[b])
        })
    }
}

/// The factors of L = omega D + diag kappa on the M = 8 B points at the double-double values, the preconditioner of
/// the lane solves ([`PeriodicLu::solve`]), with those of the tangents' systems at a mode matrix's rate. The rate and
/// the factors are fixed together: another rate takes a new factorization ([`PeriodicLu::factor_rate`]).
#[derive(Clone)]
pub struct PeriodicLu {
    /// L at the values, M x M
    lu: DDLu,
    /// L + re(lambda), the tangents' matrix at a real rate (`None` at rate zero and at a complex rate)
    lu_t: Option<DDLu>,
    /// [[L + re, -im], [im, L + re]] on (f_re, f_im), the complex tangents' matrix at a complex rate, 2M x 2M
    lu_c: Option<DDLu>,
    rate: Rate,
    pub refine: Refine,
    /// whether the f64 lanes solve by the double-double factors, their f64 right-hand sides exact in double-double,
    /// and round the solution to f64, values and tangents alike; by the factors' hi parts in f64 otherwise (the
    /// default)
    pub f64_dd: bool,
    /// whether `lu` and `lu_t` are f64 factors ([`PeriodicLu::factor_f64`])
    low: bool,
    /// Refinement steps of a double-double solve by f64 factors: the solution is a first f64 solve and one more per
    /// step, of the residual in double-double. Each step gains about cond(L) 2^-53, so the default 3 reaches
    /// double-double where cond(L) is below about 10^7. Double-double factors do not read it.
    pub f64_steps: usize,
    #[cfg(feature = "mutate")]
    control: Control,
}

/// omega D column-major with the leading dimension of the factors, hi and lo parts: the matrix every order's L adds
/// its diagonal to, formed once for a table of orders
pub(crate) struct Base {
    pub(crate) m: usize,
    pub(crate) ld: usize,
    pub(crate) hi: Vec<f64>,
    pub(crate) lo: Vec<f64>,
}

impl Base {
    pub(crate) fn new<const B: usize>(d: &DMat<B>, omega: DD) -> Self {
        let m = 8 * B;
        let ld = ld_for(m);
        let (mut hi, mut lo) = (vec![0.0; ld * m], vec![0.0; ld * m]);
        for (j, c) in d.cols.iter().enumerate() {
            c.muls(omega)
                .store(&mut hi[j * ld..j * ld + m], &mut lo[j * ld..j * ld + m]);
        }
        Base { m, ld, hi, lo }
    }

    /// the factors of the base plus diag(kappa + shift), those of its entries rounded to f64 with `low`
    fn factor(&self, kappa: &[DD], shift: DD, low: bool) -> Result<DDLu, String> {
        let (m, ld) = (self.m, self.ld);
        assert_eq!(
            kappa.len(),
            m,
            "PeriodicLu: kappa has {} values for {m} points",
            kappa.len()
        );
        let (mut h, mut l) = (self.hi.clone(), self.lo.clone());
        for (i, &k) in kappa.iter().enumerate() {
            let v = DD {
                hi: h[i * ld + i],
                lo: l[i * ld + i],
            } + (k + shift);
            h[i * ld + i] = v.hi;
            l[i * ld + i] = v.lo;
        }
        if low {
            return DDLu::factor_f64(m, ld, h, false);
        }
        DDLu::factor(m, ld, h, l, false)
    }

    /// the factors of the real 2M x 2M form [[A + re, -im], [im, A + re]], A the base plus diag kappa
    fn factor_complex(&self, kappa: &[DD], rate: Rate) -> Result<DDLu, String> {
        let (m, ld) = (self.m, self.ld);
        let m2 = 2 * m;
        let ld2 = ld_for(m2);
        let (mut h, mut l) = (vec![0.0; ld2 * m2], vec![0.0; ld2 * m2]);
        for j in 0..m {
            for i in 0..m {
                let (a, b) = (self.hi[j * ld + i], self.lo[j * ld + i]);
                h[j * ld2 + i] = a;
                l[j * ld2 + i] = b;
                h[(j + m) * ld2 + i + m] = a;
                l[(j + m) * ld2 + i + m] = b;
            }
            h[(j + m) * ld2 + j] = -rate.im.hi;
            l[(j + m) * ld2 + j] = -rate.im.lo;
            h[j * ld2 + j + m] = rate.im.hi;
            l[j * ld2 + j + m] = rate.im.lo;
        }
        for (i, &k) in kappa.iter().enumerate() {
            for ii in [i, i + m] {
                let v = DD {
                    hi: h[ii * ld2 + ii],
                    lo: l[ii * ld2 + ii],
                } + (k + rate.re);
                h[ii * ld2 + ii] = v.hi;
                l[ii * ld2 + ii] = v.lo;
            }
        }
        DDLu::factor(m2, ld2, h, l, false)
    }

    /// the factors at kappa and at the rate's tangent systems, in f64 with `low` but for a complex rate's
    fn lu(&self, kappa: &[DD], rate: Rate, low: bool) -> Result<PeriodicLu, String> {
        let lu = self.factor(kappa, DD::ZERO, low)?;
        let (lu_t, lu_c) = if rate.im.hi != 0.0 {
            (None, Some(self.factor_complex(kappa, rate)?))
        } else if rate.re.hi != 0.0 {
            (Some(self.factor(kappa, rate.re, low)?), None)
        } else {
            (None, None)
        };
        Ok(PeriodicLu {
            lu,
            lu_t,
            lu_c,
            rate,
            refine: Refine::default(),
            f64_dd: false,
            low,
            f64_steps: 3,
            #[cfg(feature = "mutate")]
            control: Control::None,
        })
    }
}

/// the solution (f_re, f_im) of the 2M x 2M real form of the complex tangents' system by its factors, the right-hand
/// side (re, im)
pub(crate) fn solve_complex<const B: usize>(lu2: &DDLu, re: &Fl<DV, B>, im: &Fl<DV, B>) -> [Fl<DV, B>; 2] {
    let m = 8 * B;
    let (mut hh, mut ll) = (vec![0.0; m], vec![0.0; m]);
    let mut b = vec![DD::ZERO; 2 * m];
    for (part, f) in [re, im].into_iter().enumerate() {
        f.store(&mut hh, &mut ll);
        for i in 0..m {
            b[part * m + i] = DD { hi: hh[i], lo: ll[i] };
        }
    }
    lu2.solve(&mut b);
    let part = |o: usize| {
        let (h, l): (Vec<f64>, Vec<f64>) = b[o..o + m].iter().map(|v| (v.hi, v.lo)).unzip();
        Fl::<DV, B>::load(&h, &l)
    };
    [part(0), part(m)]
}

/// The factors of the orders' systems L_k = omega D + diag kappa(k), k = 0..=order, at the double-double values, the
/// diagonals from `kappa(k)` (M values each), at the rate (zero but for a mode-matrix evaluation), the orders on
/// rayon tasks under `par`. omega D is formed once. An error names the lowest order whose factorization failed,
/// with or without `par`.
pub fn series_lus<const B: usize>(
    d: &DMat<B>,
    omega: DD,
    order: usize,
    kappa: impl Fn(usize) -> Vec<DD> + Sync,
    rate: Rate,
    par: bool,
) -> Result<Vec<PeriodicLu>, String> {
    orders(d, omega, order, kappa, rate, par, false)
}

/// [`series_lus`] with f64 factors ([`PeriodicLu::factor_f64`]): for evaluations with few solves per factorization,
/// such as a residual, one per order
pub fn series_lus_f64<const B: usize>(
    d: &DMat<B>,
    omega: DD,
    order: usize,
    kappa: impl Fn(usize) -> Vec<DD> + Sync,
    rate: Rate,
    par: bool,
) -> Result<Vec<PeriodicLu>, String> {
    orders(d, omega, order, kappa, rate, par, true)
}

fn orders<const B: usize>(
    d: &DMat<B>,
    omega: DD,
    order: usize,
    kappa: impl Fn(usize) -> Vec<DD> + Sync,
    rate: Rate,
    par: bool,
    low: bool,
) -> Result<Vec<PeriodicLu>, String> {
    let base = Base::new(d, omega);
    let one = |k: usize| {
        base.lu(&kappa(k), rate, low)
            .map_err(|e| format!("series_lus: order {k}: {e}"))
    };
    if par {
        // each order's result, then the first error in order: rayon's collect into a Result returns whichever
        // error a task meets first, which varies from run to run
        let all: Vec<Result<PeriodicLu, String>> = (0..=order).into_par_iter().map(one).collect();
        all.into_iter().collect()
    } else {
        (0..=order).map(one).collect()
    }
}

impl PeriodicLu {
    /// the factors of omega D + diag kappa (M values) at rate zero
    pub fn factor<const B: usize>(d: &DMat<B>, omega: DD, kappa: &[DD]) -> Result<Self, String> {
        Self::factor_rate(d, omega, kappa, Rate::ZERO)
    }

    /// the factors of omega D + diag kappa and of its tangents' systems at the rate
    pub fn factor_rate<const B: usize>(d: &DMat<B>, omega: DD, kappa: &[DD], rate: Rate) -> Result<Self, String> {
        Base::new(d, omega).lu(kappa, rate, false)
    }

    /// `factor_rate` with the matrix rounded to f64 and factored there. Every solve then refines with its residual in
    /// the lane's precision: the double-double lanes by [`PeriodicLu::f64_steps`] f64 solves, the quad- and
    /// octo-double lanes by two steps for each of [`Refine`]'s and two more. The f64 lanes solve as they do by
    /// double-double factors and do not read `f64_dd`. The accuracy is that of the double-double factors where
    /// cond(L) is far below 2^53. The bits differ. A complex rate's tangents keep double-double factors.
    pub fn factor_f64<const B: usize>(d: &DMat<B>, omega: DD, kappa: &[DD], rate: Rate) -> Result<Self, String> {
        Base::new(d, omega).lu(kappa, rate, true)
    }

    /// the factors of L at the values, their lo parts zero from `factor_f64`
    pub fn lu(&self) -> &DDLu {
        &self.lu
    }

    /// the factors of L + re(lambda) at a real rate, `None` at rate zero and at a complex rate
    pub fn lu_t(&self) -> Option<&DDLu> {
        self.lu_t.as_ref()
    }

    /// the factors of the 2M x 2M real form at a complex rate, `None` otherwise
    pub fn lu_c(&self) -> Option<&DDLu> {
        self.lu_c.as_ref()
    }

    /// the rate the factors were formed at
    pub fn rate(&self) -> Rate {
        self.rate
    }

    /// Sets the deliberate error of the solves ([`Control::PeriodicCoupling`], [`Control::RateUnshifted`],
    /// [`Control::RateResidual`]; `Control::None` to clear it), for a control.
    #[cfg(feature = "mutate")]
    pub fn set_control(&mut self, c: Control) {
        self.control = c;
    }

    /// whether the control c is set
    #[cfg(feature = "mutate")]
    fn is(&self, c: Control) -> bool {
        self.control == c
    }

    /// whether the right-hand sides of tangents and jet orders keep the matrix's derivative (not under
    /// `Control::PeriodicCoupling`)
    fn coupled(&self) -> bool {
        #[cfg(feature = "mutate")]
        {
            !self.is(Control::PeriodicCoupling)
        }
        #[cfg(not(feature = "mutate"))]
        {
            true
        }
    }

    /// whether the tangents are solved by the factors at rate zero (`Control::RateUnshifted`)
    fn unshifted(&self) -> bool {
        #[cfg(feature = "mutate")]
        {
            self.is(Control::RateUnshifted)
        }
        #[cfg(not(feature = "mutate"))]
        {
            false
        }
    }

    /// the rate of the refinement residual: the factors' own, zero under `Control::RateResidual`
    fn residual_rate(&self) -> Rate {
        #[cfg(feature = "mutate")]
        if self.is(Control::RateResidual) {
            return Rate::ZERO;
        }
        self.rate
    }

    /// the refinement steps in quad- or octo-double from `Refine`'s count
    fn wide_steps(&self, steps: usize) -> usize {
        if self.low {
            2 * steps + 2
        } else {
            steps
        }
    }

    /// The solution of (omega D + diag kappa + shift) x = rhs in double-double by the factors of that matrix: one
    /// solve, or with f64 factors a refinement of `f64_steps` steps
    fn solve_dd<const B: usize>(
        &self,
        lu: &DDLu,
        d: &impl Derivative<B>,
        omega: DV,
        kappa: &Fl<DV, B>,
        shift: DD,
        rhs: &Fl<DV, B>,
    ) -> Fl<DV, B> {
        if !self.low {
            return lu.solve_lanes(rhs);
        }
        let k = kappa.adds(shift);
        let mut x = lu.solve_lanes_hi(rhs);
        for _ in 0..self.f64_steps {
            x = x + lu.solve_lanes_hi(&d.residual(rhs, &k, omega, &x, Rate::ZERO));
        }
        x
    }

    /// The solution f of (omega D + diag kappa) f = rhs in the lane T, omega and kappa the lane's (with their
    /// tangents or series), these factors the double-double values': refined to quad- or octo-double on those lanes,
    /// a tangent's system differentiated, a jet's orders in turn, at the rate of the factors (the t-derivative omega
    /// D shifted by `Rate::shift`). d applies the matrix the factors were formed from ([`Derivative`]).
    ///
    /// The values' solve reads only the leading two parts of omega and kappa through the factors, so a lane whose
    /// omega or kappa differs from the factored ones by more than the double-double rounding needs the refinement's
    /// steps to absorb it: the quad- and octo-double lanes refine, the double-double lanes take the factored matrix as
    /// theirs. A jet or an f64 lane at a nonzero rate panics (`Rate::shift` admits neither), and so does a tangent
    /// lane other than `Dc`, `Qun<2>` and `Oun<2>` at a complex rate, which its tangents cannot carry.
    pub fn solve<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        omega: T,
        kappa: &Fl<T, B>,
        rhs: &Fl<T, B>,
    ) -> Fl<T, B> {
        let lu = &self.lu;
        let lu_t = match &self.lu_t {
            Some(t) if !self.unshifted() => t,
            _ => lu,
        };
        let rate = self.residual_rate();
        let coupled = self.coupled();
        if T::NJ > 0 {
            assert!(self.rate.is_zero(), "PeriodicLu::solve: a jet at a nonzero rate");
        }
        if T::NJ > 0 && T::VAL_OD {
            let om: Vec<OV> = (0..T::NJ).map(|j| omega.coef_od(j)).collect();
            let k0 = kappa.coef_od(0);
            return lu.solve_lanes_jet_refine_od(
                rhs,
                self.wide_steps(self.refine.od),
                |j, x, r| {
                    if coupled {
                        (r - d.apply(x).mul_t(om[j])) - kappa.coef_od(j) * *x
                    } else {
                        r
                    }
                },
                |r, x| *r - (d.apply(x).mul_t(om[0]) + k0 * *x),
            );
        }
        if (T::VAL_OD || T::VAL_QD) && T::NTD == 2 && self.rate.im.hi != 0.0 {
            let steps = self.wide_steps(if T::VAL_OD { self.refine.od } else { self.refine.qd } + 1);
            return self.solve_c2(d, omega, kappa, rhs, steps, rate);
        }
        if T::VAL_OD {
            let steps = self.wide_steps(self.refine.od + T::TANGENT as usize);
            return lu.solve_lanes_refine_t(lu_t, rhs, steps, |f| d.residual(rhs, kappa, omega, f, rate));
        }
        if T::NJ > 0 && T::VAL_QD {
            let om: Vec<QV> = (0..T::NJ).map(|j| omega.coef_qd(j)).collect();
            let k0 = kappa.coef_qd(0);
            return lu.solve_lanes_jet_refine(
                rhs,
                self.wide_steps(self.refine.qd),
                |j, x, r| {
                    if coupled {
                        (r - d.apply(x).mul_t(om[j])) - kappa.coef_qd(j) * *x
                    } else {
                        r
                    }
                },
                |r, x| *r - (d.apply(x).mul_t(om[0]) + k0 * *x),
            );
        }
        if T::VAL_QD {
            let steps = self.wide_steps(self.refine.qd + T::TANGENT as usize);
            return lu.solve_lanes_refine_t(lu_t, rhs, steps, |f| d.residual(rhs, kappa, omega, f, rate));
        }
        if T::NJ > 0 && self.low {
            let mut f = Fl::<T, B>::zero();
            for j in 0..T::NJ {
                self.solve_at(d, &omega, kappa, rhs, &mut f, j);
            }
            return f;
        }
        if T::NJ > 0 {
            return lu.solve_lanes_jet(rhs, |j, x, r| {
                if !coupled {
                    return r;
                }
                let dfv = d.apply::<DV>(x);
                let od = Fl::<DV, B>([omega.coef(j); B]);
                (r - dfv * od) - kappa.coef(j) * *x
            });
        }
        if T::VAL_F64 || T::TAN_F64 {
            assert!(self.rate.is_zero(), "PeriodicLu::solve: an f64 lane at a nonzero rate");
            // f64 values by the factors' hi parts, double-double values (Dtn) by the factors; f64 tangents by the
            // hi parts, each tangent's differentiated system; with f64_dd every solve by the factors, rounded
            let hi = !self.f64_dd || self.low;
            let fv = if T::VAL_F64 && hi {
                lu.solve_lanes_hi(&rhs.val())
            } else {
                self.solve_dd(lu, d, omega.val(), &kappa.val(), DD::ZERO, &rhs.val())
            };
            let z = Fl::<DV, B>::zero();
            let mut out = Fl::<T, B>::from_vt(&fv, &z);
            if !T::TANGENT {
                return out;
            }
            let fv8 = Fl::<F8, B>::from_vt(&fv, &z);
            let dfv = d.apply(&fv8);
            for k in 0..T::NT {
                let od = multidouble::dual::F8(omega.tan64(k));
                let r = if coupled {
                    (rhs.tan64(k) - dfv.mul_t(od)) - kappa.tan64(k) * fv8
                } else {
                    rhs.tan64(k)
                };
                let fd = if hi {
                    lu_t.solve_lanes_hi(&r.val())
                } else {
                    lu_t.solve_lanes(&r.val())
                };
                for b in 0..B {
                    out.0[b].set_tan64(k, fd.0[b].hi);
                }
            }
            return out;
        }
        if T::TANGENT {
            if let Some(f) = self.solve_dc(d, lu_t, omega, kappa, rhs, coupled) {
                return f;
            }
            assert!(
                self.rate.im.hi == 0.0,
                "PeriodicLu::solve: a complex rate needs complex tangents (Dc, Qun<2> or Oun<2>)"
            );
        }
        let (om, k0) = (omega.val(), kappa.val());
        let fv = self.solve_dd(lu, d, om, &k0, DD::ZERO, &rhs.val());
        if !T::TANGENT {
            return Fl::from_vt(&fv, &Fl::zero());
        }
        // one system per tangent: N on `Dun<N>`, one on every other double-double dual
        let dfv = d.apply::<DV>(&fv);
        let fd: Vec<Fl<DV, B>> = (0..T::NTD.max(1))
            .map(|k| {
                let r = if coupled {
                    let od = Fl::<DV, B>([omega.tan_k(k); B]);
                    (rhs.tan_k(k) - dfv * od) - kappa.tan_k(k) * fv
                } else {
                    rhs.tan_k(k)
                };
                self.solve_dd(lu_t, d, om, &k0, rate.re, &r)
            })
            .collect();
        Fl::from_vt_n(&fv, &fd)
    }

    /// `solve` on complex tangents (`Dc`, the mode matrix's lanes; `None` for any other lane): the value by the
    /// factors, the real and imaginary tangents by their differentiated systems, with L + re at a real rate and the
    /// 2M x 2M real form at a complex one
    fn solve_dc<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        lu_t: &DDLu,
        omega: T,
        kappa: &Fl<T, B>,
        rhs: &Fl<T, B>,
        coupled: bool,
    ) -> Option<Fl<T, B>> {
        let kappa = (kappa as &dyn Any).downcast_ref::<Fl<Dc, B>>()?;
        let rhs = (rhs as &dyn Any).downcast_ref::<Fl<Dc, B>>()?;
        let omega = (&omega as &dyn Any).downcast_ref::<Dc>()?;
        let (om, k0) = (BaseLane::val(*omega), kappa.val());
        let fv = self.solve_dd(&self.lu, d, om, &k0, DD::ZERO, &rhs.val());
        let (rr, ri) = if coupled {
            let dfv = d.apply::<DV>(&fv);
            let (or, oi) = (Fl::<DV, B>([omega.r; B]), Fl::<DV, B>([omega.i; B]));
            (
                (rhs.tan_re() - dfv * or) - kappa.tan_re() * fv,
                (rhs.tan_im() - dfv * oi) - kappa.tan_im() * fv,
            )
        } else {
            (rhs.tan_re(), rhs.tan_im())
        };
        let out = match &self.lu_c {
            Some(lu2) if !self.unshifted() => {
                let [re, im] = solve_complex(lu2, &rr, &ri);
                Fl::<Dc, B>::from_vri(&fv, &re, &im)
            }
            _ => {
                let [re, im] = [rr, ri].map(|r| self.solve_dd(lu_t, d, om, &k0, self.residual_rate().re, &r));
                Fl::<Dc, B>::from_vri(&fv, &re, &im)
            }
        };
        (&out as &dyn Any).downcast_ref::<Fl<T, B>>().copied()
    }

    /// `solve` on the quad- and octo-double lanes with two tangents (`Qun<2>`, `Oun<2>`) at a complex rate, the
    /// tangents the real and imaginary parts of one complex tangent: `FieldSolve::solve_lanes_refine_t`'s refinement
    /// with the two tangents solved together by the 2M x 2M real form, since the rate's imaginary part couples them
    fn solve_c2<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        omega: T,
        kappa: &Fl<T, B>,
        rhs: &Fl<T, B>,
        steps: usize,
        rate: Rate,
    ) -> Fl<T, B> {
        let lu = &self.lu;
        let lu2 = self
            .lu_c
            .as_ref()
            .expect("PeriodicLu: no complex factors at a complex rate");
        let unshifted = self.unshifted();
        let step = |r: &Fl<T, B>| {
            let (re, im) = (r.tan_k(0), r.tan_k(1));
            let t = if unshifted {
                [lu.solve_lanes(&re), lu.solve_lanes(&im)]
            } else {
                solve_complex(lu2, &re, &im)
            };
            Fl::<T, B>::from_vt_n(&lu.solve_lanes(&r.val()), &t)
        };
        let mut x = step(rhs);
        for _ in 0..steps {
            let r = d.residual(rhs, kappa, omega, &x, rate);
            x = x + step(&r);
        }
        x
    }

    /// `solve` for the coefficient of order j of a jet lane alone, into coefficient j of f, whose coefficients below
    /// j hold the orders solved before: r_j = rhs_j - sum_{i=1..j} (omega_i D + diag kappa_i) f_(j-i), then L f_j = r_j
    /// refined as `solve` refines each order, so that every coefficient is `solve`'s bit for bit. For a residual's
    /// series formed one order at a time (`Equations::ORDER_BY_ORDER`); jet lanes at rate zero only.
    pub fn solve_at<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        omega: &T,
        kappa: &Fl<T, B>,
        rhs: &Fl<T, B>,
        f: &mut Fl<T, B>,
        j: usize,
    ) {
        assert!(
            T::NJ > 0 && self.rate.is_zero(),
            "PeriodicLu::solve_at: jet lanes at rate zero"
        );
        let lu = &self.lu;
        let coupled = self.coupled();
        if T::VAL_OD {
            let mut r = rhs.coef_od(j);
            if coupled {
                for i in 1..=j {
                    let x = f.coef_od(j - i);
                    r = (r - d.apply(&x).mul_t(omega.coef_od(i))) - kappa.coef_od(i) * x;
                }
            }
            let (om0, k0) = (omega.coef_od(0), kappa.coef_od(0));
            let x = lu.solve_lanes_refine(&r, self.wide_steps(self.refine.od), |y| {
                r - (d.apply(y).mul_t(om0) + k0 * *y)
            });
            f.set_coef_od(j, &x);
        } else if T::VAL_QD {
            let mut r = rhs.coef_qd(j);
            if coupled {
                for i in 1..=j {
                    let x = f.coef_qd(j - i);
                    r = (r - d.apply(&x).mul_t(omega.coef_qd(i))) - kappa.coef_qd(i) * x;
                }
            }
            let (om0, k0) = (omega.coef_qd(0), kappa.coef_qd(0));
            let x = lu.solve_lanes_refine(&r, self.wide_steps(self.refine.qd), |y| {
                r - (d.apply(y).mul_t(om0) + k0 * *y)
            });
            f.set_coef_qd(j, &x);
        } else {
            let mut r = rhs.coef(j);
            if coupled {
                for i in 1..=j {
                    let x = f.coef(j - i);
                    let dfv = d.apply::<DV>(&x);
                    let od = Fl::<DV, B>([omega.coef(i); B]);
                    r = (r - dfv * od) - kappa.coef(i) * x;
                }
            }
            f.set_coef(j, &self.solve_dd(lu, d, omega.coef(0), &kappa.coef(0), DD::ZERO, &r));
        }
    }
}
