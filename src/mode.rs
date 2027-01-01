//! The mode matrix: the linearization of the shooting system about a background, for perturbations that grow as
//! exp(lambda t) in a variable t of the equations, and its determinant, whose zeros in lambda are the growth rates
//! of the background's modes.
//!
//! A perturbation exp(lambda t) g, with g of the background's form (periodic in t, say), has the t-derivative
//! exp(lambda t) (g_t + lambda g): every t-derivative of a perturbation gains lambda times the perturbation, while
//! the background's values are unchanged. The equations mark their t-derivatives with [`Rate::shift`], in the Taylor
//! recursion through `Work::rate` and in the endpoint maps through their preparation
//! ([`Equations::prepare_rate`]). The engine evaluates the linearization with complex tangents (multidouble's
//! `Dc`), so lambda may be complex; at a real lambda also with the real tangents of any precision
//! ([`Shooting::mode_matrix_real`]: `Du`, `Qu`, `Ou`), and at a complex one with two tangents in quad- or
//! octo-double as its real and imaginary parts ([`Shooting::mode_matrix_c`]: `Qun<2>`, `Oun<2>`), for a determinant
//! or a resolvent whose near-null direction lies below double-double's rounding of the entries.
//!
//! The mode matrix M(lambda) is that linearization over the block rows and the unknowns that are not globals: the
//! globals (an eigenvalue, a period) and the extra rows (phase conditions) belong to the background and are held
//! fixed. At lambda = 0 it is the Jacobian's leading block. det M(lambda) vanishes exactly where a mode
//! exp(lambda t) g solves the linearized problem, so the winding number of det M along a closed contour counts the
//! modes inside it (the argument principle).
mod interpolant;
mod staircase;

pub use interpolant::ModeInterpolant;

use crate::equations::{Equations, State};
use crate::jacobian::Seed;
use crate::lane::{BaseLane, Dc, Du, Lane, Ou, Qu, DV, OV, QV};
use crate::shooting::Shooting;
use multidouble::dd::DD;
use multidouble::dual::Tangents;
use multidouble::field::Fl;
use multidouble::linalg::{clu_logdet, ld_for};
use multidouble::native::{Oun, Qun};
use multidouble::od::OD;
use multidouble::precision::{Double, Precision};
use multidouble::qd::QD;
use multidouble::simd::Native;
use multisolver::prec::nan_max;
use rayon::prelude::*;
use staircase::{eliminate, Reach};
use std::any::{Any, TypeId};

/// The growth rate lambda = re + i im of a mode-matrix evaluation, zero for the residual, the Jacobian and the jets
/// (the default)
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rate {
    pub re: DD,
    pub im: DD,
}

impl Rate {
    pub const ZERO: Rate = Rate {
        re: DD::ZERO,
        im: DD::ZERO,
    };

    /// the rate re + i im
    pub fn new(re: DD, im: DD) -> Self {
        Rate { re, im }
    }

    /// whether the rate is zero (both parts' leading words)
    pub fn is_zero(&self) -> bool {
        self.re.hi == 0.0 && self.im.hi == 0.0
    }

    /// The t-derivative dx of the field x, shifted for the rate: dx plus lambda times x's tangent, its value
    /// unchanged. It is dx itself on lanes without a tangent and at rate zero, bit for bit. A real rate shifts the
    /// tangent of a dual in double-, quad- or octo-double (`Du`, `Qu`, `Ou`: d += lr d in the lane's precision, the
    /// rate entering exactly) and a complex one a complex tangent (`Dc`: re += lr re - li im, im += lr im + li re).
    /// The quad- and octo-double duals with two tangents (`Qun<2>`, `Oun<2>`) take a real rate on each tangent as
    /// `Qu` and `Ou` take it, and a complex one as the real and imaginary parts of one complex tangent, as `Dc` does
    /// ([`Shooting::mode_matrix_c`]). Every other lane with a nonzero rate panics.
    pub fn shift<T: Lane, const B: usize>(&self, x: &Fl<T, B>, dx: Fl<T, B>) -> Fl<T, B> {
        if self.is_zero() || !T::TANGENT {
            return dx;
        }
        let mut out = dx;
        if let Some(oc) = (&mut out as &mut dyn Any).downcast_mut::<Fl<Dc, B>>() {
            let xc = (x as &dyn Any)
                .downcast_ref::<Fl<Dc, B>>()
                .expect("x and dx have one lane type");
            let (a, b) = (DV::splat(self.re), DV::splat(self.im));
            for k in 0..B {
                let t = xc.0[k];
                oc.0[k].r = oc.0[k].r + (t.r * a - t.i * b);
                oc.0[k].i = oc.0[k].i + (t.i * a + t.r * b);
            }
            return out;
        }
        if let Some(oq) = (&mut out as &mut dyn Any).downcast_mut::<Fl<Qun<2>, B>>() {
            let xq = (x as &dyn Any)
                .downcast_ref::<Fl<Qun<2>, B>>()
                .expect("x and dx have one lane type");
            let (a, b) = (QV::splat(QD::from_dd(self.re)), QV::splat(QD::from_dd(self.im)));
            for k in 0..B {
                let t = xq.0[k].d;
                oq.0[k].d = self.shift_pair(oq.0[k].d, t, a, b);
            }
            return out;
        }
        if let Some(oo) = (&mut out as &mut dyn Any).downcast_mut::<Fl<Oun<2>, B>>() {
            let xo = (x as &dyn Any)
                .downcast_ref::<Fl<Oun<2>, B>>()
                .expect("x and dx have one lane type");
            let (a, b) = (OV::splat(OD::from_dd(self.re)), OV::splat(OD::from_dd(self.im)));
            for k in 0..B {
                let t = xo.0[k].d;
                oo.0[k].d = self.shift_pair(oo.0[k].d, t, a, b);
            }
            return out;
        }
        let real = self.im.hi == 0.0;
        if real {
            // the tangent alone: adding a zero to the value could renormalize its parts
            if let Some(oq) = (&mut out as &mut dyn Any).downcast_mut::<Fl<Qu, B>>() {
                let xq = (x as &dyn Any)
                    .downcast_ref::<Fl<Qu, B>>()
                    .expect("x and dx have one lane type");
                let a = QV::splat(QD::from_dd(self.re));
                for k in 0..B {
                    oq.0[k].d = oq.0[k].d + xq.0[k].d * a;
                }
                return out;
            }
            if let Some(oo) = (&mut out as &mut dyn Any).downcast_mut::<Fl<Ou, B>>() {
                let xo = (x as &dyn Any)
                    .downcast_ref::<Fl<Ou, B>>()
                    .expect("x and dx have one lane type");
                let a = OV::splat(OD::from_dd(self.re));
                for k in 0..B {
                    oo.0[k].d = oo.0[k].d + xo.0[k].d * a;
                }
                return out;
            }
        }
        assert!(
            TypeId::of::<T>() == TypeId::of::<Du>() && real,
            "Rate::shift: a real rate needs Du, Qu, Ou, Qun<2> or Oun<2> lanes and a complex one Dc lanes (or Qun<2>, \
             Oun<2>)"
        );
        out + Fl::from_vt(&Fl::zero(), &x.tan().muls(self.re))
    }

    /// The shift of two tangents d by x's tangents t, a = lr and b = li in the lanes' precision: at a real rate each
    /// d_k + t_k a, as `Qu` and `Ou` shift their one tangent; at a complex one (d_0 + (t_0 a - t_1 b), d_1 + (t_1 a
    /// + t_0 b)), as `Dc` shifts its real and imaginary parts
    fn shift_pair<V: BaseLane>(&self, d: [V; 2], t: [V; 2], a: V, b: V) -> [V; 2] {
        if self.im.hi == 0.0 {
            return [d[0] + t[0] * a, d[1] + t[1] * a];
        }
        [d[0] + (t[0] * a - t[1] * b), d[1] + (t[1] * a + t[0] * b)]
    }
}

/// The mode matrix M(lambda), n x n complex double-double, column-major with leading dimension ld: part q (hi, lo)
/// of the real part of entry (i, j) at `re[q][j ld + i]`, of the imaginary part at `im[q][j ld + i]`. Row i is
/// residual row i and column j unknown j, for the block rows and the unknowns before the globals.
#[derive(Clone, Debug)]
pub struct ModeMatrix {
    pub n: usize,
    pub ld: usize,
    pub re: Vec<Vec<f64>>,
    pub im: Vec<Vec<f64>>,
}

impl ModeMatrix {
    /// entry (i, j): (real part, imaginary part)
    pub fn at(&self, i: usize, j: usize) -> (DD, DD) {
        let k = j * self.ld + i;
        (
            DD {
                hi: self.re[0][k],
                lo: self.re[1][k],
            },
            DD {
                hi: self.im[0][k],
                lo: self.im[1][k],
            },
        )
    }

    /// (ln|det M|, arg det M in (-pi, pi]) by Gauss elimination with partial pivoting in complex double-double, the sums
    /// of ln|u_kk| and arg u_kk formed in f64. A matrix whose entries fill a staircase about the diagonal, as those of
    /// a shooting layout of several nodes do, is eliminated inside it, and any other by multidouble's `clu_logdet`.
    ///
    /// To check an elimination of your own that keeps to the staircase, compare it with `clu_logdet` of the matrix's
    /// arrays, which eliminates the whole matrix, and not with this one.
    pub fn logdet(self, par: bool) -> Result<(f64, f64), String> {
        self.check()?;
        let reach = Reach::of(&self);
        if reach.share() < 0.25 {
            return eliminate(self, &reach, &mut [], par, false);
        }
        let [rh, rl]: [Vec<f64>; 2] = self.re.try_into().map_err(|_| "ModeMatrix: 2 real parts".to_string())?;
        let [ih, il]: [Vec<f64>; 2] = self
            .im
            .try_into()
            .map_err(|_| "ModeMatrix: 2 imaginary parts".to_string())?;
        let (la, arg, _, _) = clu_logdet(self.n, self.ld, rh, rl, ih, il, par)?;
        Ok((la, arg))
    }

    /// M^-1 v for the complex columns v, each of n entries (real part, imaginary part), by the elimination of
    /// [`ModeMatrix::logdet`]: at a rate near a zero of the determinant, a step of inverse iteration to its mode
    pub fn solve(self, v: &[Vec<(DD, DD)>], par: bool) -> Result<Vec<Vec<(DD, DD)>>, String> {
        self.check()?;
        let (n, ld) = (self.n, self.ld);
        if v.iter().any(|v| v.len() != n) {
            return Err(format!("ModeMatrix::solve: a column without {n} entries"));
        }
        let part = |v: &[(DD, DD)], f: fn(&(DD, DD)) -> f64| {
            let mut p: Vec<f64> = v.iter().map(f).collect();
            p.resize(ld, 0.0);
            p
        };
        let split = |v: &Vec<(DD, DD)>| {
            [
                part(v, |x| x.0.hi),
                part(v, |x| x.0.lo),
                part(v, |x| x.1.hi),
                part(v, |x| x.1.lo),
            ]
        };
        let mut x: Vec<[Vec<f64>; 4]> = v.iter().map(split).collect();
        let reach = Reach::of(&self);
        eliminate(self, &reach, &mut x, par, false)?;
        let join = |x: [Vec<f64>; 4]| {
            (0..n)
                .map(|i| {
                    (
                        DD {
                            hi: x[0][i],
                            lo: x[1][i],
                        },
                        DD {
                            hi: x[2][i],
                            lo: x[3][i],
                        },
                    )
                })
                .collect()
        };
        Ok(x.into_iter().map(join).collect())
    }

    /// M v, and the largest row sum of |M_ij| |v_j|, against which a small product counts as zero
    pub fn times(&self, v: &[(DD, DD)]) -> (Vec<(DD, DD)>, f64) {
        assert_eq!(v.len(), self.n, "ModeMatrix::times: the length of v");
        let size = |x: (DD, DD)| (x.0.hi * x.0.hi + x.1.hi * x.1.hi).sqrt();
        let (mut out, mut sums) = (vec![(DD::ZERO, DD::ZERO); self.n], vec![0.0; self.n]);
        for (j, &x) in v.iter().enumerate() {
            for (i, (out, sum)) in out.iter_mut().zip(&mut sums).enumerate() {
                let a = self.at(i, j);
                if a.0.hi != 0.0 || a.1.hi != 0.0 {
                    *out = (out.0 + a.0 * x.0 - a.1 * x.1, out.1 + a.0 * x.1 + a.1 * x.0);
                    *sum += size(a) * size(x);
                }
            }
        }
        (out, sums.into_iter().fold(0.0, nan_max))
    }

    /// [`ModeMatrix::logdet`] inside the staircase, with the parallel updates leaving out a column: the control of their
    /// check
    #[cfg(feature = "mutate")]
    pub fn logdet_skipping(self, par: bool) -> Result<(f64, f64), String> {
        self.check()?;
        let reach = Reach::of(&self);
        eliminate(self, &reach, &mut [], par, true)
    }

    fn check(&self) -> Result<(), String> {
        let long = |p: &[Vec<f64>]| p.len() == 2 && p.iter().all(|v| v.len() >= self.ld * self.n);
        if self.ld < self.n || !self.ld.is_multiple_of(8) || !long(&self.re) || !long(&self.im) {
            return Err(format!(
                "ModeMatrix: {} columns of {} rows in two parts each are needed",
                self.n, self.ld
            ));
        }
        Ok(())
    }
}

impl<E: Equations<B>, const B: usize> Shooting<E, B> {
    /// the rate the engine hands the equations: the given one, its real part under `Control::RateReal`
    pub(crate) fn rate_used(&self, rate: Rate) -> Rate {
        #[cfg(feature = "mutate")]
        if self.control == crate::control::Control::RateReal {
            return Rate::new(rate.re, DD::ZERO);
        }
        rate
    }

    /// The mode matrix at the background z (double-double, 2 part arrays of length `len()`) and the growth rate:
    /// the block rows' derivatives along every unknown before the globals, each column one evaluation with complex
    /// tangents (`Dc`, a real unit tangent on the column's unknown; one per input field for a pointwise problem),
    /// the globals held at z, the Taylor steps given the rate (`Work::rate`) and the endpoint maps the preparation of
    /// `Equations::try_prepare_rate`, whose error it returns; projected rows (`Shooting::project_rows`) and
    /// `row_scale` act as on the Jacobian. It needs as many block rows as such unknowns (NL + NR = NF).
    pub fn mode_matrix(&self, z: &[&[f64]], rate: Rate, par: bool) -> Result<ModeMatrix, String> {
        self.check_z::<Double>(z)?;
        let n = self.off_global();
        if self.row_extra() != n {
            return Err(format!(
                "mode_matrix: {} block rows for {n} unknowns before the globals",
                self.row_extra()
            ));
        }
        let m = Self::M;
        let ld = ld_for(n);
        let rate = self.rate_used(rate);
        let g: Vec<Dc> = self.globals::<Double>(z).into_iter().map(Dc::splat).collect();
        #[cfg(feature = "mutate")]
        let prep = if self.control == crate::control::Control::RateNotPrepared {
            self.prep(z)?
        } else {
            self.prep_rate(z, rate)?
        };
        #[cfg(not(feature = "mutate"))]
        let prep = self.prep_rate(z, rate)?;
        #[cfg(feature = "mutate")]
        let steps = if self.control == crate::control::Control::RateNotInSteps {
            Rate::ZERO
        } else {
            rate
        };
        #[cfg(not(feature = "mutate"))]
        let steps = rate;
        let tasks: Vec<(usize, Seed)> = self
            .jac_tasks()
            .into_iter()
            .filter(|t| !matches!(t.1, Seed::Global(_)))
            .collect();
        let column = |&(b, seed): &(usize, Seed)| -> Vec<(DD, DD)> {
            let inp: Vec<Fl<Dc, B>> = self
                .input_offsets(b)
                .enumerate()
                .map(|(fi, o)| {
                    let t = match seed {
                        Seed::Field(f, j) if f == fi => Fl::<DV, B>::unit(j),
                        Seed::Points(f) if f == fi => Fl::<DV, B>::splat(DD::ONE),
                        _ => Fl::zero(),
                    };
                    Fl::from_vt(&self.load::<Double>(z, o), &t)
                })
                .collect();
            let s: State<Dc, B> = self.block_state_at::<Dc>(b, &inp, &g, &prep, steps);
            let mut out = Vec::with_capacity(E::NF * m);
            for sq in &s {
                let (tr, ti) = (sq.tan_re(), sq.tan_im());
                for i in 0..m {
                    out.push((tr.get(i), ti.get(i)));
                }
            }
            out
        };
        let cols: Vec<Vec<(DD, DD)>> = self.map_columns(&tasks, par, |t| t.0, column);
        let mut re = vec![vec![0.0; ld * n], vec![0.0; ld * n]];
        let mut im = vec![vec![0.0; ld * n], vec![0.0; ld * n]];
        let nf = E::NF;
        for (&(b, seed), col) in tasks.iter().zip(&cols) {
            let r0 = self.row_block(b);
            for (jj, cj) in self.column_range(b, seed).enumerate() {
                #[cfg(feature = "mutate")]
                if self.control == crate::control::Control::DropColumn(cj) {
                    continue;
                }
                for r in Self::task_rows(seed, jj) {
                    let k = cj * ld + r0 + r;
                    let (vr, vi) = col[r];
                    (re[0][k], re[1][k]) = (vr.hi, vr.lo);
                    (im[0][k], im[1][k]) = (vi.hi, vi.lo);
                }
            }
        }
        for b in 0..self.k() + 1 {
            let t = self.block_target(b);
            let r0 = self.row_block(b);
            for r in 0..nf * m {
                let k = (t + r) * ld + r0 + r;
                let v = DD {
                    hi: re[0][k],
                    lo: re[1][k],
                } - DD::ONE;
                (re[0][k], re[1][k]) = (v.hi, v.lo);
            }
        }
        // projected rows: Pi on both parts of the block's columns, -Pi on the target, Pi' (real) on the pinned unknowns
        self.project_columns::<Double>(&mut re, ld, n, true);
        self.project_columns::<Double>(&mut im, ld, n, false);
        if !self.row_scale.is_empty() {
            if self.row_scale.len() != self.rows() {
                return Err(format!(
                    "row_scale has {} factors for {} rows",
                    self.row_scale.len(),
                    self.rows()
                ));
            }
            for (i, &sr) in self.row_scale.iter().enumerate().take(n) {
                let s = DD::from_f64(sr);
                for j in 0..n {
                    let k = j * ld + i;
                    for part in [&mut re, &mut im] {
                        let v = DD {
                            hi: part[0][k],
                            lo: part[1][k],
                        } * s;
                        (part[0][k], part[1][k]) = (v.hi, v.lo);
                    }
                }
            }
        }
        Ok(ModeMatrix { n, ld, re, im })
    }

    /// The mode matrix at a real growth rate in the precision P: (PARTS column-major part arrays, ld), n x n with
    /// n = `off_global()` and ld = `ld_for(n)`, part q of entry (i, j) at `c[q][j ld + i]`; row i is residual row i
    /// and column j unknown j, as in [`Shooting::mode_matrix`]. Each column is one evaluation with P's dual lanes
    /// (`P::U`: `Du`, `Qu`, `Ou`) seeded as the Jacobian's (`jac_column_at`), the globals held at z, the Taylor steps
    /// given the rate (`Work::rate`) and the endpoint maps the preparation of `Equations::try_prepare_rate` at z's
    /// double-double parts, whose error it returns. The targets' -1, the projected rows and `row_scale` act as in
    /// `mode_matrix`, in P. The rate is double-double and enters the lanes exactly. At `Double` the matrix is
    /// `mode_matrix`'s real part at the same rate, bit for bit; at `Quad` and `Octo` every operation on the
    /// tangents, the rate's shift among them (`Rate::shift`), is in that precision. It needs as many block rows as
    /// such unknowns (NL + NR = NF).
    pub fn mode_matrix_real<P: Precision<Native>>(
        &self,
        z: &[&[f64]],
        rate: DD,
        par: bool,
    ) -> Result<(Vec<Vec<f64>>, usize), String> {
        self.check_z::<P>(z)?;
        let n = self.off_global();
        if self.row_extra() != n {
            return Err(format!(
                "mode_matrix_real: {} block rows for {n} unknowns before the globals",
                self.row_extra()
            ));
        }
        let m = Self::M;
        let ld = ld_for(n);
        let rate = self.rate_used(Rate::new(rate, DD::ZERO));
        let g = self.globals::<P>(z);
        #[cfg(feature = "mutate")]
        let prep = if self.control == crate::control::Control::RateNotPrepared {
            self.prep(z)?
        } else {
            self.prep_rate(z, rate)?
        };
        #[cfg(not(feature = "mutate"))]
        let prep = self.prep_rate(z, rate)?;
        #[cfg(feature = "mutate")]
        let steps = if self.control == crate::control::Control::RateNotInSteps {
            Rate::ZERO
        } else {
            rate
        };
        #[cfg(not(feature = "mutate"))]
        let steps = rate;
        let tasks: Vec<(usize, Seed)> = self
            .jac_tasks()
            .into_iter()
            .filter(|t| !matches!(t.1, Seed::Global(_)))
            .collect();
        let column = |t: &(usize, Seed)| self.jac_column_at::<P>(z, &g, &prep, steps, *t);
        let cols: Vec<Vec<P::Scalar>> = self.map_columns(&tasks, par, |t| t.0, column);
        let mut c: Vec<Vec<f64>> = (0..P::PARTS).map(|_| vec![0.0; ld * n]).collect();
        let at = crate::residual::matrix_entry::<P>;
        let put = |c: &mut [Vec<f64>], k: usize, v: P::Scalar| {
            for (q, cq) in c.iter_mut().enumerate() {
                cq[k] = P::part(v, q);
            }
        };
        let nf = E::NF;
        for (&(b, seed), col) in tasks.iter().zip(&cols) {
            let r0 = self.row_block(b);
            for (jj, cj) in self.column_range(b, seed).enumerate() {
                #[cfg(feature = "mutate")]
                if self.control == crate::control::Control::DropColumn(cj) {
                    continue;
                }
                for r in Self::task_rows(seed, jj) {
                    put(&mut c, cj * ld + r0 + r, col[r]);
                }
            }
        }
        for b in 0..self.k() + 1 {
            let t = self.block_target(b);
            let r0 = self.row_block(b);
            for r in 0..nf * m {
                let k = (t + r) * ld + r0 + r;
                let v = at(&c, k) - P::ONE;
                put(&mut c, k, v);
            }
        }
        // projected rows: Pi on the block's columns, -Pi on the target, Pi' on the pinned unknowns
        self.project_columns::<P>(&mut c, ld, n, true);
        if !self.row_scale.is_empty() {
            if self.row_scale.len() != self.rows() {
                return Err(format!(
                    "row_scale has {} factors for {} rows",
                    self.row_scale.len(),
                    self.rows()
                ));
            }
            for (i, &sr) in self.row_scale.iter().enumerate().take(n) {
                let s = P::from_dd(DD::from_f64(sr));
                for j in 0..n {
                    let k = j * ld + i;
                    let v = at(&c, k) * s;
                    put(&mut c, k, v);
                }
            }
        }
        Ok((c, ld))
    }

    /// The product M(rate) v of the mode matrix at a real growth rate and v, without the matrix, in the precision P:
    /// the n = `off_global()` rows of the block rows, as [`Shooting::jvp`] forms J v (one forward-mode pass per block,
    /// K + 1 dual evaluations in all against one per unknown for the matrix) with the rate's Taylor steps and
    /// preparation as in [`Shooting::mode_matrix_real`] and the globals held at z (their entries of v are not read).
    /// z and v are PARTS part arrays of length `len()`. The targets' -v, the projected rows and `row_scale` act as on
    /// J v. It equals `mode_matrix_real::<P>` at the same rate times v to P's rounding; at rate zero it is the block
    /// rows of `jvp::<P>` with v's globals zero. It needs as many block rows as unknowns before the globals.
    pub fn mode_jvp<P: Precision<Native>>(
        &self,
        z: &[&[f64]],
        v: &[&[f64]],
        rate: DD,
        par: bool,
    ) -> Result<Vec<P::Scalar>, String> {
        self.check_z::<P>(z)?;
        self.check_z::<P>(v)?;
        let n = self.off_global();
        if self.row_extra() != n {
            return Err(format!(
                "mode_jvp: {} block rows for {n} unknowns before the globals",
                self.row_extra()
            ));
        }
        let m = Self::M;
        let rate = self.rate_used(Rate::new(rate, DD::ZERO));
        #[cfg(feature = "mutate")]
        let prep = if self.control == crate::control::Control::RateNotPrepared {
            self.prep(z)?
        } else {
            self.prep_rate(z, rate)?
        };
        #[cfg(not(feature = "mutate"))]
        let prep = self.prep_rate(z, rate)?;
        #[cfg(feature = "mutate")]
        let steps = if self.control == crate::control::Control::RateNotInSteps {
            Rate::ZERO
        } else {
            rate
        };
        #[cfg(not(feature = "mutate"))]
        let steps = rate;
        let g: Vec<P::U> = self
            .globals::<P>(z)
            .into_iter()
            .map(|x| P::dual(P::splat(x), P::splat(P::ZERO)))
            .collect();
        let one = |b: usize| -> State<P::U, B> {
            let inp: Vec<Fl<P::U, B>> = self
                .input_offsets(b)
                .map(|o| P::field_dual(&self.load::<P>(z, o), &self.load::<P>(v, o)))
                .collect();
            self.block_state_at::<P::U>(b, &inp, &g, &prep, steps)
        };
        let nb = self.k() + 1;
        // the blocks are few (K + 1) and unequal; with par, each runs on its own task
        let states: Vec<State<P::U, B>> = if par {
            (0..nb).into_par_iter().map(one).collect()
        } else {
            (0..nb).map(one).collect()
        };
        let mut mv = vec![P::ZERO; self.rows()];
        for (b, s) in states.iter().enumerate() {
            let t = self.block_target(b);
            let r0 = self.row_block(b);
            for q in 0..E::NF {
                let d = P::field_coef(&s[q], 1) - self.load::<P>(v, t + q * m);
                for i in 0..m {
                    mv[r0 + q * m + i] = P::field_get(&d, i);
                }
            }
        }
        // projected rows: Pi on the rows, Pi' on the pinned unknowns' direction, as on J v
        self.project_residual::<P>(&mut mv, |p| (0..m).map(|j| self.scalar::<P>(v, p.pin + j)).collect());
        self.scale_rows::<P>(&mut mv)?;
        mv.truncate(n);
        Ok(mv)
    }

    /// The mode matrix at a complex growth rate in the precision P: (re, im, ld), the real and imaginary parts each
    /// as PARTS column-major part arrays, n x n with n = `off_global()` and ld = `ld_for(n)`, part q of entry (i, j)
    /// at `re[q][j ld + i]` and `im[q][j ld + i]`; row i is residual row i and column j unknown j, as in
    /// [`Shooting::mode_matrix`]. Each column is one evaluation with lanes T that carry two tangents in P (`Qun<2>`
    /// for `Quad`, `Oun<2>` for `Octo`), the real and imaginary parts of `mode_matrix`'s complex tangent, seeded as
    /// its real unit tangent and zero; [`Rate::shift`] couples them at a complex rate as it couples `Dc`'s parts.
    /// The globals are held at z, the Taylor steps given the rate (`Work::rate`) and the endpoint maps the
    /// preparation of `Equations::try_prepare_rate` at z's double-double parts, whose error it returns. The targets'
    /// -1 (on the real part), the projected rows and `row_scale` act as in `mode_matrix`, in P. The rate is
    /// double-double and enters the lanes exactly, and every operation on the tangents is in P. At a real rate the
    /// real part is `mode_matrix_real::<P>`'s, bit for bit, and the imaginary part zero. It needs as many block
    /// rows as such unknowns (NL + NR = NF). Other lanes return an error before any evaluation, since `Rate::shift`
    /// admits no others at a complex rate.
    #[allow(clippy::type_complexity)]
    pub fn mode_matrix_c<P: Precision<Native>, T: Lane + Tangents<V = P::V>>(
        &self,
        z: &[&[f64]],
        rate: Rate,
        par: bool,
    ) -> Result<(Vec<Vec<f64>>, Vec<Vec<f64>>, usize), String> {
        self.check_z::<P>(z)?;
        if T::NTD != 2 {
            return Err(format!("mode_matrix_c: lanes with {} tangents, not 2", T::NTD));
        }
        if !(T::VAL_QD || T::VAL_OD) || T::NJ > 0 {
            return Err("mode_matrix_c: quad- or octo-double lanes (Qun<2>, Oun<2>); mode_matrix takes Dc".to_string());
        }
        let n = self.off_global();
        if self.row_extra() != n {
            return Err(format!(
                "mode_matrix_c: {} block rows for {n} unknowns before the globals",
                self.row_extra()
            ));
        }
        let m = Self::M;
        let ld = ld_for(n);
        let rate = self.rate_used(rate);
        let zero = <P::V as BaseLane>::zero();
        let g: Vec<T> = self
            .globals::<P>(z)
            .into_iter()
            .map(|gi| T::from_tangents(P::splat(gi), &[zero, zero]))
            .collect();
        #[cfg(feature = "mutate")]
        let prep = if self.control == crate::control::Control::RateNotPrepared {
            self.prep(z)?
        } else {
            self.prep_rate(z, rate)?
        };
        #[cfg(not(feature = "mutate"))]
        let prep = self.prep_rate(z, rate)?;
        #[cfg(feature = "mutate")]
        let steps = if self.control == crate::control::Control::RateNotInSteps {
            Rate::ZERO
        } else {
            rate
        };
        #[cfg(not(feature = "mutate"))]
        let steps = rate;
        #[cfg(feature = "mutate")]
        let swap = self.control == crate::control::Control::TangentOrder;
        #[cfg(not(feature = "mutate"))]
        let swap = false;
        let tasks: Vec<(usize, Seed)> = self
            .jac_tasks()
            .into_iter()
            .filter(|t| !matches!(t.1, Seed::Global(_)))
            .collect();
        let column = |&(b, seed): &(usize, Seed)| -> [Vec<P::Scalar>; 2] {
            let inp: Vec<Fl<T, B>> = self
                .input_offsets(b)
                .enumerate()
                .map(|(fi, o)| {
                    let t = match seed {
                        Seed::Field(f, j) if f == fi => Fl::<P::V, B>::unit(j),
                        Seed::Points(f) if f == fi => Fl::<P::V, B>::splat(DD::ONE),
                        _ => Fl::zero(),
                    };
                    Fl::<T, B>::from_tangents(&self.load::<P>(z, o), &[t, Fl::zero()])
                })
                .collect();
            let s: State<T, B> = self.block_state_at::<T>(b, &inp, &g, &prep, steps);
            let mut out = [Vec::with_capacity(E::NF * m), Vec::with_capacity(E::NF * m)];
            for sq in &s {
                for (k, o) in out.iter_mut().enumerate() {
                    let t = sq.tangent(if swap { 1 - k } else { k });
                    for i in 0..m {
                        o.push(P::field_get(&t, i));
                    }
                }
            }
            out
        };
        let cols: Vec<[Vec<P::Scalar>; 2]> = self.map_columns(&tasks, par, |t| t.0, column);
        let mut re: Vec<Vec<f64>> = (0..P::PARTS).map(|_| vec![0.0; ld * n]).collect();
        let mut im: Vec<Vec<f64>> = (0..P::PARTS).map(|_| vec![0.0; ld * n]).collect();
        let at = crate::residual::matrix_entry::<P>;
        let put = |c: &mut [Vec<f64>], k: usize, v: P::Scalar| {
            for (q, cq) in c.iter_mut().enumerate() {
                cq[k] = P::part(v, q);
            }
        };
        let nf = E::NF;
        for (&(b, seed), col) in tasks.iter().zip(&cols) {
            let r0 = self.row_block(b);
            for (jj, cj) in self.column_range(b, seed).enumerate() {
                #[cfg(feature = "mutate")]
                if self.control == crate::control::Control::DropColumn(cj) {
                    continue;
                }
                for r in Self::task_rows(seed, jj) {
                    let k = cj * ld + r0 + r;
                    put(&mut re, k, col[0][r]);
                    put(&mut im, k, col[1][r]);
                }
            }
        }
        for b in 0..self.k() + 1 {
            let t = self.block_target(b);
            let r0 = self.row_block(b);
            for r in 0..nf * m {
                let k = (t + r) * ld + r0 + r;
                let v = at(&re, k) - P::ONE;
                put(&mut re, k, v);
            }
        }
        // projected rows: Pi on both parts of the block's columns, -Pi on the target, Pi' (real) on the pinned unknowns
        self.project_columns::<P>(&mut re, ld, n, true);
        self.project_columns::<P>(&mut im, ld, n, false);
        if !self.row_scale.is_empty() {
            if self.row_scale.len() != self.rows() {
                return Err(format!(
                    "row_scale has {} factors for {} rows",
                    self.row_scale.len(),
                    self.rows()
                ));
            }
            for (i, &sr) in self.row_scale.iter().enumerate().take(n) {
                let s = P::from_dd(DD::from_f64(sr));
                for j in 0..n {
                    let k = j * ld + i;
                    for part in [&mut re, &mut im] {
                        let v = at(part, k) * s;
                        put(part, k, v);
                    }
                }
            }
        }
        Ok((re, im, ld))
    }

    /// (ln|det M(lambda)|, arg det M(lambda)) of [`Shooting::mode_matrix`], by [`ModeMatrix::logdet`]
    pub fn mode_logdet(&self, z: &[&[f64]], rate: Rate, par: bool) -> Result<(f64, f64), String> {
        self.mode_matrix(z, rate, par)?.logdet(par)
    }

    /// `mode_logdet` at each of the rates, such as the samples of a contour of the argument principle, in their
    /// order, each rate's error in its place. With `par` and T threads, the rates run on rayon tasks: the first
    /// multiple of T of them each evaluated serially, whole rates side by side (the determinant's LU parallelizes
    /// poorly, so they use the threads better), and the fewer than T left over each in parallel, side by side, so
    /// that no thread waits on a lone serial rate. At most T mode matrices are held at a time. Each value is that
    /// rate's `mode_logdet`, whose bits do not depend on `par`.
    pub fn mode_logdets(&self, z: &[&[f64]], rates: &[Rate], par: bool) -> Vec<Result<(f64, f64), String>> {
        if !par {
            return rates.iter().map(|&r| self.mode_logdet(z, r, false)).collect();
        }
        let t = rayon::current_num_threads();
        let full = rates.len() / t * t;
        let mut out: Vec<_> = rates[..full]
            .par_iter()
            .map(|&r| self.mode_logdet(z, r, false))
            .collect();
        out.extend(
            rates[full..]
                .par_iter()
                .map(|&r| self.mode_logdet(z, r, true))
                .collect::<Vec<_>>(),
        );
        out
    }

    /// The winding number of det M(lambda) along the closed polygon through `vertices`, by
    /// [`multisolver::winding::winding_batch`]: the modes whose rates lie inside, less any poles of det M there. Each batch
    /// of samples is evaluated by `mode_logdets`, its rates side by side with `par`; the result is the one of
    /// `winding` with `mode_logdet`, bit for bit.
    pub fn mode_winding(
        &self,
        z: &[&[f64]],
        vertices: &[multisolver::winding::C64],
        opts: &multisolver::winding::WindOpts,
        par: bool,
    ) -> Result<multisolver::winding::Winding, String> {
        multisolver::winding::winding_batch(
            |ls: &[multisolver::winding::C64]| {
                let rates: Vec<Rate> = ls
                    .iter()
                    .map(|l| Rate::new(DD::from_f64(l.0), DD::from_f64(l.1)))
                    .collect();
                self.mode_logdets(z, &rates, par)
            },
            vertices,
            opts,
        )
    }

    /// A zero of det M(lambda) near `x0`, a mode's rate, by [`multisolver::winding::muller`] from x0 - h, x0 + h and x0
    pub fn mode_zero(
        &self,
        z: &[&[f64]],
        x0: multisolver::winding::C64,
        h: f64,
        tol: f64,
        par: bool,
    ) -> Result<multisolver::winding::C64, String> {
        multisolver::winding::muller(
            |l| self.mode_logdet(z, Rate::new(DD::from_f64(l.0), DD::from_f64(l.1)), par),
            x0,
            h,
            tol,
            50,
        )
    }
}
