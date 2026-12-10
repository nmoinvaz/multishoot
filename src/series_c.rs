//! The periodic series system of [`crate::series`] with a complex frequency and complex kappa: each order is
//!
//! ```text
//! (omega D + diag kappa) f = r,    omega = omega_r + i omega_i,  kappa = kappa_r + i kappa_i,
//! ```
//!
//! on the complex field f = f_r + i f_i, D the real derivative of the parity sector. It is carried as the real 2M x 2M
//! system
//!
//! ```text
//! [ omega_r D + kappa_r   -(omega_i D + kappa_i) ] [ f_r ]   [ r_r ]
//! [ omega_i D + kappa_i     omega_r D + kappa_r  ] [ f_i ] = [ r_i ],
//! ```
//!
//! whose factors ([`PeriodicLuC::factor`], [`series_lus_c`]) are formed once from the double-double values. A complex
//! quantity is a pair `[re, im]` of lane quantities, so that a lane's tangents and jet coefficients are those of
//! the real and the imaginary part separately (the doubled real system's, not a complex derivative).
//!
//! [`PeriodicLuC::solve`] solves the lane's own system as [`crate::series::PeriodicLu::solve`] does, with the
//! complex product in four real products and the factors' two M-blocks coupled:
//!
//! * values in double-double by the factors, in quad- and octo-double refined with the residual in the lane;
//! * a tangent by the differentiated system, with the coupling of the pair's tangents (omega_d, kappa_d complex);
//! * a jet order by order, with the pair's coefficients.
//!
//! With the imaginary parts zero (+0) the real parts follow the real solve's operations, and the factors of the
//! 2M x 2M form hold the real M x M factors in their diagonal blocks. The solves are at rate zero. A `Dc` lane panics
//! (its complex tangent has no meaning for a complex frequency that the pair already carries).
#[cfg(feature = "mutate")]
use crate::control::Control;
use crate::lane::{DMat, Dc, Lane, DV, OV, QV};
use crate::series::{solve_complex, Base, Derivative, Refine};
use multidouble::dd::DD;
use multidouble::field::Fl;
use multidouble::linalg::{ld_for, DDLu};
use multidouble::native::F8;
use rayon::prelude::*;
use std::any::TypeId;

/// the factors of the real 2M x 2M form of omega D + diag kappa, with its refinement settings
#[derive(Clone)]
pub struct PeriodicLuC {
    /// the 2M x 2M real form at the values
    lu: DDLu,
    pub refine: Refine,
    /// whether the f64 lanes solve by the double-double factors and round (see `PeriodicLu::f64_dd`)
    pub f64_dd: bool,
    #[cfg(feature = "mutate")]
    control: Control,
}

/// the real part's and the imaginary part's solution of the 2M x 2M form's system, by the hi parts of the factors
fn solve_complex_hi<const B: usize>(lu2: &DDLu, re: &Fl<DV, B>, im: &Fl<DV, B>) -> [Fl<DV, B>; 2] {
    let m = 8 * B;
    let (mut hh, mut ll) = (vec![0.0; m], vec![0.0; m]);
    let mut b = vec![0.0; 2 * m];
    for (part, f) in [re, im].into_iter().enumerate() {
        f.store(&mut hh, &mut ll);
        b[part * m..(part + 1) * m].copy_from_slice(&hh);
    }
    lu2.solve_hi(&mut b);
    ll.iter_mut().for_each(|v| *v = 0.0);
    [Fl::<DV, B>::load(&b[..m], &ll), Fl::<DV, B>::load(&b[m..], &ll)]
}

/// the factors of [[A_r, -A_i], [A_i, A_r]] with A_r = omega_r D + diag kappa_r and A_i = omega_i D + diag kappa_i,
/// from the bases omega_r D and omega_i D; `flip` swaps the signs of the off-diagonal blocks and `drop_ki` leaves
/// kappa_i out (the controls)
fn factor_c(base: [&Base; 2], kappa: [&[DD]; 2], flip: bool, drop_ki: bool) -> Result<DDLu, String> {
    let (m, ld) = (base[0].m, base[0].ld);
    for k in kappa {
        assert_eq!(k.len(), m, "PeriodicLuC: kappa has {} values for {m} points", k.len());
    }
    let m2 = 2 * m;
    let ld2 = ld_for(m2);
    let (mut h, mut l) = (vec![0.0; ld2 * m2], vec![0.0; ld2 * m2]);
    let sg = if flip { -1.0 } else { 1.0 };
    for j in 0..m {
        for i in 0..m {
            let (a, b) = (base[0].hi[j * ld + i], base[0].lo[j * ld + i]);
            h[j * ld2 + i] = a;
            l[j * ld2 + i] = b;
            h[(j + m) * ld2 + i + m] = a;
            l[(j + m) * ld2 + i + m] = b;
            let (c, e) = (base[1].hi[j * ld + i], base[1].lo[j * ld + i]);
            h[(j + m) * ld2 + i] = -sg * c;
            l[(j + m) * ld2 + i] = -sg * e;
            h[j * ld2 + i + m] = sg * c;
            l[j * ld2 + i + m] = sg * e;
        }
    }
    for (i, (&kr, &ki)) in kappa[0].iter().zip(kappa[1]).enumerate() {
        for ii in [i, i + m] {
            let v = DD {
                hi: h[ii * ld2 + ii],
                lo: l[ii * ld2 + ii],
            } + kr;
            h[ii * ld2 + ii] = v.hi;
            l[ii * ld2 + ii] = v.lo;
        }
        if drop_ki {
            continue;
        }
        // the imaginary kappa on the diagonal of the off-diagonal blocks, with the blocks' signs
        let (top, bot) = ((i + m) * ld2 + i, i * ld2 + i + m);
        let v = DD { hi: h[top], lo: l[top] } + (ki * DD::from_f64(-sg));
        h[top] = v.hi;
        l[top] = v.lo;
        let v = DD { hi: h[bot], lo: l[bot] } + (ki * DD::from_f64(sg));
        h[bot] = v.hi;
        l[bot] = v.lo;
    }
    DDLu::factor(m2, ld2, h, l, false)
}

/// The factors of the orders' systems L_k = omega D + diag kappa(k), k = 0..=order, with complex omega and kappa, at
/// the double-double values: `kappa(k)` gives the real and the imaginary parts (M values each). The orders run on
/// rayon tasks under `par`; omega_r D and omega_i D are formed once. An error names the lowest order whose
/// factorization failed, with or without `par`.
pub fn series_lus_c<const B: usize>(
    d: &DMat<B>,
    omega: [DD; 2],
    order: usize,
    kappa: impl Fn(usize) -> [Vec<DD>; 2] + Sync,
    par: bool,
) -> Result<Vec<PeriodicLuC>, String> {
    let base = [Base::new(d, omega[0]), Base::new(d, omega[1])];
    let one = |k: usize| {
        let kp = kappa(k);
        PeriodicLuC::from_base([&base[0], &base[1]], [&kp[0], &kp[1]], false, false)
            .map_err(|e| format!("series_lus_c: order {k}: {e}"))
    };
    if par {
        // the first error in order, not whichever a task meets first
        let all: Vec<Result<PeriodicLuC, String>> = (0..=order).into_par_iter().map(one).collect();
        all.into_iter().collect()
    } else {
        (0..=order).map(one).collect()
    }
}

impl PeriodicLuC {
    /// the factors of omega D + diag kappa, omega = [re, im] and kappa = [re, im] (M values each)
    pub fn factor<const B: usize>(d: &DMat<B>, omega: [DD; 2], kappa: [&[DD]; 2]) -> Result<Self, String> {
        let base = [Base::new(d, omega[0]), Base::new(d, omega[1])];
        Self::from_base([&base[0], &base[1]], kappa, false, false)
    }

    /// `factor` with a deliberate error ([`Control::ComplexBlockSign`], [`Control::ComplexKappaImag`] in the factors;
    /// [`Control::ComplexConjugate`] and [`Control::PeriodicCoupling`] in the solves), for a control.
    #[cfg(feature = "mutate")]
    pub fn factor_controlled<const B: usize>(
        d: &DMat<B>,
        omega: [DD; 2],
        kappa: [&[DD]; 2],
        control: Control,
    ) -> Result<Self, String> {
        let base = [Base::new(d, omega[0]), Base::new(d, omega[1])];
        let mut lu = Self::from_base(
            [&base[0], &base[1]],
            kappa,
            control == Control::ComplexBlockSign,
            control == Control::ComplexKappaImag,
        )?;
        lu.control = control;
        Ok(lu)
    }

    fn from_base(base: [&Base; 2], kappa: [&[DD]; 2], flip: bool, drop_ki: bool) -> Result<Self, String> {
        Ok(PeriodicLuC {
            lu: factor_c(base, kappa, flip, drop_ki)?,
            refine: Refine::default(),
            f64_dd: false,
            #[cfg(feature = "mutate")]
            control: Control::None,
        })
    }

    /// the factors of the 2M x 2M real form
    pub fn lu(&self) -> &DDLu {
        &self.lu
    }

    /// Sets the deliberate error of the solves ([`Control::PeriodicCoupling`], [`Control::ComplexConjugate`];
    /// `Control::None` to clear it), for a control.
    #[cfg(feature = "mutate")]
    pub fn set_control(&mut self, c: Control) {
        self.control = c;
    }

    /// whether the right-hand sides of tangents and jet orders keep the matrix's derivative (not under
    /// `Control::PeriodicCoupling`)
    fn coupled(&self) -> bool {
        #[cfg(feature = "mutate")]
        {
            self.control != Control::PeriodicCoupling
        }
        #[cfg(not(feature = "mutate"))]
        {
            true
        }
    }

    /// whether the imaginary part of omega is read with its sign flipped (`Control::ComplexConjugate`)
    fn conj(&self) -> bool {
        #[cfg(feature = "mutate")]
        {
            self.control == Control::ComplexConjugate
        }
        #[cfg(not(feature = "mutate"))]
        {
            false
        }
    }

    /// the lane's omega_i as the solve reads it
    fn oi<P: Lane>(&self, o: P) -> P {
        if self.conj() {
            -o
        } else {
            o
        }
    }

    /// the solution of the 2M x 2M system by the factors, on the value and on each tangent of the pair `r`, the
    /// result a lane of T with those parts (a value lane: tangents zero)
    fn step<T: Lane, const B: usize>(&self, r: &[Fl<T, B>; 2]) -> [Fl<T, B>; 2] {
        let v = solve_complex(&self.lu, &r[0].val(), &r[1].val());
        if T::NTD == 0 {
            let z = Fl::<DV, B>::zero();
            return [Fl::<T, B>::from_vt(&v[0], &z), Fl::<T, B>::from_vt(&v[1], &z)];
        }
        let (tr, ti): (Vec<_>, Vec<_>) = (0..T::NTD)
            .map(|k| {
                let [a, b] = solve_complex(&self.lu, &r[0].tan_k(k), &r[1].tan_k(k));
                (a, b)
            })
            .unzip();
        [Fl::<T, B>::from_vt_n(&v[0], &tr), Fl::<T, B>::from_vt_n(&v[1], &ti)]
    }

    /// rhs - (omega D + kappa) f in the lane, the complex product in four real ones
    fn residual<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        rhs: &[Fl<T, B>; 2],
        omega: &[T; 2],
        kappa: &[Fl<T, B>; 2],
        f: &[Fl<T, B>; 2],
    ) -> [Fl<T, B>; 2] {
        let (dr, di) = (d.apply(&f[0]), d.apply(&f[1]));
        let (or, oi) = (omega[0], self.oi(omega[1]));
        let re = ((dr.mul_t(or) - di.mul_t(oi)) + kappa[0] * f[0]) - kappa[1] * f[1];
        let im = ((dr.mul_t(oi) + di.mul_t(or)) + kappa[1] * f[0]) + kappa[0] * f[1];
        [rhs[0] - re, rhs[1] - im]
    }

    /// x = S(rhs), then `steps` times x += S(rhs - L x), the residual in the lane T (a value lane or one with
    /// tangents, whose differentiated system the lane's arithmetic forms)
    fn refine<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        omega: &[T; 2],
        kappa: &[Fl<T, B>; 2],
        rhs: &[Fl<T, B>; 2],
        steps: usize,
    ) -> [Fl<T, B>; 2] {
        let mut x = self.step(rhs);
        for _ in 0..steps {
            let r = self.residual(d, rhs, omega, kappa, &x);
            let s = self.step(&r);
            x = [x[0] + s[0], x[1] + s[1]];
        }
        x
    }

    /// The solution f = [f_r, f_i] of (omega D + diag kappa) f = rhs in the lane T, omega, kappa and rhs pairs of the
    /// lane's real and imaginary parts (with their tangents or series), by these factors, the double-double values':
    /// refined to quad- or octo-double on those lanes, a tangent's system differentiated, a jet's orders in turn
    /// ([`crate::series::PeriodicLu::solve`] for the rules). d applies the matrix the factors were formed from.
    ///
    /// A `Dc` lane panics, and so does a lane whose imaginary parts carry no tangent of their own where it needs one
    /// (none do).
    pub fn solve<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        omega: [T; 2],
        kappa: &[Fl<T, B>; 2],
        rhs: &[Fl<T, B>; 2],
    ) -> [Fl<T, B>; 2] {
        assert!(
            TypeId::of::<T>() != TypeId::of::<Dc>(),
            "PeriodicLuC::solve: a Dc lane (the pair already carries the imaginary part)"
        );
        if T::NJ > 0 {
            let mut x = [Fl::<T, B>::zero(); 2];
            for k in 0..T::NJ {
                self.jet_order(d, &omega, kappa, rhs, &mut x, k);
            }
            return x;
        }
        if T::VAL_F64 || T::TAN_F64 {
            return self.solve_f64(d, &omega, kappa, rhs);
        }
        if T::VAL_OD {
            return self.refine(d, &omega, kappa, rhs, self.refine.od + T::TANGENT as usize);
        }
        if T::VAL_QD {
            return self.refine(d, &omega, kappa, rhs, self.refine.qd + T::TANGENT as usize);
        }
        self.solve_dd(d, &omega, kappa, rhs)
    }

    /// `solve` on the double-double lanes: the value by the factors, each tangent by its differentiated system
    fn solve_dd<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        omega: &[T; 2],
        kappa: &[Fl<T, B>; 2],
        rhs: &[Fl<T, B>; 2],
    ) -> [Fl<T, B>; 2] {
        let fv = solve_complex(&self.lu, &rhs[0].val(), &rhs[1].val());
        if !T::TANGENT {
            let z = Fl::<DV, B>::zero();
            return [Fl::<T, B>::from_vt(&fv[0], &z), Fl::<T, B>::from_vt(&fv[1], &z)];
        }
        let coupled = self.coupled();
        let (dr, di) = (d.apply::<DV>(&fv[0]), d.apply::<DV>(&fv[1]));
        // one system per tangent: N on `Dun<N>`, one on every other double-double dual
        let (tr, ti): (Vec<_>, Vec<_>) = (0..T::NTD.max(1))
            .map(|k| {
                let (mut rr, mut ri) = (rhs[0].tan_k(k), rhs[1].tan_k(k));
                if coupled {
                    let or = Fl::<DV, B>([omega[0].tan_k(k); B]);
                    let oi = Fl::<DV, B>([self.oi(omega[1].tan_k(k)); B]);
                    let (kr, ki) = (kappa[0].tan_k(k), kappa[1].tan_k(k));
                    rr = (((rr - dr * or) + di * oi) - kr * fv[0]) + ki * fv[1];
                    ri = (((ri - dr * oi) - di * or) - ki * fv[0]) - kr * fv[1];
                }
                let [a, b] = solve_complex(&self.lu, &rr, &ri);
                (a, b)
            })
            .unzip();
        [Fl::<T, B>::from_vt_n(&fv[0], &tr), Fl::<T, B>::from_vt_n(&fv[1], &ti)]
    }

    /// `solve` on the f64 lanes: f64 values by the factors' hi parts, double-double values by the factors, f64
    /// tangents by the hi parts (with `f64_dd`, every solve by the factors, rounded)
    fn solve_f64<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        omega: &[T; 2],
        kappa: &[Fl<T, B>; 2],
        rhs: &[Fl<T, B>; 2],
    ) -> [Fl<T, B>; 2] {
        let fv = if T::VAL_F64 && !self.f64_dd {
            solve_complex_hi(&self.lu, &rhs[0].val(), &rhs[1].val())
        } else {
            solve_complex(&self.lu, &rhs[0].val(), &rhs[1].val())
        };
        let z = Fl::<DV, B>::zero();
        let mut out = [Fl::<T, B>::from_vt(&fv[0], &z), Fl::<T, B>::from_vt(&fv[1], &z)];
        if !T::TANGENT {
            return out;
        }
        let coupled = self.coupled();
        let (vr, vi) = (Fl::<F8, B>::from_vt(&fv[0], &z), Fl::<F8, B>::from_vt(&fv[1], &z));
        let (dr, di) = (d.apply(&vr), d.apply(&vi));
        for k in 0..T::NT {
            let (mut rr, mut ri) = (rhs[0].tan64(k), rhs[1].tan64(k));
            if coupled {
                let or = multidouble::dual::F8(omega[0].tan64(k));
                let oi = self.oi(multidouble::dual::F8(omega[1].tan64(k)));
                let (kr, ki) = (kappa[0].tan64(k), kappa[1].tan64(k));
                rr = (((rr - dr.mul_t(or)) + di.mul_t(oi)) - kr * vr) + ki * vi;
                ri = (((ri - dr.mul_t(oi)) - di.mul_t(or)) - ki * vr) - kr * vi;
            }
            let fd = if self.f64_dd {
                solve_complex(&self.lu, &rr.val(), &ri.val())
            } else {
                solve_complex_hi(&self.lu, &rr.val(), &ri.val())
            };
            for b in 0..B {
                out[0].0[b].set_tan64(k, fd[0].0[b].hi);
                out[1].0[b].set_tan64(k, fd[1].0[b].hi);
            }
        }
        out
    }

    /// Order k of a jet lane's solution into x, whose coefficients below k hold the orders solved before:
    /// r_k = rhs_k - sum_{i=1..k} (omega_i D + diag kappa_i) x_(k-i), then L_0 x_k = r_k refined in the jet's
    /// precision. `solve` takes the orders in turn through it and `solve_at` takes one.
    fn jet_order<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        omega: &[T; 2],
        kappa: &[Fl<T, B>; 2],
        rhs: &[Fl<T, B>; 2],
        x: &mut [Fl<T, B>; 2],
        k: usize,
    ) {
        if T::VAL_OD {
            self.jet_order_in::<T, OV, B>(
                d,
                omega,
                kappa,
                rhs,
                x,
                k,
                self.refine.od,
                |f, j| f.coef_od(j),
                |f, j, v| f.set_coef_od(j, v),
                |o, j| o.coef_od(j),
            );
        } else if T::VAL_QD {
            self.jet_order_in::<T, QV, B>(
                d,
                omega,
                kappa,
                rhs,
                x,
                k,
                self.refine.qd,
                |f, j| f.coef_qd(j),
                |f, j, v| f.set_coef_qd(j, v),
                |o, j| o.coef_qd(j),
            );
        } else {
            self.jet_order_in::<T, DV, B>(
                d,
                omega,
                kappa,
                rhs,
                x,
                k,
                0,
                |f, j| f.coef(j),
                |f, j, v| f.set_coef(j, v),
                |o, j| o.coef(j),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn jet_order_in<T: Lane, P: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        omega: &[T; 2],
        kappa: &[Fl<T, B>; 2],
        rhs: &[Fl<T, B>; 2],
        x: &mut [Fl<T, B>; 2],
        k: usize,
        steps: usize,
        coef: impl Fn(&Fl<T, B>, usize) -> Fl<P, B>,
        set: impl Fn(&mut Fl<T, B>, usize, &Fl<P, B>),
        sc: impl Fn(&T, usize) -> P,
    ) {
        let mut r = [coef(&rhs[0], k), coef(&rhs[1], k)];
        if self.coupled() {
            for i in 1..=k {
                let (xr, xi) = (coef(&x[0], k - i), coef(&x[1], k - i));
                let (or, oi) = (sc(&omega[0], i), self.oi(sc(&omega[1], i)));
                let (kr, ki) = (coef(&kappa[0], i), coef(&kappa[1], i));
                let (dr, di) = (d.apply(&xr), d.apply(&xi));
                r[0] = (((r[0] - dr.mul_t(or)) + di.mul_t(oi)) - kr * xr) + ki * xi;
                r[1] = (((r[1] - dr.mul_t(oi)) - di.mul_t(or)) - ki * xr) - kr * xi;
            }
        }
        let om0 = [sc(&omega[0], 0), sc(&omega[1], 0)];
        let k0 = [coef(&kappa[0], 0), coef(&kappa[1], 0)];
        let xk = self.refine(d, &om0, &k0, &r, steps);
        set(&mut x[0], k, &xk[0]);
        set(&mut x[1], k, &xk[1]);
    }

    /// `solve` for the coefficient of order j of a jet lane alone, into coefficient j of f, whose coefficients below
    /// j hold the orders solved before; every coefficient is `solve`'s bit for bit. Jet lanes only.
    pub fn solve_at<T: Lane, const B: usize>(
        &self,
        d: &impl Derivative<B>,
        omega: &[T; 2],
        kappa: &[Fl<T, B>; 2],
        rhs: &[Fl<T, B>; 2],
        f: &mut [Fl<T, B>; 2],
        j: usize,
    ) {
        assert!(T::NJ > 0, "PeriodicLuC::solve_at: jet lanes only");
        self.jet_order(d, omega, kappa, rhs, f, j);
    }
}
