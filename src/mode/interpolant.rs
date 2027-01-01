//! The mode matrix as a polynomial in the rate, from its values at real rates.
use super::ModeMatrix;
use crate::lane::DV;
use crate::periodic::sin_cos_pi;
use crate::plane::{Complex, Real};
use crate::{Equations, Shooting};
use multidouble::dd::DD;
use multidouble::native::DDotAcc;
use multidouble::precision::Double;
use rayon::prelude::*;

/// The mode matrix on a span of rates as a polynomial in the rate, through its values at Chebyshev points of the span,
/// where the matrix is real. A search for modes needs the determinant at many rates, complex ones among them, and a
/// matrix of this form costs a few sums instead of the solution's linearization.
///
/// The polynomial's error is not bounded here. It grows with the span and with the distance from it: compare
/// [`ModeInterpolant::at`] with [`Shooting::mode_matrix`] at the farthest rates of the search.
pub struct ModeInterpolant {
    n: usize,
    ld: usize,
    span: (f64, f64),
    rates: Vec<DD>,
    /// of each column, the lanes from its first nonzero one on: the two parts at each rate
    columns: Vec<(usize, Vec<[Vec<f64>; 2]>)>,
}

impl ModeInterpolant {
    /// Through the values of `matrix` at `points` rates of the span: two column-major parts of an n x n matrix and their
    /// leading dimension, as [`Shooting::mode_matrix_real`] gives them
    pub fn new(
        n: usize,
        points: usize,
        span: (f64, f64),
        matrix: impl Fn(DD) -> Result<(Vec<Vec<f64>>, usize), String>,
    ) -> Result<Self, String> {
        if points == 0 || n == 0 || span.0.partial_cmp(&span.1) != Some(std::cmp::Ordering::Less) {
            return Err(format!(
                "mode interpolant: {points} rates on {}..{} for {n} columns",
                span.0, span.1
            ));
        }
        let half = DD::from_f64(0.5);
        let (a, b) = (DD::from_f64(span.0), DD::from_f64(span.1));
        let rates: Vec<DD> = (0..points as i64)
            .map(|k| half * (a + b) - half * (b - a) * sin_cos_pi(2 * k + 1, 2 * points as i64).1)
            .collect();
        let values = rates.iter().map(|&x| matrix(x)).collect::<Result<Vec<_>, _>>()?;
        let ld = values[0].1;
        if ld < n
            || !ld.is_multiple_of(8)
            || values
                .iter()
                .any(|(p, l)| *l != ld || p.len() != 2 || p.iter().any(|p| p.len() < ld * n))
        {
            return Err("mode interpolant: matrices of one shape in two parts are needed".into());
        }
        let columns = (0..n)
            .map(|j| {
                let nonzero = |p: &[Vec<f64>]| {
                    let c = &p[0][j * ld..][..ld];
                    c.iter().position(|&x| x != 0.0).zip(c.iter().rposition(|&x| x != 0.0))
                };
                let ends: Vec<(usize, usize)> = values.iter().filter_map(|(p, _)| nonzero(p)).collect();
                let first = ends.iter().map(|e| e.0).min().unwrap_or(0) / 8 * 8;
                let end = ends
                    .iter()
                    .map(|e| e.1 + 1)
                    .max()
                    .unwrap_or(0)
                    .next_multiple_of(8)
                    .max(first);
                let part = |p: &Vec<f64>| p[j * ld + first..j * ld + end].to_vec();
                (first, values.iter().map(|(p, _)| [part(&p[0]), part(&p[1])]).collect())
            })
            .collect();
        Ok(ModeInterpolant {
            n,
            ld,
            span,
            rates,
            columns,
        })
    }

    /// the rates between which the matrix was sampled
    pub fn span(&self) -> (f64, f64) {
        self.span
    }

    /// The matrix at the complex rate (re, im), by Lagrange's formula
    pub fn at(&self, rate: (DD, DD), par: bool) -> ModeMatrix {
        let weights: Vec<Complex<DD>> = self
            .rates
            .iter()
            .enumerate()
            .map(|(k, &x)| {
                self.rates
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != k)
                    .fold(Complex::one(), |w, (_, &y)| {
                        w * Complex::new((rate.0 - y) / (x - y), rate.1 / (x - y))
                    })
            })
            .collect();
        let (n, ld) = (self.n, self.ld);
        let zeros = || vec![vec![0.0; ld * n]; 2];
        let mut m = ModeMatrix {
            n,
            ld,
            re: zeros(),
            im: zeros(),
        };
        {
            let [rh, rl] = &mut m.re[..] else { unreachable!() };
            let [ih, il] = &mut m.im[..] else { unreachable!() };
            let parts = rh
                .chunks_mut(ld)
                .zip(rl.chunks_mut(ld))
                .zip(ih.chunks_mut(ld).zip(il.chunks_mut(ld)));
            let fill = |((first, values), ((rh, rl), (ih, il))): (&(usize, Vec<[Vec<f64>; 2]>), _)| {
                let (rh, rl, ih, il): (&mut [f64], &mut [f64], &mut [f64], &mut [f64]) = (rh, rl, ih, il);
                for i in (0..values[0][0].len()).step_by(8) {
                    let (mut re, mut im) = (DDotAcc::zero(), DDotAcc::zero());
                    for (w, v) in weights.iter().zip(values) {
                        let v = DV::load(&v[0][i..i + 8], &v[1][i..i + 8]);
                        re = re.add_prod(v, DV::splat(w.re));
                        im = im.add_prod(v, DV::splat(w.im));
                    }
                    let to = first + i..first + i + 8;
                    re.finish().store(&mut rh[to.clone()], &mut rl[to.clone()]);
                    im.finish().store(&mut ih[to.clone()], &mut il[to]);
                }
            };
            if par {
                self.columns
                    .iter()
                    .zip(parts)
                    .collect::<Vec<_>>()
                    .into_par_iter()
                    .with_min_len(32)
                    .for_each(fill);
            } else {
                self.columns.iter().zip(parts).for_each(fill);
            }
        }
        m
    }
}

impl<E: Equations<B>, const B: usize> Shooting<E, B> {
    /// [`Shooting::mode_matrix`] at the background z as a polynomial in the rate, through `points` real rates of the span
    pub fn mode_interpolant(
        &self,
        z: &[&[f64]],
        points: usize,
        span: (f64, f64),
        par: bool,
    ) -> Result<ModeInterpolant, String> {
        ModeInterpolant::new(self.off_global(), points, span, |x| {
            self.mode_matrix_real::<Double>(z, x, par)
        })
    }
}
