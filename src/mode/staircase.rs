//! Gauss elimination of a mode matrix inside its staircase.
//!
//! A block row of a multiple-shooting matrix reaches the unknowns of two neighbouring nodes, or those of a node and an
//! end, so with the rows and columns in the layout's order the entries fill a staircase about the diagonal. Partial
//! pivoting keeps the fill inside it: a step's pivot is one of the rows that start at or before the column, and no row
//! gains an entry beyond the last column of the rows it is combined with. Each step then works on a window of the
//! matrix, and the cost grows as the number of nodes, not as its cube.
use super::ModeMatrix;
use crate::lane::DV;
use multidouble::dd::DD;
use multidouble::explog::ln_f64;
use multidouble::native::DDotAcc;
use multidouble::real::{atan2, hypot};
use rayon::prelude::*;
use std::f64::consts::{PI, TAU};

/// the four part arrays of one column: the real part's hi and lo, the imaginary part's
type Column<'a> = [&'a mut [f64]; 4];

/// The last row of each column and the last column of each row, made monotone: nothing outside is or becomes nonzero
pub(super) struct Reach {
    down: Vec<usize>,
    right: Vec<usize>,
}

impl Reach {
    pub(super) fn of(m: &ModeMatrix) -> Self {
        let n = m.n;
        let (mut down, mut right) = (vec![0usize; n], vec![0usize; n]);
        for j in 0..n {
            let (re, im) = (&m.re[0][j * m.ld..][..n], &m.im[0][j * m.ld..][..n]);
            for (i, (x, y)) in re.iter().zip(im).enumerate() {
                if *x != 0.0 || *y != 0.0 {
                    (right[i], down[j]) = (j, i);
                }
            }
        }
        for i in 1..n {
            right[i] = right[i].max(right[i - 1]);
            down[i] = down[i].max(down[i - 1]);
        }
        Reach { down, right }
    }

    /// the entries the elimination updates, over the n^3 / 3 of a full matrix
    pub(super) fn share(&self) -> f64 {
        let n = self.down.len();
        let window = |j: usize| (self.down[j].saturating_sub(j) * self.right[self.down[j]].saturating_sub(j)) as f64;
        (0..n).map(window).sum::<f64>() * 3.0 / (n * n * n) as f64
    }
}

/// c -= l u on the lanes that hold the rows `rows`; the multipliers l are zero outside them
fn update(c: &mut Column, rows: std::ops::Range<usize>, l: &[Vec<f64>; 4], u: (DD, DD), real: bool) {
    let [rh, rl, ih, il] = c;
    let (ur, ui) = (DV::splat(u.0), DV::splat(u.1));
    for i in (rows.start / 8 * 8..rows.end).step_by(8) {
        let at = i..i + 8;
        let lr = -DV::load(&l[0][at.clone()], &l[1][at.clone()]);
        let x = DDotAcc::zero()
            .add(DV::load(&rh[at.clone()], &rl[at.clone()]))
            .add_prod(lr, ur);
        if real {
            x.finish().store(&mut rh[at.clone()], &mut rl[at]);
            continue;
        }
        let li = DV::load(&l[2][at.clone()], &l[3][at.clone()]);
        x.add_prod(li, ui)
            .finish()
            .store(&mut rh[at.clone()], &mut rl[at.clone()]);
        let y = DDotAcc::zero()
            .add(DV::load(&ih[at.clone()], &il[at.clone()]))
            .add_prod(lr, ui)
            .add_prod(-li, ur);
        y.finish().store(&mut ih[at.clone()], &mut il[at]);
    }
}

fn get(c: &Column, i: usize) -> (DD, DD) {
    (
        DD {
            hi: c[0][i],
            lo: c[1][i],
        },
        DD {
            hi: c[2][i],
            lo: c[3][i],
        },
    )
}

fn times(a: (DD, DD), b: (DD, DD)) -> (DD, DD) {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// (ln|det M|, arg det M in (-pi, pi]) with partial pivoting; the columns x, each of `ld` rows in four parts, are
/// replaced by M^-1 x. With `skip` the parallel updates leave out a column, the control of their check.
pub(super) fn eliminate(
    mut m: ModeMatrix,
    reach: &Reach,
    x: &mut [[Vec<f64>; 4]],
    par: bool,
    skip: bool,
) -> Result<(f64, f64), String> {
    let (n, ld) = (m.n, m.ld);
    let real = m.im.iter().flatten().all(|&v| v == 0.0) && x.iter().all(|x| x[2..].iter().flatten().all(|&v| v == 0.0));
    let [rh, rl] = &mut m.re[..] else {
        return Err("ModeMatrix: 2 real parts".into());
    };
    let [ih, il] = &mut m.im[..] else {
        return Err("ModeMatrix: 2 imaginary parts".into());
    };
    let mut columns: Vec<Column> = rh
        .chunks_mut(ld)
        .zip(rl.chunks_mut(ld))
        .zip(ih.chunks_mut(ld).zip(il.chunks_mut(ld)))
        .take(n)
        .map(|((a, b), (c, d))| [a, b, c, d])
        .collect();
    let (mut ln, mut arg) = (0.0, 0.0);
    let mut l: [Vec<f64>; 4] = std::array::from_fn(|_| vec![0.0; ld]);
    let mut inverse = Vec::with_capacity(n);
    for j in 0..n {
        let (rows, last) = (reach.down[j].max(j) + 1, reach.right[reach.down[j]].max(j));
        let (head, tail) = columns.split_at_mut(j + 1);
        let c = &mut head[j];
        let size = |i: usize| hypot(c[0][i], c[2][i]);
        let p = (j..rows).max_by(|&a, &b| size(a).total_cmp(&size(b))).unwrap_or(j);
        if !(size(p) > 0.0 && size(p).is_finite()) {
            return Err(format!("mode matrix: no pivot in column {j} ({})", size(p)));
        }
        if p != j {
            c.iter_mut().for_each(|v| v.swap(p, j));
            arg += PI;
        }
        let pivot = get(c, j);
        ln += ln_f64(hypot(pivot.0.hi, pivot.1.hi));
        arg += atan2(pivot.1.hi, pivot.0.hi);
        let q = DD::ONE / (pivot.0 * pivot.0 + pivot.1 * pivot.1);
        let over = (pivot.0 * q, -pivot.1 * q);
        inverse.push(over);
        // zero the lanes that the last step used and this one does not overwrite
        for v in &mut l {
            v[j.saturating_sub(1)..].fill(0.0);
        }
        for i in j + 1..rows {
            let v = times(get(c, i), over);
            (l[0][i], l[1][i], l[2][i], l[3][i]) = (v.0.hi, v.0.lo, v.1.hi, v.1.lo);
        }
        let l = &l;
        let step = |c: &mut Column| {
            if p != j {
                c.iter_mut().for_each(|v| v.swap(p, j));
            }
            let u = get(c, j);
            if (u.0.hi != 0.0 || u.1.hi != 0.0) && rows > j + 1 {
                update(c, j + 1..rows, l, u, real);
            }
        };
        for v in x.iter_mut() {
            step(&mut v.each_mut().map(|p| &mut p[..]));
        }
        let tail = &mut tail[..last - j];
        if par && tail.len() > 200 {
            tail[usize::from(skip)..].par_iter_mut().with_min_len(64).for_each(step);
        } else {
            tail.iter_mut().for_each(step);
        }
    }
    for v in x.iter_mut() {
        for j in (0..n).rev() {
            let mut w = v.each_mut().map(|p| &mut p[..]);
            let y = times(get(&w, j), inverse[j]);
            // the column above the diagonal as the multipliers
            let above: [Vec<f64>; 4] = std::array::from_fn(|q| {
                let mut a = vec![0.0; ld];
                a[..j].copy_from_slice(&columns[j][q][..j]);
                a
            });
            update(&mut w, 0..j, &above, y, real);
            (w[0][j], w[1][j], w[2][j], w[3][j]) = (y.0.hi, y.0.lo, y.1.hi, y.1.lo);
        }
    }
    let a = arg - TAU * (arg / TAU).round();
    Ok((ln, if a <= -PI { a + TAU } else { a }))
}
