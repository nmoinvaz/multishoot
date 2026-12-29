//! The exact Jacobian dF/dz by forward-mode duals (Wengert, Commun. ACM 7, 463 (1964)), in any precision: one
//! evaluation of a block per column, with a unit tangent on one of its inputs or on a global, through the same code
//! that forms the residual.
//!
//! Block b's rows depend on its inputs, its target node (through the -1 of the mismatch) and the globals; the extra
//! rows on the unknowns they name, with their constant weights. Every other entry is zero. The matrix is stored
//! column-major with leading dimension `ld_for(L)`, part q of entry (i, j) at `c[q][j ld + i]`.
//!
//! For a pointwise problem (`Equations::POINTWISE`) the lanes are independent, so one evaluation seeds a unit
//! tangent on every point of an input field and gives that field's M columns at once: point j's tangent reaches only
//! point j's rows. A column's entries are those of the evaluation seeded on its point alone, lane for lane.
use crate::equations::{Equations, State};
use crate::lane::{BaseLane, Lane};
use crate::mode::Rate;
use crate::shooting::Shooting;
use multidouble::dual::Tangents;
use multidouble::field::Fl;
use multidouble::linalg::ld_for;
use multidouble::native::{Du, Dun, Ou, Oun, Qu, Qun};
use multidouble::precision::{Double, Octo, Precision, Quad};
use multidouble::simd::Native;
use multisolver::Problem;
use rayon::prelude::*;
use std::any::TypeId;
use std::sync::atomic::{AtomicUsize, Ordering};

/// A row's factor of the Jacobian's scaling in P and its product by +0
pub(crate) type RowFactor<P> = (<P as Precision<Native>>::Scalar, <P as Precision<Native>>::Scalar);

/// `f` over `items` in order, with one rayon task per item when `par`. Columns differ in cost by orders of magnitude
/// between blocks (a centre column carries the centre series to its order, a segment column one Taylor path), and
/// rayon's default split of a slice into runs of adjacent items leaves a run of the costly ones to one thread while
/// the others idle.
pub fn map_items<T: Sync, R: Send>(items: &[T], par: bool, f: impl Fn(&T) -> R + Sync + Send) -> Vec<R> {
    map_items_by(items, par, 1, f)
}

thread_local! {
    /// scratch values of any type, one of each per thread, lent out by `with_scratch`
    static SCRATCH: std::cell::RefCell<Vec<Box<dyn std::any::Any>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// f with this thread's scratch value of type W (`W::default()` the first time), which is kept for the thread's next
/// call. The value is taken out while f runs, so a nested call gets a second one.
pub fn with_scratch<W: Default + 'static, R>(f: impl FnOnce(&mut W) -> R) -> R {
    let taken = SCRATCH.with(|s| {
        let mut s = s.borrow_mut();
        let i = s.iter().position(|b| b.is::<W>())?;
        Some(s.swap_remove(i))
    });
    let mut w: Box<W> = taken.map_or_else(Box::default, |b| {
        b.downcast().expect("with_scratch: the type it was found by")
    });
    let r = f(&mut w);
    SCRATCH.with(|s| s.borrow_mut().push(w));
    r
}

/// `map_items` with runs of at most `max_len` items on one rayon task; `usize::MAX` is rayon's default split
#[doc(hidden)]
pub fn map_items_by<T: Sync, R: Send>(
    items: &[T],
    par: bool,
    max_len: usize,
    f: impl Fn(&T) -> R + Sync + Send,
) -> Vec<R> {
    if par {
        items.par_iter().with_max_len(max_len).map(f).collect()
    } else {
        items.iter().map(f).collect()
    }
}

/// What a Jacobian column task differentiates along: point j of a block's input field f, every point of input
/// field f at once (pointwise problems), or global i
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seed {
    Field(usize, usize),
    Points(usize),
    Global(usize),
}

impl<E: Equations<B>, const B: usize> Shooting<E, B> {
    /// `map_items` over evaluations of the blocks' columns, `block` giving an item's block, with at most
    /// `in_flight[b]` of block b's under way at a time. A capped block's evaluations are taken in order by that many
    /// tasks, each going on to the next one left, so a costly one does not hold up the others.
    pub(crate) fn map_columns<T: Sync, R: Send>(
        &self,
        items: &[T],
        par: bool,
        block: impl Fn(&T) -> usize,
        f: impl Fn(&T) -> R + Sync + Send,
    ) -> Vec<R> {
        let blocks: Vec<usize> = items.iter().map(block).collect();
        let cap = |b: usize| self.in_flight.get(b).copied().unwrap_or(0);
        if !par || blocks.iter().all(|&b| cap(b) == 0) {
            return map_items(items, par, f);
        }
        // the queues: one item alone, or a capped block's items, shared by as many tasks as its cap
        let mut queues: Vec<(Vec<usize>, AtomicUsize)> = Vec::new();
        let mut queue_of: Vec<Option<usize>> = vec![None; self.k() + 1];
        let mut tasks: Vec<usize> = Vec::new();
        for (i, &b) in blocks.iter().enumerate() {
            let c = cap(b);
            if let (true, Some(q)) = (c > 0, queue_of[b]) {
                queues[q].0.push(i);
                if queues[q].0.len() <= c {
                    tasks.push(q);
                }
                continue;
            }
            if c > 0 {
                queue_of[b] = Some(queues.len());
            }
            tasks.push(queues.len());
            queues.push((vec![i], AtomicUsize::new(0)));
        }
        let run = |&q: &usize| {
            let (left, next) = &queues[q];
            let mut done = Vec::new();
            while let Some(&i) = left.get(next.fetch_add(1, Ordering::Relaxed)) {
                done.push((i, f(&items[i])));
            }
            done
        };
        let mut out: Vec<(usize, R)> = map_items(&tasks, true, run).into_iter().flatten().collect();
        out.sort_unstable_by_key(|&(i, _)| i);
        out.into_iter().map(|(_, r)| r).collect()
    }

    /// The Jacobian's column tasks: (block, seed), every point of every input field of every block (one task per
    /// field for a pointwise problem), then its globals.
    pub fn jac_tasks(&self) -> Vec<(usize, Seed)> {
        let mut tasks = Vec::new();
        for b in 0..self.k() + 1 {
            for f in 0..self.input_offsets(b).len() {
                if E::POINTWISE {
                    tasks.push((b, Seed::Points(f)));
                    continue;
                }
                for j in 0..Self::M {
                    tasks.push((b, Seed::Field(f, j)));
                }
            }
            for i in 0..E::NG {
                tasks.push((b, Seed::Global(i)));
            }
        }
        tasks
    }

    /// The z indices of a task's columns
    pub fn seed_columns(&self, b: usize, s: Seed) -> Vec<usize> {
        self.column_range(b, s).collect()
    }

    pub(crate) fn column_range(&self, b: usize, seed: Seed) -> std::ops::Range<usize> {
        let input = |f| self.input_offsets(b).nth(f).expect("field outside block");
        let (start, count) = match seed {
            Seed::Field(f, j) => (input(f) + j, 1),
            Seed::Points(f) => (input(f), Self::M),
            Seed::Global(i) => (self.off_global() + i, 1),
        };
        start..start + count
    }

    /// Pointwise columns touch one point per field. Other columns touch every row of the block.
    pub(crate) fn task_rows(seed: Seed, jj: usize) -> impl Iterator<Item = usize> {
        let (start, step) = if matches!(seed, Seed::Points(_)) {
            (jj, Self::M)
        } else {
            (0, 1)
        };
        (start..E::NF * Self::M).step_by(step.max(1))
    }

    /// One column task: block b's state (NF M values) differentiated along the seed, with dual lanes, at the values
    /// of its inputs in z, the globals g and the evaluation's preparation.
    pub fn jac_column<P: Precision<Native>>(
        &self,
        z: &[&[f64]],
        g: &[P::Scalar],
        prep: &E::Prep,
        task: (usize, Seed),
    ) -> Vec<P::Scalar> {
        self.jac_column_at::<P>(z, g, prep, Rate::ZERO, task)
    }

    /// `jac_column` with the Taylor steps at a real growth rate (`block_state_at`; the endpoint maps take theirs from
    /// the preparation): a column of [`Shooting::mode_matrix_real`]. At rate zero it is `jac_column`.
    pub fn jac_column_at<P: Precision<Native>>(
        &self,
        z: &[&[f64]],
        g: &[P::Scalar],
        prep: &E::Prep,
        rate: Rate,
        (b, seed): (usize, Seed),
    ) -> Vec<P::Scalar> {
        let m = Self::M;
        let inp: Vec<Fl<P::U, B>> = self
            .input_offsets(b)
            .enumerate()
            .map(|(fi, o)| {
                let t = match seed {
                    Seed::Field(f, j) if f == fi => Fl::<P::V, B>::unit(j),
                    Seed::Points(f) if f == fi => Fl::<P::V, B>::splat(multidouble::dd::DD::ONE),
                    _ => Fl::zero(),
                };
                P::field_dual(&self.load::<P>(z, o), &t)
            })
            .collect();
        let gu: Vec<P::U> = g
            .iter()
            .enumerate()
            .map(|(i, &gi)| {
                let d = if seed == Seed::Global(i) {
                    P::splat(P::ONE)
                } else {
                    <P::V as BaseLane>::zero()
                };
                P::dual(P::splat(gi), d)
            })
            .collect();
        let s: State<P::U, B> = self.block_state_at::<P::U>(b, &inp, &gu, prep, rate);
        let mut out = Vec::with_capacity(E::NF * m);
        for sq in &s {
            let t = P::field_coef(sq, 1);
            for i in 0..m {
                out.push(P::field_get(&t, i));
            }
        }
        out
    }

    /// The exact Jacobian at z: (PARTS column-major part arrays, ld). The system must be square. Quad- and octo-double
    /// form four columns per block evaluation (`jacobian_tangents` with `Qun<4>`, `Oun<4>`), with the bits of one.
    pub fn jacobian<P: Precision<Native>>(&self, z: &[&[f64]], par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
        // quad- and octo-double: four tangents per evaluation, the value formed once for them, the same bits
        if TypeId::of::<P>() == TypeId::of::<Octo>() {
            return self.tangent_jacobian::<Octo, Oun<4>>(z, par, false);
        }
        if TypeId::of::<P>() == TypeId::of::<Quad>() {
            return self.tangent_jacobian::<Quad, Qun<4>>(z, par, false);
        }
        self.check_z::<P>(z)?;
        if !self.is_square() {
            return Err(format!("jacobian: {} rows for {} unknowns", self.rows(), self.len()));
        }
        let g = self.globals::<P>(z);
        let tasks = self.jac_tasks();
        let prep = self.prep(z)?;
        let column = |t: &(usize, Seed)| self.jac_column::<P>(z, &g, &prep, *t);
        let cols: Vec<Vec<P::Scalar>> = self.map_columns(&tasks, par, |t| t.0, column);
        self.assemble::<P>(&tasks, &cols)
    }

    /// `jacobian`, bit for bit, with dual lanes T that carry `T::NTD` tangents each (multidouble's `Tangents`, such as
    /// `Oun<N>` for octo-double): one evaluation of a block for up to NTD of its column tasks, the value formed once
    /// for all of them and each tangent by the operations of its own single-tangent evaluation.
    pub fn jacobian_tangents<P: Precision<Native>, T: Lane + Tangents<V = P::V>>(
        &self,
        z: &[&[f64]],
        par: bool,
    ) -> Result<(Vec<Vec<f64>>, usize), String> {
        self.tangent_jacobian::<P, T>(z, par, true)
    }

    /// `jacobian_tangents`, under the tangent controls (`TangentOrder`, `TangentShift`) only with `controls`
    fn tangent_jacobian<P: Precision<Native>, T: Lane + Tangents<V = P::V>>(
        &self,
        z: &[&[f64]],
        par: bool,
        controls: bool,
    ) -> Result<(Vec<Vec<f64>>, usize), String> {
        self.check_z::<P>(z)?;
        if !self.is_square() {
            return Err(format!("jacobian: {} rows for {} unknowns", self.rows(), self.len()));
        }
        let n = T::NTD.max(1);
        let g = self.globals::<P>(z);
        let tasks = self.jac_tasks();
        let prep = self.prep(z)?;
        // consecutive tasks of one block, at most n to an evaluation
        let mut groups: Vec<(usize, Vec<Seed>)> = Vec::new();
        for &(b, seed) in &tasks {
            match groups.last_mut() {
                Some((gb, seeds)) if *gb == b && seeds.len() < n => seeds.push(seed),
                _ => groups.push((b, vec![seed])),
            }
        }
        let eval =
            |(b, seeds): &(usize, Vec<Seed>)| self.jac_columns_tangents::<P, T>(z, &g, &prep, *b, seeds, controls);
        let cols: Vec<Vec<P::Scalar>> = self
            .map_columns(&groups, par, |g| g.0, eval)
            .into_iter()
            .flatten()
            .collect();
        self.assemble::<P>(&tasks, &cols)
    }

    /// The columns of block b's tasks `seeds` from one evaluation with T lanes, tangent k seeded as task k's
    /// `jac_column` seeds its one tangent; each column NF M values
    fn jac_columns_tangents<P: Precision<Native>, T: Lane + Tangents<V = P::V>>(
        &self,
        z: &[&[f64]],
        g: &[P::Scalar],
        prep: &E::Prep,
        b: usize,
        seeds: &[Seed],
        _controls: bool,
    ) -> Vec<Vec<P::Scalar>> {
        let m = Self::M;
        let inp: Vec<Fl<T, B>> = self
            .input_offsets(b)
            .enumerate()
            .map(|(fi, o)| {
                let t: Vec<Fl<P::V, B>> = seeds
                    .iter()
                    .map(|seed| match *seed {
                        Seed::Field(f, j) if f == fi => Fl::<P::V, B>::unit(j),
                        Seed::Points(f) if f == fi => Fl::<P::V, B>::splat(multidouble::dd::DD::ONE),
                        _ => Fl::zero(),
                    })
                    .collect();
                Fl::<T, B>::from_tangents(&self.load::<P>(z, o), &t)
            })
            .collect();
        let gu: Vec<T> = g
            .iter()
            .enumerate()
            .map(|(i, &gi)| {
                let t: Vec<P::V> = seeds
                    .iter()
                    .map(|seed| {
                        if *seed == Seed::Global(i) {
                            P::splat(P::ONE)
                        } else {
                            <P::V as BaseLane>::zero()
                        }
                    })
                    .collect();
                T::from_tangents(P::splat(gi), &t)
            })
            .collect();
        let s: State<T, B> = self.block_state::<T>(b, &inp, &gu, prep);
        #[cfg(feature = "mutate")]
        let swap = _controls && self.control == crate::control::Control::TangentOrder && seeds.len() > 1;
        #[cfg(not(feature = "mutate"))]
        let swap = false;
        #[cfg(feature = "mutate")]
        let shift = _controls && self.control == crate::control::Control::TangentShift;
        #[cfg(not(feature = "mutate"))]
        let shift = false;
        (0..seeds.len())
            .map(|k| {
                let k = if swap { seeds.len() - 1 - k } else { k };
                let mut out = Vec::with_capacity(E::NF * m);
                for sq in &s {
                    let t = match (shift, k) {
                        (true, 0) => sq.value(),
                        (true, k) => sq.tangent(k - 1),
                        _ => sq.tangent(k),
                    };
                    for i in 0..m {
                        out.push(P::field_get(&t, i));
                    }
                }
                out
            })
            .collect()
    }

    /// The Jacobian from its column tasks' columns: the entries, the targets' -1, the projected rows, the extra rows
    /// and the row scaling, in `jacobian`'s order
    fn assemble<P: Precision<Native>>(
        &self,
        tasks: &[(usize, Seed)],
        cols: &[Vec<P::Scalar>],
    ) -> Result<(Vec<Vec<f64>>, usize), String> {
        let l = self.len();
        let m = Self::M;
        let ld = ld_for(l);
        let mut c: Vec<Vec<f64>> = (0..P::PARTS).map(|_| vec![0.0; ld * l]).collect();
        let add = |c: &mut [Vec<f64>], idx: usize, v: P::Scalar| {
            let s = crate::residual::matrix_entry::<P>(c, idx) + v;
            for (q, cq) in c.iter_mut().enumerate() {
                cq[idx] = P::part(s, q);
            }
        };
        for (&(b, seed), col) in tasks.iter().zip(cols) {
            let r0 = self.row_block(b);
            for (jj, cj) in self.column_range(b, seed).enumerate() {
                #[cfg(feature = "mutate")]
                if self.control == crate::control::Control::DropColumn(cj) {
                    continue;
                }
                for r in Self::task_rows(seed, jj) {
                    for (q, cq) in c.iter_mut().enumerate() {
                        cq[cj * ld + r0 + r] = P::part(col[r], q);
                    }
                }
            }
        }
        for b in 0..self.k() + 1 {
            let t = self.block_target(b);
            let r0 = self.row_block(b);
            for r in 0..E::NF * m {
                add(&mut c, (t + r) * ld + r0 + r, -P::ONE);
            }
        }
        self.project_jacobian::<P>(&mut c, ld);
        let re = self.row_extra();
        for (r, row) in self.extra.iter().enumerate() {
            for &(i, w) in &row.terms {
                add(&mut c, i * ld + re + r, P::from_dd(w));
            }
        }
        let scale = self.jac_row_factors::<P>()?;
        if !scale.is_empty() {
            let mut cur = vec![0.0; P::PARTS];
            for j in 0..l {
                for (r, &sr) in scale.iter().enumerate() {
                    let idx = j * ld + r;
                    for q in 0..P::PARTS {
                        cur[q] = c[q][idx];
                    }
                    let v = Self::jac_scaled::<P>(&cur, sr);
                    for (q, cq) in c.iter_mut().enumerate() {
                        cq[idx] = P::part(v, q);
                    }
                }
            }
        }
        Ok((c, ld))
    }

    /// The Jacobian's row factors (`row_scale`) in P, each with its product by +0; empty without a scaling. An entry
    /// of +0 parts scales to the same bits in every column, so that product is formed once per row.
    pub(crate) fn jac_row_factors<P: Precision<Native>>(&self) -> Result<Vec<RowFactor<P>>, String> {
        let l = self.len();
        if self.row_scale.is_empty() {
            return Ok(Vec::new());
        }
        if self.row_scale.len() != l {
            return Err(format!("row_scale has {} factors for {l} rows", self.row_scale.len()));
        }
        Ok(self
            .row_scale
            .iter()
            .map(|&sr| {
                let s = P::from_dd(multidouble::dd::DD::from_f64(sr));
                (s, P::ZERO * s)
            })
            .collect())
    }

    /// A Jacobian entry of parts `cur` times its row's factor (s, +0 s) from `jac_row_factors`
    pub(crate) fn jac_scaled<P: Precision<Native>>(cur: &[f64], (s, zs): RowFactor<P>) -> P::Scalar {
        if cur.iter().all(|x| x.to_bits() == 0) {
            zs
        } else {
            P::from_raw(cur) * s
        }
    }

    /// The layout as a problem ([`multisolver::Problem`]) in double-, quad- or octo-double whose exact Jacobian takes n
    /// tangents per evaluation: `jacobian_tangents` with multidouble's `Du`, `Qu` or `Ou` lanes for n = 1 and
    /// `Dun<n>`, `Qun<n>` or `Oun<n>` for n = 2, 4 or 8; any other n is an error. In each precision its residual is
    /// the layout's and its Jacobian `jacobian`'s, bit for bit, so multisolver's solvers take the same steps on it as
    /// on the layout; only the Jacobian's cost changes, one evaluation of a block serving up to n of its columns.
    pub fn with_tangents(&self, n: usize) -> Result<WithTangents<'_, E, B>, String> {
        match n {
            1 | 2 | 4 | 8 => Ok(WithTangents { sh: self, n }),
            _ => Err(format!("with_tangents: 1, 2, 4 or 8 tangents per evaluation, not {n}")),
        }
    }
}

/// A layout as a problem whose Jacobian takes several tangents per evaluation ([`Shooting::with_tangents`])
pub struct WithTangents<'a, E: Equations<B>, const B: usize> {
    sh: &'a Shooting<E, B>,
    n: usize,
}

impl<E: Equations<B>, const B: usize> WithTangents<'_, E, B> {
    /// the tangents per evaluation: 1, 2, 4 or 8
    pub fn tangents(&self) -> usize {
        self.n
    }
}

/// `Problem<P>` for `WithTangents`, from P's lanes with one tangent and with several
macro_rules! problem_with_tangents {
    ($($p:ty, $one:ty, $many:ident;)*) => {$(
        impl<E: Equations<B>, const B: usize> Problem<$p> for WithTangents<'_, E, B> {
            fn len(&self) -> usize {
                self.sh.len()
            }
            fn residual(&self, z: &[&[f64]], par: bool) -> Result<Vec<<$p as Precision<Native>>::Scalar>, String> {
                self.sh.residual::<$p>(z, par)
            }
            fn jacobian(&self, z: &[&[f64]], par: bool) -> Result<(Vec<Vec<f64>>, usize), String> {
                match self.n {
                    1 => self.sh.jacobian_tangents::<$p, $one>(z, par),
                    2 => self.sh.jacobian_tangents::<$p, $many<2>>(z, par),
                    4 => self.sh.jacobian_tangents::<$p, $many<4>>(z, par),
                    8 => self.sh.jacobian_tangents::<$p, $many<8>>(z, par),
                    n => Err(format!("with_tangents: 1, 2, 4 or 8 tangents per evaluation, not {n}")),
                }
            }
        }
    )*};
}

problem_with_tangents! {
    Double, Du, Dun;
    Quad, Qu, Qun;
    Octo, Ou, Oun;
}
