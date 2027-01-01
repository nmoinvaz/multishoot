//! The multipliers of a closed orbit: the factors by which small disturbances of it grow once around.
//!
//! A disturbance of the start returns after the orbit's time as the product of the pieces' matrices on it, each with
//! its join, so an orbit closed by a symmetry has the symmetry in it. The eigenvalues of that product are the Floquet
//! multipliers, and ln|mu| / T is the growth rate of a disturbance. One of them is 1: the orbit shifted in time.
//!
//! The product is not formed: its rounding is that of its largest entry, which would cost the smaller multipliers their
//! digits. A basis of a few columns is carried around the orbit, orthonormalized after every piece (subspace
//! iteration on a product, as the discrete QR methods for Lyapunov exponents do: Dieci, Russell and Van Vleck, SIAM J.
//! Numer. Anal. 34 (1997) 402), and the multipliers are the eigenvalues of a matrix of the basis' size.
use super::{Block, ClosedOrbit, Orbit, Pieces};
use crate::bits::{ilog2, pow2};
use crate::plane::{Complex, Real};
use multidouble::dd::{DdAcc, DD};
use multidouble::dot::dd_matmul;
use multisolver::prec::nan_max;

type C = Complex<DD>;

/// The settings of [`ClosedOrbit::multipliers`]
#[derive(Clone, Copy, Debug)]
pub struct MultiplierOpts {
    /// Columns carried besides those wanted (default 8). Each turn shrinks the error of a multiplier mu by the modulus
    /// of the first one not carried over |mu|.
    pub extra: usize,
    /// turns around the orbit at most (default 60)
    pub turns: usize,
    /// the residual and the change at which a multiplier counts as found ([`Multiplier`], default 1e-20)
    pub tol: f64,
}

impl Default for MultiplierOpts {
    fn default() -> Self {
        MultiplierOpts {
            extra: 8,
            turns: 60,
            tol: 1e-20,
        }
    }
}

/// One multiplier of an orbit
#[derive(Clone, Copy, Debug)]
pub struct Multiplier {
    pub re: DD,
    pub im: DD,
    /// How far its disturbance x returns from mu x after a turn: |P x - mu x| / (|mu| |x|). It is not small while the
    /// directions carried do not hold the disturbance, even when the multiplier itself no longer moves.
    pub residual: f64,
    /// Its change in the last turn, relative to it. Where disturbances of different growth are nearly parallel, the
    /// multiplier is off by many times the residual, and its change shows that.
    pub change: f64,
    /// whether both are at most the tolerance: in a list that did not converge, the ones that count as found
    pub settled: bool,
}

impl Multiplier {
    /// the growth rate per unit of time of an orbit that closes after `time`: ln|mu| / time
    pub fn rate(&self, time: DD) -> DD {
        // the squares of parts scaled by a power of two stay in range
        let largest = nan_max(self.re.hi.abs(), self.im.hi.abs());
        if largest == 0.0 {
            return DD::from_f64(f64::NEG_INFINITY);
        }
        let scale = pow2(-ilog2(largest).clamp(-1022, 1022));
        let (x, y) = (self.re.mul_pwr2(scale), self.im.mul_pwr2(scale));
        ((x * x + y * y).ln().mul_pwr2(0.5) - DD::from_f64(scale).ln()) / time
    }
}

/// What [`ClosedOrbit::multipliers`] returns
#[derive(Clone, Debug)]
pub struct Multipliers {
    /// the multipliers wanted, the largest modulus first
    pub values: Vec<Multiplier>,
    /// whether each has settled
    pub converged: bool,
    /// the turns taken
    pub turns: usize,
    /// The distance of the nearest multiplier from 1. The orbit shifted in time has the multiplier 1, so this is the
    /// error of the orbit and of its time steps. None when the multipliers that settled, those carried besides the
    /// wanted ones included, do not reach down to 1: ask for more of them.
    pub neutral: Option<f64>,
}

impl<P: Pieces> ClosedOrbit<'_, P> {
    /// The `count` multipliers of largest modulus of the orbit `at`, by the time steps held. It costs one Newton matrix.
    ///
    /// Only the disturbances that the joins let through are seen. A join that also projects on some of them, such as
    /// those smooth across an edge of the grid, gives the multipliers of these alone.
    pub fn multipliers(&self, at: &Orbit, count: usize, opts: &MultiplierOpts) -> Result<Multipliers, String> {
        spectrum(&self.blocks(at), count, opts)
    }
}

/// the multipliers of the product of the blocks, the first applied first
fn spectrum(blocks: &[Block], count: usize, opts: &MultiplierOpts) -> Result<Multipliers, String> {
    let n = blocks[0].cols;
    if count == 0 || count > n {
        return Err(format!("multipliers: {count} wanted of an orbit of {n} unknowns"));
    }
    let k = count.saturating_add(opts.extra).min(n);
    let mut last: Vec<C> = Vec::new();
    let mut q = Basis::start(n, k);
    let mut out = Multipliers {
        values: Vec::new(),
        converged: false,
        turns: 0,
        neutral: None,
    };
    for turn in 1..=opts.turns.max(1) {
        let from = q.clone();
        let mut t = identity(k);
        for b in blocks {
            let r = q.advance(b)?;
            t = product(&r, &t, k);
        }
        // A turn takes the basis F to Q t. Within F it is the matrix A t with A = F^T Q, which turns into signs as the
        // columns settle in the order of their growth. What rounding leaves below A's diagonal changes a multiplier by
        // its own size only, but it would meet the largest entries of t here, so it is cleared first.
        let on = from.against(&q);
        let signs: Vec<DD> = (0..k * k)
            .map(|p| {
                if p % k < p / k && on[p].hi.abs() <= 1e-28 {
                    DD::ZERO
                } else {
                    on[p]
                }
            })
            .collect();
        let mut within = product(&signs, &t, k);
        // by a power of two to entries of order one, so that no square leaves the range of f64
        let largest = within.iter().map(|x| x.hi.abs()).fold(0.0, nan_max);
        let unit = if largest > 0.0 && largest.is_finite() {
            pow2(ilog2(largest).clamp(-1022, 1022))
        } else {
            1.0
        };
        within.iter_mut().for_each(|x| *x = x.mul_pwr2(1.0 / unit));
        let beyond = q.beyond(&from, &signs);
        let back = SmallLu::factor(signs.iter().map(|&x| C::new(x, DD::ZERO)).collect(), k);
        let mut found: Vec<C> = eigenvalues(&within, k)?
            .into_iter()
            .map(|mu| C::new(mu.re.mul_pwr2(unit), mu.im.mul_pwr2(unit)))
            .collect();
        found.sort_by(|a, b| b.mag().total_cmp(&a.mag()).then(b.im.hi.total_cmp(&a.im.hi)));
        // For an eigenvector y of A t, the disturbance x = F y returns as Q t y = mu Q A^-1 y, so the residual
        // |P x - mu x| / (|mu| |x|) is |(Q - F A) A^-1 y| / |y|, without the sizes of t
        let scaled = |mu: &C| C::new(mu.re.mul_pwr2(1.0 / unit), mu.im.mul_pwr2(1.0 / unit));
        let residual = |mu: &C| {
            let y = null_vector(&within, k, scaled(mu));
            beyond.length_of(&back.solve(&y)) / length(&y)
        };
        let change = |mu: &C| {
            let d = last.iter().map(|l| (*mu - *l).mag()).fold(f64::INFINITY, f64::min);
            // a basis of all directions has the multipliers at the first turn
            if k == n || d == 0.0 {
                0.0
            } else {
                d / mu.mag()
            }
        };
        out.values = found[..count]
            .iter()
            .map(|mu| {
                let (residual, change) = (residual(mu), change(mu));
                let settled = residual <= opts.tol && change <= opts.tol;
                Multiplier {
                    re: mu.re,
                    im: mu.im,
                    residual,
                    change,
                    settled,
                }
            })
            .collect();
        out.turns = turn;

        out.converged = out.values.iter().all(|v| v.settled);
        if out.converged || turn == opts.turns {
            let wanted = out.values.iter().take_while(|v| v.settled).count();
            let more = found[count..]
                .iter()
                .take_while(|mu| wanted == count && residual(mu) <= opts.tol && change(mu) <= opts.tol)
                .count();
            let settled = &found[..wanted + more];
            let off = |mu: &C| (*mu - C::one()).mag();
            let reach = settled.len() == n || settled.last().is_some_and(|mu| mu.mag() <= 1.0 + 1e-6);
            out.neutral = reach.then(|| settled.iter().map(off).fold(f64::INFINITY, f64::min));
        }
        if out.converged {
            break;
        }
        last = found;
    }
    Ok(out)
}

fn length(y: &[C]) -> f64 {
    y.iter().fold(DD::ZERO, |s, y| s + y.abs2().re).hi.sqrt()
}

/// The LU factors of a k x k matrix, row by row, with partial pivoting. A pivot below the rounding of the largest entry
/// is replaced by that rounding.
struct SmallLu {
    k: usize,
    m: Vec<C>,
    order: Vec<usize>,
}

impl SmallLu {
    fn factor(mut m: Vec<C>, k: usize) -> Self {
        let size = |x: C| x.mag();
        let largest = m.iter().map(|&x| size(x)).fold(0.0, nan_max);
        let least = if largest > 0.0 {
            (1e-32 * largest).max(1e-290)
        } else {
            1.0
        };
        let mut order: Vec<usize> = (0..k).collect();
        for c in 0..k {
            let p = (c..k)
                .max_by(|&i, &j| size(m[i * k + c]).total_cmp(&size(m[j * k + c])))
                .unwrap_or(c);
            if p != c {
                (0..k).for_each(|j| m.swap(p * k + j, c * k + j));
                order.swap(p, c);
            }
            if size(m[c * k + c]) < least {
                m[c * k + c] = C::new(DD::from_f64(least), DD::ZERO);
            }
            for i in c + 1..k {
                let l = m[i * k + c] / m[c * k + c];
                m[i * k + c] = l;
                for j in c + 1..k {
                    m[i * k + j] = m[i * k + j] - l * m[c * k + j];
                }
            }
        }
        SmallLu { k, m, order }
    }

    fn solve(&self, y: &[C]) -> Vec<C> {
        let (k, m) = (self.k, &self.m);
        let mut x: Vec<C> = self.order.iter().map(|&i| y[i]).collect();
        for i in 1..k {
            x[i] = (0..i).fold(x[i], |s, j| s - m[i * k + j] * x[j]);
        }
        for i in (0..k).rev() {
            x[i] = (i + 1..k).fold(x[i], |s, j| s - m[i * k + j] * x[j]) / m[i * k + i];
        }
        x
    }
}

/// A vector y with (a - mu) y = 0 for an eigenvalue mu of the real k x k matrix a, by two steps of inverse iteration
fn null_vector(a: &[DD], k: usize, mu: C) -> Vec<C> {
    let mut m: Vec<C> = a.iter().map(|&x| C::new(x, DD::ZERO)).collect();
    for i in 0..k {
        m[i * k + i] = m[i * k + i] - mu;
    }
    let lu = SmallLu::factor(m, k);
    (0..2).fold(vec![C::one(); k], |y, _| {
        let x = lu.solve(&y);
        let top = x.iter().map(|x| x.mag()).fold(0.0, nan_max);
        let scale = C::new(DD::ONE / DD::from_f64(top), DD::ZERO);
        x.into_iter().map(|x| x * scale).collect()
    })
}

/// k orthonormal columns of n rows, stored row by row as the blocks are
#[derive(Clone)]
struct Basis {
    n: usize,
    k: usize,
    v: Vec<DD>,
}

impl Basis {
    /// fixed columns in general position, orthonormalized
    fn start(n: usize, k: usize) -> Self {
        let entry = |p: usize| {
            let bits = (p as u64)
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407)
                >> 12;
            bits as f64 * pow2(-51) - 1.0
        };
        let mut b = Basis {
            n,
            k,
            v: (0..n * k).map(|p| DD::from_f64(entry(p + 1))).collect(),
        };
        b.orthonormalize();
        b
    }

    /// The block times the columns, orthonormalized: returns R of the product Q R, row by row
    fn advance(&mut self, b: &Block) -> Result<Vec<DD>, String> {
        let (hi, lo): (Vec<f64>, Vec<f64>) = self.v.iter().map(|v| (v.hi, v.lo)).unzip();
        let (hi, lo) = dd_matmul(b.rows, b.cols, self.k, (&b.a.0, &b.a.1), (&hi, &lo), false);
        if b.rows < self.k {
            return Err(format!(
                "multipliers: a piece of {} unknowns for {} columns",
                b.rows, self.k
            ));
        }
        self.n = b.rows;
        self.v = hi.into_iter().zip(lo).map(|(hi, lo)| DD { hi, lo }).collect();
        if self.v.iter().any(|v| !v.hi.is_finite()) {
            return Err("multipliers: the matrix of a piece is not finite".into());
        }
        Ok(self.orthonormalize())
    }

    fn dot(&self, a: usize, o: &Basis, b: usize) -> DD {
        (0..self.n)
            .fold(DdAcc::zero(), |s, i| {
                s.add_prod(self.v[i * self.k + a], o.v[i * o.k + b])
            })
            .finish()
    }

    /// self^T o, row by row
    fn against(&self, o: &Basis) -> Vec<DD> {
        (0..self.k * o.k).map(|p| self.dot(p / o.k, o, p % o.k)).collect()
    }

    /// self - from on: what of the columns is not in the span of `from`, whose product with them is `on`
    fn beyond(&self, from: &Basis, on: &[DD]) -> Basis {
        let k = self.k;
        let v = (0..self.n * k).map(|p| {
            let (i, c) = (p / k, p % k);
            (0..k)
                .fold(DdAcc::zero().add(self.v[p]), |s, j| {
                    s.add_prod(-from.v[i * k + j], on[j * k + c])
                })
                .finish()
        });
        Basis {
            n: self.n,
            k,
            v: v.collect(),
        }
    }

    /// the length of the columns' combination y
    fn length_of(&self, y: &[C]) -> f64 {
        let row = |i: usize| (0..self.k).fold(C::zero(), |s, j| s + y[j] * C::new(self.v[i * self.k + j], DD::ZERO));
        length(&(0..self.n).map(row).collect::<Vec<_>>())
    }

    /// Gram-Schmidt, each column's projections removed twice, and again while more than half of it goes. What a column
    /// keeps of a faster one grows by their ratio in the next turn. A column that vanishes is replaced by another
    /// direction, with zeros in R: its multiplier is zero.
    fn orthonormalize(&mut self) -> Vec<DD> {
        let k = self.k;
        let mut r = vec![DD::ZERO; k * k];
        for c in 0..k {
            let mut instead = 0;
            loop {
                let largest = (0..self.n).map(|i| self.v[i * k + c].hi.abs()).fold(0.0, nan_max);
                if largest > 0.0 {
                    // a power of two that keeps the squares in range
                    let scale = pow2(-ilog2(largest).clamp(-1022, 1022));
                    self.each(c, |v| v.mul_pwr2(scale));
                    let mut size = self.dot(c, self, c).sqrt();
                    for pass in 0..4 {
                        for p in 0..c {
                            let d = self.dot(p, self, c);
                            for i in 0..self.n {
                                self.v[i * k + c] = self.v[i * k + c] - d * self.v[i * k + p];
                            }
                            if instead == 0 {
                                r[p * k + c] = r[p * k + c] + d.mul_pwr2(1.0 / scale);
                            }
                        }
                        let before = size;
                        size = self.dot(c, self, c).sqrt();
                        if pass > 0 && size.hi > 0.5 * before.hi || size.hi == 0.0 {
                            break;
                        }
                    }
                    if size.hi > 0.0 {
                        self.each(c, |v| v / size);
                        if instead == 0 {
                            r[c * k + c] = size.mul_pwr2(1.0 / scale);
                        }
                        break;
                    }
                }
                for i in 0..self.n {
                    self.v[i * k + c] = if i == instead { DD::ONE } else { DD::ZERO };
                }
                instead += 1;
            }
        }
        r
    }

    fn each(&mut self, c: usize, f: impl Fn(DD) -> DD) {
        for v in self.v.iter_mut().skip(c).step_by(self.k) {
            *v = f(*v);
        }
    }
}

fn identity(k: usize) -> Vec<DD> {
    (0..k * k)
        .map(|p| if p / k == p % k { DD::ONE } else { DD::ZERO })
        .collect()
}

/// a b for k x k matrices, row by row
fn product(a: &[DD], b: &[DD], k: usize) -> Vec<DD> {
    (0..k * k)
        .map(|p| {
            (0..k)
                .fold(DdAcc::zero(), |s, j| s.add_prod(a[p / k * k + j], b[j * k + p % k]))
                .finish()
        })
        .collect()
}

/// The eigenvalues of a real k x k matrix, row by row: Householder's reduction to Hessenberg form and the QR iteration
/// with Wilkinson's shift, in complex double-double (Golub and Van Loan, Matrix Computations, 4th ed., 2013, sections
/// 7.4 and 7.5)
fn eigenvalues(a: &[DD], k: usize) -> Result<Vec<C>, String> {
    let zero = C::zero();
    let real = |x: DD| C::new(x, DD::ZERO);
    let size = |x: C| x.mag();
    let mut h: Vec<C> = a.iter().map(|&x| real(x)).collect();
    let largest = h.iter().map(|&x| size(x)).fold(0.0, nan_max);
    if largest == 0.0 {
        return Ok(vec![zero; k]);
    }
    if !largest.is_finite() {
        return Err("multipliers: the small matrix is not finite".into());
    }
    for c in 0..k.saturating_sub(2) {
        let norm = (c + 1..k).fold(DD::ZERO, |s, i| s + h[i * k + c].abs2().re).sqrt();
        if norm.hi == 0.0 {
            continue;
        }
        let x0 = h[(c + 1) * k + c];
        let m = x0.abs2().re.sqrt();
        let phase = if m.hi > 0.0 {
            C::new(x0.re / m, x0.im / m)
        } else {
            C::one()
        };
        let mut v: Vec<C> = (c + 1..k).map(|i| h[i * k + c]).collect();
        v[0] = v[0] + phase * real(norm);
        let two = real(DD::from_f64(2.0) / v.iter().fold(DD::ZERO, |s, x| s + x.abs2().re));
        for j in 0..k {
            let s = v
                .iter()
                .enumerate()
                .fold(zero, |s, (i, x)| s + x.conj() * h[(c + 1 + i) * k + j])
                * two;
            for (i, &x) in v.iter().enumerate() {
                h[(c + 1 + i) * k + j] = h[(c + 1 + i) * k + j] - x * s;
            }
        }
        for i in 0..k {
            let s = v
                .iter()
                .enumerate()
                .fold(zero, |s, (j, &x)| s + h[i * k + c + 1 + j] * x)
                * two;
            for (j, x) in v.iter().enumerate() {
                h[i * k + c + 1 + j] = h[i * k + c + 1 + j] - s * x.conj();
            }
        }
        for i in c + 2..k {
            h[i * k + c] = zero;
        }
    }
    const EPS: f64 = 1e-31;
    let (mut hi, mut since) = (k, 0);
    while hi > 1 {
        let small = |h: &[C], i: usize| {
            let near = size(h[i * k + i]) + size(h[(i - 1) * k + i - 1]);
            // rounding of the large entries can keep a small one from its own floor
            size(h[i * k + i - 1]) <= EPS * if since > 40 { largest } else { near }
        };
        let lo = (1..hi).rev().find(|&i| small(&h, i)).unwrap_or(0);
        if lo > 0 {
            h[lo * k + lo - 1] = zero;
        }
        if lo == hi - 1 {
            (hi, since) = (hi - 1, 0);
            continue;
        }
        since += 1;
        if since > 400 {
            return Err("multipliers: the QR iteration did not converge".into());
        }
        let at = |i: usize, j: usize| h[i * k + j];
        let (a, b, c, d) = (
            at(hi - 2, hi - 2),
            at(hi - 2, hi - 1),
            at(hi - 1, hi - 2),
            at(hi - 1, hi - 1),
        );
        let half = real(DD::from_f64(0.5));
        let (mean, diff) = ((a + d) * half, (a - d) * half);
        let root = (diff * diff + b * c).sqrt();
        let (one, two) = (mean + root, mean - root);
        let mut shift = if size(one - d) < size(two - d) { one } else { two };
        if since % 11 == 10 {
            shift = d + real(c.abs2().re.sqrt());
        }
        let (mut x, mut y) = (h[lo * k + lo] - shift, h[(lo + 1) * k + lo]);
        for i in lo..hi - 1 {
            let r = (x.abs2().re + y.abs2().re).sqrt();
            let (cs, sn) = if r.hi == 0.0 {
                (C::one(), zero)
            } else {
                (C::new(x.re / r, x.im / r), C::new(y.re / r, y.im / r))
            };
            for j in i.saturating_sub(1)..k {
                let (p, q) = (h[i * k + j], h[(i + 1) * k + j]);
                h[i * k + j] = cs.conj() * p + sn.conj() * q;
                h[(i + 1) * k + j] = cs * q - sn * p;
            }
            for row in 0..=(i + 2).min(hi - 1) {
                let (p, q) = (h[row * k + i], h[row * k + i + 1]);
                h[row * k + i] = p * cs + q * sn;
                h[row * k + i + 1] = q * cs.conj() - p * sn.conj();
            }
            if i + 2 < hi {
                (x, y) = (h[(i + 1) * k + i], h[(i + 2) * k + i]);
            }
        }
    }
    Ok((0..k).map(|i| h[i * k + i]).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use multidouble::linalg::{ld_for, DDLu};

    fn random(seed: &mut u64) -> DD {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        DD::from_f64((*seed >> 12) as f64 * pow2(-51) - 1.0)
    }

    /// Blocks X_(j+1) D_j X_j^-1 with random X and diagonal D_j, so that the product has the eigenvalues prod_j D_j.
    /// Direction i is scaled by 10^grow[j][i] in block j.
    fn chain(grow: &[Vec<i32>]) -> (Vec<Block>, Vec<DD>) {
        let (s, n, mut seed) = (grow.len(), grow[0].len(), 7);
        let x: Vec<Vec<DD>> = (0..s)
            .map(|_| {
                (0..n * n)
                    .map(|p| random(&mut seed) + if p / n == p % n { DD::from_f64(3.0) } else { DD::ZERO })
                    .collect()
            })
            .collect();
        let ten = |e: i32| {
            let p = (0..e.abs()).fold(DD::ONE, |p, _| p * DD::from_f64(10.0));
            if e < 0 {
                DD::ONE / p
            } else {
                p
            }
        };
        let blocks = (0..s)
            .map(|j| {
                // rows of Y = X_(j+1) D_j X_j^-1 from X_j^T Y^T = D_j X_(j+1)^T
                let ld = ld_for(n);
                let (mut hi, mut lo) = (vec![0.0; ld * n], vec![0.0; ld * n]);
                for a in 0..n {
                    for b in 0..n {
                        (hi[b * ld + a], lo[b * ld + a]) = (x[j][b * n + a].hi, x[j][b * n + a].lo);
                    }
                }
                let lu = DDLu::factor(n, ld, hi, lo, false).unwrap();
                let next = &x[(j + 1) % s];
                let mut a = (Vec::new(), Vec::new());
                for row in 0..n {
                    let mut v: Vec<DD> = (0..n).map(|i| next[row * n + i] * ten(grow[j][i])).collect();
                    lu.solve(&mut v);
                    a.0.extend(v.iter().map(|v| v.hi));
                    a.1.extend(v.iter().map(|v| v.lo));
                }
                Block {
                    rows: n,
                    cols: n,
                    a,
                    by_time: vec![DD::ZERO; n],
                }
            })
            .collect();
        (blocks, (0..n).map(|i| ten(grow.iter().map(|g| g[i]).sum())).collect())
    }

    fn worst(found: &[Multiplier], want: &[DD]) -> f64 {
        let off = |(m, &w): (&Multiplier, &DD)| (m.re - w).hi.hypot(m.im.hi) / w.hi;
        found.iter().zip(want).map(off).fold(0.0, nan_max)
    }

    /// how far the 7 largest are from those planted, carried around and from the product formed
    fn off(name: &str, grow: &[Vec<i32>]) -> (f64, f64) {
        let (blocks, mut want) = chain(grow);
        want.sort_by(|a, b| b.hi.total_cmp(&a.hi));
        let m = spectrum(
            &blocks,
            7,
            &MultiplierOpts {
                extra: 3,
                ..MultiplierOpts::default()
            },
        )
        .unwrap();
        let formed = blocks[1..]
            .iter()
            .fold(whole_of(&blocks[0]), |p, b| product(&whole_of(b), &p, 12));
        let mut all = eigenvalues(&formed, 12).unwrap();
        all.sort_by(|a, b| b.mag().total_cmp(&a.mag()));
        let naive: Vec<Multiplier> = all[..7]
            .iter()
            .map(|c| Multiplier {
                re: c.re,
                im: c.im,
                residual: 0.0,
                change: 0.0,
                settled: true,
            })
            .collect();
        let e = (worst(&m.values, &want), worst(&naive, &want));
        println!(
            "{name}: {} turns, off by {:.1e}; from the product formed {:.1e}",
            m.turns, e.0, e.1
        );
        e
    }

    /// Pass criteria: eigenvalues 10^6 ... 10^-5, also by way of a growth that differs by 10^8 between the directions,
    /// within 1e-15, which a list with one of them off by 1e-14 misses. Of the eigenvalues 10^20, 10^15, ..., 10^-35 the 7 largest within 1e-6, where the product formed,
    /// the control, misses that. The blocks' own rounding, 1e-32 of entries of 10^16 against the factor 10^-8 of the
    /// seventh, leaves 1e-8 at best.
    #[test]
    fn chains() {
        let n = 12;
        assert!(off("even", &[(0..n).map(|i| 6 - i).collect(), vec![0; 12], vec![0; 12]]).0 <= 1e-15);
        let wrong = [1.0, 1.0 + 1e-14].map(|x| Multiplier {
            re: DD::from_f64(x),
            im: DD::ZERO,
            residual: 0.0,
            change: 0.0,
            settled: true,
        });
        assert!(worst(&wrong, &[DD::ONE; 2]) > 1e-15);
        let there = |s: i32| (0..n).map(|i| s * [4, -4, 2][i as usize % 3]).collect();
        assert!(off("uneven", &[there(1), (0..n).map(|i| 6 - i).collect(), there(-1)]).0 <= 1e-15);
        let steep: Vec<i32> = (0..n).map(|i| 20 - 5 * i).collect();
        let (carried, formed) = off(
            "steep",
            &[
                steep.iter().map(|e| e / 5).collect(),
                steep.iter().map(|e| e - e / 5).collect(),
            ],
        );
        assert!(carried <= 1e-6 && formed > 1e-6);
    }

    /// a block from its entries, row by row
    fn plain(n: usize, a: &[f64]) -> Block {
        Block {
            rows: n,
            cols: n,
            a: (a.to_vec(), vec![0.0; n * n]),
            by_time: vec![DD::ZERO; n],
        }
    }

    fn opts(extra: usize) -> MultiplierOpts {
        MultiplierOpts {
            extra,
            ..MultiplierOpts::default()
        }
    }

    /// The pair 1 +- i beside 1 and 1: one real column turns within the pair, and its multiplier is 1 at every turn
    #[test]
    fn a_split_pair_is_not_converged() {
        #[rustfmt::skip]
        let b = plain(4, &[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 1.0, 1.0]);
        let one = spectrum(std::slice::from_ref(&b), 1, &opts(0)).unwrap();
        println!("one column: {} converged {}", one.values[0].re.hi, one.converged);
        assert!(!one.converged && one.neutral.is_none());
        // beside them a third column, which settles by a factor of sqrt 2 a turn
        let m = spectrum(&[b], 2, &MultiplierOpts { turns: 200, ..opts(1) }).unwrap();
        assert!(
            m.converged && (m.values[0].re - DD::ONE).hi.abs() < 1e-18 && (m.values[0].im.hi.abs() - 1.0).abs() < 1e-15
        );
    }

    /// Pass criteria: of eigenvalues 10^6, 10^5, ..., cut off after 5 turns, where the seventh gains 4 digits a turn and
    /// the first 10, some have settled and some not, and the list has not converged. Each that settled is within 1e-15
    /// of its size. The seventh is off by more than the tolerance, so that a flag set on it would be wrong.
    #[test]
    fn some_settle_first() {
        let (blocks, mut want) = chain(&[(0..12).map(|i| 6 - i).collect(), vec![0; 12]]);
        want.sort_by(|a, b| b.hi.total_cmp(&a.hi));
        let m = spectrum(
            &blocks,
            7,
            &MultiplierOpts {
                extra: 3,
                turns: 5,
                ..MultiplierOpts::default()
            },
        )
        .unwrap();
        let off: Vec<f64> = m.values.iter().zip(&want).map(|(m, w)| worst(&[*m], &[*w])).collect();
        println!(
            "after {} turns: {}",
            m.turns,
            m.values
                .iter()
                .zip(&off)
                .map(|(m, e)| format!("{} {e:.0e}", m.settled))
                .collect::<Vec<_>>()
                .join(", ")
        );
        assert!(m.values[0].settled && !m.values[6].settled && !m.converged);
        assert!(m.values.iter().zip(&off).all(|(m, &e)| !m.settled || e <= 1e-15));
        assert!(off[6] > 1e-20);
    }

    /// Multipliers 1, 1/2 and 1/4 with disturbances nearly parallel: where the residual alone reaches the tolerance the
    /// first is off by more than 1000 times that, and where both do by less.
    #[test]
    fn nearly_parallel() {
        let b = plain(3, &[1.0, 3e7, 2e7, 0.0, 0.5, 5e7, 0.0, 0.0, 0.25]);
        let run = |turns: usize| {
            let o = MultiplierOpts {
                extra: 0,
                turns,
                tol: 1e-12,
            };
            let m = spectrum(std::slice::from_ref(&b), 1, &o).unwrap();
            (
                m.values[0].residual,
                (m.values[0].re - DD::ONE).hi.abs(),
                m.converged,
                m.turns,
            )
        };
        let early = (1..200).map(run).find(|m| m.0 <= 1e-12).unwrap();
        let end = run(200);
        println!(
            "residual small after {} turns, off by {:.1e}; converged after {}, {:.1e}",
            early.3, early.1, end.3, end.1
        );
        assert!(!early.2 && early.1 > 1e-9 && end.2 && end.1 <= 1e-9);
    }

    /// Pass criteria: of a zero block the multiplier is 0 and converged. By way of a factor of 2^-600 that the next
    /// block takes back, and for blocks of the sizes 1e-170, 1e-140 and 1e170, the multipliers are within 1e-15 of their
    /// size, and converged also when one of two directions is carried. The rates of 1e-200, 1 and 1e200 are within 1e-12.
    /// A multiplier off by 1e-14 of its size, and the rate of one off by 1e-11, miss those limits.
    #[test]
    fn zero_and_tiny_factors() {
        let zero = spectrum(&[plain(2, &[0.0; 4])], 1, &opts(0)).unwrap();
        assert!(zero.converged && zero.values[0].re.hi == 0.0);
        let all = spectrum(&[plain(2, &[0.0; 4])], 1, &opts(usize::MAX)).unwrap();
        assert!(all.converged);
        let near = |m: &Multiplier, want: f64| (m.re.hi / want - 1.0).abs() <= 1e-15 && m.im.hi == 0.0;
        let (small, large) = (2f64.powi(-600), 2f64.powi(600));
        let way = [
            plain(2, &[3.0 * small, 0.0, 0.0, 2.0 * small]),
            plain(2, &[large, 0.0, 0.0, large]),
        ];
        let m = spectrum(&way, 2, &opts(0)).unwrap();
        println!("by way of 2^-600: {} {}", m.values[0].re.hi, m.values[1].re.hi);
        assert!(near(&m.values[0], 3.0) && near(&m.values[1], 2.0));
        assert!(!near(&m.values[0], 3.0 * (1.0 + 1e-14)));
        for size in [1e-170, 1e-140, 1e170] {
            let m = spectrum(&[plain(2, &[2.0 * size, 0.0, 0.0, size / 4.0])], 1, &opts(0)).unwrap();
            println!(
                "of size {size:e}: {:e}, {} turns, converged {}",
                m.values[0].re.hi, m.turns, m.converged
            );
            assert!(m.converged && near(&m.values[0], 2.0 * size));
        }
        let rate = |size: f64| {
            Multiplier {
                re: DD::from_f64(size),
                im: DD::ZERO,
                ..m.values[0]
            }
            .rate(DD::ONE)
            .hi
        };
        for (size, ln) in [(1e-200, -460.51701859880916), (1e200, 460.51701859880916), (1.0, 0.0)] {
            assert!((rate(size) - ln).abs() < 1e-12, "{size}");
        }
        assert!(rate(1.0 + 1e-11).abs() >= 1e-12);
    }

    fn whole_of(b: &Block) -> Vec<DD> {
        b.a.0.iter().zip(&b.a.1).map(|(&hi, &lo)| DD { hi, lo }).collect()
    }
}
