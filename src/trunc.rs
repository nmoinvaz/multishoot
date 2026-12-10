//! Truncated power series over a number of the series (`SeriesNum`): products, quotients, powers, sums, derivatives,
//! antiderivatives, composition, reversion and the shift to another point, each to a given order n (n + 1
//! coefficients, lowest first). The number is double-double (`DD`), a field of lanes (`Fl<T, B>`, so that a series in
//! an endpoint map carries the tangents and jets of the unknowns it depends on) or a complex number (multisolver's
//! `Cx<P>`); only the four operations and negation are used, so one code serves them all.
//!
//! These are the operations a `SonicSystem`'s residual is formed from. Each takes its inputs to the order it names
//! and panics on a shorter slice.
use crate::sonic::SeriesNum;
use multidouble::dd::DD;

/// the constant x
fn c<S: SeriesNum>(x: f64) -> S {
    S::cst(DD::from_f64(x))
}

/// coefficient k of a b
pub fn mul_k<S: SeriesNum>(a: &[S], b: &[S], k: usize) -> S {
    let mut s = a[0] * b[k];
    for j in 1..=k {
        s = s + a[j] * b[k - j];
    }
    s
}

/// a b to order n
pub fn mul<S: SeriesNum>(a: &[S], b: &[S], n: usize) -> Vec<S> {
    (0..=n).map(|k| mul_k(a, b, k)).collect()
}

/// a / b to order n, b_0 nonzero
pub fn div<S: SeriesNum>(a: &[S], b: &[S], n: usize) -> Vec<S> {
    let mut q: Vec<S> = Vec::with_capacity(n + 1);
    for k in 0..=n {
        let mut s = a[k];
        for j in 0..k {
            s = s - q[j] * b[k - j];
        }
        q.push(s / b[0]);
    }
    q
}

/// f^(p/q) to order n, q >= 1 and f_0 nonzero, from g0 = f_0^(p/q) on the branch the caller picks: q f g' = p f' g
/// gives g_k = sum_{j=1..k} (p j - q (k - j)) f_j g_(k-j) / (q k f_0), its weights exact integers
pub fn powr<S: SeriesNum>(f: &[S], p: i32, q: u32, g0: S, n: usize) -> Vec<S> {
    let (pf, qf) = (p as f64, q as f64);
    let mut g = Vec::with_capacity(n + 1);
    g.push(g0);
    for k in 1..=n {
        let mut s = f[1] * g[k - 1] * c(pf - qf * (k - 1) as f64);
        for j in 2..=k {
            s = s + f[j] * g[k - j] * c(pf * j as f64 - qf * (k - j) as f64);
        }
        g.push(s / (f[0] * c(qf * k as f64)));
    }
    g
}

/// exp(a) to order n, a_0 = 0: y' = a' y, so that n y_n = sum_{k=1..n} k a_k y_(n-k)
pub fn exp<S: SeriesNum>(a: &[S], n: usize) -> Vec<S> {
    let mut y = vec![c::<S>(0.0); n + 1];
    y[0] = c(1.0);
    for m in 1..=n {
        let mut s = c::<S>(0.0);
        for k in 1..=m {
            s = s + a[k] * y[m - k] * c(k as f64);
        }
        y[m] = s / c(m as f64);
    }
    y
}

/// y' to order n, from y to order n + 1
pub fn deriv<S: SeriesNum>(y: &[S], n: usize) -> Vec<S> {
    (0..=n).map(|k| y[k + 1] * c((k + 1) as f64)).collect()
}

/// the antiderivative of a that vanishes at 0, to order n (a to order n - 1)
pub fn integ<S: SeriesNum>(a: &[S], n: usize) -> Vec<S> {
    let mut r = vec![c::<S>(0.0); n + 1];
    for j in 1..=n {
        r[j] = a[j - 1] / c(j as f64);
    }
    r
}

/// the polynomial a + b t as a series to order n
pub fn lin<S: SeriesNum>(a: S, b: S, n: usize) -> Vec<S> {
    let mut v = vec![c::<S>(0.0); n + 1];
    v[0] = a;
    if n > 0 {
        v[1] = b;
    }
    v
}

/// a + b termwise, to the shorter's length
pub fn add<S: SeriesNum>(a: &[S], b: &[S]) -> Vec<S> {
    a.iter().zip(b).map(|(&x, &y)| x + y).collect()
}

/// a - b termwise, to the shorter's length
pub fn sub<S: SeriesNum>(a: &[S], b: &[S]) -> Vec<S> {
    a.iter().zip(b).map(|(&x, &y)| x - y).collect()
}

/// s a termwise
pub fn scale<S: SeriesNum>(a: &[S], s: S) -> Vec<S> {
    a.iter().map(|&x| x * s).collect()
}

/// the sum of the series c at h by Horner's rule, c nonempty
pub fn horner<S: SeriesNum>(c: &[S], h: S) -> S {
    let mut s = c[c.len() - 1];
    for k in (0..c.len() - 1).rev() {
        s = s * h + c[k];
    }
    s
}

/// a(u(t)) to order n, u_0 = 0 (u to order n), by Horner's rule in u
pub fn compose<S: SeriesNum>(a: &[S], u: &[S], n: usize) -> Vec<S> {
    let top = (a.len() - 1).min(n);
    let mut r = vec![c::<S>(0.0); n + 1];
    r[0] = a[top];
    for j in (0..top).rev() {
        r = mul(&r, u, n);
        r[0] = r[0] + a[j];
    }
    r
}

/// The inverse u(x) of x(u) = sum_{j >= 1} x_j u^j to order n, x_0 = 0 and x_1 nonzero: u = (x - (x(u) - x_1 u)) / x_1,
/// each pass fixing one more order
pub fn invert<S: SeriesNum>(x: &[S], n: usize) -> Vec<S> {
    let zero = c::<S>(0.0);
    let mut u = vec![zero; n + 1];
    if n == 0 {
        return u;
    }
    u[1] = c::<S>(1.0) / x[1];
    let mut rest = x[..=n].to_vec();
    rest[0] = zero;
    rest[1] = zero;
    for _ in 1..n {
        let r = compose(&rest, &u, n);
        for j in 2..=n {
            u[j] = (zero - r[j]) / x[1];
        }
    }
    u
}

/// The series about t0 of the series a about 0, to order n (a to order n or more), by repeated synthetic division,
/// with no binomial coefficients
pub fn shift<S: SeriesNum>(a: &[S], t0: S, n: usize) -> Vec<S> {
    let mut b = a.to_vec();
    let m = b.len() - 1;
    for i in 0..m {
        for j in (i..m).rev() {
            let next = b[j + 1];
            b[j] = b[j] + t0 * next;
        }
    }
    b.truncate(n + 1);
    b
}
