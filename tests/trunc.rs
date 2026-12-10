//! The truncated series of `trunc` against series known in closed form, with the references formed in quad-double:
//! products, quotients and powers of exp(t), the binomial series and rational functions; exp of ln(1 + t); the
//! derivative, antiderivative, composition, reversion and shift; Horner's sum. The same code runs on a field of lanes
//! (bit for bit the double-double scalars, lane by lane) and on complex double-doubles. Each check has a control fed
//! a wrong result.
#![allow(clippy::needless_range_loop)]
use multishoot::lane::DV;
use multishoot::multidouble::dd::split;
use multishoot::multidouble::qd::QD;
use multishoot::multisolver::singularity::Cx;
use multishoot::trunc::{add, compose, deriv, div, exp, horner, integ, invert, lin, mul, powr, scale, shift, sub};
use multishoot::{Double, Fl, SeriesNum, DD};

const N: usize = 20;
/// the unit roundoff of double-double, 2^-106
const U2: f64 = 1.232595164407831e-32;

fn d(x: f64) -> DD {
    DD::from_f64(x)
}

fn q(x: f64) -> QD {
    QD::from_f64(x)
}

/// the series sum_k c^k / k! of exp(c t) to order n, in quad-double
fn exp_series(c: QD, n: usize) -> Vec<QD> {
    let mut e = vec![q(1.0)];
    for k in 1..=n {
        e.push(e[k - 1] * c / q(k as f64));
    }
    e
}

/// the binomial series of (1 + t)^a, sum_k binom(a, k) t^k, to order n, in quad-double
fn binom_series(a: QD, n: usize) -> Vec<QD> {
    let mut b = vec![q(1.0)];
    for k in 1..=n {
        b.push(b[k - 1] * (a - q((k - 1) as f64)) / q(k as f64));
    }
    b
}

fn to_dd(v: &[QD]) -> Vec<DD> {
    v.iter().map(|x| x.to_dd()).collect()
}

/// the largest error of got against want, relative where want is nonzero and absolute where it is zero; NaN if any
/// coefficient's is
fn err(got: &[DD], want: &[QD]) -> f64 {
    assert_eq!(got.len(), want.len());
    got.iter()
        .zip(want)
        .map(|(&g, &w)| {
            let e = (QD::from_dd(g) - w).to_f64().abs();
            if w.x[0] == 0.0 {
                e
            } else {
                e / w.x[0].abs()
            }
        })
        .fold(
            0.0,
            |m: f64, e| if e.is_nan() || m.is_nan() { f64::NAN } else { m.max(e) },
        )
}

/// got with coefficient k moved by rel times want's (by rel where want's is zero): a result off by rel as `err`
/// measures it
fn moved(got: &[DD], want: &[QD], k: usize, rel: f64) -> Vec<DD> {
    let mut g = got.to_vec();
    let w = want[k].x[0].abs();
    g[k] = g[k] + d(if w == 0.0 { rel } else { rel * w });
    g
}

/// check err(got, want) <= tol, and that the same result with one coefficient off by 100 tol (1e-30 where tol is 0)
/// fails it
fn check(name: &str, got: &[DD], want: &[QD], tol: f64) {
    let e = err(got, want);
    assert!(e <= tol, "{name}: error {e:e} above {tol:e}");
    let (k, off) = (got.len() / 2, (100.0 * tol).max(1e-30));
    let wrong = err(&moved(got, want, k, off), want);
    assert!(
        wrong > tol,
        "{name}: the control off by {off:e} at order {k} went unseen ({wrong:e})"
    );
}

/// check each coefficient's error against its own bound, and that one off by 100 times its bound fails it
fn check_each(name: &str, got: &[DD], want: &[QD], tol: &[f64]) {
    for k in 0..got.len() {
        let e = err(&got[k..=k], &want[k..=k]);
        assert!(e <= tol[k], "{name}: error {e:e} at order {k} above {:e}", tol[k]);
    }
    let k = got.len() / 2;
    let wrong = err(&moved(&got[k..=k], &want[k..=k], 0, 100.0 * tol[k]), &want[k..=k]);
    assert!(
        wrong > tol[k],
        "{name}: the control at order {k} went unseen ({wrong:e})"
    );
}

/// Planted series in double-double to order 20, each to the stated bound, relative per coefficient (absolute where the
/// coefficient is zero). A recurrence rounds 3 or 4 times per order at u^2 = 1.2e-32, about 1e-30 by order 20:
/// - `mul`: exp(t) exp(t) = exp(2 t), 1e-29;
/// - `div`: exp(t) / (1 - t), the partial sums of 1/j!, 1e-29; 1 / (1 - t)^2 = sum (k + 1) t^k, exact;
/// - `powr`: (4 + 4 t)^(1/2) = 2 (1 + t)^(1/2) and (1 + t)^(-3/2) from the binomial series, 1e-29;
///   (1 - t)^-2, exact; exp(t)^(-5/3) = exp(-5 t / 3), every coefficient of f nonzero, where the weights' signs
///   run against g's, so that order k cancels by kappa_k = sum_j |w_j f_j g_(k-j)| / (q k |g_k|) (1.5e4 at order 20),
///   and each error rounded there grows through the later orders: 4 k kappa_k u^2 at order k;
/// - `exp`: exp(ln(1 + t)) = 1 + t, 1e-29;
/// - `deriv` and `integ`: exp's series' derivative and the antiderivative of that, 1e-31;
/// - `compose`: 1 / (1 - u) at u = t / (1 + t), which is 1 + t, exact (every coefficient an integer);
/// - `invert`: the inverse of x = u - u^2, u = sum_k C_(k-1) x^k with the Catalan numbers C, exact (every
///   coefficient an integer);
/// - `shift`: (1 + t)^10 about t = 1/2, (3/2 + t)^10, exact;
/// - `horner`: exp's series to order 30 at 1/2 against exp(1/2), 1e-30;
/// - `lin`, `add`, `sub` and `scale` on exact values, exact.
///
/// Controls: each result with one coefficient off by 100 times its bound fails it.
#[test]
fn planted_series_in_double_double() {
    let e1 = exp_series(q(1.0), N);
    let ed = to_dd(&e1);
    check("mul", &mul(&ed, &ed, N), &exp_series(q(2.0), N), 1e-29);

    let mut partial = vec![q(1.0)];
    for k in 1..=N {
        partial.push(partial[k - 1] + e1[k]);
    }
    check("div", &div(&ed, &lin(d(1.0), d(-1.0), N), N), &partial, 1e-29);
    let mut one_minus_sq = vec![d(0.0); N + 1];
    (one_minus_sq[0], one_minus_sq[1], one_minus_sq[2]) = (d(1.0), d(-2.0), d(1.0));
    let mut one = vec![d(0.0); N + 1];
    one[0] = d(1.0);
    let ks: Vec<QD> = (0..=N).map(|k| q((k + 1) as f64)).collect();
    check("div exact", &div(&one, &one_minus_sq, N), &ks, 0.0);

    let half = q(1.0) / q(2.0);
    let root: Vec<QD> = binom_series(half, N).iter().map(|&b| b * q(2.0)).collect();
    check(
        "powr 1/2",
        &powr(&lin(d(4.0), d(4.0), N), 1, 2, d(2.0), N),
        &root,
        1e-29,
    );
    check(
        "powr -3/2",
        &powr(&lin(d(1.0), d(1.0), N), -3, 2, d(1.0), N),
        &binom_series(q(-3.0) / q(2.0), N),
        1e-29,
    );
    let g53 = exp_series(q(-5.0) / q(3.0), N);
    let bounds: Vec<f64> = (0..=N)
        .map(|k| {
            let terms: f64 = (1..=k)
                .map(|j| ((-5.0 * j as f64 - 3.0 * (k - j) as f64) * e1[j].to_f64() * g53[k - j].to_f64()).abs())
                .sum();
            let kappa = if k == 0 {
                1.0
            } else {
                terms / (3.0 * k as f64) / g53[k].to_f64().abs()
            };
            4.0 * k.max(1) as f64 * kappa * U2
        })
        .collect();
    check_each("powr -5/3", &powr(&ed, -5, 3, d(1.0), N), &g53, &bounds);
    check("powr -2", &powr(&lin(d(1.0), d(-1.0), N), -2, 1, d(1.0), N), &ks, 0.0);

    let ln1p: Vec<DD> = (0..=N)
        .map(|k| {
            if k == 0 {
                d(0.0)
            } else {
                (q(if k % 2 == 1 { 1.0 } else { -1.0 }) / q(k as f64)).to_dd()
            }
        })
        .collect();
    let mut one_plus_t = vec![q(0.0); N + 1];
    (one_plus_t[0], one_plus_t[1]) = (q(1.0), q(1.0));
    check("exp", &exp(&ln1p, N), &one_plus_t, 1e-29);

    check("deriv", &deriv(&ed, N - 1), &e1[..N], 1e-31);
    let mut e_less_1 = e1.clone();
    e_less_1[0] = q(0.0);
    check("integ", &integ(&deriv(&ed, N - 1), N), &e_less_1, 1e-31);

    let geometric = vec![d(1.0); N + 1];
    let u = div(&lin(d(0.0), d(1.0), N), &lin(d(1.0), d(1.0), N), N);
    check("compose", &compose(&geometric, &u, N), &one_plus_t, 0.0);

    let mut catalan = vec![q(0.0), q(1.0)];
    for k in 2..=N {
        // C_(k-1) = C_(k-2) 2 (2 k - 3) / k
        catalan.push(catalan[k - 1] * q(2.0 * (2 * k - 3) as f64) / q(k as f64));
    }
    let mut u_less_u2 = lin(d(0.0), d(1.0), N);
    u_less_u2[2] = d(-1.0);
    check("invert", &invert(&u_less_u2, N), &catalan, 0.0);

    let p10: Vec<DD> = binom_series(q(10.0), 10).iter().map(|b| b.to_dd()).collect();
    // binom(10, k) 3^(10 - k) / 2^(10 - k), each exact in f64
    let want: Vec<QD> = (0..=10)
        .map(|k| q(p10[k].hi * 3f64.powi(10 - k as i32) / 2f64.powi(10 - k as i32)))
        .collect();
    check("shift", &shift(&p10, d(0.5), 10), &want, 0.0);

    let e30 = to_dd(&exp_series(q(1.0), 30));
    check("horner", &[horner(&e30, d(0.5))], &[half.exp()], 1e-30);

    let a = [d(1.0), d(2.0), d(3.0)];
    let b = [d(0.5), d(-1.0), d(4.0)];
    let qs = |v: [f64; 3]| v.map(q).to_vec();
    check("lin", &lin(d(3.0), d(-2.0), 2), &qs([3.0, -2.0, 0.0]), 0.0);
    check("add", &add(&a, &b), &qs([1.5, 1.0, 7.0]), 0.0);
    check("sub", &sub(&a, &b), &qs([0.5, 3.0, -1.0]), 0.0);
    check("scale", &scale(&a, d(-0.25)), &qs([-0.25, -0.5, -0.75]), 0.0);
}

/// On a field of 8 lanes (`Fl<DV, 1>`), lane j of every operation's result is bit for bit the double-double result
/// from lane j's inputs, here exp(c_j t) and 1 + c_j t for 8 values c_j.
/// Control: the field result against the scalar one from c_0 shifted by an ulp differs on lane 0.
#[test]
fn lanes_are_the_scalars_bit_for_bit() {
    let cs: Vec<DD> = (0..8).map(|j| d(0.3 + 0.17 * j as f64)).collect();
    let e = |c: DD| to_dd(&exp_series(QD::from_dd(c), N));
    let f = |c: DD| lin(d(1.0), c, N);
    let field = |v: &dyn Fn(usize) -> Vec<DD>| -> Vec<Fl<DV, 1>> {
        let lanes: Vec<Vec<DD>> = (0..8).map(v).collect();
        (0..=N)
            .map(|k| {
                let (hi, lo) = split(&lanes.iter().map(|l| l[k]).collect::<Vec<_>>());
                Fl::load(&hi, &lo)
            })
            .collect()
    };
    let (fe, ff) = (field(&|j| e(cs[j])), field(&|j| f(cs[j])));
    let ops = |a: &[Fl<DV, 1>], b: &[Fl<DV, 1>]| {
        let g0 = Fl::<DV, 1>::splat(d(1.0));
        [
            mul(a, b, N),
            div(a, b, N),
            powr(a, -5, 3, g0, N),
            exp(&sub(b, &lin(g0, Fl::splat(d(0.0)), N)), N),
        ]
    };
    let ops_dd = |a: &[DD], b: &[DD]| {
        [
            mul(a, b, N),
            div(a, b, N),
            powr(a, -5, 3, d(1.0), N),
            exp(&sub(b, &lin(d(1.0), d(0.0), N)), N),
        ]
    };
    let got = ops(&fe, &ff);
    let bits = |x: DD| (x.hi.to_bits(), x.lo.to_bits());
    for j in 0..8 {
        let want = ops_dd(&e(cs[j]), &f(cs[j]));
        for (o, (g, w)) in got.iter().zip(&want).enumerate() {
            for k in 0..=N {
                assert_eq!(bits(g[k].get(j)), bits(w[k]), "op {o}, lane {j}, order {k}");
            }
        }
    }
    // control
    let c0 = DD::new(cs[0].hi.next_up(), cs[0].lo);
    let want0 = ops_dd(&e(c0), &f(c0));
    assert!((0..=N).any(|k| bits(got[0][k].get(0)) != bits(want0[0][k])));
}

/// Complex double-doubles (`Cx<Double>` as a `SeriesNum`): exp(i t) = sum (i t)^k / k! to 1e-29 relative per part
/// (absolute where the part is zero), each order's division by m through `Cx`'s scaled reciprocal; 1 / (1 - i t) = sum (i t)^k and (1 + i t)^2 = 1 + 2 i t - t^2, exact. The sizes:
/// |3 + 4 i| = 5, and NaN where a part is NaN.
/// Controls: exp's result with one coefficient's imaginary part off by 1e-27 fails, and a NaN imaginary part is not
/// read as a size.
#[test]
fn complex_series() {
    type C = Cx<Double>;
    let parts =
        |v: &[C]| -> (Vec<DD>, Vec<DD>) { (v.iter().map(|z| z.re).collect(), v.iter().map(|z| z.im).collect()) };
    // i^k / k!: real at even k, imaginary at odd, the signs + + - - by k mod 4
    let ik = |k: usize, mag: QD| -> (QD, QD) {
        let s = if k % 4 < 2 { mag } else { q(0.0) - mag };
        if k.is_multiple_of(2) {
            (s, q(0.0))
        } else {
            (q(0.0), s)
        }
    };
    let e1 = exp_series(q(1.0), N);
    let (want_re, want_im): (Vec<QD>, Vec<QD>) = (0..=N).map(|k| ik(k, e1[k])).unzip();
    let it = lin(C::from_f64(0.0, 0.0), C::from_f64(0.0, 1.0), N);
    let (re, im) = parts(&exp(&it, N));
    check("complex exp re", &re, &want_re, 1e-29);
    check("complex exp im", &im, &want_im, 1e-29);

    let mut one = vec![C::from_f64(0.0, 0.0); N + 1];
    one[0] = C::from_f64(1.0, 0.0);
    let (re, im) = parts(&div(&one, &lin(C::from_f64(1.0, 0.0), C::from_f64(0.0, -1.0), N), N));
    let (want_re, want_im): (Vec<QD>, Vec<QD>) = (0..=N).map(|k| ik(k, q(1.0))).unzip();
    check("complex div re", &re, &want_re, 0.0);
    check("complex div im", &im, &want_im, 0.0);

    let (re, im) = parts(&powr(
        &lin(C::from_f64(1.0, 0.0), C::from_f64(0.0, 1.0), 3),
        2,
        1,
        C::from_f64(1.0, 0.0),
        3,
    ));
    check("complex powr re", &re, &[q(1.0), q(0.0), q(-1.0), q(0.0)], 0.0);
    check("complex powr im", &im, &[q(0.0), q(2.0), q(0.0), q(0.0)], 0.0);

    let z = C::from_f64(3.0, 4.0);
    assert_eq!((z.pivot_size(), z.scale_size()), (5.0, 5.0));
    let nan = C::from_f64(f64::INFINITY, f64::NAN);
    assert!(nan.pivot_size().is_nan() && nan.scale_size().is_nan());
    // control: the size taken from the real part alone misses the NaN
    assert!(!nan.re.hi.abs().is_nan());
}
