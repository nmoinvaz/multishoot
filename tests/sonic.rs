//! The series about a sonic point (`sonic::sonic_series`) on the dimensionless isothermal wind, whose solutions
//! through the sonic point r = a are known in closed form, alone and as the left end of a layout whose sonic radius is
//! an unknown.
//!
//! The wind's velocity u (in units of the sound speed) solves r^2 (u^2 - 1) u' = 2 u (r - a): the coefficient of u'
//! vanishes at u = 1, and the solutions through (a, 1) are u^2 - ln u^2 = 4 ln(r / a) + 4 a / r - 3, that is u^2 =
//! -W(-(a / r)^4 e^(3 - 4 a / r)) with Lambert's W on its branches W_0 and W_-1. About s = r - a, order 1 of the
//! equation is 2 a^2 u_1^2 = 2: u_1 = 1 / a is the accelerating wind, u_1 = -1 / a the decelerating one.
use multishoot::lane::{BaseLane, Du, Lane, DV};
use multishoot::multidouble::qd::QD;
use multishoot::multisolver::newton::NewtonOpts;
use multishoot::{sonic_series, Equations, Fl, Plan, SeriesNum, Shooting, SonicOpts, SonicSystem, State, Work, DD};

/// coefficient k of a b
fn mul_k<S: SeriesNum>(a: &[S], b: &[S], k: usize) -> S {
    (1..=k).fold(a[0] * b[k], |s, j| s + a[j] * b[k - j])
}

/// The wind's equation about its sonic point, r = a + s: (a + s)^2 (u^2 - 1) u' - 2 (1 + eps) u s = 0, eps 0 but in
/// the controls
struct Wind<S> {
    a: S,
    eps: f64,
}

impl<S: SeriesNum> SonicSystem<S> for Wind<S> {
    fn n(&self) -> usize {
        1
    }
    fn singular(&self, _e: usize) -> bool {
        true
    }
    fn residual(&self, y: &[Vec<S>], m: usize) -> Vec<Vec<S>> {
        let u = &y[0];
        let zero = S::cst(DD::ZERO);
        let mut r2 = vec![zero; m + 1];
        r2[0] = self.a * self.a;
        if m >= 1 {
            r2[1] = self.a + self.a;
        }
        if m >= 2 {
            r2[2] = S::cst(DD::ONE);
        }
        let mut p: Vec<S> = (0..=m).map(|k| mul_k(u, u, k)).collect();
        p[0] = p[0] - S::cst(DD::ONE);
        let a: Vec<S> = (0..=m).map(|k| mul_k(&r2, &p, k)).collect();
        let du: Vec<S> = (0..=m)
            .map(|k| u[k + 1] * S::cst(DD::from_f64((k + 1) as f64)))
            .collect();
        let two = S::cst(DD::from_f64(2.0) * (DD::ONE + DD::from_f64(self.eps)));
        let f = (0..=m)
            .map(|k| {
                let src = if k >= 1 { two * u[k - 1] } else { zero };
                mul_k(&a, &du, k) - src
            })
            .collect();
        vec![f]
    }
}

/// the sum of the series at s
fn sum_dd(c: &[DD], s: DD) -> DD {
    c.iter().rev().fold(DD::ZERO, |acc, &x| acc * s + x)
}

/// u(r) on the wind through (a, 1) nearest `start`, in quad-double: Newton's method on u^2 - ln u^2 - 4 ln(r / a) -
/// 4 a / r + 3 = 0, the Lambert-W solution u^2 = -W(-(a / r)^4 e^(3 - 4 a / r)) on the branch of the start
fn exact(r: QD, a: QD, start: QD) -> QD {
    let one = QD::from_f64(1.0);
    let rhs = (r / a).ln().mul_f(4.0) + (a / r).mul_f(4.0) - QD::from_f64(3.0);
    let mut u = start;
    for _ in 0..12 {
        let g = u * u - (u * u).ln() - rhs;
        let dg = u.mul_f(2.0) - one.mul_f(2.0) / u;
        u = u - g / dg;
    }
    u
}

fn qd(x: DD) -> QD {
    QD::from_dd(x)
}

/// the series of the wind through (1, 1) to order 40 from the guess `y1` of u_1, in double-double, with `eps`
fn wind_series(y1: f64, eps: f64) -> Vec<DD> {
    let w = Wind { a: DD::ONE, eps };
    let o = SonicOpts { order: 40, newton: 8 };
    sonic_series(&w, &[DD::ONE], &[DD::from_f64(y1)], &o).unwrap().remove(0)
}

/// the largest |sum - closed form| of a series of the wind through (1, 1) at s = -0.05 and s = +0.05
fn sum_error(c: &[DD]) -> f64 {
    [-0.05, 0.05]
        .iter()
        .map(|&s| {
            let v = sum_dd(c, DD::from_f64(s));
            let r = QD::from_f64(1.0) + QD::from_f64(s);
            (qd(v) - exact(r, QD::from_f64(1.0), qd(v))).to_f64().abs()
        })
        .fold(0.0, f64::max)
}

/// Pass, written before the first run: in double-double to order 40, from the guesses u_1 = 0.9 and -0.9, the series
/// of the wind through (1, 1) has u_1 within 1e-30 of 1 and of -1, and its sums at s = -0.05 and +0.05 lie within
/// 1e-28 of the closed form on both branches. The control: with the equation's source scaled by 1 + 1e-20 the sums of
/// the accelerating branch miss the closed form by more than 1e-28.
#[test]
fn wind_series_meets_the_closed_form() {
    for (guess, u1) in [(0.9, 1.0), (-0.9, -1.0)] {
        let c = wind_series(guess, 0.0);
        let (e1, es) = ((c[1] - DD::from_f64(u1)).hi.abs(), sum_error(&c));
        println!(
            "guess {guess}: u_1 off by {e1:.2e}, sums off by {es:.2e}, u_40 {:.3e}",
            c[40].hi
        );
        assert!(e1 <= 1e-30 && es <= 1e-28, "guess {guess}");
    }
    let bad = sum_error(&wind_series(0.9, 1e-20));
    println!("control, source off by 1e-20: sums off by {bad:.2e}");
    assert!(bad > 1e-28, "control did not fire");
}

/// Pass, written before the first run: on dual lanes with the sonic radius a = 1 + j / 64 on lane j and tangent 1
/// in a, the series' u_1 = 1 / a carries the tangent -1 / a^2 to 1e-30, and u_2's value and tangent match those of the
/// double-double series at a and a central difference of step 2^-20 in a to 1e-9. The control: the tangent of u_1
/// against +1 / a^2 fails.
#[test]
fn series_carries_the_tangent_of_its_point() {
    let av: Vec<DD> = (0..8).map(|j| DD::from_f64(1.0 + j as f64 / 64.0)).collect();
    let (h, l) = multishoot::multidouble::dd::split(&av);
    let a = Fl::<Du, 1>([Du::from_vt(DV::load(&h, &l), DV::splat(DD::ONE))]);
    let w = Wind { a, eps: 0.0 };
    let o = SonicOpts { order: 6, newton: 8 };
    let y1 = Fl::<Du, 1>::splat(DD::from_f64(0.9));
    let c = sonic_series(&w, &[Fl::splat(DD::ONE)], &[y1], &o).unwrap().remove(0);
    let at = |s: &Fl<Du, 1>, j: usize, tan: bool| {
        let v = if tan { s.0[0].tan() } else { s.0[0].val() };
        v.lane(j)
    };
    let (mut e1, mut e2, mut wrong) = (0.0f64, 0.0f64, f64::INFINITY);
    for (j, &aj) in av.iter().enumerate() {
        let want = -(DD::ONE / (aj * aj));
        e1 = e1.max((at(&c[1], j, true) - want).hi.abs());
        wrong = wrong.min((at(&c[1], j, true) + want).hi.abs());
        let dd = |a: DD| {
            let w = Wind { a, eps: 0.0 };
            sonic_series(&w, &[DD::ONE], &[DD::from_f64(0.9)], &o)
                .unwrap()
                .remove(0)[2]
        };
        let d = DD::from_f64(2f64.powi(-20));
        let fd = (dd(aj + d) - dd(aj - d)) / d.mul_f(2.0);
        e2 = e2
            .max((at(&c[2], j, false) - dd(aj)).hi.abs())
            .max((at(&c[2], j, true) - fd).hi.abs());
    }
    println!("u_1's tangent off by {e1:.2e}, u_2 against the difference {e2:.2e}, wrong sign {wrong:.2e}");
    assert!(e1 <= 1e-30 && e2 <= 1e-9);
    assert!(wrong > 1e-30, "control did not fire");
}

/// the true sonic radius of lane j
fn a_true(j: usize) -> f64 {
    1.0 + 0.002 * j as f64
}

const NODES: [f64; 3] = [1.05, 1.4, 2.0];

/// The wind on [1.05, 2] as a layout: fields u and a (a' = 0), the sonic radius a of each lane the left datum, its
/// series about r = a summed at the first node, and u at r = 2 fixed to the closed form of the lane's true radius;
/// the right datum is a again. With `eps` the series' source is scaled by 1 + eps, the Taylor steps' kept exact.
struct Layout {
    u_right: Vec<DD>,
    eps: f64,
}

impl Equations<1> for Layout {
    const NF: usize = 2;
    const NL: usize = 1;
    const NR: usize = 1;
    const NAUX: usize = 3;
    const POINTWISE: bool = true;
    type Prep = ();

    /// u' = q = n / d with p = u^2 - 1, d = r^2 p, n = 2 u (r - a), r = x0 + h; a' = 0
    fn taylor_coeffs<T: Lane>(&self, x0: f64, _g: &[T], w: &mut Work<T, 1>) {
        let x = DD::from_f64(x0);
        let a = w.c[1][0];
        let xa = Fl::splat(x) - a;
        for k in 0..w.kt {
            w.c[1][k + 1] = Fl::zero();
            let mut p = (1..=k).fold(w.c[0][0] * w.c[0][k], |s, i| s + w.c[0][i] * w.c[0][k - i]);
            if k == 0 {
                p = p - Fl::splat(DD::ONE);
            }
            w.aux[0][k] = p;
            let mut d = p.muls(x * x);
            if k >= 1 {
                d = d + w.aux[0][k - 1].muls(x.mul_f(2.0));
            }
            if k >= 2 {
                d = d + w.aux[0][k - 2];
            }
            w.aux[1][k] = d;
            let mut n = xa * w.c[0][k];
            if k >= 1 {
                n = n + w.c[0][k - 1];
            }
            let q = (1..=k).fold(n.mulf(2.0), |s, i| s - w.aux[1][i] * w.aux[2][k - i]);
            w.aux[2][k] = q / w.aux[1][0];
            w.c[0][k + 1] = w.aux[2][k].muls(DD::ONE / DD::from_f64((k + 1) as f64));
        }
    }

    fn left_state<T: Lane>(&self, x: f64, data: &[Fl<T, 1>], _g: &[T], _prep: &()) -> State<T, 1> {
        let a = data[0];
        let w = Wind { a, eps: self.eps };
        let o = SonicOpts { order: 40, newton: 8 };
        let c = sonic_series(&w, &[Fl::splat(DD::ONE)], &[Fl::splat(DD::from_f64(0.9))], &o)
            .unwrap()
            .remove(0);
        let s = Fl::splat(DD::from_f64(x)) - a;
        let u = c.iter().rev().fold(Fl::zero(), |acc, &v| acc * s + v);
        vec![u, a]
    }

    fn right_state<T: Lane>(&self, _x: f64, data: &[Fl<T, 1>], _g: &[T], _prep: &()) -> State<T, 1> {
        let (h, l) = multishoot::multidouble::dd::split(&self.u_right);
        vec![Fl::cst(&Fl([DV::load(&h, &l)])), data[0]]
    }
}

/// the closed form of lane j at r, from a start on the supersonic piece
fn u_true(r: f64, j: usize) -> DD {
    exact(QD::from_f64(r), QD::from_f64(a_true(j)), QD::from_f64(1.5)).to_dd()
}

/// The layout solved from a start 1e-3 off in every unknown: the largest |a - a_true| and |u - u_true| over the lanes
/// and nodes, max |F| at the end and the Newton steps
fn solve_layout(eps: f64) -> (f64, f64, f64, usize) {
    let eq = Layout {
        u_right: (0..8).map(|j| u_true(2.0, j)).collect(),
        eps,
    };
    let mut sh = Shooting::new(eq, NODES.to_vec(), 24);
    let n = sh.len();
    let mut z = vec![vec![0.0; n], vec![0.0; n]];
    for j in 0..8 {
        let a0 = a_true(j) + 1e-3;
        z[0][j] = a0;
        z[0][sh.off_right() + j] = a0;
        for (i, &x) in NODES.iter().enumerate() {
            z[0][sh.off_node(i) + j] = u_true(x, j).hi * (1.0 + 1e-3);
            z[0][sh.off_node(i) + 8 + j] = a0;
        }
    }
    let plan = Plan {
        kt: 24,
        tol: 1e-32,
        hmax: 0.1,
    };
    sh.plan_segments(&z[0].clone(), &z[1].clone(), &plan);
    let opts = NewtonOpts {
        tol: 1e-28,
        max_iter: 12,
        par: false,
        ..Default::default()
    };
    let rep = sh.newton::<multishoot::Double>(&mut z, &opts).unwrap();
    let (mut ea, mut eu) = (0.0f64, 0.0f64);
    for j in 0..8 {
        ea = ea.max((DD::new(z[0][j], z[1][j]) - DD::from_f64(a_true(j))).hi.abs());
        for (i, &x) in NODES.iter().enumerate() {
            let o = sh.off_node(i) + j;
            eu = eu.max((DD::new(z[0][o], z[1][o]) - u_true(x, j)).hi.abs());
        }
    }
    let f = rep.fnorm.last().copied().unwrap_or(f64::NAN);
    (ea, eu, if rep.converged { f } else { f64::NAN }, rep.fnorm.len() - 1)
}

/// Pass, written before the first run: the layout whose left end is the series about the unknown sonic radius a of
/// each lane (true a = 1 + 0.002 j) converges from a start 1e-3 off to max |F| <= 1e-28 within 8 Newton steps, with
/// every lane's a within 1e-26 of the true one and u at every node within 1e-26 of the closed form. The control: with
/// the series' source scaled by 1 + 1e-20 (the Taylor steps kept exact), a or u misses by more than 1e-26.
#[test]
fn layout_finds_the_sonic_radius() {
    let (ea, eu, f, steps) = solve_layout(0.0);
    println!("|a - a*| {ea:.2e}, |u - u*| {eu:.2e}, max |F| {f:.2e}, {steps} steps");
    assert!(f <= 1e-28 && steps <= 8, "not converged: {f:e} after {steps} steps");
    assert!(ea <= 1e-26 && eu <= 1e-26);
    let (ea, eu, _, _) = solve_layout(1e-20);
    println!("control, series' source off by 1e-20: |a - a*| {ea:.2e}, |u - u*| {eu:.2e}");
    assert!(ea > 1e-26 || eu > 1e-26, "control did not fire");
}

/// The wind through (1, 1) with a second unknown v = u^2, whose regular equation v' - 2 u u' = 0 comes first, so that
/// a level's system couples a regular and a singular row
struct WindSquared;

impl SonicSystem<DD> for WindSquared {
    fn n(&self) -> usize {
        2
    }
    fn singular(&self, e: usize) -> bool {
        e == 1
    }
    fn residual(&self, y: &[Vec<DD>], m: usize) -> Vec<Vec<DD>> {
        let (v, u) = (&y[0], &y[1]);
        let du: Vec<DD> = (0..=m).map(|k| u[k + 1].mul_f((k + 1) as f64)).collect();
        let dv: Vec<DD> = (0..=m).map(|k| v[k + 1].mul_f((k + 1) as f64)).collect();
        let first = (0..=m).map(|k| dv[k] - mul_k(u, &du, k).mul_f(2.0)).collect();
        let wind = Wind { a: DD::ONE, eps: 0.0 }
            .residual(std::slice::from_ref(u), m)
            .remove(0);
        vec![first, wind]
    }
}

/// s y' - lambda y - 1 / (1 - s) = 0 about s = 0, y(0) = -1 / lambda: singular, linear, its order k (k - lambda) y_k =
/// 1, resonant where lambda is a whole number
struct Resonant {
    lambda: f64,
}

impl SonicSystem<DD> for Resonant {
    fn n(&self) -> usize {
        1
    }
    fn singular(&self, _e: usize) -> bool {
        true
    }
    fn residual(&self, y: &[Vec<DD>], m: usize) -> Vec<Vec<DD>> {
        let l = DD::from_f64(self.lambda);
        vec![(0..=m)
            .map(|k| y[0][k].mul_f(k as f64) - l * y[0][k] - DD::ONE)
            .collect()]
    }
}

/// Pass, written before the first run: the system of the wind and v = u^2 (two unknowns, the singular row second)
/// gives u's series of `wind_series` to 1e-30 in every order and v's coefficients within 1e-28 of those of u^2, to
/// order 30; the linear model s y' = lambda y + 1 / (1 - s) at lambda = 3.5 gives y_k = 1 / (k - 3.5) to 1e-30, and at
/// lambda = 3 an error naming level 3, its resonance. The control: v's coefficients against those of u^2 shifted by
/// one order fail.
#[test]
fn two_rows_and_a_resonance() {
    let o = SonicOpts { order: 30, newton: 8 };
    let y = sonic_series(
        &WindSquared,
        &[DD::ONE, DD::ONE],
        &[DD::from_f64(1.8), DD::from_f64(0.9)],
        &o,
    )
    .unwrap();
    let c = wind_series(0.9, 0.0);
    let eu = (0..=30).map(|k| (y[1][k] - c[k]).hi.abs()).fold(0.0, f64::max);
    let ev = (0..=30)
        .map(|k| (y[0][k] - mul_k(&y[1], &y[1], k)).hi.abs())
        .fold(0.0, f64::max);
    let shifted = (1..=30)
        .map(|k| (y[0][k] - mul_k(&y[1], &y[1], k - 1)).hi.abs())
        .fold(0.0, f64::max);
    println!("two rows: u off by {eu:.2e}, v against u^2 {ev:.2e}, shifted {shifted:.2e}");
    assert!(eu <= 1e-30 && ev <= 1e-28);
    assert!(shifted > 1e-28, "control did not fire");

    let o = SonicOpts { order: 10, newton: 2 };
    let l = 3.5;
    let y = sonic_series(&Resonant { lambda: l }, &[DD::from_f64(-1.0 / l)], &[DD::ZERO], &o).unwrap();
    let e = (1..=10)
        .map(|k| (y[0][k] - DD::ONE / DD::from_f64(k as f64 - l)).hi.abs())
        .fold(0.0, f64::max);
    println!("lambda 3.5: y_k off by {e:.2e}");
    assert!(e <= 1e-30);
    let r = sonic_series(&Resonant { lambda: 3.0 }, &[DD::from_f64(-1.0 / 3.0)], &[DD::ZERO], &o);
    println!("lambda 3: {r:?}");
    assert!(r.is_err_and(|e| e.contains("level 3")));
}
