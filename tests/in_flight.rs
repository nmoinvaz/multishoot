//! The limit on a block's evaluations under way at a time (`Shooting::in_flight`), over every method that forms
//! columns on threads: the dense Jacobians, the sub-Jacobian, the mode matrices and the staircase factors.
mod common;

use common::{in_pool, perturbed, Planted};
use multishoot::lane::Lane;
use multishoot::multidouble::native::{Fu, Qun};
use multishoot::{BlockLanes, Double, Equations, Fl, Quad, Rate, Shooting, State, Work, DD};
use multisolver::prec::{parts, widen};
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::time::{Duration, Instant};

/// How many evaluations of one endpoint map run at once. Each waits up to 2 s for `want` to have met, then stays
/// 5 ms more, so that one too many has the time to show.
struct Gauge {
    now: AtomicUsize,
    peak: AtomicUsize,
    want: usize,
}

impl Gauge {
    fn new(want: usize) -> Self {
        Gauge {
            now: AtomicUsize::new(0),
            peak: AtomicUsize::new(0),
            want,
        }
    }

    fn during<R>(&self, f: impl FnOnce() -> R) -> R {
        let n = self.now.fetch_add(1, SeqCst) + 1;
        self.peak.fetch_max(n, SeqCst);
        let t = Instant::now();
        while self.peak.load(SeqCst) < self.want && t.elapsed() < Duration::from_secs(2) {
            std::thread::sleep(Duration::from_millis(1));
        }
        std::thread::sleep(Duration::from_millis(5));
        let r = f();
        self.now.fetch_sub(1, SeqCst);
        r
    }
}

/// `Planted` with a gauge on each endpoint map
struct Gauged {
    eq: Planted<1>,
    left: Gauge,
    right: Gauge,
}

impl Equations<1> for Gauged {
    const NF: usize = 2;
    const NL: usize = 1;
    const NR: usize = 1;
    const NG: usize = 1;
    type Prep = ();

    fn taylor_coeffs<T: Lane>(&self, x0: f64, g: &[T], w: &mut Work<T, 1>) {
        self.eq.taylor_coeffs(x0, g, w)
    }
    fn left_state<T: Lane>(&self, x: f64, data: &[Fl<T, 1>], g: &[T], prep: &()) -> State<T, 1> {
        self.left.during(|| self.eq.left_state(x, data, g, prep))
    }
    fn right_state<T: Lane>(&self, x: f64, data: &[Fl<T, 1>], g: &[T], prep: &()) -> State<T, 1> {
        self.right.during(|| self.eq.right_state(x, data, g, prep))
    }
}

/// The planted problem, its state perturbed by 1e-3 in quad-double parts, with the limits on the left and the right
/// end's blocks and the evaluations each gauge waits for
fn gauged(limits: [usize; 2], want: [usize; 2]) -> (Shooting<Gauged, 1>, Vec<Vec<f64>>) {
    let (p, z) = Planted::<1>::shooting(&[0.0, 0.5, 1.0], 20, 1e-20);
    let eq = Gauged {
        eq: p.eq,
        left: Gauge::new(want[0]),
        right: Gauge::new(want[1]),
    };
    let mut sh = Shooting::new(eq, p.nodes, p.kt);
    sh.segs = p.segs;
    sh.extra = p.extra;
    let k = sh.k();
    sh.in_flight = vec![0; k + 1];
    sh.in_flight[0] = limits[0];
    sh.in_flight[k] = limits[1];
    (sh, widen(&perturbed(&z, 1e-3), 4))
}

type Form = fn(&Shooting<Gauged, 1>, &[Vec<f64>], bool) -> Vec<f64>;

/// every method that forms columns on threads, its result as one vector
fn forms() -> Vec<(&'static str, Form)> {
    fn rate() -> DD {
        DD::from_f64(0.37)
    }
    /// the staircase factors read through a solve
    fn solved(lu: multishoot::multidouble::linalg::StaircaseLu, n: usize) -> Vec<f64> {
        let mut b: Vec<DD> = (0..n).map(|i| DD::from_f64(common::wave(i))).collect();
        lu.solve(&mut b);
        b.iter().flat_map(|v| [v.hi, v.lo]).collect()
    }
    vec![
        ("jacobian::<Double>", |s, z, par| {
            s.jacobian::<Double>(&parts(&z[..2]), par).unwrap().0.concat()
        }),
        ("jacobian::<Quad>", |s, z, par| {
            s.jacobian::<Quad>(&parts(z), par).unwrap().0.concat()
        }),
        ("jacobian_sub", |s, z, par| {
            let all: Vec<usize> = (0..s.len()).collect();
            s.jacobian_sub::<Double>(&parts(&z[..2]), &all, &all, par)
                .unwrap()
                .concat()
        }),
        ("jacobian_f64", |s, z, par| {
            s.jacobian_f64::<Fu>(&parts(&z[..2]), par).unwrap().0
        }),
        ("jacobian_f64_by", |s, z, par| {
            let j = s.jacobian_f64_by::<Fu>(&parts(&z[..2]), par, |_| BlockLanes::Double);
            j.unwrap().0
        }),
        ("mode_matrix", |s, z, par| {
            let m = s.mode_matrix(&parts(&z[..2]), Rate::new(rate(), DD::ONE), par).unwrap();
            [m.re.concat(), m.im.concat()].concat()
        }),
        ("mode_matrix_real", |s, z, par| {
            s.mode_matrix_real::<Double>(&parts(&z[..2]), rate(), par)
                .unwrap()
                .0
                .concat()
        }),
        ("mode_matrix_c", |s, z, par| {
            let m = s.mode_matrix_c::<Quad, Qun<2>>(&parts(z), Rate::new(rate(), DD::ONE), par);
            let (re, im, _) = m.unwrap();
            [re.concat(), im.concat()].concat()
        }),
        ("mode_staircase", |s, z, par| {
            solved(s.mode_staircase(&parts(&z[..2]), rate(), par).unwrap(), s.len())
        }),
    ]
}

/// (the most evaluations of the left and of the right end under way at once, the result) on four threads
fn peaks(form: Form, limits: [usize; 2], want: [usize; 2]) -> ([usize; 2], Vec<f64>) {
    let (sh, z) = gauged(limits, want);
    let out = in_pool(4, || form(&sh, &z, true));
    ([&sh.eq.left, &sh.eq.right].map(|g| g.peak.load(SeqCst)), out)
}

/// whether two results have the same bits
fn same(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(p, q)| p.to_bits() == q.to_bits())
}

/// a result with its first nonzero entry changed by an ulp, which `same` must refuse
fn ulp_off(a: &[f64]) -> Vec<f64> {
    let mut a = a.to_vec();
    let v = a.iter_mut().find(|v| **v != 0.0).expect("a result that is not zero");
    *v = f64::from_bits(v.to_bits() + 1);
    a
}

/// Pass, written before the first run: on four threads, with limits of 1 on the left end's block and 2 on the right
/// end's, each method runs exactly 1 and 2 of their evaluations at once at the most, and its result has the bits of
/// the one formed without threads. Controls: the same count without limits must exceed both, 2 or more on the left and
/// 3 or more on the right, with the same bits; and a result off by an ulp in one entry must fail the comparison.
#[test]
fn a_block_keeps_to_its_limit() {
    for (name, form) in forms() {
        let (sh, z) = gauged([0, 0], [0, 0]);
        let serial = form(&sh, &z, false);
        let (held, a) = peaks(form, [1, 2], [1, 2]);
        let (free, b) = peaks(form, [0, 0], [2, 3]);
        println!("{name}: at once (left, right) {held:?} with limits 1 and 2, {free:?} without");
        assert_eq!(held, [1, 2], "{name}: a block's evaluations at once are not its limit");
        assert!(
            free[0] >= 2 && free[1] >= 3,
            "{name}: control did not fire, {free:?} at once without limits"
        );
        assert!(
            same(&a, &serial) && same(&b, &serial),
            "{name}: the threads changed the result"
        );
        assert!(
            !same(&ulp_off(&a), &serial),
            "{name}: control, an entry off by an ulp passed"
        );
    }
}

/// Pass, written before the first run: a limit past the number of evaluations, a limit on every block, and a list
/// shorter than the blocks each give the serial Jacobian's bits. Control: with one entry changed by an ulp the same
/// comparison must fail.
#[test]
fn any_limits_keep_the_bits() {
    let (mut sh, z) = gauged([0, 0], [0, 0]);
    let z = parts(&z);
    let serial = sh.jacobian::<Quad>(&z, false).unwrap().0.concat();
    for limits in [vec![1000; sh.k() + 1], vec![1; sh.k() + 1], vec![3], vec![0, 1]] {
        sh.in_flight = limits;
        let j = in_pool(4, || sh.jacobian::<Quad>(&z, true)).unwrap().0.concat();
        assert!(same(&j, &serial), "limits {:?} changed the Jacobian", sh.in_flight);
        assert!(!same(&ulp_off(&j), &serial), "control: an entry off by an ulp passed");
    }
}
