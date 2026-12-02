//! The fallible planner (`taylor::try_plan_path`, `Shooting::try_plan_segments`) on the model `Branch`, y' = 1 / (1 -
//! y), whose solution from y(x0) = y0 < 1 is y = 1 - sqrt((1 - y0)^2 - 2 (x - x0)): a square-root branch point at
//! x0 + (1 - y0)^2 / 2, where y' is infinite, which no Taylor path can pass.
mod common;

use multishoot::lane::{Lane, DV};
use multishoot::taylor::{step_cost, try_plan_path, Plan};
use multishoot::{Equations, Fl, PathFailure, SegmentError, Shooting, State, Work, DD};

/// y' = 1 / (1 - y) on one field, pointwise, with the auxiliary series q = 1 / (1 - y)
struct Branch;

impl Equations<1> for Branch {
    const NF: usize = 1;
    const NL: usize = 1;
    const NR: usize = 0;
    const NAUX: usize = 1;
    const POINTWISE: bool = true;
    type Prep = ();

    /// q_k = (delta_k0 + sum_(0<j<=k) q_(k-j) y_j) / (1 - y_0), y_(k+1) = q_k / (k + 1)
    fn taylor_coeffs<T: Lane>(&self, _x0: f64, _g: &[T], w: &mut Work<T, 1>) {
        let d = Fl::splat(DD::ONE) - w.c[0][0];
        for k in 0..w.kt {
            let mut s = if k == 0 { Fl::splat(DD::ONE) } else { Fl::zero() };
            for j in 1..=k {
                s = s + w.aux[0][k - j] * w.c[0][j];
            }
            w.aux[0][k] = s / d;
            w.c[0][k + 1] = w.aux[0][k].muls(DD::ONE / DD::from_f64((k + 1) as f64));
        }
    }

    fn left_state<T: Lane>(&self, _x: f64, data: &[Fl<T, 1>], _g: &[T], _prep: &()) -> State<T, 1> {
        vec![data[0]]
    }

    fn right_state<T: Lane>(&self, _x: f64, _data: &[Fl<T, 1>], _g: &[T], _prep: &()) -> State<T, 1> {
        vec![Fl::splat(DD::ZERO)]
    }
}

/// the plan of every test: the repro's order, tolerance and largest step
const PLAN: Plan = Plan {
    kt: 20,
    tol: 1e-30,
    hmax: 0.1,
};

/// the branch point of the solution through (x0, y0), in double-double: x0 + (1 - y0)^2 / 2 (1 - y0 is exact)
fn branch_point(x0: f64, y0: f64) -> f64 {
    let d = DD::from_f64(1.0 - y0);
    (DD::from_f64(x0) + (d * d).mul_f(0.5)).hi
}

/// whether a path stopped at x stopped at the branch point xp: before it and within `d` of it
fn within(x: f64, xp: f64, d: f64) -> bool {
    x < xp && xp - x <= d
}

/// `within` 1e-6, the bound at order 20
fn stops_at(x: f64, xp: f64) -> bool {
    within(x, xp, 1e-6)
}

/// the planned path of `Branch` from y(x0) = y0 to xb
fn path(x0: f64, y0: f64, xb: f64) -> Result<Vec<f64>, multishoot::PathError> {
    try_plan_path(&Branch, &[Fl::<DV, 1>::splat(DD::from_f64(y0))], x0, xb, &[], &PLAN)
}

/// Pass, written before the first run: from y(0) = 0.9 toward x = 1, whose solution has its branch point at x =
/// 0.005, `try_plan_path` returns an error, without unwinding, at an x before the branch point and within 1e-6 of it
/// (each step is shorter than the distance to it, the radius of convergence, so the path closes in on it until a
/// step fails).
#[test]
fn try_plan_path_stops_at_the_branch_point() {
    let xp = branch_point(0.0, 0.9);
    assert!((xp - 0.005).abs() < 1e-17, "branch point {xp}");
    let e = path(0.0, 0.9, 1.0).expect_err("the path passed the branch point");
    println!("{e} ({:?}), {:e} before the branch point", e.failure, xp - e.x);
    assert!(stops_at(e.x, xp), "{e}");
    assert!(matches!(
        e.failure,
        PathFailure::Coefficient { .. } | PathFailure::Step { .. } | PathFailure::Stall { .. }
    ));
}

/// The controls of `try_plan_path_stops_at_the_branch_point`. From y(0) = 0.95, whose branch point is at x =
/// 0.00125, the error's x must fail the check against x = 0.005 and pass it against 0.00125; from y(0) = 0, whose
/// branch point is at x = 0.5, the path to x = 0.25 must plan and end exactly there.
#[test]
fn try_plan_path_control_other_starts() {
    let e = path(0.0, 0.95, 1.0).expect_err("the path passed the branch point");
    assert!(!stops_at(e.x, branch_point(0.0, 0.9)), "control did not fire: {e}");
    assert!(stops_at(e.x, branch_point(0.0, 0.95)), "{e}");
    let xs = path(0.0, 0.0, 0.25).expect("a path short of the branch point");
    assert_eq!((xs[0], *xs.last().unwrap()), (0.0, 0.25));
}

/// The panicking form keeps its message: `plan_path` raises the error `try_plan_path` returns.
#[test]
#[should_panic(expected = "plan_path: ")]
fn plan_path_panics_at_the_branch_point() {
    multishoot::taylor::plan_path(&Branch, &[Fl::<DV, 1>::splat(DD::from_f64(0.9))], 0.0, 1.0, &[], &PLAN);
}

/// The layout of `Branch` on `nodes` with node states `ys` (the left data is node 0's state) and its z (hi, lo)
fn layout(nodes: &[f64], ys: &[f64]) -> (Shooting<Branch, 1>, [Vec<f64>; 2]) {
    let sh = Shooting::new(Branch, nodes.to_vec(), 4);
    let mut z = [vec![0.0; sh.len()], vec![0.0; sh.len()]];
    for (i, &y) in ys.iter().enumerate() {
        z[0][sh.off_node(i)..sh.off_node(i) + 8].fill(y);
    }
    z[0][..8].fill(ys[0]);
    (sh, z)
}

/// whether the layout is still `Shooting::new`'s: one segment per pair of nodes, one step each, the order it was
/// made with
fn unplanned(sh: &Shooting<Branch, 1>) -> bool {
    sh.kt == 4 && sh.segs.len() + 1 == sh.nodes.len() && sh.segs.iter().zip(sh.nodes.windows(2)).all(|(s, w)| s == w)
}

/// The control of `unplanned`: a fresh layout passes it, and the same layout with a segment dropped, with a second
/// step in a segment or at another order fails it.
#[test]
fn unplanned_control_changed_layouts() {
    let (sh, _) = layout(&[0.0, 0.25, 1.0], &[0.0; 3]);
    assert!(unplanned(&sh));
    let (mut dropped, _) = layout(&[0.0, 0.25, 1.0], &[0.0; 3]);
    dropped.segs.pop();
    let (mut stepped, _) = layout(&[0.0, 0.25, 1.0], &[0.0; 3]);
    stepped.segs[1] = vec![0.25, 0.5, 1.0];
    let (mut ordered, _) = layout(&[0.0, 0.25, 1.0], &[0.0; 3]);
    ordered.kt = 20;
    assert!(!unplanned(&dropped) && !unplanned(&stepped) && !unplanned(&ordered));
}

/// Pass, written before the first run: on the repro's layout, nodes 0 and 1 with y(0) = 0.9, `try_plan_segments`
/// returns segment 1 at order 20 with an x before the branch point at 0.005 and within 1e-6 of it, without
/// unwinding, and leaves `segs` and `kt` as `Shooting::new` made them. On nodes 0, 0.25, 0.6 and 1 with states 0,
/// 0.9 and 0.9, segment 1 plans (its branch point is at 0.5, past its end) while segments 2 and 3 meet their branch
/// points at 0.255 and 0.605: the error is segment 2's, the lowest, the same on 1 and 4 threads.
#[test]
fn try_plan_segments_reports_the_segment() {
    let (mut sh, z) = layout(&[0.0, 1.0], &[0.9, 0.9]);
    let e = sh
        .try_plan_segments(&z[0], &z[1], &PLAN)
        .expect_err("segment 1 passed its branch point");
    println!("{e}");
    assert_eq!((e.segment, e.kt), (1, 20));
    assert!(stops_at(e.path.x, branch_point(0.0, 0.9)), "{e}");
    assert!(unplanned(&sh));

    let nodes = [0.0, 0.25, 0.6, 1.0];
    let ys = [0.0, 0.9, 0.9, 0.9];
    let errs: Vec<SegmentError> = [1, 4]
        .iter()
        .map(|&n| {
            let (mut sh, z) = layout(&nodes, &ys);
            let e = common::in_pool(n, || sh.try_plan_segments(&z[0], &z[1], &PLAN)).expect_err("a segment passed");
            assert!(unplanned(&sh));
            e
        })
        .collect();
    println!("{}", errs[0]);
    assert_eq!(errs[0], errs[1]);
    assert_eq!(errs[0].segment, 2);
    assert!(stops_at(errs[0].path.x, branch_point(0.25, 0.9)), "{}", errs[0]);
}

/// The control of `try_plan_segments_reports_the_segment`: with node 1's state 0 in place of 0.9, segment 2's
/// branch point moves to 0.75, past its end, and the error must move to segment 3, with its x at segment 3's branch
/// point and not segment 2's; with every state 0 every segment plans, to the points `plan_segments` gives.
#[test]
fn try_plan_segments_control_other_states() {
    let nodes = [0.0, 0.25, 0.6, 1.0];
    let (mut sh, z) = layout(&nodes, &[0.0, 0.0, 0.9, 0.9]);
    let e = sh.try_plan_segments(&z[0], &z[1], &PLAN).expect_err("segment 3 passed");
    assert_eq!(e.segment, 3, "control did not fire: {e}");
    assert!(!stops_at(e.path.x, branch_point(0.25, 0.9)) && stops_at(e.path.x, branch_point(0.6, 0.9)));

    let (mut sh, z) = layout(&nodes, &[0.0; 4]);
    sh.try_plan_segments(&z[0], &z[1], &PLAN)
        .expect("every branch point lies past its segment");
    let (mut panicking, z) = layout(&nodes, &[0.0; 4]);
    panicking.plan_segments(&z[0], &z[1], &PLAN);
    assert_eq!((sh.kt, &sh.segs), (20, &panicking.segs));
}

/// The panicking form names the segment: `plan_segments` raises the error `try_plan_segments` returns.
#[test]
#[should_panic(expected = "plan_segments: segment 1 at order 20: ")]
fn plan_segments_panics_with_the_segment() {
    let (mut sh, z) = layout(&[0.0, 1.0], &[0.9, 0.9]);
    sh.plan_segments(&z[0], &z[1], &PLAN);
}

/// Pass: on the repro's layout, `try_plan_segments_auto` over the default ladder returns the failure of segment 1 at
/// the highest candidate order kt, the first one planned, with its x before the branch point and within 10^(-300/kt)
/// of it, and leaves the layout unplanned. At a distance d from the branch point the coefficients of order kt grow
/// like d^-kt and overflow f64 once d is below about 10^(-308/kt), 2e-4 at order 84, so a high order stops farther
/// from it than order 20 does. The controls: the x must fail the check against the branch point of y(0) = 0.95, at
/// 0.00125, and on states that reach no branch point it returns the choice `plan_segments_auto` makes, with the same
/// points.
#[test]
fn try_plan_segments_auto_reports_the_segment() {
    let orders = Plan::candidate_orders(PLAN.tol);
    let (mut sh, z) = layout(&[0.0, 1.0], &[0.9, 0.9]);
    let e = sh
        .try_plan_segments_auto(&z[0], &z[1], PLAN.tol, PLAN.hmax, &orders, step_cost)
        .expect_err("segment 1 passed its branch point");
    println!("{e}");
    assert_eq!((e.segment, e.kt), (1, *orders.last().unwrap()));
    let d = 10f64.powf(-300.0 / e.kt as f64);
    assert!(within(e.path.x, branch_point(0.0, 0.9), d), "{e}");
    assert!(
        !within(e.path.x, branch_point(0.0, 0.95), d),
        "control did not fire: {e}"
    );
    assert!(unplanned(&sh));

    let (mut sh, z) = layout(&[0.0, 0.25, 0.5], &[0.0, 0.0, 0.0]);
    let c = sh
        .try_plan_segments_auto(&z[0], &z[1], PLAN.tol, PLAN.hmax, &orders, step_cost)
        .expect("every branch point lies past its segment");
    let (mut panicking, z) = layout(&[0.0, 0.25, 0.5], &[0.0, 0.0, 0.0]);
    let pc = panicking.plan_segments_auto(&z[0], &z[1], PLAN.tol, PLAN.hmax, &orders, step_cost);
    assert_eq!((c, &sh.segs, sh.kt), (pc, &panicking.segs, panicking.kt));
}

/// the solution through (0, 0.9) at x, in double-double: 1 - sqrt((1 - 0.9)^2 - 2 x)
fn exact(x: f64) -> DD {
    let d = DD::from_f64(1.0 - 0.9);
    DD::ONE - (d * d - DD::from_f64(x).mul_f(2.0)).sqrt()
}

/// node `i`'s state at its first collocation point in renode's z (hi, lo)
fn node_value(sh: &Shooting<Branch, 1>, z: &(Vec<f64>, Vec<f64>), i: usize) -> DD {
    let o = sh.off_node(i);
    DD::new(z.0[o], z.1[o])
}

/// Pass, written before the first run: renode from the repro's layout (node 0 at y = 0.9, node 1 at x = 1) onto
/// nodes 0, 0.004 and 1 returns the state at 0.004 within 1e-26 of the solution 1 - sqrt(0.002); onto nodes 0,
/// 0.006, 0.007 and 1, past the branch point at 0.005, it returns an error, without unwinding, naming the node at
/// 0.006, the lowest whose path fails. The control: the state renoded from node 0 at 0.9 + 1e-20 must fail the
/// 1e-26 check.
#[test]
fn renode_returns_a_failed_path() {
    let (sh, z) = layout(&[0.0, 1.0], &[0.9, 0.9]);
    let to = Shooting::new(Branch, vec![0.0, 0.004, 1.0], 20);
    let r = sh
        .renode(&z[0], &z[1], &to.nodes, &PLAN)
        .expect("0.004 lies before the branch point");
    let err = (node_value(&to, &r, 1) - exact(0.004)).hi.abs();
    println!("renode at 0.004: error {err:e}");
    assert!(err <= 1e-26);

    let e = sh
        .renode(&z[0], &z[1], &[0.0, 0.006, 0.007, 1.0], &PLAN)
        .expect_err("0.006 lies past the branch point");
    println!("{e}");
    assert!(e.starts_with("renode: the path to the node at 0.006: "), "{e}");

    let (sh, mut z) = layout(&[0.0, 1.0], &[0.9, 0.9]);
    z[1][sh.off_node(0)..sh.off_node(0) + 8].fill(1e-20);
    let r = sh.renode(&z[0], &z[1], &to.nodes, &PLAN).unwrap();
    let err = (node_value(&to, &r, 1) - exact(0.004)).hi.abs();
    assert!(err > 1e-26, "control did not fire: error {err:e}");
}

/// the layout of `Branch` from y(0) = 1 - 2^-15, whose branch point is at 2^-31, to the node at 2^-32, halfway there
fn near_branch() -> (Shooting<Branch, 1>, [Vec<f64>; 2]) {
    let y0 = 1.0 - 2f64.powi(-15);
    layout(&[0.0, 2f64.powi(-32)], &[y0, y0])
}

/// whether two plans have the same points, bit for bit
fn same_points(a: &[Vec<f64>], b: &[Vec<f64>]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.len() == y.len() && x.iter().zip(y).all(|(p, q)| p.to_bits() == q.to_bits()))
}

/// Pass, written before the first run: on `near_branch`, whose coefficients at x = 0 grow like 2^(31 k) and overflow
/// f64 (or give a step of zero, tol over them underflowing) from about order 33 up, the order search over the
/// candidates 8, 16 and 40 with its refined and edge passes plans: 40 is among the orders dropped, every order
/// dropped is at least 30, the order kept is below every one of them, and the plan left is `try_plan_segments`' at
/// that order, bit for bit, and not with one point moved by an ulp. The control: one pass of `try_plan_segments_auto`
/// over the same candidates fails at order 40 with a coefficient that is not finite or a step of zero, so the
/// dropping is what lets the search plan.
#[test]
fn order_search_drops_the_overflowing_orders() {
    let (tol, hmax) = (1e-30, 0.1);
    let (mut sh, z) = near_branch();
    let s = sh
        .try_plan_order_search(&z[0], &z[1], tol, hmax, &[8, 16, 40], usize::MAX, true, 8, step_cost)
        .expect("the search plans");
    let passes: Vec<Vec<usize>> = s
        .passes
        .iter()
        .map(|p| p.candidates.iter().map(|c| c.kt).collect())
        .collect();
    println!("kept {}, dropped {:?}, passes {passes:?}", s.kt, s.dropped);
    assert!(s.dropped.contains(&40), "{:?}", s.dropped);
    assert!(s.dropped.iter().all(|&k| k >= 30 && s.kt < k), "{:?}", s.dropped);
    assert_eq!(sh.kt, s.kt);
    let (mut fixed, _) = near_branch();
    fixed
        .try_plan_segments(&z[0], &z[1], &Plan { kt: s.kt, tol, hmax })
        .unwrap();
    assert!(
        same_points(&sh.segs, &fixed.segs),
        "the search's plan differs from its order's"
    );
    let mut moved = fixed.segs.clone();
    let p = &mut moved[0][1];
    *p = p.next_up();
    assert!(!same_points(&sh.segs, &moved), "control moved did not fire");

    let (mut one, _) = near_branch();
    let e = one
        .try_plan_segments_auto(&z[0], &z[1], tol, hmax, &[8, 16, 40], step_cost)
        .expect_err("control did not fire: order 40 planned");
    println!("one pass: {e}");
    let dropped = match e.path.failure {
        PathFailure::Coefficient { .. } => true,
        PathFailure::Step { h } => h == 0.0,
        PathFailure::Stall { .. } => false,
    };
    assert!(e.kt == 40 && dropped, "{e}");
}
