//! The quad- and octo-double Jacobians with several tangents per evaluation (`Shooting::jacobian_tangents` with
//! multidouble's `Qun<N>` and `Oun<N>`) against the Jacobian with one (`Qu`, `Ou`) and against `Shooting::jacobian`,
//! which takes four: the eigenproblem `Cylinder` (two globals, two extra rows, planned segments) and the planted
//! problem with projected rows, at states perturbed off the solution; `Shooting::jacobian`'s bits against those the
//! one-tangent Jacobian gave before it took four; and the layout as a problem with n tangents per evaluation
//! (`Shooting::with_tangents`) against the layout in double-, quad- and octo-double, through multisolver's Newton
//! step.
mod common;

use common::{as_pointwise, perturbed, Cylinder, Fnv, Planted};
use multishoot::jacobian::WithTangents;
use multishoot::multidouble::native::{Du, Dun, Ou, Oun, Qu, Qun};
use multishoot::periodic::Parity;
use multishoot::{Double, Equations, Native, Octo, Precision, Problem, Quad, Shooting};
use multisolver::newton::Step;
use multisolver::prec::{parts, widen};

/// the number of entries, over every part, in which two Jacobians differ (every entry when the shapes differ)
fn entries_differ(a: &(Vec<Vec<f64>>, usize), b: &(Vec<Vec<f64>>, usize)) -> usize {
    if a.1 != b.1 || a.0.len() != b.0.len() {
        return usize::MAX;
    }
    a.0.iter()
        .zip(&b.0)
        .map(|(p, q)| {
            if p.len() != q.len() {
                return p.len().max(q.len());
            }
            p.iter().zip(q).filter(|(x, y)| x.to_bits() != y.to_bits()).count()
        })
        .sum()
}

/// (Ou, Oun<4>, Oun<8>) against `jacobian::<Octo>` at the state, entries that differ
fn compare<E: Equations<B>, const B: usize>(sh: &Shooting<E, B>, z8: &[Vec<f64>], par: bool) -> [usize; 3] {
    let z = parts(z8);
    let one = sh.jacobian::<Octo>(&z, par).unwrap();
    [
        entries_differ(&one, &sh.jacobian_tangents::<Octo, Ou>(&z, par).unwrap()),
        entries_differ(&one, &sh.jacobian_tangents::<Octo, Oun<4>>(&z, par).unwrap()),
        entries_differ(&one, &sh.jacobian_tangents::<Octo, Oun<8>>(&z, par).unwrap()),
    ]
}

/// (Qu, Qun<4>, Qun<8>) against `jacobian::<Quad>` at the state, entries that differ
fn compare_quad<E: Equations<B>, const B: usize>(sh: &Shooting<E, B>, z4: &[Vec<f64>], par: bool) -> [usize; 3] {
    let z = parts(z4);
    let one = sh.jacobian::<Quad>(&z, par).unwrap();
    [
        entries_differ(&one, &sh.jacobian_tangents::<Quad, Qu>(&z, par).unwrap()),
        entries_differ(&one, &sh.jacobian_tangents::<Quad, Qun<4>>(&z, par).unwrap()),
        entries_differ(&one, &sh.jacobian_tangents::<Quad, Qun<8>>(&z, par).unwrap()),
    ]
}

fn cylinder() -> (Shooting<Cylinder<1>, 1>, Vec<Vec<f64>>) {
    let (sh, z) = Cylinder::<1>::shooting(Cylinder::new(), 30);
    (sh, widen(&perturbed(&z, 1e-3), 8))
}

fn projected() -> (Shooting<Planted<2>, 2>, Vec<Vec<f64>>) {
    let (mut sh, z) = Planted::<2>::shooting(&[0.0, 0.5, 1.0, 1.5, 2.0], 30, 1e-32);
    let k = sh.k();
    sh.project_rows(k, 1, 0, Parity::Even, 2).unwrap();
    (sh, widen(&perturbed(&z, 1e-3), 8))
}

/// Pass, written before the first run: on `Cylinder`, on the projected planted problem and on the planted problem as a
/// pointwise one (one evaluation seeding every point of a field, `Seed::Points`), at states perturbed by 1e-3, the
/// octo-double Jacobian with one tangent per evaluation through `jacobian_tangents` (Ou), with four and with eight
/// (Oun<4>, Oun<8>) is `jacobian::<Octo>`'s, every part of every entry, with and without threads (0 entries differ).
#[test]
fn jacobian_tangents_is_jacobian_bitwise() {
    let (cy, zc) = cylinder();
    let (pr, zp) = projected();
    let (pl, zl) = Planted::<2>::shooting(&[0.0, 0.5, 1.0, 1.5, 2.0], 30, 1e-32);
    let pw = as_pointwise(pl);
    let zw = widen(&perturbed(&zl, 1e-3), 8);
    for par in [false, true] {
        let c = compare(&cy, &zc, par);
        let p = compare(&pr, &zp, par);
        let w = compare(&pw, &zw, par);
        println!("par {par}: entries that differ (Ou, Oun<4>, Oun<8>): cylinder {c:?}, projected planted {p:?}, pointwise planted {w:?}");
        assert_eq!(
            (c, p, w),
            ([0; 3], [0; 3], [0; 3]),
            "par {par}: a multi-tangent Jacobian is not jacobian's"
        );
    }
}

/// Pass, written before the first run: on `Cylinder` and on the projected planted problem, at states perturbed by
/// 1e-3, the quad-double Jacobian with one tangent per evaluation through `jacobian_tangents` (Qu), with four and with
/// eight (Qun<4>, Qun<8>) is `jacobian::<Quad>`'s, every part of every entry, with and without threads (0 entries
/// differ).
#[test]
fn quad_jacobian_tangents_is_jacobian_bitwise() {
    let (cy, zc) = cylinder();
    let (pr, zp) = projected();
    let narrow = |z: &[Vec<f64>]| z[..4].to_vec();
    for par in [false, true] {
        let c = compare_quad(&cy, &narrow(&zc), par);
        let p = compare_quad(&pr, &narrow(&zp), par);
        println!("par {par}: entries that differ (Qu, Qun<4>, Qun<8>): cylinder {c:?}, projected planted {p:?}");
        assert_eq!(
            (c, p),
            ([0; 3], [0; 3]),
            "par {par}: a multi-tangent quad Jacobian is not jacobian's"
        );
    }
}

/// The control of `quad_jacobian_tangents_is_jacobian_bitwise` (feature `mutate`): with each evaluation's tangents
/// shifted by one column (`Control::TangentShift`, the value in the first), the one-, four- and eight-tangent quad
/// Jacobians all differ from `jacobian::<Quad>`, which runs without the tangent controls.
#[cfg(feature = "mutate")]
#[test]
fn quad_jacobian_tangents_control_shift() {
    let (mut cy, zc) = cylinder();
    cy.set_control(multishoot::control::Control::TangentShift);
    let c = compare_quad(&cy, &zc[..4], true);
    println!("control, tangents shifted: entries that differ (Qu, Qun<4>, Qun<8>) {c:?}");
    assert!(c.iter().all(|&d| d > 0), "control did not fire as written: {c:?}");
}

/// a Jacobian's fingerprint: its leading dimension and every part of every entry
fn fingerprint(j: &(Vec<Vec<f64>>, usize)) -> u64 {
    let mut f = Fnv::new();
    f.f64(j.1 as f64);
    j.0.iter().flatten().for_each(|&x| f.f64(x));
    f.0
}

/// the fingerprints of `jacobian::<Quad>` and `jacobian::<Octo>` on `Cylinder` and the projected planted problem
fn default_fingerprints(
    (cy, zc): &(Shooting<Cylinder<1>, 1>, Vec<Vec<f64>>),
    (pr, zp): &(Shooting<Planted<2>, 2>, Vec<Vec<f64>>),
    par: bool,
) -> [u64; 4] {
    [
        fingerprint(&cy.jacobian::<Quad>(&parts(&zc[..4]), par).unwrap()),
        fingerprint(&pr.jacobian::<Quad>(&parts(&zp[..4]), par).unwrap()),
        fingerprint(&cy.jacobian::<Octo>(&parts(zc), par).unwrap()),
        fingerprint(&pr.jacobian::<Octo>(&parts(zp), par).unwrap()),
    ]
}

/// `default_fingerprints` as the one-tangent Jacobian (`Qu`, `Ou` lanes) of multishoot 10.2.0 gave them, recorded on
/// aarch64 (NEON)
const DEFAULT_REFERENCE: [u64; 4] = [
    0x423448ad18b62182,
    0x760efddfe5918449,
    0x68e44ae91c02a45d,
    0x034756b24b32014a,
];

/// Pass, written before the first run: `jacobian::<Quad>` and `jacobian::<Octo>`, which take four tangents per
/// evaluation, have the bits the one-tangent Jacobian had: their fingerprints on `Cylinder` and the projected planted
/// problem equal the reference, with and without threads, on every SIMD backend of the CI matrix.
#[test]
fn default_jacobians_keep_their_bits() {
    for par in [false, true] {
        let h = default_fingerprints(&cylinder(), &projected(), par);
        println!(
            "par {par}: fingerprints [{}]",
            h.iter().map(|x| format!("{x:#018x}")).collect::<Vec<_>>().join(", ")
        );
        assert_eq!(h, DEFAULT_REFERENCE, "par {par}: a default Jacobian's bits changed");
    }
}

/// The control of `default_jacobians_keep_their_bits` (feature `mutate`): with column 5 dropped
/// (`Control::DropColumn(5)`), every fingerprint differs from the reference.
#[cfg(feature = "mutate")]
#[test]
fn default_jacobians_control_drop_column() {
    let (mut cy, mut pr) = (cylinder(), projected());
    cy.0.set_control(multishoot::control::Control::DropColumn(5));
    pr.0.set_control(multishoot::control::Control::DropColumn(5));
    let h = default_fingerprints(&cy, &pr, true);
    let same = h.iter().zip(&DEFAULT_REFERENCE).filter(|(a, b)| a == b).count();
    println!("control, column 5 dropped: {same} of 4 fingerprints equal the reference");
    assert_eq!(same, 0, "control did not fire: {h:x?}");
}

/// The control of `jacobian_tangents_is_jacobian_bitwise` (feature `mutate`): with each evaluation's tangents read in
/// reverse order (`Control::TangentOrder`), the four- and eight-tangent Jacobians differ, while the one-tangent one,
/// which has nothing to reverse, does not.
#[cfg(feature = "mutate")]
#[test]
fn jacobian_tangents_control_order() {
    let (mut cy, zc) = cylinder();
    cy.set_control(multishoot::control::Control::TangentOrder);
    let c = compare(&cy, &zc, true);
    println!("control, tangents reversed: entries that differ (Ou, Oun<4>, Oun<8>) {c:?}");
    assert!(
        c[0] == 0 && c[1] > 0 && c[2] > 0,
        "control did not fire as written: {c:?}"
    );
}

/// the parts of dz and of F in which two Newton steps differ (every one when the shapes differ)
fn steps_differ<P: Precision<Native>>(a: &Step<P>, b: &Step<P>) -> usize {
    let part = P::part;
    if a.f.len() != b.f.len() || a.dz.len() != b.dz.len() || a.dz.iter().zip(&b.dz).any(|(p, q)| p.len() != q.len()) {
        return usize::MAX;
    }
    let dz: usize =
        a.dz.iter()
            .zip(&b.dz)
            .map(|(p, q)| p.iter().zip(q).filter(|(x, y)| x.to_bits() != y.to_bits()).count())
            .sum();
    let f: usize =
        a.f.iter()
            .zip(&b.f)
            .map(|(&x, &y)| {
                (0..P::PARTS)
                    .filter(|&q| part(x, q).to_bits() != part(y, q).to_bits())
                    .count()
            })
            .sum();
    dz + f
}

/// Per n of 1, 2, 4 and 8, the view `with_tangents(n)` against the layout in P at the state's first `P::PARTS` parts:
/// (entries of its Jacobian that differ from `jacobian::<P>`'s, without and with threads; parts of dz and F of
/// multisolver's `newton_step` on it that differ from `Shooting::newton_step::<P>`'s, with threads), usize::MAX for
/// an error
fn compare_view<P: Precision<Native>, E: Equations<B>, const B: usize>(
    sh: &Shooting<E, B>,
    z8: &[Vec<f64>],
) -> [(usize, usize, usize); 4]
where
    for<'a> WithTangents<'a, E, B>: Problem<P>,
{
    let z = parts(&z8[..P::PARTS]);
    let one = [false, true].map(|par| sh.jacobian::<P>(&z, par).unwrap());
    let step = sh.newton_step::<P>(&z, true).unwrap();
    [1, 2, 4, 8].map(|n| {
        let v = sh.with_tangents(n).unwrap();
        assert_eq!(v.tangents(), n);
        let jac = |par: bool| {
            Problem::<P>::jacobian(&v, &z, par).map_or(usize::MAX, |j| entries_differ(&one[par as usize], &j))
        };
        let st = multisolver::newton::newton_step::<P, _>(&v, &z, true).map_or(usize::MAX, |s| steps_differ(&step, &s));
        (jac(false), jac(true), st)
    })
}

/// Pass, written before the first run: on `Cylinder`, the projected planted problem and the planted problem without
/// its theta coupling declared pointwise, at states perturbed by 1e-3, the view `with_tangents(n)` for n = 1, 2, 4 and
/// 8 has in double-, quad- and octo-double `jacobian`'s Jacobian in every part of every entry, with and without
/// threads, and multisolver's `newton_step` on it gives `Shooting::newton_step`'s dz and F in every part (0 differ in
/// each count); n = 0, 3, 5 and 16 are errors.
#[test]
fn with_tangents_is_the_layout_bitwise() {
    let (cy, zc) = cylinder();
    let (pr, zp) = projected();
    let (pl, zl) = Planted::<2>::shooting_of(Planted::with_coupling(false), &[0.0, 0.5, 1.0, 1.5, 2.0], 30, 1e-32);
    let pw = as_pointwise(pl);
    let zw = widen(&perturbed(&zl, 1e-3), 8);
    let refused = [0, 3, 5, 16].map(|n| cy.with_tangents(n).is_err());
    println!("n = 1, 2, 4, 8: (J entries that differ serial, threaded; Newton step parts that differ)");
    macro_rules! view {
        ($($p:ty),*) => {$(
            let c = compare_view::<$p, _, 1>(&cy, &zc);
            let p = compare_view::<$p, _, 2>(&pr, &zp);
            let w = compare_view::<$p, _, 2>(&pw, &zw);
            let name = stringify!($p);
            println!("{name}: cylinder {c:?}, projected planted {p:?}, pointwise planted {w:?}");
            assert_eq!((c, p, w), ([(0, 0, 0); 4], [(0, 0, 0); 4], [(0, 0, 0); 4]), "{name}: the view is not the layout");
        )*};
    }
    view!(Double, Quad, Octo);
    println!("n = 0, 3, 5, 16 refused {refused:?}");
    assert_eq!(refused, [true; 4], "a count of tangents without lanes was taken");
}

/// The control of `with_tangents_is_the_layout_bitwise` (feature `mutate`): with each evaluation's columns read one
/// tangent early (`Control::TangentShift`), the view's Jacobian, with and without threads, and its Newton step differ
/// from the layout's on `Cylinder` for every n in double-, quad- and octo-double, one tangent included. A step that
/// fails counts as differing: n = 1 and 2 do, at a zero pivot of the LU.
#[cfg(feature = "mutate")]
#[test]
fn with_tangents_control_shift() {
    let (mut cy, zc) = cylinder();
    cy.set_control(multishoot::control::Control::TangentShift);
    let c = [
        compare_view::<Double, _, 1>(&cy, &zc),
        compare_view::<Quad, _, 1>(&cy, &zc),
        compare_view::<Octo, _, 1>(&cy, &zc),
    ];
    println!("control, tangents shifted: (Double, Quad, Octo) at n = 1, 2, 4, 8: {c:?}");
    assert!(
        c.iter().flatten().all(|&(a, b, s)| a > 0 && b > 0 && s > 0),
        "control did not fire as written: {c:?}"
    );
}

/// Seconds of the Jacobian in double-, quad- and octo-double on the cylinder and on the projected planted problem with
/// one, two, four and eight tangents per evaluation, serial (the best of five each, the counts taken in turn), and the
/// change in time against one tangent; reported, not asserted
#[test]
#[ignore]
fn jacobian_tangents_timing() {
    fn run<E: Equations<B>, const B: usize>(name: &str, sh: &Shooting<E, B>, z8: &[Vec<f64>]) {
        macro_rules! lanes {
            ($p:ty, $one:ty, $many:ident) => {{
                let z = parts(&z8[..<$p as Precision<Native>>::PARTS]);
                let forms: [&dyn Fn(); 4] = [
                    &|| drop(sh.jacobian_tangents::<$p, $one>(&z, false).unwrap()),
                    &|| drop(sh.jacobian_tangents::<$p, $many<2>>(&z, false).unwrap()),
                    &|| drop(sh.jacobian_tangents::<$p, $many<4>>(&z, false).unwrap()),
                    &|| drop(sh.jacobian_tangents::<$p, $many<8>>(&z, false).unwrap()),
                ];
                let mut best = [f64::MAX; 4];
                for _ in 0..5 {
                    for (b, f) in best.iter_mut().zip(&forms) {
                        let t = std::time::Instant::now();
                        f();
                        *b = b.min(t.elapsed().as_secs_f64());
                    }
                }
                let change = best.map(|t| 100.0 * (t / best[0] - 1.0));
                println!(
                    "{name}, {}, serial: one tangent {:.4} s; two {:.4} s ({:+.1}%), four {:.4} s ({:+.1}%), eight {:.4} s ({:+.1}%)",
                    stringify!($p), best[0], best[1], change[1], best[2], change[2], best[3], change[3]
                );
            }};
        }
        lanes!(Double, Du, Dun);
        lanes!(Quad, Qu, Qun);
        lanes!(Octo, Ou, Oun);
    }
    let (cy, zc) = cylinder();
    run("cylinder (M 8)", &cy, &zc);
    let (pr, zp) = projected();
    run("projected planted (M 16)", &pr, &zp);
}
