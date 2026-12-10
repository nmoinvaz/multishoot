//! `Shooting::locate`, the inverse of the residual's row layout, on the planted problem of `common` (two fields, B = 2
//! so M = 16 points per field, five nodes at 0, 0.5, 1, 1.5, 2, one extra row: 193 rows).
//!
//! Pass criteria, fixed before the first run:
//! - `round_trip`: for every row 0..193 of the outward layout and of the layout with `match_node` 2 (segments 3 and 4
//!   inward), `locate` gives a location whose forward map, `(block * NF + equation) * M + point` or `(K + 1) * NF * M +
//!   index`, is the row; with equation < NF, point < M, `lane()` = point % 8, `vector()` = point / 8; block 0 is `Left`
//!   at node 0, block K is `Right` at node K - 1, the others are `Segment` from `seg_source(b)` to `block_target(b)`;
//!   `x` is the position of the node; row 193 is None;
//! - `planted_nan`: a NaN planted in unknown (q, p) of node n, for every node, field and point in {0, 1, 7, 8, 15},
//!   makes the residual non-finite first in the lowest block that reads node n or is matched to it. `locate` of that
//!   first non-finite row, as Newton reports it (multisolver's `NewtonReport::non_finite_row`, with
//!   `Stop::NotFinite`), gives that block and, where the block is matched to node n, the planted field q and point p;
//!   a NaN in the left data is first in block 0 (`Left`) and one in the right data in block K (`Right`);
//! - `planted_extra`: a NaN as the right-hand side of extra row r makes row `row_extra() + r` the first non-finite
//!   row, and `locate` gives `Extra { index: r }`, for r = 0 and for a second extra row;
//! - `display`: row 0 prints "block 0 (left data to node 0, x = 0), equation 0, point 0 (vector 0, lane 0)", row 57
//!   "block 1 (segment from node 0 to node 1, x = 0.5), equation 1, point 9 (vector 1, lane 1)", row 191 "block 5
//!   (right data to node 4, x = 2), equation 1, point 15 (vector 1, lane 7)" and row 192 "extra row 0";
//! - `projected`: with field 1 of block 2 projected, its 16 rows are located `projected` and print "equation 1
//!   (projected)", and no other row is projected.
//!
//! Across backends (default, `portable`, `+avx2,+fma`), the fingerprint `planted_nan` prints, FNV-1a over the first
//! non-finite row of every planted case, is the same bit for bit.
//!
//! Controls: the checks of `round_trip` and `planted_nan` are run on a decoder that is one row off and on one that
//! swaps the field and point order, and must fail.
mod common;

use common::{Fnv, Planted};
use multishoot::locate::{BlockKind, RowLocation};
use multishoot::periodic::Parity;
use multishoot::{Double, ExtraRow, Plan, Shooting, DD};
use multisolver::newton::Stop;

const B: usize = 2;
const M: usize = 8 * B;
const NF: usize = 2;
const NODES: [f64; 5] = [0.0, 0.5, 1.0, 1.5, 2.0];

type Sh = Shooting<Planted<B>, B>;
type Decode = fn(&Sh, usize) -> Option<RowLocation>;

fn planted() -> (Sh, Vec<Vec<f64>>) {
    Planted::<B>::shooting(&NODES, 30, 1e-32)
}

/// the planted problem with segments after `match_node` inward, planned so
fn with_match(match_node: usize) -> (Sh, Vec<Vec<f64>>) {
    let (mut sh, z) = planted();
    sh.match_node = match_node;
    let plan = Plan {
        kt: 30,
        tol: 1e-32,
        hmax: 0.5,
    };
    sh.plan_segments(&z[0], &z[1], &plan);
    (sh, z)
}

fn exact(sh: &Sh, row: usize) -> Option<RowLocation> {
    sh.locate(row)
}

/// the control: the location of the next row, as a layout one row off would give
fn off_by_one(sh: &Sh, row: usize) -> Option<RowLocation> {
    sh.locate((row + 1) % sh.rows())
}

/// the control: the field and the point swapped within a block's rows, as a transposed interleave would give
fn transposed(sh: &Sh, row: usize) -> Option<RowLocation> {
    let nb = NF * M;
    if row >= (sh.k() + 1) * nb {
        return sh.locate(row);
    }
    let (b, r) = (row / nb, row % nb);
    sh.locate(b * nb + (r % M) * NF + r / M)
}

/// the row of a location by the layout's stated order: K + 1 blocks of NF M rows, then the extra rows
fn forward(sh: &Sh, loc: &RowLocation) -> usize {
    match *loc {
        RowLocation::Block {
            block, equation, point, ..
        } => (block * NF + equation) * M + point,
        RowLocation::Extra { index } => (sh.k() + 1) * NF * M + index,
    }
}

fn round_trips(sh: &Sh, decode: Decode) -> bool {
    let k = sh.k();
    (0..sh.rows()).all(|row| {
        let Some(loc) = decode(sh, row) else { return false };
        let ok = forward(sh, &loc) == row
            && match loc {
                RowLocation::Block {
                    block,
                    kind,
                    node,
                    x,
                    equation,
                    point,
                    ..
                } => {
                    let want = match block {
                        0 => BlockKind::Left,
                        b if b == k => BlockKind::Right,
                        b => BlockKind::Segment { from: sh.seg_source(b) },
                    };
                    let target = (sh.block_target(block) - sh.off_node(0)) / (NF * M);
                    block <= k
                        && kind == want
                        && node == target
                        && x == sh.nodes[node]
                        && equation < NF
                        && point < M
                        && loc.lane() == Some(point % 8)
                        && loc.vector() == Some(point / 8)
                }
                RowLocation::Extra { index } => index < sh.extra.len() && loc.lane().is_none(),
            };
        if !ok {
            println!("row {row}: {loc:?}");
        }
        ok
    }) && sh.locate(sh.rows()).is_none()
}

fn layouts() -> Vec<(Sh, Vec<Vec<f64>>)> {
    vec![with_match(4), with_match(2)]
}

#[test]
fn round_trip() {
    let ls = layouts();
    let all: Vec<bool> = ls.iter().map(|(sh, _)| round_trips(sh, exact)).collect();
    println!(
        "rows {}, round trip: outward {}, match_node 2 {}",
        ls[0].0.rows(),
        all[0],
        all[1]
    );
    assert_eq!(ls[0].0.rows(), 193);
    assert!(all.iter().all(|&b| b));
}

#[test]
fn round_trip_control() {
    let sh = planted().0;
    let (shift, swap) = (round_trips(&sh, off_by_one), round_trips(&sh, transposed));
    println!("control: one row off {shift}, field and point swapped {swap}");
    assert!(!shift && !swap, "control did not fire");
}

/// the first non-finite row of the residual at z, as Newton reports it when it stops there
fn first_bad(sh: &Sh, z: &[Vec<f64>]) -> Option<usize> {
    let mut z = z.to_vec();
    let rep = sh.newton::<Double>(&mut z, &Default::default()).unwrap();
    assert!(rep.non_finite_row.is_none() || rep.stop == Stop::NotFinite);
    rep.non_finite_row
}

/// the lowest block that reads node n or is matched to it
fn first_block(sh: &Sh, n: usize) -> usize {
    (0..=sh.k())
        .find(|&b| {
            let source = b > 0 && b < sh.k() && sh.seg_source(b) == n;
            source || sh.block_target(b) == sh.off_node(n)
        })
        .unwrap()
}

/// whether every planted NaN is located as the criteria say, and the fingerprint of their first non-finite rows
fn nan_located(sh: &Sh, zs: &[Vec<f64>], decode: Decode) -> (bool, u64) {
    let k = sh.k();
    let mut ok = true;
    let mut fnv = Fnv::new();
    for n in 0..k {
        let want = first_block(sh, n);
        for q in 0..NF {
            for p in [0, 1, 7, 8, 15] {
                let mut z = zs.to_vec();
                z[0][sh.off_node(n) + q * M + p] = f64::NAN;
                let bad = first_bad(sh, &z);
                fnv.f64(bad.map_or(-1.0, |r| r as f64));
                let got = bad.and_then(|row| decode(sh, row));
                let good = match got {
                    Some(RowLocation::Block {
                        block,
                        node,
                        equation,
                        point,
                        ..
                    }) => block == want && (node != n || (equation == q && point == p)),
                    _ => false,
                };
                if !good {
                    println!("node {n} field {q} point {p}: want block {want}, got {got:?}");
                }
                ok &= good;
            }
        }
    }
    for (off, block, kind) in [(0, 0, BlockKind::Left), (sh.off_right(), k, BlockKind::Right)] {
        let mut z = zs.to_vec();
        z[0][off + 3] = f64::NAN;
        let bad = first_bad(sh, &z);
        fnv.f64(bad.map_or(-1.0, |r| r as f64));
        let got = bad.and_then(|row| decode(sh, row));
        let good = matches!(got, Some(RowLocation::Block { block: b, kind: kd, .. }) if b == block && kd == kind);
        if !good {
            println!("endpoint data at {off}: want block {block}, got {got:?}");
        }
        ok &= good;
    }
    (ok, fnv.0)
}

#[test]
fn planted_nan() {
    let r: Vec<(bool, u64)> = layouts().iter().map(|(sh, z)| nan_located(sh, z, exact)).collect();
    println!(
        "planted NaN located: outward {}, match_node 2 {}; fingerprint {:016x} {:016x}",
        r[0].0, r[1].0, r[0].1, r[1].1
    );
    assert!(r.len() == 2 && r.iter().all(|&(b, _)| b));
}

#[test]
fn planted_nan_control() {
    let (sh, zs) = planted();
    let (shift, swap) = (nan_located(&sh, &zs, off_by_one).0, nan_located(&sh, &zs, transposed).0);
    println!("control: one row off {shift}, field and point swapped {swap}");
    assert!(!shift && !swap, "control did not fire");
}

#[test]
fn planted_extra() {
    let (mut sh, z) = planted();
    sh.extra[0].rhs = DD::from_f64(f64::NAN);
    let first = first_bad(&sh, &z).and_then(|row| sh.locate(row));
    sh.extra[0].rhs = DD::from_f64(sh.eq.omega);
    let og = sh.off_global();
    sh.extra.push(ExtraRow {
        terms: vec![(og, DD::ONE)],
        rhs: DD::from_f64(f64::NAN),
    });
    let second = first_bad(&sh, &z).and_then(|row| sh.locate(row));
    println!("extra rows: {first:?}, {second:?}");
    assert_eq!(first, Some(RowLocation::Extra { index: 0 }));
    assert_eq!(second, Some(RowLocation::Extra { index: 1 }));
    // the control: the first is not the second
    assert_ne!(first, second, "control did not fire");
}

#[test]
fn display() {
    let sh = planted().0;
    let got: Vec<String> = [0, 57, 191, 192]
        .iter()
        .map(|&r| sh.locate(r).unwrap().to_string())
        .collect();
    for g in &got {
        println!("{g}");
    }
    let want = [
        "block 0 (left data to node 0, x = 0), equation 0, point 0 (vector 0, lane 0)",
        "block 1 (segment from node 0 to node 1, x = 0.5), equation 1, point 9 (vector 1, lane 1)",
        "block 5 (right data to node 4, x = 2), equation 1, point 15 (vector 1, lane 7)",
        "extra row 0",
    ];
    assert_eq!(got, want);
    // the control: the text of another row differs
    assert_ne!(sh.locate(58).unwrap().to_string(), want[1], "control did not fire");
}

#[test]
fn projected() {
    let (mut sh, _) = planted();
    sh.project_rows(2, 1, 0, Parity::Even, 2).unwrap();
    let flagged: Vec<usize> = (0..sh.rows())
        .filter(|&r| matches!(sh.locate(r), Some(RowLocation::Block { projected: true, .. })))
        .collect();
    let want: Vec<usize> = (2 * NF * M + M..2 * NF * M + 2 * M).collect();
    let text = sh.locate(want[0]).unwrap().to_string();
    println!("projected rows {}..{}: {text}", flagged[0], flagged[flagged.len() - 1]);
    assert_eq!(flagged, want);
    assert!(text.contains("equation 1 (projected)"));
    // the control: a row of field 0 is not flagged and prints no mark
    assert!(
        !sh.locate(2 * NF * M).unwrap().to_string().contains("projected"),
        "control did not fire"
    );
}
