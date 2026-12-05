//! `Shooting::locate_unknown`, the inverse of the unknowns' layout, on the planted problem of `common` (two fields,
//! B = 2 so M = 16 points per field, one field of left data, one of right data, one global, five nodes at 0, 0.5, 1,
//! 1.5, 2: z = [left 0..16 | node n at 16 + 32 n, field q at + 16 q | right 176..192 | global 192], 193 unknowns).
//!
//! Pass criteria, fixed before the first run:
//! - `round_trip`: for every index 0..193 of the layout with every segment outward and with `match_node` 2,
//!   `locate_unknown` gives `Left` for 0..16, `Node` for 16..176, `Right` for 176..192 and `Global` for 192, whose
//!   forward map (`field 16 + point`; `16 + 32 node + 16 field + point`; `176 + 16 field + point`; `192 + index`) is
//!   the index; with field below NL, NF or NR, point below M, `lane()` = point % 8, `vector()` = point / 8 (None for a
//!   global) and `x` the position of the node; index 193 is None;
//! - `planted_value`: z* with the unknown at a known place raised by 1e-4, for every field and point in {0, 1, 7, 8,
//!   15} of the left data, of every node and of the right data, and for the global. F(z* + d e_i) = J d e_i + O(d^2),
//!   so one Newton step's correction dz is -d at that unknown to 1% and the largest entry of dz is there; the largest
//!   entry is at the planted index, and `locate_unknown` of it is the planted place, with the layouts of `round_trip`;
//! - `display`: index 0 prints "left data, field 0, point 0 (vector 0, lane 0)", index 73 "node 1 (x = 0.5), field 1,
//!   point 9 (vector 1, lane 1)", index 191 "right data, field 0, point 15 (vector 1, lane 7)" and index 192 "global
//!   0";
//! - across backends (default, `portable`, `+avx2,+fma`) the fingerprint `planted_value` prints, FNV-1a over the
//!   largest entry's index and its two parts, is the same bit for bit.
//!
//! Controls: the checks of `round_trip` and `planted_value` are run on a decoder that is one index off and on one that
//! swaps the field and point order within a block, and must fail; a different index prints different text.
mod common;

use common::{Fnv, Planted};
use multishoot::locate::UnknownLocation;
use multishoot::{Double, Plan, Shooting};
use multisolver::prec::parts;

const B: usize = 2;
const M: usize = 8 * B;
const NF: usize = 2;
const NL: usize = 1;
const NR: usize = 1;
const NODES: [f64; 5] = [0.0, 0.5, 1.0, 1.5, 2.0];
const K: usize = NODES.len();
const POINTS: [usize; 5] = [0, 1, 7, 8, 15];
const DELTA: f64 = 1e-4;

type Sh = Shooting<Planted<B>, B>;
type Decode = fn(&Sh, usize) -> Option<UnknownLocation>;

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

fn layouts() -> Vec<(Sh, Vec<Vec<f64>>)> {
    vec![with_match(4), with_match(2)]
}

fn exact(sh: &Sh, index: usize) -> Option<UnknownLocation> {
    sh.locate_unknown(index)
}

/// the control: the location of the next unknown, as a layout one index off would give
fn off_by_one(sh: &Sh, index: usize) -> Option<UnknownLocation> {
    sh.locate_unknown((index + 1) % sh.len())
}

/// the control: the field and the point swapped within a block of fields, as a transposed interleave would give
fn transposed(sh: &Sh, index: usize) -> Option<UnknownLocation> {
    let (lo, hi, fields) = match index {
        i if i < NL * M => (0, NL * M, NL),
        i if i < (NL + K * NF) * M => (NL * M, (NL + K * NF) * M, NF),
        i if i < (NL + K * NF + NR) * M => ((NL + K * NF) * M, (NL + K * NF + NR) * M, NR),
        _ => return sh.locate_unknown(index),
    };
    // each node is a block of NF M entries; the left and right data are one block each
    let width = if fields == NF { NF * M } else { hi - lo };
    let base = lo + (index - lo) / width * width;
    let r = index - base;
    sh.locate_unknown(base + (r % M) * fields + r / M)
}

/// the index of a location by the layout's stated order
fn forward(loc: &UnknownLocation) -> usize {
    match *loc {
        UnknownLocation::Left { field, point } => field * M + point,
        UnknownLocation::Node { node, field, point, .. } => NL * M + (node * NF + field) * M + point,
        UnknownLocation::Right { field, point } => (NL + K * NF) * M + field * M + point,
        UnknownLocation::Global { index } => (NL + K * NF + NR) * M + index,
    }
}

fn round_trips(sh: &Sh, decode: Decode) -> bool {
    (0..sh.len()).all(|index| {
        let Some(loc) = decode(sh, index) else { return false };
        let in_range = match loc {
            UnknownLocation::Left { field, point } => index < NL * M && field < NL && point < M,
            UnknownLocation::Node {
                node, x, field, point, ..
            } => {
                (NL * M..(NL + K * NF) * M).contains(&index) && node < K && x == NODES[node] && field < NF && point < M
            }
            UnknownLocation::Right { field, point } => {
                ((NL + K * NF) * M..(NL + K * NF + NR) * M).contains(&index) && field < NR && point < M
            }
            UnknownLocation::Global { index: g } => index >= (NL + K * NF + NR) * M && g < 1,
        };
        let point = match loc {
            UnknownLocation::Left { point, .. }
            | UnknownLocation::Node { point, .. }
            | UnknownLocation::Right { point, .. } => Some(point),
            UnknownLocation::Global { .. } => None,
        };
        let ok = forward(&loc) == index
            && in_range
            && loc.lane() == point.map(|p| p % 8)
            && loc.vector() == point.map(|p| p / 8);
        if !ok {
            println!("index {index}: {loc:?}");
        }
        ok
    }) && sh.locate_unknown(sh.len()).is_none()
}

#[test]
fn round_trip() {
    let ls = layouts();
    let all: Vec<bool> = ls.iter().map(|(sh, _)| round_trips(sh, exact)).collect();
    println!(
        "unknowns {}, round trip: outward {}, match_node 2 {}",
        ls[0].0.len(),
        all[0],
        all[1]
    );
    assert_eq!(ls[0].0.len(), 193);
    assert!(all.iter().all(|&b| b));
}

#[test]
fn round_trip_control() {
    let sh = planted().0;
    let (shift, swap) = (round_trips(&sh, off_by_one), round_trips(&sh, transposed));
    println!("control: one index off {shift}, field and point swapped {swap}");
    assert!(!shift && !swap, "control did not fire");
}

/// the places of the planted values, with the index of each from the layout's stated order
fn targets() -> Vec<(usize, UnknownLocation)> {
    let mut t = Vec::new();
    for field in 0..NL {
        for point in POINTS {
            t.push((field * M + point, UnknownLocation::Left { field, point }));
        }
    }
    for (node, &x) in NODES.iter().enumerate() {
        for field in 0..NF {
            for point in POINTS {
                let at = UnknownLocation::Node { node, x, field, point };
                t.push((NL * M + (node * NF + field) * M + point, at));
            }
        }
    }
    for field in 0..NR {
        for point in POINTS {
            t.push((
                (NL + K * NF) * M + field * M + point,
                UnknownLocation::Right { field, point },
            ));
        }
    }
    t.push(((NL + K * NF + NR) * M, UnknownLocation::Global { index: 0 }));
    t
}

/// A planted value, the largest entry of the Newton correction it causes and that entry's parts
struct Case {
    index: usize,
    place: UnknownLocation,
    big: usize,
    hi: f64,
    lo: f64,
}

/// the Newton correction of every planted value
fn cases(sh: &Sh, z: &[Vec<f64>]) -> Vec<Case> {
    targets()
        .into_iter()
        .map(|(index, place)| {
            let mut zp = z.to_vec();
            zp[0][index] += DELTA;
            let dz = sh.newton_step::<Double>(&parts(&zp), true).unwrap().dz;
            let big = (0..sh.len())
                .max_by(|&a, &b| dz[0][a].abs().total_cmp(&dz[0][b].abs()))
                .unwrap();
            Case {
                index,
                place,
                big,
                hi: dz[0][big],
                lo: dz[1][big],
            }
        })
        .collect()
}

/// whether the largest entry of every correction is the planted unknown, at -DELTA to 1%, and is located at the
/// planted place, and the fingerprint of those entries
fn planted_located(sh: &Sh, cs: &[Case], decode: Decode) -> (bool, u64) {
    let mut ok = true;
    let mut fnv = Fnv::new();
    for c in cs {
        fnv.f64(c.big as f64);
        fnv.f64(c.hi);
        fnv.f64(c.lo);
        let got = decode(sh, c.big);
        let good = c.big == c.index && (c.hi + DELTA).abs() < 0.01 * DELTA && got == Some(c.place);
        if !good {
            println!(
                "planted {:?} at {}: largest entry {} ({:e}), located {got:?}",
                c.place, c.index, c.big, c.hi
            );
        }
        ok &= good;
    }
    (ok, fnv.0)
}

#[test]
fn planted_value() {
    let r: Vec<(bool, u64)> = layouts()
        .iter()
        .map(|(sh, z)| planted_located(sh, &cases(sh, z), exact))
        .collect();
    println!(
        "planted values located: outward {}, match_node 2 {}; fingerprint {:016x} {:016x}",
        r[0].0, r[1].0, r[0].1, r[1].1
    );
    assert!(r.len() == 2 && r.iter().all(|&(b, _)| b));
}

#[test]
fn planted_value_control() {
    let (sh, z) = planted();
    let cs = cases(&sh, &z);
    let (shift, swap) = (
        planted_located(&sh, &cs, off_by_one).0,
        planted_located(&sh, &cs, transposed).0,
    );
    println!("control: one index off {shift}, field and point swapped {swap}");
    assert!(!shift && !swap, "control did not fire");
}

#[test]
fn display() {
    let sh = planted().0;
    let got: Vec<String> = [0, 73, 191, 192]
        .iter()
        .map(|&i| sh.locate_unknown(i).unwrap().to_string())
        .collect();
    for g in &got {
        println!("{g}");
    }
    let want = [
        "left data, field 0, point 0 (vector 0, lane 0)",
        "node 1 (x = 0.5), field 1, point 9 (vector 1, lane 1)",
        "right data, field 0, point 15 (vector 1, lane 7)",
        "global 0",
    ];
    assert_eq!(got, want);
    // the control: the text of another index differs
    assert_ne!(
        sh.locate_unknown(74).unwrap().to_string(),
        want[1],
        "control did not fire"
    );
}
