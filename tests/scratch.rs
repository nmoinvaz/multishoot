//! The thread's reused Taylor work (`Shooting::block_state_at`): a work poisoned with NaN before an evaluation gives
//! the bits of a new one when the equations write each entry before reading it (`Equations::REUSE_WORK`), and the
//! engine zeroes it for equations that do not say so. The control reads an entry the recursion never writes and
//! must see the poison. A work kept from equations with more aux series reaches the next ones with their own count.
mod common;

use common::Planted;
use multishoot::jacobian::with_scratch;
use multishoot::lane::{Lane, DV};
use multishoot::{Double, Equations, ExtraRow, Fl, Plan, Shooting, State, Work, DD};
use multisolver::prec::parts;

const B: usize = 2;
const NODES: [f64; 5] = [0.0, 0.5, 1.0, 1.5, 2.0];
const KT: usize = 30;

/// Planted's equations with `REUSE_WORK` as R; with STALE, order 0 of field 0 gains 0 times the last entry of its
/// series, which the recursion never writes: zero on a zeroed work, NaN on a poisoned one. Each evaluation checks that
/// its work has exactly NAUX aux series, as equations that index them by count need.
struct Tuned<const R: bool, const STALE: bool>(Planted<B>);

impl<const R: bool, const STALE: bool> Equations<B> for Tuned<R, STALE> {
    const NF: usize = <Planted<B> as Equations<B>>::NF;
    const NL: usize = <Planted<B> as Equations<B>>::NL;
    const NR: usize = <Planted<B> as Equations<B>>::NR;
    const NG: usize = <Planted<B> as Equations<B>>::NG;
    const NAUX: usize = <Planted<B> as Equations<B>>::NAUX;
    const REUSE_WORK: bool = R;
    type Prep = ();

    fn taylor_coeffs<T: Lane>(&self, x0: f64, g: &[T], w: &mut Work<T, B>) {
        assert_eq!(w.aux.len(), Self::NAUX, "the work's aux series");
        if STALE {
            let last = w.c[0][w.kt + 1];
            w.c[0][0] = w.c[0][0] + last.muls(DD::ZERO);
        }
        self.0.taylor_coeffs(x0, g, w)
    }

    fn left_state<T: Lane>(&self, x: f64, data: &[Fl<T, B>], g: &[T], prep: &()) -> State<T, B> {
        self.0.left_state(x, data, g, prep)
    }

    fn right_state<T: Lane>(&self, x: f64, data: &[Fl<T, B>], g: &[T], prep: &()) -> State<T, B> {
        self.0.right_state(x, data, g, prep)
    }
}

/// The problem of `Planted::shooting` with equations E, planned from the manufactured solution, and that z
fn shooting<E: Equations<B>>(eq: E) -> (Shooting<E, B>, Vec<Vec<f64>>) {
    let (p, z) = Planted::<B>::shooting(&NODES, KT, 1e-32);
    let mut sh = Shooting::new(eq, NODES.to_vec(), KT);
    let og = sh.off_global();
    sh.extra.push(ExtraRow {
        terms: vec![(og, DD::ONE)],
        rhs: DD::from_f64(p.eq.omega),
    });
    sh.plan_segments(
        &z[0],
        &z[1],
        &Plan {
            kt: KT,
            tol: 1e-32,
            hmax: 0.5,
        },
    );
    assert_eq!(sh.segs, p.segs, "the planted plan");
    (sh, z)
}

/// Sets this thread's work of DV lanes: none (the next evaluation makes a new one), or one of the problem's sizes
/// with `extra` more aux series and NaN in every entry
fn set_work<E: Equations<B>>(poison: bool, extra: usize) {
    with_scratch(|w: &mut Option<Work<DV, B>>| {
        *w = poison.then(|| {
            let mut p = Work::<DV, B>::new(E::NF, E::NAUX + extra, KT);
            let nan = common::field::<B>(|_| DD::from_f64(f64::NAN));
            for v in p.c.iter_mut().chain(p.aux.iter_mut()) {
                v.fill(nan);
            }
            p
        });
    });
}

/// The bits (hi, lo) of every block's state at z, on this thread, from a new work or from a poisoned one with `extra`
/// more aux series
fn state_bits<E: Equations<B>>(sh: &Shooting<E, B>, z: &[Vec<f64>], poison: bool, extra: usize) -> Vec<u64> {
    set_work::<E>(poison, extra);
    let states = sh.block_states::<Double>(&parts(z), false);
    let m = 8 * B;
    let mut bits = Vec::new();
    for s in &states {
        for f in s {
            let (mut h, mut l) = (vec![0.0; m], vec![0.0; m]);
            f.store(&mut h, &mut l);
            bits.extend(h.iter().chain(&l).map(|x| x.to_bits()));
        }
    }
    bits
}

/// how many of the state bits a poisoned work with `extra` more aux series changes, and whether any is NaN
fn poison_effect<E: Equations<B>>(eq: E, extra: usize) -> (usize, bool) {
    let (sh, z) = shooting(eq);
    let fresh = state_bits(&sh, &z, false, 0);
    let poisoned = state_bits(&sh, &z, true, extra);
    let again = state_bits(&sh, &z, false, 0);
    assert_eq!(fresh, again, "a new work twice");
    assert!(
        fresh.iter().all(|&b| f64::from_bits(b).is_finite()),
        "the new work's states are finite"
    );
    let diff = fresh.iter().zip(&poisoned).filter(|(a, b)| a != b).count();
    (diff, poisoned.iter().any(|&b| f64::from_bits(b).is_nan()))
}

/// Pass: for the three safe cases (REUSE_WORK set without a stale read, and unset with or without one) a poisoned
/// work gives every state bit of a new work, with no NaN: (0, false) each.
#[test]
fn reused_work_keeps_bits() {
    // equations that write before they read: the poisoned work as it is
    assert_eq!(poison_effect(Tuned::<true, false>(Planted::new()), 0), (0, false));
    // equations that do not say so: the engine zeroes the work
    assert_eq!(poison_effect(Tuned::<false, false>(Planted::new()), 0), (0, false));
    assert_eq!(poison_effect(Tuned::<false, true>(Planted::new()), 0), (0, false));
}

/// Pass: a poisoned work with 3 aux series more than the equations declare reaches them with NAUX series (the
/// equations assert it) and gives every state bit of a new work: (0, false), REUSE_WORK set and unset.
#[test]
fn extra_aux_series_are_dropped() {
    assert_eq!(poison_effect(Tuned::<true, false>(Planted::new()), 3), (0, false));
    assert_eq!(poison_effect(Tuned::<false, false>(Planted::new()), 3), (0, false));
}

/// Pass (the control): with REUSE_WORK set, a read of an entry the recursion never writes sees the poison, so at
/// least one state bit differs from a new work's and some state is NaN.
#[test]
fn stale_read_sees_the_poison() {
    let (diff, nan) = poison_effect(Tuned::<true, true>(Planted::new()), 0);
    assert!(
        diff > 0 && nan,
        "the poison did not reach the states: {diff} bits differ"
    );
}
