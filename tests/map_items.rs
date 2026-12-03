//! The column maps' scheduling (`multishoot::jacobian::map_items`): one rayon task per item, so that a run of costly
//! items at the head of a slice, such as a block's centre columns, is shared among the threads.
//!
//! Pass: on a pool of 4 threads, of 64 items whose first two each wait up to 2 s for the other to start, the two are
//! in flight together, and the outputs are in item order. Control, which must fail: the same map with rayon's
//! default split (`map_items_by` with `usize::MAX`), whose first run of 8 items is one thread's, so the two costly
//! items run one after the other and never meet. The order check has its own controls: an output with two entries
//! exchanged, and one with an entry changed, must fail it.
use multishoot::jacobian::{map_items, map_items_by};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// whether `out` is `f` of each of `items`, in item order, with its controls: `out` with its first two entries
/// exchanged, and with its last entry changed, must fail the same check
fn check_order(items: &[usize], out: &[usize], f: impl Fn(usize) -> usize) {
    let in_order = |o: &[usize]| o.len() == items.len() && items.iter().zip(o).all(|(&i, &v)| f(i) == v);
    assert!(in_order(out), "outputs out of item order");
    let mut swapped = out.to_vec();
    swapped.swap(0, 1);
    let mut changed = out.to_vec();
    *changed.last_mut().unwrap() += 1;
    assert!(
        !in_order(&swapped),
        "control: the order check passed two outputs exchanged"
    );
    assert!(!in_order(&changed), "control: the order check passed a wrong output");
}

/// (whether items 0 and 1 of `items` were in flight together on a pool of 4 threads, the outputs 3 i), with runs of
/// at most `max_len` items (`None`: `map_items`)
fn costly_pair_meets(items: &[usize], max_len: Option<usize>) -> (bool, Vec<usize>) {
    let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
    let (in_flight, met) = (AtomicUsize::new(0), AtomicBool::new(false));
    let f = |&i: &usize| {
        if i < 2 {
            in_flight.fetch_add(1, Ordering::SeqCst);
            let t = Instant::now();
            while in_flight.load(Ordering::SeqCst) < 2 && t.elapsed() < Duration::from_secs(2) {
                std::thread::sleep(Duration::from_millis(1));
            }
            if in_flight.load(Ordering::SeqCst) >= 2 {
                met.store(true, Ordering::SeqCst);
            }
            in_flight.fetch_sub(1, Ordering::SeqCst);
        }
        3 * i
    };
    let out = pool.install(|| match max_len {
        None => map_items(items, true, f),
        Some(n) => map_items_by(items, true, n, f),
    });
    (met.load(Ordering::SeqCst), out)
}

#[test]
fn costly_items_at_the_head_run_together() {
    let items: Vec<usize> = (0..64).collect();
    let ((one, out), (runs, out_runs)) = (
        costly_pair_meets(&items, None),
        costly_pair_meets(&items, Some(usize::MAX)),
    );
    check_order(&items, &out, |i| 3 * i);
    check_order(&items, &out_runs, |i| 3 * i);
    println!("the two costly items in flight together: one task per item {one}; rayon's default runs {runs}");
    assert!(one, "map_items ran the two costly items one after the other");
    assert!(
        !runs,
        "control: rayon's default split ran them together, so the check cannot tell the two apart"
    );
}

#[test]
fn serial_map_keeps_item_order() {
    let items: Vec<usize> = (0..10).collect();
    check_order(&items, &map_items(&items, false, |&i| i * i), |i| i * i);
}
