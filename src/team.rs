//! A fork-join team for short parallel phases: helper threads that spin for a bounded time after a job and then park,
//! so that a phase of a few hundred microseconds is not paid for in thread wakeups (a pool that parks at once, such as
//! rayon's, can cost a wakeup of the order of 100 us per fork-join). Each [`Team::run`] is a barrier: the caller runs
//! jobs beside the helpers and returns when every job is done. The team computes nothing itself, so a job's result does
//! not depend on the thread that ran it, and [`Slots`] holds one result per job.
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering::*};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// bits of the job count and of the taken count in `Shared::state`; the generation sits above them
const NB: u32 = 20;

/// how long an idle helper spins before it parks, by default
pub const SPIN: Duration = Duration::from_micros(300);

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    /// generation << 2 NB | jobs << NB | jobs taken
    state: AtomicU64,
    done: AtomicUsize,
    job: UnsafeCell<Option<Job>>,
    stop: AtomicBool,
    panicked: AtomicBool,
    parked: AtomicUsize,
    lock: Mutex<()>,
    cv: Condvar,
    spin: Duration,
}

// `job` is written only by `Team::run` before it publishes `state`, and read after a job is taken from that state
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

/// A team of helper threads beside the caller ([`Team::run`]); dropping it stops and joins them
pub struct Team {
    sh: Arc<Shared>,
    gen: u64,
    handles: Vec<std::thread::JoinHandle<()>>,
}

/// a job index of the current generation not yet taken, if any
fn take(sh: &Shared) -> Option<usize> {
    let mut v = sh.state.load(Acquire);
    loop {
        let (n, t) = ((v >> NB) & ((1 << NB) - 1), v & ((1 << NB) - 1));
        if t >= n {
            return None;
        }
        match sh.state.compare_exchange_weak(v, v + 1, AcqRel, Acquire) {
            Ok(_) => return Some(t as usize),
            Err(x) => v = x,
        }
    }
}

fn has_work(sh: &Shared) -> bool {
    let v = sh.state.load(SeqCst);
    ((v >> NB) & ((1 << NB) - 1)) > (v & ((1 << NB) - 1))
}

fn run_one(sh: &Shared, i: usize) {
    // SAFETY: `run` keeps the closure alive until `done` reaches the job count, and `i` was taken from this generation
    let f = unsafe { (*sh.job.get()).expect("team job") };
    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| unsafe { (*f)(i) })) {
        sh.panicked.store(true, Relaxed);
        // a payload whose drop panics must not unwind past the count below, nor may the payload of that panic,
        // which is forgotten rather than dropped
        if let Err(again) = catch_unwind(AssertUnwindSafe(move || drop(payload))) {
            std::mem::forget(again);
        }
    }
    sh.done.fetch_add(1, Release);
}

fn worker(sh: Arc<Shared>) {
    let mut idle = Instant::now();
    let mut spins = 0u32;
    loop {
        if sh.stop.load(Relaxed) {
            return;
        }
        if let Some(i) = take(&sh) {
            run_one(&sh, i);
            idle = Instant::now();
            spins = 0;
            continue;
        }
        std::hint::spin_loop();
        spins = spins.wrapping_add(1);
        if spins.is_multiple_of(64) && idle.elapsed() > sh.spin {
            let mut g = sh.lock.lock().unwrap();
            sh.parked.fetch_add(1, SeqCst);
            while !has_work(&sh) && !sh.stop.load(SeqCst) {
                g = sh.cv.wait(g).unwrap();
            }
            sh.parked.fetch_sub(1, SeqCst);
            drop(g);
            idle = Instant::now();
            spins = 0;
        }
    }
}

impl Team {
    /// a team of `helpers` threads beside the caller, each spinning [`SPIN`] after its last job before it parks
    pub fn new(helpers: usize) -> Team {
        Team::with_spin(helpers, SPIN)
    }

    /// a team of `helpers` threads beside the caller, each spinning `spin` after its last job before it parks
    pub fn with_spin(helpers: usize, spin: Duration) -> Team {
        let sh = Arc::new(Shared {
            state: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            stop: AtomicBool::new(false),
            panicked: AtomicBool::new(false),
            parked: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            spin,
        });
        // the team exists before its helpers, so a spawn that fails drops it and stops the helpers already started
        let mut team = Team {
            sh,
            gen: 0,
            handles: Vec::with_capacity(helpers),
        };
        for i in 0..helpers {
            let s = team.sh.clone();
            let h = std::thread::Builder::new()
                .name(format!("multishoot-team-{i}"))
                .stack_size(64 << 20)
                .spawn(move || worker(s))
                .expect("team thread");
            team.handles.push(h);
        }
        team
    }

    /// the threads that run jobs, the caller included
    pub fn threads(&self) -> usize {
        self.handles.len() + 1
    }

    /// f(0), ..., f(n - 1) on the team's threads and the caller's, returning when all are done. A job that panics
    /// does not stop the others; `run` panics once they are all done.
    pub fn run(&mut self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        assert!(n < (1 << NB), "team: too many jobs");
        if n == 0 {
            return;
        }
        let sh = &*self.sh;
        sh.done.store(0, Relaxed);
        // SAFETY: the closure outlives this call, which waits for every job before it returns
        unsafe { *sh.job.get() = Some(std::mem::transmute::<&(dyn Fn(usize) + Sync), Job>(f)) };
        self.gen += 1;
        sh.state.store((self.gen << (2 * NB)) | ((n as u64) << NB), SeqCst);
        if sh.parked.load(SeqCst) > 0 {
            let _g = sh.lock.lock().unwrap();
            sh.cv.notify_all();
        }
        while let Some(i) = take(sh) {
            run_one(sh, i);
        }
        let mut spins = 0u32;
        while sh.done.load(Acquire) < n {
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins.is_multiple_of(4096) {
                std::thread::yield_now();
            }
        }
        if sh.panicked.swap(false, Relaxed) {
            panic!("a team job panicked");
        }
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        self.sh.stop.store(true, SeqCst);
        {
            let _g = self.sh.lock.lock().unwrap();
            self.sh.cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// The results of a team's jobs, one slot per job: slot i is written by job i alone during a [`Team::run`] and read
/// after it returns
pub struct Slots<T>(Vec<UnsafeCell<T>>);

// each slot is written by one job and read after the `run` that wrote it returns (the contract of `set` and `get`)
unsafe impl<T: Send> Sync for Slots<T> {}

impl<T: Copy> Slots<T> {
    /// n slots, each holding `fill`
    pub fn new(n: usize, fill: T) -> Self {
        Slots((0..n).map(|_| UnsafeCell::new(fill)).collect())
    }

    /// the number of slots
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// whether there are no slots
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Write slot i.
    ///
    /// # Safety
    ///
    /// No other thread reads or writes slot i at the same time: within a [`Team::run`], only job i touches it.
    pub unsafe fn set(&self, i: usize, v: T) {
        unsafe { *self.0[i].get() = v };
    }

    /// Read slot i.
    ///
    /// # Safety
    ///
    /// No other thread writes slot i at the same time: read it in job i, or after the run that wrote it returns.
    pub unsafe fn get(&self, i: usize) -> T {
        unsafe { *self.0[i].get() }
    }

    /// the slots' values, after the runs that wrote them have returned (the exclusive borrow rules out a run)
    pub fn to_vec(&mut self) -> Vec<T> {
        self.0.iter_mut().map(|c| *c.get_mut()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;

    /// how many times each of the first n jobs ran in one run of a job that counts them, on `t`
    fn counts(t: &mut Team, n: usize, skip: Option<usize>) -> Vec<u32> {
        let hits: Vec<AtomicU32> = (0..n).map(|_| AtomicU32::new(0)).collect();
        t.run(n, &|i| {
            if Some(i) != skip {
                hits[i].fetch_add(1, Relaxed);
            }
        });
        hits.iter().map(|h| h.load(Relaxed)).collect()
    }

    /// Pass, written before the first run: in 400 runs of 1 to 37 jobs on a team of three helpers that parks between
    /// some of them (2 ms pauses, far past the spin), every job runs exactly once. The control: a run whose job 5 does
    /// nothing is seen by the same count.
    #[test]
    fn every_job_runs_once() {
        let mut t = Team::new(3);
        assert_eq!(t.threads(), 4);
        for round in 0..400usize {
            let n = 1 + round % 37;
            let c = counts(&mut t, n, None);
            assert!(c.iter().all(|&k| k == 1), "round {round}: {c:?}");
            if round % 50 == 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        let c = counts(&mut t, 8, Some(5));
        assert!(c.iter().any(|&k| k != 1), "control did not fire: {c:?}");
    }

    /// Pass, written before the first run: slot i holds job i's value i^2 after a run of 50 jobs on a team of two
    /// helpers with no spin (each parks at once). The control: the same jobs with job 7 writing slot 7 one off is seen.
    #[test]
    fn slots_hold_each_jobs_result() {
        let mut t = Team::with_spin(2, Duration::ZERO);
        let check = |t: &mut Team, wrong: Option<usize>| -> bool {
            let mut out = Slots::new(50, 0u64);
            // SAFETY: job i writes slot i alone
            t.run(50, &|i| unsafe {
                out.set(i, (i * i) as u64 + u64::from(Some(i) == wrong))
            });
            out.to_vec().iter().enumerate().all(|(i, &v)| v == (i * i) as u64)
        };
        assert!(check(&mut t, None), "a slot is wrong");
        assert!(!check(&mut t, Some(7)), "control did not fire");
    }

    /// Pass, written before the first run: a run whose job 3 panics panics itself, after the other jobs ran, and the
    /// team runs the next run's jobs once each. The control: the same run without the panic returns.
    #[test]
    fn a_panicking_job_panics_the_run() {
        let mut t = Team::new(2);
        let ran = AtomicU32::new(0);
        let r = catch_unwind(AssertUnwindSafe(|| {
            t.run(10, &|i| {
                ran.fetch_add(1, Relaxed);
                assert!(i != 3, "job 3");
            })
        }));
        assert!(r.is_err(), "the run did not panic");
        assert_eq!(ran.load(Relaxed), 10, "a job did not run");
        let c = counts(&mut t, 12, None);
        assert!(c.iter().all(|&k| k == 1), "the team is broken after a panic: {c:?}");
        let ok = catch_unwind(AssertUnwindSafe(|| t.run(10, &|_| {})));
        assert!(ok.is_ok(), "control: a run without a panic panicked");
    }

    /// a panic payload whose drop panics
    struct DropPanics;

    impl Drop for DropPanics {
        fn drop(&mut self) {
            panic!("the payload's drop");
        }
    }

    /// a panic payload whose drop panics with another of its kind, whose drop would do the same
    struct Cascade;

    impl Drop for Cascade {
        fn drop(&mut self) {
            std::panic::panic_any(Cascade);
        }
    }

    /// A run of 64 jobs on two spinning helpers in which each job run on a helper panics with `make()` (a job on the
    /// caller waits, at most 5 s, until a helper has taken one, so that helpers run some even when they start late),
    /// then a run of 12 jobs: whether the first panicked, its jobs run on a helper and the second's counts, or a
    /// failure if the first did not return within 30 s
    fn run_with_payload<P: std::any::Any + Send>(make: fn() -> P) -> (bool, u32, Vec<u32>) {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut t = Team::new(2);
            let on_helper = AtomicU32::new(0);
            let r = catch_unwind(AssertUnwindSafe(|| {
                t.run(64, &|_| {
                    if std::thread::current()
                        .name()
                        .is_some_and(|n| n.starts_with("multishoot-team-"))
                    {
                        on_helper.fetch_add(1, Relaxed);
                        std::panic::panic_any(make());
                    }
                    let t0 = Instant::now();
                    while on_helper.load(Relaxed) == 0 && t0.elapsed() < Duration::from_secs(5) {
                        std::thread::yield_now();
                    }
                })
            }));
            let c = counts(&mut t, 12, None);
            let _ = tx.send((r.is_err(), on_helper.load(Relaxed), c));
        });
        rx.recv_timeout(Duration::from_secs(30))
            .expect("the run did not return")
    }

    /// Pass, written before the first run: in `run_with_payload` with a payload whose drop panics, the run panics within
    /// 30 s, once every job is done, and the team then runs 12 jobs once each. A helper that let the payload's drop
    /// unwind would die before counting its job, and the run would wait for it forever (checked by hand: with the
    /// payload dropped outside `catch_unwind`, this test times out).
    #[test]
    fn a_payload_that_panics_on_drop_does_not_stop_the_run() {
        let (panicked, on_helper, c) = run_with_payload(|| DropPanics);
        assert!(on_helper > 0, "no job ran on a helper");
        assert!(panicked, "the run did not panic");
        assert!(c.iter().all(|&k| k == 1), "the team is broken after the panic: {c:?}");
    }

    /// Pass, written before the first run: the same with a payload whose drop panics with a payload of the same kind,
    /// which the team forgets. A helper that dropped that second payload would panic again outside `catch_unwind`
    /// and die before counting its job (checked by hand: with the second payload dropped, this test times out).
    #[test]
    fn a_payload_whose_drop_panics_again_does_not_stop_the_run() {
        let (panicked, on_helper, c) = run_with_payload(|| Cascade);
        assert!(on_helper > 0, "no job ran on a helper");
        assert!(panicked, "the run did not panic");
        assert!(c.iter().all(|&k| k == 1), "the team is broken after the panic: {c:?}");
    }
}
