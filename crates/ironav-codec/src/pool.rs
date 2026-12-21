//! A few worker threads kept alive between calls, supporting multiple concurrent callers
//! (e.g. frame-parallel decoders fanning out tiles or postfilters simultaneously without spawning
//! transient OS threads).

use std::any::Any;
use std::collections::VecDeque;
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

/// The threads the machine runs at once (overridable via `IRONAV_POOL_THREADS`).
pub fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("IRONAV_POOL_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
    })
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Cache-line-isolated atomic counter to prevent cross-CCD false sharing between `next` and `done`.
#[repr(align(64))]
struct AlignedAtomic(AtomicUsize);

/// One call of `run`: `n` shares of work, taken in turn by whichever thread is free.
struct Job {
    /// The caller's closure, with its lifetime erased: `run` does not return until every share that
    /// started is done, and no thread calls it for a share it has not started.
    f: *const (dyn Fn(usize) + Sync),
    n: usize,
    next: AlignedAtomic,
    done: AlignedAtomic,
    finished: Mutex<bool>,
    finish: Condvar,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

// SAFETY: the only non-thread-safe field is `f`, a pointer to a closure that `run` requires to be `Sync`, so
// calling it through a shared reference from several threads is fine; and see above for its lifetime.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    /// Takes shares until none are left.
    fn work(&self) {
        loop {
            let i = self.next.0.fetch_add(1, Ordering::AcqRel);
            if i >= self.n {
                return;
            }
            // SAFETY: share `i` started, so `run` is still waiting for it (see `f`).
            let f = unsafe { &*self.f };
            if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(i))) {
                lock(&self.panic).get_or_insert(p);
            }
            if self.done.0.fetch_add(1, Ordering::AcqRel) + 1 == self.n {
                *lock(&self.finished) = true;
                self.finish.notify_all();
            }
        }
    }
}

struct Pool {
    /// FIFO queue of active jobs; multiple concurrent callers enqueue simultaneously.
    queue: Mutex<VecDeque<Arc<Job>>>,
    wake: Condvar,
}

fn pool() -> &'static Pool {
    static POOL: OnceLock<&'static Pool> = OnceLock::new();
    POOL.get_or_init(|| {
        let pool: &'static Pool = Box::leak(Box::new(Pool { queue: Mutex::new(VecDeque::new()), wake: Condvar::new() }));
        for _ in 1..threads() {
            let spawned = std::thread::Builder::new().name("ironav-pool".into()).spawn(move || {
                loop {
                    let job = {
                        let mut q = lock(&pool.queue);
                        loop {
                            while q.front().is_some_and(|j| j.next.0.load(Ordering::Relaxed) >= j.n) {
                                q.pop_front();
                            }
                            if let Some(j) = q.front() {
                                break Arc::clone(j);
                            }
                            q = pool.wake.wait(q).unwrap_or_else(PoisonError::into_inner);
                        }
                    };
                    job.work();
                }
            });
            if spawned.is_err() {
                break;
            }
        }
        pool
    })
}

/// Waits, when dropped, for every share of a job to finish, and removes it from the pool queue.
struct WaitForJob<'a> {
    job: &'a Arc<Job>,
    pool: &'static Pool,
}

impl Drop for WaitForJob<'_> {
    fn drop(&mut self) {
        if self.job.done.0.load(Ordering::Acquire) < self.job.n {
            for _ in 0..64 {
                std::hint::spin_loop();
                if self.job.done.0.load(Ordering::Acquire) >= self.job.n {
                    break;
                }
            }
        }
        if self.job.done.0.load(Ordering::Acquire) < self.job.n {
            let mut fin = lock(&self.job.finished);
            while !*fin {
                fin = self.job.finish.wait(fin).unwrap_or_else(PoisonError::into_inner);
            }
        }
        let mut q = lock(&self.pool.queue);
        if let Some(pos) = q.iter().position(|j| Arc::ptr_eq(j, self.job)) {
            q.remove(pos);
        }
    }
}

/// Calls `f(0)` to `f(n - 1)`, on up to `threads()` threads at once, and returns when all are done.
/// Multiple callers may call `run` concurrently without spawning extra OS threads.
/// A panic in `f` is raised here once the others have finished.
pub fn run(n: usize, f: impl Fn(usize) + Sync) {
    if n <= 1 {
        (0..n).for_each(f);
        return;
    }
    let pool = pool();
    let fr: &(dyn Fn(usize) + Sync) = &f;
    // SAFETY: see `Job::f`; the job is waited to completion and removed from the queue before return.
    let fp: *const (dyn Fn(usize) + Sync) = unsafe { std::mem::transmute::<&(dyn Fn(usize) + Sync), &'static (dyn Fn(usize) + Sync)>(fr) };
    let job = Arc::new(Job {
        f: fp,
        n,
        next: AlignedAtomic(AtomicUsize::new(0)),
        done: AlignedAtomic(AtomicUsize::new(0)),
        finished: Mutex::new(false),
        finish: Condvar::new(),
        panic: Mutex::new(None),
    });
    {
        let mut q = lock(&pool.queue);
        q.push_back(Arc::clone(&job));
    }
    if n >= threads() {
        pool.wake.notify_all();
    } else {
        for _ in 1..n {
            pool.wake.notify_one();
        }
    }
    // from here the closure is borrowed by other threads: whatever happens next, including a panic in this
    // thread, `run` does not return or unwind until every share is done and the job is out of the pool
    let wait = WaitForJob { job: &job, pool };
    job.work();
    drop(wait);
    let panicked = lock(&job.panic).take();
    if let Some(p) = panicked {
        resume_unwind(p);
    }
}

/// `f(0)` to `f(n - 1)` run by `run`, in a vector.
pub fn map<R: Send>(n: usize, f: impl Fn(usize) -> R + Sync) -> Vec<R> {
    let slots: Vec<Mutex<Option<R>>> = (0..n).map(|_| Mutex::new(None)).collect();
    run(n, |i| *lock(&slots[i]) = Some(f(i)));
    slots.into_iter().map(|s| s.into_inner().unwrap_or_else(PoisonError::into_inner).expect("a share did not run")).collect()
}

/// `f(i, item)` for each item (mutable slices, say) in turn by index, as `run`.
pub fn each<T: Send>(items: Vec<T>, f: impl Fn(usize, T) + Sync) {
    let n = items.len();
    let slots: Vec<Mutex<Option<T>>> = items.into_iter().map(|t| Mutex::new(Some(t))).collect();
    run(n, |i| {
        if let Some(t) = lock(&slots[i]).take() {
            f(i, t);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_share_runs_once_and_in_the_result_order() {
        for n in [0, 1, 2, 7, 64] {
            let out = map(n, |i| i * i);
            assert_eq!(out, (0..n).map(|i| i * i).collect::<Vec<_>>());
        }
        let hits = AtomicUsize::new(0);
        run(100, |_| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 100);
    }

    #[test]
    fn a_panic_in_a_share_is_raised_in_the_caller_and_the_pool_survives() {
        let r = catch_unwind(|| run(8, |i| assert_ne!(i, 5)));
        assert!(r.is_err());
        assert_eq!(map(4, |i| i), vec![0, 1, 2, 3]);
    }

    #[test]
    fn panics_in_any_share_leave_the_pool_usable_and_no_share_outlives_the_call() {
        // every share panics, or only the first, or only the last: the caller always gets the panic, and only
        // after the other shares have finished
        for bad in [None, Some(0), Some(7)] {
            for _ in 0..20 {
                let live = AtomicUsize::new(0);
                let r = catch_unwind(AssertUnwindSafe(|| {
                    run(8, |i| {
                        live.fetch_add(1, Ordering::SeqCst);
                        std::thread::sleep(std::time::Duration::from_micros(200));
                        live.fetch_sub(1, Ordering::SeqCst);
                        assert!(bad.is_some_and(|b| b != i), "share {i}");
                    })
                }));
                assert!(r.is_err());
                assert_eq!(live.load(Ordering::SeqCst), 0, "a share was still running when `run` unwound");
                assert_eq!(map(5, |i| i + 1), vec![1, 2, 3, 4, 5]);
            }
        }
    }

    #[test]
    fn callers_on_several_threads_at_once_all_finish() {
        let hs: Vec<_> = (0..4).map(|k| std::thread::spawn(move || (0..50).map(|r| map(9, |i| i + k + r).iter().sum::<usize>()).sum::<usize>())).collect();
        for (k, h) in hs.into_iter().enumerate() {
            let want: usize = (0..50).map(|r| (0..9).map(|i| i + k + r).sum::<usize>()).sum();
            assert_eq!(h.join().unwrap(), want);
        }
    }
}
