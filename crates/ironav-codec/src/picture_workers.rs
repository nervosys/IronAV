//! Persistent workers for decoding independently scheduled pictures with ordered references.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::{self, Builder};

type Job<T> = Box<dyn FnOnce() -> T + Send>;

enum SlotState<T> {
    Idle,
    Running(Job<T>),
    Done(thread::Result<T>),
    Closed,
}

struct WorkerSlot<T> {
    done: AtomicBool,
    state: Mutex<SlotState<T>>,
    cv: Condvar,
}

impl<T> WorkerSlot<T> {
    fn new() -> Self {
        Self {
            done: AtomicBool::new(false),
            state: Mutex::new(SlotState::Idle),
            cv: Condvar::new(),
        }
    }
}

/// A bounded queue of pictures, joined in the order they were submitted. Each worker keeps its
/// thread, stack, and reusable synchronization slot between pictures and exits when dropped.
pub(crate) struct PictureWorkers<T> {
    running: VecDeque<usize>,
    slots: Vec<Arc<WorkerSlot<T>>>,
    next: usize,
    limit: usize,
    name: &'static str,
    stack_size: Option<usize>,
}

impl<T: Send + 'static> PictureWorkers<T> {
    pub(crate) fn new(limit: usize, name: &'static str, stack_size: Option<usize>) -> Self {
        Self {
            running: VecDeque::with_capacity(limit),
            slots: Vec::with_capacity(limit),
            next: 0,
            limit,
            name,
            stack_size,
        }
    }

    pub(crate) fn len(&self) -> usize {
        self.running.len()
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.running.is_empty()
    }

    pub(crate) fn start(&mut self, decode: impl FnOnce() -> T + Send + 'static) -> std::io::Result<()> {
        // FIFO joins free the same worker that round-robin submission will use next.
        debug_assert!(self.len() < self.limit);
        let worker = self.next;
        if worker == self.slots.len() {
            let slot = Arc::new(WorkerSlot::new());
            let worker_slot = Arc::clone(&slot);
            let mut thread = Builder::new().name(self.name.into());
            if let Some(bytes) = self.stack_size {
                thread = thread.stack_size(bytes);
            }
            thread.spawn(move || {
                loop {
                    let job = {
                        let mut g = worker_slot.state.lock().unwrap_or_else(PoisonError::into_inner);
                        loop {
                            match std::mem::replace(&mut *g, SlotState::Idle) {
                                SlotState::Running(job) => break job,
                                SlotState::Closed => {
                                    *g = SlotState::Closed;
                                    return;
                                }
                                other => {
                                    *g = other;
                                    g = worker_slot.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
                                }
                            }
                        }
                    };
                    let value = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    let mut g = worker_slot.state.lock().unwrap_or_else(PoisonError::into_inner);
                    if matches!(*g, SlotState::Closed) {
                        return;
                    }
                    *g = SlotState::Done(value);
                    worker_slot.done.store(true, Ordering::Release);
                    worker_slot.cv.notify_one();
                }
            })?;
            self.slots.push(slot);
        }

        let slot = &self.slots[worker];
        let mut g = slot.state.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*g, SlotState::Closed) {
            return Err(std::io::Error::other("decoder worker stopped"));
        }
        slot.done.store(false, Ordering::Relaxed);
        *g = SlotState::Running(Box::new(decode));
        slot.cv.notify_one();
        drop(g);

        self.running.push_back(worker);
        self.next = (worker + 1) % self.limit;
        Ok(())
    }

    pub(crate) fn oldest_is_finished(&self) -> bool {
        self.running.front().is_some_and(|&w| self.slots[w].done.load(Ordering::Acquire))
    }

    pub(crate) fn join_oldest(&mut self) -> Option<Result<T, ()>> {
        let worker = self.running.pop_front()?;
        let slot = &self.slots[worker];
        if !slot.done.load(Ordering::Acquire) {
            for _ in 0..64 {
                std::hint::spin_loop();
                if slot.done.load(Ordering::Acquire) {
                    break;
                }
            }
        }
        let mut g = slot.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            match std::mem::replace(&mut *g, SlotState::Idle) {
                SlotState::Done(Ok(value)) => {
                    slot.done.store(false, Ordering::Relaxed);
                    return Some(Ok(value));
                }
                SlotState::Done(Err(_)) => {
                    slot.done.store(false, Ordering::Relaxed);
                    return Some(Err(()));
                }
                SlotState::Closed => {
                    *g = SlotState::Closed;
                    return Some(Err(()));
                }
                other => {
                    *g = other;
                    g = slot.cv.wait(g).unwrap_or_else(PoisonError::into_inner);
                }
            }
        }
    }
}

impl<T> Drop for PictureWorkers<T> {
    fn drop(&mut self) {
        for slot in &self.slots {
            let mut g = slot.state.lock().unwrap_or_else(PoisonError::into_inner);
            *g = SlotState::Closed;
            slot.cv.notify_one();
        }
    }
}
