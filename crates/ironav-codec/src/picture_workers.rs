//! Persistent workers for decoding independently scheduled pictures with ordered references.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, Builder};

type Job = Box<dyn FnOnce() + Send>;

struct Running<T> {
    done: Arc<AtomicBool>,
    // Receiving takes ownership of the slot. The wrapper preserves the decoders' Sync bounds.
    result: Mutex<Receiver<thread::Result<T>>>,
}

/// A bounded queue of pictures, joined in the order they were submitted. Each worker keeps its
/// thread and stack between pictures and exits when the decoder drops the sender.
pub(crate) struct PictureWorkers<T> {
    running: VecDeque<Running<T>>,
    workers: Vec<Sender<Job>>,
    next: usize,
    limit: usize,
    name: &'static str,
    stack_size: Option<usize>,
}

impl<T: Send + 'static> PictureWorkers<T> {
    pub(crate) fn new(limit: usize, name: &'static str, stack_size: Option<usize>) -> Self {
        Self { running: VecDeque::new(), workers: Vec::new(), next: 0, limit, name, stack_size }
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
        if worker == self.workers.len() {
            let (send, jobs) = mpsc::channel::<Job>();
            let mut thread = Builder::new().name(self.name.into());
            if let Some(bytes) = self.stack_size {
                thread = thread.stack_size(bytes);
            }
            thread.spawn(move || {
                while let Ok(job) = jobs.recv() {
                    job();
                }
            })?;
            self.workers.push(send);
        }
        let done = Arc::new(AtomicBool::new(false));
        let finished = done.clone();
        let (send, result) = mpsc::channel();
        let job = Box::new(move || {
            let value = std::panic::catch_unwind(std::panic::AssertUnwindSafe(decode));
            let _ = send.send(value);
            finished.store(true, Ordering::Release);
        });
        self.workers[worker].send(job).map_err(|_| std::io::Error::other("decoder worker stopped"))?;
        self.running.push_back(Running { done, result: Mutex::new(result) });
        self.next = (worker + 1) % self.limit;
        Ok(())
    }

    pub(crate) fn oldest_is_finished(&self) -> bool {
        self.running.front().is_some_and(|p| p.done.load(Ordering::Acquire))
    }

    pub(crate) fn join_oldest(&mut self) -> Option<Result<T, ()>> {
        let picture = self.running.pop_front()?;
        let result = picture.result.into_inner().unwrap_or_else(PoisonError::into_inner);
        Some(match result.recv() {
            Ok(Ok(value)) => Ok(value),
            Ok(Err(_)) | Err(_) => Err(()),
        })
    }
}
