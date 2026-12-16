//! Bounded CodecMem exchanges with optional reuse of idle model processes.

use super::{parse_observation, start_message, Event, In, Pending, SidecarConfig, Wants, EVENTS};
use crate::chunk::cancelled;
use crate::tools::Ctx;
use ironav_core::{Decoder, Error, ErrorCode, Result, StreamInfo};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::io::Write;
use std::ops::Range;
use std::sync::{
    mpsc::{sync_channel, TryRecvError},
    Arc, Mutex, MutexGuard, OnceLock, TryLockError,
};
use std::time::{Duration, Instant};

const POLL: Duration = Duration::from_millis(10);
const REAP_PERIOD: Duration = Duration::from_millis(200);
const RESULT_BYTES: usize = 1 << 20;

struct IdleModel {
    pending: Pending,
    expires: Instant,
    next_request: u64,
}

struct IdleDecoder {
    decoder: Box<dyn Decoder>,
    stream: StreamInfo,
    hwaccel: String,
    config: SidecarConfig,
    expires: Instant,
}

#[derive(Default)]
struct WarmSlot {
    model: Mutex<Option<IdleModel>>,
    decoder: Mutex<Option<IdleDecoder>>,
}

type Slot = Arc<WarmSlot>;
type Slots = Mutex<BTreeMap<&'static str, Slot>>;
static WARM_MODELS: OnceLock<Slots> = OnceLock::new();

fn warm_slot(name: &'static str, keep_warm: bool) -> Option<Slot> {
    let slots = if keep_warm {
        WARM_MODELS.get_or_init(|| {
            std::thread::spawn(|| loop {
                std::thread::sleep(REAP_PERIOD);
                reap_idle_workers(false);
            });
            Mutex::new(BTreeMap::new())
        })
    } else {
        WARM_MODELS.get()?
    };
    let mut slots = slots.lock().unwrap_or_else(|e| e.into_inner());
    if keep_warm {
        Some(slots.entry(name).or_default().clone())
    } else {
        slots.get(name).cloned()
    }
}

fn reap_idle_workers(all: bool) {
    let Some(slots) = WARM_MODELS.get() else {
        return;
    };
    let slots: Vec<_> = slots
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .values()
        .cloned()
        .collect();
    for slot in slots {
        if let Ok(mut idle) = slot.model.try_lock() {
            if all
                || idle
                    .as_ref()
                    .is_some_and(|model| model.expires <= Instant::now())
            {
                *idle = None;
            }
        }
        if let Ok(mut idle) = slot.decoder.try_lock() {
            if all
                || idle
                    .as_ref()
                    .is_some_and(|decoder| decoder.expires <= Instant::now())
            {
                *idle = None;
            }
        }
    }
}

/// Releases idle CodecMem sidecars and CUDA decoders when the front end exits.
pub fn shutdown_codecmem_workers() {
    reap_idle_workers(true);
}

fn acquire<'a>(slot: &'a WarmSlot, ctx: &Ctx) -> Result<MutexGuard<'a, Option<IdleModel>>> {
    loop {
        cancelled(ctx)?;
        match slot.model.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(TryLockError::Poisoned(e)) => return Ok(e.into_inner()),
            Err(TryLockError::WouldBlock) => std::thread::sleep(POLL),
        }
    }
}

pub(crate) fn take_cuda_decoder(
    name: &'static str,
    config: &SidecarConfig,
    stream: &StreamInfo,
    hwaccel: &str,
) -> Option<Box<dyn Decoder>> {
    let slot = warm_slot(name, false)?;
    let idle = slot
        .decoder
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()?;
    if config.keep_warm_seconds.is_some()
        && idle.expires > Instant::now()
        && &idle.config == config
        && &idle.stream == stream
        && idle.hwaccel == hwaccel
    {
        Some(idle.decoder)
    } else {
        None
    }
}

pub(crate) fn park_cuda_decoder(
    name: &'static str,
    config: &SidecarConfig,
    stream: &StreamInfo,
    hwaccel: &str,
    mut decoder: Box<dyn Decoder>,
) {
    let Some(seconds) = config.keep_warm_seconds else {
        return;
    };
    // Reset before caching so there are no decoded pictures or sample positions
    // left over from the earlier range. The driver and context stay loaded.
    if !decoder.reset() {
        return;
    }
    let idle = IdleDecoder {
        decoder,
        stream: stream.clone(),
        hwaccel: hwaccel.into(),
        config: config.clone(),
        expires: Instant::now() + Duration::from_secs_f64(seconds),
    };
    let slot = warm_slot(name, true).unwrap();
    let old = slot
        .decoder
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .replace(idle);
    drop(old);
}

pub(crate) fn run(
    name: &'static str,
    config: &SidecarConfig,
    stream: &StreamInfo,
    range: Range<f64>,
    memory: &Value,
    ctx: &Ctx,
) -> Result<Value> {
    cancelled(ctx)?;
    let keep_warm = config.keep_warm_seconds;
    let slot = warm_slot(name, keep_warm.is_some());
    // Keep the slot across startup and processing so overlapping agent requests
    // share one GPU model, and a cancelled waiter cannot take someone else's child.
    let mut lease = slot.as_ref().map(|slot| acquire(slot, ctx)).transpose()?;
    let idle = lease.as_mut().and_then(|slot| slot.take()).filter(|model| {
        keep_warm.is_some()
            && model.expires > Instant::now()
            && &model.pending.cfg == config
            && model
                .pending
                .shared
                .child
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .is_some_and(|child| matches!(child.try_wait(), Ok(None)))
    });
    let reused = idle.is_some();
    let (mut pending, sequence) = match idle {
        Some(model) => (model.pending, model.next_request),
        None => (
            Pending::start_with_cancel(name, config, false, ctx.cancel)?,
            1,
        ),
    };
    let Wants::CodecMem { persistent } = pending.wants else {
        return Err(
            Error::invalid_arg(format!("sidecar '{name}' did not request CodecMem"))
                .hint("its hello must include \"wants\": {\"codecmem\": {}}"),
        );
    };
    if reused {
        let (running, _) = pending.running.as_ref().unwrap();
        running
            .stderr
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }
    let request = (persistent && keep_warm.is_some()).then_some(sequence);
    let exchange = exchange(&mut pending, stream, range, memory, request, ctx);
    let mut result = match exchange {
        Err(mut e) if e.code == ErrorCode::Io => {
            pending.shared.stop();
            let (running, _) = pending.running.as_ref().unwrap();
            running.await_stderr(Duration::from_secs(2));
            let tail = running.tail();
            if !tail.is_empty() {
                e = e.hint(crate::untrusted::quoted(
                    "its error output ended with",
                    &tail,
                ));
            }
            return Err(e);
        }
        other => other?,
    };
    cancelled(ctx)?;
    if let (Some(mut slot), Some(seconds), Some(next_request)) =
        (lease, keep_warm, request.and_then(|id| id.checked_add(1)))
    {
        *slot = Some(IdleModel {
            pending,
            expires: Instant::now() + Duration::from_secs_f64(seconds),
            next_request,
        });
    }
    result["reused"] = json!(reused);
    Ok(result)
}

fn exchange(
    pending: &mut Pending,
    stream: &StreamInfo,
    range: Range<f64>,
    memory: &Value,
    request: Option<u64>,
    ctx: &Ctx,
) -> Result<Value> {
    let (running, pipes) = pending.running.as_mut().unwrap();
    let name = pending.name;
    let fail = |message: &str| Error::new(ErrorCode::Io, format!("sidecar '{name}' {message}"));
    let start = start_message(name, false, stream).to_string();
    let mut input = json!({ "op": "codecmem", "version": 1, "t": range.start, "t_end": range.end, "memory": memory });
    if let Some(id) = request {
        input["request_id"] = json!(id);
    }
    let input = input.to_string();
    let mut stdin = running
        .stdin
        .take()
        .ok_or_else(|| fail("has no input pipe"))?;
    let (sent, delivery) = sync_channel(1);
    std::thread::spawn(move || {
        let delivered = writeln!(stdin, "{start}\n{input}").and_then(|_| {
            if request.is_none() {
                writeln!(stdin, "{{\"op\":\"end\"}}")?;
            }
            stdin.flush()
        });
        let pipe = if request.is_some() {
            Some(stdin)
        } else {
            drop(stdin);
            None
        };
        let _ = sent.send(delivered.map(|_| pipe));
    });

    let mut deadline = Instant::now() + Duration::from_secs_f64(pending.cfg.hang_seconds);
    let (mut sent, mut ended, mut finished) = (false, false, false);
    let (mut observations, mut bytes, mut rejected) = (Vec::new(), 0, 0);
    loop {
        cancelled(ctx)?;
        if !sent {
            match delivery.try_recv() {
                Ok(Ok(stdin)) => {
                    running.stdin = stdin;
                    sent = true;
                    deadline = Instant::now() + Duration::from_secs_f64(pending.cfg.finish_seconds);
                }
                Err(TryRecvError::Empty) => {}
                _ => return Err(fail("closed its input during CodecMem delivery")),
            }
        }
        if let Ok(In::Gone { oversized, .. }) = pipes.rx.try_recv() {
            if oversized {
                return Err(fail("exceeded the observation line limit"));
            }
            ended = true;
        }
        // Gone is sent after the child reader queues the final observation.
        for _ in 0..EVENTS {
            let Ok(event) = pipes.erx.try_recv() else {
                break;
            };
            let v = match event {
                Event::Observe(v) => v,
                Event::CodecMemDone(_) if request.is_none() => continue,
                Event::CodecMemDone(id) if id == request && !finished => {
                    finished = true;
                    continue;
                }
                Event::CodecMemDone(_) => {
                    return Err(fail("sent an unexpected CodecMem completion"))
                }
                _ => continue,
            };
            if request.is_some_and(|id| v["request_id"].as_u64() != Some(id)) || finished {
                return Err(fail(
                    "sent an observation outside its active CodecMem request",
                ));
            }
            let Some(mut observation) = parse_observation(v, name, stream.index)
                .filter(|o| range.contains(&o.t) && o.t_end.is_none_or(|end| end <= range.end))
            else {
                rejected += 1;
                continue;
            };
            crate::untrusted::observation(&mut observation);
            let value = json!(observation);
            bytes += value.to_string().len();
            if observations.len() >= EVENTS || bytes > RESULT_BYTES {
                return Err(fail("exceeded the CodecMem observation budget"));
            }
            observations.push(value);
        }
        if sent && request.is_none() && ended {
            let mut child = pending
                .shared
                .child
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(status) = child.as_mut().unwrap().try_wait()? {
                if !status.success() {
                    return Err(fail(&format!("stopped ({status})")));
                }
                finished = true;
            }
        }
        if sent && finished {
            return Ok(json!({ "name": name, "observations": observations, "rejected": rejected }));
        }
        if ended && request.is_some() && !finished {
            return Err(fail("exited before completing its CodecMem request"));
        }
        if Instant::now() >= deadline {
            return Err(fail(if sent {
                "did not finish its CodecMem request in time"
            } else {
                "did not read its CodecMem input in time"
            }));
        }
        std::thread::sleep(POLL);
    }
}
