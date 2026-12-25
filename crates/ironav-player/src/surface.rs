//! Video whose decoder draws on the screen itself (Android's MediaCodec on a window). The decoding thread also
//! decides when each picture is due; the pictures never reach the rest of the program.

use crate::disposable::Disposable;
use crate::pipeline::{demuxer_for, poll, Spawned, Wake};
use crate::{Cmd, Inner, SeekMode};
use ironav_core::{ColorInfo, Demuxer, Packet, Result, StreamInfo};
use ironav_hwaccel::{SurfaceDecoder, SurfaceOutput};
use std::sync::atomic::Ordering;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// The video a decoder is made for, and what the container says about showing it.
pub struct SurfaceStream<'a> {
    pub stream: &'a StreamInfo,
    pub color: Option<ColorInfo>,
    /// Degrees clockwise to turn the pictures.
    pub rotation: u16,
}

/// Makes a decoder that draws on one particular surface.
pub type SurfaceFactory = Box<dyn Fn(&SurfaceStream) -> Result<Box<dyn SurfaceDecoder>> + Send>;

/// How early a picture is handed to the display, which holds it until it is due.
const EARLY: f64 = 0.04;
/// A picture later than this is left out, if its successor can make up for it.
const LATE: f64 = 0.03;
/// But one is shown at least this often, so a decoder that cannot keep up still shows movement.
const LONGEST_GAP: f64 = 0.1;
/// While pictures come late, those due sooner than this are not worth decoding if no other picture needs them.
const AHEAD: f64 = 0.1;
/// This far behind, decoding goes on at a later keyframe if there is one. Looking for it takes reading, so it is not
/// done more often than `LOOK_AGAIN`, doubled each time there was none.
const FAR_BEHIND: f64 = 1.0;
const LOOK_AGAIN: Duration = Duration::from_secs(1);

pub(crate) fn spawn(inner: Arc<Inner>, path: String, stream: StreamInfo, dec: Box<dyn SurfaceDecoder>, demux: Option<Box<dyn Demuxer>>, start: f64) -> Spawned {
    let (tx, rx) = channel();
    let h = std::thread::Builder::new().name("ironav-video".into()).spawn(move || {
        if let Err(e) = run(&inner, &path, &stream, dec, demux, start, &rx) {
            inner.fail(e);
        }
    });
    (tx, h.expect("spawn video thread"))
}

/// A picture the decoder holds, and its media time.
#[derive(Clone, Copy)]
struct Ready {
    id: usize,
    time: f64,
}

/// Where decoding is since the last seek.
struct Run {
    gen: u64,
    /// Show the last picture at or before this time first.
    target: Option<f64>,
    /// The newest picture before the target.
    held: Option<Ready>,
    /// The picture to show next.
    next: Option<Ready>,
    packet: Option<Packet>,
    /// The last packet has been read, and the decoder told so.
    read_all: bool,
    told: bool,
    ended: bool,
    last_shown: Option<f64>,
    /// A keyframe seek has shown its picture. While paused nothing more is decoded.
    keyframe_only: bool,
    /// The last picture came too late to show.
    late: bool,
    /// After a jump to a keyframe at this time, pictures before it lack what they refer to.
    jumped: Option<i64>,
}

impl Run {
    fn new(gen: u64, target: Option<f64>, keyframe_only: bool) -> Self {
        Self { gen, target, held: None, next: None, packet: None, read_all: false, told: false, ended: false, last_shown: None, keyframe_only, late: false, jumped: None }
    }

    /// Sorts a picture that came out of the decoder. The first one past the target shows that the held one is it.
    fn take(&mut self, p: Ready, dec: &mut dyn SurfaceDecoder) -> Result<()> {
        if self.target.is_some_and(|t| p.time <= t + 1e-6) {
            if let Some(old) = self.held.replace(p) {
                dec.drop_picture(old.id)?;
            }
            return Ok(());
        }
        self.target = None;
        self.next = Some(p);
        Ok(())
    }

    /// The picture whose turn it is.
    fn front(&self) -> Option<Ready> {
        if self.target.is_some() && !self.ended { None } else { self.held.or(self.next) }
    }

    fn pop(&mut self) {
        if self.held.take().is_none() {
            self.next = None;
        }
    }
}

impl Inner {
    /// Counts pictures that will not be shown.
    fn skipped(&self, gen: u64, count: u64) {
        let mut q = self.video.lock().unwrap();
        if q.gen == gen {
            q.skipped += count;
        }
    }
}

fn run(inner: &Inner, path: &str, stream: &StreamInfo, dec: Box<dyn SurfaceDecoder>, demux: Option<Box<dyn Demuxer>>, start: f64, rx: &Receiver<Cmd>) -> Result<()> {
    let tick = stream.time_base.as_f64();
    let mut demux = demuxer_for(path, stream, demux)?;
    let mut dec = Some(dec);
    let mut seek = (start > 0.0).then_some(start);
    let mut run = Run::new(1, seek, false);
    let mut disposable = Disposable::new(stream.codec);
    let mut look_at = Instant::now();
    let mut look_again = LOOK_AGAIN;
    loop {
        if inner.shutdown.load(Ordering::SeqCst) {
            return Ok(());
        }
        // read before looking at anything, so a ring after this point is not missed
        let seen = inner.video_bell.count();
        match poll(rx) {
            Wake::Cmd(Cmd::Stop) | Wake::Closed => return Ok(()),
            Wake::Cmd(Cmd::Seek { to, gen, mode, .. }) => {
                seek = Some(to);
                run = Run::new(gen, (mode == SeekMode::Accurate).then_some(to), mode == SeekMode::Keyframe);
                continue;
            }
            Wake::Cmd(Cmd::Surface { new, done }) => {
                // the old decoder lets go of its surface before the new one takes one
                drop(dec.take());
                drop(done);
                dec = new.map(|make| make(&SurfaceStream { stream, color: demux.color_info(stream.index), rotation: demux.rotation(stream.index) })).transpose()?;
                // the seek that follows starts the new decoder at a keyframe
                run = Run::new(0, None, false);
                continue;
            }
            Wake::Nothing => {}
        }
        // No surface, or no position yet for a new one.
        let Some(dec) = dec.as_deref_mut().filter(|_| run.gen != 0) else {
            inner.video_bell.wait(seen, Duration::from_millis(250));
            continue;
        };
        if let Some(to) = seek.take() {
            demux.seek(to)?;
            dec.reset()?;
        }
        inner.update();
        let (playing, running) = {
            let c = inner.clock.lock().unwrap();
            (c.playing, c.running)
        };
        let parked = run.keyframe_only && run.last_shown.is_some() && !playing;

        let mut idle = true;
        if !run.told && !parked {
            if run.packet.is_none() && !run.read_all {
                run.packet = demux.read_packet()?;
                run.read_all = run.packet.is_none();
                if let Some(p) = &run.packet {
                    let time = p.pts as f64 * tick;
                    let spare = disposable.is(&p.data);
                    let position = if running && run.late { inner.position_locked(&inner.clock.lock().unwrap()) } else { f64::NEG_INFINITY };
                    let lacks = run.jumped.is_some_and(|k| p.pts < k);
                    run.jumped = run.jumped.filter(|_| lacks || p.pts == run.jumped.unwrap_or(0));
                    // On the way to a target, all but the last picture before it are for reference only.
                    let passed = run.target.is_some_and(|t| p.duration > 0 && time + p.duration as f64 * tick <= t);
                    if lacks || spare && (passed || time < position + AHEAD) {
                        if run.target.is_none() {
                            inner.skipped(run.gen, 1);
                        }
                        demux.recycle_packet(run.packet.take().unwrap().data);
                        continue;
                    }
                    if position - time > FAR_BEHIND && Instant::now() >= look_at {
                        let (pts, count) = (p.pts, |to: f64| ((to - time) / inner.frame_duration).round().max(0.0) as u64);
                        demux.seek(position + AHEAD)?;
                        run.packet = demux.read_packet()?;
                        if let Some(key) = run.packet.as_ref().filter(|k| k.pts > pts) {
                            inner.skipped(run.gen, count(key.pts as f64 * tick));
                            run.jumped = Some(key.pts);
                            look_again = LOOK_AGAIN;
                        } else {
                            // back to where it was
                            while run.packet.as_ref().is_some_and(|q| q.pts != pts) {
                                demux.recycle_packet(run.packet.take().unwrap().data);
                                run.packet = demux.read_packet()?;
                            }
                            run.read_all = run.packet.is_none();
                            look_again *= 2;
                        }
                        look_at = Instant::now() + look_again;
                    }
                }
            }
            let taken = match &run.packet {
                Some(p) => dec.feed(p)?,
                None => dec.finish()?,
            };
            if taken {
                idle = false;
                if let Some(p) = run.packet.take() {
                    demux.recycle_packet(p.data);
                } else {
                    run.told = true;
                }
            }
        }

        if run.next.is_none() && !run.ended && !parked {
            // While pictures are wanted, waiting for the decoder is all there is to do.
            let wait = if idle && run.front().is_none() { Duration::from_millis(5) } else { Duration::ZERO };
            match dec.poll(wait)? {
                SurfaceOutput::Picture { id, pts } => run.take(Ready { id, time: pts as f64 * tick }, dec)?,
                SurfaceOutput::End => {
                    run.ended = true;
                    let last = run.held.map(|p| p.time).or(run.last_shown).unwrap_or(start);
                    let mut q = inner.video.lock().unwrap();
                    if q.gen == run.gen {
                        q.ended = true;
                        q.ready = true;
                        q.end_time = last + inner.frame_duration;
                    }
                }
                SurfaceOutput::Nothing => {}
            }
            idle = false;
        }

        let Some(p) = run.front() else {
            if idle || run.ended {
                inner.video_bell.wait(seen, Duration::from_millis(if run.ended || parked { 250 } else { 5 }));
            }
            continue;
        };
        let due = match run.last_shown {
            // The first picture after a seek shows at once, also when paused.
            None => 0.0,
            Some(_) if !running => {
                // Paused, or the sound is not ready: `inner.update` starts the clock when it is.
                inner.video_bell.wait(seen, Duration::from_millis(if playing { 5 } else { 250 }));
                continue;
            }
            Some(_) => {
                let c = inner.clock.lock().unwrap();
                (p.time - inner.position_locked(&c)) / c.rate.abs()
            }
        };
        if due > EARLY {
            if idle {
                inner.video_bell.wait(seen, Duration::from_secs_f64((due - EARLY / 2.0).clamp(0.001, if run.told { 0.25 } else { 0.01 })));
            }
            continue;
        }
        run.pop();
        run.late = due < -LATE;
        let gap = run.last_shown.map_or(f64::INFINITY, |t| (p.time - t).abs());
        let skip = run.late && gap < LONGEST_GAP && !run.ended;
        if skip {
            dec.drop_picture(p.id)?;
        } else {
            dec.show(p.id, Duration::from_secs_f64(due.max(0.0)))?;
            run.last_shown = Some(p.time);
        }
        let mut q = inner.video.lock().unwrap();
        if q.gen == run.gen {
            q.ready = true;
            if skip {
                q.skipped += 1;
            } else {
                q.shown += 1;
            }
            if run.ended {
                q.end_time = q.end_time.max(p.time + inner.frame_duration);
            }
        }
    }
}
