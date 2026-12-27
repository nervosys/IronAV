//! Video decoding with Apple's VideoToolbox, part of iOS and macOS. Pictures are copied out as planar ones like those
//! of every other decoder.

use crate::reorder::{ParameterSets, Parts, Reorder};
use ironav_core::{CodecId, ColorInfo, Decoder, Error, ErrorCode, Frame, Packet, PixelFormat, Result, VideoFrame};
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::ptr::{self, NonNull};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

pub const DECODE_CODECS: &[CodecId] = &[CodecId::H264, CodecId::Hevc];

type Ref = *const c_void;
type Status = i32;

#[repr(C)]
#[derive(Clone, Copy)]
struct Time {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

#[repr(C)]
struct OutputCallback {
    call: extern "C" fn(*mut c_void, *mut c_void, Status, u32, Ref, Time, Time),
    context: *mut c_void,
}

/// `CFDictionaryKeyCallBacks` and `CFDictionaryValueCallBacks`, only passed on.
#[repr(C)]
struct Callbacks {
    _opaque: [u8; 0],
}

#[link(name = "CoreFoundation", kind = "framework")]
extern "C" {
    static kCFTypeDictionaryKeyCallBacks: Callbacks;
    static kCFTypeDictionaryValueCallBacks: Callbacks;
    static kCFBooleanTrue: Ref;
    fn CFRelease(v: Ref);
    fn CFRetain(v: Ref) -> Ref;
    fn CFNumberCreate(allocator: Ref, kind: isize, value: *const c_void) -> Ref;
    fn CFDictionaryCreate(allocator: Ref, keys: *const Ref, values: *const Ref, count: isize, on_keys: *const Callbacks, on_values: *const Callbacks) -> Ref;
}

#[link(name = "CoreMedia", kind = "framework")]
extern "C" {
    static kCMFormatDescriptionExtension_FullRangeVideo: Ref;
    static kCMFormatDescriptionExtension_ColorPrimaries: Ref;
    static kCMFormatDescriptionExtension_TransferFunction: Ref;
    static kCMFormatDescriptionExtension_YCbCrMatrix: Ref;
    fn CMFormatDescriptionGetExtension(format: Ref, key: Ref) -> Ref;
    fn CMVideoFormatDescriptionCreateFromH264ParameterSets(allocator: Ref, count: usize, sets: *const *const u8, sizes: *const usize, length_size: c_int, out: *mut Ref) -> Status;
    fn CMVideoFormatDescriptionCreateFromHEVCParameterSets(allocator: Ref, count: usize, sets: *const *const u8, sizes: *const usize, length_size: c_int, extensions: Ref, out: *mut Ref) -> Status;
    fn CMBlockBufferCreateWithMemoryBlock(allocator: Ref, memory: *mut c_void, len: usize, block_allocator: Ref, source: Ref, offset: usize, data_len: usize, flags: u32, out: *mut Ref) -> Status;
    fn CMBlockBufferReplaceDataBytes(from: *const c_void, buffer: Ref, offset: usize, len: usize) -> Status;
    fn CMSampleBufferCreateReady(allocator: Ref, data: Ref, format: Ref, samples: isize, timings: isize, timing: *const c_void, sizes: isize, size: *const usize, out: *mut Ref) -> Status;
}

#[link(name = "CoreVideo", kind = "framework")]
extern "C" {
    static kCVPixelBufferPixelFormatTypeKey: Ref;
    fn CVPixelBufferLockBaseAddress(buffer: Ref, flags: u64) -> i32;
    fn CVPixelBufferUnlockBaseAddress(buffer: Ref, flags: u64) -> i32;
    fn CVPixelBufferGetWidth(buffer: Ref) -> usize;
    fn CVPixelBufferGetHeight(buffer: Ref) -> usize;
    fn CVPixelBufferGetBaseAddressOfPlane(buffer: Ref, plane: usize) -> *const u8;
    fn CVPixelBufferGetBytesPerRowOfPlane(buffer: Ref, plane: usize) -> usize;
    fn CVPixelBufferGetHeightOfPlane(buffer: Ref, plane: usize) -> usize;
    fn CVColorPrimariesGetIntegerCodePointForString(name: Ref) -> c_int;
    fn CVTransferFunctionGetIntegerCodePointForString(name: Ref) -> c_int;
    fn CVYCbCrMatrixGetIntegerCodePointForString(name: Ref) -> c_int;
}

#[link(name = "VideoToolbox", kind = "framework")]
extern "C" {
    fn VTDecompressionSessionCreate(allocator: Ref, format: Ref, decoder: Ref, output: Ref, callback: *const OutputCallback, out: *mut Ref) -> Status;
    fn VTDecompressionSessionDecodeFrame(session: Ref, sample: Ref, flags: u32, frame: *mut c_void, info: *mut u32) -> Status;
    fn VTDecompressionSessionWaitForAsynchronousFrames(session: Ref) -> Status;
    fn VTDecompressionSessionCanAcceptFormatDescription(session: Ref, format: Ref) -> u8;
    fn VTDecompressionSessionInvalidate(session: Ref);
}

/// kCFNumberSInt32Type
const SINT32: isize = 3;
/// kCMBlockBufferAssureMemoryNowFlag
const ALLOCATE_NOW: u32 = 1;
/// kVTDecodeFrame_EnableAsynchronousDecompression
const ASYNCHRONOUS: u32 = 1;
/// kCVPixelBufferLock_ReadOnly
const READ_ONLY: u64 = 1;
/// kVTInvalidSessionErr: iOS took the decoder away, as it does while the app is in the background.
const INVALID_SESSION: Status = -12903;

/// Pictures being decoded at once.
const IN_FLIGHT: usize = 6;
/// Packets in a row that may fail before the stream counts as one the hardware cannot decode, and the same before it has
/// decoded any.
const MAX_FAILURES: usize = 60;
const MAX_FIRST_FAILURES: usize = 3;
/// How long to wait for a picture before the decoder counts as stuck.
const STUCK: Duration = Duration::from_secs(5);

/// An owned reference to a Core Foundation object.
struct Owned(NonNull<c_void>);

// SAFETY: the objects kept here (sessions, formats, pixel buffers) are reference counted and may be used from any thread.
unsafe impl Send for Owned {}

impl Owned {
    /// # Safety
    /// `v` is null or an object whose reference the caller gives up.
    unsafe fn new(v: Ref) -> Option<Self> {
        NonNull::new(v.cast_mut()).map(Self)
    }

    fn get(&self) -> Ref {
        self.0.as_ptr()
    }
}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: gives back the reference this value holds.
        unsafe { CFRelease(self.get()) };
    }
}

/// What a call that makes an object gave.
fn made(status: Status, v: Ref, what: &str) -> Result<Owned> {
    // SAFETY: a new object belongs to the caller.
    match unsafe { Owned::new(v) } {
        Some(v) if status == 0 => Ok(v),
        _ => Err(Error::new(ErrorCode::HardwareUnavailable, format!("VideoToolbox could not make {what} (error {status})"))),
    }
}

#[derive(Default)]
struct State {
    /// Of each packet being decoded, by its number: the restarts before it, its place after them, and its time.
    pending: BTreeMap<usize, (u64, i64, i64)>,
    pictures: Reorder<(i64, Owned)>,
    /// Packets that failed since the last picture.
    failures: usize,
    decoded: bool,
    last_error: Status,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Packet `number` is done: with a picture, or without one.
    fn done(&self, number: usize, status: Status, picture: Option<Owned>) {
        let mut s = self.lock();
        let Some((run, order, pts)) = s.pending.remove(&number) else { return };
        match picture {
            Some(p) if status == 0 => {
                s.pictures.push(run, order, (pts, p));
                s.failures = 0;
                s.decoded = true;
            }
            _ => {
                s.failures += 1;
                s.last_error = status;
            }
        }
        self.changed.notify_all();
    }
}

extern "C" fn on_picture(context: *mut c_void, number: *mut c_void, status: Status, _info: u32, picture: Ref, _pts: Time, _duration: Time) {
    // SAFETY: `context` is the `Shared` of the session, which outlives it (see `Session::drop`). The picture is only
    // lent for this call, so it is retained.
    let (shared, picture) = unsafe { (&*context.cast::<Shared>(), if picture.is_null() { None } else { Owned::new(CFRetain(picture)) }) };
    shared.done(number as usize, status, picture);
}

struct Session {
    session: Owned,
    format: Owned,
    /// What the session's callback points to.
    _shared: Arc<Shared>,
}

impl Session {
    fn new(format: Owned, bits: u8, shared: &Arc<Shared>) -> Result<Self> {
        // SAFETY: a live format; what it gives is borrowed from it.
        let full = unsafe { CMFormatDescriptionGetExtension(format.get(), kCMFormatDescriptionExtension_FullRangeVideo) == kCFBooleanTrue };
        // Another range than the stream's would have the samples converted.
        let kind = i32::from_be_bytes(*match (bits > 8, full) {
            (false, false) => b"420v",
            (false, true) => b"420f",
            (true, false) => b"x420",
            (true, true) => b"xf20",
        });
        let mut session = ptr::null();
        // SAFETY: plain constructor calls with valid arguments; the dictionary keeps its own reference to the number, the
        // session to the dictionary and the format, and the session does not outlive `shared`.
        let (status, session) = unsafe {
            let number = made(0, CFNumberCreate(ptr::null(), SINT32, (&raw const kind).cast()), "a number")?;
            let (keys, values) = ([kCVPixelBufferPixelFormatTypeKey], [number.get()]);
            let output = CFDictionaryCreate(ptr::null(), keys.as_ptr(), values.as_ptr(), 1, &raw const kCFTypeDictionaryKeyCallBacks, &raw const kCFTypeDictionaryValueCallBacks);
            let output = made(0, output, "a dictionary")?;
            let callback = OutputCallback { call: on_picture, context: Arc::as_ptr(shared).cast_mut().cast() };
            (VTDecompressionSessionCreate(ptr::null(), format.get(), ptr::null(), output.get(), &callback, &mut session), session)
        };
        Ok(Self { session: made(status, session, "a decoder for this stream")?, format, _shared: shared.clone() })
    }

    /// Hands in the units of one packet.
    fn decode(&self, units: &[&[u8]], number: usize) -> Status {
        let mut data = Vec::with_capacity(units.iter().map(|u| u.len() + 4).sum());
        for u in units {
            data.extend_from_slice(&(u.len() as u32).to_be_bytes());
            data.extend_from_slice(u);
        }
        let len = data.len();
        let (mut block, mut sample) = (ptr::null(), ptr::null());
        // SAFETY: the block allocates its own memory, of `len` bytes, into which the data is copied. Each object is
        // checked before it is used and released when its owner goes; the session keeps what it needs.
        unsafe {
            let status = CMBlockBufferCreateWithMemoryBlock(ptr::null(), ptr::null_mut(), len, ptr::null(), ptr::null(), 0, len, ALLOCATE_NOW, &mut block);
            let Some(block) = Owned::new(block).filter(|_| status == 0) else { return status };
            let status = CMBlockBufferReplaceDataBytes(data.as_ptr().cast(), block.get(), 0, len);
            if status != 0 {
                return status;
            }
            let status = CMSampleBufferCreateReady(ptr::null(), block.get(), self.format.get(), 1, 0, ptr::null(), 1, &len, &mut sample);
            let Some(sample) = Owned::new(sample).filter(|_| status == 0) else { return status };
            VTDecompressionSessionDecodeFrame(self.session.get(), sample.get(), ASYNCHRONOUS, number as *mut c_void, ptr::null_mut())
        }
    }

    /// Waits until every packet handed in is done.
    fn wait(&self) {
        // SAFETY: a live session.
        unsafe { VTDecompressionSessionWaitForAsynchronousFrames(self.session.get()) };
    }

    fn color(&self) -> Option<ColorInfo> {
        // SAFETY: a live format; what it gives is borrowed from it, and checked for null.
        unsafe {
            let code = |key: Ref, read: unsafe extern "C" fn(Ref) -> c_int| match CMFormatDescriptionGetExtension(self.format.get(), key) {
                v if v.is_null() => 2,
                v => u8::try_from(read(v)).unwrap_or(2),
            };
            let primaries = code(kCMFormatDescriptionExtension_ColorPrimaries, CVColorPrimariesGetIntegerCodePointForString);
            let transfer = code(kCMFormatDescriptionExtension_TransferFunction, CVTransferFunctionGetIntegerCodePointForString);
            let matrix = code(kCMFormatDescriptionExtension_YCbCrMatrix, CVYCbCrMatrixGetIntegerCodePointForString);
            let full_range = CMFormatDescriptionGetExtension(self.format.get(), kCMFormatDescriptionExtension_FullRangeVideo) == kCFBooleanTrue;
            ((primaries, transfer, matrix) != (2, 2, 2) || full_range).then_some(ColorInfo { primaries, transfer, matrix, full_range })
        }
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // After this the callback is not called again.
        self.wait();
        // SAFETY: a live session, not used after this.
        unsafe { VTDecompressionSessionInvalidate(self.session.get()) };
    }
}

pub struct VideoToolboxDecoder {
    codec: CodecId,
    bits: u8,
    sets: ParameterSets,
    session: Option<Session>,
    shared: Arc<Shared>,
    next: usize,
    /// Restarts so far.
    run: u64,
    /// Nothing can be decoded before the next keyframe.
    needs_key: bool,
    /// Decoding started at the last keyframe, so the pictures that lead up to it cannot be decoded.
    skip_leading: bool,
    spare: Vec<Vec<Vec<u8>>>,
}

impl VideoToolboxDecoder {
    pub fn new(codec: CodecId, bits: u8) -> Result<Self> {
        if !DECODE_CODECS.contains(&codec) {
            return Err(Error::invalid_arg(format!("the VideoToolbox provider cannot decode {}", codec.name())));
        }
        Ok(Self { codec, bits, sets: ParameterSets::new(codec), session: None, shared: Arc::default(), next: 0, run: 0, needs_key: true, skip_leading: false, spare: Vec::new() })
    }

    /// Makes the session follow the parameter sets.
    fn follow_sets(&mut self) -> Result<()> {
        let (sets, sizes): (Vec<_>, Vec<_>) = self.sets.iter().map(|s| (s.as_ptr(), s.len())).unzip();
        let mut format = ptr::null();
        // SAFETY: as many pointers as sizes, to sets that live through the call, which copies them.
        let status = unsafe {
            match self.codec {
                CodecId::Hevc => CMVideoFormatDescriptionCreateFromHEVCParameterSets(ptr::null(), sets.len(), sets.as_ptr(), sizes.as_ptr(), 4, ptr::null(), &mut format),
                _ => CMVideoFormatDescriptionCreateFromH264ParameterSets(ptr::null(), sets.len(), sets.as_ptr(), sizes.as_ptr(), 4, &mut format),
            }
        };
        let format = made(status, format, "sense of the stream's parameter sets")?;
        if let Some(s) = &mut self.session {
            // SAFETY: a live session and format.
            if unsafe { VTDecompressionSessionCanAcceptFormatDescription(s.session.get(), format.get()) } != 0 {
                s.format = format;
                return Ok(());
            }
        }
        // waits for what the old one is decoding
        self.session = None;
        self.session = Some(Session::new(format, self.bits, &self.shared)?);
        self.needs_key = true;
        Ok(())
    }

    fn submit(&mut self, parts: &Parts, pts: i64) -> Status {
        let Some(session) = &self.session else { return INVALID_SESSION };
        let number = self.next;
        self.next += 1;
        self.shared.lock().pending.insert(number, (self.run, parts.order, pts));
        let status = session.decode(&parts.units, number);
        if status != 0 {
            // if the callback has not told already
            self.shared.done(number, status, None);
        }
        status
    }

    /// The pictures whose turn has come, with at most `in_flight` left in the decoder.
    fn collect(&mut self, in_flight: usize, depth: usize) -> Result<Vec<Frame>> {
        let mut ready = Vec::new();
        {
            let mut s = self.shared.lock();
            while s.pending.len() > in_flight {
                let (guard, timeout) = self.shared.changed.wait_timeout(s, STUCK).unwrap_or_else(PoisonError::into_inner);
                s = guard;
                if timeout.timed_out() && s.pending.len() > in_flight {
                    return Err(Error::invalid_input("VideoToolbox stopped responding"));
                }
            }
            if s.failures > if s.decoded { MAX_FAILURES } else { MAX_FIRST_FAILURES } {
                return Err(Error::invalid_input(format!("VideoToolbox could not decode (error {})", s.last_error)));
            }
            let coming = s.pending.values().map(|p| (p.0, p.1)).min();
            ready.extend(std::iter::from_fn(|| s.pictures.pop(depth, coming)));
        }
        ready.into_iter().map(|(pts, p)| copy_out(&p, self.bits > 8, pts, self.spare.pop().unwrap_or_default()).map(Frame::Video)).collect()
    }
}

/// `picture` as planes without padding, reusing the memory of `planes`.
fn copy_out(picture: &Owned, ten: bool, pts: i64, mut planes: Vec<Vec<u8>>) -> Result<VideoFrame> {
    /// Unlocks the picture's memory however copying ends.
    struct Lock<'a>(&'a Owned);
    impl Drop for Lock<'_> {
        fn drop(&mut self) {
            // SAFETY: undoes the one lock below.
            unsafe { CVPixelBufferUnlockBaseAddress(self.0.get(), READ_ONLY) };
        }
    }
    let p = picture.get();
    // SAFETY: a live pixel buffer.
    let (locked, w, h) = unsafe { (CVPixelBufferLockBaseAddress(p, READ_ONLY), CVPixelBufferGetWidth(p), CVPixelBufferGetHeight(p)) };
    if locked != 0 {
        return Err(Error::invalid_input(format!("VideoToolbox gave a picture that cannot be read (error {locked})")));
    }
    let _lock = Lock(picture);
    let sample = 1 + usize::from(ten);
    let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
    let plane = |i: usize, bytes: usize, rows: usize| {
        // SAFETY: a live, locked pixel buffer. Its planes have as many rows as they say, each `stride` apart; the last one
        // need not be padded, so only `bytes` of it are counted.
        unsafe {
            let (from, stride) = (CVPixelBufferGetBaseAddressOfPlane(p, i), CVPixelBufferGetBytesPerRowOfPlane(p, i));
            if from.is_null() || stride < bytes || CVPixelBufferGetHeightOfPlane(p, i) < rows || rows == 0 || bytes == 0 {
                return Err(Error::invalid_input("VideoToolbox gave a picture smaller than its format"));
            }
            Ok(std::slice::from_raw_parts(from, stride * (rows - 1) + bytes).chunks(stride).map(move |r| &r[..bytes]))
        }
    };
    let (luma, chroma) = (plane(0, w * sample, h)?, plane(1, cw * 2 * sample, ch)?);
    planes.resize_with(3, Vec::new);
    for (d, len) in planes.iter_mut().zip([w * h, cw * ch, cw * ch]) {
        d.resize(len * sample, 0);
    }
    let [y, u, v] = &mut planes[..] else { unreachable!("three planes") };
    // 10-bit samples are in the upper bits
    let low = |s: &[u8]| (u16::from_le_bytes([s[0], s[1]]) >> 6).to_le_bytes();
    for (d, s) in y.chunks_exact_mut(w * sample).zip(luma) {
        if ten {
            d.as_chunks_mut::<2>().0.iter_mut().zip(s.as_chunks::<2>().0).for_each(|(d, s)| *d = low(s));
        } else {
            d.copy_from_slice(s);
        }
    }
    for ((u, v), s) in u.chunks_exact_mut(cw * sample).zip(v.chunks_exact_mut(cw * sample)).zip(chroma) {
        let pairs = u.chunks_exact_mut(sample).zip(v.chunks_exact_mut(sample)).zip(s.chunks_exact(2 * sample));
        if ten {
            pairs.for_each(|((u, v), s)| (u.copy_from_slice(&low(s)), v.copy_from_slice(&low(&s[2..]))).0);
        } else {
            pairs.for_each(|((u, v), s)| (u[0], v[0]) = (s[0], s[1]));
        }
    }
    let pix_fmt = if ten { PixelFormat::Yuv420p10 } else { PixelFormat::Yuv420p };
    Ok(VideoFrame { width: w as u32, height: h as u32, pix_fmt, pts, planes })
}

impl Decoder for VideoToolboxDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        // the pictures before a change are held back by the depth that was theirs or the new one, whichever is more
        let before = self.sets.depth();
        let parts = self.sets.split(&packet.data);
        if self.sets.complete() && (parts.changed || self.session.is_none()) {
            self.follow_sets()?;
        }
        let depth = self.sets.depth().max(before);
        if parts.key {
            self.skip_leading = self.needs_key || parts.restart;
        }
        if parts.units.is_empty() || self.needs_key && !parts.key || self.skip_leading && parts.leading {
            return self.collect(IN_FLIGHT, depth);
        }
        self.run += u64::from(parts.restart);
        self.needs_key = false;
        if self.submit(&parts, packet.pts) == INVALID_SESSION {
            self.session = None;
            self.needs_key = true;
            if parts.key && self.sets.complete() {
                self.follow_sets()?;
                self.needs_key = self.submit(&parts, packet.pts) == INVALID_SESSION;
            }
        }
        self.collect(IN_FLIGHT, depth)
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        if let Some(s) = &self.session {
            s.wait();
        }
        self.needs_key = true;
        self.sets.restart();
        let out = self.collect(0, 0)?;
        let s = self.shared.lock();
        if !s.decoded && s.failures > 0 {
            return Err(Error::invalid_input(format!("VideoToolbox could not decode (error {})", s.last_error)));
        }
        drop(s);
        Ok(out)
    }

    fn reset(&mut self) -> bool {
        if let Some(s) = &self.session {
            s.wait();
        }
        let mut s = self.shared.lock();
        s.pending.clear();
        s.pictures.clear();
        s.failures = 0;
        self.sets.restart();
        self.needs_key = true;
        true
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Video(v) = frame {
            if self.spare.len() < 8 {
                self.spare.push(v.planes);
            }
        }
    }

    fn color_info(&self) -> Option<ColorInfo> {
        self.session.as_ref().and_then(Session::color)
    }
}
