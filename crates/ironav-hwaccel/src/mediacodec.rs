//! Video decoding with Android's MediaCodec, through the NDK (`libmediandk`, part of the system).
//!
//! [`MediaCodecSurface`] sends its pictures straight to a window, which costs the processor next to nothing and lets
//! the display hardware do the colours. [`MediaCodecDecoder`] copies them out as planar pictures like those of every
//! other decoder, splitting interleaved chroma (NV12, P010) on the way.

use crate::{SurfaceDecoder, SurfaceOutput};
use ironav_core::{CodecId, ColorInfo, Decoder, Error, Frame, Packet, PixelFormat, Result, VideoFrame};
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr::{self, NonNull};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// Codecs this provider opens. Whether a phone has a decoder for one shows when it is opened.
pub const DECODE_CODECS: &[CodecId] = &[CodecId::H264, CodecId::Hevc, CodecId::Vp8, CodecId::Vp9, CodecId::Av1];

#[repr(C)]
struct AMediaCodec {
    _opaque: [u8; 0],
}

#[repr(C)]
struct AMediaFormat {
    _opaque: [u8; 0],
}

#[repr(C)]
#[derive(Default)]
struct BufferInfo {
    offset: i32,
    size: i32,
    presentation_time_us: i64,
    flags: u32,
}

#[link(name = "mediandk")]
extern "C" {
    fn AMediaCodec_createDecoderByType(mime: *const c_char) -> *mut AMediaCodec;
    fn AMediaCodec_createCodecByName(name: *const c_char) -> *mut AMediaCodec;
    fn AMediaCodec_delete(c: *mut AMediaCodec) -> i32;
    fn AMediaCodec_configure(c: *mut AMediaCodec, f: *const AMediaFormat, surface: *mut c_void, crypto: *mut c_void, flags: u32) -> i32;
    fn AMediaCodec_start(c: *mut AMediaCodec) -> i32;
    fn AMediaCodec_stop(c: *mut AMediaCodec) -> i32;
    fn AMediaCodec_flush(c: *mut AMediaCodec) -> i32;
    fn AMediaCodec_dequeueInputBuffer(c: *mut AMediaCodec, timeout_us: i64) -> isize;
    fn AMediaCodec_getInputBuffer(c: *mut AMediaCodec, i: usize, size: *mut usize) -> *mut u8;
    fn AMediaCodec_queueInputBuffer(c: *mut AMediaCodec, i: usize, offset: i64, size: usize, time: u64, flags: u32) -> i32;
    fn AMediaCodec_dequeueOutputBuffer(c: *mut AMediaCodec, info: *mut BufferInfo, timeout_us: i64) -> isize;
    fn AMediaCodec_getOutputBuffer(c: *mut AMediaCodec, i: usize, size: *mut usize) -> *mut u8;
    fn AMediaCodec_getOutputFormat(c: *mut AMediaCodec) -> *mut AMediaFormat;
    fn AMediaCodec_releaseOutputBufferAtTime(c: *mut AMediaCodec, i: usize, time_ns: i64) -> i32;
    fn AMediaCodec_releaseOutputBuffer(c: *mut AMediaCodec, i: usize, render: bool) -> i32;
    fn AMediaFormat_new() -> *mut AMediaFormat;
    fn AMediaFormat_delete(f: *mut AMediaFormat) -> i32;
    fn AMediaFormat_setInt32(f: *mut AMediaFormat, name: *const c_char, v: i32);
    fn AMediaFormat_setString(f: *mut AMediaFormat, name: *const c_char, v: *const c_char);
    fn AMediaFormat_setBuffer(f: *mut AMediaFormat, name: *const c_char, data: *const c_void, size: usize);
    fn AMediaFormat_getInt32(f: *mut AMediaFormat, name: *const c_char, out: *mut i32) -> bool;
    fn AMediaFormat_getRect(f: *mut AMediaFormat, name: *const c_char, l: *mut i32, t: *mut i32, r: *mut i32, b: *mut i32) -> bool;
}

#[link(name = "android")]
extern "C" {
    fn ANativeWindow_acquire(w: *mut c_void);
    fn ANativeWindow_release(w: *mut c_void);
}

/// A counted reference to an `ANativeWindow`.
pub struct Window(NonNull<c_void>);

// SAFETY: windows are reference counted and may be used from any thread.
unsafe impl Send for Window {}
unsafe impl Sync for Window {}

impl Window {
    /// Takes over a reference, such as the one `ANativeWindow_fromSurface` returns.
    ///
    /// # Safety
    /// `w` is null or a window whose reference the caller gives up.
    pub unsafe fn from_owned(w: *mut c_void) -> Option<Self> {
        NonNull::new(w).map(Self)
    }

    pub fn as_ptr(&self) -> NonNull<c_void> {
        self.0
    }
}

impl Clone for Window {
    fn clone(&self) -> Self {
        // SAFETY: the window is alive while `self` holds a reference.
        unsafe { ANativeWindow_acquire(self.0.as_ptr()) };
        Self(self.0)
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: gives back the reference this value holds.
        unsafe { ANativeWindow_release(self.0.as_ptr()) };
    }
}

const END_OF_STREAM: u32 = 4;
const TRY_AGAIN: isize = -1;
const FORMAT_CHANGED: isize = -2;
const BUFFERS_CHANGED: isize = -3;

const PLANAR: i32 = 19;
const P010: i32 = 54;
const FLEXIBLE: i32 = 0x7F42_0888;

/// How long the codec may take no input and give no output before it counts as stuck.
const STUCK: Duration = Duration::from_secs(5);
/// Added to timestamps, which the codec wants to be positive; they come back as they went in.
const TIME_BASE: i64 = 1 << 40;

struct Format(NonNull<AMediaFormat>);

impl Format {
    fn int(&self, name: &CStr) -> Option<i32> {
        let mut v = 0;
        // SAFETY: a live format, a NUL-terminated name and a place for the answer.
        unsafe { AMediaFormat_getInt32(self.0.as_ptr(), name.as_ptr(), &mut v) }.then_some(v)
    }

    fn set(&self, name: &CStr, v: i32) {
        // SAFETY: as above.
        unsafe { AMediaFormat_setInt32(self.0.as_ptr(), name.as_ptr(), v) }
    }
}

impl Drop for Format {
    fn drop(&mut self) {
        // SAFETY: this is the only owner.
        unsafe { AMediaFormat_delete(self.0.as_ptr()) };
    }
}

/// Where the samples are in an output buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Layout {
    left: usize,
    top: usize,
    width: usize,
    height: usize,
    /// Bytes per row, and rows from the start of the luma to the start of the chroma.
    stride: usize,
    rows: usize,
    kind: Kind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    I420,
    Nv12,
    P010,
}

/// What a decoder is needed for.
#[derive(Debug, Clone, Copy)]
pub struct Wanted<'a> {
    pub mime: &'a str,
    pub width: u32,
    pub height: u32,
    pub bits: u8,
}

type Chooser = Box<dyn Fn(&Wanted) -> Option<String> + Send + Sync>;

static CHOOSER: OnceLock<Chooser> = OnceLock::new();

/// Has `choose` name the decoder to use. Only Java can ask what each can do (`MediaCodecList`); without this, the
/// phone's first decoder for the format is used, even if it cannot decode 10 bits and fails later. Works once.
pub fn set_decoder_chooser(choose: Chooser) {
    let _ = CHOOSER.set(choose);
}

/// A started codec, stopped and freed when dropped.
struct Codec(NonNull<AMediaCodec>);

// SAFETY: a codec may be used from any thread, by one at a time; its owners' `&mut self` sees to that.
unsafe impl Send for Codec {}

impl Codec {
    fn as_ptr(&self) -> *mut AMediaCodec {
        self.0.as_ptr()
    }

    /// `extradata` is AV1's `av1C`; H.264 and HEVC packets carry their parameter sets. `color` tells the codec what
    /// only the container knows (VP9 cannot say that it is HDR).
    fn start(codec: CodecId, width: u32, height: u32, bits: u8, extradata: &[u8], color: Option<ColorInfo>, rotation: u16, window: Option<&Window>) -> Result<Self> {
        let mime = match codec {
            CodecId::H264 => c"video/avc",
            CodecId::Hevc => c"video/hevc",
            CodecId::Vp8 => c"video/x-vnd.on2.vp8",
            CodecId::Vp9 => c"video/x-vnd.on2.vp9",
            CodecId::Av1 => c"video/av01",
            other => return Err(Error::invalid_arg(format!("the MediaCodec provider cannot decode {}", other.name()))),
        };
        let cannot = |what: &str| Error::new(ironav_core::ErrorCode::HardwareUnavailable, format!("MediaCodec {what} for {} at {width}x{height}, {bits}-bit", codec.name()));
        // SAFETY: plain constructor calls with valid arguments; null is checked for.
        let format = Format(NonNull::new(unsafe { AMediaFormat_new() }).ok_or_else(|| cannot("has no memory"))?);
        // SAFETY: the format copies both strings and buffers.
        unsafe {
            AMediaFormat_setString(format.0.as_ptr(), c"mime".as_ptr(), mime.as_ptr());
            if codec == CodecId::Av1 && !extradata.is_empty() {
                AMediaFormat_setBuffer(format.0.as_ptr(), c"csd-0".as_ptr(), extradata.as_ptr().cast(), extradata.len());
            }
        }
        format.set(c"width", width as i32);
        format.set(c"height", height as i32);
        if window.is_some() {
            format.set(c"rotation-degrees", rotation.into());
        } else {
            format.set(c"color-format", if bits > 8 { P010 } else { FLEXIBLE });
        }
        if let Some(c) = color {
            let set = |name, v: Option<i32>| v.into_iter().for_each(|v| format.set(name, v));
            set(c"color-standard", match c.primaries { 1 => Some(1), 5 => Some(2), 6 => Some(4), 9 => Some(6), _ => None });
            set(c"color-transfer", match c.transfer { 1 | 6 | 14 | 15 => Some(3), 16 => Some(6), 18 => Some(7), _ => None });
            format.set(c"color-range", if c.full_range { 1 } else { 2 });
        }
        // 0 is real time: the phone picks clock speeds that keep up.
        format.set(c"priority", 0);
        // The default is guessed from the size, and too small for some high-bitrate keyframes.
        format.set(c"max-input-size", (u64::from(width) * u64::from(height) * 3 / 2).clamp(1 << 20, 1 << 26) as i32);
        // The names are NUL-terminated; null is checked for.
        let c = match CHOOSER.get() {
            Some(choose) => {
                let name = choose(&Wanted { mime: mime.to_str().unwrap_or_default(), width, height, bits }).ok_or_else(|| cannot("has no decoder"))?;
                let name = CString::new(name).map_err(|_| cannot("has no decoder"))?;
                // SAFETY: as below.
                unsafe { AMediaCodec_createCodecByName(name.as_ptr()) }
            }
            // SAFETY: as above.
            None => unsafe { AMediaCodec_createDecoderByType(mime.as_ptr()) },
        };
        let c = Self(NonNull::new(c).ok_or_else(|| cannot("has no decoder"))?);
        let surface = window.map_or(ptr::null_mut(), |w| w.0.as_ptr());
        // SAFETY: a live codec that is configured once, without encryption, then started. It takes its own reference
        // to the window.
        unsafe {
            if AMediaCodec_configure(c.as_ptr(), format.0.as_ptr(), surface, ptr::null_mut(), 0) != 0 {
                return Err(cannot("refused the format"));
            }
            if AMediaCodec_start(c.as_ptr()) != 0 {
                return Err(cannot("did not start"));
            }
        }
        Ok(c)
    }

    /// Queues `data`, waiting up to `wait_us` for room. `false` when there is none.
    fn queue(&mut self, data: &[u8], pts: i64, flags: u32, wait_us: i64) -> Result<bool> {
        // SAFETY: a live, started codec.
        let i = unsafe { AMediaCodec_dequeueInputBuffer(self.as_ptr(), wait_us) };
        if i == TRY_AGAIN {
            return Ok(false);
        }
        if i < 0 {
            return Err(failed("failed", i));
        }
        let i = i as usize;
        let mut room = 0;
        // SAFETY: buffer `i` is ours until it is queued; the copy stays inside `room`.
        let status = unsafe {
            let to = AMediaCodec_getInputBuffer(self.as_ptr(), i, &mut room);
            let fits = !to.is_null() && data.len() <= room;
            if fits {
                ptr::copy_nonoverlapping(data.as_ptr(), to, data.len());
            }
            let size = if fits { data.len() } else { 0 };
            let status = AMediaCodec_queueInputBuffer(self.as_ptr(), i, 0, size, pts.wrapping_add(TIME_BASE) as u64, flags);
            if !fits {
                return Err(Error::invalid_input(format!("a packet of {} bytes does not fit MediaCodec's buffer of {room}", data.len())));
            }
            status
        };
        if status == 0 { Ok(true) } else { Err(failed("refused a packet", status as isize)) }
    }
}

impl Drop for Codec {
    fn drop(&mut self) {
        // SAFETY: this is the only owner, and it holds none of the codec's buffers.
        unsafe {
            AMediaCodec_stop(self.as_ptr());
            AMediaCodec_delete(self.as_ptr());
        }
    }
}

fn failed(what: &str, code: isize) -> Error {
    Error::invalid_input(format!("MediaCodec {what} (error {code})"))
}

/// Decodes to a window.
pub struct MediaCodecSurface {
    codec: Codec,
    fed: bool,
    _window: Window,
}

impl MediaCodecSurface {
    pub fn new(codec: CodecId, params: &ironav_core::StreamParams, extradata: &[u8], color: Option<ColorInfo>, rotation: u16, window: Window) -> Result<Self> {
        let ironav_core::StreamParams::Video { width, height, pix_fmt, .. } = params else {
            return Err(Error::invalid_arg("a video decoder needs a video stream"));
        };
        if !matches!(pix_fmt, PixelFormat::Yuv420p | PixelFormat::Yuv420p10) {
            return Err(Error::new(ironav_core::ErrorCode::HardwareUnavailable, "phones decode only 4:2:0 video of 8 or 10 bits in hardware"));
        }
        let codec = Codec::start(codec, *width, *height, pix_fmt.bit_depth(), extradata, color, rotation, Some(&window))?;
        Ok(Self { codec, fed: false, _window: window })
    }
}

/// Now, on the clock that release times are given in.
fn monotonic_ns() -> i64 {
    // SAFETY: a plain structure for the answer.
    unsafe {
        let mut t: libc::timespec = std::mem::zeroed();
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut t);
        t.tv_sec as i64 * 1_000_000_000 + t.tv_nsec as i64
    }
}

impl SurfaceDecoder for MediaCodecSurface {
    fn name(&self) -> &'static str {
        "mediacodec"
    }

    fn feed(&mut self, packet: &Packet) -> Result<bool> {
        let taken = self.codec.queue(&packet.data, packet.pts, 0, 0)?;
        self.fed |= taken;
        Ok(taken)
    }

    fn finish(&mut self) -> Result<bool> {
        let taken = self.codec.queue(&[], 0, END_OF_STREAM, 0)?;
        self.fed |= taken;
        Ok(taken)
    }

    fn poll(&mut self, wait: Duration) -> Result<SurfaceOutput> {
        loop {
            let mut info = BufferInfo::default();
            // SAFETY: a live, started codec and a place for the answer.
            let i = unsafe { AMediaCodec_dequeueOutputBuffer(self.codec.as_ptr(), &mut info, wait.as_micros() as i64) };
            return match i {
                TRY_AGAIN => Ok(SurfaceOutput::Nothing),
                FORMAT_CHANGED | BUFFERS_CHANGED => continue,
                i if i < 0 => Err(failed("could not decode", i)),
                i if info.flags & END_OF_STREAM != 0 && info.size == 0 => {
                    self.drop_picture(i as usize)?;
                    Ok(SurfaceOutput::End)
                }
                i => Ok(SurfaceOutput::Picture { id: i as usize, pts: info.presentation_time_us.wrapping_sub(TIME_BASE) }),
            };
        }
    }

    fn show(&mut self, id: usize, due: Duration) -> Result<()> {
        // SAFETY: a live codec; it checks the buffer number itself.
        match unsafe { AMediaCodec_releaseOutputBufferAtTime(self.codec.as_ptr(), id, monotonic_ns() + due.as_nanos() as i64) } {
            0 => Ok(()),
            e => Err(failed("could not show a picture", e as isize)),
        }
    }

    fn drop_picture(&mut self, id: usize) -> Result<()> {
        // SAFETY: as in `show`.
        match unsafe { AMediaCodec_releaseOutputBuffer(self.codec.as_ptr(), id, false) } {
            0 => Ok(()),
            e => Err(failed("could not drop a picture", e as isize)),
        }
    }

    fn reset(&mut self) -> Result<()> {
        if !std::mem::take(&mut self.fed) {
            return Ok(());
        }
        // SAFETY: a live, started codec. Buffers it had given out are its own again.
        match unsafe { AMediaCodec_flush(self.codec.as_ptr()) } {
            0 => Ok(()),
            e => Err(failed("could not be reset", e as isize)),
        }
    }
}

/// Decodes to pictures in main memory.
pub struct MediaCodecDecoder {
    codec: Codec,
    layout: Option<Layout>,
    color: Option<ColorInfo>,
    size: (u32, u32),
    /// Input has been queued since the last flush, so there is something to drain or drop.
    fed: bool,
    ended: bool,
    spare: Vec<Vec<Vec<u8>>>,
}

impl MediaCodecDecoder {
    pub fn new(codec: CodecId, width: u32, height: u32, bits: u8, extradata: &[u8]) -> Result<Self> {
        let codec = Codec::start(codec, width, height, bits, extradata, None, 0, None)?;
        Ok(Self { codec, layout: None, color: None, size: (width, height), fed: false, ended: false, spare: Vec::new() })
    }

    /// Queues `data`, or the end of the stream, collecting pictures while the codec has no room.
    fn feed(&mut self, data: &[u8], pts: i64, flags: u32, out: &mut Vec<Frame>) -> Result<()> {
        let start = Instant::now();
        while !self.codec.queue(data, pts, flags, if out.is_empty() { 5_000 } else { 0 })? {
            let before = out.len();
            self.drain(1_000, out)?;
            if out.len() == before && start.elapsed() > STUCK {
                return Err(Error::invalid_input("MediaCodec stopped responding"));
            }
        }
        self.fed = true;
        Ok(())
    }

    /// Collects the pictures that are ready, waiting up to `wait_us` for the first.
    fn drain(&mut self, wait_us: i64, out: &mut Vec<Frame>) -> Result<()> {
        let mut wait = wait_us;
        while !self.ended {
            let mut info = BufferInfo::default();
            // SAFETY: a live, started codec and a place for the answer.
            let i = unsafe { AMediaCodec_dequeueOutputBuffer(self.codec.as_ptr(), &mut info, wait) };
            match i {
                TRY_AGAIN => return Ok(()),
                FORMAT_CHANGED => self.read_format()?,
                BUFFERS_CHANGED => {}
                i if i >= 0 => {
                    let frame = self.picture(i as usize, &info);
                    // SAFETY: the buffer is ours, and nothing refers to it any more.
                    unsafe { AMediaCodec_releaseOutputBuffer(self.codec.as_ptr(), i as usize, false) };
                    out.extend(frame?.map(Frame::Video));
                    self.ended = info.flags & END_OF_STREAM != 0;
                    wait = 0;
                }
                e => return Err(failed("could not decode", e)),
            }
        }
        Ok(())
    }

    fn picture(&mut self, i: usize, info: &BufferInfo) -> Result<Option<VideoFrame>> {
        if info.size <= 0 {
            return Ok(None);
        }
        if self.layout.is_none() {
            self.read_format()?;
        }
        let layout = self.layout.ok_or_else(|| Error::invalid_input("MediaCodec gave a picture without a format"))?;
        let mut size = 0;
        // SAFETY: output buffer `i` is ours until it is released, and holds `size` bytes.
        let data = unsafe {
            let p = AMediaCodec_getOutputBuffer(self.codec.as_ptr(), i, &mut size);
            if p.is_null() {
                return Err(Error::invalid_input("MediaCodec gave no buffer for a picture"));
            }
            std::slice::from_raw_parts(p, size)
        };
        let data = data.get(info.offset.max(0) as usize..).unwrap_or(&[]);
        let (pix_fmt, planes) = layout.unpack(data, self.spare.pop().unwrap_or_default())?;
        Ok(Some(VideoFrame {
            width: layout.width as u32,
            height: layout.height as u32,
            pix_fmt,
            pts: info.presentation_time_us.wrapping_sub(TIME_BASE),
            planes,
        }))
    }

    fn read_format(&mut self) -> Result<()> {
        // SAFETY: a live codec; null is checked for.
        let f = Format(NonNull::new(unsafe { AMediaCodec_getOutputFormat(self.codec.as_ptr()) }).ok_or_else(|| Error::invalid_input("MediaCodec has no output format"))?);
        let positive = |name: &CStr| f.int(name).filter(|&v| v > 0).map(|v| v as usize);
        let kind = match f.int(c"color-format") {
            Some(PLANAR) => Kind::I420,
            Some(P010) => Kind::P010,
            // The formats of single vendors, tiled or compressed. The flexible format we ask for rules them out.
            Some(v) if v >= 0x7FA0_0000 => return Err(Error::invalid_input(format!("MediaCodec's colour format {v:#x} cannot be read"))),
            _ => Kind::Nv12,
        };
        let sample = if kind == Kind::P010 { 2 } else { 1 };
        let width = positive(c"width").unwrap_or(self.size.0 as usize);
        let height = positive(c"height").unwrap_or(self.size.1 as usize);
        let (mut l, mut t, mut r, mut b) = (0, 0, 0, 0);
        // SAFETY: a live format and places for the answer.
        let crop = unsafe { AMediaFormat_getRect(f.0.as_ptr(), c"crop".as_ptr(), &mut l, &mut t, &mut r, &mut b) };
        let (left, top, w, h) = if crop && l >= 0 && t >= 0 && r >= l && b >= t { (l as usize, t as usize, (r - l) as usize + 1, (b - t) as usize + 1) } else { (0, 0, width, height) };
        self.layout = Some(Layout {
            left,
            top,
            width: w,
            height: h,
            stride: positive(c"stride").unwrap_or(0).max(width * sample),
            rows: positive(c"slice-height").unwrap_or(0).max(height),
            kind,
        });
        self.color = color_info(f.int(c"color-standard"), f.int(c"color-transfer"), f.int(c"color-range"));
        Ok(())
    }
}

/// Android's colour constants as the codes of H.273, where 2 is "not said".
fn color_info(standard: Option<i32>, transfer: Option<i32>, range: Option<i32>) -> Option<ColorInfo> {
    let (primaries, matrix) = match standard {
        Some(1) => (1, 1),
        Some(2) => (5, 5),
        Some(4) => (6, 6),
        Some(6) => (9, 9),
        _ => (2, 2),
    };
    let transfer = match transfer {
        Some(1) => 8,
        Some(3) => 1,
        Some(6) => 16,
        Some(7) => 18,
        _ => 2,
    };
    if (primaries, transfer) == (2, 2) && range.is_none() {
        return None;
    }
    Some(ColorInfo { primaries, transfer, matrix, full_range: range == Some(1) })
}

impl Layout {
    /// Copies the picture out of `data` as planes without padding, reusing the memory of `planes`.
    fn unpack(&self, data: &[u8], mut planes: Vec<Vec<u8>>) -> Result<(PixelFormat, Vec<Vec<u8>>)> {
        let Layout { left, top, width: w, height: h, stride, rows, kind } = *self;
        let short = || Error::invalid_input("MediaCodec gave a picture smaller than its format");
        planes.resize_with(3, Vec::new);
        planes.iter_mut().for_each(Vec::clear);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let chroma = stride * rows;
        // The last row need not be padded, so rows are looked up one by one.
        let row = |at: usize, len: usize| data.get(at..at + len).ok_or_else(short);
        let sample = if kind == Kind::P010 { 2 } else { 1 };
        planes[0].reserve(w * h * sample);
        planes[1].reserve(cw * ch * sample);
        planes[2].reserve(cw * ch * sample);
        for y in 0..h {
            let r = row((top + y) * stride + left * sample, w * sample)?;
            match kind {
                Kind::P010 => planes[0].extend(r.chunks_exact(2).flat_map(|s| (u16::from_le_bytes([s[0], s[1]]) >> 6).to_le_bytes())),
                _ => planes[0].extend_from_slice(r),
            }
        }
        let [_, u, v] = &mut planes[..] else { return Err(short()) };
        for y in 0..ch {
            let line = top / 2 + y;
            match kind {
                Kind::I420 => {
                    let half = stride.div_ceil(2);
                    let second = chroma + half * rows.div_ceil(2);
                    u.extend_from_slice(row(chroma + line * half + left / 2, cw)?);
                    v.extend_from_slice(row(second + line * half + left / 2, cw)?);
                }
                Kind::Nv12 => {
                    let r = row(chroma + line * stride + left / 2 * 2, cw * 2)?;
                    u.extend(r.chunks_exact(2).map(|s| s[0]));
                    v.extend(r.chunks_exact(2).map(|s| s[1]));
                }
                Kind::P010 => {
                    let r = row(chroma + line * stride + left / 2 * 4, cw * 4)?;
                    u.extend(r.chunks_exact(4).flat_map(|s| (u16::from_le_bytes([s[0], s[1]]) >> 6).to_le_bytes()));
                    v.extend(r.chunks_exact(4).flat_map(|s| (u16::from_le_bytes([s[2], s[3]]) >> 6).to_le_bytes()));
                }
            }
        }
        Ok((if kind == Kind::P010 { PixelFormat::Yuv420p10 } else { PixelFormat::Yuv420p }, planes))
    }
}

impl Decoder for MediaCodecDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        if self.ended {
            self.reset();
        }
        let mut out = Vec::new();
        self.drain(0, &mut out)?;
        self.feed(&packet.data, packet.pts, 0, &mut out)?;
        self.drain(0, &mut out)?;
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        let mut out = Vec::new();
        if !self.fed || self.ended {
            return Ok(out);
        }
        self.feed(&[], 0, END_OF_STREAM, &mut out)?;
        let mut last = Instant::now();
        while !self.ended {
            let before = out.len();
            self.drain(10_000, &mut out)?;
            if out.len() > before {
                last = Instant::now();
            } else if last.elapsed() > STUCK {
                return Err(Error::invalid_input("MediaCodec did not finish the stream"));
            }
        }
        Ok(out)
    }

    fn reset(&mut self) -> bool {
        self.ended = false;
        if !self.fed {
            return true;
        }
        self.fed = false;
        // SAFETY: a live, started codec whose buffers we hold none of.
        unsafe { AMediaCodec_flush(self.codec.as_ptr()) == 0 }
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Video(v) = frame {
            if self.spare.len() < 8 {
                self.spare.push(v.planes);
            }
        }
    }

    fn color_info(&self) -> Option<ColorInfo> {
        self.color
    }
}
