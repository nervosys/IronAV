//! NVIDIA NVDEC provider: H.264, HEVC and AV1 decoding on the GPU through the driver's `nvcuvid`
//! library, loaded at run time like the NVENC provider.
//!
//! The driver's own bitstream parser does the NAL/OBU parsing, reference management and output
//! reordering: packets (Annex B access units, as the MP4 reader produces them, or AV1 temporal
//! units with the av1C configuration OBUs handed over at the start) go in, and
//! decoded pictures come out in display order through callbacks. Host frames retain their
//! original timestamps and use planar YUV or the requested RGB24 conversion.
//!
//! Struct layouts below were read from NVIDIA's `cuviddec.h` / `nvcuvid.h` (nv-codec-headers
//! n13.x) with `clang -fdump-record-layouts`; the tests pin their sizes. Only 8- and 10-bit 4:2:0 is
//! accepted, and the GPU is asked first whether it can decode the stream.

// `c_ulong` is 32 bits on Windows and 64 on Linux: conversions into it are needed on one only
#![allow(clippy::useless_conversion)]

mod rgb;

use ironav_core::{CodecId, ColorInfo, Decoder, Error, ErrorCode, FieldOrder, Frame, Packet, PixelFormat, Result, StreamParams, VideoFrame, VideoRgbOutput, VideoSampling};
use crate::driver::load;
use libloading::Library;
use std::collections::VecDeque;
use std::ffi::{c_ulong, c_void};
use std::ptr;

/// Codecs this provider can decode.
pub const DECODE_CODECS: &[CodecId] = &[CodecId::H264, CodecId::Hevc, CodecId::Av1];

const CODEC_H264: u32 = 4;
const CODEC_HEVC: u32 = 8;
const CODEC_AV1: u32 = 11;
const CHROMA_420: u32 = 1;
const SURFACE_NV12: u32 = 0;
const SURFACE_P016: u32 = 1;
const DEINTERLACE_WEAVE: u32 = 0;
const CREATE_PREFER_CUVID: u32 = 4;
const PKT_ENDOFSTREAM: u32 = 1;
const PKT_TIMESTAMP: u32 = 2;
const PKT_ENDOFPICTURE: u32 = 8;
const MEM_HOST: u32 = 1;
const MEM_DEVICE: u32 = 2;

#[repr(C)]
/// `unsigned long` fields of CUVIDDECODECREATEINFO are 4 bytes on Windows and 8 on Linux, so they
/// are `c_ulong`; the enums and `short`s keep their own sizes.
struct CreateInfo {
    width: c_ulong,
    height: c_ulong,
    num_decode_surfaces: c_ulong,
    codec: u32,
    chroma_format: u32,
    creation_flags: c_ulong,
    bit_depth_minus8: c_ulong,
    intra_decode_only: c_ulong,
    max_width: c_ulong,
    max_height: c_ulong,
    reserved1: c_ulong,
    display_area: [i16; 4],
    output_format: u32,
    deinterlace: u32,
    target_width: c_ulong,
    target_height: c_ulong,
    num_output_surfaces: c_ulong,
    vid_lock: *mut c_void,
    target_rect: [i16; 4],
    enable_histogram: c_ulong,
    enable_decode_features: c_ulong,
    reserved2: [c_ulong; 3],
}

#[repr(C)]
struct ParserParams {
    codec: u32,
    max_num_decode_surfaces: u32,
    clock_rate: u32,
    error_threshold: u32,
    max_display_delay: u32,
    flags: u32,
    reserved1: [u32; 4],
    user_data: *mut c_void,
    on_sequence: Option<unsafe extern "system" fn(*mut c_void, *const VideoFormat) -> i32>,
    on_decode: Option<unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32>,
    on_display: Option<unsafe extern "system" fn(*mut c_void, *const DispInfo) -> i32>,
    on_operating_point: *mut c_void,
    on_sei: *mut c_void,
    reserved2: [*mut c_void; 5],
    ext_video_info: *mut c_void,
}

#[repr(C)]
struct SourcePacket {
    // `unsigned long` in the header: 4 bytes on Windows, 8 on Linux.
    flags: c_ulong,
    payload_size: c_ulong,
    payload: *const u8,
    timestamp: i64,
}

#[repr(C)]
struct DispInfo {
    picture_index: i32,
    progressive_frame: i32,
    top_field_first: i32,
    repeat_first_field: i32,
    timestamp: i64,
}

#[repr(C)]
struct VideoFormat {
    codec: u32,
    frame_rate_num: u32,
    frame_rate_den: u32,
    progressive: u8,
    bit_depth_luma_minus8: u8,
    bit_depth_chroma_minus8: u8,
    min_num_decode_surfaces: u8,
    coded_width: u32,
    coded_height: u32,
    display_area: [i32; 4], // left, top, right, bottom
    chroma_format: u32,
    bitrate: u32,
    aspect: [i32; 2],
    signal: [u8; 4],
    seqhdr_data_length: u32,
}

/// The colour description in a CUVIDEOFORMAT's video_signal_description: byte 0 holds video_format
/// in its low 3 bits and video_full_range_flag in bit 3, then the three H.273 code points.
/// A 0 code point is treated as unspecified; `None` when the stream says nothing at all.
fn color_of(signal: [u8; 4]) -> Option<ColorInfo> {
    let code = |v: u8| if v == 0 { 2 } else { v };
    let c = ColorInfo { primaries: code(signal[1]), transfer: code(signal[2]), matrix: code(signal[3]), full_range: signal[0] & 8 != 0 };
    (c != ColorInfo::UNSPECIFIED).then_some(c)
}

/// CUVIDEOFORMATEX: the format followed by raw sequence header bytes (the union with
/// CUVIDAV1SEQHDR is 1024 bytes either way).
#[repr(C)]
struct FormatEx {
    format: VideoFormat,
    seqhdr: [u8; 1024],
}

#[repr(C)]
struct ProcParams {
    progressive_frame: i32,
    second_field: i32,
    top_field_first: i32,
    unpaired_field: i32,
    reserved_flags: u32,
    reserved_zero: u32,
    raw_input_dptr: u64,
    raw_input_pitch: u32,
    raw_input_format: u32,
    raw_output_dptr: u64,
    raw_output_pitch: u32,
    reserved1: u32,
    output_stream: *mut c_void,
    reserved: [u32; 46],
    histogram_dptr: *mut u64,
    proc_ext: *mut c_void,
}

#[repr(C)]
struct Caps {
    codec: u32,
    chroma_format: u32,
    bit_depth_minus8: u32,
    reserved1: [u32; 3],
    is_supported: u8,
    num_nvdecs: u8,
    output_format_mask: u16,
    max_width: u32,
    max_height: u32,
    max_mb_count: u32,
    min_width: u16,
    min_height: u16,
    rest: [u8; 44],
}

#[repr(C)]
struct Memcpy2D {
    src_x_bytes: u64,
    src_y: u64,
    src_type: u32,
    src_host: *const c_void,
    src_device: u64,
    src_array: *mut c_void,
    src_pitch: u64,
    dst_x_bytes: u64,
    dst_y: u64,
    dst_type: u32,
    dst_host: *mut c_void,
    dst_device: u64,
    dst_array: *mut c_void,
    dst_pitch: u64,
    width_bytes: u64,
    height: u64,
}

type CuResult = i32;
type FnCreateParser = unsafe extern "system" fn(*mut *mut c_void, *mut ParserParams) -> CuResult;
type FnParse = unsafe extern "system" fn(*mut c_void, *mut SourcePacket) -> CuResult;
type FnDestroy = unsafe extern "system" fn(*mut c_void) -> CuResult;
type FnCreateDecoder = unsafe extern "system" fn(*mut *mut c_void, *mut CreateInfo) -> CuResult;
type FnDecodePicture = unsafe extern "system" fn(*mut c_void, *mut c_void) -> CuResult;
type FnMap = unsafe extern "system" fn(*mut c_void, i32, *mut u64, *mut u32, *mut ProcParams) -> CuResult;
type FnUnmap = unsafe extern "system" fn(*mut c_void, u64) -> CuResult;
type FnCaps = unsafe extern "system" fn(*mut Caps) -> CuResult;
type FnMemcpy2D = unsafe extern "system" fn(*const Memcpy2D) -> CuResult;
type FnAllocHost = unsafe extern "system" fn(*mut *mut c_void, usize) -> CuResult;
type FnSetCtx = unsafe extern "system" fn(*mut c_void) -> CuResult;

/// Entry points copied out of the libraries, which [`NvdecDecoder`] keeps loaded.
#[derive(Clone, Copy)]
struct Api {
    create_parser: FnCreateParser,
    parse: FnParse,
    destroy_parser: FnDestroy,
    create_decoder: FnCreateDecoder,
    decode_picture: FnDecodePicture,
    map: FnMap,
    unmap: FnUnmap,
    destroy_decoder: FnDestroy,
    caps: FnCaps,
    memcpy2d: FnMemcpy2D,
}

/// Page-locked staging for a CUDA download. The owning decoder keeps the driver loaded and
/// binds its CUDA context before using, replacing, or dropping this allocation.
struct ReadbackBuffer {
    alloc: FnAllocHost,
    free: FnDestroy,
    ptr: *mut c_void,
    capacity: usize,
}

impl ReadbackBuffer {
    fn reserve(&mut self, bytes: usize) -> Option<*mut c_void> {
        if bytes > self.capacity {
            let mut ptr = ptr::null_mut();
            // SAFETY: CUDA writes a host allocation pointer on success.
            if unsafe { (self.alloc)(&mut ptr, bytes) } != 0 || ptr.is_null() {
                return None;
            }
            self.clear();
            self.ptr = ptr;
            self.capacity = bytes;
        }
        Some(self.ptr)
    }

    fn clear(&mut self) {
        if !self.ptr.is_null() {
            // SAFETY: The copy is over, and this pointer came from CUDA.
            unsafe { (self.free)(self.ptr) };
            self.ptr = ptr::null_mut();
            self.capacity = 0;
        }
    }
}

impl Drop for ReadbackBuffer {
    fn drop(&mut self) {
        self.clear();
    }
}

fn unavailable(msg: impl Into<String>) -> Error {
    Error::new(ErrorCode::HardwareUnavailable, msg)
        .hint("run `ironav hw probe` to see what is detected; NVDEC needs an NVIDIA GPU and driver")
}

fn cu(r: CuResult, what: &str) -> Result<()> {
    if r == 0 {
        Ok(())
    } else {
        Err(Error::new(ErrorCode::Internal, format!("NVDEC: {what} failed with CUDA error {r}")))
    }
}

/// Size of the display rectangle `[left, top, right, bottom]` if it lies inside the coded picture
/// (`0 <= left < right <= coded_width` and likewise for height), else `None`. The subtraction is
/// checked and the bounds are compared in `i64`, so hostile values from the parser cannot overflow.
fn display_rect_size(area: [i32; 4], coded_width: u32, coded_height: u32) -> Option<(u32, u32)> {
    let [l, t, r, b] = area;
    let w = r.checked_sub(l)?;
    let h = b.checked_sub(t)?;
    let inside = l >= 0
        && t >= 0
        && w > 0
        && h > 0
        && i64::from(r) <= i64::from(coded_width)
        && i64::from(b) <= i64::from(coded_height);
    inside.then_some((w as u32, h as u32))
}

/// Prefix of CUVIDPICPARAMS, whose remaining fields are passed through to the driver.
#[repr(C)]
struct PictureParams {
    width_in_macroblocks: i32,
    height_in_macroblocks: i32,
    picture_index: i32,
}

struct PendingRgb {
    picture_index: i32,
    mapping: u64,
    bytes: usize,
    pts: i64,
    order: FieldOrder,
    slot: usize,
}

struct CopyingRgb {
    lane: usize,
    slot: usize,
    pts: i64,
    order: FieldOrder,
}

/// Everything the parser callbacks touch. It lives on the heap so its address, handed to the
/// parser as the user pointer, never changes.
struct State {
    api: Api,
    codec: CodecId,
    /// Display size the stream declared; the decoded pictures must match it.
    width: u32,
    height: u32,
    /// Bits per sample the caller expects (8 or 10); the stream must have the same depth.
    bits: u8,
    decoder: *mut c_void,
    /// Coded size of the current decoder; the display rectangle must lie inside it.
    coded_width: u32,
    /// Coded height of the current decoder, for locating the chroma plane in a mapped frame.
    coded_height: u32,
    display: [i32; 4],
    /// The colour description of the current sequence, as the parser reports it.
    color: Option<ColorInfo>,
    sampling: Option<VideoSampling>,
    out: VecDeque<(Frame, FieldOrder)>,
    /// Host copy of the interleaved chroma plane, kept between pictures.
    uv_scratch: Vec<u8>,
    /// Declared before `readback` so its worker threads join before pinned buffers are freed.
    rgb_copier: std::cell::OnceCell<Option<rgb::ReadbackCopier>>,
    readback: Option<[ReadbackBuffer; rgb::DOWNLOAD_SLOTS]>,
    rgb_output: Option<VideoRgbOutput>,
    rgb_kernel: Option<rgb::RgbKernel>,
    pending_rgb: Option<PendingRgb>,
    copying_rgb: VecDeque<CopyingRgb>,
    delivered_frame: bool,
    error: Option<Error>,
}

impl State {
    fn fail(&mut self, e: Error) -> i32 {
        self.error.get_or_insert(e);
        0
    }

    fn on_sequence(&mut self, f: &VideoFormat) -> i32 {
        let want = match self.codec {
            CodecId::Hevc => CODEC_HEVC,
            CodecId::Av1 => CODEC_AV1,
            _ => CODEC_H264,
        };
        if f.codec != want {
            return self.fail(Error::invalid_input(format!("the bitstream is not {}", self.codec.name())));
        }
        let stream_bits = f.bit_depth_luma_minus8 + 8;
        if f.chroma_format != CHROMA_420 || f.bit_depth_luma_minus8 != f.bit_depth_chroma_minus8 || !matches!(stream_bits, 8 | 10) {
            return self.fail(
                Error::new(
                    ErrorCode::UnsupportedCodec,
                    format!("NVDEC provider handles 8-bit and 10-bit 4:2:0; the stream is {stream_bits}-bit with chroma format {}", f.chroma_format),
                )
                .hint("convert the source to yuv420p or yuv420p10le first"),
            );
        }
        if stream_bits != self.bits {
            return self.fail(Error::new(
                ErrorCode::UnsupportedFormat,
                format!("the stream is {stream_bits}-bit but was declared {}-bit", self.bits),
            ));
        }
        // Copies are offset and sized from this rectangle, so it must lie inside the coded picture first.
        let Some((dw, dh)) = display_rect_size(f.display_area, f.coded_width, f.coded_height) else {
            return self.fail(Error::invalid_input(format!(
                "the stream's display area {:?} does not lie inside its {}x{} coded picture",
                f.display_area, f.coded_width, f.coded_height
            )));
        };
        if (dw, dh) != (self.width, self.height) {
            return self.fail(
                Error::new(ErrorCode::UnsupportedFormat, format!("the stream is {dw}x{dh} but was declared {}x{}; changing resolution mid-stream is not supported", self.width, self.height)),
            );
        }
        let mut caps = Caps {
            codec: f.codec,
            chroma_format: f.chroma_format,
            bit_depth_minus8: f.bit_depth_luma_minus8 as u32,
            reserved1: [0; 3],
            is_supported: 0,
            num_nvdecs: 0,
            output_format_mask: 0,
            max_width: 0,
            max_height: 0,
            max_mb_count: 0,
            min_width: 0,
            min_height: 0,
            rest: [0; 44],
        };
        // SAFETY: `caps` is a correctly laid-out CUVIDDECODECAPS the driver fills in.
        let r = unsafe { (self.api.caps)(&mut caps) };
        if r != 0 {
            return self.fail(Error::new(ErrorCode::Internal, format!("NVDEC: cuvidGetDecoderCaps failed with CUDA error {r}")));
        }
        let (min_w, min_h) = (caps.min_width as u32, caps.min_height as u32);
        if caps.is_supported == 0 || f.coded_width > caps.max_width || f.coded_height > caps.max_height || f.coded_width < min_w || f.coded_height < min_h {
            return self.fail(
                Error::new(
                    ErrorCode::HardwareUnavailable,
                    format!(
                        "this GPU's NVDEC cannot decode {} at {}x{} (it supports {min_w}x{min_h} to {}x{})",
                        self.codec.name(),
                        f.coded_width,
                        f.coded_height,
                        caps.max_width,
                        caps.max_height
                    ),
                )
                .hint(if self.codec == CodecId::Av1 {
                    "set hwaccel to \"off\" to use the software decoder, which decodes AV1 key and intra-only frames only"
                } else {
                    "set hwaccel to \"off\" to use the software decoder"
                }),
            );
        }

        // A new sequence replaces the decoder (the old one may differ in size or DPB depth).
        if let Err(e) = self.finish_rgb(true, true) {
            return self.fail(e);
        }
        if !self.decoder.is_null() {
            // SAFETY: the decoder was created by us and is not in use during a sequence change.
            unsafe { (self.api.destroy_decoder)(self.decoder) };
            self.decoder = ptr::null_mut();
        }
        // A queued RGB download keeps the last displayed picture mapped while the parser decodes
        // on. The parser's minimum often hands that surface straight back, and decoding into it has
        // to wait for the download first: 287 of 600 pictures of a 720p High profile H.264 clip,
        // 274 of 600 of a 1080p AV1 clip (two spares still left 127). These spares stop that;
        // HEVC's minimum already leaves room.
        let spare = match self.codec {
            CodecId::H264 => 2,
            CodecId::Av1 => 3,
            _ => 0,
        };
        let surfaces = (f.min_num_decode_surfaces as u32).max(1) + spare;
        let mut info = CreateInfo {
            width: f.coded_width.into(),
            height: f.coded_height.into(),
            num_decode_surfaces: surfaces.into(),
            codec: f.codec,
            chroma_format: f.chroma_format,
            creation_flags: CREATE_PREFER_CUVID.into(),
            bit_depth_minus8: (self.bits - 8).into(),
            intra_decode_only: 0,
            max_width: f.coded_width.into(),
            max_height: f.coded_height.into(),
            reserved1: 0,
            display_area: [0; 4],
            output_format: if self.bits == 10 { SURFACE_P016 } else { SURFACE_NV12 },
            deinterlace: DEINTERLACE_WEAVE,
            target_width: f.coded_width.into(),
            target_height: f.coded_height.into(),
            num_output_surfaces: 2,
            vid_lock: ptr::null_mut(),
            target_rect: [0; 4],
            enable_histogram: 0,
            enable_decode_features: 0,
            reserved2: [0; 3],
        };
        // SAFETY: `info` is a fully initialised CUVIDDECODECREATEINFO.
        let r = unsafe { (self.api.create_decoder)(&mut self.decoder, &mut info) };
        if r != 0 {
            self.decoder = ptr::null_mut();
            return self.fail(Error::new(ErrorCode::HardwareUnavailable, format!("NVDEC could not create a decoder (CUDA error {r})")));
        }
        self.coded_width = f.coded_width;
        self.coded_height = f.coded_height;
        self.display = f.display_area;
        self.color = color_of(f.signal);
        surfaces as i32
    }

    fn on_decode(&mut self, pic: *mut c_void) -> i32 {
        if self.decoder.is_null() {
            return self.fail(Error::new(ErrorCode::Internal, "NVDEC: picture arrived before the sequence header"));
        }
        if self.pending_rgb.as_ref().is_some_and(|pending| {
            // SAFETY: The parser supplies a live CUVIDPICPARAMS to this callback.
            pending.picture_index == unsafe { (*pic.cast::<PictureParams>()).picture_index }
        }) {
            // NVDEC can reuse the decode surface after its output processing has finished.
            if let Err(e) = self.finish_rgb(true, true) {
                return self.fail(e);
            }
        }
        // SAFETY: `pic` is the parser's CUVIDPICPARAMS, passed straight through.
        let r = unsafe { (self.api.decode_picture)(self.decoder, pic) };
        if r != 0 {
            return self.fail(Error::invalid_input(format!("NVDEC could not decode a picture (CUDA error {r}); the stream may be corrupt")));
        }
        1
    }

    fn on_display(&mut self, d: &DispInfo) -> i32 {
        if self.sampling.as_mut().is_some_and(|sample| !sample.keep(d.timestamp)) {
            return 1;
        }
        // Weave leaves both fields in the output. Keep their order with the picture.
        let order = if d.progressive_frame != 0 {
            FieldOrder::Progressive
        } else if d.repeat_first_field < 0 {
            FieldOrder::Unknown
        } else if d.top_field_first != 0 {
            FieldOrder::TopFirst
        } else {
            FieldOrder::BottomFirst
        };
        match self.fetch(d, order) {
            Ok(Some(f)) => {
                self.out.push_back((f, order));
                1
            }
            Ok(None) => 1,
            Err(e) => self.fail(e),
        }
    }

    /// Read a displayed frame, optionally leaving its RGB download pending.
    fn fetch(&mut self, d: &DispInfo, order: FieldOrder) -> Result<Option<Frame>> {
        let matrix = self.rgb_output.and_then(|request| {
            (request.coefficients)(self.height, self.color.or(request.container_color))
        });
        let stream = if matrix.is_some() && self.delivered_frame
            && self.sampling.is_none() && self.readback.is_some()
        {
            self.rgb_kernel.as_mut().and_then(rgb::RgbKernel::download_stream)
        } else {
            None
        };
        let mut proc: ProcParams = ProcParams {
            progressive_frame: d.progressive_frame,
            second_field: 0,
            top_field_first: d.top_field_first,
            unpaired_field: 0,
            reserved_flags: 0,
            reserved_zero: 0,
            raw_input_dptr: 0,
            raw_input_pitch: 0,
            raw_input_format: 0,
            raw_output_dptr: 0,
            raw_output_pitch: 0,
            reserved1: 0,
            // NVDEC post-processing, the RGB kernel, and the copy must be ordered together.
            output_stream: stream.unwrap_or(ptr::null_mut()),
            reserved: [0; 46],
            histogram_dptr: ptr::null_mut(),
            proc_ext: ptr::null_mut(),
        };
        let (mut dptr, mut pitch) = (0u64, 0u32);
        // SAFETY: This is a picture index the parser just reported.
        cu(unsafe { (self.api.map)(self.decoder, d.picture_index, &mut dptr, &mut pitch, &mut proc) }, "cuvidMapVideoFrame")?;
        if let Some(matrix) = matrix {
            let surface = self.rgb_surface(dptr, pitch);
            if stream.is_some() && self.rgb_kernel.is_some() {
                if self.copying_rgb.len() >= 2 {
                    self.finish_one_copy(true, true);
                }
                let next_slot = (0..rgb::DOWNLOAD_SLOTS)
                    .find(|&slot| {
                        self.pending_rgb.as_ref().is_none_or(|pending| pending.slot != slot)
                            && self.copying_rgb.iter().all(|copying| copying.slot != slot)
                    })
                    .expect("free staging slot");
                let queued = {
                    let kernel = self.rgb_kernel.as_mut().expect("RGB kernel");
                    let staging = &mut self.readback.as_mut().expect("staging for RGB stream")[next_slot];
                    // SAFETY: The mapping and staging allocation stay live until `next_slot` completes.
                    // The FIFO stream orders this kernel after any prior download finishes reading
                    // `kernel.output`, and writes into the disjoint staging slot.
                    unsafe { kernel.queue(surface, matrix, staging, next_slot) }
                };
                if let Some(bytes) = queued {
                    let prev = self.pending_rgb.replace(PendingRgb {
                        picture_index: d.picture_index,
                        mapping: dptr,
                        bytes,
                        pts: d.timestamp,
                        order,
                        slot: next_slot,
                    });
                    if let Some(prev) = prev {
                        let finished = self.rgb_kernel.as_ref().expect("pending RGB kernel").finish_download(prev.slot, true);
                        self.retire_rgb(prev, finished, true, true)?;
                    }
                    return Ok(None);
                }
                // Mapping may have queued work even if the download could not be queued.
                if let Err(e) = self.rgb_kernel.as_ref().expect("RGB kernel").drain_downloads() {
                    // SAFETY: This is the current mapping, which cannot yield a usable frame.
                    unsafe { (self.api.unmap)(self.decoder, dptr) };
                    return Err(e);
                }
            }
            if let Err(e) = self.finish_rgb(true, true) {
                // SAFETY: The current mapping has not been submitted to the RGB kernel.
                unsafe { (self.api.unmap)(self.decoder, dptr) };
                return Err(e);
            }
            if let Some(kernel) = self.rgb_kernel.as_mut() {
                // SAFETY: The current mapping stays live until the synchronous copy returns.
                if let Some(rgb) = unsafe { kernel.render(surface, matrix, self.readback.as_mut().map(|buffers| &mut buffers[0])) } {
                    // SAFETY: The kernel and copy are complete.
                    unsafe { (self.api.unmap)(self.decoder, dptr) };
                    return Ok(Some(self.rgb_frame(d.timestamp, rgb)));
                }
                self.rgb_kernel = None;
            }
        } else if let Err(e) = self.finish_rgb(true, true) {
            // SAFETY: The current mapping has not been copied yet.
            unsafe { (self.api.unmap)(self.decoder, dptr) };
            return Err(e);
        }
        let mut uv = std::mem::take(&mut self.uv_scratch);
        let copied = self.copy_planes(dptr, pitch, &mut uv);
        // SAFETY: `dptr` came from the successful map above.
        unsafe { (self.api.unmap)(self.decoder, dptr) };
        let (w, h) = (self.width as usize, self.height as usize);
        let mut y = match copied {
            Ok(y) => y,
            Err(e) => {
                self.uv_scratch = uv;
                return Err(e);
            }
        };
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let (planes, pix_fmt) = if self.bits == 10 {
            // P016 keeps the 10 bits in the top of each 16-bit word; yuv420p10le wants them at the bottom.
            let low = |p: &[u8]| (u16::from_le_bytes([p[0], p[1]]) >> 6).to_le_bytes();
            for sample in y.as_chunks_mut::<2>().0 {
                *sample = low(sample);
            }
            let (mut u, mut v) = (vec![0u8; cw * ch * 2], vec![0u8; cw * ch * 2]);
            for ((u, v), p) in u.as_chunks_mut::<2>().0.iter_mut().zip(v.as_chunks_mut::<2>().0).zip(uv.as_chunks::<4>().0) {
                *u = low(&p[0..2]);
                *v = low(&p[2..4]);
            }
            (vec![y, u, v], PixelFormat::Yuv420p10)
        } else {
            let (mut u, mut v) = (vec![0u8; cw * ch], vec![0u8; cw * ch]);
            for ((u, v), p) in u.iter_mut().zip(v.iter_mut()).zip(uv.as_chunks::<2>().0) {
                *u = p[0];
                *v = p[1];
            }
            (vec![y, u, v], PixelFormat::Yuv420p)
        };
        self.uv_scratch = uv;
        Ok(Some(Frame::Video(VideoFrame { width: self.width, height: self.height, pix_fmt, pts: d.timestamp, planes })))
    }

    fn rgb_surface(&self, dptr: u64, pitch: u32) -> rgb::Surface {
        let sample_bytes = if self.bits == 10 { 2 } else { 1 };
        let left = (self.display[0].max(0) as u64 & !1) * u64::from(sample_bytes);
        let top = self.display[1].max(0) as u64 & !1;
        let coded_rows = (u64::from(self.coded_height) + 1) & !1;
        let row_bytes = u64::from(pitch);
        rgb::Surface {
            luma: dptr + row_bytes * top + left,
            chroma: dptr + row_bytes * (coded_rows + top / 2) + left,
            pitch,
            width: self.width,
            height: self.height,
            sample_bytes,
        }
    }

    fn finish_one_copy(&mut self, wait: bool, emit: bool) -> bool {
        let Some(lane) = self.copying_rgb.front().map(|copying| copying.lane) else {
            return true;
        };
        let copier = self
            .rgb_copier
            .get()
            .and_then(|copier| copier.as_ref())
            .expect("active RGB copier");
        let rgb = if wait { copier.finish(lane) } else { copier.try_finish(lane) };
        if !wait && rgb.is_none() {
            return false;
        }
        let copying = self.copying_rgb.pop_front().expect("copying RGB frame");
        if emit {
            if let Some(rgb) = rgb {
                self.out.push_back((self.rgb_frame(copying.pts, rgb), copying.order));
            }
        }
        true
    }

    fn finish_copies(&mut self, wait: bool, emit: bool) -> bool {
        while !self.copying_rgb.is_empty() {
            if !self.finish_one_copy(wait, emit) {
                return false;
            }
        }
        true
    }

    fn finish_rgb(&mut self, wait: bool, emit: bool) -> Result<()> {
        if !self.finish_copies(wait, emit) {
            return Ok(());
        }
        let Some(slot) = self.pending_rgb.as_ref().map(|pending| pending.slot) else {
            return Ok(());
        };
        let finished = self.rgb_kernel.as_ref().expect("pending RGB kernel").finish_download(slot, wait);
        if matches!(finished, Ok(false)) {
            return Ok(());
        }
        let pending = self.pending_rgb.take().expect("pending RGB frame");
        self.retire_rgb(pending, finished, emit, false)
    }

    fn retire_rgb(&mut self, pending: PendingRgb, finished: Result<bool>, emit: bool, offload: bool) -> Result<()> {
        // SAFETY: The event/stream has completed or reported an error. There is no further use
        // of the output surface by the renderer.
        let unmap = unsafe { (self.api.unmap)(self.decoder, pending.mapping) };
        finished?;
        cu(unmap, "cuvidUnmapVideoFrame")?;
        if emit {
            let ptr = self.readback.as_ref().expect("staging for queued RGB")[pending.slot].ptr.cast::<u8>();
            if offload && pending.bytes >= rgb::PREPARED_RGB_BYTES {
                self.rgb_copier.get_or_init(rgb::ReadbackCopier::new);
                if let Some(Some(copier)) = self.rgb_copier.get_mut() {
                    // SAFETY: At most one copy lane is busy here, `pending.slot` is disjoint from
                    // the active GPU slot and any other in-flight copy, and `finish_one_copy` /
                    // `finish_copies` always drains this lane before `readback[pending.slot]` is
                    // reused, reallocated, or freed.
                    if let Some(lane) = unsafe { copier.start(ptr, pending.bytes) } {
                        self.copying_rgb.push_back(CopyingRgb {
                            lane,
                            slot: pending.slot,
                            pts: pending.pts,
                            order: pending.order,
                        });
                        return Ok(());
                    }
                }
            }
            // SAFETY: The completed CUDA copy initialized this many bytes of the live buffer.
            let bytes = unsafe { std::slice::from_raw_parts(ptr, pending.bytes) };
            let rgb = rgb::copy_readback(bytes);
            self.out.push_back((self.rgb_frame(pending.pts, rgb), pending.order));
        }
        Ok(())
    }

    fn rgb_frame(&self, pts: i64, rgb: Vec<u8>) -> Frame {
        Frame::Video(VideoFrame {
            width: self.width, height: self.height, pix_fmt: PixelFormat::Rgb24,
            pts, planes: vec![rgb],
        })
    }

    /// NV12 luma and interleaved chroma of the display area, as tightly packed host buffers.
    /// The chroma goes into `uv`, which is reused between pictures so it is not reallocated
    /// (and page-faulted in) for every one.
    fn copy_planes(&mut self, dptr: u64, pitch: u32, uv: &mut Vec<u8>) -> Result<Vec<u8>> {
        // Refuse rather than copy from outside the mapped picture (the sequence callback checks this too).
        if display_rect_size(self.display, self.coded_width, self.coded_height).is_none() {
            return Err(Error::invalid_input(format!(
                "the stream's display area {:?} does not lie inside its {}x{} coded picture",
                self.display, self.coded_width, self.coded_height
            )));
        }
        let (w, h) = (self.width as usize, self.height as usize);
        let bps = if self.bits == 10 { 2 } else { 1 };
        let (left, top) = ((self.display[0].max(0) as u64 & !1) * bps as u64, self.display[1].max(0) as u64 & !1);
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        uv.resize(cw * 2 * ch * bps, 0);
        // Mapped frames keep the chroma plane right after the luma plane, whose height is the
        // coded height rounded up to even.
        let coded_rows = (self.coded_height as u64 + 1) & !1;
        let chroma_base = dptr + pitch as u64 * coded_rows;
        let memcpy = self.api.memcpy2d;
        let copy = |src: u64, src_y: u64, dst: *mut c_void, width: usize, rows: usize| -> Result<()> {
            let m = Memcpy2D {
                src_x_bytes: left,
                src_y,
                src_type: MEM_DEVICE,
                src_host: ptr::null(),
                src_device: src,
                src_array: ptr::null_mut(),
                src_pitch: pitch as u64,
                dst_x_bytes: 0,
                dst_y: 0,
                dst_type: MEM_HOST,
                dst_host: dst,
                dst_device: 0,
                dst_array: ptr::null_mut(),
                dst_pitch: width as u64,
                width_bytes: width as u64,
                height: rows as u64,
            };
            // SAFETY: the destination holds `width * rows` bytes and the source is a mapped frame.
            cu(unsafe { memcpy(&m) }, "cuMemcpy2D")
        };
        let width = w * bps;
        let chroma_row = (coded_rows - top / 2) as usize;
        // Equal row widths let one transfer cover both planes. Limit the extra work to
        // one coding block of intervening padding. Other crops use the regular copies.
        if w == cw * 2 && chroma_row.checked_sub(h).is_some_and(|padding| padding <= 64) {
            let rows = chroma_row + ch;
            if let Some(staging) = self.readback.as_mut().and_then(|buffers| buffers[0].reserve(width * rows)) {
                if copy(dptr, top, staging, width, rows).is_ok() {
                    // SAFETY: The synchronous CUDA copy filled the entire region.
                    let buffer = unsafe { std::slice::from_raw_parts(staging.cast::<u8>(), width * rows) };
                    uv.copy_from_slice(&buffer[width * chroma_row..]);
                    return Ok(buffer[..width * h].to_vec());
                }
            }
            // Allocation or combined transfer unavailable. Keep using ordinary host buffers.
            self.readback = None;
        }
        let mut y = vec![0u8; width * h];
        copy(dptr, top, y.as_mut_ptr().cast(), width, h)?;
        copy(chroma_base, top / 2, uv.as_mut_ptr().cast(), cw * 2 * bps, ch)?;
        Ok(y)
    }
}

unsafe extern "system" fn sequence_cb(user: *mut c_void, f: *const VideoFormat) -> i32 {
    // SAFETY: `user` is the State pointer given to the parser; `f` is valid for the call.
    unsafe { (*user.cast::<State>()).on_sequence(&*f) }
}
unsafe extern "system" fn decode_cb(user: *mut c_void, pic: *mut c_void) -> i32 {
    // SAFETY: as above.
    unsafe { (*user.cast::<State>()).on_decode(pic) }
}
unsafe extern "system" fn display_cb(user: *mut c_void, d: *const DispInfo) -> i32 {
    // SAFETY: as above. A null `d` marks end of stream in some driver versions.
    unsafe {
        if d.is_null() {
            return 1;
        }
        (*user.cast::<State>()).on_display(&*d)
    }
}

pub struct NvdecDecoder {
    _cuvid: Library,
    cuda: Library,
    ctx: *mut c_void,
    dev: i32,
    state: *mut State,
    parser: *mut c_void,
    set_ctx: FnSetCtx,
    flushed: bool,
    last_orders: Vec<FieldOrder>,
    /// The parser's codec id, kept so `reset` can make a new parser.
    parser_codec: u32,
    /// AV1 configuration OBUs given to the parser; it may read them after creation.
    _seqhdr: Option<Box<FormatEx>>,
}

// SAFETY: the decoder is moved between threads, never shared, and the CUDA context is bound to
// the calling thread before every driver call.
unsafe impl Send for NvdecDecoder {}

impl NvdecDecoder {
    /// Open a decoder for `codec` on the first NVIDIA GPU. `width` and `height` are the
    /// stream's display size; frames of any other size are rejected.
    /// `bits` is the sample depth of the stream, 8 or 10. `extradata` is the stream's codec
    /// configuration; for AV1 its configuration OBUs (the sequence header) go to the parser.
    pub fn new(codec: CodecId, width: u32, height: u32, bits: u8, extradata: &[u8]) -> Result<Self> {
        let parser_codec = match codec {
            CodecId::H264 => CODEC_H264,
            CodecId::Hevc => CODEC_HEVC,
            CodecId::Av1 => CODEC_AV1,
            other => return Err(Error::invalid_arg(format!("NVDEC provider cannot decode {}", other.name())).alternatives(["h264", "hevc", "av1"])),
        };
        // An AV1CodecConfigurationRecord starts with a 4-byte header the parser does not take (as
        // FFmpeg's cuviddec does); a larger sequence header than fits is left to the key frames, which
        // carry one too.
        let config = if extradata.len() >= 4 && extradata[0] & 0x80 != 0 { &extradata[4..] } else { extradata };
        let seqhdr = (codec == CodecId::Av1 && !config.is_empty() && config.len() <= 1024).then(|| {
            // SAFETY: FormatEx is plain integers and bytes, for which all zeroes is valid.
            let mut x: Box<FormatEx> = Box::new(unsafe { std::mem::zeroed() });
            x.seqhdr[..config.len()].copy_from_slice(config);
            x.format.seqhdr_data_length = config.len() as u32;
            x
        });
        let cuvid = load(&if cfg!(windows) { vec!["nvcuvid.dll"] } else { vec!["libnvcuvid.so.1", "libnvcuvid.so"] })
            .map_err(|e| unavailable(format!("NVDEC driver library not found ({e})")))?;
        let cuda = load(&if cfg!(windows) { vec!["nvcuda.dll"] } else { vec!["libcuda.so.1"] })
            .map_err(|e| unavailable(format!("CUDA driver library not found ({e})")))?;

        // SAFETY: symbols are looked up by name and cast to the prototypes in NVIDIA's headers.
        unsafe {
            macro_rules! sym {
                ($lib:expr, $name:literal, $ty:ty) => {
                    *$lib.get::<$ty>(concat!($name, "\0").as_bytes()).map_err(|e| unavailable(format!("{} entry point missing: {e}", $name)))?
                };
            }
            let api = Api {
                create_parser: sym!(cuvid, "cuvidCreateVideoParser", FnCreateParser),
                parse: sym!(cuvid, "cuvidParseVideoData", FnParse),
                destroy_parser: sym!(cuvid, "cuvidDestroyVideoParser", FnDestroy),
                create_decoder: sym!(cuvid, "cuvidCreateDecoder", FnCreateDecoder),
                decode_picture: sym!(cuvid, "cuvidDecodePicture", FnDecodePicture),
                map: sym!(cuvid, "cuvidMapVideoFrame64", FnMap),
                unmap: sym!(cuvid, "cuvidUnmapVideoFrame64", FnUnmap),
                destroy_decoder: sym!(cuvid, "cuvidDestroyDecoder", FnDestroy),
                caps: sym!(cuvid, "cuvidGetDecoderCaps", FnCaps),
                memcpy2d: sym!(cuda, "cuMemcpy2D_v2", FnMemcpy2D),
            };
            let cu_init = sym!(cuda, "cuInit", unsafe extern "system" fn(u32) -> i32);
            let cu_dev = sym!(cuda, "cuDeviceGet", unsafe extern "system" fn(*mut i32, i32) -> i32);
            let cu_retain = sym!(cuda, "cuDevicePrimaryCtxRetain", unsafe extern "system" fn(*mut *mut c_void, i32) -> i32);
            let set_ctx = sym!(cuda, "cuCtxSetCurrent", FnSetCtx);
            let readback = cuda.get::<FnAllocHost>(b"cuMemAllocHost_v2\0").ok()
                .zip(cuda.get::<FnDestroy>(b"cuMemFreeHost\0").ok())
                .map(|(alloc, free)| {
                    std::array::from_fn(|_| ReadbackBuffer {
                        alloc: *alloc,
                        free: *free,
                        ptr: ptr::null_mut(),
                        capacity: 0,
                    })
                });
            let (mut dev, mut ctx) = (0i32, ptr::null_mut());
            let r = cu_init(0);
            if r != 0 {
                return Err(unavailable(format!("cuInit failed with CUDA error {r} (no usable NVIDIA GPU?)")));
            }
            let r = cu_dev(&mut dev, 0);
            if r != 0 {
                return Err(unavailable(format!("no CUDA device 0 (CUDA error {r})")));
            }
            let r = cu_retain(&mut ctx, dev);
            if r != 0 {
                return Err(unavailable(format!("cannot create a CUDA context (CUDA error {r})")));
            }
            set_ctx(ctx);

            let state = Box::into_raw(Box::new(State {
                api,
                codec,
                width,
                height,
                bits,
                decoder: ptr::null_mut(),
                coded_width: 0,
                coded_height: 0,
                display: [0; 4],
                color: None,
                sampling: None,
                out: VecDeque::new(),
                uv_scratch: Vec::new(),
                rgb_copier: std::cell::OnceCell::new(),
                readback,
                rgb_output: None,
                rgb_kernel: None,
                pending_rgb: None,
                copying_rgb: VecDeque::with_capacity(2),
                delivered_frame: false,
                error: None,
            }));
            // From here on the struct owns everything, so Drop cleans up on any error path.
            let mut this = NvdecDecoder { _cuvid: cuvid, cuda, ctx, dev, state, parser: ptr::null_mut(), set_ctx, flushed: false, last_orders: Vec::new(), parser_codec, _seqhdr: seqhdr };
            this.create_parser()?;
            Ok(this)
        }
    }

    /// Make the parser (at open, and again after a seek, which starts a new sequence).
    fn create_parser(&mut self) -> Result<()> {
        // SAFETY: as in `new`; the parser gets the heap state's address, which never changes.
        unsafe {
            let api = (*self.state).api;
            let ext_video_info = self._seqhdr.as_deref_mut().map_or(ptr::null_mut(), |x| (x as *mut FormatEx).cast());
            let mut params = ParserParams {
                codec: self.parser_codec,
                max_num_decode_surfaces: 1,
                clock_rate: 0,
                error_threshold: 100,
                // Wait a few pictures before output so B-frame streams come out in display order.
                max_display_delay: 4,
                flags: 0,
                reserved1: [0; 4],
                user_data: self.state.cast(),
                on_sequence: Some(sequence_cb),
                on_decode: Some(decode_cb),
                on_display: Some(display_cb),
                on_operating_point: ptr::null_mut(),
                on_sei: ptr::null_mut(),
                reserved2: [ptr::null_mut(); 5],
                ext_video_info,
            };
            cu((api.create_parser)(&mut self.parser, &mut params), "cuvidCreateVideoParser")?;
            Ok(())
        }
    }

    fn state(&mut self) -> &mut State {
        // SAFETY: allocated in `new`, freed only in Drop, and callbacks run only inside `feed`.
        unsafe { &mut *self.state }
    }

    fn feed(&mut self, data: &[u8], pts: i64, flags: u32) -> Result<Vec<Frame>> {
        self.last_orders.clear();
        // SAFETY: binds the context we retained to this thread.
        unsafe { (self.set_ctx)(self.ctx) };
        let mut pkt = SourcePacket { flags: flags.into(), payload_size: data.len() as u32 as c_ulong, payload: if data.is_empty() { ptr::null() } else { data.as_ptr() }, timestamp: pts };
        // SAFETY: the parser calls back into `self.state` synchronously before returning.
        let r = unsafe { (self.state().api.parse)(self.parser, &mut pkt) };
        let st = self.state();
        let parsed = st.error.take().map_or_else(|| cu(r, "cuvidParseVideoData"), Err);
        let end = flags & PKT_ENDOFSTREAM != 0;
        let ready = parsed.and_then(|()| {
            // Skip the event/stream query when a picture is already ready to return.
            if end || st.out.is_empty() {
                st.finish_rgb(end, true)
            } else {
                Ok(())
            }
        });
        if let Err(e) = ready {
            let _ = st.finish_rgb(true, false);
            st.out.clear();
            return Err(e);
        }
        let (frames, orders): (Vec<_>, _) = st.out.drain(..).unzip();
        st.delivered_frame |= !frames.is_empty();
        self.last_orders = orders;
        Ok(frames)
    }
}

impl Decoder for NvdecDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        if packet.data.len() > u32::MAX as usize {
            return Err(Error::invalid_input("a single video packet exceeds 4 GiB"));
        }
        self.feed(&packet.data, packet.pts, PKT_TIMESTAMP | PKT_ENDOFPICTURE)
    }

    fn flush(&mut self) -> Result<Vec<Frame>> {
        if self.flushed {
            self.last_orders.clear();
            return Ok(Vec::new());
        }
        self.flushed = true;
        self.feed(&[], 0, PKT_ENDOFSTREAM)
    }

    /// Start a fresh parser for a seek or reuse while the driver and CUDA context stay loaded.
    /// Destroying the old parser discards its queued pictures. The next sequence header creates
    /// a clean decoder.
    fn reset(&mut self) -> bool {
        self.last_orders.clear();
        // SAFETY: binds the context we retained to this thread; the parser is ours and idle.
        unsafe {
            if (self.set_ctx)(self.ctx) != 0 {
                return false;
            }
            if self.state().finish_rgb(true, false).is_err() {
                return false;
            }
            let api = self.state().api;
            if !self.parser.is_null() {
                if (api.destroy_parser)(self.parser) != 0 {
                    return false;
                }
                self.parser = ptr::null_mut();
            }
            let st = self.state();
            if !st.decoder.is_null() {
                if (api.destroy_decoder)(st.decoder) != 0 {
                    return false;
                }
                st.decoder = ptr::null_mut();
            }
            st.out.clear();
            st.error = None;
            st.sampling = None;
            st.color = None;
            st.rgb_output = None;
            st.delivered_frame = false;
            if let Some(kernel) = &mut st.rgb_kernel {
                kernel.clear_output();
            }
            if let Some(buffers) = &mut st.readback {
                for buffer in buffers {
                    buffer.clear();
                }
            }
        }
        if self.create_parser().is_err() {
            return false;
        }
        self.flushed = false;
        true
    }

    fn field_orders(&self) -> Vec<FieldOrder> {
        self.last_orders.clone()
    }

    fn set_video_sampling(&mut self, sampling: Option<VideoSampling>) {
        self.state().sampling = sampling;
    }

    fn set_video_rgb_output(&mut self, output: VideoRgbOutput) {
        let state = self.state();
        state.rgb_output = (state.width.max(state.height) <= output.max_side).then_some(output);
        if state.rgb_output.is_some() && state.rgb_kernel.is_none() {
            let completion_event = state.sampling.is_none();
            let kernel = rgb::RgbKernel::new(&self.cuda, completion_event);
            self.state().rgb_kernel = kernel;
        }
    }

    fn color_info(&self) -> Option<ColorInfo> {
        // SAFETY: allocated in `new`, freed only in Drop; the callbacks that write it run only inside `feed`.
        unsafe { (*self.state).color }
    }
}

impl Drop for NvdecDecoder {
    fn drop(&mut self) {
        // SAFETY: tears down exactly what `new` and the callbacks created, in reverse order.
        unsafe {
            (self.set_ctx)(self.ctx);
            let api = (*self.state).api;
            if !self.parser.is_null() {
                (api.destroy_parser)(self.parser);
            }
            let mut st = Box::from_raw(self.state);
            let _ = st.finish_rgb(true, false);
            if !st.decoder.is_null() {
                (api.destroy_decoder)(st.decoder);
            }
            drop(st);
            if let Ok(release) = self.cuda.get::<unsafe extern "system" fn(i32) -> i32>(b"cuDevicePrimaryCtxRelease\0") {
                release(self.dev);
            }
        }
    }
}

/// True if `params` describe a stream this provider can decode.
pub fn accepts(params: &StreamParams) -> std::result::Result<(), String> {
    match params {
        StreamParams::Video { pix_fmt: PixelFormat::Yuv420p | PixelFormat::Yuv420p10, .. } => Ok(()),
        StreamParams::Video { pix_fmt, .. } => Err(format!("NVDEC provider decodes yuv420p and yuv420p10le only, the stream is {}", pix_fmt.name())),
        _ => Err("NVDEC only decodes video".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn signal_description_maps_to_color_info() {
        // video_format 5, full range, BT.2020 primaries, PQ, BT.2020 matrix
        assert_eq!(color_of([5 | 8, 9, 16, 9]), Some(ColorInfo { primaries: 9, transfer: 16, matrix: 9, full_range: true }));
        assert!(color_of([5, 9, 18, 9]).unwrap().is_hdr());
        // only a range flag: code points are unspecified
        assert_eq!(color_of([8, 2, 2, 2]), Some(ColorInfo { full_range: true, ..ColorInfo::UNSPECIFIED }));
        // nothing stated
        assert_eq!(color_of([5, 2, 2, 2]), None);
        assert_eq!(color_of([0, 0, 0, 0]), None);
    }

    #[test]
    fn display_rect_must_lie_inside_the_coded_picture() {
        // Cropped 1080p in a 1088-line coded picture, and an uncropped one.
        assert_eq!(display_rect_size([0, 0, 1920, 1080], 1920, 1088), Some((1920, 1080)));
        assert_eq!(display_rect_size([0, 0, 1920, 1088], 1920, 1088), Some((1920, 1088)));
        assert_eq!(display_rect_size([2, 4, 1918, 1084], 1920, 1088), Some((1916, 1080)));
        // Right or bottom edge past the coded picture.
        assert_eq!(display_rect_size([0, 0, 1921, 1080], 1920, 1088), None);
        assert_eq!(display_rect_size([0, 0, 1920, 1089], 1920, 1088), None);
        assert_eq!(display_rect_size([0, 0, i32::MAX, 16], 1920, 1088), None);
        // Negative origin.
        assert_eq!(display_rect_size([-2, 0, 1918, 1080], 1920, 1088), None);
        assert_eq!(display_rect_size([0, -1, 1920, 1080], 1920, 1088), None);
        // Empty or inverted rectangles.
        assert_eq!(display_rect_size([8, 0, 8, 16], 1920, 1088), None);
        assert_eq!(display_rect_size([16, 0, 8, 16], 1920, 1088), None);
        assert_eq!(display_rect_size([0, 16, 16, 8], 1920, 1088), None);
        // Subtractions that overflow i32 must be refused, not wrapped.
        assert_eq!(display_rect_size([i32::MIN, 0, i32::MAX, 16], 1920, 1088), None);
        assert_eq!(display_rect_size([0, i32::MIN, 16, i32::MAX], 1920, 1088), None);
        // No coded picture (state not yet set) accepts nothing.
        assert_eq!(display_rect_size([0, 0, 16, 16], 0, 0), None);
    }

    /// Struct sizes as computed by clang from the NVIDIA headers.
    #[test]
    fn layout_matches_the_headers() {
        // `unsigned long` is 4 bytes on Windows and 8 on 64-bit Linux, which changes these two.
        assert_eq!(size_of::<CreateInfo>(), if cfg!(windows) { 112 } else { 176 });
        assert_eq!(size_of::<ParserParams>(), 136);
        assert_eq!(size_of::<SourcePacket>(), if cfg!(windows) { 24 } else { 32 });
        assert_eq!(size_of::<DispInfo>(), 24);
        assert_eq!(size_of::<VideoFormat>(), 64);
        assert_eq!(size_of::<FormatEx>(), 1088);
        assert_eq!(size_of::<ProcParams>(), 264);
        assert_eq!(size_of::<Caps>(), 88);
        assert_eq!(size_of::<Memcpy2D>(), 128);
        assert_eq!(std::mem::offset_of!(CreateInfo, vid_lock), if cfg!(windows) { 72 } else { 120 });
        assert_eq!(std::mem::offset_of!(ParserParams, user_data), 40);
        assert_eq!(std::mem::offset_of!(VideoFormat, display_area), 24);
        assert_eq!(std::mem::offset_of!(ProcParams, output_stream), 56);
        assert_eq!(std::mem::offset_of!(Caps, is_supported), 24);
    }

    #[test]
    fn rejects_other_codecs_without_touching_the_driver() {
        let e = NvdecDecoder::new(CodecId::Flac, 64, 64, 8, &[]).err().unwrap();
        assert_eq!(e.code, ErrorCode::InvalidArgument);
    }
}
