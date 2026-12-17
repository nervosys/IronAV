//! Async GPU conversion and multi-slot pinned readback for planar YUV420p / YUV420p10le NVDEC frames.
//!
//! Converts NV12 -> I420 and P016 -> I420P10 (right-shifting 16-bit samples by 6 and deinterleaving
//! chroma) directly in VRAM via PTX kernels, then transfers the contiguous `[Y | U | V]` buffer over
//! PCIe on a dedicated async copy stream into page-locked host staging slots and copies out on
//! background threads into recycled `VideoFrame` plane buffers (avoiding OS page faults).

use super::{cu, rgb, ReadbackBuffer};
use ironav_core::Result;
use libloading::Library;
use std::ffi::c_void;
use std::ptr;

type Load = unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> i32;
type GetFunction = unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const u8) -> i32;
type Unload = unsafe extern "system" fn(*mut c_void) -> i32;
type Alloc = unsafe extern "system" fn(*mut u64, usize) -> i32;
type Free = unsafe extern "system" fn(u64) -> i32;
type CopyToHost = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;
type Synchronize = unsafe extern "system" fn() -> i32;
type StreamCreate = unsafe extern "system" fn(*mut *mut c_void, u32) -> i32;
type StreamCall = unsafe extern "system" fn(*mut c_void) -> i32;
type StreamWaitEvent = unsafe extern "system" fn(*mut c_void, *mut c_void, u32) -> i32;
type CopyAsync = unsafe extern "system" fn(*mut c_void, u64, usize, *mut c_void) -> i32;
type EventRecord = unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32;
type Launch = unsafe extern "system" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    u32,
    *mut c_void,
    *mut *mut c_void,
    *mut *mut c_void,
) -> i32;

const YUV_PTX: &str = concat!(include_str!("yuv.ptx"), "\0");
const BLOCK_WIDTH: u32 = 32;
const BLOCK_HEIGHT: u32 = 8;
const STREAM_NON_BLOCKING: u32 = 1;
const EVENT_DISABLE_TIMING: u32 = 2;
const CUDA_ERROR_NOT_READY: i32 = 600;

/// Total pinned staging slots shared across GPU downloads and background CPU plane copies.
/// Supports up to `MAX_PENDING_YUV` (3) in-flight GPU downloads + 2 active CPU copy lanes + 1 spare.
pub(super) const YUV_SLOTS: usize = 6;
pub(super) const MAX_PENDING_YUV: usize = 3;
/// Minimum total planar byte size to offload staging->plane copies onto background threads (~720p8).
pub(super) const OFFLOAD_YUV_BYTES: usize = 1280 * 720 * 3 / 2;

/// Layout of a tightly packed planar `[Y | U | V]` frame buffer.
#[derive(Clone, Copy)]
pub(super) struct PlanarLayout {
    pub y_bytes: usize,
    pub uv_bytes: usize,
    pub total_bytes: usize,
}

impl PlanarLayout {
    pub(super) fn new(width: u32, height: u32, sample_bytes: u32) -> Option<Self> {
        let w = width as usize;
        let h = height as usize;
        let bps = sample_bytes as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let y_bytes = w.checked_mul(h)?.checked_mul(bps)?;
        let uv_bytes = cw.checked_mul(ch)?.checked_mul(bps)?;
        let total_bytes = y_bytes.checked_add(uv_bytes.checked_mul(2)?)?;
        Some(Self { y_bytes, uv_bytes, total_bytes })
    }
}

/// Pool of recycled planar `Vec<u8>` buffers so steady-state NVDEC decode avoids Windows
/// `VirtualAlloc` + demand-zero page faults on every >512 KiB plane allocation.
pub(super) struct PlanePool {
    y_bytes: usize,
    uv_bytes: usize,
    y: Vec<Vec<u8>>,
    uv: Vec<Vec<u8>>,
}

impl PlanePool {
    pub(super) fn new() -> Self {
        Self { y_bytes: 0, uv_bytes: 0, y: Vec::new(), uv: Vec::new() }
    }

    pub(super) fn clear(&mut self) {
        self.y.clear();
        self.uv.clear();
        self.y_bytes = 0;
        self.uv_bytes = 0;
    }

    pub(super) fn take(&mut self, layout: PlanarLayout) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        if self.y_bytes != layout.y_bytes || self.uv_bytes != layout.uv_bytes {
            self.y.clear();
            self.uv.clear();
            self.y_bytes = layout.y_bytes;
            self.uv_bytes = layout.uv_bytes;
        }
        let y = self.y.pop().unwrap_or_else(|| Vec::with_capacity(layout.y_bytes));
        let u = self.uv.pop().unwrap_or_else(|| Vec::with_capacity(layout.uv_bytes));
        let v = self.uv.pop().unwrap_or_else(|| Vec::with_capacity(layout.uv_bytes));
        (y, u, v)
    }

    pub(super) fn recycle(&mut self, planes: Vec<Vec<u8>>) {
        if planes.len() != 3 || self.y_bytes == 0 || self.uv_bytes == 0 {
            return;
        }
        let mut it = planes.into_iter();
        let (Some(y), Some(u), Some(v)) = (it.next(), it.next(), it.next()) else {
            return;
        };
        if y.capacity() >= self.y_bytes && self.y.len() < 16 {
            self.y.push(y);
        }
        if u.capacity() >= self.uv_bytes && self.uv.len() < 32 {
            self.uv.push(u);
        }
        if v.capacity() >= self.uv_bytes && self.uv.len() < 32 {
            self.uv.push(v);
        }
    }
}

/// Copy `src` into `dst` (reusing `dst`'s already-faulted allocation when big enough, without zero-fill).
pub(super) fn copy_into_vec(src: &[u8], mut dst: Vec<u8>) -> Vec<u8> {
    dst.clear();
    if dst.capacity() < src.len() {
        dst.reserve_exact(src.len());
    }
    #[cfg(target_arch = "x86_64")]
    if src.len() >= 128 && std::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is checked above and `dst.capacity() >= src.len()`.
        unsafe { copy_avx2_into(src, &mut dst) };
        return dst;
    }
    // SAFETY: `dst.capacity() >= src.len()` and `src` does not alias `dst`.
    unsafe {
        ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr(), src.len());
        dst.set_len(src.len());
    }
    dst
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn copy_avx2_into(src: &[u8], dst: &mut Vec<u8>) {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256};

    let len = src.len();
    let s = src.as_ptr();
    let d = dst.as_mut_ptr();
    let mut i = 0usize;
    let limit = len & !127;
    // SAFETY: `i + 128 <= len <= dst.capacity()`, non-overlapping allocations.
    unsafe {
        while i < limit {
            let v0 = _mm256_loadu_si256(s.add(i).cast());
            let v1 = _mm256_loadu_si256(s.add(i + 32).cast());
            let v2 = _mm256_loadu_si256(s.add(i + 64).cast());
            let v3 = _mm256_loadu_si256(s.add(i + 96).cast());
            _mm256_storeu_si256(d.add(i).cast(), v0);
            _mm256_storeu_si256(d.add(i + 32).cast(), v1);
            _mm256_storeu_si256(d.add(i + 64).cast(), v2);
            _mm256_storeu_si256(d.add(i + 96).cast(), v3);
            i += 128;
        }
        if i < len {
            ptr::copy_nonoverlapping(s.add(i), d.add(i), len - i);
        }
        dst.set_len(len);
    }
}

pub(super) fn split_staging_into(staging: &[u8], layout: PlanarLayout, y: Vec<u8>, u: Vec<u8>, v: Vec<u8>) -> Vec<Vec<u8>> {
    let y_end = layout.y_bytes;
    let u_end = y_end + layout.uv_bytes;
    let y = copy_into_vec(&staging[..y_end], y);
    let u = copy_into_vec(&staging[y_end..u_end], u);
    let v = copy_into_vec(&staging[u_end..layout.total_bytes], v);
    vec![y, u, v]
}

struct YuvCopyRequest {
    addr: usize,
    layout: PlanarLayout,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

struct YuvCopyLane {
    request: Option<std::sync::mpsc::SyncSender<YuvCopyRequest>>,
    ready: Option<std::sync::mpsc::Receiver<Vec<Vec<u8>>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl YuvCopyLane {
    fn new(name: &str) -> Option<Self> {
        let (request, requests) = std::sync::mpsc::sync_channel::<YuvCopyRequest>(1);
        let (output, ready) = std::sync::mpsc::sync_channel::<Vec<Vec<u8>>>(1);
        let worker = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while let Ok(req) = requests.recv() {
                    // SAFETY: The decoder keeps the staging slot valid and unmodified until
                    // `finish` or `try_finish` receives the planes sent below.
                    let bytes = unsafe { std::slice::from_raw_parts(req.addr as *const u8, req.layout.total_bytes) };
                    let planes = split_staging_into(bytes, req.layout, req.y, req.u, req.v);
                    if output.send(planes).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self { request: Some(request), ready: Some(ready), worker: Some(worker) })
    }
}

impl Drop for YuvCopyLane {
    fn drop(&mut self) {
        self.request.take();
        self.ready.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Copies completed page-locked planar staging buffers into recycled `(Y, U, V)` vectors across
/// two background threads while the GPU decodes and DMAs the next frames.
pub(super) struct YuvReadbackCopier {
    lanes: [YuvCopyLane; 2],
    next_lane: usize,
}

impl YuvReadbackCopier {
    pub(super) fn new() -> Option<Self> {
        let lane0 = YuvCopyLane::new("ironav-yuv-readback-0")?;
        let lane1 = YuvCopyLane::new("ironav-yuv-readback-1")?;
        Some(Self { lanes: [lane0, lane1], next_lane: 0 })
    }

    /// SAFETY: `ptr` must remain valid and unmodified for `layout.total_bytes` bytes until
    /// `finish` or `try_finish` returns `Some` for the returned lane index.
    pub(super) unsafe fn start(
        &mut self,
        ptr: *const u8,
        layout: PlanarLayout,
        y: Vec<u8>,
        u: Vec<u8>,
        v: Vec<u8>,
    ) -> std::result::Result<usize, (Vec<u8>, Vec<u8>, Vec<u8>)> {
        let lane = self.next_lane;
        let Some(tx) = self.lanes[lane].request.as_ref() else {
            return Err((y, u, v));
        };
        match tx.send(YuvCopyRequest { addr: ptr as usize, layout, y, u, v }) {
            Ok(()) => {
                self.next_lane ^= 1;
                Ok(lane)
            }
            Err(e) => Err((e.0.y, e.0.u, e.0.v)),
        }
    }

    pub(super) fn try_finish(&self, lane: usize) -> Option<Vec<Vec<u8>>> {
        self.lanes[lane].ready.as_ref()?.try_recv().ok()
    }

    pub(super) fn finish(&self, lane: usize) -> Option<Vec<Vec<u8>>> {
        self.lanes[lane].ready.as_ref()?.recv().ok()
    }
}

/// Dual-stream CUDA PTX converter for planar YUV:
/// - `compute_stream` runs NVDEC post-processing (`cuvidMapVideoFrame64`) + PTX conversion into
///   `outputs[slot]` and records `kernel_done[slot]`.
/// - `copy_stream` waits on `kernel_done[slot]`, runs `cuMemcpyDtoHAsync_v2` into `readback[slot]`,
///   and records `copy_done[slot]`.
///
/// Using disjoint per-slot VRAM output buffers lets compute and PCIe DMA overlap 100%.
pub(super) struct YuvKernel {
    module: *mut c_void,
    nv12_vec4: *mut c_void,
    p016_vec4: *mut c_void,
    scalar: *mut c_void,
    load: Load,
    get: GetFunction,
    unload: Unload,
    alloc: Alloc,
    free: Free,
    launch: Launch,
    copy_to_host: CopyToHost,
    synchronize: Synchronize,
    stream_create: StreamCreate,
    stream_destroy: StreamCall,
    stream_sync: StreamCall,
    stream_wait_event: StreamWaitEvent,
    copy_async: CopyAsync,
    event_create: StreamCreate,
    event_destroy: StreamCall,
    event_record: EventRecord,
    event_query: StreamCall,
    event_wait: StreamCall,
    compute_stream: *mut c_void,
    copy_stream: *mut c_void,
    kernel_done: [*mut c_void; YUV_SLOTS],
    copy_done: [*mut c_void; YUV_SLOTS],
    outputs: [u64; YUV_SLOTS],
    slot_capacity: usize,
}

impl YuvKernel {
    pub(super) fn new(driver: &Library) -> Option<Self> {
        // SAFETY: These signatures match the CUDA driver ABI and the decoder retains the library.
        unsafe {
            Some(Self {
                module: ptr::null_mut(),
                nv12_vec4: ptr::null_mut(),
                p016_vec4: ptr::null_mut(),
                scalar: ptr::null_mut(),
                load: *driver.get::<Load>(b"cuModuleLoadData\0").ok()?,
                get: *driver.get::<GetFunction>(b"cuModuleGetFunction\0").ok()?,
                unload: *driver.get::<Unload>(b"cuModuleUnload\0").ok()?,
                alloc: *driver.get::<Alloc>(b"cuMemAlloc_v2\0").ok()?,
                free: *driver.get::<Free>(b"cuMemFree_v2\0").ok()?,
                launch: *driver.get::<Launch>(b"cuLaunchKernel\0").ok()?,
                copy_to_host: *driver.get::<CopyToHost>(b"cuMemcpyDtoH_v2\0").ok()?,
                synchronize: *driver.get::<Synchronize>(b"cuCtxSynchronize\0").ok()?,
                stream_create: *driver.get::<StreamCreate>(b"cuStreamCreate\0").ok()?,
                stream_destroy: *driver.get::<StreamCall>(b"cuStreamDestroy_v2\0").ok()?,
                stream_sync: *driver.get::<StreamCall>(b"cuStreamSynchronize\0").ok()?,
                stream_wait_event: *driver.get::<StreamWaitEvent>(b"cuStreamWaitEvent\0").ok()?,
                copy_async: *driver.get::<CopyAsync>(b"cuMemcpyDtoHAsync_v2\0").ok()?,
                event_create: *driver.get::<StreamCreate>(b"cuEventCreate\0").ok()?,
                event_destroy: *driver.get::<StreamCall>(b"cuEventDestroy_v2\0").ok()?,
                event_record: *driver.get::<EventRecord>(b"cuEventRecord\0").ok()?,
                event_query: *driver.get::<StreamCall>(b"cuEventQuery\0").ok()?,
                event_wait: *driver.get::<StreamCall>(b"cuEventSynchronize\0").ok()?,
                compute_stream: ptr::null_mut(),
                copy_stream: ptr::null_mut(),
                kernel_done: [ptr::null_mut(); YUV_SLOTS],
                copy_done: [ptr::null_mut(); YUV_SLOTS],
                outputs: [0; YUV_SLOTS],
                slot_capacity: 0,
            })
        }
    }

    /// Ensure streams and events are created and return the compute stream for `cuvidMapVideoFrame64`.
    pub(super) fn compute_stream(&mut self) -> Option<*mut c_void> {
        unsafe {
            if self.compute_stream.is_null() && (self.stream_create)(&mut self.compute_stream, STREAM_NON_BLOCKING) != 0 {
                self.compute_stream = ptr::null_mut();
                return None;
            }
            if self.copy_stream.is_null() && (self.stream_create)(&mut self.copy_stream, STREAM_NON_BLOCKING) != 0 {
                self.copy_stream = ptr::null_mut();
                return None;
            }
            for ev in self.kernel_done.iter_mut().chain(self.copy_done.iter_mut()) {
                if ev.is_null() && (self.event_create)(ev, EVENT_DISABLE_TIMING) != 0 {
                    *ev = ptr::null_mut();
                    return None;
                }
            }
        }
        Some(self.compute_stream)
    }

    fn ensure_module(&mut self) -> Option<()> {
        if !self.module.is_null() {
            return Some(());
        }
        unsafe {
            if (self.load)(&mut self.module, YUV_PTX.as_ptr().cast()) != 0 {
                self.module = ptr::null_mut();
                return None;
            }
            if (self.get)(&mut self.scalar, self.module, c"ironav_yuv_scalar".as_ptr().cast()) != 0 {
                self.scalar = ptr::null_mut();
                return None;
            }
            if (self.get)(&mut self.nv12_vec4, self.module, c"ironav_nv12_to_i420_vec4".as_ptr().cast()) != 0 {
                self.nv12_vec4 = ptr::null_mut();
            }
            if (self.get)(&mut self.p016_vec4, self.module, c"ironav_p016_to_i420p10_vec4".as_ptr().cast()) != 0 {
                self.p016_vec4 = ptr::null_mut();
            }
        }
        Some(())
    }

    fn ensure_slot(&mut self, slot: usize, bytes: usize) -> Option<u64> {
        if self.slot_capacity < bytes {
            self.clear_outputs();
            self.slot_capacity = bytes;
        }
        if self.outputs[slot] == 0 {
            let mut dptr = 0u64;
            // SAFETY: The decoder made the context current.
            if unsafe { (self.alloc)(&mut dptr, self.slot_capacity) } != 0 || dptr == 0 {
                return None;
            }
            self.outputs[slot] = dptr;
        }
        Some(self.outputs[slot])
    }

    fn launch_yuv(&self, mut surface: rgb::Surface, layout: PlanarLayout, output_base: u64, stream: *mut c_void) -> Option<()> {
        let mut dst_y = output_base;
        let mut dst_u = output_base + layout.y_bytes as u64;
        let mut dst_v = dst_u + layout.uv_bytes as u64;

        let align = if surface.sample_bytes == 2 { 8 } else { 4 };
        let use_vec4 = surface.width.is_multiple_of(4)
            && surface.height.is_multiple_of(2)
            && surface.pitch.is_multiple_of(align)
            && surface.luma.is_multiple_of(u64::from(align))
            && surface.chroma.is_multiple_of(u64::from(align));

        if use_vec4 {
            let func = if surface.sample_bytes == 2 { self.p016_vec4 } else { self.nv12_vec4 };
            if !func.is_null() {
                let mut args = [
                    ptr::from_mut(&mut dst_y).cast(),
                    ptr::from_mut(&mut dst_u).cast(),
                    ptr::from_mut(&mut dst_v).cast(),
                    ptr::from_mut(&mut surface.luma).cast(),
                    ptr::from_mut(&mut surface.chroma).cast(),
                    ptr::from_mut(&mut surface.pitch).cast(),
                    ptr::from_mut(&mut surface.width).cast(),
                    ptr::from_mut(&mut surface.height).cast(),
                ];
                let grid_x = (surface.width / 4).div_ceil(BLOCK_WIDTH);
                let grid_y = (surface.height / 2).div_ceil(BLOCK_HEIGHT);
                let status = unsafe {
                    (self.launch)(func, grid_x, grid_y, 1, BLOCK_WIDTH, BLOCK_HEIGHT, 1, 0, stream, args.as_mut_ptr(), ptr::null_mut())
                };
                return (status == 0).then_some(());
            }
        }

        if self.scalar.is_null() {
            return None;
        }
        let mut args = [
            ptr::from_mut(&mut dst_y).cast(),
            ptr::from_mut(&mut dst_u).cast(),
            ptr::from_mut(&mut dst_v).cast(),
            ptr::from_mut(&mut surface.luma).cast(),
            ptr::from_mut(&mut surface.chroma).cast(),
            ptr::from_mut(&mut surface.pitch).cast(),
            ptr::from_mut(&mut surface.width).cast(),
            ptr::from_mut(&mut surface.height).cast(),
            ptr::from_mut(&mut surface.sample_bytes).cast(),
        ];
        let grid_x = surface.width.div_ceil(BLOCK_WIDTH);
        let grid_y = surface.height.div_ceil(BLOCK_HEIGHT);
        let status = unsafe {
            (self.launch)(self.scalar, grid_x, grid_y, 1, BLOCK_WIDTH, BLOCK_HEIGHT, 1, 0, stream, args.as_mut_ptr(), ptr::null_mut())
        };
        (status == 0).then_some(())
    }

    /// Synchronous first-frame / sampling path: runs PTX conversion in VRAM + single `cuMemcpyDtoH_v2`.
    pub(super) unsafe fn render_sync(
        &mut self,
        surface: rgb::Surface,
        staging: Option<&mut ReadbackBuffer>,
        pool: &mut PlanePool,
    ) -> Option<Vec<Vec<u8>>> {
        self.ensure_module()?;
        let layout = PlanarLayout::new(surface.width, surface.height, surface.sample_bytes)?;
        let out_dev = self.ensure_slot(0, layout.total_bytes)?;
        self.launch_yuv(surface, layout, out_dev, ptr::null_mut())?;
        let (y, u, v) = pool.take(layout);
        if let Some(pinned) = staging.and_then(|b| b.reserve(layout.total_bytes)) {
            if unsafe { (self.copy_to_host)(pinned, out_dev, layout.total_bytes) } != 0 {
                unsafe { (self.synchronize)() };
                return None;
            }
            let slice = unsafe { std::slice::from_raw_parts(pinned.cast::<u8>(), layout.total_bytes) };
            return Some(split_staging_into(slice, layout, y, u, v));
        }
        let mut tmp = Vec::<u8>::with_capacity(layout.total_bytes);
        if unsafe { (self.copy_to_host)(tmp.as_mut_ptr().cast(), out_dev, layout.total_bytes) } != 0 {
            unsafe { (self.synchronize)() };
            return None;
        }
        unsafe { tmp.set_len(layout.total_bytes) };
        Some(split_staging_into(&tmp, layout, y, u, v))
    }

    /// Async pipelined path: launches PTX conversion on `compute_stream`, chains `copy_stream` via
    /// `kernel_done[slot]`, queues `cuMemcpyDtoHAsync_v2` into `staging` (slot's pinned buffer),
    /// and records `copy_done[slot]`.
    pub(super) unsafe fn queue(
        &mut self,
        surface: rgb::Surface,
        staging: &mut ReadbackBuffer,
        slot: usize,
    ) -> Option<PlanarLayout> {
        self.ensure_module()?;
        let layout = PlanarLayout::new(surface.width, surface.height, surface.sample_bytes)?;
        let out_dev = self.ensure_slot(slot, layout.total_bytes)?;
        let dest = staging.reserve(layout.total_bytes)?;
        self.launch_yuv(surface, layout, out_dev, self.compute_stream)?;
        unsafe {
            if (self.event_record)(self.kernel_done[slot], self.compute_stream) != 0 {
                return None;
            }
            if (self.stream_wait_event)(self.copy_stream, self.kernel_done[slot], 0) != 0 {
                return None;
            }
            if (self.copy_async)(dest, out_dev, layout.total_bytes, self.copy_stream) != 0 {
                return None;
            }
            if (self.event_record)(self.copy_done[slot], self.copy_stream) != 0 {
                return None;
            }
        }
        Some(layout)
    }

    /// Wait or poll for the PCIe DtoH copy on `slot`.
    pub(super) fn finish_copy(&self, slot: usize, wait: bool) -> Result<bool> {
        let ev = self.copy_done[slot];
        let status = unsafe { if wait { (self.event_wait)(ev) } else { (self.event_query)(ev) } };
        if !wait && status == CUDA_ERROR_NOT_READY {
            return Ok(false);
        }
        if status != 0 {
            let _ = self.drain();
        }
        cu(status, "waiting for planar YUV download")?;
        Ok(true)
    }

    pub(super) fn drain(&self) -> Result<()> {
        if !self.compute_stream.is_null() {
            cu(unsafe { (self.stream_sync)(self.compute_stream) }, "draining YUV compute stream")?;
        }
        if !self.copy_stream.is_null() {
            cu(unsafe { (self.stream_sync)(self.copy_stream) }, "draining YUV copy stream")?;
        }
        Ok(())
    }

    pub(super) fn clear_outputs(&mut self) {
        for out in &mut self.outputs {
            if *out != 0 {
                // SAFETY: The context is current and no pending kernel/copy touches this slot.
                unsafe { (self.free)(*out) };
                *out = 0;
            }
        }
        self.slot_capacity = 0;
    }
}

impl Drop for YuvKernel {
    fn drop(&mut self) {
        self.clear_outputs();
        for ev in self.kernel_done.iter_mut().chain(self.copy_done.iter_mut()) {
            if !ev.is_null() {
                unsafe { (self.event_destroy)(*ev) };
                *ev = ptr::null_mut();
            }
        }
        if !self.copy_stream.is_null() {
            unsafe { (self.stream_destroy)(self.copy_stream) };
            self.copy_stream = ptr::null_mut();
        }
        if !self.compute_stream.is_null() {
            unsafe { (self.stream_destroy)(self.compute_stream) };
            self.compute_stream = ptr::null_mut();
        }
        if !self.module.is_null() {
            unsafe { (self.unload)(self.module) };
            self.module = ptr::null_mut();
        }
    }
}
