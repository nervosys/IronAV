//! CUDA conversion of mapped NVDEC frames for callers that consume RGB24.

use super::{cu, ReadbackBuffer};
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

const PTX: &str = concat!(include_str!("rgb.ptx"), "\0");
const P016_PTX: &str = concat!(
    include_str!("rgb.ptx"),
    "\n",
    include_str!("rgb_p016.ptx"),
    "\0"
);
const BLOCK_WIDTH: u32 = 32;
const BLOCK_HEIGHT: u32 = 8;
const STREAM_NON_BLOCKING: u32 = 1;
const EVENT_DISABLE_TIMING: u32 = 2;
const CUDA_ERROR_NOT_READY: i32 = 600;

#[cfg(all(windows, target_arch = "x86_64"))]
pub(super) const UHD_RGB_BYTES: usize = 3840 * 2160 * 3;

/// Number of pinned staging slots and completion events rotated for asynchronous RGB readback
/// (one on the GPU and up to two being copied into host buffers in parallel).
pub(super) const DOWNLOAD_SLOTS: usize = 3;

/// Frames from this size up (720p RGB) are copied out of pinned staging on background threads.
pub(super) const PREPARED_RGB_BYTES: usize = 1280 * 720 * 3;

pub(super) fn copy_readback(bytes: &[u8]) -> Vec<u8> {
    // On Windows x86-64, a wide cached copy helps UHD frames and leaves the
    // destination cached for its next consumer.
    #[cfg(all(windows, target_arch = "x86_64"))]
    if bytes.len() >= UHD_RGB_BYTES && std::is_x86_feature_detected!("avx2") {
        // SAFETY: The CPU supports AVX2.
        return unsafe { copy_readback_avx2(bytes) };
    }
    bytes.to_vec()
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn copy_readback_avx2(bytes: &[u8]) -> Vec<u8> {
    // SAFETY: The caller checks AVX2 support.
    unsafe { copy_readback_avx2_into(bytes, Vec::with_capacity(bytes.len())) }
}

#[cfg(all(windows, target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn copy_readback_avx2_into(bytes: &[u8], mut rgb: Vec<u8>) -> Vec<u8> {
    use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256};

    rgb.clear();
    rgb.reserve_exact(bytes.len());
    let output = rgb.as_mut_ptr();
    let (chunks, rest) = bytes.as_chunks::<32>();
    let copied = bytes.len() - rest.len();
    // SAFETY: Each load is within the source slice and each unaligned store is within the
    // separate allocation. The vector's length is set after the tail is initialized.
    unsafe {
        for (index, chunk) in chunks.iter().enumerate() {
            let pixels = _mm256_loadu_si256(chunk.as_ptr().cast());
            _mm256_storeu_si256(output.add(index * 32).cast(), pixels);
        }
        ptr::copy_nonoverlapping(
            bytes.as_ptr().add(copied),
            output.add(copied),
            bytes.len() - copied,
        );
        rgb.set_len(bytes.len());
    }
    rgb
}

struct CopyLane {
    request: Option<std::sync::mpsc::SyncSender<(usize, usize)>>,
    ready: Option<std::sync::mpsc::Receiver<Vec<u8>>>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl CopyLane {
    fn new(name: &str) -> Option<Self> {
        let (request, requests) = std::sync::mpsc::sync_channel::<(usize, usize)>(1);
        let (output, ready) = std::sync::mpsc::sync_channel::<Vec<u8>>(1);
        let worker = std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while let Ok((addr, len)) = requests.recv() {
                    // SAFETY: The decoder keeps the staging slot valid and unmodified until
                    // `finish` or `try_finish` receives the vector sent below.
                    let bytes = unsafe { std::slice::from_raw_parts(addr as *const u8, len) };
                    let rgb = copy_readback(bytes);
                    if output.send(rgb).is_err() {
                        break;
                    }
                }
            })
            .ok()?;
        Some(Self {
            request: Some(request),
            ready: Some(ready),
            worker: Some(worker),
        })
    }
}

impl Drop for CopyLane {
    fn drop(&mut self) {
        // Closing both channels wakes the worker cleanly after any in-flight copy is drained.
        self.request.take();
        self.ready.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Copies completed page-locked staging buffers into owned RGB vectors across two independent
/// background threads while the main thread and GPU work on the next frame.
pub(super) struct ReadbackCopier {
    lanes: [CopyLane; 2],
    next_lane: usize,
}

impl ReadbackCopier {
    pub(super) fn new() -> Option<Self> {
        let lane0 = CopyLane::new("ironav-rgb-readback-0")?;
        let lane1 = CopyLane::new("ironav-rgb-readback-1")?;
        Some(Self {
            lanes: [lane0, lane1],
            next_lane: 0,
        })
    }

    /// SAFETY: `ptr` must remain valid and unmodified for `len` bytes until `finish` or
    /// `try_finish` returns `Some` for the returned lane index.
    pub(super) unsafe fn start(&mut self, ptr: *const u8, len: usize) -> Option<usize> {
        let lane = self.next_lane;
        self.lanes[lane]
            .request
            .as_ref()?
            .send((ptr as usize, len))
            .ok()?;
        self.next_lane ^= 1;
        Some(lane)
    }

    pub(super) fn try_finish(&self, lane: usize) -> Option<Vec<u8>> {
        self.lanes[lane].ready.as_ref()?.try_recv().ok()
    }

    pub(super) fn finish(&self, lane: usize) -> Option<Vec<u8>> {
        self.lanes[lane].ready.as_ref()?.recv().ok()
    }
}

#[cfg(test)]
mod tests {
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn avx2_readback_copies_unaligned_source_and_tail() {
        if std::is_x86_feature_detected!("avx2") {
            let bytes = std::array::from_fn::<_, 140, _>(|index| index as u8);
            // SAFETY: The runtime AVX2 check passed.
            assert_eq!(
                unsafe { super::copy_readback_avx2(&bytes[1..138]) },
                bytes[1..138]
            );
        }
    }

    #[test]
    fn readback_copier_copies_two_in_flight_buffers_in_order() {
        let len = super::PREPARED_RGB_BYTES + 137;
        let src0: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(31) ^ (i >> 9)) as u8).collect();
        let src1: Vec<u8> = (0..len).map(|i| (i.wrapping_mul(17) ^ (i >> 7)) as u8).collect();
        let mut copier = super::ReadbackCopier::new().expect("spawn readback copier");
        // SAFETY: `src0` and `src1` stay alive and unmodified until their respective `finish` calls return.
        let lane0 = unsafe { copier.start(src0.as_ptr(), src0.len()) }.expect("start lane 0");
        let lane1 = unsafe { copier.start(src1.as_ptr(), src1.len()) }.expect("start lane 1");
        assert_ne!(lane0, lane1);
        assert_eq!(copier.finish(lane0).expect("copied buffer 0"), src0);
        assert_eq!(copier.finish(lane1).expect("copied buffer 1"), src1);
    }
}

#[derive(Clone, Copy)]
pub(super) struct Surface {
    pub luma: u64,
    pub chroma: u64,
    pub pitch: u32,
    pub width: u32,
    pub height: u32,
    pub sample_bytes: u32,
}

/// Marks each slot's download so retiring one does not wait for the next frame queued on the stream.
struct CompletionEvents {
    handles: [*mut c_void; DOWNLOAD_SLOTS],
    create: StreamCreate,
    destroy: StreamCall,
    record: EventRecord,
    query: StreamCall,
    wait: StreamCall,
}

impl CompletionEvents {
    fn new(driver: &Library) -> Option<Self> {
        // SAFETY: These signatures match CUDA's driver ABI. The decoder retains the library.
        unsafe {
            Some(Self {
                handles: [ptr::null_mut(); DOWNLOAD_SLOTS],
                create: *driver.get::<StreamCreate>(b"cuEventCreate\0").ok()?,
                destroy: *driver.get::<StreamCall>(b"cuEventDestroy_v2\0").ok()?,
                record: *driver.get::<EventRecord>(b"cuEventRecord\0").ok()?,
                query: *driver.get::<StreamCall>(b"cuEventQuery\0").ok()?,
                wait: *driver.get::<StreamCall>(b"cuEventSynchronize\0").ok()?,
            })
        }
    }
}

impl Drop for CompletionEvents {
    fn drop(&mut self) {
        for handle in self.handles {
            if !handle.is_null() {
                // SAFETY: The decoder drains the stream before releasing it in this context.
                unsafe { (self.destroy)(handle) };
            }
        }
    }
}

struct DownloadStream {
    handle: *mut c_void,
    create: StreamCreate,
    destroy: StreamCall,
    query: StreamCall,
    synchronize: StreamCall,
    copy: CopyAsync,
    completion: Option<CompletionEvents>,
}

impl DownloadStream {
    fn new(driver: &Library, completion_event: bool) -> Option<Self> {
        // SAFETY: These signatures are the CUDA driver ABI. The decoder retains the library.
        unsafe {
            Some(Self {
                handle: ptr::null_mut(),
                create: *driver.get::<StreamCreate>(b"cuStreamCreate\0").ok()?,
                destroy: *driver.get::<StreamCall>(b"cuStreamDestroy_v2\0").ok()?,
                query: *driver.get::<StreamCall>(b"cuStreamQuery\0").ok()?,
                synchronize: *driver.get::<StreamCall>(b"cuStreamSynchronize\0").ok()?,
                copy: *driver.get::<CopyAsync>(b"cuMemcpyDtoHAsync_v2\0").ok()?,
                completion: completion_event
                    .then(|| CompletionEvents::new(driver))
                    .flatten(),
            })
        }
    }

    fn open(&mut self) -> Option<*mut c_void> {
        // SAFETY: The decoder has made the context current.
        if self.handle.is_null()
            && unsafe { (self.create)(&mut self.handle, STREAM_NON_BLOCKING) } != 0
        {
            return None;
        }
        if self.completion.as_mut().is_some_and(|events| {
            events.handles.iter_mut().any(|handle| {
                // SAFETY: The decoder has made the context current.
                handle.is_null() && unsafe { (events.create)(handle, EVENT_DISABLE_TIMING) } != 0
            })
        }) {
            self.completion = None;
        }
        Some(self.handle)
    }

    fn drain(&self) -> Result<()> {
        // SAFETY: The decoder has made the live stream's context current.
        cu(
            unsafe { (self.synchronize)(self.handle) },
            "draining the RGB download stream",
        )
    }

    fn finish(&self, slot: usize, wait: bool) -> Result<bool> {
        // SAFETY: The stream is live and the decoder has made its context current.
        let status = unsafe {
            match (&self.completion, wait) {
                (Some(events), true) => (events.wait)(events.handles[slot]),
                (Some(events), false) => (events.query)(events.handles[slot]),
                (None, true) => (self.synchronize)(self.handle),
                (None, false) => (self.query)(self.handle),
            }
        };
        if !wait && status == CUDA_ERROR_NOT_READY {
            return Ok(false);
        }
        if status != 0 {
            let _ = self.drain();
        }
        cu(status, "waiting for the RGB download")?;
        Ok(true)
    }
}

impl Drop for DownloadStream {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: The owning decoder drains pending downloads before dropping this stream.
            unsafe { (self.destroy)(self.handle) };
        }
    }
}

/// The decoder keeps the driver library and the CUDA context alive until this is dropped.
pub(super) struct RgbKernel {
    module: *mut c_void,
    function: *mut c_void,
    packed_function: *mut c_void,
    load: Load,
    get: GetFunction,
    unload: Unload,
    alloc: Alloc,
    free: Free,
    launch: Launch,
    copy_to_host: CopyToHost,
    synchronize: Synchronize,
    download: Option<DownloadStream>,
    output: u64,
    capacity: usize,
}

impl RgbKernel {
    pub(super) fn new(driver: &Library, completion_event: bool) -> Option<Self> {
        // SAFETY: These signatures are the CUDA driver ABI and the caller retains the library.
        unsafe {
            Some(Self {
                module: ptr::null_mut(),
                function: ptr::null_mut(),
                packed_function: ptr::null_mut(),
                load: *driver.get::<Load>(b"cuModuleLoadData\0").ok()?,
                get: *driver.get::<GetFunction>(b"cuModuleGetFunction\0").ok()?,
                unload: *driver.get::<Unload>(b"cuModuleUnload\0").ok()?,
                alloc: *driver.get::<Alloc>(b"cuMemAlloc_v2\0").ok()?,
                free: *driver.get::<Free>(b"cuMemFree_v2\0").ok()?,
                launch: *driver.get::<Launch>(b"cuLaunchKernel\0").ok()?,
                copy_to_host: *driver.get::<CopyToHost>(b"cuMemcpyDtoH_v2\0").ok()?,
                synchronize: *driver.get::<Synchronize>(b"cuCtxSynchronize\0").ok()?,
                download: DownloadStream::new(driver, completion_event),
                output: 0,
                capacity: 0,
            })
        }
    }

    pub(super) fn download_stream(&mut self) -> Option<*mut c_void> {
        self.download.as_mut()?.open()
    }

    /// The surface stays mapped and its CUDA context current until the RGB download finishes.
    pub(super) unsafe fn render(
        &mut self,
        surface: Surface,
        matrix: [i32; 5],
        staging: Option<&mut ReadbackBuffer>,
    ) -> Option<Vec<u8>> {
        let bytes = self.prepare(&surface)?;
        let mut rgb = Vec::<u8>::new();
        rgb.try_reserve_exact(bytes).ok()?;
        let pinned = staging.and_then(|buffer| buffer.reserve(bytes));
        let destination = pinned.unwrap_or_else(|| rgb.as_mut_ptr().cast());
        self.launch_rgb(surface, matrix, ptr::null_mut())?;
        // SAFETY: The destination holds bytes elements and this CUDA copy is synchronous.
        unsafe {
            if (self.copy_to_host)(destination, self.output, bytes) != 0 {
                (self.synchronize)();
                return None;
            }
            if let Some(pinned) = pinned {
                ptr::copy_nonoverlapping(pinned.cast::<u8>(), rgb.as_mut_ptr(), bytes);
            }
            rgb.set_len(bytes);
        }
        Some(rgb)
    }

    /// Queue one download on the stream used for mapping into `slot`'s staging buffer and event.
    /// Drain that slot/stream before unmapping, reusing staging, or rendering synchronously,
    /// even if submission fails.
    pub(super) unsafe fn queue(
        &mut self,
        surface: Surface,
        matrix: [i32; 5],
        staging: &mut ReadbackBuffer,
        slot: usize,
    ) -> Option<usize> {
        let stream = self.download.as_ref()?.handle;
        let bytes = self.prepare(&surface)?;
        let destination = staging.reserve(bytes)?;
        self.launch_rgb(surface, matrix, stream)?;
        let download = self.download.as_ref()?;
        // SAFETY: The stream orders the download after the kernel, and staging is page locked
        // and retained until the caller drains this slot's download.
        if unsafe { (download.copy)(destination, self.output, bytes, stream) } != 0 {
            return None;
        }
        if download.completion.as_ref().is_some_and(|events| {
            // SAFETY: The live event records the download queued above on the same stream.
            (unsafe { (events.record)(events.handles[slot], stream) }) != 0
        }) {
            return None;
        }
        Some(bytes)
    }

    pub(super) fn drain_downloads(&self) -> Result<()> {
        self.download.as_ref().expect("mapped RGB stream").drain()
    }

    pub(super) fn finish_download(&self, slot: usize, wait: bool) -> Result<bool> {
        self.download
            .as_ref()
            .expect("queued RGB download")
            .finish(slot, wait)
    }

    fn prepare(&mut self, surface: &Surface) -> Option<usize> {
        // SAFETY: The context is current, and the embedded PTX and entry name are NUL terminated.
        if self.module.is_null() {
            // A decoder keeps the same sample size across sequence changes. NV12 can
            // load its original module without compiling the additional P016 kernel.
            let (ptx, packed_name) = if surface.sample_bytes == 2 {
                (P016_PTX, c"ironav_p016_rgb24")
            } else {
                (PTX, c"ironav_nv12_rgb24")
            };
            unsafe {
                if (self.load)(&mut self.module, ptx.as_ptr().cast()) != 0 {
                    return None;
                }
                if (self.get)(&mut self.function, self.module, c"ironav_rgb24".as_ptr().cast()) != 0 {
                    self.function = ptr::null_mut();
                    return None;
                }
                if (self.get)(&mut self.packed_function, self.module, packed_name.as_ptr().cast()) != 0 {
                    self.packed_function = ptr::null_mut();
                }
            }
        }
        let bytes = (surface.width as usize)
            .checked_mul(surface.height as usize)?
            .checked_mul(3)?;
        if self.capacity < bytes {
            self.clear_output();
            // SAFETY: The decoder made the context current.
            if unsafe { (self.alloc)(&mut self.output, bytes) } != 0 {
                return None;
            }
            self.capacity = bytes;
        }
        Some(bytes)
    }

    fn launch_rgb(
        &mut self,
        mut surface: Surface,
        mut matrix: [i32; 5],
        stream: *mut c_void,
    ) -> Option<()> {
        // A four-pixel group reads four samples from each input plane and writes 12 RGB bytes.
        let input_alignment = if surface.sample_bytes == 2 { 8 } else { 4 };
        let (function, pixels_per_thread) = if surface.width.is_multiple_of(4)
            && surface.pitch.is_multiple_of(input_alignment)
            && surface.luma.is_multiple_of(u64::from(input_alignment))
            && surface.chroma.is_multiple_of(u64::from(input_alignment))
            && !self.packed_function.is_null()
        {
            (self.packed_function, 4)
        } else {
            (self.function, 1)
        };
        if function.is_null() {
            return None;
        }
        let [y, rv, gu, gv, bu] = &mut matrix;
        let mut args = [
            ptr::from_mut(&mut self.output).cast(),
            ptr::from_mut(&mut surface.luma).cast(),
            ptr::from_mut(&mut surface.chroma).cast(),
            ptr::from_mut(&mut surface.pitch).cast(),
            ptr::from_mut(&mut surface.width).cast(),
            ptr::from_mut(&mut surface.height).cast(),
            ptr::from_mut(&mut surface.sample_bytes).cast(),
            ptr::from_mut(y).cast(),
            ptr::from_mut(rv).cast(),
            ptr::from_mut(gu).cast(),
            ptr::from_mut(gv).cast(),
            ptr::from_mut(bu).cast(),
        ];
        // SAFETY: The mapped planes and device output cover the launch bounds, and CUDA
        // copies the argument values before returning.
        let status = unsafe {
            (self.launch)(
                function,
                surface.width.div_ceil(BLOCK_WIDTH * pixels_per_thread),
                surface.height.div_ceil(BLOCK_HEIGHT),
                1,
                BLOCK_WIDTH,
                BLOCK_HEIGHT,
                1,
                0,
                stream,
                args.as_mut_ptr(),
                ptr::null_mut(),
            )
        };
        (status == 0).then_some(())
    }

    pub(super) fn clear_output(&mut self) {
        if self.output != 0 {
            // SAFETY: The context is current and no launch still reads this allocation.
            unsafe { (self.free)(self.output) };
            self.output = 0;
            self.capacity = 0;
        }
    }
}

impl Drop for RgbKernel {
    fn drop(&mut self) {
        self.clear_output();
        if !self.module.is_null() {
            // SAFETY: This module belongs to the current context and no launch is pending.
            unsafe { (self.unload)(self.module) };
        }
    }
}
