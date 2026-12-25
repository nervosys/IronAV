//! C entry points for the Swift view (see `mobile/modules/ironav/ios/ironav_mobile.h`).

use crate::{Engine, Window};
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Arc;

struct Layer(*mut c_void);

// SAFETY: the layer is only handed to wgpu, on the engine's thread.
unsafe impl Send for Layer {}
unsafe impl Sync for Layer {}

impl Window for Layer {
    fn surface(&self, instance: &wgpu::Instance) -> Result<wgpu::Surface<'static>, String> {
        // SAFETY: the host keeps the layer alive until `ironav_detach` returns.
        unsafe { instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::CoreAnimationLayer(self.0)) }.map_err(|e| e.to_string())
    }
}

/// # Safety
/// `s` is null or a NUL-terminated string.
unsafe fn string(s: *const c_char) -> String {
    if s.is_null() { String::new() } else { CStr::from_ptr(s).to_string_lossy().into_owned() }
}

fn answer(s: String) -> *mut c_char {
    CString::new(s).map_or(std::ptr::null_mut(), CString::into_raw)
}

/// Null when the engine cannot start. It lives as long as the process.
#[no_mangle]
pub extern "C" fn ironav_create() -> *mut Engine {
    Engine::new().map_or(std::ptr::null_mut(), |e| Box::into_raw(Box::new(e)))
}

/// # Safety
/// `e` is null or from `ironav_create`; `layer` is a `CAMetalLayer` that stays alive until `ironav_detach` returns.
#[no_mangle]
pub unsafe extern "C" fn ironav_attach(e: *const Engine, layer: *mut c_void, width: u32, height: u32) {
    if let Some(e) = e.as_ref().filter(|_| !layer.is_null()) {
        e.attach(Arc::new(Layer(layer)), width, height);
    }
}

/// # Safety
/// `e` is null or from `ironav_create`.
#[no_mangle]
pub unsafe extern "C" fn ironav_resize(e: *const Engine, width: u32, height: u32) {
    if let Some(e) = e.as_ref() {
        e.resize(width, height);
    }
}

/// The layer is free when this returns.
///
/// # Safety
/// `e` is null or from `ironav_create`.
#[no_mangle]
pub unsafe extern "C" fn ironav_detach(e: *const Engine) {
    if let Some(e) = e.as_ref() {
        e.detach();
    }
}

/// # Safety
/// `e` is null or from `ironav_create`.
#[no_mangle]
pub unsafe extern "C" fn ironav_close(e: *const Engine) {
    if let Some(e) = e.as_ref() {
        e.close();
    }
}

/// Free the answer with `ironav_string_free`.
///
/// # Safety
/// `e` is null or from `ironav_create`; the strings are NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ironav_open(e: *const Engine, path: *const c_char, options: *const c_char) -> *mut c_char {
    let (path, options) = (string(path), string(options));
    e.as_ref().map_or(std::ptr::null_mut(), |e| answer(e.open(&path, &options)))
}

/// Free the answer with `ironav_string_free`.
///
/// # Safety
/// `e` is null or from `ironav_create`; `request` is NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ironav_command(e: *const Engine, request: *const c_char) -> *mut c_char {
    let request = string(request);
    e.as_ref().map_or(std::ptr::null_mut(), |e| answer(e.command(&request)))
}

/// Free the answer with `ironav_string_free`.
///
/// # Safety
/// `e` is null or from `ironav_create`.
#[no_mangle]
pub unsafe extern "C" fn ironav_status(e: *const Engine) -> *mut c_char {
    e.as_ref().map_or(std::ptr::null_mut(), |e| answer(e.status()))
}

/// # Safety
/// `s` is null or an answer from this library that was not freed before.
#[no_mangle]
pub unsafe extern "C" fn ironav_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}
