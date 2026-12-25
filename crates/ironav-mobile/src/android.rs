//! JNI entry points of `expo.modules.ironav.Native`.
//!
//! Kotlin holds the `Engine` as a `long`, and keeps one for the life of the process.

use crate::{Engine, Window};
use ironav_hwaccel::mediacodec::{set_decoder_chooser, MediaCodecSurface, Wanted, Window as NativeWindow};
use ironav_player::SurfaceFactory;
use jni::objects::{GlobalRef, JClass, JObject, JString, JValue};
use jni::sys::{jint, jlong, jstring};
use jni::{JNIEnv, JavaVM};
use std::ffi::c_void;
use std::fs::File;
use std::io;
use std::os::fd::FromRawFd;
use std::path::Path;
use std::sync::{Arc, OnceLock};

#[link(name = "android")]
extern "C" {
    fn ANativeWindow_fromSurface(env: *mut c_void, surface: *mut c_void) -> *mut c_void;
}

struct AndroidWindow(NativeWindow);

impl Window for AndroidWindow {
    fn surface(&self, instance: &wgpu::Instance) -> Result<wgpu::Surface<'static>, String> {
        let target = wgpu::SurfaceTargetUnsafe::RawHandle {
            raw_display_handle: Some(wgpu::rwh::RawDisplayHandle::Android(wgpu::rwh::AndroidDisplayHandle::new())),
            raw_window_handle: wgpu::rwh::RawWindowHandle::AndroidNdk(wgpu::rwh::AndroidNdkWindowHandle::new(self.0.as_ptr())),
        };
        // SAFETY: the window lives as long as `self`, which `Screen` keeps until after the surface.
        unsafe { instance.create_surface_unsafe(target) }.map_err(|e| e.to_string())
    }

    fn decoder(&self) -> Option<SurfaceFactory> {
        let window = self.0.clone();
        Some(Box::new(move |s| {
            let dec = MediaCodecSurface::new(s.stream.codec, &s.stream.params, &s.stream.extradata, s.color, s.rotation, window.clone())?;
            Ok(Box::new(dec))
        }))
    }
}

/// What the opener of `content://` names needs. Threads made here cannot look the class up by name.
struct Java {
    vm: JavaVM,
    native: GlobalRef,
}

static JAVA: OnceLock<Java> = OnceLock::new();

/// Opens `content://` names through Android, which gives a descriptor with its own position each time.
fn open_content(path: &Path) -> Option<io::Result<File>> {
    let uri = path.to_str().filter(|p| p.starts_with("content://"))?;
    let open = || -> jni::errors::Result<jint> {
        let java = JAVA.get().ok_or(jni::errors::Error::JNIEnvMethodNotFound("the engine was not created"))?;
        let mut env = java.vm.attach_current_thread()?;
        let uri = env.new_string(uri)?;
        let class = <&JClass>::from(java.native.as_obj());
        let fd = env.call_static_method(class, "openContent", "(Ljava/lang/String;)I", &[JValue::Object(&uri)]).and_then(|v| v.i());
        if fd.is_err() {
            // a pending exception would break every later call on this thread
            let _ = env.exception_describe();
            let _ = env.exception_clear();
        }
        fd
    };
    Some(match open() {
        // SAFETY: Kotlin detached the descriptor, so it is ours alone.
        Ok(fd) if fd >= 0 => Ok(unsafe { File::from_raw_fd(fd) }),
        Ok(_) => Err(io::Error::new(io::ErrorKind::NotFound, "Android cannot open this file, or no longer lets the app read it")),
        Err(e) => Err(io::Error::other(e.to_string())),
    })
}

/// The name of a decoder that says it can do this. Without Java's answer there is none, and IronAV decodes.
fn choose_decoder(w: &Wanted) -> Option<String> {
    let java = JAVA.get()?;
    let mut env = java.vm.attach_current_thread().ok()?;
    let mime = env.new_string(w.mime).ok()?;
    let class = <&JClass>::from(java.native.as_obj());
    let args = [JValue::Object(&mime), JValue::Int(w.width as jint), JValue::Int(w.height as jint), JValue::Int(w.bits.into())];
    match env.call_static_method(class, "chooseDecoder", "(Ljava/lang/String;III)Ljava/lang/String;", &args).and_then(|v| v.l()) {
        Ok(name) if !name.is_null() => env.get_string(&JString::from(name)).ok().map(Into::into),
        Ok(_) => None,
        Err(_) => {
            let _ = env.exception_describe();
            let _ = env.exception_clear();
            None
        }
    }
}

/// # Safety
/// `handle` is 0 or came from `nCreate`.
unsafe fn engine<'a>(handle: jlong) -> Option<&'a Engine> {
    (handle as *const Engine).as_ref()
}

fn string(env: &mut JNIEnv, s: &JString) -> String {
    env.get_string(s).map(Into::into).unwrap_or_default()
}

fn answer(env: &mut JNIEnv, s: &str) -> jstring {
    env.new_string(s).map_or(std::ptr::null_mut(), |s| s.into_raw())
}

/// Returns 0 when the engine cannot start.
#[no_mangle]
extern "system" fn Java_expo_modules_ironav_Native_nCreate(env: JNIEnv, class: JClass, context: JObject) -> jlong {
    android_logger::init_once(android_logger::Config::default().with_tag("ironav").with_max_level(log::LevelFilter::Info));
    let setup = || -> jni::errors::Result<()> {
        if JAVA.get().is_some() {
            return Ok(());
        }
        let vm = env.get_java_vm()?;
        // The sound output asks for the context for as long as the process lives.
        let context = std::mem::ManuallyDrop::new(env.new_global_ref(&context)?);
        // SAFETY: both pointers stay valid for the life of the process, and this runs once.
        unsafe { ndk_context::initialize_android_context(vm.get_java_vm_pointer().cast(), context.as_obj().as_raw().cast()) };
        let _ = JAVA.set(Java { vm, native: env.new_global_ref(&class)? });
        ironav_formats::set_file_opener(open_content);
        set_decoder_chooser(Box::new(choose_decoder));
        Ok(())
    };
    if let Err(e) = setup() {
        log::error!("cannot reach Java: {e}");
        return 0;
    }
    match Engine::new() {
        Ok(e) => Box::into_raw(Box::new(e)) as jlong,
        Err(e) => {
            log::error!("cannot start: {e}");
            0
        }
    }
}

#[no_mangle]
extern "system" fn Java_expo_modules_ironav_Native_nAttach(env: JNIEnv, _: JClass, handle: jlong, surface: JObject, width: jint, height: jint) {
    let Some(e) = (unsafe { engine(handle) }) else { return };
    // SAFETY: `env` and `surface` are valid during this call, and the reference that comes back is handed over.
    let window = unsafe { NativeWindow::from_owned(ANativeWindow_fromSurface(env.get_raw().cast(), surface.as_raw().cast())) };
    match window {
        Some(w) => e.attach(Arc::new(AndroidWindow(w)), width.max(1) as u32, height.max(1) as u32),
        None => log::error!("the surface has no native window"),
    }
}

#[no_mangle]
extern "system" fn Java_expo_modules_ironav_Native_nResize(_: JNIEnv, _: JClass, handle: jlong, width: jint, height: jint) {
    if let Some(e) = unsafe { engine(handle) } {
        e.resize(width.max(0) as u32, height.max(0) as u32);
    }
}

#[no_mangle]
extern "system" fn Java_expo_modules_ironav_Native_nDetach(_: JNIEnv, _: JClass, handle: jlong) {
    if let Some(e) = unsafe { engine(handle) } {
        e.detach();
    }
}

#[no_mangle]
extern "system" fn Java_expo_modules_ironav_Native_nClose(_: JNIEnv, _: JClass, handle: jlong) {
    if let Some(e) = unsafe { engine(handle) } {
        e.close();
    }
}

#[no_mangle]
extern "system" fn Java_expo_modules_ironav_Native_nOpen(mut env: JNIEnv, _: JClass, handle: jlong, path: JString, options: JString) -> jstring {
    let (path, options) = (string(&mut env, &path), string(&mut env, &options));
    let out = unsafe { engine(handle) }.map_or_else(String::new, |e| e.open(&path, &options));
    answer(&mut env, &out)
}

#[no_mangle]
extern "system" fn Java_expo_modules_ironav_Native_nCommand(mut env: JNIEnv, _: JClass, handle: jlong, request: JString) -> jstring {
    let request = string(&mut env, &request);
    let out = unsafe { engine(handle) }.map_or_else(String::new, |e| e.command(&request));
    answer(&mut env, &out)
}

#[no_mangle]
extern "system" fn Java_expo_modules_ironav_Native_nStatus(mut env: JNIEnv, _: JClass, handle: jlong) -> jstring {
    let out = unsafe { engine(handle) }.map_or_else(String::new, Engine::status);
    answer(&mut env, &out)
}
