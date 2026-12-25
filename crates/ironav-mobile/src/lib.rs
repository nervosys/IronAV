//! Runs IronAV's [`Player`](ironav_player::Player) on a phone or tablet.
//!
//! One thread owns the native surface and whatever draws on it. Video that the phone's hardware decodes goes from the
//! decoder to the display without being copied. Everything else is decoded by IronAV and drawn with the GPU. The host
//! sends files and JSON commands, and tells when the surface comes, changes or goes.

mod engine;
mod screen;

#[cfg(target_os = "android")]
mod android;
#[cfg(target_vendor = "apple")]
mod apple;

pub use engine::Engine;
pub use screen::Window;
