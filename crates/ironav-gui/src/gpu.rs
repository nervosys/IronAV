//! The video view of the window: an `egui_wgpu` paint callback around [`ironav_player::gpu::GpuVideo`].
//!
//! eframe 0.37 renders with wgpu by default (the `wgpu`
//! feature is in its default set, and the workspace does not turn it off), so this needs no
//! second GL context next to egui's own. If the window has no wgpu render state
//! (another backend) or the picture is a format the shader does not cover (RGB24), the player
//! falls back to the CPU converter, which is still what snapshots use.

use eframe::egui;
use eframe::egui_wgpu::{self, wgpu, CallbackResources, CallbackTrait, ScreenDescriptor};
pub use ironav_player::gpu::supported;
use ironav_player::gpu::GpuVideo;
use ironav_player::TimedFrame;
use std::sync::Arc;

/// Set the video view up in `rs`. Call once when the window's renderer exists.
pub fn install(rs: &egui_wgpu::RenderState) {
    let g = GpuVideo::new(&rs.device, rs.target_format);
    rs.renderer.write().callback_resources.insert(g);
}

/// The paint callback: one picture, drawn into the rectangle it was added with.
pub struct VideoCallback {
    pub frame: Arc<TimedFrame>,
}

impl VideoCallback {
    /// A shape to add to a painter that draws `frame` into `rect`.
    pub fn shape(rect: egui::Rect, frame: Arc<TimedFrame>) -> egui::Shape {
        egui::Shape::Callback(egui_wgpu::Callback::new_paint_callback(rect, Self { frame }))
    }
}

impl CallbackTrait for VideoCallback {
    fn prepare(&self, device: &wgpu::Device, queue: &wgpu::Queue, _screen: &ScreenDescriptor, _encoder: &mut wgpu::CommandEncoder, resources: &mut CallbackResources) -> Vec<wgpu::CommandBuffer> {
        if let Some(g) = resources.get_mut::<GpuVideo>() {
            g.upload(device, queue, &self.frame);
        }
        Vec::new()
    }

    fn paint(&self, _info: egui::PaintCallbackInfo, pass: &mut wgpu::RenderPass<'static>, resources: &CallbackResources) {
        if let Some(g) = resources.get::<GpuVideo>() {
            g.draw(pass);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::future::Future;
    use std::task::{Context, Poll, Waker};

    pub(crate) fn block_on<T>(f: impl Future<Output = T>) -> T {
        let mut f = std::pin::pin!(f);
        let mut cx = Context::from_waker(Waker::noop());
        loop {
            if let Poll::Ready(v) = f.as_mut().poll(&mut cx) {
                return v;
            }
            std::thread::yield_now();
        }
    }
}
