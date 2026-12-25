//! Drawing pictures from memory on the native surface with wgpu.

use ironav_player::gpu::GpuVideo;
use ironav_player::{SurfaceFactory, TimedFrame};
use std::sync::Arc;

/// The host's native surface.
pub trait Window: Send + Sync {
    /// Makes the wgpu surface. The window outlives it.
    fn surface(&self, instance: &wgpu::Instance) -> Result<wgpu::Surface<'static>, String>;

    /// Makes hardware decoders that draw on this window themselves, if the system has such.
    fn decoder(&self) -> Option<SurfaceFactory> {
        None
    }
}

/// The device is kept while there is no surface, so that returning to the app is quick.
pub struct Gpu {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    video: Option<(wgpu::TextureFormat, GpuVideo)>,
}

impl Gpu {
    /// Vulkan or Metal, then OpenGL ES for phones whose Vulkan driver does not work.
    fn open(window: &dyn Window) -> Result<(Self, wgpu::Surface<'static>), String> {
        let mut why = String::new();
        for backends in [wgpu::Backends::PRIMARY, wgpu::Backends::GL] {
            let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
            desc.backends = backends;
            let instance = wgpu::Instance::new(desc);
            let opened = window.surface(&instance).and_then(|surface| {
                let options = wgpu::RequestAdapterOptions { compatible_surface: Some(&surface), power_preference: wgpu::PowerPreference::LowPower, ..Default::default() };
                let adapter = pollster::block_on(instance.request_adapter(&options)).map_err(|e| e.to_string())?;
                // Ask for no more than the phone has.
                let desc = wgpu::DeviceDescriptor { required_limits: wgpu::Limits::downlevel_webgl2_defaults().using_resolution(adapter.limits()), ..Default::default() };
                let (device, queue) = pollster::block_on(adapter.request_device(&desc)).map_err(|e| e.to_string())?;
                Ok((adapter, device, queue, surface))
            });
            match opened {
                Ok((adapter, device, queue, surface)) => return Ok((Self { instance, adapter, device, queue, video: None }, surface)),
                Err(e) => why = e,
            }
        }
        Err(format!("no usable GPU: {why}"))
    }
}

pub struct Screen {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    // after `surface`, which must be dropped first
    _window: Arc<dyn Window>,
}

impl Screen {
    pub fn open(gpu: &mut Option<Gpu>, window: Arc<dyn Window>, width: u32, height: u32) -> Result<Self, String> {
        let surface = match gpu {
            Some(g) => window.surface(&g.instance)?,
            None => {
                let (g, surface) = Gpu::open(&*window)?;
                *gpu = Some(g);
                surface
            }
        };
        let g = gpu.as_mut().ok_or("no GPU")?;
        let mut config = surface.get_default_config(&g.adapter, width.max(1), height.max(1)).ok_or("the GPU cannot draw on this surface")?;
        // The shader writes sRGB-encoded colours; a plain format takes them as they are.
        let formats = surface.get_capabilities(&g.adapter).formats;
        config.format = [wgpu::TextureFormat::Rgba8Unorm, wgpu::TextureFormat::Bgra8Unorm].into_iter().find(|f| formats.contains(f)).unwrap_or(config.format);
        config.present_mode = wgpu::PresentMode::Fifo;
        surface.configure(&g.device, &config);
        if g.video.as_ref().is_none_or(|(f, _)| *f != config.format) {
            g.video = Some((config.format, GpuVideo::new(&g.device, config.format)));
        }
        Ok(Self { surface, config, _window: window })
    }

    pub fn resize(&mut self, gpu: &Gpu, width: u32, height: u32) {
        if width > 0 && height > 0 && (self.config.width, self.config.height) != (width, height) {
            (self.config.width, self.config.height) = (width, height);
            self.surface.configure(&gpu.device, &self.config);
        }
    }

    /// Draws `frame` over the whole surface. `false` when the surface was not ready and the picture is still due.
    pub fn draw(&self, gpu: &mut Gpu, frame: &Arc<TimedFrame>, rotation: Option<u16>) -> Result<bool, String> {
        use wgpu::CurrentSurfaceTexture as T;
        let Some((_, video)) = &mut gpu.video else { return Ok(false) };
        if let Some(degrees) = rotation {
            video.set_rotation(degrees);
        }
        let target = match self.surface.get_current_texture() {
            T::Success(t) | T::Suboptimal(t) => t,
            T::Outdated => {
                self.surface.configure(&gpu.device, &self.config);
                return Ok(false);
            }
            T::Timeout | T::Occluded => return Ok(false),
            T::Lost | T::Validation => return Err("the surface was lost".into()),
        };
        video.upload(&gpu.device, &gpu.queue, frame);
        let view = target.texture.create_view(&Default::default());
        let mut encoder = gpu.device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("video"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            video.draw(&mut pass);
        }
        gpu.queue.submit([encoder.finish()]);
        gpu.queue.present(target);
        Ok(true)
    }
}
