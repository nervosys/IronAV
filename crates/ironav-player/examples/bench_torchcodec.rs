//! IronAV's in-process decode worker for `bench/vs_torchcodec.py`.

use ironav_codec::{av1::Av1Decoder, h264::H264Decoder, hevc::HevcDecoder, vp9::Vp9Decoder};
use ironav_core::{CodecId, Decoder, Frame, PixelFormat, SharedFrame, StreamParams};
use ironav_formats::open_demuxer_lazy;
use ironav_player::{into_rgb_frame_recycling, open_video_decoder, request_rgb_output, rgb_shared_frame_with};
use serde_json::json;
use std::hint::black_box;
use std::path::Path;
use std::time::{Duration, Instant};

fn main() {
    if let Err(error) = run() {
        eprintln!("bench_torchcodec: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let (path, threads, mode, device) = match args.as_slice() {
        [path, threads, mode] => (path, threads, mode, "cpu"),
        [path, threads, mode, device] => (path, threads, mode, device.to_str().ok_or("invalid device")?),
        _ => return Err("usage: bench_torchcodec FILE THREADS MODE [cpu|cpu-shared|cuda|cuda-planar]".into()),
    };
    let planar_readback = device == "cuda-planar";
    let device = if planar_readback { "cuda" } else { device };
    // frames whose planes the decoder may share (`Decoder::decode_shared`)
    let share = device == "cpu-shared";
    let device = if share { "cpu" } else { device };
    let threads = threads
        .to_str()
        .ok_or("invalid thread count")?
        .parse::<usize>()?;
    let (verify, verify_all, profile, planar_output) = match mode.to_str() {
        Some("time") => (false, false, false, false),
        Some("verify") => (true, false, false, false),
        Some("verify-all") => (true, true, false, false),
        Some("profile") => (false, false, true, false),
        Some("time-planar") => (false, false, false, true),
        Some("verify-planar") => (true, false, false, true),
        _ => return Err("expected time, verify, verify-all, profile, time-planar, or verify-planar".into()),
    };
    if planar_output && device != "cpu" {
        return Err("planar output requires the CPU decoder".into());
    }
    if threads == 0 {
        return Err("thread count must be positive".into());
    }

    let start = Instant::now();
    let mut demuxer = open_demuxer_lazy(Path::new(path))?;
    let stream = demuxer
        .streams()
        .iter()
        .find(|s| matches!(s.params, StreamParams::Video { .. }))
        .cloned()
        .ok_or("no video stream")?;
    for index in demuxer
        .streams()
        .iter()
        .map(|s| s.index)
        .collect::<Vec<_>>()
    {
        if index != stream.index {
            demuxer.discard(index);
        }
    }
    let container_color = demuxer.color_info(stream.index);
    let container_hdr = demuxer.hdr_metadata(stream.index);
    let mut decoder: Box<dyn Decoder> = match (device, stream.codec) {
        ("cpu", CodecId::H264) => Box::new(H264Decoder::with_threads(threads)),
        ("cpu", CodecId::Hevc) => Box::new(HevcDecoder::with_threads(threads)),
        ("cpu", CodecId::Vp9) => Box::new(Vp9Decoder::with_threads(threads)),
        ("cpu", CodecId::Av1) => Box::new(Av1Decoder::with_threads(&stream.extradata, threads)),
        ("cuda", CodecId::H264 | CodecId::Hevc | CodecId::Av1) => {
            let (decoder, backend) = open_video_decoder(&stream, "cuda")?;
            if backend != "cuda" {
                return Err(format!("expected the CUDA backend, got {backend}").into());
            }
            decoder
        }
        ("cpu" | "cuda", _) => return Err("the benchmark supports H.264, HEVC, VP9 and AV1 (VP9 not on CUDA)".into()),
        _ => return Err("expected cpu or cuda".into()),
    };
    let mut first = None;
    let mut count = 0;
    let mut cuda_rgb_frames = 0;
    let mut size = None;
    let mut pts_seconds = Vec::new();
    let mut pixels = Vec::new();
    let mut pixel_hashes = Vec::new();
    let mut planar_frames = Vec::new();
    if device == "cuda" && !planar_readback {
        request_rgb_output(decoder.as_mut(), u32::MAX, container_color);
    }
    let opening = profile.then(|| start.elapsed());
    let mut conversion = Duration::ZERO;
    let mut consume = |frames: Vec<SharedFrame>, decoder: &mut dyn Decoder| {
        for frame in frames {
            let SharedFrame::Video(video) = frame else { continue };
            let pts = video.pts;
            if planar_output {
                black_box(video.planes());
                first.get_or_insert_with(|| start.elapsed().as_secs_f64());
                size.get_or_insert([video.width, video.height]);
                count += 1;
                if verify {
                    let format = if video.pix_fmt == PixelFormat::Gray8 { "gray" } else { video.pix_fmt.name() };
                    pts_seconds.push(pts as f64 * stream.time_base.as_f64());
                    planar_frames.push(json!({
                        "size": [video.width, video.height],
                        "format": format,
                        "crc32": video.planes().iter().map(|plane| crc32fast::hash(plane)).collect::<Vec<_>>(),
                    }));
                }
                // done with the frame: its buffers can hold a later one (shared ones go back when dropped)
                if let Ok(video) = video.try_into_video_frame() {
                    decoder.recycle(Frame::Video(video));
                }
                continue;
            }
            if device == "cuda" && video.pix_fmt == PixelFormat::Rgb24 {
                cuda_rgb_frames += 1;
            }
            let color = decoder.color_info().or(container_color);
            let hdr = decoder.hdr_metadata().or(container_hdr);
            let before_conversion = profile.then(Instant::now);
            let (width, height, rgb) = if share {
                let rgb = rgb_shared_frame_with(&video, color, hdr);
                // frames of a decoder that does not share are owned: reuse their planes
                if let Ok(video) = video.try_into_video_frame() {
                    decoder.recycle(Frame::Video(video));
                }
                rgb
            } else {
                into_rgb_frame_recycling(video.into_video_frame(), decoder, color, hdr, None, None)
            };
            black_box(&rgb);
            if let Some(before) = before_conversion {
                conversion += before.elapsed();
            }
            first.get_or_insert_with(|| start.elapsed().as_secs_f64());
            size.get_or_insert([width, height]);
            count += 1;
            if verify {
                pts_seconds.push(pts as f64 * stream.time_base.as_f64());
                let (w, h) = (width as usize, height as usize);
                for n in 1..=3 {
                    let offset = 3 * (n * h / 4 * w + n * w / 4);
                    pixels.extend_from_slice(&rgb[offset..offset + 3]);
                }
            }
            if verify_all {
                pixel_hashes.push(rgb.iter().fold(0xcbf29ce484222325_u64, |hash, &byte| {
                    (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
                }));
            }
        }
    };
    while let Some(packet) = demuxer.read_packet()? {
        if packet.stream == stream.index {
            let frames = if share { decoder.decode_shared(&packet)? } else { decoder.decode(&packet)?.into_iter().map(SharedFrame::from).collect() };
            consume(frames, &mut *decoder);
        }
    }
    let frames = if share { decoder.flush_shared()? } else { decoder.flush()?.into_iter().map(SharedFrame::from).collect() };
    consume(frames, &mut *decoder);
    let elapsed = start.elapsed();
    println!(
        "{}",
        json!({
            "frames": count,
            "device": device,
            "cuda_rgb_frames": cuda_rgb_frames,
            "size": size.ok_or("no decoded frames")?,
            "first_frame_s": first,
            "elapsed_s": elapsed.as_secs_f64(),
            "phases_s": opening.map(|opening| json!({
                "open": opening.as_secs_f64(),
                "demux_and_decode": elapsed.saturating_sub(opening + conversion).as_secs_f64(),
                "rgb_conversion": conversion.as_secs_f64(),
            })),
            "pts_seconds": pts_seconds,
            "rgb_samples": pixels,
            "rgb_hashes": pixel_hashes,
            "output": if planar_output { "planar" } else { "rgb" },
            "planar_frames": planar_frames,
        })
    );
    Ok(())
}
