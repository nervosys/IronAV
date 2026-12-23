use crate::job::{FilterCall, Job, OpusJob, OpusMode as JobOpusMode, ProResProfile};
use crate::plan::{plan_with_demuxers, rate_control, Action, Plan};
use ironav_codec::h264::H264Encoder;
use ironav_codec::hevc::HevcEncoder;
use ironav_codec::jpeg::JpegEncoder;
use ironav_codec::mpeg2::enc::Mpeg2Encoder;
use ironav_codec::mpeg4::enc::Mpeg4Encoder;
use ironav_codec::vp8::Vp8Encoder;
use ironav_codec::vp9::Vp9Encoder;
use ironav_codec::av1::enc::Av1Encoder;
use ironav_codec::flac::{decode_batch_to_pcm_s16_le, FlacEncoder};
use ironav_codec::opus::{encode_celt_batch_s16_le, OpusDecoder, OpusEncoder};
use ironav_codec::{build_filter, new_encoder_with_opts, VideoOptions};
use ironav_core::{CodecId, Decoder, Encoder, Error, ErrorCode, FieldOrder, Filter, Frame, MediaType, Packet, Rational, Result, SharedFrame, SharedVideoFrame, StreamParams};
use ironav_hwaccel::{new_video_decoder, new_video_encoder, new_video_transcoder, Direction, HardwareTranscoder, RateControl};
use ironav_formats::create_muxer_new;
use serde::Serialize;
use std::path::Path;
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender};
use std::thread;
use std::time::Instant;

/// Bounded queue depth between stages: deep enough to hide I/O jitter, shallow enough to
/// keep memory and added latency small.
const QUEUE_DEPTH: usize = 64;
/// Smaller in-flight depth for uncompressed raw video so every frame stays inside the decoder's
/// plane recycle pool instead of allocating fresh multi-megabyte buffers.
const RAW_VIDEO_QUEUE_DEPTH: usize = 12;
const PROGRESS_EVERY: u64 = 256;

/// Item handed from the processing thread to the muxer thread.
enum OutItem {
    Packet(Packet),
    /// Uncompressed video frame written plane-by-plane directly to a raw muxer (e.g., Y4M). Once
    /// written, planes lent by `runtime`'s decoder go back to it when the frame is dropped, and
    /// owned ones go back through the recycle channel.
    RawVideo { runtime: usize, frame: SharedVideoFrame },
}

#[derive(Debug, Clone, Serialize)]
pub struct Progress {
    pub packets: u64,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct StepReport {
    pub input_stream: usize,
    pub packets_in: u64,
    pub packets_out: u64,
    pub frames: u64,
    pub bytes_out: u64,
    /// Hardware backend that encoded this stream, or `None` for software / stream copy.
    pub hardware_encoder: Option<&'static str>,
    /// Hardware backend that decoded this stream, or `None` for software / stream copy.
    pub hardware_decoder: Option<&'static str>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Report {
    pub output: String,
    pub format: &'static str,
    pub wall_ms: u64,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub media_seconds: Option<f64>,
    /// Media duration processed per wall-clock second (higher is faster; 1.0 = real time).
    pub realtime_factor: Option<f64>,
    pub throughput_mib_s: f64,
    pub steps: Vec<StepReport>,
    pub plan: Plan,
}

/// Zero-f64, parallel fast paths for common audio transcodes.
enum FastAudio {
    /// Batch FLAC frames and decode directly to interleaved 16-bit LE PCM in parallel.
    FlacToPcmS16 { default_bps: u32, channels: u16, batch: Vec<Packet> },
    /// Feed interleaved 16-bit LE PCM directly into the 16-bit FLAC encoder.
    PcmS16ToFlac { encoder: FlacEncoder },
    /// Decode family-0 Opus mono/stereo packets directly into interleaved S16LE PCM without f64 AudioFrames.
    OpusToPcmS16 { decoder: Box<OpusDecoder>, end_trim: bool, pts: i64, buf_pts: i64, buf_samples: i64, pcm_buf: Vec<u8> },
    /// Buffer S16LE PCM and encode CELT Opus in parallel (with optional parallel 48 kHz resample).
    PcmS16ToOpus { in_rate: u32, channels: usize, bitrate: u32, frame_ms: f64, pcm_bytes: Vec<u8> },
}

fn single_resample_to_48k(filters: &[FilterCall]) -> bool {
    filters.len() == 1
        && filters[0].name == "resample"
        && filters[0].args.len() == 1
        && filters[0].args.get("rate").and_then(|v| v.as_f64()) == Some(48_000.0)
}

const FLAC_DECODE_BATCH: usize = 64;
const OPUS_PCM_BATCH_BYTES: usize = 128 * 1024;

struct Runtime {
    action: Action,
    out_stream: usize,
    decoder: Option<Box<dyn Decoder>>,
    filters: Vec<Box<dyn Filter>>,
    encoder: Option<Box<dyn Encoder>>,
    /// Direct GPU-to-GPU video transcoder (zero-copy NVDEC → NVENC in VRAM when filters are empty).
    hw_transcoder: Option<Box<dyn HardwareTranscoder>>,
    /// Direct integer/parallel audio transcoder bypassing intermediate `f64` `AudioFrame`s.
    fast_audio: Option<FastAudio>,
    /// A text subtitle written as another text codec: the codec the cues come in, its codec data (a
    /// `tx3g` entry for `mov_text`) and the codec written. Cues are converted one at a time, with no
    /// decoder or encoder.
    text_from: Option<(CodecId, Vec<u8>, CodecId)>,
    /// Write decoded `VideoFrame` planes directly to the muxer (skipping `RawVideoEncoder` copy).
    direct_raw_video: bool,
    rep: StepReport,
}

impl Runtime {
    /// Whether decoded frames go to a raw muxer as they are, so that the decoder may lend their planes
    /// ([`Decoder::decode_shared`](ironav_core::Decoder::decode_shared)) instead of copying them out.
    fn lends_frames(&self) -> bool {
        self.direct_raw_video && self.filters.is_empty()
    }

    /// Frames from `decode_shared` as items for the raw muxer.
    fn raw_items(&mut self, ri: usize, frames: Vec<SharedFrame>) -> Vec<OutItem> {
        let frames = frames.into_iter().filter_map(|f| match f {
            SharedFrame::Video(frame) => Some(OutItem::RawVideo { runtime: ri, frame }),
            SharedFrame::Audio(_) => None, // a video decoder returns none
        });
        let out: Vec<OutItem> = frames.collect();
        self.rep.frames += out.len() as u64;
        out
    }

    fn through(&mut self, ri: usize, frames: Vec<Frame>, orders: Vec<FieldOrder>) -> Result<Vec<OutItem>> {
        self.through_from(ri, 0, frames, orders)
    }

    /// Run `frames` through the filters from the `start`th on, then the encoder (or wrap directly as
    /// `OutItem::RawVideo` for zero-copy raw muxers). `orders` says how the decoder laid out each
    /// frame's fields (frames past its end are `Unknown`); a filter that keeps the lines as they are
    /// passes the order on to what it returns.
    fn through_from(&mut self, ri: usize, start: usize, frames: Vec<Frame>, orders: Vec<FieldOrder>) -> Result<Vec<OutItem>> {
        if self.filters[start..].is_empty() {
            let mut out = Vec::with_capacity(frames.len());
            for fr in frames {
                self.rep.frames += 1;
                if self.direct_raw_video {
                    if let Frame::Video(v) = fr {
                        out.push(OutItem::RawVideo { runtime: ri, frame: v.into() });
                        continue;
                    }
                }
                for p in self.encoder.as_mut().expect("transcode steps have an encoder").encode(&fr)? {
                    out.push(OutItem::Packet(p));
                }
                if let Some(dec) = self.decoder.as_mut() {
                    dec.recycle(fr);
                }
            }
            return Ok(out);
        }
        let mut cur: Vec<(Frame, FieldOrder)> = frames.into_iter().enumerate().map(|(i, f)| (f, orders.get(i).copied().unwrap_or_default())).collect();
        for f in &mut self.filters[start..] {
            let mut next = Vec::with_capacity(cur.len());
            for (fr, order) in cur {
                let kept = if f.keeps_field_order() { order } else { FieldOrder::Unknown };
                for o in f.process_interlaced(fr, order)? {
                    next.push((o, kept));
                }
            }
            cur = next;
        }
        let mut out = Vec::with_capacity(cur.len());
        for (fr, _) in cur {
            self.rep.frames += 1;
            if self.direct_raw_video {
                if let Frame::Video(v) = fr {
                    out.push(OutItem::RawVideo { runtime: ri, frame: v.into() });
                    continue;
                }
            }
            for p in self.encoder.as_mut().expect("transcode steps have an encoder").encode(&fr)? {
                out.push(OutItem::Packet(p));
            }
            if let Some(dec) = self.decoder.as_mut() {
                dec.recycle(fr);
            }
        }
        Ok(out)
    }
}

/// Execute `job`: plan, then run reader → process → writer as three pipelined threads.
/// Output is written to `<output>.partial` and renamed on success, so a failed or
/// interrupted run never leaves a truncated file at the real path.
pub fn run(job: &Job, on_progress: &mut dyn FnMut(&Progress)) -> Result<Report> {
    run_with(job, on_progress, None)
}

/// [`run`], stopping with a `cancelled` error (and no output) once `cancel` is set.
pub fn run_with(job: &Job, on_progress: &mut dyn FnMut(&Progress), cancel: Option<&std::sync::atomic::AtomicBool>) -> Result<Report> {
    let t0 = Instant::now();
    crate::policy::check_write(&job.output)?;
    let (plan, demuxes) = plan_with_demuxers(job)?;
    let partial = format!("{}.partial", job.output);
    // exclusive: a leftover or planted <output>.partial is refused, and then not ours to delete
    let mux = create_muxer_new(Path::new(&partial), plan.output.format, plan.fragment_seconds)?;

    let rate = rate_control(&job.video)?;
    match execute(&plan, rate, demuxes, mux, t0, on_progress, cancel) {
        Ok((steps, bytes_in, bytes_out)) => {
            ironav_core::replace_file(Path::new(&partial), Path::new(&job.output))?;
            let wall = t0.elapsed();
            let secs = wall.as_secs_f64().max(1e-9);
            // Y4M and raw streams carry no duration; derive it from the frames actually encoded.
            // With several streams the media lasts as long as the longest.
            let media_seconds = plan
                .output
                .streams
                .iter()
                .zip(&steps)
                .filter_map(|(st, step)| {
                    st.duration_secs().or_else(|| match st.params {
                        ironav_core::StreamParams::Video { frame_rate, .. } if frame_rate.num > 0 => {
                            Some(step.frames.max(step.packets_in) as f64 * frame_rate.den as f64 / frame_rate.num as f64)
                        }
                        _ => None,
                    })
                })
                .max_by(f64::total_cmp);
            Ok(Report {
                output: job.output.clone(),
                format: plan.output.format,
                wall_ms: wall.as_millis() as u64,
                bytes_in,
                bytes_out,
                media_seconds,
                realtime_factor: media_seconds.map(|m| m / secs),
                throughput_mib_s: bytes_in as f64 / (1024.0 * 1024.0) / secs,
                steps,
                plan,
            })
        }
        Err(e) => {
            let _ = std::fs::remove_file(&partial);
            Err(e)
        }
    }
}

type Outcome = (Vec<StepReport>, u64, u64);

fn execute(
    plan: &Plan,
    rate: RateControl,
    mut demuxes: Vec<Box<dyn ironav_core::Demuxer>>,
    mut mux: Box<dyn ironav_core::Muxer>,
    t0: Instant,
    on_progress: &mut dyn FnMut(&Progress),
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<Outcome> {
    let raw_mux = mux.supports_raw_video();
    let (tx_out, rx_out) = sync_channel::<OutItem>(if raw_mux { RAW_VIDEO_QUEUE_DEPTH } else { QUEUE_DEPTH });
    let (tx_recycle, rx_recycle): (Sender<(usize, Frame)>, Receiver<(usize, Frame)>) = channel();
    let out_streams = &plan.output.streams;

    let mut runtimes: Vec<Runtime> = Vec::new();
    let mut by_input: Vec<Vec<Option<usize>>> = (0..demuxes.len()).map(|f| vec![None; plan.input_at(f).streams.len()]).collect();
    for st in &plan.steps {
        let src = &plan.input_at(st.input_file).streams[st.input_stream];
        let dst = &plan.output.streams[st.output_stream];
        let (mut hw_name, mut hw_dec_name) = (None, None);
        let text_from = (st.action == Action::Transcode && dst.params.media_type() == MediaType::Subtitle).then(|| (src.codec, src.extradata.clone(), dst.codec));
        let (decoder, encoder, filters, hw_transcoder, fast_audio) = if st.action == Action::Transcode && text_from.is_none() {
            let hw = st.hardware.iter().find(|h| h.direction == Direction::Encode).and_then(|h| h.chosen);
            let hw_dec = st.hardware.iter().find(|h| h.direction == Direction::Decode).and_then(|h| h.chosen);
            let direct = if st.filters.is_empty() && dst.params.media_type() == MediaType::Video {
                if let (Some(dec_b), Some(enc_b)) = (hw_dec, hw) {
                    crate::policy::current().check_decode(src)?;
                    new_video_transcoder(dec_b, enc_b, src.codec, &src.params, &src.extradata, dst.codec, &dst.params, rate, st.low_latency, st.keyint)?
                } else {
                    None
                }
            } else {
                None
            };
            let fast = if direct.is_none() {
                match (&src.params, &dst.params) {
                    (
                        StreamParams::Audio { sample_rate: sr_in, channels: ch_in },
                        StreamParams::Audio { sample_rate: sr_out, channels: ch_out },
                    ) if ch_in == ch_out => {
                        if st.filters.is_empty() && sr_in == sr_out && src.codec == CodecId::Flac && dst.codec == CodecId::PcmS16Le {
                            crate::policy::current().check_decode(src)?;
                            Some(FastAudio::FlacToPcmS16 {
                                default_bps: src.bits.unwrap_or(16) as u32,
                                channels: *ch_in,
                                batch: Vec::with_capacity(FLAC_DECODE_BATCH),
                            })
                        } else if st.filters.is_empty() && sr_in == sr_out && src.codec == CodecId::PcmS16Le && dst.codec == CodecId::Flac && dst.bits.unwrap_or(16) == 16 {
                            crate::policy::current().check_decode(src)?;
                            Some(FastAudio::PcmS16ToFlac {
                                encoder: FlacEncoder::new(*sr_out, *ch_out, Some(16))?,
                            })
                        } else if st.filters.is_empty()
                            && src.codec == CodecId::Opus
                            && dst.codec == CodecId::PcmS16Le
                            && *sr_in == 48_000
                            && *sr_out == 48_000
                            && (1..=2).contains(ch_in)
                            && src.extradata.get(18).copied().unwrap_or(0) == 0
                        {
                            crate::policy::current().check_decode(src)?;
                            let end_trim = src.time_base.num == 1 && src.time_base.den == 48_000;
                            Some(FastAudio::OpusToPcmS16 {
                                decoder: Box::new(OpusDecoder::new(&src.extradata, &src.params)?),
                                end_trim,
                                pts: 0,
                                buf_pts: 0,
                                buf_samples: 0,
                                pcm_buf: Vec::with_capacity(OPUS_PCM_BATCH_BYTES + 4096),
                            })
                        } else if src.codec == CodecId::PcmS16Le
                            && dst.codec == CodecId::Opus
                            && *sr_out == 48_000
                            && (1..=2).contains(ch_in)
                            && ((st.filters.is_empty() && *sr_in == 48_000) || single_resample_to_48k(&st.filters))
                            && src.duration_secs().is_none_or(|d| d <= 1800.0)
                            && st.opus.as_ref().is_none_or(|o| o.mode.unwrap_or(JobOpusMode::Celt) == JobOpusMode::Celt && !o.dtx)
                        {
                            crate::policy::current().check_decode(src)?;
                            let ch = *ch_in as usize;
                            let bitrate = st.bitrate_kbps.map_or(OpusEncoder::default_bitrate(ch), |k| k * 1000);
                            let frame_ms = st.opus.as_ref().and_then(|o| o.frame_ms).unwrap_or(20.0);
                            // Validate `frame_ms` eagerly so invalid arguments fail before reading packets.
                            let _ = OpusEncoder::new(48_000, ch, bitrate)?.with_frame_ms(frame_ms)?;
                            Some(FastAudio::PcmS16ToOpus {
                                in_rate: *sr_in,
                                channels: ch,
                                bitrate,
                                frame_ms,
                                pcm_bytes: Vec::new(),
                            })
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some(tr) = direct {
                hw_dec_name = hw_dec.map(|b| b.name());
                hw_name = hw.map(|b| b.name());
                (None, None, Vec::new(), Some(tr), None)
            } else if let Some(fa) = fast {
                (None, None, Vec::new(), None, Some(fa))
            } else {
                let mut fs = Vec::new();
                for fc in &st.filters {
                    fs.push(build_filter(&fc.name, &fc.args)?);
                }
                let video = VideoOptions {
                    bframes: st.bframes.map(|n| n as usize),
                    tiles: st.tiles.map(|(cols, rows)| (cols.trailing_zeros(), rows.trailing_zeros())),
                    quarter_mv: st.quarter_mv,
                    altref: st.altref.map(|n| n as usize),
                };
                let encoder = match hw {
                Some(backend) if dst.params.media_type() == MediaType::Video => {
                    hw_name = Some(backend.name());
                    new_video_encoder(backend, dst.codec, &dst.params, rate, st.low_latency, st.keyint)?
                }
                _ if dst.codec == CodecId::Mjpeg && dst.params.media_type() == MediaType::Video => {
                    let quality = st.qp.map_or(JpegEncoder::default_quality(), JpegEncoder::quality_for_qp);
                    Box::new(JpegEncoder::new(quality))
                }
                _ if dst.codec == CodecId::Hevc && dst.params.media_type() == MediaType::Video => {
                    let (qp, bitrate) = match rate {
                        RateControl::ConstQp(q) => (Some(q), None),
                        RateControl::Bitrate(b) => (None, Some(b)),
                    };
                    let e = video.apply_hevc(HevcEncoder::new(&dst.params, qp, bitrate)?);
                    Box::new(match st.keyint {
                        Some(k) => e.with_keyint(k.into()),
                        None => e,
                    })
                }
                _ if dst.codec == CodecId::H264 && dst.params.media_type() == MediaType::Video => {
                    let (qp, bitrate) = match rate {
                        RateControl::ConstQp(q) => (Some(q), None),
                        RateControl::Bitrate(b) => (None, Some(b)),
                    };
                    let e = H264Encoder::new(&dst.params, qp, bitrate)?;
                    let e = if st.low_latency { e.low_latency() } else { e };
                    let e = match st.refs {
                        Some(n) => e.with_refs(n as usize),
                        None => e,
                    };
                    Box::new(match st.keyint {
                        Some(k) => e.with_keyint(k.into()),
                        None => e,
                    })
                }
                _ if dst.codec == CodecId::Vp9 && dst.params.media_type() == MediaType::Video => {
                    let RateControl::ConstQp(q) = rate else {
                        return Err(Error::invalid_arg("the software VP9 encoder is constant quality: set qp, not a bit rate").hint("qp 18-28 is the usual range"));
                    };
                    let e = Vp9Encoder::new(&dst.params, Some(q))?;
                    Box::new(match st.keyint {
                        Some(k) => e.with_keyint(k.into()),
                        None => e,
                    })
                }
                _ if dst.codec == CodecId::Av1 && dst.params.media_type() == MediaType::Video => {
                    let (qp, bitrate) = match rate {
                        RateControl::ConstQp(q) => (Some(q), None),
                        RateControl::Bitrate(b) => (None, Some(b)),
                    };
                    let e = video.apply_av1(Av1Encoder::new(&dst.params, qp, bitrate)?);
                    Box::new(match st.keyint {
                        Some(k) => e.with_keyint(k.into()),
                        None => e,
                    })
                }
                _ if dst.codec == CodecId::Vp8 && dst.params.media_type() == MediaType::Video => {
                    let (qp, bitrate) = match rate {
                        RateControl::ConstQp(q) => (Some(q), None),
                        RateControl::Bitrate(b) => (None, Some(b)),
                    };
                    let e = Vp8Encoder::new(&dst.params, qp, bitrate)?;
                    Box::new(match st.keyint {
                        Some(k) => e.with_keyint(k.into()),
                        None => e,
                    })
                }
                _ if dst.codec == CodecId::Mpeg4 && dst.params.media_type() == MediaType::Video => {
                    // for MPEG-4 a constant quality is the quantiser itself, 1 to 31
                    let (qp, bitrate) = match rate {
                        RateControl::ConstQp(q) => (Some(q), None),
                        RateControl::Bitrate(b) => (None, Some(b)),
                    };
                    let e = video.apply_mpeg4(Mpeg4Encoder::new(&dst.params, qp, bitrate)?);
                    Box::new(match st.keyint {
                        Some(k) => e.with_keyint(k.into()),
                        None => e,
                    })
                }
                _ if dst.codec == CodecId::Mpeg2Video && dst.params.media_type() == MediaType::Video => {
                    // for MPEG-2 too a constant quality is the quantiser code itself, 1 to 31 (the scale is twice it)
                    let (qp, bitrate) = match rate {
                        RateControl::ConstQp(q) => (Some(q), None),
                        RateControl::Bitrate(b) => (None, Some(b)),
                    };
                    let e = video.apply_mpeg2(Mpeg2Encoder::new(&dst.params, qp, bitrate)?);
                    Box::new(match st.keyint {
                        Some(k) => e.with_keyint(k.into()),
                        None => e,
                    })
                }
                _ => {
                    let opus = st.opus.as_ref().map(OpusJob::codec_options);
                    new_encoder_with_opts(dst.codec, &dst.params, dst.bits, st.bitrate_kbps, opus.as_ref(), st.prores_profile.map(ProResProfile::codec_profile), Some(&video))?
                }
            };
                let decoder = match hw_dec {
                    Some(backend) => {
                        crate::policy::current().check_decode(src)?;
                        hw_dec_name = Some(backend.name());
                        new_video_decoder(backend, src.codec, &src.params, &src.extradata)?
                    }
                    None => crate::policy::new_decoder_for(src)?,
                };
                (Some(decoder), Some(encoder), fs, None, None)
            }
        } else {
            (None, None, Vec::new(), None, None)
        };
        by_input[st.input_file][st.input_stream] = Some(runtimes.len());
        let direct_raw_video = raw_mux && st.action == Action::Transcode && dst.codec == CodecId::RawVideo && hw_transcoder.is_none();
        runtimes.push(Runtime {
            action: st.action,
            out_stream: st.output_stream,
            decoder,
            filters,
            encoder,
            hw_transcoder,
            fast_audio,
            text_from,
            direct_raw_video,
            rep: StepReport { input_stream: st.input_stream, hardware_encoder: hw_name, hardware_decoder: hw_dec_name, ..Default::default() },
        });
    }

    // Streams the plan does not use need not be read from disk.
    for (file, d) in demuxes.iter_mut().enumerate() {
        for (stream, used) in by_input[file].iter().enumerate() {
            if used.is_none() {
                d.discard(stream);
            }
        }
    }

    thread::scope(|s| {
        // One reader thread per input file, each feeding its own bounded queue; `process`
        // merges the queues by timestamp so the muxer sees the streams interleaved.
        let mut rx_in = Vec::new();
        let mut readers = Vec::new();
        for mut demux in demuxes {
            let (tx, rx) = sync_channel::<Packet>(QUEUE_DEPTH);
            rx_in.push(rx);
            readers.push(s.spawn(move || -> Result<()> {
                while let Some(p) = demux.read_packet()? {
                    if tx.send(p).is_err() {
                        break; // downstream failed; its error is reported instead
                    }
                }
                Ok(())
            }));
        }
        let bases: Vec<Vec<Rational>> = (0..rx_in.len()).map(|f| plan.input_at(f).streams.iter().map(|s| s.time_base).collect()).collect();
        let writer = s.spawn(move || -> Result<()> {
            mux.write_header(out_streams)?;
            for item in rx_out {
                match item {
                    OutItem::Packet(p) => mux.write_packet(&p)?,
                    OutItem::RawVideo { runtime, frame } => {
                        mux.write_raw_planes(&frame.planes())?;
                        if let Ok(owned) = frame.try_into_video_frame() {
                            let _ = tx_recycle.send((runtime, Frame::Video(owned)));
                        }
                    }
                }
            }
            mux.finish()
        });

        let processed = process(Merge::new(rx_in, bases), tx_out, rx_recycle, &mut runtimes, &by_input, t0, on_progress, cancel);

        let writer = writer.join().map_err(|_| Error::new(ErrorCode::Internal, "writer thread panicked"));
        let readers: Vec<_> = readers.into_iter().map(|r| r.join().map_err(|_| Error::new(ErrorCode::Internal, "reader thread panicked"))).collect();
        let (bytes_in, bytes_out) = processed?;
        writer??;
        for r in readers {
            r??;
        }
        Ok((runtimes.into_iter().map(|r| r.rep).collect(), bytes_in, bytes_out))
    })
}

/// Takes packets from several inputs in timestamp order. Each input is already ordered, so it
/// is enough to hold one packet per input and always release the earliest; ties go to the
/// earlier input. A single input passes straight through.
struct Merge {
    rxs: Vec<Receiver<Packet>>,
    heads: Vec<Option<Packet>>,
    done: Vec<bool>,
    bases: Vec<Vec<Rational>>,
}

impl Merge {
    fn new(rxs: Vec<Receiver<Packet>>, bases: Vec<Vec<Rational>>) -> Self {
        let n = rxs.len();
        Self { rxs, heads: (0..n).map(|_| None).collect(), done: vec![false; n], bases }
    }

    fn next(&mut self) -> Option<(usize, Packet)> {
        if self.rxs.len() == 1 {
            return self.rxs[0].recv().ok().map(|p| (0, p));
        }
        for i in 0..self.rxs.len() {
            if self.heads[i].is_none() && !self.done[i] {
                match self.rxs[i].recv() {
                    Ok(p) => self.heads[i] = Some(p),
                    Err(_) => self.done[i] = true, // reader finished (or failed; join reports it)
                }
            }
        }
        let seconds = |i: usize, p: &Packet| p.pts as f64 * self.bases[i].get(p.stream).map_or(0.0, |b| b.as_f64());
        let pick = (0..self.heads.len())
            .filter_map(|i| self.heads[i].as_ref().map(|p| (i, seconds(i, p))))
            .min_by(|a, b| a.1.total_cmp(&b.1))?
            .0;
        self.heads[pick].take().map(|p| (pick, p))
    }
}

#[allow(clippy::too_many_arguments)]
fn process(
    mut merge: Merge,
    tx: SyncSender<OutItem>,
    rx_recycle: Receiver<(usize, Frame)>,
    runtimes: &mut [Runtime],
    by_input: &[Vec<Option<usize>>],
    t0: Instant,
    on_progress: &mut dyn FnMut(&Progress),
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<(u64, u64)> {
    let (mut bytes_in, mut bytes_out, mut count) = (0u64, 0u64, 0u64);

    macro_rules! drain_recycled {
        () => {
            while let Ok((idx, frame)) = rx_recycle.try_recv() {
                if let Some(dec) = runtimes[idx].decoder.as_mut() {
                    dec.recycle(frame);
                }
            }
        };
    }

    macro_rules! emit {
        ($rt:expr, $packets:expr) => {
            for mut q in $packets {
                q.stream = $rt.out_stream;
                $rt.rep.packets_out += 1;
                $rt.rep.bytes_out += q.data.len() as u64;
                bytes_out += q.data.len() as u64;
                if tx.send(OutItem::Packet(q)).is_err() {
                    return Ok((bytes_in, bytes_out)); // writer failed; its error is reported instead
                }
            }
        };
    }

    macro_rules! emit_items {
        ($rt:expr, $items:expr) => {
            for item in $items {
                match item {
                    OutItem::Packet(mut q) => {
                        q.stream = $rt.out_stream;
                        $rt.rep.packets_out += 1;
                        $rt.rep.bytes_out += q.data.len() as u64;
                        bytes_out += q.data.len() as u64;
                        if tx.send(OutItem::Packet(q)).is_err() {
                            return Ok((bytes_in, bytes_out));
                        }
                    }
                    OutItem::RawVideo { runtime, frame } => {
                        let len: usize = frame.planes().iter().map(|p| p.len()).sum();
                        $rt.rep.packets_out += 1;
                        $rt.rep.bytes_out += len as u64;
                        bytes_out += len as u64;
                        if tx.send(OutItem::RawVideo { runtime, frame }).is_err() {
                            return Ok((bytes_in, bytes_out));
                        }
                    }
                }
            }
        };
    }

    while let Some((file, p)) = merge.next() {
        if cancel.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed)) {
            return Err(Error::new(ErrorCode::Cancelled, "the job was cancelled; nothing was written"));
        }
        drain_recycled!();
        bytes_in += p.data.len() as u64;
        let Some(&Some(ri)) = by_input[file].get(p.stream) else { continue };
        let rt = &mut runtimes[ri];
        rt.rep.packets_in += 1;
        match rt.action {
            Action::Copy => {
                let mut q = p;
                q.stream = rt.out_stream;
                rt.rep.packets_out += 1;
                rt.rep.bytes_out += q.data.len() as u64;
                bytes_out += q.data.len() as u64;
                if tx.send(OutItem::Packet(q)).is_err() {
                    return Ok((bytes_in, bytes_out));
                }
            }
            // a cue is written as a timed-text sample or a SubRip cue; a cue that shows nothing is dropped
            Action::Transcode if rt.text_from.is_some() => {
                let (from, entry, to) = rt.text_from.as_ref().expect("checked");
                let data = if *to == CodecId::SubRip { ironav_formats::subtitle::to_subrip_cue(*from, entry, &p.data) } else { ironav_formats::movtext::encode_cue(*from, &p.data) };
                if let Some(data) = data {
                    emit!(rt, std::iter::once(Packet { data, ..p }));
                }
            }
            Action::Transcode if rt.hw_transcoder.is_some() => {
                let tr = rt.hw_transcoder.as_mut().expect("checked");
                let (frames, out) = tr.transcode(&p)?;
                rt.rep.frames += frames;
                emit!(rt, out);
            }
            Action::Transcode if rt.fast_audio.is_some() => match rt.fast_audio.as_mut().expect("checked") {
                FastAudio::FlacToPcmS16 { default_bps, channels, batch } => {
                    batch.push(p);
                    if batch.len() >= FLAC_DECODE_BATCH {
                        let out = decode_batch_to_pcm_s16_le(batch, *default_bps, *channels)?;
                        batch.clear();
                        rt.rep.frames += out.len() as u64;
                        emit!(rt, out);
                    }
                }
                FastAudio::PcmS16ToFlac { encoder } => {
                    rt.rep.frames += 1;
                    let out = encoder.encode_pcm_s16_le(&p.data)?;
                    emit!(rt, out);
                }
                FastAudio::OpusToPcmS16 { decoder, end_trim, pts, buf_pts, buf_samples, pcm_buf } => {
                    let max_samples = (*end_trim && p.duration > 0).then_some(p.duration as usize);
                    let written = decoder.decode_packet_to_s16_le(&p.data, max_samples, pcm_buf)?;
                    if written > 0 {
                        if *buf_samples == 0 {
                            *buf_pts = *pts;
                        }
                        *pts += written as i64;
                        *buf_samples += written as i64;
                        rt.rep.frames += 1;
                        if pcm_buf.len() >= OPUS_PCM_BATCH_BYTES {
                            let data = std::mem::replace(pcm_buf, Vec::with_capacity(OPUS_PCM_BATCH_BYTES + 4096));
                            let pkt_pts = *buf_pts;
                            let dur = *buf_samples;
                            *buf_samples = 0;
                            emit!(rt, std::iter::once(Packet { stream: 0, pts: pkt_pts, duration: dur, data }));
                        }
                    }
                }
                FastAudio::PcmS16ToOpus { pcm_bytes, .. } => {
                    rt.rep.frames += 1;
                    pcm_bytes.extend_from_slice(&p.data);
                }
            },
            Action::Transcode if rt.lends_frames() => {
                let frames = rt.decoder.as_mut().expect("transcode steps have a decoder").decode_shared(&p)?;
                let out = rt.raw_items(ri, frames);
                emit_items!(rt, out);
            }
            Action::Transcode => {
                let dec = rt.decoder.as_mut().expect("transcode steps have a decoder");
                let frames = dec.decode(&p)?;
                let orders = dec.field_orders();
                let out = rt.through(ri, frames, orders)?;
                emit_items!(rt, out);
            }
        }
        count += 1;
        if count % PROGRESS_EVERY == 0 {
            on_progress(&Progress { packets: count, bytes_in, bytes_out, elapsed_ms: t0.elapsed().as_millis() as u64 });
        }
    }

    for ri in 0..runtimes.len() {
        drain_recycled!();
        let rt = &mut runtimes[ri];
        if rt.action == Action::Transcode && rt.text_from.is_none() {
            if let Some(tr) = rt.hw_transcoder.as_mut() {
                let (frames, out) = tr.flush()?;
                rt.rep.frames += frames;
                emit!(rt, out);
                continue;
            }
            if let Some(fa) = rt.fast_audio.as_mut() {
                match fa {
                    FastAudio::FlacToPcmS16 { default_bps, channels, batch } => {
                        if !batch.is_empty() {
                            let out = decode_batch_to_pcm_s16_le(batch, *default_bps, *channels)?;
                            batch.clear();
                            rt.rep.frames += out.len() as u64;
                            emit!(rt, out);
                        }
                    }
                    FastAudio::PcmS16ToFlac { encoder } => {
                        let out = encoder.flush()?;
                        emit!(rt, out);
                    }
                    FastAudio::OpusToPcmS16 { buf_pts, buf_samples, pcm_buf, .. } => {
                        if !pcm_buf.is_empty() {
                            let data = std::mem::take(pcm_buf);
                            let pkt_pts = *buf_pts;
                            let dur = *buf_samples;
                            *buf_samples = 0;
                            emit!(rt, std::iter::once(Packet { stream: 0, pts: pkt_pts, duration: dur, data }));
                        }
                    }
                    FastAudio::PcmS16ToOpus { in_rate, channels, bitrate, frame_ms, pcm_bytes } => {
                        if !pcm_bytes.is_empty() {
                            let out = encode_celt_batch_s16_le(pcm_bytes, *in_rate, *channels, *bitrate, *frame_ms)?;
                            pcm_bytes.clear();
                            emit!(rt, out);
                        }
                    }
                }
                continue;
            }
            if rt.lends_frames() {
                let frames = rt.decoder.as_mut().expect("decoder").flush_shared()?;
                let out = rt.raw_items(ri, frames);
                emit_items!(rt, out);
                continue;
            }
            let dec = rt.decoder.as_mut().expect("decoder");
            let frames = dec.flush()?;
            let orders = dec.field_orders();
            let mut out = rt.through(ri, frames, orders)?;
            // a filter with look-ahead hands over what it held back, for the filters after it
            for i in 0..rt.filters.len() {
                let held = rt.filters[i].flush()?;
                out.extend(rt.through_from(ri, i + 1, held, Vec::new())?);
            }
            if !rt.direct_raw_video {
                for p in rt.encoder.as_mut().expect("encoder").flush()? {
                    out.push(OutItem::Packet(p));
                }
            }
            emit_items!(rt, out);
        }
    }
    Ok((bytes_in, bytes_out))
}
