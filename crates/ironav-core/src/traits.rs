use crate::{Attachment, Chapter, ColorInfo, Error, ErrorCode, FieldOrder, Frame, HdrMetadata, Packet, Rational, Result, SharedFrame, StreamInfo, StreamParams, VideoFrame};

// All stage traits are `Send` so the engine can run each stage on its own thread and
// move packets/frames between stages without copying.

pub trait Demuxer: Send {
    fn format_name(&self) -> &'static str;
    fn streams(&self) -> &[StreamInfo];
    /// `Ok(None)` signals end of input.
    fn read_packet(&mut self) -> Result<Option<Packet>>;
    /// Optional: return a consumed packet's backing buffer so the demuxer can reuse it for large
    /// packets (e.g. ProRes / DNxHR frames) instead of allocating and freeing multi-hundred-KiB
    /// buffers on every frame.
    fn recycle_packet(&mut self, _buf: Vec<u8>) {}
    /// Tell the demuxer this stream's packets will not be used, so it need not read them.
    /// Optional: a demuxer that ignores this still works, the engine drops the packets itself.
    fn discard(&mut self, _stream: usize) {}
    /// Reposition so the next packets start at `seconds`. Returns the time actually landed on:
    /// formats with keyframes land on the last keyframe at or before the request, so a decoder
    /// can start cleanly and the caller drops frames until the wanted time.
    fn seek(&mut self, _seconds: f64) -> Result<f64> {
        Err(Error::new(ErrorCode::UnsupportedFormat, format!("{} files cannot seek", self.format_name())))
    }
    /// The streams of the file that were left out because IronAV does not decode them (a codec it lacks,
    /// a kind of stream it does not play), each as a short description. Empty for most formats.
    fn unsupported_streams(&self) -> Vec<String> {
        Vec::new()
    }
    /// The file's chapters, in order, when the format has them (Matroska). Their titles come from the file.
    fn chapters(&self) -> Vec<Chapter> {
        Vec::new()
    }
    /// The files attached to the container (Matroska): names and types, not the data.
    fn attachments(&self) -> Vec<Attachment> {
        Vec::new()
    }
    /// The colour description the container records for a video stream (Matroska `Colour`, MP4
    /// `colr`), or `None`. A fallback for streams whose bitstream does not say (VP9 cannot signal PQ).
    fn color_info(&self, _stream: usize) -> Option<ColorInfo> {
        None
    }
    /// The HDR mastering metadata the container records for a video stream, or `None`.
    fn hdr_metadata(&self, _stream: usize) -> Option<HdrMetadata> {
        None
    }
    /// How far to turn a video stream's pictures clockwise to show them upright, as the container records it:
    /// 0, 90, 180 or 270 degrees. Phones store what they film as the sensor saw it, with this beside it.
    fn rotation(&self, _stream: usize) -> u16 {
        0
    }
}

pub trait Muxer: Send {
    fn write_header(&mut self, streams: &[StreamInfo]) -> Result<()>;
    fn write_packet(&mut self, packet: &Packet) -> Result<()>;
    /// Whether this muxer can write decoded raw video planes directly via [`Self::write_raw_video`],
    /// bypassing intermediate packet concatenation and allocation.
    fn supports_raw_video(&self) -> bool {
        false
    }
    /// Write a decoded raw video frame's planes directly without packing them into a contiguous `Packet`.
    fn write_raw_video(&mut self, _frame: &VideoFrame) -> Result<()> {
        Err(Error::new(ErrorCode::Internal, "muxer does not support direct raw video writes"))
    }
    /// [`Self::write_raw_video`] for planes the caller only borrows, such as those of a
    /// [`SharedVideoFrame`]. A muxer that [supports raw video](Self::supports_raw_video) takes both.
    fn write_raw_planes(&mut self, _planes: &[&[u8]]) -> Result<()> {
        Err(Error::new(ErrorCode::Internal, "muxer does not support direct raw video writes"))
    }
    fn finish(&mut self) -> Result<()>;
}

/// Selects the first picture at or after each sample time in a display-ordered stream.
#[derive(Clone, Copy)]
pub struct VideoSampling {
    time_base: f64,
    start: f64,
    end: f64,
    fps: f64,
    next: f64,
}

impl VideoSampling {
    const TIME_TOLERANCE: f64 = 1e-9;

    pub fn new(time_base: Rational, start: f64, end: f64, fps: f64) -> Self {
        Self { time_base: time_base.as_f64(), start, end, fps, next: start }
    }

    pub fn seconds(&self, pts: i64) -> f64 {
        pts as f64 * self.time_base
    }

    /// Whether no further picture before the range's end can pass the sample schedule.
    pub fn exhausted(&self) -> bool {
        self.next > self.end + Self::TIME_TOLERANCE
    }

    /// Pictures at and beyond the end are kept so the caller can stop reading at the boundary.
    pub fn keep(&mut self, pts: i64) -> bool {
        let at = self.seconds(pts);
        if at >= self.end {
            return true;
        }
        if at < self.start || at + Self::TIME_TOLERANCE < self.next {
            return false;
        }
        let tick = ((at - self.start) * self.fps + 1e-9).floor();
        self.next = self.start + (tick + 1.0) / self.fps;
        true
    }
}

/// Allows a video decoder to return RGB24 for unscaled pictures. The callback returns
/// the limited-range SDR Q16 matrix coefficients (Y, RV, GU, GV, BU), or `None` when
/// the caller needs the original planes for colour conversion.
#[derive(Clone, Copy)]
pub struct VideoRgbOutput {
    pub max_side: u32,
    pub container_color: Option<ColorInfo>,
    pub coefficients: fn(u32, Option<ColorInfo>) -> Option<[i32; 5]>,
}

pub trait Decoder: Send {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>>;
    fn flush(&mut self) -> Result<Vec<Frame>> {
        Ok(Vec::new())
    }
    /// Forget the pictures and references held so far, as before a seek, so the next packet (a
    /// keyframe) starts cleanly, while keeping what was set up at open (parameter sets, driver
    /// state). Returns false if the decoder cannot do that, and the caller must build a new one.
    fn reset(&mut self) -> bool {
        false
    }

    /// Allow a decoder to skip moving unused pictures into host memory for this decode run.
    /// The caller applies the same schedule to output from backends that ignore this hint.
    fn set_video_sampling(&mut self, _sampling: Option<VideoSampling>) {}

    /// Enable RGB24 output where the decoder can produce exactly the requested colours.
    /// Callers must also handle the original format from this or other decoders.
    fn set_video_rgb_output(&mut self, _output: VideoRgbOutput) {}

    /// [`Decoder::decode`] for frames whose samples may be shared with the decoder
    /// ([`SharedVideoFrame`]): a decoder that keeps a picture as a reference can then return it without
    /// copying it. A frame's planes go back to the decoder when the last frame sharing them is
    /// dropped (see also [`PlaneRecycler`](crate::PlaneRecycler)), so these frames need no [`Decoder::recycle`]. A decoder that does not share returns its
    /// frames as `decode` does: owned, and freed when dropped. To reuse their planes, take them out
    /// with [`SharedVideoFrame::try_into_video_frame`](crate::SharedVideoFrame::try_into_video_frame)
    /// and give them to [`Decoder::recycle`].
    fn decode_shared(&mut self, packet: &Packet) -> Result<Vec<SharedFrame>> {
        Ok(self.decode(packet)?.into_iter().map(SharedFrame::from).collect())
    }

    /// [`Decoder::flush`] for frames whose samples may be shared, as [`Decoder::decode_shared`].
    fn flush_shared(&mut self) -> Result<Vec<SharedFrame>> {
        Ok(self.flush()?.into_iter().map(SharedFrame::from).collect())
    }

    /// Hands back a frame this decoder returned once the caller is done with it, so that a later
    /// frame can be written into its buffers instead of freshly allocated memory. Optional: a
    /// decoder that does not reuse buffers drops the frame.
    fn recycle(&mut self, _frame: Frame) {}

    /// The field order of each frame the last `decode` or `flush` call returned, in the same order.
    /// A decoder that does not track interlacing returns an empty list (every frame is then `Unknown`).
    fn field_orders(&self) -> Vec<FieldOrder> {
        Vec::new()
    }

    /// The colour description the stream signals for its pictures (from the sequence header or
    /// parameter set in use), or `None` if the decoder does not read it or the stream says nothing.
    /// Valid after the first `decode` that returned a frame.
    fn color_info(&self) -> Option<ColorInfo> {
        None
    }

    /// The HDR mastering metadata the stream carries (SEI messages or metadata OBUs), or `None`.
    /// Valid after the first `decode` that returned a frame.
    fn hdr_metadata(&self) -> Option<HdrMetadata> {
        None
    }
}

pub trait Encoder: Send {
    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>>;
    fn flush(&mut self) -> Result<Vec<Packet>> {
        Ok(Vec::new())
    }
}

pub trait Filter: Send {
    /// Stream parameters produced when fed a stream with `input` parameters.
    fn output_params(&self, input: &StreamParams) -> StreamParams {
        input.clone()
    }
    fn process(&mut self, frame: Frame) -> Result<Vec<Frame>>;
    /// [`Filter::process`] with the field order the decoder reported for `frame`. Filters that do not
    /// care about interlacing keep this default.
    fn process_interlaced(&mut self, frame: Frame, _order: FieldOrder) -> Result<Vec<Frame>> {
        self.process(frame)
    }
    /// Whether the frames this filter returns have the field order of the one it took (a filter that
    /// touches each pixel alone, or flips along the lines, does; one that resizes vertically does not).
    fn keeps_field_order(&self) -> bool {
        false
    }
    /// The factor by which this filter multiplies the timestamps of the frames it returns (a filter that
    /// doubles the frame rate stamps its frames in half units, so that the new ones fall exactly between
    /// the old). The stream's time base is divided by it.
    fn time_scale(&self) -> i64 {
        1
    }
    /// Frames still held back when the stream ends (a filter with look-ahead).
    fn flush(&mut self) -> Result<Vec<Frame>> {
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn video_sampling_keeps_boundaries_and_skips_duplicate_samples() {
        let mut sample = VideoSampling::new(Rational::new(1, 1000), 0.2, 0.8, 8.0);
        let pts = [199, 201, 201, 324, 325, 551, 574, 575, 790, 801];
        let kept: Vec<_> = pts.into_iter().filter(|&pts| sample.keep(pts)).collect();
        assert_eq!(kept, [201, 325, 551, 575, 790, 801]);
    }

    #[test]
    fn video_sampling_exhaustion_preserves_the_timestamp_tolerance() {
        let mut sample = VideoSampling::new(Rational::new(1, 1000), 0.0, 0.55, 8.0);
        for pts in [0, 125, 250, 375, 500] {
            assert!(!sample.exhausted());
            assert!(sample.keep(pts));
        }
        assert!(sample.exhausted());

        let mut boundary = VideoSampling::new(Rational::new(1, 2_000_000_000), 0.0, 0.125, 8.0);
        assert!(boundary.keep(0));
        assert!(!boundary.exhausted());
        assert!(boundary.keep(249_999_999));
    }
}
