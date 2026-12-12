use crate::{Error, ErrorCode, Rational, Result};
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "kebab-case"))]
pub enum MediaType {
    Audio,
    Video,
    /// Timed text (SubRip, WebVTT, ASS) or bitmaps (Blu-ray PGS, DVD VobSub). Its streams are cues, not samples or pictures.
    Subtitle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "lowercase"))]
pub enum SampleFormat {
    U8,
    S16,
    S24,
    S32,
    F32,
    F64,
}

impl SampleFormat {
    pub const ALL: [SampleFormat; 6] = [Self::U8, Self::S16, Self::S24, Self::S32, Self::F32, Self::F64];
    pub fn name(self) -> &'static str {
        match self {
            Self::U8 => "u8",
            Self::S16 => "s16",
            Self::S24 => "s24",
            Self::S32 => "s32",
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }
    pub fn bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::S16 => 2,
            Self::S24 => 3,
            Self::S32 | Self::F32 => 4,
            Self::F64 => 8,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "lowercase"))]
#[non_exhaustive]
pub enum PixelFormat {
    Gray8,
    Yuv420p,
    /// 4:1:1 (chroma a quarter as wide, full height) with 8-bit samples: FFmpeg's `yuv411p`, the chroma of
    /// DV25 525/60 video.
    Yuv411p,
    Yuv422p,
    Yuv444p,
    Rgb24,
    /// 4:2:0 with 10-bit samples stored as little-endian 16-bit words (value in the low 10 bits).
    #[cfg_attr(feature = "serde", serde(rename = "yuv420p10le"))]
    Yuv420p10,
    /// 4:2:2 with 10-bit samples stored as little-endian 16-bit words.
    #[cfg_attr(feature = "serde", serde(rename = "yuv422p10le"))]
    Yuv422p10,
    /// 4:4:4 with 10-bit samples stored as little-endian 16-bit words.
    #[cfg_attr(feature = "serde", serde(rename = "yuv444p10le"))]
    Yuv444p10,
    /// 4:2:0 with 12-bit samples stored as little-endian 16-bit words (value in the low 12 bits).
    #[cfg_attr(feature = "serde", serde(rename = "yuv420p12le"))]
    Yuv420p12,
    /// 4:2:2 with 12-bit samples stored as little-endian 16-bit words.
    #[cfg_attr(feature = "serde", serde(rename = "yuv422p12le"))]
    Yuv422p12,
    /// 4:4:4 with 12-bit samples stored as little-endian 16-bit words.
    #[cfg_attr(feature = "serde", serde(rename = "yuv444p12le"))]
    Yuv444p12,
    /// 4:4:0 (chroma halved vertically only) with 8-bit samples.
    Yuv440p,
    /// 4:4:0 with 10-bit samples stored as little-endian 16-bit words.
    #[cfg_attr(feature = "serde", serde(rename = "yuv440p10le"))]
    Yuv440p10,
    /// 4:4:0 with 12-bit samples stored as little-endian 16-bit words.
    #[cfg_attr(feature = "serde", serde(rename = "yuv440p12le"))]
    Yuv440p12,
    /// 4:2:0 with 8-bit samples and a full-resolution 8-bit alpha plane (FFmpeg's `yuva420p`).
    Yuva420p,
    /// 4:2:2 with 8-bit samples and an alpha plane.
    Yuva422p,
    /// 4:4:4 with 8-bit samples and an alpha plane.
    Yuva444p,
    /// 4:2:0 with 10-bit samples and a 10-bit alpha plane, little-endian 16-bit words.
    #[cfg_attr(feature = "serde", serde(rename = "yuva420p10le"))]
    Yuva420p10,
    /// 4:2:2 with 10-bit samples and a 10-bit alpha plane.
    #[cfg_attr(feature = "serde", serde(rename = "yuva422p10le"))]
    Yuva422p10,
    /// 4:4:4 with 10-bit samples and a 10-bit alpha plane.
    #[cfg_attr(feature = "serde", serde(rename = "yuva444p10le"))]
    Yuva444p10,
    /// 4:2:2 with 12-bit samples and a 12-bit alpha plane.
    #[cfg_attr(feature = "serde", serde(rename = "yuva422p12le"))]
    Yuva422p12,
    /// 4:4:4 with 12-bit samples and a 12-bit alpha plane.
    #[cfg_attr(feature = "serde", serde(rename = "yuva444p12le"))]
    Yuva444p12,
    /// Packed 8-bit R, G, B, A (FFmpeg's `rgba`); the alpha is straight, not premultiplied.
    Rgba,
}

impl PixelFormat {
    pub const ALL: [PixelFormat; 24] = [
        Self::Gray8,
        Self::Yuv420p,
        Self::Yuv411p,
        Self::Yuv422p,
        Self::Yuv444p,
        Self::Rgb24,
        Self::Yuv420p10,
        Self::Yuv422p10,
        Self::Yuv444p10,
        Self::Yuv420p12,
        Self::Yuv422p12,
        Self::Yuv444p12,
        Self::Yuv440p,
        Self::Yuv440p10,
        Self::Yuv440p12,
        Self::Yuva420p,
        Self::Yuva422p,
        Self::Yuva444p,
        Self::Yuva420p10,
        Self::Yuva422p10,
        Self::Yuva444p10,
        Self::Yuva422p12,
        Self::Yuva444p12,
        Self::Rgba,
    ];
    pub fn name(self) -> &'static str {
        match self {
            Self::Gray8 => "gray8",
            Self::Yuv420p => "yuv420p",
            Self::Yuv411p => "yuv411p",
            Self::Yuv422p => "yuv422p",
            Self::Yuv444p => "yuv444p",
            Self::Rgb24 => "rgb24",
            Self::Yuv420p10 => "yuv420p10le",
            Self::Yuv422p10 => "yuv422p10le",
            Self::Yuv444p10 => "yuv444p10le",
            Self::Yuv420p12 => "yuv420p12le",
            Self::Yuv422p12 => "yuv422p12le",
            Self::Yuv444p12 => "yuv444p12le",
            Self::Yuv440p => "yuv440p",
            Self::Yuv440p10 => "yuv440p10le",
            Self::Yuv440p12 => "yuv440p12le",
            Self::Yuva420p => "yuva420p",
            Self::Yuva422p => "yuva422p",
            Self::Yuva444p => "yuva444p",
            Self::Yuva420p10 => "yuva420p10le",
            Self::Yuva422p10 => "yuva422p10le",
            Self::Yuva444p10 => "yuva444p10le",
            Self::Yuva422p12 => "yuva422p12le",
            Self::Yuva444p12 => "yuva444p12le",
            Self::Rgba => "rgba",
        }
    }
    /// True if the format carries an alpha channel (the last plane of the `Yuva...` formats, or the
    /// fourth byte of `Rgba`).
    pub fn has_alpha(self) -> bool {
        matches!(self, Self::Yuva420p | Self::Yuva422p | Self::Yuva444p | Self::Yuva420p10 | Self::Yuva422p10 | Self::Yuva444p10 | Self::Yuva422p12 | Self::Yuva444p12 | Self::Rgba)
    }
    /// The same picture without its alpha: `Yuva420p` is `Yuv420p`, `Rgba` is `Rgb24`; formats
    /// without alpha are returned unchanged.
    pub fn without_alpha(self) -> PixelFormat {
        match self {
            Self::Yuva420p => Self::Yuv420p,
            Self::Yuva422p => Self::Yuv422p,
            Self::Yuva444p => Self::Yuv444p,
            Self::Yuva420p10 => Self::Yuv420p10,
            Self::Yuva422p10 => Self::Yuv422p10,
            Self::Yuva444p10 => Self::Yuv444p10,
            Self::Yuva422p12 => Self::Yuv422p12,
            Self::Yuva444p12 => Self::Yuv444p12,
            Self::Rgba => Self::Rgb24,
            other => other,
        }
    }
    /// The same picture with an alpha channel, if there is such a format (`Yuv420p12` and
    /// `Yuv440p` at any depth have none).
    pub fn with_alpha(self) -> Option<PixelFormat> {
        Some(match self {
            Self::Yuv420p => Self::Yuva420p,
            Self::Yuv422p => Self::Yuva422p,
            Self::Yuv444p => Self::Yuva444p,
            Self::Yuv420p10 => Self::Yuva420p10,
            Self::Yuv422p10 => Self::Yuva422p10,
            Self::Yuv444p10 => Self::Yuva444p10,
            Self::Yuv422p12 => Self::Yuva422p12,
            Self::Yuv444p12 => Self::Yuva444p12,
            Self::Rgb24 => Self::Rgba,
            other if other.has_alpha() => other,
            _ => return None,
        })
    }
    /// Bits per sample.
    pub fn bit_depth(self) -> u8 {
        match self {
            Self::Yuv420p10 | Self::Yuv422p10 | Self::Yuv444p10 | Self::Yuv440p10 | Self::Yuva420p10 | Self::Yuva422p10 | Self::Yuva444p10 => 10,
            Self::Yuv420p12 | Self::Yuv422p12 | Self::Yuv444p12 | Self::Yuv440p12 | Self::Yuva422p12 | Self::Yuva444p12 => 12,
            _ => 8,
        }
    }
    /// The format with the same layout at `depth` bits (8, 10 or 12), if there is one; alpha stays.
    pub fn with_depth(self, depth: u8) -> Option<PixelFormat> {
        use PixelFormat::*;
        if self.has_alpha() {
            return if self == Rgba { (depth == 8).then_some(self) } else { self.without_alpha().with_depth(depth)?.with_alpha() };
        }
        let layout = match self {
            Yuv420p | Yuv420p10 | Yuv420p12 => 0,
            Yuv422p | Yuv422p10 | Yuv422p12 => 1,
            Yuv444p | Yuv444p10 | Yuv444p12 => 2,
            Yuv440p | Yuv440p10 | Yuv440p12 => 3,
            _ => return (depth == 8).then_some(self),
        };
        let row = match depth {
            8 => [Yuv420p, Yuv422p, Yuv444p, Yuv440p],
            10 => [Yuv420p10, Yuv422p10, Yuv444p10, Yuv440p10],
            12 => [Yuv420p12, Yuv422p12, Yuv444p12, Yuv440p12],
            _ => return None,
        };
        Some(row[layout])
    }
    /// `(width, height, bytes_per_pixel)` of each plane for a frame of the given size.
    pub fn planes(self, w: usize, h: usize) -> Vec<(usize, usize, usize)> {
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        match self {
            Self::Gray8 => vec![(w, h, 1)],
            Self::Yuv420p => vec![(w, h, 1), (cw, ch, 1), (cw, ch, 1)],
            Self::Yuv411p => vec![(w, h, 1), (w.div_ceil(4), h, 1), (w.div_ceil(4), h, 1)],
            Self::Yuv422p => vec![(w, h, 1), (cw, h, 1), (cw, h, 1)],
            Self::Yuv444p => vec![(w, h, 1); 3],
            Self::Rgb24 => vec![(w, h, 3)],
            Self::Yuv420p10 => vec![(w, h, 2), (cw, ch, 2), (cw, ch, 2)],
            Self::Yuv422p10 => vec![(w, h, 2), (cw, h, 2), (cw, h, 2)],
            Self::Yuv444p10 => vec![(w, h, 2); 3],
            Self::Yuv420p12 => vec![(w, h, 2), (cw, ch, 2), (cw, ch, 2)],
            Self::Yuv422p12 => vec![(w, h, 2), (cw, h, 2), (cw, h, 2)],
            Self::Yuv444p12 => vec![(w, h, 2); 3],
            Self::Yuv440p => vec![(w, h, 1), (w, ch, 1), (w, ch, 1)],
            Self::Yuv440p10 => vec![(w, h, 2), (w, ch, 2), (w, ch, 2)],
            Self::Yuv440p12 => vec![(w, h, 2), (w, ch, 2), (w, ch, 2)],
            Self::Rgba => vec![(w, h, 4)],
            alpha => {
                // the alpha plane is always full size, with the samples of the colour planes
                let mut p = alpha.without_alpha().planes(w, h);
                p.push((w, h, p[0].2));
                p
            }
        }
    }
    pub fn frame_bytes(self, w: usize, h: usize) -> usize {
        self.planes(w, h).iter().map(|&(pw, ph, bpp)| pw * ph * bpp).sum()
    }
}

macro_rules! codecs {
    ($( $variant:ident => $name:literal, $media:ident; )*) => {
        /// Every codec the ontology knows about. Whether it can actually be decoded or
        /// encoded is reported by `ironav-codec`, not implied by membership here.
        /// Codecs are added in minor releases, so a `match` outside this crate needs a `_` arm.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
        #[non_exhaustive]
        pub enum CodecId { $($variant),* }
        impl CodecId {
            pub const ALL: &'static [CodecId] = &[$(CodecId::$variant),*];
            pub fn name(self) -> &'static str { match self { $(CodecId::$variant => $name),* } }
            pub fn media_type(self) -> MediaType { match self { $(CodecId::$variant => MediaType::$media),* } }
        }
    };
}

codecs! {
    PcmU8 => "pcm_u8", Audio;
    PcmS16Le => "pcm_s16le", Audio;
    PcmS24Le => "pcm_s24le", Audio;
    PcmS32Le => "pcm_s32le", Audio;
    PcmF32Le => "pcm_f32le", Audio;
    PcmF64Le => "pcm_f64le", Audio;
    Aac => "aac", Audio;
    Mp3 => "mp3", Audio;
    Mp2 => "mp2", Audio;
    Ac3 => "ac3", Audio;
    Eac3 => "eac3", Audio;
    Dts => "dts", Audio;
    TrueHd => "truehd", Audio;
    Mlp => "mlp", Audio;
    WmaV1 => "wmav1", Audio;
    WmaV2 => "wmav2", Audio;
    WavPack => "wavpack", Audio;
    Opus => "opus", Audio;
    Vorbis => "vorbis", Audio;
    Flac => "flac", Audio;
    Alac => "alac", Audio;
    PcmAlaw => "pcm_alaw", Audio;
    PcmMulaw => "pcm_mulaw", Audio;
    AdpcmImaWav => "adpcm_ima_wav", Audio;
    AdpcmMs => "adpcm_ms", Audio;
    AdpcmImaQt => "adpcm_ima_qt", Audio;
    AdpcmSwf => "adpcm_swf", Audio;
    AdpcmYamaha => "adpcm_yamaha", Audio;
    Tta => "tta", Audio;
    Ape => "ape", Audio;
    RawVideo => "rawvideo", Video;
    H264 => "h264", Video;
    Hevc => "hevc", Video;
    Av1 => "av1", Video;
    Vp8 => "vp8", Video;
    Theora => "theora", Video;
    Vp9 => "vp9", Video;
    Mpeg4 => "mpeg4", Video;
    H263 => "h263", Video;
    Flv1 => "flv1", Video;
    MsMpeg4V1 => "msmpeg4v1", Video;
    MsMpeg4V2 => "msmpeg4v2", Video;
    MsMpeg4V3 => "msmpeg4v3", Video;
    Wmv1 => "wmv1", Video;
    Wmv2 => "wmv2", Video;
    Wmv3 => "wmv3", Video;
    Vc1 => "vc1", Video;
    Mpeg2Video => "mpeg2video", Video;
    Mpeg1Video => "mpeg1video", Video;
    ProRes => "prores", Video;
    Dnxhd => "dnxhd", Video;
    DvVideo => "dvvideo", Video;
    Mjpeg => "mjpeg", Video;
    Ffv1 => "ffv1", Video;
    HuffYuv => "huffyuv", Video;
    FfvHuff => "ffvhuff", Video;
    UtVideo => "utvideo", Video;
    SubRip => "subrip", Subtitle;
    Ass => "ass", Subtitle;
    WebVtt => "webvtt", Subtitle;
    HdmvPgs => "hdmv_pgs_subtitle", Subtitle;
    DvdSub => "dvd_subtitle", Subtitle;
    MovText => "mov_text", Subtitle;
    DvbSub => "dvb_subtitle", Subtitle;
}

impl CodecId {
    pub fn parse(s: &str) -> Result<CodecId> {
        let key = s.to_ascii_lowercase();
        let key = match key.as_str() {
            "h265" => "hevc",
            "avc" => "h264",
            "pcm" => "pcm_s16le",
            k => k,
        };
        Self::ALL.iter().copied().find(|c| c.name() == key).ok_or_else(|| {
            Error::new(ErrorCode::UnsupportedCodec, format!("unknown codec '{s}'"))
                .hint("query the ontology with `ironav ontology search <text> --kind codec`")
                .alternatives(Self::ALL.iter().map(|c| c.name()))
        })
    }
    /// For PCM codecs, the sample format they carry.
    pub fn sample_format(self) -> Option<SampleFormat> {
        Some(match self {
            Self::PcmU8 => SampleFormat::U8,
            Self::PcmS16Le => SampleFormat::S16,
            Self::PcmS24Le => SampleFormat::S24,
            Self::PcmS32Le => SampleFormat::S32,
            Self::PcmF32Le => SampleFormat::F32,
            Self::PcmF64Le => SampleFormat::F64,
            _ => return None,
        })
    }
    pub fn pcm_for(fmt: SampleFormat) -> CodecId {
        match fmt {
            SampleFormat::U8 => Self::PcmU8,
            SampleFormat::S16 => Self::PcmS16Le,
            SampleFormat::S24 => Self::PcmS24Le,
            SampleFormat::S32 => Self::PcmS32Le,
            SampleFormat::F32 => Self::PcmF32Le,
            SampleFormat::F64 => Self::PcmF64Le,
        }
    }
}

#[cfg(feature = "serde")]
impl Serialize for CodecId {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        s.serialize_str(self.name())
    }
}
#[cfg(feature = "serde")]
impl<'de> Deserialize<'de> for CodecId {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> std::result::Result<Self, D::Error> {
        let s = String::deserialize(d)?;
        CodecId::parse(&s).map_err(|e| serde::de::Error::custom(e.message))
    }
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
#[cfg_attr(feature = "serde", serde(tag = "type", rename_all = "kebab-case"))]
pub enum StreamParams {
    Audio { sample_rate: u32, channels: u16 },
    Video { width: u32, height: u32, pix_fmt: PixelFormat, frame_rate: Rational },
    /// A stream of timed text cues: each packet's `data` is a cue's text, its `pts` and `duration` the time it shows.
    Subtitle,
}

impl StreamParams {
    pub fn media_type(&self) -> MediaType {
        match self {
            Self::Audio { .. } => MediaType::Audio,
            Self::Video { .. } => MediaType::Video,
            Self::Subtitle => MediaType::Subtitle,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct StreamInfo {
    pub index: usize,
    pub codec: CodecId,
    pub time_base: Rational,
    /// Duration in `time_base` units, when known.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub duration: Option<i64>,
    /// Bits per sample of the coded audio, when meaningful (PCM, FLAC).
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub bits: Option<u8>,
    /// Codec configuration a container needs to describe the stream when it is copied (for AAC, the
    /// AudioSpecificConfig). Empty when the codec has none.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub extradata: Vec<u8>,
    /// Time (in `time_base` units) at the start of the stream that a container's edit list skips, such
    /// as encoder delay or the lead-in before the first shown frame. Copying the stream keeps it so
    /// audio and video stay in sync.
    #[cfg_attr(feature = "serde", serde(skip))]
    pub lead_in: i64,
    #[cfg_attr(feature = "serde", serde(flatten))]
    pub params: StreamParams,
}

impl StreamInfo {
    pub fn duration_secs(&self) -> Option<f64> {
        self.duration.map(|d| d as f64 * self.time_base.as_f64())
    }
}

/// A chapter of a container: a named span of the timeline. Chapters nest (`depth` counts the levels above it).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct Chapter {
    /// Seconds.
    pub start: f64,
    /// Seconds, when the file gives an end.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub end: Option<f64>,
    pub title: String,
    /// The language of the title (a three-letter or IETF code), when the file says.
    #[cfg_attr(feature = "serde", serde(skip_serializing_if = "Option::is_none"))]
    pub language: Option<String>,
    pub depth: u32,
}

/// A file attached to a container (a font for the subtitles, cover art): its name and type, not its data.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(Serialize))]
pub struct Attachment {
    pub name: String,
    pub mime_type: String,
    /// Bytes of data, when the file says.
    pub size: u64,
}

/// A compressed (or raw-bitstream) chunk. Moved, never cloned, between pipeline stages.
#[derive(Debug, Clone)]
pub struct Packet {
    pub stream: usize,
    pub pts: i64,
    pub duration: i64,
    pub data: Vec<u8>,
}

/// Interleaved audio, normalised to f64 in [-1, 1] so every PCM conversion is lossless
/// up to the destination's precision.
#[derive(Debug, Clone)]
pub struct AudioFrame {
    pub sample_rate: u32,
    pub channels: u16,
    pub pts: i64,
    pub samples: Vec<f64>,
}

impl AudioFrame {
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1) as usize
    }
}

/// How the two fields of a decoded picture are laid out in time, as the decoder reports it.
///
/// It travels beside the frame (see `Decoder::field_orders` and `Filter::process_interlaced`) so that
/// `VideoFrame` keeps its shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FieldOrder {
    /// The decoder says nothing.
    #[default]
    Unknown,
    /// One moment in time: no deinterlacing needed.
    Progressive,
    /// Interlaced; the top field (even lines) comes first in time.
    TopFirst,
    /// Interlaced; the bottom field (odd lines) comes first in time.
    BottomFirst,
    /// Interlaced, but the stream does not say which field is first.
    Interlaced,
}

/// Colour description of decoded pictures, as ITU-T H.273 code points (the same numbers the H.264,
/// HEVC, AV1 and VP9 bitstreams, Matroska `Colour` and MP4 `colr nclx` use). `2` means unspecified.
///
/// It travels beside the frames (see `Decoder::color_info`) so that `VideoFrame` keeps its shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorInfo {
    /// Colour primaries: 1 BT.709, 5/6 BT.601, 9 BT.2020, 12 Display P3.
    pub primaries: u8,
    /// Transfer characteristics: 1/6/14/15 SDR gamma, 13 sRGB, 16 PQ (SMPTE ST 2084), 18 HLG.
    pub transfer: u8,
    /// Matrix coefficients: 0 identity (RGB), 1 BT.709, 5/6 BT.601, 9 BT.2020 non-constant luminance.
    pub matrix: u8,
    /// Full range (0..=max) instead of limited ("studio") range.
    pub full_range: bool,
}

impl ColorInfo {
    pub const UNSPECIFIED: ColorInfo = ColorInfo { primaries: 2, transfer: 2, matrix: 2, full_range: false };
    pub const TRANSFER_PQ: u8 = 16;
    pub const TRANSFER_HLG: u8 = 18;

    /// PQ or HLG: the pictures need tone mapping to show on an SDR display.
    pub fn is_hdr(&self) -> bool {
        matches!(self.transfer, Self::TRANSFER_PQ | Self::TRANSFER_HLG)
    }
}

/// The mastering display's colour volume (SMPTE ST 2086): where its primaries and white point sit
/// on the CIE 1931 chromaticity diagram and the luminance range it could show.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MasteringDisplay {
    /// Chromaticity (x, y) of the red, green and blue primaries, in that order.
    pub primaries: [(f32, f32); 3],
    /// Chromaticity (x, y) of the white point.
    pub white_point: (f32, f32),
    /// Peak luminance in cd/m² (nits).
    pub max_luminance: f32,
    /// Black level in cd/m².
    pub min_luminance: f32,
}

/// HDR metadata a stream or container carries: the mastering display and the content light level.
/// Each part is optional; a zero light level in the stream means "unknown" and is stored as `None`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct HdrMetadata {
    pub mastering: Option<MasteringDisplay>,
    /// Maximum content light level (MaxCLL): the brightest single pixel of the content, in cd/m².
    pub max_cll: Option<u32>,
    /// Maximum frame-average light level (MaxFALL), in cd/m².
    pub max_fall: Option<u32>,
}

impl HdrMetadata {
    /// Whether nothing is known.
    pub fn is_empty(&self) -> bool {
        self.mastering.is_none() && self.max_cll.is_none() && self.max_fall.is_none()
    }

    /// `self` with each part it lacks taken from `other`.
    pub fn or(self, other: HdrMetadata) -> HdrMetadata {
        HdrMetadata { mastering: self.mastering.or(other.mastering), max_cll: self.max_cll.or(other.max_cll), max_fall: self.max_fall.or(other.max_fall) }
    }
}

impl Default for ColorInfo {
    fn default() -> Self {
        Self::UNSPECIFIED
    }
}

impl FieldOrder {
    /// Whether the picture is known to hold two fields from different moments.
    pub fn is_interlaced(self) -> bool {
        matches!(self, FieldOrder::TopFirst | FieldOrder::BottomFirst | FieldOrder::Interlaced)
    }
}

#[derive(Debug, Clone)]
pub struct VideoFrame {
    pub width: u32,
    pub height: u32,
    pub pix_fmt: PixelFormat,
    pub pts: i64,
    pub planes: Vec<Vec<u8>>,
}

#[derive(Debug, Clone)]
pub enum Frame {
    Audio(AudioFrame),
    Video(VideoFrame),
}
