//! The lossless video codecs (FFV1, HuffYUV, FFVHuff, Ut Video) and DNxHD and DV (which are no more lossless than
//! the rest of an intra-only codec, but are found and probed alike) in Matroska and AVI: how a track says
//! which codec it holds, what codec data the decoder is given, and the pixel format the stream decodes to.
//!
//! Matroska names FFV1 `V_FFV1`, whose `CodecPrivate` is the version 3 configuration record; every
//! other codec is `V_MS/VFW/FOURCC`, as AVI has them: a `BITMAPINFOHEADER` of 40 bytes whose compression
//! is the FourCC, then the codec's own data. The decoders take that data as it is, except Ut Video's, which
//! also needs the FourCC (see `ironav_codec::utvideo`).

use ironav_core::{CodecId, PixelFormat};

/// The codec a video FourCC (upper case) names, if IronAV decodes it.
pub(crate) fn codec_for_fourcc(fourcc: &[u8; 4]) -> Option<CodecId> {
    Some(match fourcc {
        b"FFV1" => CodecId::Ffv1,
        b"HFYU" => CodecId::HuffYuv,
        b"FFVH" => CodecId::FfvHuff,
        b"AVDN" | b"AVDH" => CodecId::Dnxhd,
        b"DVSD" | b"DV25" | b"DV50" | b"DVHD" | b"IAVS" => CodecId::DvVideo,
        f if ironav_codec::utvideo::is_supported_fourcc(*f) => CodecId::UtVideo,
        _ => return None,
    })
}

/// Codecs whose every frame stands alone, whatever the container's flags say.
pub(crate) fn is_intra(codec: CodecId) -> bool {
    matches!(codec, CodecId::HuffYuv | CodecId::FfvHuff | CodecId::UtVideo | CodecId::Dnxhd | CodecId::DvVideo)
}

/// Whether `codec` is one of these.
pub(crate) fn is_lossless(codec: CodecId) -> bool {
    codec == CodecId::Ffv1 || is_intra(codec)
}

/// The codec and codec data of a track whose bitmap header, then its data, is `private`.
pub(crate) fn from_bitmap_header(private: &[u8]) -> Option<(CodecId, Vec<u8>)> {
    if private.len() < 40 {
        return None;
    }
    let fourcc: [u8; 4] = private[16..20].try_into().ok()?;
    let up = fourcc.map(|b| b.to_ascii_uppercase());
    let codec = codec_for_fourcc(&up)?;
    Some((codec, codec_data(codec, up, &private[40..])))
}

/// The codec data the decoder is given: the container's, with Ut Video's FourCC in front.
pub(crate) fn codec_data(codec: CodecId, fourcc: [u8; 4], after: &[u8]) -> Vec<u8> {
    if codec == CodecId::UtVideo {
        ironav_codec::utvideo::extradata(fourcc, after)
    } else {
        after.to_vec()
    }
}

/// The pixel format a stream decodes to, from its codec data and (for FFV1 versions 0 and 1, which keep
/// their parameters in each key frame) its first packet.
pub(crate) fn pix_fmt(codec: CodecId, extradata: &[u8], width: u32, height: u32, first: &[u8]) -> Option<PixelFormat> {
    match codec {
        CodecId::Ffv1 => ironav_codec::ffv1::Ffv1Decoder::probe_format(extradata, first, width, height),
        CodecId::HuffYuv | CodecId::FfvHuff => ironav_codec::huffyuv::HuffYuvDecoder::probe_format(extradata, height),
        CodecId::UtVideo => ironav_codec::utvideo::pixel_format(extradata.get(..4)?.try_into().ok()?),
        CodecId::Dnxhd => ironav_codec::dnxhd::probe(first).map(|p| p.2),
        CodecId::DvVideo => ironav_codec::dv::probe(first).map(|p| p.2),
        _ => None,
    }
}
