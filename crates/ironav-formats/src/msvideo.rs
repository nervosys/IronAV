//! The Microsoft video codecs (MS-MPEG4 versions 1 to 3, Windows Media Video 7 and 8) as AVI, Matroska
//! (`V_MS/VFW/FOURCC`) and ASF name them: by the compression FourCC of the `BITMAPINFOHEADER`. WMV2's and
//! WMV3's and VC-1 Advanced's (`WVC1`, `WMVA`) extra header bytes follow the 40-byte header and are the
//! decoder's extradata (the sequence header, and for the Advanced profile the entry point too).

use ironav_core::CodecId;

/// The codec a video FourCC (upper case) names, if it is one of these.
pub(crate) fn codec_for_fourcc(fourcc: &[u8; 4]) -> Option<CodecId> {
    Some(match fourcc {
        b"MPG4" | b"MP41" | b"DIV1" => CodecId::MsMpeg4V1,
        b"MP42" | b"DIV2" => CodecId::MsMpeg4V2,
        b"MP43" | b"DIV3" | b"DIV4" | b"DIV5" | b"DIV6" | b"AP41" | b"COL1" | b"3IVD" | b"MPG3" => CodecId::MsMpeg4V3,
        b"WMV1" => CodecId::Wmv1,
        b"WMV2" => CodecId::Wmv2,
        b"WMV3" | b"wmv3" => CodecId::Wmv3,
        b"WVC1" | b"wvc1" | b"WMVA" | b"wmva" => CodecId::Vc1,
        _ => return None,
    })
}

/// Whether `codec` is one of these.
pub(crate) fn is_msvideo(codec: CodecId) -> bool {
    matches!(codec, CodecId::MsMpeg4V1 | CodecId::MsMpeg4V2 | CodecId::MsMpeg4V3 | CodecId::Wmv1 | CodecId::Wmv2 | CodecId::Wmv3 | CodecId::Vc1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fourccs() {
        assert_eq!(codec_for_fourcc(b"DIV3"), Some(CodecId::MsMpeg4V3));
        assert_eq!(codec_for_fourcc(b"MP42"), Some(CodecId::MsMpeg4V2));
        assert_eq!(codec_for_fourcc(b"WMV2"), Some(CodecId::Wmv2));
        assert_eq!(codec_for_fourcc(b"WMV3"), Some(CodecId::Wmv3));
        assert_eq!(codec_for_fourcc(b"wmv3"), Some(CodecId::Wmv3));
        assert_eq!(codec_for_fourcc(b"WVC1"), Some(CodecId::Vc1));
        assert_eq!(codec_for_fourcc(b"wvc1"), Some(CodecId::Vc1));
        assert_eq!(codec_for_fourcc(b"WMVA"), Some(CodecId::Vc1));
        assert_eq!(codec_for_fourcc(b"wmva"), Some(CodecId::Vc1));
        assert_eq!(codec_for_fourcc(b"XVID"), None);
        assert!(is_msvideo(CodecId::Wmv1) && is_msvideo(CodecId::Wmv3) && is_msvideo(CodecId::Vc1) && !is_msvideo(CodecId::Mpeg4));
    }
}
