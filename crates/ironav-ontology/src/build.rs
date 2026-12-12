use crate::model::{entity, Kind, Ontology, Predicate, Status};
use ironav_core::{CodecId, MediaType, PixelFormat, SampleFormat};
use ironav_hwaccel::{linked_backends, providers_for, Direction, Platform, BACKENDS};
use serde_json::json;

fn codec_meta(c: CodecId) -> (&'static str, &'static str) {
    use CodecId::*;
    match c {
        PcmU8 => ("PCM unsigned 8-bit", "Uncompressed audio, 8-bit unsigned samples."),
        PcmS16Le => ("PCM signed 16-bit LE", "Uncompressed audio, 16-bit signed little-endian samples (CD quality)."),
        PcmS24Le => ("PCM signed 24-bit LE", "Uncompressed audio, 24-bit signed little-endian samples (studio / hi-res)."),
        PcmS32Le => ("PCM signed 32-bit LE", "Uncompressed audio, 32-bit signed little-endian samples."),
        PcmF32Le => ("PCM float 32-bit LE", "Uncompressed audio, 32-bit IEEE float samples."),
        PcmF64Le => ("PCM float 64-bit LE", "Uncompressed audio, 64-bit IEEE float samples."),
        Aac => ("AAC", "Lossy audio codec (MPEG-4 Part 3); default for MP4 and streaming. Decoded as AAC-LC, HE-AAC v1 (SBR) and HE-AAC v2 (SBR with parametric stereo); encoded as AAC-LC."),
        Mp3 => ("MP3", "Lossy audio codec (MPEG-1/2 Layer III); universal compatibility."),
        Mp2 => ("MP2", "Lossy audio codec (MPEG-1/2 Layer II), used in broadcast (DVB, DAB); decoded and encoded."),
        Ac3 => ("AC-3", "Lossy audio codec (ATSC A/52, Dolby Digital) used in DVD, broadcast and Blu-ray; decoded, not encoded."),
        Eac3 => ("E-AC-3", "Lossy audio codec (ATSC A/52 annex E, Dolby Digital Plus) of streaming services, broadcast and Blu-ray; decoded (the independent substream, up to 5.1 channels, with spectral extension and the adaptive hybrid transform), not encoded."),
        Dts => ("DTS", "Lossy audio codec (ETSI TS 102 114, DTS Coherent Acoustics, DCA) of DVD, Blu-ray and broadcast; the core substream is decoded (up to 5.1 channels; the DTS-HD extensions XCH, X96, XXCH, XBR, XLL and LBR are skipped, so DTS-HD streams give their core), not encoded."),
        TrueHd => ("TrueHD", "Lossless audio codec (Dolby TrueHD, built on MLP) of Blu-ray and streaming; decoded bit-exactly to up to 8 channels (the 2-, 6- and 8-channel presentations; the Dolby Atmos object substream is skipped, so Atmos streams give their 7.1 bed), not encoded."),
        Mlp => ("MLP", "Lossless audio codec (Meridian Lossless Packing) of DVD-Audio and the base of TrueHD; decoded bit-exactly (up to 6 channels, 16, 20 or 24 bits), not encoded."),
        WmaV1 => ("WMA 1", "Lossy audio codec (Windows Media Audio version 1, ASF format tag 0x160) of early .wma files; decoded (mono and stereo, the LSP and Vorbis-style exponent coding, noise substitution, block switching and the bit reservoir), not encoded."),
        WmaV2 => ("WMA 2", "Lossy audio codec (Windows Media Audio version 2, ASF format tag 0x161), the common .wma and ASF audio; decoded (mono and stereo, run-level coefficients, noise substitution, block switching, mid/side stereo and the bit reservoir), not encoded. WMA Pro, WMA Lossless and WMA Voice are different codecs and are not decoded."),
        WavPack => ("WavPack", "Lossless audio codec (WavPack 4 and 5) with an optional lossy hybrid mode; decoded bit-exactly (8, 16, 24 and 32-bit integer and 32-bit float, mono to many channels, joint stereo, shifted data), and for hybrid files the lossy part without a correction file; DSD is not decoded; not encoded."),
        Ape => ("Monkey's Audio", "Lossless audio codec (APE, Monkey's Audio, .ape); decoded bit-exactly as FFmpeg does (versions 3.80 to 3.99, 8, 16 and 24-bit, mono and stereo, every compression level); not encoded."),
        Tta => ("TTA", "Lossless audio codec (The True Audio, .tta and Matroska A_TTA1); decoded bit-exactly (8, 16 and 24-bit, mono to 16 channels); password-protected streams and 32-bit samples are refused; not encoded."),
        PcmAlaw => ("G.711 A-law", "Companded 8-bit telephone audio (ITU-T G.711 A-law, WAV tag 6), 8 kHz mono in telephony; decoded to 16-bit samples; not encoded."),
        PcmMulaw => ("G.711 mu-law", "Companded 8-bit telephone audio (ITU-T G.711 mu-law, WAV tag 7), 8 kHz mono in telephony; decoded to 16-bit samples; not encoded."),
        AdpcmImaWav => ("IMA ADPCM (WAV)", "Lossy 4:1 audio (IMA/DVI ADPCM, WAV and AVI format tag 0x11, with 2 to 5 bits a sample); decoded in blocks as FFmpeg does; not encoded."),
        AdpcmMs => ("Microsoft ADPCM", "Lossy 4:1 audio (Microsoft ADPCM, WAV and AVI format tag 2) with the coefficient table of the format header; decoded in blocks, mono to 6 channels; not encoded."),
        AdpcmImaQt => ("IMA ADPCM (QuickTime)", "Lossy 4:1 audio (IMA ADPCM in QuickTime blocks of 64 samples, `ima4`, in CAF and AIFF-C); decoded; not encoded."),
        AdpcmSwf => ("Flash ADPCM", "Lossy audio of Flash (SWF ADPCM, FLV sound format 1) with 2 to 5 bits a sample; decoded; not encoded."),
        AdpcmYamaha => ("Yamaha ADPCM", "Lossy 4-bit audio (Yamaha AICA-style ADPCM, WAV and AVI format tag 0x20); decoded; not encoded."),
        Opus => ("Opus","Lossy low-latency audio codec (RFC 6716); best quality per bit for speech and music."),
        Vorbis => ("Vorbis", "Lossy audio codec used in Ogg and WebM."),
        Flac => ("FLAC", "Lossless audio compression."),
        Alac => ("ALAC", "Apple Lossless audio compression."),
        RawVideo => ("Raw video", "Uncompressed planar or packed video frames."),
        H264 => ("H.264 / AVC", "Lossy video codec (ITU-T H.264); the most widely supported and hardware-accelerated."),
        Hevc => ("H.265 / HEVC", "Lossy video codec; the successor to H.264, with smaller files at equal quality."),
        Av1 => ("AV1", "Royalty-free lossy video codec from AOMedia; best compression, growing hardware support."),
        Vp8 => ("VP8", "Lossy video codec used in early WebM."),
        Theora => ("Theora", "Lossy video codec of Xiph.Org (VP3 family) in Ogg and Matroska; decoded (version 3.2 and later: 4:2:0, 4:2:2 and 4:4:4, the picture region, golden and previous frames, the loop filter, bit-exact to FFmpeg), not encoded."),
        Vp9 => ("VP9", "Royalty-free lossy video codec from Google; WebM and YouTube."),
        Mpeg4 => ("MPEG-4 Part 2", "Legacy lossy video codec (DivX/Xvid family)."),
        H263 => ("H.263", "Legacy lossy video codec (ITU-T H.263, also H.263+ and H.263++ pictures) of videoconferencing, 3GP phones and early Flash; decoded (I and P pictures, the standard and custom picture sizes, unrestricted and long motion vectors, advanced prediction with four vectors per macroblock and overlapped blocks, advanced intra coding, the deblocking filter, alternative inter VLC, modified quantisation and slice structure; bit-exact to FFmpeg), not encoded. PB and B pictures, SAC, reference picture selection and resampling are refused."),
        MsMpeg4V1 => ("MS-MPEG4 version 1", "Microsoft's first MPEG-4 variant (FourCC MPG4) in early ASF files; recognised, not decoded (nothing to test against)."),
        MsMpeg4V2 => ("MS-MPEG4 version 2", "Microsoft MPEG-4 version 2 (FourCC MP42, DIV2) of early ASF and AVI files; decoded (I and P pictures, bit-exact to FFmpeg), not encoded."),
        MsMpeg4V3 => ("MS-MPEG4 version 3 (DivX ;-) 3)", "Microsoft MPEG-4 version 3 (FourCC MP43, DIV3, DIV4, DIV5, DIV6, AP41, COL1, 3IVD, MPG3) of AVI and ASF files, the \"DivX ;-) 3\" of 1999; decoded (I and P pictures, bit-exact to FFmpeg), not encoded."),
        Wmv1 => ("Windows Media Video 7", "Windows Media Video 7 (FourCC WMV1) of ASF and AVI files; decoded (I and P pictures, bit-exact to FFmpeg), not encoded."),
        Vc1 => ("VC-1 Advanced profile", "VC-1 (SMPTE 421M) Advanced profile: progressive, interlaced frame (FCM FRAME) and field-coded (FCM FIELD) I, P and B pictures, decoded bit-exactly as FFmpeg does, read from raw .vc1 elementary streams, ASF and WMV (WVC1, WMVA), AVI, Matroska and MP4 (vc-1 with dvc1); not encoded."),
        Wmv3 => ("Windows Media Video 9", "Windows Media Video 9 (FourCC WMV3, VC-1 Simple and Main profiles) in RCV, ASF/WMV, AVI and Matroska files: progressive I, P and B pictures, decoded bit-exactly as FFmpeg does; not encoded."),
        Wmv2 => ("Windows Media Video 8", "Windows Media Video 8 (FourCC WMV2) of ASF and AVI files; decoded (I and P pictures with mspel motion and adaptive block transforms, bit-exact to FFmpeg), not encoded. The intra-only J picture type (IntraX8) is refused."),
        Flv1 => ("Sorenson Spark (FLV1)", "Lossy video codec of Flash Video (Sorenson H.263 variant, FLV codec id 2 and AVI FLV1); decoded (I, P and disposable P pictures, bit-exact to FFmpeg), not encoded."),
        Mpeg2Video => ("MPEG-2 video", "Lossy video codec (ITU-T H.262 / ISO 13818-2) of broadcast, DVD and DVB; decoded (progressive and interlaced, 4:2:0 and 4:2:2) and encoded in software (progressive, 4:2:0)."),
        Mpeg1Video => ("MPEG-1 video", "Legacy lossy video codec (ISO 11172-2) of Video CD; decoded."),
        ProRes => ("Apple ProRes", "Intra-frame mezzanine codec for editing."),
        Dnxhd => ("Avid DNxHD / DNxHR", "Intra-frame mezzanine codec of Avid (SMPTE VC-3); decoded (DNxHD at 8 and 10 bits, progressive and interlaced; DNxHR LB, SQ, HQ, HQX and 444 with the colour transform; bit-exact to FFmpeg), not encoded."),
        DvVideo => ("DV (DV25, DV50, DVCPRO HD)", "Consumer and professional intra-frame video (IEC 61834, SMPTE 314M, 370M); decoded (DV25 at 4:1:1 and 4:2:0, DV50 at 4:2:2, DVCPRO HD at 1080i and 720p; bit-exact to FFmpeg), not encoded."),
        Ffv1 => ("FFV1", "Lossless intra video codec of FFmpeg, an archival standard (RFC 9043); decoded (versions 0, 1 and 3; the range coder, with custom state tables, and the Golomb-Rice coder; YUV 4:2:0, 4:2:2, 4:4:0 and 4:4:4 at 8, 10 and 12 bits, grey and 8-bit RGB, alpha dropped; slices on several threads, with their CRCs; bit-exact to FFmpeg), not encoded."),
        HuffYuv => ("HuffYUV", "Lossless intra video codec (Huffman coded left, plane or median prediction); decoded (YUV 4:2:2 and 4:2:0, RGB; bit-exact to FFmpeg), not encoded."),
        FfvHuff => ("FFVHuff", "FFmpeg's variant of HuffYUV (per-frame tables, planar formats up to 12 bits); decoded (bit-exact to FFmpeg), not encoded."),
        UtVideo => ("Ut Video", "Lossless intra video codec (Huffman coded left, gradient or median prediction, in slices); decoded (ULY0, ULY2, ULY4, ULH0, ULH2, ULH4, ULRG and ULRA; bit-exact to FFmpeg), not encoded."),
        Mjpeg => ("Motion JPEG", "Video as a sequence of independent JPEG images."),
        SubRip => ("SubRip", "Timed text subtitles (.srt, and Matroska S_TEXT/UTF8); read as a subtitle stream of cues, not decoded to pictures."),
        Ass => ("ASS / SSA", "Advanced SubStation Alpha subtitles (.ass, .ssa, and Matroska S_TEXT/ASS): timed events with styling override tags; read as a subtitle stream of cues."),
        WebVtt => ("WebVTT", "Web Video Text Tracks subtitles (.vtt, and Matroska S_TEXT/WEBVTT); read as a subtitle stream of cues."),
        HdmvPgs => ("Blu-ray PGS subtitles", "Presentation Graphic Stream bitmap subtitles of Blu-ray discs (.sup, and Matroska S_HDMV/PGS); read as a subtitle stream of display sets and decoded to bitmaps for display; no text is recovered (no OCR)."),
        MovText => ("MP4 timed text (mov_text)", "3GPP timed text subtitles (the tx3g sample entry of MP4 and MOV, and QuickTime text): a 16-bit length, UTF-8 text and optional style boxes (bold, italic, underline, colour); read as a subtitle stream of cues, and written to MP4 and MOV from SubRip, WebVTT or ASS text."),
        DvbSub => ("DVB subtitles", "Bitmap subtitles of digital television (MPEG-TS private stream with the subtitling descriptor, Matroska S_DVBSUB): page, region, CLUT and object segments with 2, 4 and 8-bit run-length pixels, decoded to bitmaps for display; no text is recovered (no OCR)."),
        DvdSub => ("DVD VobSub subtitles", "DVD subpicture bitmap subtitles (VobSub; Matroska S_VOBSUB and DVD program streams); read as a subtitle stream of subpicture packets and decoded to bitmaps for display; no text is recovered (no OCR)."),
        // CodecId is non_exhaustive; the test below keeps every codec described
        _ => ("", ""),
    }
}

/// Containers IronAV does not implement yet, with the codecs they hold.
const PLANNED_CONTAINERS: &[(&str, &str, &str, &[CodecId])] = &[
];

/// Build the ontology from the live registries.
pub fn build() -> Ontology {
    let mut o = Ontology::new();
    let platform_now = Platform::current();

    for p in Platform::ALL {
        o.add_entity(
            entity(Kind::Platform, p.name(), p.name(), "An operating system IronAV targets.", Status::Implemented)
                .with_prop("current", p == platform_now),
        );
    }

    for f in SampleFormat::ALL {
        o.add_entity(
            entity(Kind::SampleFormat, f.name(), f.name(), "Audio sample representation.", Status::Implemented)
                .with_prop("bytes", f.bytes() as u64),
        );
    }
    for f in PixelFormat::ALL {
        o.add_entity(
            entity(Kind::PixelFormat, f.name(), f.name(), "Video pixel layout.", Status::Implemented)
                .with_prop("planes", f.planes(16, 16).len() as u64),
        );
    }

    let implemented = ironav_codec::implemented();
    for &c in CodecId::ALL {
        let (label, desc) = codec_meta(c);
        let imp = implemented.iter().find(|i| i.codec == c);
        let media = match c.media_type() {
            MediaType::Audio => "audio",
            MediaType::Video => "video",
            MediaType::Subtitle => "subtitle",
        };
        // A codec with no software implementation is still usable if a hardware provider encodes it.
        let hw_encoders: Vec<&str> = providers_for(c, Direction::Encode).iter().map(|b| b.name()).collect();
        let hw_decoders: Vec<&str> = providers_for(c, Direction::Decode).iter().map(|b| b.name()).collect();
        // a subtitle codec is "implemented" when the container readers give its cues as packets: there is nothing to decode
        let usable = imp.is_some() || !hw_encoders.is_empty() || !hw_decoders.is_empty() || c.media_type() == MediaType::Subtitle;
        o.add_entity(
            entity(Kind::Codec, c.name(), label, desc, if usable { Status::Implemented } else { Status::Planned })
                .with_prop("media", media)
                .with_prop("software_decode", imp.is_some_and(|i| i.decode))
                .with_prop("software_encode", imp.is_some_and(|i| i.encode))
                .with_prop("hardware_encode_providers", json!(hw_encoders))
                .with_prop("hardware_decode_providers", json!(hw_decoders))
                .with_prop("cli_name", c.name()),
        );
        if let Some(sf) = c.sample_format() {
            o.add_relation(&format!("codec/{}", c.name()), Predicate::UsesSampleFormat, &format!("samplefmt/{}", sf.name()), None);
        }
    }

    for f in ironav_formats::FORMATS {
        o.add_entity(
            entity(Kind::Container, f.name, f.name, f.description, Status::Implemented)
                .with_prop("demux", f.demux)
                .with_prop("mux", f.mux)
                .with_prop("extensions", json!(f.extensions)),
        );
        for c in f.codecs {
            o.add_relation(&format!("container/{}", f.name), Predicate::Carries, &format!("codec/{}", c.name()), None);
        }
    }
    // one built since it was listed here keeps its implemented entry
    for (name, label, desc, codecs) in PLANNED_CONTAINERS.iter().filter(|p| !ironav_formats::FORMATS.iter().any(|f| f.name == p.0)) {
        o.add_entity(
            entity(Kind::Container, name, label, desc, Status::Planned).with_prop("demux", false).with_prop("mux", false),
        );
        for c in *codecs {
            o.add_relation(&format!("container/{name}"), Predicate::Carries, &format!("codec/{}", c.name()), None);
        }
    }

    for f in ironav_codec::FILTERS {
        o.add_entity(
            entity(Kind::Filter, f.name, f.name, f.description, Status::Implemented)
                .with_prop("media", if f.media == MediaType::Audio { "audio" } else { "video" })
                .with_prop("params", serde_json::to_value(f.params).unwrap_or_default()),
        );
        for p in f.input_pix_fmts {
            o.add_relation(&format!("filter/{}", f.name), Predicate::AcceptsPixelFormat, &format!("pixfmt/{}", p.name()), None);
        }
        if let Some(p) = f.output_pix_fmt {
            o.add_relation(&format!("filter/{}", f.name), Predicate::ProducesPixelFormat, &format!("pixfmt/{}", p.name()), None);
        }
    }

    let linked = linked_backends();
    for b in BACKENDS {
        let status = if linked.contains(&b.backend) { Status::Implemented } else { Status::Planned };
        o.add_entity(
            entity(Kind::HwBackend, b.name, b.label, &format!("{} hardware acceleration API.", b.vendor), status)
                .with_prop("vendor", b.vendor)
                .with_prop("compute_filters", b.compute)
                .with_prop("linked", linked.contains(&b.backend)),
        );
        for p in b.platforms {
            o.add_relation(&format!("hw/{}", b.name), Predicate::AvailableOn, &format!("platform/{}", p.name()), None);
        }
        for c in b.decode.iter().chain(b.encode) {
            let (dec, enc) = (b.decode.contains(c), b.encode.contains(c));
            // One relation per (backend, codec) even when both directions are supported.
            let note = match (dec, enc) {
                (true, true) => "decode+encode",
                (true, false) => "decode",
                _ => "encode",
            };
            let rel = (format!("hw/{}", b.name), format!("codec/{}", c.name()));
            if o.relations().iter().any(|r| r.predicate == Predicate::Accelerates && r.subject == rel.0 && r.object == rel.1) {
                continue;
            }
            o.add_relation(&rel.0, Predicate::Accelerates, &rel.1, Some(note));
        }
    }
    o
}

#[cfg(test)]
mod codec_meta_tests {
    use super::*;

    #[test]
    fn every_codec_has_a_label_and_a_description() {
        for &c in CodecId::ALL {
            let (label, desc) = codec_meta(c);
            assert!(!label.is_empty() && !desc.is_empty(), "{} has no label or description in codec_meta", c.name());
        }
    }
}
