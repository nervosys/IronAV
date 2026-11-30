#!/usr/bin/env python3
"""Generate the DV decoder tables from FFmpeg's `libavcodec/dvdata.c`, `dvdec.c`, `mathtables.c` and
`dv_profile.c` (LGPL-2.1 or later).

Run with the path of FFmpeg's libavcodec directory; the output has CRLF line ends:

    python tools/gen_dv_tables.py /path/to/ffmpeg/libavcodec > crates/ironav-codec/src/dv/tables.rs
"""

import re
import sys
from pathlib import Path


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def array(text, name):
    """The integers of the initialiser of the C array `name`."""
    m = re.search(r"\b" + re.escape(name) + r"\s*(\[[^\]]*\]\s*)+=\s*\{", text)
    if not m:
        raise SystemExit(f"array {name} not found")
    end = text.index("};", m.end())
    return [int(v) for v in re.findall(r"-?\d+", text[m.end():end])]


def rust_array(name, values, ty, per_line=16):
    lines = [f"pub const {name}: [{ty}; {len(values)}] = ["]
    for i in range(0, len(values), per_line):
        chunk = ", ".join(str(v) for v in values[i:i + per_line])
        lines.append(f"    {chunk},")
    lines.append("];")
    return "\n".join(lines)


def main():
    root = Path(sys.argv[1])
    dvdata = strip_comments((root / "dvdata.c").read_text(encoding="utf-8", errors="replace"))
    dvdec = strip_comments((root / "dvdec.c").read_text(encoding="utf-8", errors="replace"))
    mathtables = strip_comments((root / "mathtables.c").read_text(encoding="utf-8", errors="replace"))
    dvprofile = strip_comments((root / "dv_profile.c").read_text(encoding="utf-8", errors="replace"))
    dvcoords = strip_comments((root / "dv.c").read_text(encoding="utf-8", errors="replace"))

    out = [
        "//! Tables of the DV decoder, generated from FFmpeg's `dvdata.c`, `dvdec.c`, `dv_profile.c` and",
        "//! `mathtables.c` by `tools/gen_dv_tables.py`. Do not edit by hand.",
        "//!",
        "//! Copyright (c) 2002 Fabrice Bellard; 2004 Roman Shaposhnik; 2006 Daniel Maas; LGPL-2.1-or-later.",
        "",
        "/// The natural zigzag scan (FFmpeg's `ff_zigzag_direct`).",
        rust_array("ZIGZAG", array(mathtables, "ff_zigzag_direct"), "u8", 16),
        "",
        "/// The interleaved zigzag scan of the 2-4-8 DCT (FFmpeg's `ff_dv_zigzag248_direct`).",
        rust_array("ZIGZAG248", array(dvdata, "ff_dv_zigzag248_direct"), "u8", 16),
        "",
        "/// The shift of each quantisation class (four areas of coefficients) by quantisation number",
        "/// (FFmpeg's `ff_dv_quant_shifts`, flattened to 22 rows of four).",
        rust_array("QUANT_SHIFTS", array(dvdata, "ff_dv_quant_shifts"), "u8", 16),
        "",
        "/// The quantisation number offset of each class (FFmpeg's `ff_dv_quant_offset`).",
        rust_array("QUANT_OFFSET", array(dvdata, "ff_dv_quant_offset"), "u8", 16),
        "",
        "/// The number of AC code entries (FFmpeg's `NB_DV_VLC`).",
        "pub const NB_DV_VLC: usize = 409;",
        "",
        "/// The code lengths of the AC run/level code (FFmpeg's `ff_dv_vlc_len`); the codes are canonical",
        "/// in table order, and a non-zero level has a sign bit after its code.",
        rust_array("VLC_LEN", array(dvdata, "ff_dv_vlc_len"), "u8", 24),
        "",
        "/// The run of each AC code entry (FFmpeg's `ff_dv_vlc_run`).",
        rust_array("VLC_RUN", array(dvdata, "ff_dv_vlc_run"), "u8", 24),
        "",
        "/// The level of each AC code entry (FFmpeg's `ff_dv_vlc_level`).",
        rust_array("VLC_LEVEL", array(dvdata, "ff_dv_vlc_level"), "u8", 24),
        "",
        "/// The inverse weights of the 8x8 DCT (FFmpeg's `dv_iweight_88`), in zigzag order.",
        rust_array("IWEIGHT_88", array(dvdec, "dv_iweight_88"), "u16", 16),
        "",
        "/// The inverse weights of the 2-4-8 DCT (FFmpeg's `dv_iweight_248`).",
        rust_array("IWEIGHT_248", array(dvdec, "dv_iweight_248"), "u16", 16),
        "",
        "/// The DVCPRO HD 1080 luminance inverse weights (FFmpeg's `dv_iweight_1080_y`).",
        rust_array("IWEIGHT_1080_Y", array(dvdec, "dv_iweight_1080_y"), "u16", 16),
        "",
        "/// The DVCPRO HD 1080 chrominance inverse weights (FFmpeg's `dv_iweight_1080_c`).",
        rust_array("IWEIGHT_1080_C", array(dvdec, "dv_iweight_1080_c"), "u16", 16),
        "",
        "/// The DVCPRO HD 720 luminance inverse weights (FFmpeg's `dv_iweight_720_y`).",
        rust_array("IWEIGHT_720_Y", array(dvdec, "dv_iweight_720_y"), "u16", 16),
        "",
        "/// The DVCPRO HD 720 chrominance inverse weights (FFmpeg's `dv_iweight_720_c`).",
        rust_array("IWEIGHT_720_C", array(dvdec, "dv_iweight_720_c"), "u16", 16),
        "",
        "/// The audio shuffle of 525/60 streams: the 10 audio blocks of each channel (FFmpeg's",
        "/// `dv_audio_shuffle525`, 9 entries per row).",
        rust_array("AUDIO_SHUFFLE_525", array(dvprofile, "dv_audio_shuffle525"), "u8", 18),
        "",
        "/// The audio shuffle of 625/50 streams (FFmpeg's `dv_audio_shuffle625`, 9 entries per row).",
        rust_array("AUDIO_SHUFFLE_625", array(dvprofile, "dv_audio_shuffle625"), "u8", 18),
        "",
        "/// The macroblock positions of DVCPRO HD 1280 (FFmpeg's `remap`), as pairs of (x, y).",
        rust_array("REMAP_1280", array(dvcoords, "remap"), "u8", 16),
        "",
        "/// The serpentine slot pattern of the 720 (4:2:2 and 4:2:0) layouts (FFmpeg's `serpent1`).",
        rust_array("SERPENT1", array(dvcoords, "serpent1"), "u8", 16),
        "",
        "/// The serpentine slot pattern of the 720 4:1:1 layout (FFmpeg's `serpent2`).",
        rust_array("SERPENT2", array(dvcoords, "serpent2"), "u8", 16),
        "",
    ]
    text = "\n".join(out).replace("\n", "\r\n")
    import sys as _s
    _s.stdout.buffer.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
