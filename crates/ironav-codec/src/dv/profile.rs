//! The DV flavours (FFmpeg's `dv_profile.c`): frame size, DIF layout, macroblock layout, pixel format,
//! and the audio layout that the demuxer needs. A frame's profile is read from its header packs, as
//! FFmpeg's `ff_dv_frame_profile` does.

use ironav_core::PixelFormat;

use super::tables::{AUDIO_SHUFFLE_525, AUDIO_SHUFFLE_625};

/// Bytes of a DIF block (the unit of the DIF sequence).
pub const DIF_BLOCK: usize = 80;
/// Bytes the profile is read from: six DIF blocks, the header, subcode and VAUX sections.
pub const PROFILE_BYTES: usize = 6 * DIF_BLOCK;

/// Bits of the AC coefficients of each block of a macroblock in the 25 Mbps flavours (4 luma, 2 chroma).
const BLOCK_SIZES_DV25: [u8; 8] = [112, 112, 112, 112, 80, 80, 0, 0];
/// Bits of the AC coefficients of each block of a macroblock in the 100 Mbps flavours (DVCPRO HD).
const BLOCK_SIZES_DV100: [u8; 8] = [80, 80, 80, 80, 80, 80, 64, 64];

/// One DV flavour (FFmpeg's `AVDVProfile`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Profile {
    /// The `dsf` flag of the header: 1 for 625/50, 0 for 525/60.
    pub dsf: u8,
    /// The `stype` of the VAUX source pack, which tells the flavour apart.
    pub video_stype: u8,
    /// Bytes per frame.
    pub frame_size: usize,
    /// DIF segments per DIF channel (each 150 DIF blocks).
    pub difseg_size: usize,
    /// DIF channels per frame.
    pub n_difchan: usize,
    /// The frame duration as numerator and denominator, `1001/30000` for NTSC, `1/25` for PAL.
    pub time_base: (u32, u32),
    /// The frame rate for the timecode.
    pub ltc_divisor: u32,
    pub height: usize,
    pub width: usize,
    /// Sample aspect ratios (numerator, denominator) for 4:3 and 16:9.
    pub sar: [(u32, u32); 2],
    pub pix_fmt: PixelFormat,
    /// Blocks per macroblock: 6 for the 25 and 50 Mbps flavours, 8 for DVCPRO HD.
    pub bpm: usize,
    /// AC bit budget of each block of a macroblock.
    pub block_sizes: [u8; 8],
    /// Size of the audio shuffle table, in audio blocks.
    pub audio_stride: usize,
    /// The fewest audio samples a frame may carry, for 48, 44.1 and 32 kHz.
    pub audio_min_samples: [i32; 3],
    /// The samples per frame in a window of five frames (the NTSC pattern is 1602 with one 1600).
    pub audio_samples_dist: [i32; 5],
    /// The audio shuffle: `audio_stride` rows of nine audio blocks, one row per audio channel block.
    pub audio_shuffle: &'static [u8],
}

impl Profile {
    /// DVCPRO HD (the 100 Mbps flavours).
    pub fn is_hd(&self) -> bool {
        self.video_stype & 0x10 != 0
    }

    /// DVCPRO HD 1080i at 50 fields per second.
    pub fn is_1080i50(&self) -> bool {
        self.video_stype == 0x14 && self.dsf == 1
    }

    /// DVCPRO HD 720p at 50 frames per second.
    pub fn is_720p50(&self) -> bool {
        self.video_stype == 0x18 && self.dsf == 1
    }

    /// The frame rate as a rational (`30000/1001` for NTSC).
    pub fn frame_rate(&self) -> (u32, u32) {
        (self.time_base.1, self.time_base.0)
    }
}

const NTSC_AUDIO_MIN: [i32; 3] = [1580, 1452, 1053];
const NTSC_AUDIO_DIST: [i32; 5] = [1600, 1602, 1602, 1602, 1602];
const PAL_AUDIO_MIN: [i32; 3] = [1896, 1742, 1264];
const PAL_AUDIO_DIST: [i32; 5] = [1920, 1920, 1920, 1920, 1920];
const SAR_525: [(u32, u32); 2] = [(8, 9), (32, 27)];
const SAR_625: [(u32, u32); 2] = [(16, 15), (64, 45)];

/// The profiles, in FFmpeg's order (detection takes the first match).
pub const PROFILES: [Profile; 10] = [
    Profile {
        dsf: 0,
        video_stype: 0x00,
        frame_size: 120000,
        difseg_size: 10,
        n_difchan: 1,
        time_base: (1001, 30000),
        ltc_divisor: 30,
        height: 480,
        width: 720,
        sar: SAR_525,
        pix_fmt: PixelFormat::Yuv411p,
        bpm: 6,
        block_sizes: BLOCK_SIZES_DV25,
        audio_stride: 90,
        audio_min_samples: NTSC_AUDIO_MIN,
        audio_samples_dist: NTSC_AUDIO_DIST,
        audio_shuffle: &AUDIO_SHUFFLE_525,
    },
    Profile {
        dsf: 1,
        video_stype: 0x00,
        frame_size: 144000,
        difseg_size: 12,
        n_difchan: 1,
        time_base: (1, 25),
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: SAR_625,
        pix_fmt: PixelFormat::Yuv420p,
        bpm: 6,
        block_sizes: BLOCK_SIZES_DV25,
        audio_stride: 108,
        audio_min_samples: PAL_AUDIO_MIN,
        audio_samples_dist: PAL_AUDIO_DIST,
        audio_shuffle: &AUDIO_SHUFFLE_625,
    },
    Profile {
        dsf: 1,
        video_stype: 0x00,
        frame_size: 144000,
        difseg_size: 12,
        n_difchan: 1,
        time_base: (1, 25),
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: SAR_625,
        pix_fmt: PixelFormat::Yuv411p,
        bpm: 6,
        block_sizes: BLOCK_SIZES_DV25,
        audio_stride: 108,
        audio_min_samples: PAL_AUDIO_MIN,
        audio_samples_dist: PAL_AUDIO_DIST,
        audio_shuffle: &AUDIO_SHUFFLE_625,
    },
    Profile {
        dsf: 0,
        video_stype: 0x04,
        frame_size: 240000,
        difseg_size: 10,
        n_difchan: 2,
        time_base: (1001, 30000),
        ltc_divisor: 30,
        height: 480,
        width: 720,
        sar: SAR_525,
        pix_fmt: PixelFormat::Yuv422p,
        bpm: 6,
        block_sizes: BLOCK_SIZES_DV25,
        audio_stride: 90,
        audio_min_samples: NTSC_AUDIO_MIN,
        audio_samples_dist: NTSC_AUDIO_DIST,
        audio_shuffle: &AUDIO_SHUFFLE_525,
    },
    Profile {
        dsf: 1,
        video_stype: 0x04,
        frame_size: 288000,
        difseg_size: 12,
        n_difchan: 2,
        time_base: (1, 25),
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: SAR_625,
        pix_fmt: PixelFormat::Yuv422p,
        bpm: 6,
        block_sizes: BLOCK_SIZES_DV25,
        audio_stride: 108,
        audio_min_samples: PAL_AUDIO_MIN,
        audio_samples_dist: PAL_AUDIO_DIST,
        audio_shuffle: &AUDIO_SHUFFLE_625,
    },
    Profile {
        dsf: 0,
        video_stype: 0x14,
        frame_size: 480000,
        difseg_size: 10,
        n_difchan: 4,
        time_base: (1001, 30000),
        ltc_divisor: 30,
        height: 1080,
        width: 1280,
        sar: [(1, 1), (3, 2)],
        pix_fmt: PixelFormat::Yuv422p,
        bpm: 8,
        block_sizes: BLOCK_SIZES_DV100,
        audio_stride: 90,
        audio_min_samples: NTSC_AUDIO_MIN,
        audio_samples_dist: NTSC_AUDIO_DIST,
        audio_shuffle: &AUDIO_SHUFFLE_525,
    },
    Profile {
        dsf: 1,
        video_stype: 0x14,
        frame_size: 576000,
        difseg_size: 12,
        n_difchan: 4,
        time_base: (1, 25),
        ltc_divisor: 25,
        height: 1080,
        width: 1440,
        sar: [(1, 1), (4, 3)],
        pix_fmt: PixelFormat::Yuv422p,
        bpm: 8,
        block_sizes: BLOCK_SIZES_DV100,
        audio_stride: 108,
        audio_min_samples: PAL_AUDIO_MIN,
        audio_samples_dist: PAL_AUDIO_DIST,
        audio_shuffle: &AUDIO_SHUFFLE_625,
    },
    Profile {
        dsf: 0,
        video_stype: 0x18,
        frame_size: 240000,
        difseg_size: 10,
        n_difchan: 2,
        time_base: (1001, 60000),
        ltc_divisor: 60,
        height: 720,
        width: 960,
        sar: [(1, 1), (4, 3)],
        pix_fmt: PixelFormat::Yuv422p,
        bpm: 8,
        block_sizes: BLOCK_SIZES_DV100,
        audio_stride: 90,
        audio_min_samples: NTSC_AUDIO_MIN,
        audio_samples_dist: NTSC_AUDIO_DIST,
        audio_shuffle: &AUDIO_SHUFFLE_525,
    },
    Profile {
        dsf: 1,
        video_stype: 0x18,
        frame_size: 288000,
        difseg_size: 12,
        n_difchan: 2,
        time_base: (1, 50),
        ltc_divisor: 50,
        height: 720,
        width: 960,
        sar: [(1, 1), (4, 3)],
        pix_fmt: PixelFormat::Yuv422p,
        bpm: 8,
        block_sizes: BLOCK_SIZES_DV100,
        audio_stride: 90,
        audio_min_samples: PAL_AUDIO_MIN,
        audio_samples_dist: PAL_AUDIO_DIST,
        audio_shuffle: &AUDIO_SHUFFLE_625,
    },
    Profile {
        dsf: 1,
        video_stype: 0x01,
        frame_size: 144000,
        difseg_size: 12,
        n_difchan: 1,
        time_base: (1, 25),
        ltc_divisor: 25,
        height: 576,
        width: 720,
        sar: SAR_625,
        pix_fmt: PixelFormat::Yuv420p,
        bpm: 6,
        block_sizes: BLOCK_SIZES_DV25,
        audio_stride: 108,
        audio_min_samples: PAL_AUDIO_MIN,
        audio_samples_dist: PAL_AUDIO_DIST,
        audio_shuffle: &AUDIO_SHUFFLE_625,
    },
];

/// The index in [`PROFILES`] of the profile a frame carries, as FFmpeg's `ff_dv_frame_profile` finds it
/// from the first six DIF blocks of the frame (`prev` is the profile of the previous frame, which a
/// damaged header falls back to when its size matches). `None` if the buffer is too short or the
/// header matches no flavour.
pub fn frame_profile(prev: Option<usize>, frame: &[u8]) -> Option<usize> {
    if frame.len() < PROFILE_BYTES {
        return None;
    }
    let dsf = (frame[3] & 0x80) >> 7;
    let stype = frame[80 * 5 + 48 + 3] & 0x1f;
    let pal = frame[80 * 5 + 48 + 3] & 0x20 != 0;
    // 576i50 25 Mbps 4:1:1 is a special case: its VAUX stype is 0 with an APT field set
    if dsf == 1 && stype == 0 && frame[4] & 0x07 != 0 {
        return Some(2);
    }
    // PAL DV files with the dsf flag clear, told apart by the PAL flag and the size
    if dsf == 0 && pal && stype == PROFILES[1].video_stype && frame.len() == PROFILES[1].frame_size {
        return Some(1);
    }
    if let Some(i) = PROFILES.iter().position(|p| p.dsf == dsf && p.video_stype == stype) {
        return Some(i);
    }
    // a damaged header: the previous frame's profile, if this buffer has its size
    if let Some(p) = prev {
        if frame.len() == PROFILES[p].frame_size {
            return Some(p);
        }
    }
    // a QuickTime 3 file, with the header packs filled with 0xff
    if frame[3] & 0x7f == 0x3f && frame[80 * 5 + 48 + 3] == 0xff {
        return Some(dsf as usize);
    }
    None
}
