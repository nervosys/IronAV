//! Slice data: macroblock parsing (CAVLC and CABAC) and intra reconstruction.
//!
//! In MBAFF frames macroblocks come in vertical pairs, each pair coded as two frame macroblocks
//! or as two field macroblocks (the top one holding the pair's even rows, the bottom one the odd
//! rows). Neighbours are then found by sample position (6.4.12.2): the macroblock that covers the
//! sample next to the current one in the frame, which is how FFmpeg's h264 decoder (LGPL-2.1+),
//! whose MBAFF handling this follows, reads them too.

use super::bits::BitReader;
use super::cabac::Cabac;
use super::cavlc;
use super::dpb::RefList;
use super::idct::{hadamard4, idct4_add_u8_with, idct4_add_with, idct4_dc_add, idct4_dc_add_u8, idct8_add_u8_with, idct8_add_with, idct8_dc_add, idct8_dc_add_u8};
use super::inter;
use super::intra::*;
use super::ps::{Pps, SliceHeader, SliceType, Sps, FIELD4, FIELD8, ZIGZAG4};
use super::shared::ColMb;
use super::tables::*;
use ironav_core::{Error, Result};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Kind {
    #[default]
    None,
    I4x4,
    I8x8,
    I16x16,
    IPcm,
    /// Predicted from reference pictures (P and B macroblocks, skipped or not).
    Inter,
}

/// What later macroblocks and the loop filter need to know about a decoded macroblock.
#[derive(Clone, Copy)]
pub struct MbInfo {
    /// 1-based id of the slice that holds the macroblock; 0 until it is decoded.
    pub slice: u16,
    pub kind: Kind,
    pub qp: i8,
    /// Non-zero coefficient counts: 16 luma blocks in raster order, then 8 Cb, then 8 Cr (4 of each
    /// for 4:2:0).
    pub nnz: [u8; 48],
    /// Coded-block flags of the DC blocks: bit 0 Intra16x16 luma, bit 1 Cb, bit 2 Cr.
    pub cbf_dc: u8,
    /// Coded block pattern: luma in bits 0-3, chroma in bits 4-5.
    pub cbp: u8,
    pub chroma_mode: u8,
    pub t8x8: bool,
    /// Intra 4x4 / 8x8 prediction modes in raster order of 4x4 blocks.
    pub ipm: [u8; 16],
    /// Motion vectors per list, in raster order of 4x4 blocks, in quarter luma samples.
    pub mv: [[[i16; 2]; 16]; 2],
    /// Reference index per list and 8x8 block; -1 when the list is not used.
    pub ref_idx: [[i8; 4]; 2],
    /// Identity of the reference picture behind `ref_idx`; -1 when unused.
    pub ref_id: [[i32; 4]; 2],
    pub skip: bool,
    /// Samples the loop filter must leave alone: I_PCM and lossless (transform bypass) macroblocks.
    pub keep: bool,
    /// B_Skip or B_Direct_16x16.
    pub bdirect: bool,
    /// 8x8 blocks predicted in direct mode (bit per block).
    pub direct8: u8,
    /// Absolute motion vector differences (clipped) per list and 4x4 block, for CABAC contexts.
    pub mvd: [[[u8; 2]; 16]; 2],
    /// A field macroblock of an MBAFF frame: its samples are every other row of its pair, its
    /// vectors are in field units and its reference indices name fields.
    pub field: bool,
    /// Bitmask of 4x4 luma blocks whose transform block has non-zero coefficients (pre-expanded
    /// across 8x8 quadrants when `t8x8`), cached for fast deblocking strength calculation.
    pub coded_mask: u16,
    /// Whether all 8x8 references and 4x4 MVs are identical across this inter macroblock.
    pub uniform_mv: bool,
}

impl Default for MbInfo {
    fn default() -> Self {
        MbInfo {
            slice: 0,
            kind: Kind::None,
            qp: 0,
            nnz: [0; 48],
            cbf_dc: 0,
            cbp: 0,
            chroma_mode: 0,
            t8x8: false,
            ipm: [2; 16],
            mv: [[[0; 2]; 16]; 2],
            ref_idx: [[-1; 4]; 2],
            ref_id: [[-1; 4]; 2],
            skip: false,
            keep: false,
            bdirect: false,
            direct8: 0,
            mvd: [[[0; 2]; 16]; 2],
            field: false,
            coded_mask: 0,
            uniform_mv: false,
        }
    }
}

impl MbInfo {
    /// Populates `coded_mask` and `uniform_mv` for fast loop-filter boundary strength calculation.
    #[inline]
    pub fn finalize_deblock_flags(&mut self) {
        if self.kind != Kind::Inter {
            return;
        }
        let mut cm = 0u16;
        if self.cbp & 15 != 0 {
            if self.t8x8 {
                const QUAD: [u16; 4] = [0x0033, 0x00CC, 0x3300, 0xCC00];
                for (i8, &qmask) in QUAD.iter().enumerate() {
                    if self.cbp & (1 << i8) == 0 {
                        continue;
                    }
                    let (bx0, by0) = ((i8 & 1) * 2, (i8 >> 1) * 2);
                    let nz = self.nnz[by0 * 4 + bx0]
                        | self.nnz[by0 * 4 + bx0 + 1]
                        | self.nnz[(by0 + 1) * 4 + bx0]
                        | self.nnz[(by0 + 1) * 4 + bx0 + 1];
                    if nz != 0 {
                        cm |= qmask;
                    }
                }
            } else {
                for k in 0..16usize {
                    if self.nnz[k] != 0 {
                        cm |= 1u16 << k;
                    }
                }
            }
        }
        self.coded_mask = cm;
        if !self.uniform_mv {
            self.uniform_mv = (0..2).all(|l| {
                let r0 = self.ref_idx[l][0];
                let id0 = self.ref_id[l][0];
                let mv0 = self.mv[l][0];
                self.ref_idx[l] == [r0; 4] && self.ref_id[l] == [id0; 4] && self.mv[l].iter().all(|&v| v == mv0)
            });
        }
    }
}

/// The planes and macroblock info of a picture that is no longer used, for reuse.
pub type Spare = ([Vec<u16>; 3], Vec<MbInfo>);

pub struct Picture {
    pub mb_w: usize,
    pub mb_h: usize,
    /// chroma_format_idc (0 monochrome, 1 4:2:0, 2 4:2:2) and the height of a macroblock's chroma.
    pub cf: u8,
    /// Width and height of a macroblock's chroma samples.
    pub cw: usize,
    pub ch: usize,
    pub planes: [Vec<u16>; 3],
    pub mbs: Vec<MbInfo>,
    /// Non-zero power-of-two mask (e.g. `3` for a 4-row ring) when `mbs` stores only a rolling
    /// window of recent macroblock rows in single-slice progressive decoding; `0` means full flat grid.
    pub ring_mask: usize,
    /// Per slice (index = slice id - 1): loop-filter parameters and chroma QP offsets.
    pub slices: Vec<SliceParams>,
    /// An MBAFF frame: macroblocks are decoded and filtered in vertical pairs.
    pub mbaff: bool,
}

#[derive(Clone, Copy)]
pub struct SliceParams {
    pub disable_deblocking: u32,
    pub alpha_offset: i32,
    pub beta_offset: i32,
    pub chroma_qp_offset: [i32; 2],
}

impl Picture {
    pub fn new(mb_w: usize, mb_h: usize, cf: u8, bd: u32) -> Self {
        Self::with_spare(mb_w, mb_h, cf, bd, None)
    }

    /// A new picture, in the buffers of a finished one when they fit. Decoding writes every sample of
    /// a picture whose macroblocks were all decoded, so only the macroblock slice marks are reset.
    pub fn with_spare(mb_w: usize, mb_h: usize, cf: u8, bd: u32, spare: Option<Spare>) -> Self {
        let ch = if cf >= 2 { 16 } else { 8 };
        let cw = if cf == 3 { 16 } else { 8 };
        // a monochrome picture keeps chroma planes at mid-grey, as other decoders output it
        let grey = 1u16 << (bd - 1);
        let (ylen, clen) = (mb_w * mb_h * 256, mb_w * mb_h * cw * ch);
        let (planes, mbs) = match spare {
            Some((mut p, mut m)) if p[0].len() == ylen && p[1].len() == clen && m.len() == mb_w * mb_h => {
                for x in m.iter_mut() {
                    x.slice = 0;
                }
                if cf == 0 {
                    p[1].fill(grey);
                    p[2].fill(grey);
                }
                (p, m)
            }
            _ => ([vec![0; ylen], vec![grey; clen], vec![grey; clen]], vec![MbInfo::default(); mb_w * mb_h]),
        };
        Picture { mb_w, mb_h, cf, cw, ch, planes, mbs, ring_mask: 0, slices: Vec::new(), mbaff: false }
    }

    /// Picture metadata with an optional rolling `MbInfo` ring (`ring_mask = 0` for flat grid,
    /// `ring_mask = 3` for a 4-row L2-resident ring).
    pub fn metadata_ring(mb_w: usize, mb_h: usize, cf: u8, mbs: Vec<MbInfo>, ring_mask: usize) -> Self {
        let ch = if cf >= 2 { 16 } else { 8 };
        let cw = if cf == 3 { 16 } else { 8 };
        Picture { mb_w, mb_h, cf, cw, ch, planes: [Vec::new(), Vec::new(), Vec::new()], mbs, ring_mask, slices: Vec::new(), mbaff: false }
    }

    /// Picture built from pooled planes and macroblock metadata buffers.
    pub fn from_parts(mb_w: usize, mb_h: usize, cf: u8, planes: [Vec<u16>; 3], mbs: Vec<MbInfo>, mbaff: bool) -> Self {
        let ch = if cf >= 2 { 16 } else { 8 };
        let cw = if cf == 3 { 16 } else { 8 };
        Picture { mb_w, mb_h, cf, cw, ch, planes, mbs, ring_mask: 0, slices: Vec::new(), mbaff }
    }
}

/// Level scale tables: `l4[list][qp % 6][raster]` for the six 4x4 lists and `l8[list][qp % 6][raster]`
/// for the two 8x8 luma lists.
pub struct LevelScale {
    pub l4: Vec<[[i32; 16]; 6]>,
    pub l8: Vec<[[i32; 64]; 6]>,
}

impl LevelScale {
    pub fn new(pps: &Pps) -> Self {
        let mut l4 = Vec::new();
        for list in 0..6 {
            let mut w = [0i32; 16];
            for (k, &p) in ZIGZAG4.iter().enumerate() {
                w[p as usize] = pps.lists4[list][k] as i32;
            }
            let mut per_m = [[0i32; 16]; 6];
            for m in 0..6 {
                for i in 0..4 {
                    for j in 0..4 {
                        let n = DEQUANT4_COEFF_INIT[m][(i & 1) + (j & 1)] as i32;
                        per_m[m][i * 4 + j] = w[i * 4 + j] * n;
                    }
                }
            }
            l4.push(per_m);
        }
        let mut l8 = Vec::new();
        for list in 0..6 {
            let mut w = [0i32; 64];
            for (k, &p) in ZIGZAG_DIRECT.iter().enumerate() {
                w[p as usize] = pps.lists8[list][k] as i32;
            }
            let mut per_m = [[0i32; 64]; 6];
            for m in 0..6 {
                for i in 0..8 {
                    for j in 0..8 {
                        let cls = if i % 4 == 0 && j % 4 == 0 {
                            0
                        } else if i % 2 == 1 && j % 2 == 1 {
                            1
                        } else if i % 4 == 2 && j % 4 == 2 {
                            2
                        } else if (i % 4 == 0 && j % 2 == 1) || (i % 2 == 1 && j % 4 == 0) {
                            3
                        } else if (i % 4 == 0 && j % 4 == 2) || (i % 4 == 2 && j % 4 == 0) {
                            4
                        } else {
                            5
                        };
                        per_m[m][i * 8 + j] = w[i * 8 + j] * DEQUANT8_COEFF_INIT[m][cls] as i32;
                    }
                }
            }
            l8.push(per_m);
        }
        LevelScale { l4, l8 }
    }
}

const CHROMA_QP: [u8; 22] = [29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39];

/// QPc for a luma QP (8.5.8); negative values are possible with high bit depth.
pub fn chroma_qp(qp: i32, offset: i32, bd: u32) -> i32 {
    let qpi = (qp + offset).clamp(-6 * (bd as i32 - 8), 51);
    if qpi < 30 {
        qpi
    } else {
        CHROMA_QP[(qpi - 30) as usize] as i32
    }
}

/// Coefficients of one macroblock, as coded levels at raster positions within each block.
struct Res {
    /// 16 blocks of 4x4 (raster block order), or 4 blocks of 8x8, in the same 256 entries.
    luma: [[i32; 256]; 3],
    dc: [[i32; 16]; 3],
    cdc: [[i32; 8]; 2],
    /// Chroma AC: [component * 8 + block][raster position within the 4x4 block].
    cac: [[i32; 16]; 16],
}

impl Res {
    const fn new() -> Self {
        Res { luma: [[0; 256]; 3], dc: [[0; 16]; 3], cdc: [[0; 8]; 2], cac: [[0; 16]; 16] }
    }
}

/// Intra residual DPCM of lossless coding (8.5.15): residuals accumulate along the prediction direction.
fn dpcm(r: &mut [i32], w: usize, h: usize, hor: bool) {
    if hor {
        for y in 0..h {
            for x in 1..w {
                r[y * w + x] += r[y * w + x - 1];
            }
        }
    } else {
        for y in 1..h {
            for x in 0..w {
                r[y * w + x] += r[(y - 1) * w + x];
            }
        }
    }
}

/// Adds a `w` x `h` residual to the samples at the start of `buf`.
fn add_residual(buf: &mut [u16], stride: usize, w: usize, h: usize, r: &[i32], maxv: i32) {
    for y in 0..h {
        for x in 0..w {
            let v = buf[y * stride + x] as i32 + r[y * w + x];
            buf[y * stride + x] = v.clamp(0, maxv) as u16;
        }
    }
}

fn add_residual_u8(buf: &mut [u8], stride: usize, w: usize, h: usize, r: &[i32]) {
    for y in 0..h {
        for x in 0..w {
            let v = buf[y * stride + x] as i32 + r[y * w + x];
            buf[y * stride + x] = v.clamp(0, 255) as u8;
        }
    }
}

// The CABAC state is held inline on purpose: boxing it would add an indirection to every bin read.
#[allow(clippy::large_enum_variant)]
enum Reader<'a> {
    Cavlc(BitReader<'a>),
    Cabac(Cabac<'a>),
}

pub struct SliceDec<'a> {
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub hdr: &'a SliceHeader,
    pub pic: &'a mut Picture,
    pub scale: &'a LevelScale,
    pub slice_id: u16,
    qp: i32,
    last_dqp: bool,
    mbx: usize,
    mby: usize,
    cur: MbInfo,
    rd: Reader<'a>,
    refs: &'a [RefList; 2],
    weighted_refs: [u64; 2],
    /// Bit per 4x4 block (raster) of the current macroblock whose motion is already known.
    done: [u16; 2],
    cur_poc: i32,
    /// Order counts of the current frame's top and bottom fields.
    cur_field_poc: [i32; 2],
    /// An MBAFF frame, and whether the current macroblock (pair) is coded as fields.
    mbaff: bool,
    field: bool,
    /// Where the current macroblock's first luma and chroma samples are in their planes, and how
    /// far apart its rows are (two frame rows for a field macroblock).
    org: [usize; 2],
    rs: [usize; 2],
    /// Where sample (0, 0) would be if every row of the picture were as far apart as the current
    /// macroblock's (wrapping): sample (x, y) of a macroblock row and column is at
    /// `vb + y * rs + x`, which for (mbx * 16, mby * 16) is `org`.
    vb: [usize; 2],
    /// The macroblocks A (left), B (above), C (above right) and D (above left) of 6.4.10.1 when
    /// they are available (decoded, in this slice), as indices into the picture's macroblocks.
    nb: [Option<usize>; 4],
    /// The coefficient scans of the current macroblock: zigzag, or field scans for field macroblocks.
    scan4: &'static [u8; 16],
    scan8: &'static [u8; 64],
    /// Bit depth, largest sample value and QpBdOffset (luma; chroma depth must match).
    bd: u32,
    maxv: i32,
    qp_off: i32,
    /// Inter prediction scratch: luma per list, and chroma per list and component.
    mcl: [[u16; 256]; 2],
    mcc: [[[u16; 256]; 2]; 2],
    /// 8-bit inter prediction scratch (used only for explicit/implicit weighted prediction on `u8`).
    mcl8: [[u8; 256]; 2],
    mcc8: [[[u8; 256]; 2]; 2],
    /// Reusable macroblock residual coefficient scratch (avoids 4.35 KB stack zeroing per MB).
    res: Res,
    /// Scratch buffer for CABAC `cabac_block_sig` (only `sig_mask` positions are written/read).
    cabac_lv: [i32; 64],
    /// Hoisted AVX2 feature flag (avoids per-block CPUID checks).
    has_avx2: bool,
    /// Whether progressive 8-bit decoding writes directly into native `u8` `Published::planes8`.
    use_u8: bool,
    /// Rolling `MbInfo` ring mask mirrored from `pic.ring_mask`.
    ring_mask: usize,
    /// Cached published row count per `(list, ref_idx)` to skip repeated `Acquire` loads in `mc_block`.
    ref_done_rows: [[usize; 32]; 2],
    /// Optional row publisher receiving progressive samples directly in `Published::planes`.
    row_pub: Option<&'a mut super::RowPub>,
}

/// A motion partition: (x, y, width, height) in 4x4 units, list mask, prediction direction, direct.
type MvPart = (usize, usize, usize, usize, u8, u8, bool);

/// Motion derived by direct prediction for a whole macroblock.
struct Direct {
    ref_idx: [[i8; 4]; 2],
    mv: [[[i16; 2]; 16]; 2],
}

/// Motion partitions of a macroblock, kept inline: at most `N` of them.
struct Parts<T: Copy, const N: usize> {
    n: usize,
    v: [T; N],
}

impl<T: Copy, const N: usize> Parts<T, N> {
    fn new(fill: T) -> Self {
        Parts { n: 0, v: [fill; N] }
    }
    fn push(&mut self, t: T) {
        self.v[self.n] = t;
        self.n += 1;
    }
    fn extend(&mut self, ts: impl IntoIterator<Item = T>) {
        for t in ts {
            self.push(t);
        }
    }
    fn list(&self) -> &[T] {
        &self.v[..self.n]
    }
}

/// Appends the motion partitions of the 8x8 block at (x0, y0): shape 0 = 8x8, 1 = 8x4, 2 = 4x8, 3 = 4x4.
fn sub_parts(v: &mut Parts<MvPart, 16>, x0: usize, y0: usize, mask: u8, shape: usize) {
    match shape {
        0 => v.push((x0, y0, 2, 2, mask, 0, false)),
        1 => v.extend([(x0, y0, 2, 1, mask, 0, false), (x0, y0 + 1, 2, 1, mask, 0, false)]),
        2 => v.extend([(x0, y0, 1, 2, mask, 0, false), (x0 + 1, y0, 1, 2, mask, 0, false)]),
        _ => v.extend((0..4).map(|j| (x0 + (j & 1), y0 + (j >> 1), 1, 1, mask, 0, false))),
    }
}

/// z-order index of the 4x4 block at (bx, by) within a macroblock.
fn zorder(bx: usize, by: usize) -> usize {
    ((by >> 1) << 3) | ((bx >> 1) << 2) | ((by & 1) << 1) | (bx & 1)
}

/// Raster (bx, by) of the n-th 4x4 block in decoding order.
fn block_pos(n: usize) -> (usize, usize) {
    (((n >> 2) & 1) * 2 + (n & 1), ((n >> 3) & 1) * 2 + ((n >> 1) & 1))
}

impl<'a> SliceDec<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(sps: &'a Sps, pps: &'a Pps, hdr: &'a SliceHeader, pic: &'a mut Picture, scale: &'a LevelScale, slice_id: u16, rbsp: &'a [u8], refs: &'a [RefList; 2], field_poc: [i32; 2], row_pub: Option<&'a mut super::RowPub>) -> Result<Self> {
        let mbaff = sps.mb_adaptive_frame_field;
        if mbaff && !pic.mb_h.is_multiple_of(2) {
            return Err(Error::invalid_input("H.264 MBAFF picture has an odd number of macroblock rows"));
        }
        let cur_poc = field_poc[0].min(field_poc[1]);
        let rd = if pps.cabac {
            // cabac_alignment_one_bit up to the next byte
            let start = hdr.data_pos.div_ceil(8);
            Reader::Cabac(Cabac::new(rbsp, start, hdr.slice_type == SliceType::I, hdr.cabac_init_idc, hdr.qp))
        } else {
            let mut r = BitReader::new(rbsp);
            r.skip(hdr.data_pos);
            Reader::Cavlc(r)
        };
        let weighted_refs = hdr.weights.as_ref().map_or([0; 2], |wt| {
            let lw = 1 << wt.luma_log2_denom;
            let cw = 1 << wt.chroma_log2_denom;
            wt.entries.each_ref().map(|entries| {
                entries.iter().take(64).enumerate().fold(0, |mask, (i, e)| {
                    let changes_luma = e[..2] != [lw, 0];
                    let changes_chroma = sps.chroma_format_idc != 0 && e[2..] != [cw, 0, cw, 0];
                    mask | (u64::from(changes_luma || changes_chroma) << i)
                })
            })
        });
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = std::arch::is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;
        let use_u8 = sps.bit_depth_luma == 8 && !mbaff && row_pub.as_ref().is_some_and(|rp| rp.is_u8());
        let ring_mask = pic.ring_mask;
        let mut d = SliceDec {
            sps,
            pps,
            hdr,
            pic,
            scale,
            slice_id,
            qp: hdr.qp,
            last_dqp: false,
            mbx: 0,
            mby: 0,
            cur: MbInfo::default(),
            rd,
            refs,
            weighted_refs,
            done: [0; 2],
            cur_poc,
            cur_field_poc: field_poc,
            mbaff,
            field: false,
            org: [0; 2],
            rs: [0; 2],
            vb: [0; 2],
            nb: [None; 4],
            scan4: &ZIGZAG4,
            scan8: &ZIGZAG_DIRECT,
            bd: sps.bit_depth_luma,
            maxv: (1 << sps.bit_depth_luma) - 1,
            qp_off: 6 * (sps.bit_depth_luma as i32 - 8),
            mcl: [[0; 256]; 2],
            mcc: [[[0; 256]; 2]; 2],
            mcl8: [[0; 256]; 2],
            mcc8: [[[0; 256]; 2]; 2],
            res: Res::new(),
            cabac_lv: [0; 64],
            has_avx2,
            use_u8,
            ring_mask,
            ref_done_rows: [[0; 32]; 2],
            row_pub,
        };
        d.rs = [d.pic.mb_w * 16, d.pic.mb_w * d.pic.cw];
        Ok(d)
    }

    #[inline(always)]
    fn mb_slot(&self, x: usize, y: usize) -> usize {
        (if self.ring_mask == 0 { y } else { y & self.ring_mask }) * self.pic.mb_w + x
    }

    #[inline(always)]
    fn row0(&self) -> usize {
        self.row_pub.as_ref().map_or(0, |rp| rp.rows())
    }

    #[inline(always)]
    fn plane(&self, c: usize) -> &[u16] {
        match self.row_pub.as_ref() {
            Some(rp) => rp.plane_tail_ref(c),
            None => &self.pic.planes[c],
        }
    }

    #[inline(always)]
    fn plane_mut(&mut self, c: usize) -> &mut [u16] {
        match self.row_pub.as_mut() {
            Some(rp) => rp.plane_tail(c),
            None => &mut self.pic.planes[c],
        }
    }

    #[inline(always)]
    fn plane8(&self, c: usize) -> &[u8] {
        self.row_pub.as_ref().expect("u8 plane requires RowPub").plane8_tail_ref(c)
    }

    #[inline(always)]
    fn plane8_mut(&mut self, c: usize) -> &mut [u8] {
        self.row_pub.as_mut().expect("u8 plane requires RowPub").plane8_tail(c)
    }

    #[inline(always)]
    fn add_idct4(&mut self, c: usize, off: usize, co: &[i32; 16], stride: usize) {
        let has_avx2 = self.has_avx2;
        if self.use_u8 {
            let dst = self.plane8_mut(c);
            idct4_add_u8_with(co, &mut dst[off..], stride, has_avx2);
        } else {
            let maxv = self.maxv;
            let dst = self.plane_mut(c);
            idct4_add_with(co, &mut dst[off..], stride, maxv, has_avx2);
        }
    }

    #[inline(always)]
    fn add_idct4_dc(&mut self, c: usize, off: usize, dc: i32, stride: usize) {
        if self.use_u8 {
            let dst = self.plane8_mut(c);
            idct4_dc_add_u8(dc, &mut dst[off..], stride);
        } else {
            let maxv = self.maxv;
            let dst = self.plane_mut(c);
            idct4_dc_add(dc, &mut dst[off..], stride, maxv);
        }
    }

    #[inline(always)]
    fn add_idct8(&mut self, c: usize, off: usize, co: &[i32; 64], stride: usize) {
        let has_avx2 = self.has_avx2;
        if self.use_u8 {
            let dst = self.plane8_mut(c);
            idct8_add_u8_with(co, &mut dst[off..], stride, has_avx2);
        } else {
            let maxv = self.maxv;
            let dst = self.plane_mut(c);
            idct8_add_with(co, &mut dst[off..], stride, maxv, has_avx2);
        }
    }

    #[inline(always)]
    fn add_idct8_dc(&mut self, c: usize, off: usize, dc: i32, stride: usize) {
        if self.use_u8 {
            let dst = self.plane8_mut(c);
            idct8_dc_add_u8(dc, &mut dst[off..], stride);
        } else {
            let maxv = self.maxv;
            let dst = self.plane_mut(c);
            idct8_dc_add(dc, &mut dst[off..], stride, maxv);
        }
    }

    #[inline(always)]
    fn add_res_bypass(&mut self, c: usize, off: usize, stride: usize, w: usize, h: usize, r: &[i32]) {
        if self.use_u8 {
            let dst = self.plane8_mut(c);
            add_residual_u8(&mut dst[off..], stride, w, h, r);
        } else {
            let maxv = self.maxv;
            let dst = self.plane_mut(c);
            add_residual(&mut dst[off..], stride, w, h, r, maxv);
        }
    }

    /// Makes macroblock `addr` (in decoding order: in MBAFF frames the top and bottom macroblocks
    /// of each pair in turn) the current one.
    fn start_mb(&mut self, addr: usize) -> Result<()> {
        let w = self.pic.mb_w;
        if addr >= w * self.pic.mb_h {
            return Err(Error::invalid_input("H.264 slice runs past the end of the picture"));
        }
        if self.mbaff {
            let pair = addr >> 1;
            self.mbx = pair % w;
            self.mby = (pair / w) * 2 + (addr & 1);
            if addr & 1 == 0 {
                // until (unless) mb_field_decoding_flag is read, a pair is coded like its left
                // neighbour in the slice, else like the one above, else as frame macroblocks (7.4.4)
                let top = self.mby * w + self.mbx;
                let like = |i: usize| (self.pic.mbs[i].slice == self.slice_id).then_some(self.pic.mbs[i].field);
                self.field = (self.mbx > 0).then(|| like(top - 1)).flatten().or_else(|| (self.mby > 0).then(|| like(top - 2 * w)).flatten()).unwrap_or(false);
            }
        } else {
            self.mbx = addr % w;
            self.mby = addr / w;
            if self.ring_mask != 0 && self.mbx == 0 {
                let row_start = (self.mby & self.ring_mask) * w;
                for m in &mut self.pic.mbs[row_start..row_start + w] {
                    m.slice = 0;
                }
            }
        }
        if self.mby < self.row0() {
            return Err(Error::invalid_input("H.264 slice writes into an already-published macroblock row"));
        }
        self.cur = MbInfo { slice: self.slice_id, field: self.field, ..MbInfo::default() };
        self.done = [0; 2];
        self.set_geometry();
        Ok(())
    }

    /// Sets whether the current macroblock pair is coded as fields.
    fn set_field(&mut self, f: bool) {
        self.field = f;
        self.cur.field = f;
        self.set_geometry();
    }

    /// The current macroblock's sample layout and neighbouring macroblocks.
    fn set_geometry(&mut self) {
        let w = self.pic.mb_w;
        let (ls, cs, cw, ch) = (w * 16, w * self.pic.cw, self.pic.cw, self.pic.ch);
        let (mbx, mby) = (self.mbx, self.mby);
        let row0 = self.row0();
        if self.field {
            let (top, bot) = ((mby & !1) - row0, mby & 1);
            self.org = [top * 16 * ls + bot * ls + mbx * 16, top * ch * cs + bot * cs + mbx * cw];
            self.rs = [2 * ls, 2 * cs];
            self.scan4 = &FIELD4;
            self.scan8 = &FIELD8;
        } else {
            self.org = [(mby - row0) * 16 * ls + mbx * 16, (mby - row0) * ch * cs + mbx * cw];
            self.rs = [ls, cs];
            self.scan4 = &ZIGZAG4;
            self.scan8 = &ZIGZAG_DIRECT;
        }
        self.vb = [self.org[0].wrapping_sub(mby * 16 * self.rs[0] + mbx * 16), self.org[1].wrapping_sub(mby * ch * self.rs[1] + mbx * cw)];
        if self.mbaff {
            self.nb = [(-1, 0), (0, -1), (16, -1), (-1, -1)].map(|(x, y)| self.locate(x, y, 16, 16).map(|v| v.0));
        } else {
            let ok = |c: bool, j: usize| (c && self.pic.mbs[j].slice == self.slice_id).then_some(j);
            let (l, t) = (mbx > 0, mby > 0);
            self.nb = [
                if l { ok(true, self.mb_slot(mbx - 1, mby)) } else { None },
                if t { ok(true, self.mb_slot(mbx, mby - 1)) } else { None },
                if t && mbx + 1 < w { ok(true, self.mb_slot(mbx + 1, mby - 1)) } else { None },
                if l && t { ok(true, self.mb_slot(mbx - 1, mby - 1)) } else { None },
            ];
        }
    }

    /// In an MBAFF frame: the macroblock covering the sample at (`x`, `y`) relative to the
    /// current macroblock, outside it, in a plane whose macroblocks are `mw` x `mh` samples, and
    /// the sample's position in that macroblock; None when it is not available. The sample is
    /// found by its position in the frame: rows of a field macroblock are every other frame row.
    fn locate(&self, x: i32, y: i32, mw: i32, mh: i32) -> Option<(usize, i32, i32)> {
        let w = self.pic.mb_w as i32;
        if x >= mw && y >= 0 {
            return None;
        }
        let ax = self.mbx as i32 * mw + x;
        if ax < 0 || ax >= w * mw {
            return None;
        }
        let (top, bot) = ((self.mby & !1) as i32, (self.mby & 1) as i32);
        let ay = top * mh + if self.field { 2 * y + bot } else { bot * mh + y };
        if ay < 0 {
            return None;
        }
        let ti = ((ay / (2 * mh)) * 2 * w + ax / mw) as usize;
        let t = self.pic.mbs.get(ti)?;
        if t.slice != self.slice_id {
            return None;
        }
        let r = ay % (2 * mh);
        let (i, yw) = if t.field { (ti + (r & 1) as usize * w as usize, r >> 1) } else { (ti + (r / mh) as usize * w as usize, r % mh) };
        // the bottom macroblock of the current pair is not decoded yet
        if self.pic.mbs[i].slice != self.slice_id {
            return None;
        }
        Some((i, ax % mw, yw))
    }

    fn finish_mb(&mut self) {
        self.cur.qp = if self.cur.kind == Kind::IPcm { 0 } else { self.qp as i8 };
        self.cur.keep = self.cur.kind == Kind::IPcm || self.bypass();
        self.cur.finalize_deblock_flags();
        let i = self.mb_slot(self.mbx, self.mby);
        let was_empty = self.pic.mbs[i].slice == 0;
        self.pic.mbs[i] = self.cur;
        if let Some(rp) = self.row_pub.as_mut() {
            if was_empty {
                rp.note_mb(self.mby);
            }
            let row_done = self.mbx == self.pic.mb_w - 1 && (!self.mbaff || self.mby & 1 == 1);
            if row_done {
                rp.advance(&*self.pic);
            }
        }
    }

    /// mb_field_decoding_flag.
    fn read_field_flag(&mut self) -> Result<bool> {
        let w = self.pic.mb_w;
        let top = (self.mby & !1) * w + self.mbx;
        let fld = |i: usize| self.pic.mbs[i].slice == self.slice_id && self.pic.mbs[i].field;
        let (a, b) = (self.mbx > 0 && fld(top - 1), self.mby >= 2 && fld(top - 2 * w));
        match &mut self.rd {
            Reader::Cavlc(r) => r.flag(),
            Reader::Cabac(c) => Ok(c.decision(70 + a as usize + b as usize) == 1),
        }
    }

    pub fn decode(&mut self) -> Result<()> {
        if matches!(self.rd, Reader::Cabac(_)) {
            return self.decode_cabac();
        }
        let inter_slice = self.hdr.slice_type != SliceType::I;
        let mbaff = self.mbaff;
        let mut addr = self.hdr.first_mb << mbaff as usize;
        loop {
            let mut more = true;
            if inter_slice {
                let Reader::Cavlc(r) = &mut self.rd else { unreachable!() };
                let run = r.ue()?;
                for k in 0..run {
                    self.start_mb(addr)?;
                    // a skipped top macroblock whose bottom one is coded takes the field flag
                    // that comes just before the bottom one
                    if mbaff && addr & 1 == 0 && k + 1 == run {
                        let f = self.read_field_flag()?;
                        self.set_field(f);
                    }
                    self.decode_skip()?;
                    self.finish_mb();
                    addr += 1;
                }
                if run > 0 {
                    if let Reader::Cavlc(r) = &self.rd {
                        more = r.more_rbsp_data();
                    }
                }
            }
            if more {
                self.start_mb(addr)?;
                if mbaff && addr & 1 == 0 {
                    let f = self.read_field_flag()?;
                    self.set_field(f);
                }
                self.decode_mb()?;
                self.finish_mb();
                addr += 1;
                let Reader::Cavlc(r) = &self.rd else { unreachable!() };
                more = r.more_rbsp_data();
            }
            if !more {
                break;
            }
        }
        Ok(())
    }

    fn decode_cabac(&mut self) -> Result<()> {
        let inter_slice = self.hdr.slice_type != SliceType::I;
        let mbaff = self.mbaff;
        let mut addr = self.hdr.first_mb << mbaff as usize;
        // in MBAFF frames: the top macroblock of the pair was skipped, and the bottom one's
        // mb_skip_flag, read with the top one's
        let (mut prev_skipped, mut next_skipped) = (false, false);
        loop {
            self.start_mb(addr)?;
            let bottom = mbaff && addr & 1 == 1;
            let skip = inter_slice && if bottom && prev_skipped { next_skipped } else { self.read_skip_flag() };
            if skip {
                if mbaff && !bottom {
                    // the pair's field flag comes with the bottom macroblock, but the top one
                    // needs it now
                    self.mby += 1;
                    self.set_geometry();
                    next_skipped = self.read_skip_flag();
                    self.mby -= 1;
                    self.set_geometry();
                    if !next_skipped {
                        let f = self.read_field_flag()?;
                        self.set_field(f);
                    }
                }
                self.decode_skip()?;
            } else {
                if mbaff && !bottom {
                    let f = self.read_field_flag()?;
                    self.set_field(f);
                }
                self.decode_mb()?;
            }
            prev_skipped = skip;
            self.finish_mb();
            addr += 1;
            // end_of_slice_flag follows whole pairs only
            if mbaff && !bottom {
                continue;
            }
            let Reader::Cabac(c) = &mut self.rd else { unreachable!() };
            if c.terminate() == 1 {
                break;
            }
        }
        Ok(())
    }

    fn idx(&self) -> usize {
        self.mby * self.pic.mb_w + self.mbx
    }

    fn avail_left(&self) -> bool {
        self.nb[0].is_some()
    }
    fn avail_top(&self) -> bool {
        self.nb[1].is_some()
    }
    /// Neighbour availability for intra sample and mode prediction: with constrained intra
    /// prediction, inter-coded neighbours do not count.
    fn intra_usable(&self, idx: usize) -> bool {
        !self.pps.constrained_intra_pred || self.pic.mbs[idx].kind != Kind::Inter
    }
    fn nb_i(&self, n: usize) -> bool {
        self.nb[n].is_some_and(|i| self.intra_usable(i))
    }
    fn avail_left_i(&self) -> bool {
        self.nb_i(0)
    }
    fn avail_top_i(&self) -> bool {
        self.nb_i(1)
    }
    fn avail_topleft_i(&self) -> bool {
        self.nb_i(3)
    }
    fn avail_topright_i(&self) -> bool {
        self.nb_i(2)
    }
    fn left(&self) -> &MbInfo {
        self.nb[0].map_or(&self.cur, |i| &self.pic.mbs[i])
    }
    fn top(&self) -> &MbInfo {
        self.nb[1].map_or(&self.cur, |i| &self.pic.mbs[i])
    }

    // ---- macroblock layer ----------------------------------------------------------------------

    fn decode_mb(&mut self) -> Result<()> {
        let mut mb_type = self.read_mb_type()?;
        if self.hdr.slice_type != SliceType::I {
            let off = if self.hdr.slice_type == SliceType::P { 5 } else { 23 };
            if mb_type < off {
                return self.decode_inter_mb(mb_type);
            }
            mb_type -= off;
        }
        if mb_type == 25 {
            return self.decode_pcm();
        }
        let mut i16_mode = 0u8;
        let cbp;
        let mut ipm_syntax = [(false, 0u8); 16];
        let nxn = mb_type == 0;
        if nxn {
            if self.pps.transform_8x8 {
                self.cur.t8x8 = self.read_t8x8_flag()?;
            }
            self.cur.kind = if self.cur.t8x8 { Kind::I8x8 } else { Kind::I4x4 };
            let n = if self.cur.t8x8 { 4 } else { 16 };
            for (k, e) in ipm_syntax.iter_mut().enumerate().take(n) {
                let _ = k;
                *e = self.read_pred_mode_syntax()?;
            }
            if matches!(self.pic.cf, 1 | 2) {
                self.cur.chroma_mode = self.read_chroma_pred_mode()?;
            }
            cbp = self.read_cbp()?;
        } else if mb_type <= 24 {
            self.cur.kind = Kind::I16x16;
            let t = mb_type - 1;
            i16_mode = (t % 4) as u8;
            let chroma = if matches!(self.pic.cf, 1 | 2) { (t / 4) % 3 } else { 0 };
            cbp = (chroma << 4) | if t >= 12 { 15 } else { 0 };
            if matches!(self.pic.cf, 1 | 2) {
                self.cur.chroma_mode = self.read_chroma_pred_mode()?;
            }
        } else {
            return Err(Error::invalid_input("H.264 macroblock type is out of range for an I slice"));
        }
        self.cur.cbp = cbp as u8;
        if cbp > 0 || self.cur.kind == Kind::I16x16 {
            let dqp = self.read_qp_delta()?;
            self.qp = (self.qp + dqp + 52 + 2 * self.qp_off).rem_euclid(52 + self.qp_off) - self.qp_off;
            self.last_dqp = dqp != 0;
            self.read_residual(cbp, self.cur.kind == Kind::I16x16)?;
        } else {
            self.last_dqp = false;
        }
        if nxn {
            self.assign_pred_modes(&ipm_syntax)?;
        }
        self.reconstruct(i16_mode, cbp)?;
        Ok(())
    }

    fn read_mb_type(&mut self) -> Result<u32> {
        let (a, b) = {
            let la = self.avail_left();
            let ta = self.avail_top();
            (la && self.left().kind != Kind::I4x4 && self.left().kind != Kind::I8x8, ta && self.top().kind != Kind::I4x4 && self.top().kind != Kind::I8x8)
        };
        let p_slice = self.hdr.slice_type == SliceType::P;
        if self.hdr.slice_type == SliceType::B && matches!(self.rd, Reader::Cabac(_)) {
            return Ok(self.cabac_b_mb_type());
        }
        match &mut self.rd {
            Reader::Cavlc(r) => r.ue(),
            Reader::Cabac(c) if p_slice => {
                if c.decision(14) == 0 {
                    return Ok(if c.decision(15) == 0 {
                        if c.decision(16) == 0 {
                            0
                        } else {
                            3
                        }
                    } else if c.decision(17) == 0 {
                        2
                    } else {
                        1
                    });
                }
                // intra macroblock type with the prefix/suffix contexts
                if c.decision(17) == 0 {
                    return Ok(5);
                }
                if c.terminate() == 1 {
                    return Ok(5 + 25);
                }
                let mut t = 1;
                t += 12 * c.decision(17 + 1);
                if c.decision(17 + 2) == 1 {
                    t += 4 + 4 * c.decision(17 + 2);
                }
                t += 2 * c.decision(17 + 3);
                t += c.decision(17 + 3);
                Ok(5 + t)
            }
            Reader::Cabac(c) => {
                let inc = a as usize + b as usize;
                if c.decision(3 + inc) == 0 {
                    return Ok(0);
                }
                if c.terminate() == 1 {
                    return Ok(25);
                }
                let mut t = 1;
                t += 12 * c.decision(3 + 3);
                if c.decision(3 + 4) == 1 {
                    t += 4 + 4 * c.decision(3 + 5);
                }
                t += 2 * c.decision(3 + 6);
                t += c.decision(3 + 7);
                Ok(t)
            }
        }
    }

    fn read_t8x8_flag(&mut self) -> Result<bool> {
        let (a, b) = (self.avail_left() && self.left().t8x8, self.avail_top() && self.top().t8x8);
        match &mut self.rd {
            Reader::Cavlc(r) => r.flag(),
            Reader::Cabac(c) => Ok(c.decision(399 + a as usize + b as usize) == 1),
        }
    }

    /// prev_intra_pred_mode_flag and rem_intra_pred_mode for one block.
    fn read_pred_mode_syntax(&mut self) -> Result<(bool, u8)> {
        match &mut self.rd {
            Reader::Cavlc(r) => {
                if r.flag()? {
                    Ok((true, 0))
                } else {
                    Ok((false, r.bits(3)? as u8))
                }
            }
            Reader::Cabac(c) => {
                if c.decision(68) == 1 {
                    Ok((true, 0))
                } else {
                    let mut m = c.decision(69);
                    m |= c.decision(69) << 1;
                    m |= c.decision(69) << 2;
                    Ok((false, m as u8))
                }
            }
        }
    }

    fn read_chroma_pred_mode(&mut self) -> Result<u8> {
        let cond = |m: &MbInfo| m.kind != Kind::IPcm && m.chroma_mode != 0;
        let (a, b) = (self.avail_left() && cond(self.left()), self.avail_top() && cond(self.top()));
        let mode = match &mut self.rd {
            Reader::Cavlc(r) => r.ue()?,
            Reader::Cabac(c) => {
                if c.decision(64 + a as usize + b as usize) == 0 {
                    0
                } else if c.decision(64 + 3) == 0 {
                    1
                } else if c.decision(64 + 3) == 0 {
                    2
                } else {
                    3
                }
            }
        };
        if mode > 3 {
            return Err(Error::invalid_input("H.264 intra chroma prediction mode is out of range"));
        }
        Ok(mode as u8)
    }

    fn read_cbp(&mut self) -> Result<u32> {
        let gray = matches!(self.pic.cf, 0 | 3);
        match &mut self.rd {
            Reader::Cavlc(r) => {
                let k = r.ue()?;
                if k > if gray { 15 } else { 47 } {
                    return Err(Error::invalid_input("H.264 coded_block_pattern code is out of range"));
                }
                Ok(if gray { GOLOMB_TO_INTRA4X4_CBP_GRAY[k as usize] } else { GOLOMB_TO_INTRA4X4_CBP[k as usize] } as u32)
            }
            Reader::Cabac(_) => {
                let (la, ta) = (self.avail_left(), self.avail_top());
                let (lcbp, tcbp) = (if la { self.left().cbp } else { 0 }, if ta { self.top().cbp } else { 0 });
                let (lpcm, tpcm) = (la && self.left().kind == Kind::IPcm, ta && self.top().kind == Kind::IPcm);
                // condTermFlag of the 8x8 block next to the luma sample (x, y) outside the
                // macroblock: 1 only for an available, non-PCM neighbour whose bit is clear
                let ext = |this: &Self, x: i32, y: i32| -> bool {
                    if this.mbaff {
                        return this.locate(x, y, 16, 16).is_some_and(|(i, xw, yw)| {
                            let m = &this.pic.mbs[i];
                            m.kind != Kind::IPcm && (m.cbp >> ((yw >> 3) * 2 + (xw >> 3))) & 1 == 0
                        });
                    }
                    if x < 0 {
                        la && !lpcm && (lcbp >> ((y >> 3) * 2 + 1)) & 1 == 0
                    } else {
                        ta && !tpcm && (tcbp >> (2 + (x >> 3))) & 1 == 0
                    }
                };
                let (ea, eb) = ([ext(self, -1, 0), ext(self, -1, 8)], [ext(self, 0, -1), ext(self, 8, -1)]);
                let Reader::Cabac(c) = &mut self.rd else { unreachable!() };
                let mut luma = 0u32;
                for b8 in 0..4usize {
                    let cond_a = if b8 & 1 == 1 { (luma >> (b8 - 1)) & 1 == 0 } else { ea[b8 >> 1] };
                    let cond_b = if b8 >= 2 { (luma >> (b8 - 2)) & 1 == 0 } else { eb[b8] };
                    let bit = c.decision(73 + cond_a as usize + 2 * cond_b as usize);
                    luma |= bit << b8;
                }
                let lc = (lcbp >> 4) as u32;
                let tc = (tcbp >> 4) as u32;
                let ca = la && (lpcm || lc != 0);
                let cb = ta && (tpcm || tc != 0);
                let mut chroma = 0;
                if !gray && c.decision(77 + ca as usize + 2 * cb as usize) == 1 {
                    let ca2 = la && (lpcm || lc == 2);
                    let cb2 = ta && (tpcm || tc == 2);
                    chroma = 1 + c.decision(77 + 4 + ca2 as usize + 2 * cb2 as usize);
                }
                Ok(luma | (chroma << 4))
            }
        }
    }

    fn read_qp_delta(&mut self) -> Result<i32> {
        let prev = self.last_dqp;
        match &mut self.rd {
            Reader::Cavlc(r) => {
                let v = r.se()?;
                if !(-(26 + self.qp_off / 2)..=25 + self.qp_off / 2).contains(&v) {
                    return Err(Error::invalid_input("H.264 mb_qp_delta is out of range"));
                }
                Ok(v)
            }
            Reader::Cabac(c) => {
                let mut k = 0;
                let mut ctx = 60 + prev as usize;
                while c.decision(ctx) == 1 {
                    k += 1;
                    ctx = if k == 1 { 62 } else { 63 };
                    if k > 104 {
                        return Err(Error::invalid_input("H.264 mb_qp_delta is too large"));
                    }
                }
                Ok(if k % 2 == 1 { (k + 1) / 2 } else { -(k / 2) })
            }
        }
    }

    fn decode_pcm(&mut self) -> Result<()> {
        self.cur.kind = Kind::IPcm;
        self.cur.nnz = [16; 48];
        self.cur.cbf_dc = 7;
        self.cur.cbp = 0x2F;
        self.last_dqp = false;
        let mut samples = [0u16; 768];
        let nsamples = 256 + 2 * [0, 64, 128, 256][self.pic.cf as usize];
        let bd = self.bd;
        match &mut self.rd {
            Reader::Cavlc(r) => {
                r.align();
                for s in samples[..nsamples].iter_mut() {
                    *s = r.bits(bd)? as u16;
                }
            }
            Reader::Cabac(c) => {
                let start = c.pcm_byte_pos();
                let len = nsamples * bd as usize / 8;
                let d = c.data();
                let src = d.get(start..start + len).ok_or_else(|| Error::invalid_input("H.264 I_PCM samples are cut short"))?;
                let mut r = BitReader::new(src);
                for s in samples[..nsamples].iter_mut() {
                    *s = r.bits(bd)? as u16;
                }
                c.restart_at(start + len);
            }
        }
        let (org0, rs0, org1, rs1) = (self.org[0], self.rs[0], self.org[1], self.rs[1]);
        let (cw, chh) = (self.pic.cw, self.pic.ch);
        if self.use_u8 {
            {
                let pl0 = self.plane8_mut(0);
                for y in 0..16 {
                    let o = org0 + y * rs0;
                    for x in 0..16 {
                        pl0[o + x] = samples[y * 16 + x] as u8;
                    }
                }
            }
            if self.pic.cf != 0 {
                for c in 0..2 {
                    let plc = self.plane8_mut(1 + c);
                    for y in 0..chh {
                        let o = org1 + y * rs1;
                        let s = 256 + c * chh * cw + y * cw;
                        for x in 0..cw {
                            plc[o + x] = samples[s + x] as u8;
                        }
                    }
                }
            }
            return Ok(());
        }
        {
            let pl0 = self.plane_mut(0);
            for y in 0..16 {
                let o = org0 + y * rs0;
                pl0[o..o + 16].copy_from_slice(&samples[y * 16..y * 16 + 16]);
            }
        }
        if self.pic.cf != 0 {
            for c in 0..2 {
                let plc = self.plane_mut(1 + c);
                for y in 0..chh {
                    let o = org1 + y * rs1;
                    let s = 256 + c * chh * cw + y * cw;
                    plc[o..o + cw].copy_from_slice(&samples[s..s + cw]);
                }
            }
        }
        Ok(())
    }

    // ---- inter macroblocks ---------------------------------------------------------------------------

    /// Reference index and motion vector of the 4x4 block at (x, y) relative to the current
    /// macroblock (in 4x4 units, possibly outside it). None when the block is not available.
    /// `diag` asks for the block above left of block (x + 1, y + 1), which in MBAFF frames is not
    /// always the one left of block (x + 1, y).
    fn nb_motion(&self, l: usize, x: i32, y: i32, diag: bool) -> Option<(i8, [i16; 2])> {
        if self.mbaff && (x < 0 || y < 0 || x >= 4) {
            return self.nb_motion_mbaff(l, x, y, diag);
        }
        let w = self.pic.mb_w;
        let (mbx, mby) = (self.mbx as i32, self.mby as i32);
        let (dx, dy, bx, by) = match (x < 0, x >= 4, y < 0) {
            (true, _, true) => (-1, -1, 3, 3),
            (true, _, false) => (-1, 0, 3, y),
            (_, true, true) => (1, -1, 0, 3),
            (_, true, false) => return None,
            (_, _, true) => (0, -1, x, 3),
            _ => {
                if self.done[l] & (1 << (y * 4 + x)) == 0 {
                    return None;
                }
                let b8 = ((y >> 1) * 2 + (x >> 1)) as usize;
                return Some((self.cur.ref_idx[l][b8], self.cur.mv[l][(y * 4 + x) as usize]));
            }
        };
        let (nx, ny) = (mbx + dx, mby + dy);
        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= self.pic.mb_h as i32 {
            return None;
        }
        let m = &self.pic.mbs[self.mb_slot(nx as usize, ny as usize)];
        if m.slice != self.slice_id {
            return None;
        }
        let b8 = ((by >> 1) * 2 + (bx >> 1)) as usize;
        if m.kind != Kind::Inter {
            return Some((-1, [0, 0]));
        }
        Some((m.ref_idx[l][b8], m.mv[l][(by * 4 + bx) as usize]))
    }

    /// `nb_motion` outside the macroblock in an MBAFF frame. A field neighbour of a frame
    /// macroblock or the other way round has its reference index and vertical vector rescaled
    /// (8.4.1.3.1), as FFmpeg does.
    fn nb_motion_mbaff(&self, l: usize, x: i32, y: i32, diag: bool) -> Option<(i8, [i16; 2])> {
        let xs = if x < 0 { -1 } else { x * 4 };
        let ys = if y < 0 {
            -1
        } else if diag {
            y * 4 + 3
        } else {
            y * 4
        };
        let (i, xw, yw) = self.locate(xs, ys, 16, 16)?;
        let m = &self.pic.mbs[i];
        if m.kind != Kind::Inter {
            return Some((-1, [0, 0]));
        }
        let (bx, by) = ((xw >> 2) as usize, (yw >> 2) as usize);
        let (mut r, mut mv) = (m.ref_idx[l][(by >> 1) * 2 + (bx >> 1)], m.mv[l][by * 4 + bx]);
        if r >= 0 && m.field != self.field {
            if self.field {
                r *= 2;
                mv[1] /= 2;
            } else {
                r >>= 1;
                mv[1] = mv[1].wrapping_mul(2);
            }
        }
        Some((r, mv))
    }

    /// Motion vector prediction for a partition (8.4.1.3). `dir`: 0 median, 1 = 16x8 partition,
    /// 2 = 8x16 partition.
    fn pred_mv(&self, l: usize, bx: i32, by: i32, w: i32, dir: u8, refi: i8) -> [i16; 2] {
        let a = self.nb_motion(l, bx - 1, by, false);
        let b = self.nb_motion(l, bx, by - 1, false);
        let c = self.nb_motion(l, bx + w, by - 1, false).or_else(|| self.nb_motion(l, bx - 1, by - 1, true));
        let r = |n: Option<(i8, [i16; 2])>| n.map(|v| v.0).unwrap_or(-1);
        let mv = |n: Option<(i8, [i16; 2])>| n.map(|v| v.1).unwrap_or([0, 0]);
        match dir {
            1 => {
                if by == 0 && r(b) == refi {
                    return mv(b);
                }
                if by != 0 && r(a) == refi {
                    return mv(a);
                }
            }
            2 => {
                if bx == 0 && r(a) == refi {
                    return mv(a);
                }
                if bx != 0 && r(c) == refi {
                    return mv(c);
                }
            }
            _ => {}
        }
        if b.is_none() && c.is_none() && a.is_some() {
            return mv(a);
        }
        let (ra, rb, rc) = (r(a) == refi, r(b) == refi, r(c) == refi);
        match (ra as u8 + rb as u8 + rc as u8, ra, rb) {
            (1, true, _) => mv(a),
            (1, _, true) => mv(b),
            (1, _, _) => mv(c),
            _ => {
                let (ma, mb, mc) = (mv(a), mv(b), mv(c));
                let med = |p: i16, q: i16, s: i16| p.max(q).min(p.min(q).max(s));
                [med(ma[0], mb[0], mc[0]), med(ma[1], mb[1], mc[1])]
            }
        }
    }

    fn set_motion(&mut self, l: usize, bx: usize, by: usize, w: usize, h: usize, mv: [i16; 2]) {
        for y in by..by + h {
            for x in bx..bx + w {
                self.cur.mv[l][y * 4 + x] = mv;
                self.done[l] |= 1 << (y * 4 + x);
            }
        }
    }

    fn mark_done(&mut self, l: usize, bx: usize, by: usize, w: usize, h: usize) {
        for y in by..by + h {
            for x in bx..bx + w {
                self.done[l] |= 1 << (y * 4 + x);
            }
        }
    }

    fn set_ref(&mut self, l: usize, bx: usize, by: usize, w: usize, h: usize, r: i8) {
        for y in (by..by + h).step_by(2) {
            for x in (bx..bx + w).step_by(2) {
                self.cur.ref_idx[l][(y >> 1) * 2 + (x >> 1)] = r;
            }
        }
    }

    /// Resolves each 8x8 block's reference index to the identity of its picture.
    fn resolve_refs(&mut self) -> Result<()> {
        for l in 0..2 {
            for b8 in 0..4 {
                let r = self.cur.ref_idx[l][b8];
                if r < 0 {
                    continue;
                }
                // the picture's id and which of it is used: 3 the frame, 1 its top field, 2 its
                // bottom field (a field macroblock's index names a field: its frame is index / 2,
                // an even index the field of its own parity)
                let (fi, part) = if self.field { ((r >> 1) as usize, 1 + ((self.mby as i32 & 1) ^ (r as i32 & 1))) } else { (r as usize, 3) };
                match self.refs[l].get(fi) {
                    Some(Some(e)) => self.cur.ref_id[l][b8] = (e.pic.id << 2) | part,
                    _ => return Err(Error::invalid_input("H.264 macroblock refers to a reference picture that is not available")),
                }
            }
        }
        Ok(())
    }

    // ---- direct prediction (8.4.1.2) ---------------------------------------------------------------

    /// Motion of the co-located block in RefPicList1[0] for the 4x4 block (bx, by):
    /// (reference index in the co-located picture's own list, vector, id of the picture it names).
    fn col_block(&self, m: Option<&ColMb>, bx: usize, by: usize) -> Option<(i8, [i16; 2], i32)> {
        let m = m?;
        let (cx, cy) = if self.sps.direct_8x8_inference { ((bx >> 1) * 3, (by >> 1) * 3) } else { (bx, by) };
        if !m.inter {
            return None;
        }
        let b8 = (cy >> 1) * 2 + (cx >> 1);
        if m.ref_idx[b8] >= 0 {
            return Some((m.ref_idx[b8], m.mv[cy * 4 + cx], m.ref_id[b8]));
        }
        None
    }

    /// In an MBAFF frame (where direct_8x8_inference_flag is 1): the motion of the co-located
    /// block of 8x8 block (x8, y8), as `col_block` gives it, and whether it comes from a field
    /// macroblock. A frame macroblock over a field pair reads the field nearer in order; a field
    /// macroblock over a frame pair reads the pair's top macroblock for its upper 8x8 blocks and
    /// the bottom one for the lower ones (8.4.1.2.1, as FFmpeg's h264_direct.c).
    fn col_mbaff(&self, x8: usize, y8: usize) -> Result<Option<(i8, [i16; 2], i32, bool)>> {
        let Some(Some(e)) = self.refs[1].first() else {
            return Err(Error::invalid_input("H.264 direct prediction needs a picture in reference list 1"));
        };
        let w = self.pic.mb_w;
        let top = (self.mby & !1) * w + self.mbx;
        let Some(m0) = e.pic.data.mb(self.idx()) else { return Ok(None) };
        let (m, b8, b4) = if m0.field && !self.field {
            let cur = self.cur_poc as i64;
            let fp = e.pic.field_poc;
            let parity = ((fp[0] as i64 - cur).abs() >= (fp[1] as i64 - cur).abs()) as usize;
            let bot = self.mby & 1;
            (e.pic.data.mb(top + parity * w), bot * 2 + x8, (2 * bot + y8) * 4 + 3 * x8)
        } else if !m0.field && self.field {
            (e.pic.data.mb(top + y8 * w), y8 * 2 + x8, 2 * y8 * 4 + 3 * x8)
        } else {
            (Some(m0), y8 * 2 + x8, 3 * y8 * 4 + 3 * x8)
        };
        let Some(m) = m else { return Ok(None) };
        if !m.inter {
            return Ok(None);
        }
        if m.ref_idx[b8] >= 0 {
            return Ok(Some((m.ref_idx[b8], m.mv[b4], m.ref_id[b8], m.field)));
        }
        Ok(None)
    }

    fn direct(&self) -> Result<Direct> {
        if self.hdr.direct_spatial_mv_pred {
            self.direct_spatial()
        } else if self.mbaff {
            self.direct_temporal_mbaff()
        } else {
            self.direct_temporal()
        }
    }

    fn direct_spatial(&self) -> Result<Direct> {
        let mut refs = [-1i8; 2];
        for (l, rf) in refs.iter_mut().enumerate() {
            let a = self.nb_motion(l, -1, 0, false);
            let b = self.nb_motion(l, 0, -1, false);
            let c = self.nb_motion(l, 4, -1, false).or_else(|| self.nb_motion(l, -1, -1, true));
            let r = |n: Option<(i8, [i16; 2])>| n.map_or(-1, |v| v.0);
            let minpos = |x: i8, y: i8| if x >= 0 && y >= 0 { x.min(y) } else { x.max(y) };
            *rf = minpos(r(a), minpos(r(b), r(c)));
        }
        let mut d = Direct { ref_idx: [[-1; 4]; 2], mv: [[[0; 2]; 16]; 2] };
        if refs[0] < 0 && refs[1] < 0 {
            d.ref_idx = [[0; 4]; 2];
            // still need the co-located picture to exist for a conforming stream
            return Ok(d);
        }
        for l in 0..2 {
            if refs[l] >= 0 {
                d.ref_idx[l] = [refs[l]; 4];
                let mv = self.pred_mv(l, 0, 0, 4, 0, refs[l]);
                d.mv[l] = [mv; 16];
            }
        }
        let col_ref = self.refs[1].first().and_then(Option::as_ref).filter(|e| !e.long);
        let Some(col_ref) = col_ref.filter(|_| refs.contains(&0)) else { return Ok(d) };
        if self.mbaff {
            for i8 in 0..4usize {
                let (x8, y8) = (i8 & 1, i8 >> 1);
                if let Some((r, mv, _, _)) = self.col_mbaff(x8, y8)? {
                    if r == 0 && mv[0].abs() <= 1 && mv[1].abs() <= 1 {
                        for l in 0..2 {
                            if refs[l] == 0 {
                                for j in 0..4 {
                                    d.mv[l][(y8 * 2 + (j >> 1)) * 4 + x8 * 2 + (j & 1)] = [0, 0];
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // All subblocks read the same published macroblock. With direct 8x8
            // inference its motion applies to the whole 8x8 block.
            let col = col_ref.pic.data.mb(self.idx());
            let step = if self.sps.direct_8x8_inference { 2 } else { 1 };
            for by in (0..4).step_by(step) {
                for bx in (0..4).step_by(step) {
                    if let Some((r, mv, _)) = self.col_block(col, bx, by) {
                        if r == 0 && mv[0].abs() <= 1 && mv[1].abs() <= 1 {
                            for l in 0..2 {
                                if refs[l] == 0 {
                                    for y in by..by + step {
                                        d.mv[l][y * 4 + bx..][..step].fill([0, 0]);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(d)
    }

    fn direct_temporal(&self) -> Result<Direct> {
        let Some(Some(e1)) = self.refs[1].first() else {
            return Err(Error::invalid_input("H.264 direct prediction needs a picture in reference list 1"));
        };
        let macroblock = e1.pic.data.mb(self.idx());
        let mut d = Direct { ref_idx: [[0; 4]; 2], mv: [[[0; 2]; 16]; 2] };
        for i8 in 0..4usize {
            let (bx0, by0) = ((i8 & 1) * 2, (i8 >> 1) * 2);
            let col = self.col_block(macroblock, bx0, by0);
            let ref0 = match col {
                Some((_, _, id)) => match self.refs[0].iter().position(|r| matches!(r, Some(e) if e.pic.id == id >> 2)) {
                    Some(p) => p,
                    None => return Err(Error::invalid_input("H.264 temporal direct prediction names a picture that is not in reference list 0")),
                },
                None => 0,
            };
            let Some(Some(e0)) = self.refs[0].get(ref0) else {
                return Err(Error::invalid_input("H.264 temporal direct prediction needs a picture in reference list 0"));
            };
            d.ref_idx[0][i8] = ref0 as i8;
            d.ref_idx[1][i8] = 0;
            let tb = (self.cur_poc - e0.pic.poc).clamp(-128, 127);
            let td = (e1.pic.poc - e0.pic.poc).clamp(-128, 127);
            let scale = if e0.long || td == 0 {
                None
            } else {
                let tx = (16384 + (td / 2).abs()) / td;
                Some(((tb * tx + 32) >> 6).clamp(-1024, 1023))
            };
            for j in 0..4usize {
                let (bx, by) = (bx0 + (j & 1), by0 + (j >> 1));
                let block = if self.sps.direct_8x8_inference { col } else { self.col_block(macroblock, bx, by) };
                let mvcol = block.map_or([0, 0], |(_, mv, _)| mv);
                let (m0, m1) = if let Some(dsf) = scale {
                    let s = |v: i16| ((dsf * v as i32 + 128) >> 8) as i16;
                    let m0 = [s(mvcol[0]), s(mvcol[1])];
                    (m0, [m0[0].wrapping_sub(mvcol[0]), m0[1].wrapping_sub(mvcol[1])])
                } else {
                    (mvcol, [0, 0])
                };
                d.mv[0][by * 4 + bx] = m0;
                d.mv[1][by * 4 + bx] = m1;
            }
        }
        Ok(d)
    }

    /// Temporal direct prediction in an MBAFF frame, per 8x8 block: field macroblocks scale by
    /// the order counts of fields, and a vector from a co-located macroblock of the other kind
    /// has its vertical part doubled or halved.
    fn direct_temporal_mbaff(&self) -> Result<Direct> {
        let Some(Some(e1)) = self.refs[1].first() else {
            return Err(Error::invalid_input("H.264 direct prediction needs a picture in reference list 1"));
        };
        let cp = self.mby & 1;
        let mut d = Direct { ref_idx: [[0; 4]; 2], mv: [[[0; 2]; 16]; 2] };
        for i8 in 0..4usize {
            let (x8, y8) = (i8 & 1, i8 >> 1);
            let Some((_, mvcol, id, cfield)) = self.col_mbaff(x8, y8)? else { continue };
            let Some(j) = self.refs[0].iter().position(|r| matches!(r, Some(e) if e.pic.id == id >> 2)) else {
                return Err(Error::invalid_input("H.264 temporal direct prediction names a picture that is not in reference list 0"));
            };
            let Some(Some(e0)) = self.refs[0].get(j) else { unreachable!() };
            let (ref0, poc0, poc1, cur) = if self.field {
                // the field the co-located block used, or the one of the current parity of the
                // frame a frame macroblock used
                let par = if cfield && id & 3 != 3 { ((id & 3) - 1) as usize } else { cp };
                (2 * j + (par != cp) as usize, e0.pic.field_poc[par], e1.pic.field_poc[cp], self.cur_field_poc[cp])
            } else {
                (j, e0.pic.poc, e1.pic.poc, self.cur_poc)
            };
            let my_col = if cfield == self.field {
                mvcol[1]
            } else if self.field {
                mvcol[1] / 2
            } else {
                mvcol[1].wrapping_mul(2)
            };
            let td = (poc1 - poc0).clamp(-128, 127);
            let scale = if e0.long || td == 0 {
                256
            } else {
                let tb = (cur - poc0).clamp(-128, 127);
                let tx = (16384 + (td / 2).abs()) / td;
                ((tb * tx + 32) >> 6).clamp(-1024, 1023)
            };
            let m0 = [((scale * mvcol[0] as i32 + 128) >> 8) as i16, ((scale * my_col as i32 + 128) >> 8) as i16];
            let m1 = [m0[0].wrapping_sub(mvcol[0]), m0[1].wrapping_sub(my_col)];
            d.ref_idx[0][i8] = ref0 as i8;
            for jj in 0..4 {
                let k = (y8 * 2 + (jj >> 1)) * 4 + x8 * 2 + (jj & 1);
                d.mv[0][k] = m0;
                d.mv[1][k] = m1;
            }
        }
        Ok(d)
    }

    /// Copies the derived direct motion of the 8x8 blocks in `mask` into the macroblock.
    fn put_direct(&mut self, d: &Direct, mask: u8) {
        for i8 in 0..4usize {
            if mask & (1 << i8) == 0 {
                continue;
            }
            let (bx0, by0) = ((i8 & 1) * 2, (i8 >> 1) * 2);
            for l in 0..2 {
                self.cur.ref_idx[l][i8] = d.ref_idx[l][i8];
                for j in 0..4usize {
                    let i = (by0 + (j >> 1)) * 4 + bx0 + (j & 1);
                    self.cur.mv[l][i] = if d.ref_idx[l][i8] >= 0 { d.mv[l][i] } else { [0, 0] };
                }
            }
        }
    }

    // ---- CABAC syntax elements of inter macroblocks --------------------------------------------------

    fn read_skip_flag(&mut self) -> bool {
        let a = self.avail_left() && !self.left().skip;
        let b = self.avail_top() && !self.top().skip;
        let base = if self.hdr.slice_type == SliceType::B { 24 } else { 11 };
        let Reader::Cabac(c) = &mut self.rd else { unreachable!() };
        c.decision(base + a as usize + b as usize) == 1
    }

    /// Whether the neighbouring partition at (x, y) (4x4 units, outside or inside the current
    /// macroblock) uses a reference index above zero in list `l` (CABAC ref_idx context).
    fn nb_ref_gt0(&self, l: usize, x: i32, y: i32) -> bool {
        if self.mbaff && (x < 0 || y < 0) {
            let Some((i, xw, yw)) = self.locate(if x < 0 { -1 } else { x * 4 }, if y < 0 { -1 } else { y * 4 }, 16, 16) else { return false };
            let m = &self.pic.mbs[i];
            let b8 = ((yw >> 3) * 2 + (xw >> 3)) as usize;
            // a field neighbour's index counts fields: 0 and 1 name the frame a frame macroblock's 0 does
            let r = m.ref_idx[l][b8] >> (m.field && !self.field) as u8;
            return m.kind == Kind::Inter && m.direct8 & (1 << b8) == 0 && r > 0;
        }
        let (m, bx, by) = if x < 0 {
            if !self.avail_left() {
                return false;
            }
            (self.left(), 3, y)
        } else if y < 0 {
            if !self.avail_top() {
                return false;
            }
            (self.top(), x, 3)
        } else {
            (&self.cur, x, y)
        };
        let b8 = ((by >> 1) * 2 + (bx >> 1)) as usize;
        m.kind == Kind::Inter && m.direct8 & (1 << b8) == 0 && m.ref_idx[l][b8] > 0
    }

    /// Sum of the absolute mvd values of the neighbours (CABAC mvd context).
    fn nb_mvd(&self, l: usize, x: i32, y: i32, comp: usize) -> u32 {
        if self.mbaff && (x < 0 || y < 0) {
            let Some((i, xw, yw)) = self.locate(if x < 0 { -1 } else { x * 4 }, if y < 0 { -1 } else { y * 4 }, 16, 16) else { return 0 };
            let m = &self.pic.mbs[i];
            let v = m.mvd[l][((yw >> 2) * 4 + (xw >> 2)) as usize][comp] as u32;
            // vertical differences of field and frame neighbours are in each other's units
            return match (comp == 1 && m.field != self.field, self.field) {
                (true, true) => v >> 1,
                (true, false) => v << 1,
                _ => v,
            };
        }
        let (m, bx, by) = if x < 0 {
            if !self.avail_left() {
                return 0;
            }
            (self.left(), 3, y)
        } else if y < 0 {
            if !self.avail_top() {
                return 0;
            }
            (self.top(), x, 3)
        } else {
            (&self.cur, x, y)
        };
        m.mvd[l][(by * 4 + bx) as usize][comp] as u32
    }

    fn cabac_ref_idx(&mut self, l: usize, bx: usize, by: usize, max: u32) -> Result<i8> {
        let a = self.nb_ref_gt0(l, bx as i32 - 1, by as i32);
        let b = self.nb_ref_gt0(l, bx as i32, by as i32 - 1);
        let Reader::Cabac(c) = &mut self.rd else { unreachable!() };
        let mut v = 0u32;
        let mut ctx = 54 + a as usize + 2 * b as usize;
        while c.decision(ctx) == 1 {
            v += 1;
            ctx = if v == 1 { 54 + 4 } else { 54 + 5 };
            if v > max {
                return Err(Error::invalid_input("H.264 reference index is out of range"));
            }
        }
        Ok(v as i8)
    }

    fn cabac_mvd_comp(&mut self, l: usize, bx: usize, by: usize, comp: usize) -> Result<i32> {
        let sum = self.nb_mvd(l, bx as i32 - 1, by as i32, comp) + self.nb_mvd(l, bx as i32, by as i32 - 1, comp);
        let base = if comp == 0 { 40 } else { 47 };
        let Reader::Cabac(c) = &mut self.rd else { unreachable!() };
        let inc = if sum < 3 {
            0
        } else if sum > 32 {
            2
        } else {
            1
        };
        if c.decision(base + inc) == 0 {
            return Ok(0);
        }
        let mut v = 1i32;
        let mut ctx = base + 3;
        while v < 9 && c.decision(ctx) == 1 {
            v += 1;
            if ctx < base + 6 {
                ctx += 1;
            }
        }
        if v >= 9 {
            let mut k = 3;
            while c.bypass() == 1 {
                v += 1 << k;
                k += 1;
                if k > 24 {
                    return Err(Error::invalid_input("H.264 CABAC mvd is too long"));
                }
            }
            v += c.bypass_bits(k) as i32;
        }
        Ok(if c.bypass() == 1 { -v } else { v })
    }

    /// B-slice macroblock type bins (9.3.2.5); returns the CAVLC numbering (23 and up: intra).
    fn cabac_b_mb_type(&mut self) -> u32 {
        let a = self.avail_left() && !self.left().bdirect;
        let b = self.avail_top() && !self.top().bdirect;
        let Reader::Cabac(c) = &mut self.rd else { unreachable!() };
        if c.decision(27 + a as usize + b as usize) == 0 {
            return 0;
        }
        if c.decision(27 + 3) == 0 {
            return 1 + c.decision(27 + 5);
        }
        let mut bits = c.decision(27 + 4) << 3;
        bits |= c.decision(27 + 5) << 2;
        bits |= c.decision(27 + 5) << 1;
        bits |= c.decision(27 + 5);
        match bits {
            0..=7 => bits + 3,
            13 => {
                // intra macroblock type with the suffix contexts
                if c.decision(32) == 0 {
                    return 23;
                }
                if c.terminate() == 1 {
                    return 23 + 25;
                }
                let mut t = 1;
                t += 12 * c.decision(32 + 1);
                if c.decision(32 + 2) == 1 {
                    t += 4 + 4 * c.decision(32 + 2);
                }
                t += 2 * c.decision(32 + 3);
                t += c.decision(32 + 3);
                23 + t
            }
            14 => 11,
            15 => 22,
            _ => ((bits << 1) | c.decision(27 + 5)) - 4,
        }
    }

    fn cabac_b_sub_type(&mut self) -> u32 {
        let Reader::Cabac(c) = &mut self.rd else { unreachable!() };
        if c.decision(36) == 0 {
            return 0;
        }
        if c.decision(37) == 0 {
            return 1 + c.decision(39);
        }
        let mut t = 3;
        if c.decision(38) == 1 {
            if c.decision(39) == 1 {
                return 11 + c.decision(39);
            }
            t += 4;
        }
        t += 2 * c.decision(39);
        t += c.decision(39);
        t
    }

    // ---- inter macroblock syntax ---------------------------------------------------------------------

    fn decode_skip(&mut self) -> Result<()> {
        self.cur.kind = Kind::Inter;
        self.cur.skip = true;
        self.last_dqp = false;
        if self.hdr.slice_type == SliceType::B {
            self.cur.bdirect = true;
            self.cur.direct8 = 0xF;
            let d = self.direct()?;
            self.put_direct(&d, 0xF);
        } else {
            // P_Skip motion (8.4.1.1)
            let a = self.nb_motion(0, -1, 0, false);
            let b = self.nb_motion(0, 0, -1, false);
            let still = |n: Option<(i8, [i16; 2])>| n.is_some_and(|v| v.0 == 0 && v.1 == [0, 0]);
            let mv = if a.is_none() || b.is_none() || still(a) || still(b) { [0, 0] } else { self.pred_mv(0, 0, 0, 4, 0, 0) };
            self.set_ref(0, 0, 0, 4, 4, 0);
            self.set_motion(0, 0, 0, 4, 4, mv);
            self.cur.uniform_mv = true;
            self.resolve_refs()?;
            return self.mc_block(0, 0, 4, 4);
        }
        self.resolve_refs()?;
        self.mc_mb()
    }

    fn read_ref_idx(&mut self, l: usize, bx: usize, by: usize, max: u32) -> Result<i8> {
        if max == 0 {
            return Ok(0);
        }
        if matches!(self.rd, Reader::Cabac(_)) {
            return self.cabac_ref_idx(l, bx, by, max);
        }
        let Reader::Cavlc(r) = &mut self.rd else { unreachable!() };
        let v = r.te(max)?;
        if v > max {
            return Err(Error::invalid_input("H.264 reference index is out of range"));
        }
        Ok(v as i8)
    }

    fn read_mvd(&mut self, l: usize, bx: usize, by: usize) -> Result<[i32; 2]> {
        if let Reader::Cavlc(r) = &mut self.rd {
            return Ok([r.se()?, r.se()?]);
        }
        Ok([self.cabac_mvd_comp(l, bx, by, 0)?, self.cabac_mvd_comp(l, bx, by, 1)?])
    }

    fn read_partition_mv(&mut self, l: usize, bx: usize, by: usize, w: usize, h: usize, dir: u8) -> Result<()> {
        let refi = self.cur.ref_idx[l][(by >> 1) * 2 + (bx >> 1)];
        let p = self.pred_mv(l, bx as i32, by as i32, w as i32, dir, refi);
        let d = self.read_mvd(l, bx, by)?;
        // FFmpeg keeps up to 70, which matters once a field neighbour's value is halved
        let clip = |v: i32| v.unsigned_abs().min(70) as u8;
        for y in by..by + h {
            for x in bx..bx + w {
                self.cur.mvd[l][y * 4 + x] = [clip(d[0]), clip(d[1])];
            }
        }
        let mv = [(p[0] as i32 + d[0]) as i16, (p[1] as i32 + d[1]) as i16];
        self.set_motion(l, bx, by, w, h, mv);
        Ok(())
    }

    fn read_sub_type(&mut self, b: bool) -> Result<u32> {
        let t = if b && matches!(self.rd, Reader::Cabac(_)) {
            self.cabac_b_sub_type()
        } else {
            self.sub_type_basic()?
        };
        if t > if b { 12 } else { 3 } {
            return Err(Error::invalid_input("H.264 sub-macroblock type is out of range"));
        }
        Ok(t)
    }

    fn sub_type_basic(&mut self) -> Result<u32> {
        let t = match &mut self.rd {
            Reader::Cavlc(r) => r.ue()?,
            Reader::Cabac(c) => {
                if c.decision(21) == 1 {
                    0
                } else if c.decision(22) == 0 {
                    1
                } else if c.decision(23) == 1 {
                    2
                } else {
                    3
                }
            }
        };
        Ok(t)
    }

    fn decode_inter_mb(&mut self, t: u32) -> Result<()> {
        self.cur.kind = Kind::Inter;
        let b = self.hdr.slice_type == SliceType::B;
        // a field macroblock chooses among the fields of the frames in the lists
        let nref = |l: usize| self.hdr.num_ref_idx_active[l] << self.field as u32;
        let maxr = [nref(0).saturating_sub(1), nref(1).saturating_sub(1)];
        // (bx, by, w, h, list mask) where bit 0 is list 0 and bit 1 list 1
        let mut ref_parts: Parts<(usize, usize, usize, usize, u8), 4> = Parts::new((0, 0, 0, 0, 0));
        // (bx, by, w, h, list mask, prediction direction, direct)
        let mut mv_parts: Parts<MvPart, 16> = Parts::new((0, 0, 0, 0, 0, 0, false));
        let mut direct_mask = 0u8;
        let mut sub8_ok = true;
        let mut ref0 = false;
        if !b {
            match t {
                0 => {
                    ref_parts.push((0, 0, 4, 4, 1));
                    mv_parts.push((0, 0, 4, 4, 1, 0, false));
                }
                1 => {
                    ref_parts.extend([(0, 0, 4, 2, 1), (0, 2, 4, 2, 1)]);
                    mv_parts.extend([(0, 0, 4, 2, 1, 1, false), (0, 2, 4, 2, 1, 1, false)]);
                }
                2 => {
                    ref_parts.extend([(0, 0, 2, 4, 1), (2, 0, 2, 4, 1)]);
                    mv_parts.extend([(0, 0, 2, 4, 1, 2, false), (2, 0, 2, 4, 1, 2, false)]);
                }
                _ => {
                    ref0 = t == 4;
                    let mut sub = [0u32; 4];
                    for s in sub.iter_mut() {
                        *s = self.read_sub_type(false)?;
                        sub8_ok &= *s == 0;
                    }
                    for (i, &s) in sub.iter().enumerate() {
                        let (x0, y0) = ((i & 1) * 2, (i >> 1) * 2);
                        ref_parts.push((x0, y0, 2, 2, 1));
                        sub_parts(&mut mv_parts, x0, y0, 1, s as usize);
                    }
                }
            }
        } else if t == 0 {
            direct_mask = 0xF;
            self.cur.bdirect = true;
        } else if t <= 3 {
            ref_parts.push((0, 0, 4, 4, t as u8));
            mv_parts.push((0, 0, 4, 4, t as u8, 0, false));
        } else if t < 22 {
            let idx = t - 4;
            let masks: [(u8, u8); 9] = [(1, 1), (2, 2), (1, 2), (2, 1), (1, 3), (2, 3), (3, 1), (3, 2), (3, 3)];
            let (m0, m1) = masks[(idx / 2) as usize];
            if idx.is_multiple_of(2) {
                ref_parts.extend([(0, 0, 4, 2, m0), (0, 2, 4, 2, m1)]);
                mv_parts.extend([(0, 0, 4, 2, m0, 1, false), (0, 2, 4, 2, m1, 1, false)]);
            } else {
                ref_parts.extend([(0, 0, 2, 4, m0), (2, 0, 2, 4, m1)]);
                mv_parts.extend([(0, 0, 2, 4, m0, 2, false), (2, 0, 2, 4, m1, 2, false)]);
            }
        } else if t == 22 {
            let mut sub = [0u32; 4];
            for s in sub.iter_mut() {
                *s = self.read_sub_type(true)?;
            }
            for (i, &s) in sub.iter().enumerate() {
                let (x0, y0) = ((i & 1) * 2, (i >> 1) * 2);
                if s == 0 {
                    direct_mask |= 1 << i;
                    mv_parts.push((x0, y0, 2, 2, 0, 0, true));
                    continue;
                }
                // (list mask, partition shape: 0 = 8x8, 1 = 8x4, 2 = 4x8, 3 = 4x4)
                let (mask, shape) = match s {
                    1..=3 => (s as u8, 0),
                    4 => (1, 1),
                    5 => (1, 2),
                    6 => (2, 1),
                    7 => (2, 2),
                    8 => (3, 1),
                    9 => (3, 2),
                    10 => (1, 3),
                    11 => (2, 3),
                    _ => (3, 3),
                };
                sub8_ok &= shape == 0;
                ref_parts.push((x0, y0, 2, 2, mask));
                sub_parts(&mut mv_parts, x0, y0, mask, shape);
            }
        } else {
            return Err(Error::invalid_input("H.264 B macroblock type is out of range"));
        }
        // direct motion first: later partitions may predict from the earlier direct ones
        self.cur.direct8 = direct_mask;
        if direct_mask != 0 {
            let d = self.direct()?;
            self.put_direct(&d, direct_mask);
        }
        for l in 0..2usize {
            for &(bx, by, w, h, mask) in ref_parts.list() {
                if mask & (1 << l) == 0 {
                    continue;
                }
                let r = if ref0 { 0 } else { self.read_ref_idx(l, bx, by, maxr[l])? };
                self.set_ref(l, bx, by, w, h, r);
            }
        }
        for l in 0..2usize {
            self.done[l] = 0;
            for &(bx, by, w, h, mask, dir, direct) in mv_parts.list() {
                if direct {
                    self.mark_done(l, bx, by, w, h);
                } else if mask & (1 << l) != 0 {
                    self.read_partition_mv(l, bx, by, w, h, dir)?;
                } else {
                    self.set_motion(l, bx, by, w, h, [0, 0]);
                }
            }
        }
        self.resolve_refs()?;
        let cbp = if let Reader::Cavlc(r) = &mut self.rd {
            let k = r.ue()?;
            let gray = matches!(self.pic.cf, 0 | 3);
            if k > if gray { 15 } else { 47 } {
                return Err(Error::invalid_input("H.264 coded_block_pattern code is out of range"));
            }
            (if gray { GOLOMB_TO_INTER_CBP_GRAY[k as usize] } else { GOLOMB_TO_INTER_CBP[k as usize] }) as u32
        } else {
            self.read_cbp()?
        };
        self.cur.cbp = cbp as u8;
        let direct_ok = direct_mask == 0 || self.sps.direct_8x8_inference;
        if cbp & 15 != 0 && self.pps.transform_8x8 && sub8_ok && direct_ok {
            self.cur.t8x8 = self.read_t8x8_flag()?;
        }
        if cbp > 0 {
            let dqp = self.read_qp_delta()?;
            self.qp = (self.qp + dqp + 52 + 2 * self.qp_off).rem_euclid(52 + self.qp_off) - self.qp_off;
            self.last_dqp = dqp != 0;
            self.mc_mb_parts(mv_parts.list(), direct_mask)?;
            if self.bypass() {
                self.read_residual(cbp, false)?;
                return self.add_inter_residual();
            }
            return self.read_and_add_inter_residual(cbp);
        }
        self.last_dqp = false;
        self.mc_mb_parts(mv_parts.list(), direct_mask)
    }

    /// Motion-compensated prediction using exact decoded partition rectangles when possible,
    /// avoiding splitting 16x8, 8x16, 8x4, and 4x8 partitions into smaller blocks.
    fn mc_mb_parts(&mut self, parts: &[MvPart], direct_mask: u8) -> Result<()> {
        if direct_mask == 0 {
            if parts.len() == 1 {
                self.cur.uniform_mv = true;
                return self.mc_block(0, 0, 4, 4);
            }
            for &(bx, by, w, h, _, _, _) in parts {
                self.mc_block(bx, by, w, h)?;
            }
            return Ok(());
        }
        self.mc_mb()
    }

    /// Motion-compensated prediction of the whole macroblock, written into the picture.
    fn mc_mb(&mut self) -> Result<()> {
        let uniform = |this: &Self, bx: usize, by: usize, n: usize| {
            (0..2).all(|l| {
                let first = this.cur.mv[l][by * 4 + bx];
                (0..n).all(|dy| (0..n).all(|dx| this.cur.mv[l][(by + dy) * 4 + bx + dx] == first))
            })
        };
        let same_ref = (0..2).all(|l| self.cur.ref_idx[l].iter().all(|&r| r == self.cur.ref_idx[l][0]));
        if same_ref && uniform(self, 0, 0, 4) {
            return self.mc_block(0, 0, 4, 4);
        }
        for i in 0..4usize {
            let (bx, by) = ((i & 1) * 2, (i >> 1) * 2);
            if uniform(self, bx, by, 2) {
                self.mc_block(bx, by, 2, 2)?;
            } else {
                for j in 0..4usize {
                    self.mc_block(bx + (j & 1), by + (j >> 1), 1, 1)?;
                }
            }
        }
        Ok(())
    }

    /// Native 8-bit progressive motion compensation with direct destination writes and fused
    /// `put + avg` bi-prediction (zero scratch buffer round-trips for unweighted uni/bi-pred).
    fn mc_block_u8(&mut self, bx: usize, by: usize, w: usize, h: usize) -> Result<()> {
        let b8 = (by >> 1) * 2 + (bx >> 1);
        let (pw, ph) = (self.pic.mb_w * 16, self.pic.mb_h * 16);
        let (x, y) = ((self.mbx * 16 + bx * 4) as i32, (self.mby * 16 + by * 4) as i32);
        let (bw, bh) = (w * 4, h * 4);
        let c422 = self.pic.cf == 2;
        let c444 = self.pic.cf == 3;
        let has_chroma = self.pic.cf != 0;
        let (cw, ch) = (if c444 { bw } else { bw / 2 }, if c422 || c444 { bh } else { bh / 2 });
        let (cpw, cph) = (if c444 { pw } else { pw / 2 }, if c422 || c444 { ph } else { ph / 2 });
        let (cx, cy) = (if c444 { x } else { x / 2 }, if c422 || c444 { y } else { y / 2 });
        let (cbx, cby) = (if c444 { bx * 4 } else { bx * 2 }, if c422 || c444 { by * 4 } else { by * 2 });
        let dl = self.org[0] + by * 4 * self.rs[0] + bx * 4;
        let dc = self.org[1] + cby * self.rs[1] + cbx;
        let (rsl, rsc) = (self.rs[0], self.rs[1]);
        let has_avx2 = self.has_avx2;
        let refs = self.refs;
        let explicit = self.hdr.weights.as_ref();

        let r0_i = self.cur.ref_idx[0][b8];
        let r1_i = self.cur.ref_idx[1][b8];
        if r0_i < 0 && r1_i < 0 {
            return Err(Error::invalid_input("H.264 inter macroblock uses no reference picture"));
        }

        if r0_i >= 0 && r1_i >= 0 {
            let (fi0, fi1) = (r0_i as usize, r1_i as usize);
            let e0 = match refs[0].get(fi0) {
                Some(Some(e)) => e,
                _ => return Err(Error::invalid_input("H.264 macroblock refers to a reference picture that is not available")),
            };
            let e1 = match refs[1].get(fi1) {
                Some(Some(e)) => e,
                _ => return Err(Error::invalid_input("H.264 macroblock refers to a reference picture that is not available")),
            };
            if !e0.pic.data.is_u8() || !e1.pic.data.is_u8() {
                return Err(Error::invalid_input("H.264 8-bit picture references a non-8-bit picture"));
            }
            let mut wts: Option<[(u32, i32, i32, i32); 3]> = None;
            if let Some(wt) = explicit {
                if let (Some(w0e), Some(w1e)) = (wt.entries[0].get(fi0).copied(), wt.entries[1].get(fi1).copied()) {
                    wts = Some([
                        (wt.luma_log2_denom, w0e[0], w1e[0], (w0e[1] + w1e[1] + 1) >> 1),
                        (wt.chroma_log2_denom, w0e[2], w1e[2], (w0e[3] + w1e[3] + 1) >> 1),
                        (wt.chroma_log2_denom, w0e[4], w1e[4], (w0e[5] + w1e[5] + 1) >> 1),
                    ]);
                }
            } else if self.pps.weighted_bipred_idc == 2 {
                let (mut w0, mut w1) = (32, 32);
                let tb = (self.cur_poc - e0.pic.poc).clamp(-128, 127);
                let td = (e1.pic.poc - e0.pic.poc).clamp(-128, 127);
                if td != 0 && !e0.long && !e1.long {
                    let tx = (16384 + (td / 2).abs()) / td;
                    let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
                    if (-64..=128).contains(&(dsf >> 2)) {
                        w1 = dsf >> 2;
                        w0 = 64 - w1;
                    }
                }
                if w0 != 32 || w1 != 32 {
                    wts = Some([(5, w0, w1, 0); 3]);
                }
            }

            let list_info = [(0usize, fi0, e0), (1usize, fi1, e1)];
            if wts.is_none() {
                // Fused put (L0) + avg (L1) directly onto the destination plane!
                for (l, fi, entry) in list_info {
                    let mv = self.cur.mv[l][by * 4 + bx];
                    let last = (y + (mv[1] as i32 >> 2) + bh as i32 + 3).clamp(0, ph as i32 - 1) as usize;
                    let rows = last / 16 + 1;
                    let [y_plane, u_plane, v_plane] = if fi < 32 {
                        entry.pic.data.planes8_cached(rows, &mut self.ref_done_rows[l][fi])
                    } else {
                        entry.pic.data.planes8(rows)
                    };
                    if bw == 16 && bh == 16 {
                        inter::prefetch_u8(y_plane, pw, pw, ph, x + (mv[0] as i32 >> 2) - 2 + 16, y + (mv[1] as i32 >> 2) - 2, bw + 5, bh + 5);
                        if !c444 && has_chroma {
                            inter::prefetch_u8(u_plane, cpw, cpw, cph, x / 2 + (mv[0] as i32 >> 3) + 8, cy + (mv[1] as i32 >> 3), cw + 1, ch + 1);
                            inter::prefetch_u8(v_plane, cpw, cpw, cph, x / 2 + (mv[0] as i32 >> 3) + 8, cy + (mv[1] as i32 >> 3), cw + 1, ch + 1);
                        }
                    }
                    if l == 0 {
                        let dst = self.plane8_mut(0);
                        inter::luma_mc_u8_with::<false>(y_plane, pw, pw, ph, x, y, mv[0] as i32, mv[1] as i32, bw, bh, &mut dst[dl..], rsl, has_avx2);
                        if c444 {
                            for (c, plane) in [u_plane, v_plane].into_iter().enumerate() {
                                let dst = self.plane8_mut(1 + c);
                                inter::luma_mc_u8_with::<false>(plane, cpw, cpw, cph, cx, cy, mv[0] as i32, mv[1] as i32, cw, ch, &mut dst[dc..], rsc, has_avx2);
                            }
                        } else if has_chroma {
                            let my = if c422 { mv[1] as i32 * 2 } else { mv[1] as i32 };
                            for (c, plane) in [u_plane, v_plane].into_iter().enumerate() {
                                let dst = self.plane8_mut(1 + c);
                                inter::chroma_mc_u8_with::<false>(plane, cpw, cpw, cph, x / 2, cy, mv[0] as i32, my, cw, ch, &mut dst[dc..], rsc, has_avx2);
                            }
                        }
                    } else {
                        let dst = self.plane8_mut(0);
                        inter::luma_mc_u8_with::<true>(y_plane, pw, pw, ph, x, y, mv[0] as i32, mv[1] as i32, bw, bh, &mut dst[dl..], rsl, has_avx2);
                        if c444 {
                            for (c, plane) in [u_plane, v_plane].into_iter().enumerate() {
                                let dst = self.plane8_mut(1 + c);
                                inter::luma_mc_u8_with::<true>(plane, cpw, cpw, cph, cx, cy, mv[0] as i32, mv[1] as i32, cw, ch, &mut dst[dc..], rsc, has_avx2);
                            }
                        } else if has_chroma {
                            let my = if c422 { mv[1] as i32 * 2 } else { mv[1] as i32 };
                            for (c, plane) in [u_plane, v_plane].into_iter().enumerate() {
                                let dst = self.plane8_mut(1 + c);
                                inter::chroma_mc_u8_with::<true>(plane, cpw, cpw, cph, x / 2, cy, mv[0] as i32, my, cw, ch, &mut dst[dc..], rsc, has_avx2);
                            }
                        }
                    }
                }
                return Ok(());
            }

            // Weighted bi-prediction on native 8-bit scratch.
            for (l, fi, entry) in list_info {
                let mv = self.cur.mv[l][by * 4 + bx];
                let last = (y + (mv[1] as i32 >> 2) + bh as i32 + 3).clamp(0, ph as i32 - 1) as usize;
                let rows = last / 16 + 1;
                let [y_plane, u_plane, v_plane] = if fi < 32 {
                    entry.pic.data.planes8_cached(rows, &mut self.ref_done_rows[l][fi])
                } else {
                    entry.pic.data.planes8(rows)
                };
                inter::luma_mc_u8_with::<false>(y_plane, pw, pw, ph, x, y, mv[0] as i32, mv[1] as i32, bw, bh, &mut self.mcl8[l], bw, has_avx2);
                if c444 {
                    for (c, plane) in [u_plane, v_plane].into_iter().enumerate() {
                        inter::luma_mc_u8_with::<false>(plane, cpw, cpw, cph, cx, cy, mv[0] as i32, mv[1] as i32, cw, ch, &mut self.mcc8[l][c], cw, has_avx2);
                    }
                } else if has_chroma {
                    let my = if c422 { mv[1] as i32 * 2 } else { mv[1] as i32 };
                    for (c, plane) in [u_plane, v_plane].into_iter().enumerate() {
                        inter::chroma_mc_u8_with::<false>(plane, cpw, cpw, cph, x / 2, cy, mv[0] as i32, my, cw, ch, &mut self.mcc8[l][c], cw, has_avx2);
                    }
                }
            }
            let wt = wts.unwrap();
            {
                let a = &self.mcl8[0][..bw * bh];
                let bb = &self.mcl8[1][..bw * bh];
                let dst = self.row_pub.as_mut().unwrap().plane8_tail(0);
                inter::weight_bi_u8_to_with(&mut dst[dl..], rsl, a, bb, bw, bh, wt[0].0, wt[0].1, wt[0].2, wt[0].3, has_avx2);
            }
            if has_chroma {
                for c in 0..2 {
                    let a = &self.mcc8[0][c][..cw * ch];
                    let bb = &self.mcc8[1][c][..cw * ch];
                    let dst = self.row_pub.as_mut().unwrap().plane8_tail(1 + c);
                    inter::weight_bi_u8_to_with(&mut dst[dc..], rsc, a, bb, cw, ch, wt[1 + c].0, wt[1 + c].1, wt[1 + c].2, wt[1 + c].3, has_avx2);
                }
            }
            return Ok(());
        }

        // Single-list prediction (unweighted direct or weighted uni-pred).
        let l = usize::from(r0_i < 0);
        let fi = (if l == 0 { r0_i } else { r1_i }) as usize;
        let entry = match refs[l].get(fi) {
            Some(Some(e)) => e,
            _ => return Err(Error::invalid_input("H.264 macroblock refers to a reference picture that is not available")),
        };
        if !entry.pic.data.is_u8() {
            return Err(Error::invalid_input("H.264 8-bit picture references a non-8-bit picture"));
        }
        let direct = fi < 64 && self.weighted_refs[l] & (1 << fi) == 0;
        let mv = self.cur.mv[l][by * 4 + bx];
        let last = (y + (mv[1] as i32 >> 2) + bh as i32 + 3).clamp(0, ph as i32 - 1) as usize;
        let rows = last / 16 + 1;
        let [y_plane, u_plane, v_plane] = if fi < 32 {
            entry.pic.data.planes8_cached(rows, &mut self.ref_done_rows[l][fi])
        } else {
            entry.pic.data.planes8(rows)
        };
        if bw == 16 && bh == 16 {
            inter::prefetch_u8(y_plane, pw, pw, ph, x + (mv[0] as i32 >> 2) - 2 + 16, y + (mv[1] as i32 >> 2) - 2, bw + 5, bh + 5);
            if !c444 && has_chroma {
                inter::prefetch_u8(u_plane, cpw, cpw, cph, x / 2 + (mv[0] as i32 >> 3) + 8, cy + (mv[1] as i32 >> 3), cw + 1, ch + 1);
                inter::prefetch_u8(v_plane, cpw, cpw, cph, x / 2 + (mv[0] as i32 >> 3) + 8, cy + (mv[1] as i32 >> 3), cw + 1, ch + 1);
            }
        }
        if direct {
            let dst = self.plane8_mut(0);
            inter::luma_mc_u8_with::<false>(y_plane, pw, pw, ph, x, y, mv[0] as i32, mv[1] as i32, bw, bh, &mut dst[dl..], rsl, has_avx2);
            if c444 {
                for (c, plane) in [u_plane, v_plane].into_iter().enumerate() {
                    let dst = self.plane8_mut(1 + c);
                    inter::luma_mc_u8_with::<false>(plane, cpw, cpw, cph, cx, cy, mv[0] as i32, mv[1] as i32, cw, ch, &mut dst[dc..], rsc, has_avx2);
                }
            } else if has_chroma {
                let my = if c422 { mv[1] as i32 * 2 } else { mv[1] as i32 };
                for (c, plane) in [u_plane, v_plane].into_iter().enumerate() {
                    let dst = self.plane8_mut(1 + c);
                    inter::chroma_mc_u8_with::<false>(plane, cpw, cpw, cph, x / 2, cy, mv[0] as i32, my, cw, ch, &mut dst[dc..], rsc, has_avx2);
                }
            }
            return Ok(());
        }
        inter::luma_mc_u8_with::<false>(y_plane, pw, pw, ph, x, y, mv[0] as i32, mv[1] as i32, bw, bh, &mut self.mcl8[0], bw, has_avx2);
        if c444 {
            for (c, plane) in [u_plane, v_plane].into_iter().enumerate() {
                inter::luma_mc_u8_with::<false>(plane, cpw, cpw, cph, cx, cy, mv[0] as i32, mv[1] as i32, cw, ch, &mut self.mcc8[0][c], cw, has_avx2);
            }
        } else if has_chroma {
            let my = if c422 { mv[1] as i32 * 2 } else { mv[1] as i32 };
            for (c, plane) in [u_plane, v_plane].into_iter().enumerate() {
                inter::chroma_mc_u8_with::<false>(plane, cpw, cpw, cph, x / 2, cy, mv[0] as i32, my, cw, ch, &mut self.mcc8[0][c], cw, has_avx2);
            }
        }
        if let Some(wt) = explicit {
            if let Some(e) = wt.entries[l].get(fi) {
                {
                    let src = &self.mcl8[0][..bw * bh];
                    let dst = self.row_pub.as_mut().unwrap().plane8_tail(0);
                    inter::weight_uni_u8_to(&mut dst[dl..], rsl, src, bw, bh, wt.luma_log2_denom, e[0], e[1]);
                }
                if has_chroma {
                    for c in 0..2 {
                        let src = &self.mcc8[0][c][..cw * ch];
                        let dst = self.row_pub.as_mut().unwrap().plane8_tail(1 + c);
                        inter::weight_uni_u8_to(&mut dst[dc..], rsc, src, cw, ch, wt.chroma_log2_denom, e[2 + 2 * c], e[3 + 2 * c]);
                    }
                }
                return Ok(());
            }
        }
        {
            let src = &self.mcl8[0];
            let dst = self.row_pub.as_mut().unwrap().plane8_tail(0);
            for row in 0..bh {
                inter::copy_row_u8(&mut dst[dl + row * rsl..dl + row * rsl + bw], &src[row * bw..row * bw + bw]);
            }
        }
        if has_chroma {
            for c in 0..2 {
                let src = &self.mcc8[0][c];
                let dst = self.row_pub.as_mut().unwrap().plane8_tail(1 + c);
                for row in 0..ch {
                    inter::copy_row_u8(&mut dst[dc + row * rsc..dc + row * rsc + cw], &src[row * cw..row * cw + cw]);
                }
            }
        }
        Ok(())
    }

    /// Predicts a block of `w` x `h` 4x4 units at (bx, by) from one or both lists.
    fn mc_block(&mut self, bx: usize, by: usize, w: usize, h: usize) -> Result<()> {
        if self.use_u8 {
            return self.mc_block_u8(bx, by, w, h);
        }
        let b8 = (by >> 1) * 2 + (bx >> 1);
        // a field macroblock predicts from fields, half as tall as frames: its position and the
        // heights are in field rows
        let fm = self.field;
        let (pw, ph) = (self.pic.mb_w * 16, (self.pic.mb_h * 16) >> fm as u32);
        let (x, y) = ((self.mbx * 16 + bx * 4) as i32, (if fm { (self.mby >> 1) * 16 } else { self.mby * 16 } + by * 4) as i32);
        let (bw, bh) = (w * 4, h * 4);
        let c422 = self.pic.cf == 2;
        let c444 = self.pic.cf == 3;
        let (cw, ch) = (if c444 { bw } else { bw / 2 }, if c422 || c444 { bh } else { bh / 2 });
        let (cpw, cph) = (if c444 { pw } else { pw / 2 }, if c422 || c444 { ph } else { ph / 2 });
        let (cx, cy) = (if c444 { x } else { x / 2 }, if c422 || c444 { y } else { y / 2 });
        // (order count, long-term) of the picture each list predicts from
        let mut pics: [Option<(i32, bool)>; 2] = [None, None];
        let refs = self.refs;
        let explicit = self.hdr.weights.as_ref();
        // An identity weight has the same result as the unweighted single-list path.
        let single = match (self.cur.ref_idx[0][b8] >= 0, self.cur.ref_idx[1][b8] >= 0) {
            (true, false) => Some(0),
            (false, true) => Some(1),
            _ => None,
        };
        let direct = single.is_some_and(|l| {
            let r = self.cur.ref_idx[l][b8] as usize >> fm as u32;
            r < 64 && self.weighted_refs[l] & (1 << r) == 0
        });
        let (cbx, cby) = (if c444 { bx * 4 } else { bx * 2 }, if c422 || c444 { by * 4 } else { by * 2 });
        let dl = self.org[0] + by * 4 * self.rs[0] + bx * 4;
        let dc = self.org[1] + cby * self.rs[1] + cbx;
        let (rsl, rsc) = (self.rs[0], self.rs[1]);
        for l in 0..2usize {
            let r = self.cur.ref_idx[l][b8];
            if r < 0 {
                continue;
            }
            // a field macroblock's index names a field: of frame index / 2, the one of the
            // macroblock's own parity for even indices
            let (fi, par) = if fm { ((r >> 1) as usize, (self.mby & 1) ^ (r as usize & 1)) } else { (r as usize, 0) };
            let entry = match refs[l].get(fi) {
                Some(Some(e)) => e,
                _ => return Err(Error::invalid_input("H.264 macroblock refers to a reference picture that is not available")),
            };
            let mv = self.cur.mv[l][by * 4 + bx];
            // the reference's macroblock rows down to the last luma row the 6-tap filter reads, edge
            // clamped; chroma reads no further down (a field's chroma maybe one row: wait for one more)
            let last = (y + (mv[1] as i32 >> 2) + bh as i32 + 3).clamp(0, ph as i32 - 1) as usize;
            let rows = if fm { (2 * last + par) / 16 + 2 } else { last / 16 + 1 };
            // a field is every other row of its frame, from the first or the second
            let (st, cst, lo, co) = (pw << fm as u32, cpw << fm as u32, par * pw, par * cpw);
            let maxv = self.maxv;
            let has_avx2 = self.has_avx2;
            if entry.pic.data.is_u8() {
                let [y_plane, u_plane, v_plane] = if fi < 32 {
                    entry.pic.data.planes8_cached(rows, &mut self.ref_done_rows[l][fi])
                } else {
                    entry.pic.data.planes8(rows)
                };
                let pl0 = &y_plane[lo..];
                let chroma_planes = [u_plane, v_plane];
                if direct {
                    let dst = self.plane_mut(0);
                    inter::luma_mc_u8_to_u16_with(pl0, st, pw, ph, x, y, mv[0] as i32, mv[1] as i32, bw, bh, &mut dst[dl..], rsl, has_avx2);
                } else {
                    inter::luma_mc_u8_to_u16_with(pl0, st, pw, ph, x, y, mv[0] as i32, mv[1] as i32, bw, bh, &mut self.mcl[l], bw, has_avx2);
                }
                if c444 {
                    for (c, plane) in chroma_planes.into_iter().enumerate() {
                        if direct {
                            let dst = self.plane_mut(1 + c);
                            inter::luma_mc_u8_to_u16_with(&plane[co..], cst, cpw, cph, cx, cy, mv[0] as i32, mv[1] as i32, cw, ch, &mut dst[dc..], rsc, has_avx2);
                        } else {
                            inter::luma_mc_u8_to_u16_with(&plane[co..], cst, cpw, cph, cx, cy, mv[0] as i32, mv[1] as i32, cw, ch, &mut self.mcc[l][c], cw, has_avx2);
                        }
                    }
                } else if self.pic.cf != 0 {
                    let my = if c422 {
                        mv[1] as i32 * 2
                    } else if fm {
                        mv[1] as i32 + 2 * ((self.mby & 1) as i32 - par as i32)
                    } else {
                        mv[1] as i32
                    };
                    for (c, plane) in chroma_planes.into_iter().enumerate() {
                        if direct {
                            let dst = self.plane_mut(1 + c);
                            inter::chroma_mc_u8_to_u16_with(&plane[co..], cst, cpw, cph, x / 2, cy, mv[0] as i32, my, cw, ch, &mut dst[dc..], rsc, has_avx2);
                        } else {
                            inter::chroma_mc_u8_to_u16_with(&plane[co..], cst, cpw, cph, x / 2, cy, mv[0] as i32, my, cw, ch, &mut self.mcc[l][c], cw, has_avx2);
                        }
                    }
                }
                pics[l] = Some((if fm { entry.pic.field_poc[par] } else { entry.pic.poc }, entry.long));
                continue;
            }
            let [y_plane, u_plane, v_plane] = if fi < 32 {
                entry.pic.data.planes_cached(rows, &mut self.ref_done_rows[l][fi])
            } else {
                entry.pic.data.planes(rows)
            };
            let pl0 = &y_plane[lo..];
            let chroma_planes = [u_plane, v_plane];
            // Only prefetch one macroblock ahead for 16x16 blocks; skip self-prefetch for small partitions.
            if bw == 16 && bh == 16 {
                inter::prefetch(pl0, st, pw, ph, x + (mv[0] as i32 >> 2) - 2 + 16, y + (mv[1] as i32 >> 2) - 2, bw + 5, bh + 5);
                if !c444 && self.pic.cf != 0 {
                    for plane in chroma_planes {
                        inter::prefetch(&plane[co..], cst, cpw, cph, x / 2 + (mv[0] as i32 >> 3) + 8, cy + (mv[1] as i32 >> 3), cw + 1, ch + 1);
                    }
                }
            }
            if direct {
                let dst = self.plane_mut(0);
                inter::luma_mc_st_with(pl0, st, pw, ph, x, y, mv[0] as i32, mv[1] as i32, bw, bh, &mut dst[dl..], rsl, maxv, has_avx2);
            } else {
                inter::luma_mc_st_with(pl0, st, pw, ph, x, y, mv[0] as i32, mv[1] as i32, bw, bh, &mut self.mcl[l], bw, maxv, has_avx2);
            }
            if c444 {
                // 4:4:4 chroma is interpolated exactly like luma
                for (c, plane) in chroma_planes.into_iter().enumerate() {
                    if direct {
                        let dst = self.plane_mut(1 + c);
                        inter::luma_mc_st_with(&plane[co..], cst, cpw, cph, cx, cy, mv[0] as i32, mv[1] as i32, cw, ch, &mut dst[dc..], rsc, maxv, has_avx2);
                    } else {
                        inter::luma_mc_st_with(&plane[co..], cst, cpw, cph, cx, cy, mv[0] as i32, mv[1] as i32, cw, ch, &mut self.mcc[l][c], cw, maxv, has_avx2);
                    }
                }
            } else if self.pic.cf != 0 {
                // 4:2:2 chroma has full vertical resolution, so its vertical vector is in quarter
                // samples; 4:2:0 chroma of a field of the other parity is a quarter sample off
                let my = if c422 {
                    mv[1] as i32 * 2
                } else if fm {
                    mv[1] as i32 + 2 * ((self.mby & 1) as i32 - par as i32)
                } else {
                    mv[1] as i32
                };
                for (c, plane) in chroma_planes.into_iter().enumerate() {
                    if direct {
                        let dst = self.plane_mut(1 + c);
                        inter::chroma_mc_st_with(&plane[co..], cst, cpw, cph, x / 2, cy, mv[0] as i32, my, cw, ch, &mut dst[dc..], rsc, has_avx2);
                    } else {
                        inter::chroma_mc_st_with(&plane[co..], cst, cpw, cph, x / 2, cy, mv[0] as i32, my, cw, ch, &mut self.mcc[l][c], cw, has_avx2);
                    }
                }
            }
            pics[l] = Some((if fm { entry.pic.field_poc[par] } else { entry.pic.poc }, entry.long));
        }
        if pics[0].is_none() && pics[1].is_none() {
            return Err(Error::invalid_input("H.264 inter macroblock uses no reference picture"));
        }
        if direct {
            return Ok(());
        }
        // a field macroblock's weights are those of the frame its field belongs to
        let (r0, r1) = ((self.cur.ref_idx[0][b8].max(0) as usize) >> fm as u32, (self.cur.ref_idx[1][b8].max(0) as usize) >> fm as u32);
        if pics[0].is_some() && pics[1].is_some() {
            // weights as (log2 denominator, w0, w1, offset) for luma and each chroma plane
            let mut wts: Option<[(u32, i32, i32, i32); 3]> = None;
            if let Some(wt) = explicit {
                let (e0, e1) = (wt.entries[0].get(r0).copied(), wt.entries[1].get(r1).copied());
                if let (Some(e0), Some(e1)) = (e0, e1) {
                    wts = Some([
                        (wt.luma_log2_denom, e0[0], e1[0], ((e0[1] + e1[1] + 1) >> 1) << (self.bd - 8)),
                        (wt.chroma_log2_denom, e0[2], e1[2], ((e0[3] + e1[3] + 1) >> 1) << (self.bd - 8)),
                        (wt.chroma_log2_denom, e0[4], e1[4], ((e0[5] + e1[5] + 1) >> 1) << (self.bd - 8)),
                    ]);
                }
            } else if self.pps.weighted_bipred_idc == 2 {
                let (p0, l0) = pics[0].unwrap();
                let (p1, l1) = pics[1].unwrap();
                let (mut w0, mut w1) = (32, 32);
                let cur = if fm { self.cur_field_poc[self.mby & 1] } else { self.cur_poc };
                let tb = (cur - p0).clamp(-128, 127);
                let td = (p1 - p0).clamp(-128, 127);
                if td != 0 && !l0 && !l1 {
                    let tx = (16384 + (td / 2).abs()) / td;
                    let dsf = ((tb * tx + 32) >> 6).clamp(-1024, 1023);
                    if (-64..=128).contains(&(dsf >> 2)) {
                        w1 = dsf >> 2;
                        w0 = 64 - w1;
                    }
                }
                if w0 != 32 || w1 != 32 {
                    wts = Some([(5, w0, w1, 0); 3]);
                }
            }
            if wts.is_none() {
                // Unweighted / symmetric implicit bi-pred: average directly into the destination plane.
                let has_avx2 = self.has_avx2;
                let a = &self.mcl[0][..bw * bh];
                let bb = &self.mcl[1][..bw * bh];
                match self.row_pub.as_mut() {
                    Some(rp) => inter::average_to_with(&mut rp.plane_tail(0)[dl..], rsl, a, bb, bw, bh, has_avx2),
                    None => inter::average_to_with(&mut self.pic.planes[0][dl..], rsl, a, bb, bw, bh, has_avx2),
                }
                let nch = if self.pic.cf != 0 { 2usize } else { 0 };
                for c in 0..nch {
                    let a = &self.mcc[0][c][..cw * ch];
                    let bb = &self.mcc[1][c][..cw * ch];
                    match self.row_pub.as_mut() {
                        Some(rp) => inter::average_to_with(&mut rp.plane_tail(1 + c)[dc..], rsc, a, bb, cw, ch, has_avx2),
                        None => inter::average_to_with(&mut self.pic.planes[1 + c][dc..], rsc, a, bb, cw, ch, has_avx2),
                    }
                }
                return Ok(());
            }
            let wt = wts.unwrap();
            let has_avx2 = self.has_avx2;
            let (l0, l1) = self.mcl.split_at_mut(1);
            let (a, bb) = (&mut l0[0][..bw * bh], &l1[0][..bw * bh]);
            inter::weight_bi_with(a, bb, wt[0].0, wt[0].1, wt[0].2, wt[0].3, self.maxv, has_avx2);
            for c in 0..if self.pic.cf != 0 { 2usize } else { 0 } {
                let (c0, c1) = self.mcc.split_at_mut(1);
                let (a, bb) = (&mut c0[0][c][..cw * ch], &c1[0][c][..cw * ch]);
                inter::weight_bi_with(a, bb, wt[1 + c].0, wt[1 + c].1, wt[1 + c].2, wt[1 + c].3, self.maxv, has_avx2);
            }
        } else {
            let l = if pics[0].is_some() { 0 } else { 1 };
            let r = if l == 0 { r0 } else { r1 };
            if let Some(wt) = explicit {
                if let Some(e) = wt.entries[l].get(r) {
                    let has_avx2 = self.has_avx2;
                    inter::weight_uni_with(&mut self.mcl[l][..bw * bh], wt.luma_log2_denom, e[0], e[1] << (self.bd - 8), self.maxv, has_avx2);
                    for c in 0..if self.pic.cf != 0 { 2usize } else { 0 } {
                        inter::weight_uni_with(&mut self.mcc[l][c][..cw * ch], wt.chroma_log2_denom, e[2 + 2 * c], e[3 + 2 * c] << (self.bd - 8), self.maxv, has_avx2);
                    }
                }
            }
        }
        // the prediction is in list 0's scratch, or in list 1's when only list 1 is used
        let o = usize::from(pics[0].is_none());
        let (org0, org1, nch) = (self.org[0], self.org[1], if self.pic.cf != 0 { 2usize } else { 0 });
        {
            let src = &self.mcl[o];
            let dst = match self.row_pub.as_mut() {
                Some(rp) => rp.plane_tail(0),
                None => &mut self.pic.planes[0],
            };
            for row in 0..bh {
                let d = org0 + (by * 4 + row) * rsl + bx * 4;
                inter::copy_row(&mut dst[d..d + bw], &src[row * bw..row * bw + bw]);
            }
        }
        for c in 0..nch {
            let src = &self.mcc[o][c];
            let dst = match self.row_pub.as_mut() {
                Some(rp) => rp.plane_tail(1 + c),
                None => &mut self.pic.planes[1 + c],
            };
            for row in 0..ch {
                let d = org1 + (cby + row) * rsc + cbx;
                inter::copy_row(&mut dst[d..d + cw], &src[row * cw..row * cw + cw]);
            }
        }
        Ok(())
    }

    /// Decodes inter residual and applies dequant + IDCT directly onto the already-predicted
    /// macroblock samples in `self.pic` / `RowPub`, bypassing the 4.35 KB `self.res` staging buffer.
    fn read_and_add_inter_residual(&mut self, cbp: u32) -> Result<()> {
        let is_cabac = matches!(self.rd, Reader::Cabac(_));
        let t8 = self.cur.t8x8;
        let (x0, y0) = (self.mbx * 16, self.mby * 16);

        for c in 0..self.ncomp() {
            let qp = self.comp_qp(c);
            let ls = self.stride(c);
            let vb = self.vb[(c > 0) as usize];
            let qm6 = (qp % 6) as usize;
            let qd6 = qp / 6;
            for i8 in 0..4usize {
                if cbp & (1 << i8) == 0 {
                    continue;
                }
                let (bx0, by0) = ((i8 & 1) * 2, (i8 >> 1) * 2);
                if t8 {
                    let off = vb.wrapping_add((y0 + (i8 >> 1) * 8) * ls + x0 + (i8 & 1) * 8);
                    let lsv = &self.scale.l8[2 * c + 1][qm6];
                    if is_cabac {
                        let (n, sig_mask) = self.cabac_block_sig_scratch(c, bx0, by0, 64, BlockKind::Luma8x8)?;
                        let nnz_val = n.min(255) as u8;
                        let base = c * 16;
                        self.cur.nnz[base + by0 * 4 + bx0] = nnz_val;
                        self.cur.nnz[base + by0 * 4 + bx0 + 1] = nnz_val;
                        self.cur.nnz[base + (by0 + 1) * 4 + bx0] = nnz_val;
                        self.cur.nnz[base + (by0 + 1) * 4 + bx0 + 1] = nnz_val;
                        if n == 0 {
                            continue;
                        }
                        if sig_mask == 1 {
                            let v = self.cabac_lv[0];
                            let dc = if qp >= 36 { v.wrapping_mul(lsv[0]) << (qd6 - 6) } else { (v.wrapping_mul(lsv[0]) + (1 << (5 - qd6))) >> (6 - qd6) };
                            if dc != 0 {
                                self.add_idct8_dc(c, off, dc, ls);
                            }
                            continue;
                        }
                        let mut co = [0i32; 64];
                        let mut non_zero = false;
                        let scan8 = self.scan8;
                        let mut m = sig_mask;
                        if qp >= 36 {
                            let sh = qd6 - 6;
                            while m != 0 {
                                let k = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let p = scan8[k] as usize;
                                let scaled = self.cabac_lv[k].wrapping_mul(lsv[p]) << sh;
                                co[p] = scaled;
                                non_zero |= scaled != 0;
                            }
                        } else {
                            let sh = 6 - qd6;
                            let rnd = 1 << (5 - qd6);
                            while m != 0 {
                                let k = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let p = scan8[k] as usize;
                                let scaled = (self.cabac_lv[k].wrapping_mul(lsv[p]) + rnd) >> sh;
                                co[p] = scaled;
                                non_zero |= scaled != 0;
                            }
                        }
                        if non_zero {
                            self.add_idct8(c, off, &co, ls);
                        }
                    } else {
                        let mut co = [0i32; 64];
                        let mut total_n = 0usize;
                        let mut non_zero = false;
                        let scan8 = self.scan8;
                        for j in 0..4usize {
                            let (bx, by) = (bx0 + (j & 1), by0 + (j >> 1));
                            let mut lv = [0i32; 16];
                            let n = self.block(c, bx, by, 16, &mut lv, BlockKind::Luma4x4)?;
                            self.cur.nnz[c * 16 + by * 4 + bx] = n as u8;
                            total_n += n;
                            if n > 0 {
                                for (k, &v) in lv.iter().enumerate() {
                                    if v != 0 {
                                        let p = scan8[4 * k + j] as usize;
                                        let scaled = if qp >= 36 { v.wrapping_mul(lsv[p]) << (qd6 - 6) } else { (v.wrapping_mul(lsv[p]) + (1 << (5 - qd6))) >> (6 - qd6) };
                                        co[p] = scaled;
                                        non_zero |= scaled != 0;
                                    }
                                }
                            }
                        }
                        if total_n > 0 && non_zero {
                            if total_n == 1 && co[0] != 0 {
                                self.add_idct8_dc(c, off, co[0], ls);
                            } else {
                                self.add_idct8(c, off, &co, ls);
                            }
                        }
                    }
                    continue;
                }
                let lsv = &self.scale.l4[3 + c][qm6];
                for i4 in 0..4usize {
                    let (bx, by) = (bx0 + (i4 & 1), by0 + (i4 >> 1));
                    if is_cabac {
                        let (n, sig_mask) = self.cabac_block_sig_scratch(c, bx, by, 16, BlockKind::Luma4x4)?;
                        self.cur.nnz[c * 16 + by * 4 + bx] = n as u8;
                        if n == 0 {
                            continue;
                        }
                        let off = vb.wrapping_add((y0 + by * 4) * ls + x0 + bx * 4);
                        if sig_mask == 1 {
                            let v = self.cabac_lv[0];
                            let dc = if qp >= 24 { v.wrapping_mul(lsv[0]) << (qd6 - 4) } else { (v.wrapping_mul(lsv[0]) + (1 << (3 - qd6))) >> (4 - qd6) };
                            if dc != 0 {
                                self.add_idct4_dc(c, off, dc, ls);
                            }
                            continue;
                        }
                        let mut co = [0i32; 16];
                        let mut non_zero = false;
                        let scan4 = self.scan4;
                        let mut m = sig_mask;
                        if qp >= 24 {
                            let sh = qd6 - 4;
                            while m != 0 {
                                let k = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let p = scan4[k] as usize;
                                let scaled = self.cabac_lv[k].wrapping_mul(lsv[p]) << sh;
                                co[p] = scaled;
                                non_zero |= scaled != 0;
                            }
                        } else {
                            let sh = 4 - qd6;
                            let rnd = 1 << (3 - qd6);
                            while m != 0 {
                                let k = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let p = scan4[k] as usize;
                                let scaled = (self.cabac_lv[k].wrapping_mul(lsv[p]) + rnd) >> sh;
                                co[p] = scaled;
                                non_zero |= scaled != 0;
                            }
                        }
                        if non_zero {
                            self.add_idct4(c, off, &co, ls);
                        }
                    } else {
                        let mut lv = [0i32; 16];
                        let n = self.block(c, bx, by, 16, &mut lv, BlockKind::Luma4x4)?;
                        self.cur.nnz[c * 16 + by * 4 + bx] = n as u8;
                        if n == 0 {
                            continue;
                        }
                        let off = vb.wrapping_add((y0 + by * 4) * ls + x0 + bx * 4);
                        if n == 1 && lv[0] != 0 {
                            let v = lv[0];
                            let dc = if qp >= 24 { v.wrapping_mul(lsv[0]) << (qd6 - 4) } else { (v.wrapping_mul(lsv[0]) + (1 << (3 - qd6))) >> (4 - qd6) };
                            if dc != 0 {
                                self.add_idct4_dc(c, off, dc, ls);
                            }
                            continue;
                        }
                        let mut co = [0i32; 16];
                        let mut non_zero = false;
                        let scan4 = self.scan4;
                        for (k, &v) in lv.iter().enumerate() {
                            if v != 0 {
                                let p = scan4[k] as usize;
                                let scaled = if qp >= 24 { v.wrapping_mul(lsv[p]) << (qd6 - 4) } else { (v.wrapping_mul(lsv[p]) + (1 << (3 - qd6))) >> (4 - qd6) };
                                co[p] = scaled;
                                non_zero |= scaled != 0;
                            }
                        }
                        if non_zero {
                            self.add_idct4(c, off, &co, ls);
                        }
                    }
                }
            }
        }

        let chroma = if matches!(self.pic.cf, 1 | 2) { cbp >> 4 } else { 0 };
        if chroma == 0 {
            return Ok(());
        }
        let chh = self.pic.ch;
        let nblk = chh / 2;
        let (cs, vb) = (self.rs[1], self.vb[1]);
        let (cx0, cy0) = (self.mbx * 8, self.mby * chh);
        let mut dc = [[0i32; 8]; 2];
        for comp in 0..2usize {
            let mut lv = [0i32; 16];
            let n = self.block(comp + 1, 0, 0, nblk, &mut lv, BlockKind::ChromaDc)?;
            if n > 0 {
                self.cur.cbf_dc |= 2 << comp;
                let list = 4 + comp;
                let qpc = chroma_qp(self.qp, self.pps.chroma_qp_offset[comp], self.bd) + self.qp_off;
                if chh == 8 {
                    let f = [lv[0] + lv[1] + lv[2] + lv[3], lv[0] - lv[1] + lv[2] - lv[3], lv[0] + lv[1] - lv[2] - lv[3], lv[0] - lv[1] - lv[2] + lv[3]];
                    let lsd = self.scale.l4[list][(qpc % 6) as usize][0];
                    for k in 0..4 {
                        dc[comp][k] = (f[k].wrapping_mul(lsd) << (qpc / 6)) >> 5;
                    }
                } else {
                    let m = [[lv[0], lv[2]], [lv[1], lv[5]], [lv[3], lv[6]], [lv[4], lv[7]]];
                    const A: [[i32; 4]; 4] = [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1], [1, -1, 1, -1]];
                    let qdc = qpc + 3;
                    let lsd = self.scale.l4[list][(qdc % 6) as usize][0];
                    for r in 0..4 {
                        let (mut t0, mut t1) = (0i32, 0i32);
                        for k in 0..4 {
                            t0 += A[r][k] * m[k][0];
                            t1 += A[r][k] * m[k][1];
                        }
                        for (j, f) in [t0 + t1, t0 - t1].into_iter().enumerate() {
                            dc[comp][2 * r + j] = if qdc >= 36 { f.wrapping_mul(lsd) << (qdc / 6 - 6) } else { (f.wrapping_mul(lsd) + (1 << (5 - qdc / 6))) >> (6 - qdc / 6) };
                        }
                    }
                }
            }
        }
        if chroma == 2 {
            for comp in 0..2usize {
                let plane = 1 + comp;
                let list = 4 + comp;
                let qpc = chroma_qp(self.qp, self.pps.chroma_qp_offset[comp], self.bd) + self.qp_off;
                let lsv = &self.scale.l4[list][(qpc % 6) as usize];
                let qd6 = qpc / 6;
                for blk in 0..nblk {
                    let (bx, by) = (blk & 1, blk >> 1);
                    let off = vb.wrapping_add((cy0 + by * 4) * cs + cx0 + bx * 4);
                    if is_cabac {
                        let (n, sig_mask) = self.cabac_block_sig_scratch(plane, bx, by, 15, BlockKind::ChromaAc)?;
                        self.cur.nnz[16 + 8 * comp + by * 2 + bx] = n as u8;
                        if n == 0 {
                            if dc[comp][blk] != 0 {
                                self.add_idct4_dc(plane, off, dc[comp][blk], cs);
                            }
                            continue;
                        }
                        let mut cf = [0i32; 16];
                        cf[0] = dc[comp][blk];
                        let mut non_zero = cf[0] != 0;
                        let scan4 = self.scan4;
                        let mut m = sig_mask;
                        if qpc >= 24 {
                            let sh = qd6 - 4;
                            while m != 0 {
                                let k = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let p = scan4[k + 1] as usize;
                                let scaled = self.cabac_lv[k].wrapping_mul(lsv[p]) << sh;
                                cf[p] = scaled;
                                non_zero |= scaled != 0;
                            }
                        } else {
                            let sh = 4 - qd6;
                            let rnd = 1 << (3 - qd6);
                            while m != 0 {
                                let k = m.trailing_zeros() as usize;
                                m &= m - 1;
                                let p = scan4[k + 1] as usize;
                                let scaled = (self.cabac_lv[k].wrapping_mul(lsv[p]) + rnd) >> sh;
                                cf[p] = scaled;
                                non_zero |= scaled != 0;
                            }
                        }
                        if non_zero {
                            self.add_idct4(plane, off, &cf, cs);
                        }
                    } else {
                        let mut lv = [0i32; 16];
                        let n = self.block(plane, bx, by, 15, &mut lv, BlockKind::ChromaAc)?;
                        self.cur.nnz[16 + 8 * comp + by * 2 + bx] = n as u8;
                        if n == 0 {
                            if dc[comp][blk] != 0 {
                                self.add_idct4_dc(plane, off, dc[comp][blk], cs);
                            }
                            continue;
                        }
                        let mut cf = [0i32; 16];
                        cf[0] = dc[comp][blk];
                        let mut non_zero = cf[0] != 0;
                        let scan4 = self.scan4;
                        for (k, &v) in lv.iter().enumerate().take(15) {
                            if v != 0 {
                                let p = scan4[k + 1] as usize;
                                let scaled = if qpc >= 24 { v.wrapping_mul(lsv[p]) << (qd6 - 4) } else { (v.wrapping_mul(lsv[p]) + (1 << (3 - qd6))) >> (4 - qd6) };
                                cf[p] = scaled;
                                non_zero |= scaled != 0;
                            }
                        }
                        if non_zero {
                            self.add_idct4(plane, off, &cf, cs);
                        }
                    }
                }
            }
        } else {
            for comp in 0..2usize {
                let plane = 1 + comp;
                for blk in 0..nblk {
                    if dc[comp][blk] != 0 {
                        let (bx, by) = (blk & 1, blk >> 1);
                        let off = vb.wrapping_add((cy0 + by * 4) * cs + cx0 + bx * 4);
                        self.add_idct4_dc(plane, off, dc[comp][blk], cs);
                    }
                }
            }
        }
        Ok(())
    }

    /// Adds the decoded residual of an inter macroblock to its prediction.
    fn add_inter_residual(&mut self) -> Result<()> {
        for c in 0..self.ncomp() {
            self.add_inter_residual_comp(c);
        }
        self.reconstruct_chroma()
    }

    fn add_inter_residual_comp(&mut self, c: usize) {
        if self.bypass() {
            self.add_inter_residual_bypass(c);
            return;
        }
        let qp = self.comp_qp(c);
        let ls = self.stride(c);
        let vb = self.vb[(c > 0) as usize];
        let (x0, y0) = (self.mbx * 16, self.mby * 16);
        let cbp = self.cur.cbp as u32;
        if self.cur.t8x8 {
            for i8 in 0..4usize {
                if cbp & (1 << i8) == 0 {
                    continue;
                }
                let (bx0, by0) = ((i8 & 1) * 2, (i8 >> 1) * 2);
                let mut any_nz = false;
                let mut nz_count = 0u32;
                for j in 0..4usize {
                    let v = self.cur.nnz[c * 16 + (by0 + (j >> 1)) * 4 + bx0 + (j & 1)];
                    if v != 0 {
                        any_nz = true;
                        nz_count = nz_count.saturating_add(v as u32);
                    }
                }
                if !any_nz {
                    continue;
                }
                let (x, y) = (x0 + (i8 & 1) * 8, y0 + (i8 >> 1) * 8);
                let off = vb.wrapping_add(y * ls + x);
                let lsv = &self.scale.l8[2 * c + 1][(qp % 6) as usize];
                let dc_lv = self.res.luma[c][i8 * 64];
                if nz_count <= 4 && dc_lv != 0 && self.res.luma[c][i8 * 64 + 1..i8 * 64 + 64].iter().all(|&v| v == 0) {
                    let dc = if qp >= 36 { dc_lv.wrapping_mul(lsv[0]) << (qp / 6 - 6) } else { (dc_lv.wrapping_mul(lsv[0]) + (1 << (5 - qp / 6))) >> (6 - qp / 6) };
                    self.add_idct8_dc(c, off, dc, ls);
                    continue;
                }
                let mut co = [0i32; 64];
                let mut non_zero = false;
                for k in 0..64 {
                    let v = self.res.luma[c][i8 * 64 + k];
                    if v != 0 {
                        co[k] = if qp >= 36 { v.wrapping_mul(lsv[k]) << (qp / 6 - 6) } else { (v.wrapping_mul(lsv[k]) + (1 << (5 - qp / 6))) >> (6 - qp / 6) };
                        non_zero |= co[k] != 0;
                    }
                }
                if non_zero {
                    self.add_idct8(c, off, &co, ls);
                }
            }
        } else {
            for b in 0..16usize {
                if cbp & (1 << ((b / 8) * 2 + (b % 4) / 2)) == 0 {
                    continue;
                }
                let nnz = self.cur.nnz[c * 16 + b];
                if nnz == 0 {
                    continue;
                }
                let (bx, by) = (b % 4, b / 4);
                let off = vb.wrapping_add((y0 + by * 4) * ls + x0 + bx * 4);
                if nnz == 1 && self.res.luma[c][b * 16] != 0 {
                    let v = self.res.luma[c][b * 16];
                    let ls0 = self.scale.l4[3 + c][(qp % 6) as usize][0];
                    let dc = if qp >= 24 { v.wrapping_mul(ls0) << (qp / 6 - 4) } else { (v.wrapping_mul(ls0) + (1 << (3 - qp / 6))) >> (4 - qp / 6) };
                    self.add_idct4_dc(c, off, dc, ls);
                    continue;
                }
                let co = self.scale4(&self.res.luma[c][b * 16..b * 16 + 16], 3 + c, qp, false);
                if co.iter().any(|&v| v != 0) {
                    self.add_idct4(c, off, &co, ls);
                }
            }
        }
    }

    // ---- prediction modes ------------------------------------------------------------------------

    fn assign_pred_modes(&mut self, syn: &[(bool, u8); 16]) -> Result<()> {
        let (la, ta) = (self.avail_left_i(), self.avail_top_i());
        let t8 = self.cur.t8x8;
        let step = if t8 { 2 } else { 1 };
        let count = if t8 { 4 } else { 16 };
        for n in 0..count {
            let (bx, by) = if t8 { ((n & 1) * 2, (n >> 1) * 2) } else { block_pos(n) };
            let mode_of = |this: &Self, x: i32, y: i32| -> Option<u8> {
                // None: the neighbour is unavailable; Some(2): it is not an NxN macroblock
                if x >= 0 && y >= 0 {
                    return Some(this.cur.ipm[(y * 4 + x) as usize]);
                }
                if this.mbaff {
                    let (i, xw, yw) = this.locate(if x < 0 { -1 } else { x * 4 }, if y < 0 { -1 } else { y * 4 }, 16, 16)?;
                    if !this.intra_usable(i) {
                        return None;
                    }
                    let m = &this.pic.mbs[i];
                    return Some(match m.kind {
                        Kind::I4x4 | Kind::I8x8 => m.ipm[((yw >> 2) * 4 + (xw >> 2)) as usize],
                        _ => 2,
                    });
                }
                let m = if x < 0 {
                    if !la {
                        return None;
                    }
                    this.left()
                } else {
                    if !ta {
                        return None;
                    }
                    this.top()
                };
                Some(match m.kind {
                    Kind::I4x4 | Kind::I8x8 => m.ipm[(if x < 0 { y * 4 + 3 } else { 12 + x }) as usize],
                    _ => 2,
                })
            };
            let a = mode_of(self, bx as i32 - 1, by as i32);
            let b = mode_of(self, bx as i32, by as i32 - 1);
            let pred = match (a, b) {
                (Some(a), Some(b)) => a.min(b),
                _ => 2,
            };
            let (prev, rem) = syn[n];
            let mode = if prev {
                pred
            } else if rem < pred {
                rem
            } else {
                rem + 1
            };
            for dy in 0..step {
                for dx in 0..step {
                    self.cur.ipm[(by + dy) * 4 + bx + dx] = mode;
                }
            }
        }
        Ok(())
    }

    // ---- residual parsing --------------------------------------------------------------------------

    /// nC for a luma block (CAVLC) or the neighbour flags for coded_block_flag (CABAC).
    /// In an MBAFF frame: the macroblock holding the 4x4 block next to the current macroblock
    /// that holds luma sample (x, y), and that block's raster index.
    fn nb4_mbaff(&self, x: i32, y: i32) -> Option<(&MbInfo, usize)> {
        let (i, xw, yw) = self.locate(x, y, 16, 16)?;
        Some((&self.pic.mbs[i], ((yw >> 2) * 4 + (xw >> 2)) as usize))
    }

    fn neighbour_nnz_luma(&self, c: usize, bx: usize, by: usize) -> (Option<u8>, Option<u8>) {
        let o = c * 16;
        if self.mbaff && (bx == 0 || by == 0) {
            let a = if bx > 0 { Some(self.cur.nnz[o + by * 4 + bx - 1]) } else { self.nb4_mbaff(-1, by as i32 * 4).map(|(m, k)| m.nnz[o + k]) };
            let b = if by > 0 { Some(self.cur.nnz[o + (by - 1) * 4 + bx]) } else { self.nb4_mbaff(bx as i32 * 4, -1).map(|(m, k)| m.nnz[o + k]) };
            return (a, b);
        }
        let a = if bx > 0 {
            Some(self.cur.nnz[o + by * 4 + bx - 1])
        } else if self.avail_left() {
            Some(self.left().nnz[o + by * 4 + 3])
        } else {
            None
        };
        let b = if by > 0 {
            Some(self.cur.nnz[o + (by - 1) * 4 + bx])
        } else if self.avail_top() {
            Some(self.top().nnz[o + 12 + bx])
        } else {
            None
        };
        (a, b)
    }

    fn neighbour_nnz_chroma(&self, comp: usize, bx: usize, by: usize) -> (Option<u8>, Option<u8>) {
        let base = 16 + 8 * comp;
        let last_row = self.pic.ch / 4 - 1;
        if self.mbaff && (bx == 0 || by == 0) {
            let (cw, ch) = (self.pic.cw as i32, self.pic.ch as i32);
            let at = |x: i32, y: i32| self.locate(x, y, cw, ch).map(|(i, xw, yw)| self.pic.mbs[i].nnz[base + ((yw >> 2) * 2 + (xw >> 2)) as usize]);
            let a = if bx > 0 { Some(self.cur.nnz[base + by * 2]) } else { at(-1, by as i32 * 4) };
            let b = if by > 0 { Some(self.cur.nnz[base + (by - 1) * 2 + bx]) } else { at(bx as i32 * 4, -1) };
            return (a, b);
        }
        let a = if bx > 0 {
            Some(self.cur.nnz[base + by * 2])
        } else if self.avail_left() {
            Some(self.left().nnz[base + by * 2 + 1])
        } else {
            None
        };
        let b = if by > 0 {
            Some(self.cur.nnz[base + (by - 1) * 2 + bx])
        } else if self.avail_top() {
            Some(self.top().nnz[base + last_row * 2 + bx])
        } else {
            None
        };
        (a, b)
    }

    fn nc_from(a: Option<u8>, b: Option<u8>) -> i32 {
        match (a, b) {
            (Some(a), Some(b)) => (a as i32 + b as i32 + 1) >> 1,
            (Some(a), None) => a as i32,
            (None, Some(b)) => b as i32,
            (None, None) => 0,
        }
    }

    /// Residual of a component coded like luma: luma itself, or Cb or Cr in 4:4:4.
    fn read_residual_luma(&mut self, cbp: u32, i16: bool, c: usize) -> Result<()> {
        let t8 = self.cur.t8x8;
        if i16 {
            // Intra16x16DCLevel
            let mut lv = [0i32; 16];
            let n = self.block(c, 0, 0, 16, &mut lv, BlockKind::LumaDc)?;
            if n > 0 {
                self.cur.cbf_dc |= 1 << c;
                for (k, &p) in self.scan4.iter().enumerate() {
                    self.res.dc[c][p as usize] = lv[k];
                }
            }
        }
        for i8 in 0..4usize {
            if cbp & (1 << i8) == 0 {
                continue;
            }
            if t8 {
                self.read_luma8x8(i8, c)?;
                continue;
            }
            for i4 in 0..4usize {
                let (bx, by) = ((i8 & 1) * 2 + (i4 & 1), (i8 >> 1) * 2 + (i4 >> 1));
                let mut lv = [0i32; 16];
                let (kind, max) = if i16 { (BlockKind::LumaAc, 15) } else { (BlockKind::Luma4x4, 16) };
                let n = self.block(c, bx, by, max, &mut lv, kind)?;
                self.cur.nnz[c * 16 + by * 4 + bx] = n as u8;
                if n > 0 {
                    let start = if i16 { 1 } else { 0 };
                    let base = (by * 4 + bx) * 16;
                    if i16 {
                        self.res.luma[c][base] = 0;
                    }
                    for k in 0..max {
                        self.res.luma[c][base + self.scan4[k + start] as usize] = lv[k];
                    }
                }
            }
        }
        Ok(())
    }

    fn read_residual(&mut self, cbp: u32, i16: bool) -> Result<()> {
        for c in 0..self.ncomp() {
            self.read_residual_luma(cbp, i16, c)?;
        }
        let chroma = if matches!(self.pic.cf, 1 | 2) { cbp >> 4 } else { 0 };
        let nblk = self.pic.ch / 2;
        if chroma > 0 {
            for comp in 0..2usize {
                let mut lv = [0i32; 16];
                let n = self.block(comp + 1, 0, 0, nblk, &mut lv, BlockKind::ChromaDc)?;
                if n > 0 {
                    self.cur.cbf_dc |= 2 << comp;
                    self.res.cdc[comp][..nblk].copy_from_slice(&lv[..nblk]);
                }
            }
        }
        if chroma == 2 {
            for comp in 0..2usize {
                for blk in 0..nblk {
                    let (bx, by) = (blk & 1, blk >> 1);
                    let mut lv = [0i32; 16];
                    let n = self.block(comp + 1, bx, by, 15, &mut lv, BlockKind::ChromaAc)?;
                    self.cur.nnz[16 + 8 * comp + by * 2 + bx] = n as u8;
                    if n > 0 {
                        self.res.cac[comp * 8 + blk][0] = 0;
                        for k in 0..15 {
                            self.res.cac[comp * 8 + blk][self.scan4[k + 1] as usize] = lv[k];
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn read_luma8x8(&mut self, i8: usize, c: usize) -> Result<()> {
        let (bx0, by0) = ((i8 & 1) * 2, (i8 >> 1) * 2);
        let cavlc_mode = matches!(self.rd, Reader::Cavlc(_));
        match cavlc_mode {
            true => {
                for j in 0..4usize {
                    let (bx, by) = (bx0 + (j & 1), by0 + (j >> 1));
                    let mut lv = [0i32; 16];
                    let n = self.block(c, bx, by, 16, &mut lv, BlockKind::Luma4x4)?;
                    self.cur.nnz[c * 16 + by * 4 + bx] = n as u8;
                    for k in 0..16 {
                        self.res.luma[c][i8 * 64 + self.scan8[4 * k + j] as usize] = lv[k];
                    }
                }
            }
            false => {
                let mut lv = [0i32; 64];
                let n = self.cabac_block(c, bx0, by0, 64, BlockKind::Luma8x8, &mut lv)?;
                if n > 0 {
                    for (k, &v) in lv.iter().enumerate() {
                        self.res.luma[c][i8 * 64 + self.scan8[k] as usize] = v;
                    }
                }
                for j in 0..4usize {
                    self.cur.nnz[c * 16 + (by0 + (j >> 1)) * 4 + bx0 + (j & 1)] = n.min(255) as u8;
                }
            }
        }
        Ok(())
    }

    /// One 4x4-style block through whichever entropy coder the slice uses. Returns the number of
    /// non-zero coefficients; levels come back in scan order.
    fn block(&mut self, comp: usize, bx: usize, by: usize, max: usize, out: &mut [i32; 16], kind: BlockKind) -> Result<usize> {
        match self.rd {
            Reader::Cavlc(_) => {
                let nc = match kind {
                    BlockKind::ChromaDc => {
                        if self.pic.cf == 2 {
                            -2
                        } else {
                            -1
                        }
                    }
                    BlockKind::ChromaAc => {
                        let (a, b) = self.neighbour_nnz_chroma(comp - 1, bx, by);
                        Self::nc_from(a, b)
                    }
                    _ => {
                        let (a, b) = self.neighbour_nnz_luma(comp, bx, by);
                        Self::nc_from(a, b)
                    }
                };
                let Reader::Cavlc(r) = &mut self.rd else { unreachable!() };
                cavlc::residual_block(r, nc, max, out)
            }
            Reader::Cabac(_) => self.cabac_block(comp, bx, by, max, kind, out),
        }
    }

    // ---- CABAC residual ----------------------------------------------------------------------------

    fn cabac_block(&mut self, comp: usize, bx: usize, by: usize, max: usize, kind: BlockKind, out: &mut [i32]) -> Result<usize> {
        let (n, mut m) = self.cabac_block_sig_scratch(comp, bx, by, max, kind)?;
        while m != 0 {
            let k = m.trailing_zeros() as usize;
            m &= m - 1;
            out[k] = self.cabac_lv[k];
        }
        Ok(n)
    }

    /// Decodes a CABAC residual block directly into `self.cabac_lv` (only `sig_mask` positions are
    /// written, avoiding stack zeroing before `cbf == 0` checks), returning `(nnz, sig_mask)`.
    fn cabac_block_sig_scratch(&mut self, comp: usize, bx: usize, by: usize, max: usize, kind: BlockKind) -> Result<(usize, u64)> {
        let cc = comp.min(2);
        let cat = match kind {
            BlockKind::LumaDc => [0, 6, 10][cc],
            BlockKind::LumaAc => [1, 7, 11][cc],
            BlockKind::Luma4x4 => [2, 8, 12][cc],
            BlockKind::ChromaDc => 3,
            BlockKind::ChromaAc => 4,
            BlockKind::Luma8x8 => [5, 9, 13][cc],
        };
        let is8 = matches!(cat, 5 | 9 | 13);
        let fo = self.field as usize;
        // 8x8 blocks carry a coded_block_flag only in 4:4:4
        if !is8 || self.pic.cf == 3 {
            // coded_block_flag; an unavailable neighbour counts as coded in an intra macroblock
            let un = self.cur.kind != Kind::Inter;
            let (a, b) = match kind {
                BlockKind::LumaDc => {
                    let bit = 1u8 << comp;
                    let f = |avail: bool, m: &MbInfo| if !avail { un } else { m.kind == Kind::IPcm || m.cbf_dc & bit != 0 };
                    (f(self.avail_left(), self.left()), f(self.avail_top(), self.top()))
                }
                BlockKind::ChromaDc => {
                    let bit = 2u8 << (comp - 1);
                    let f = |avail: bool, m: &MbInfo| if !avail { un } else { m.kind == Kind::IPcm || m.cbf_dc & bit != 0 };
                    (f(self.avail_left(), self.left()), f(self.avail_top(), self.top()))
                }
                BlockKind::ChromaAc => {
                    let (a, b) = self.neighbour_nnz_chroma(comp - 1, bx, by);
                    (a.map_or(un, |v| v > 0), b.map_or(un, |v| v > 0))
                }
                BlockKind::Luma8x8 => {
                    // a neighbouring macroblock only counts if it also uses the 8x8 transform (or is PCM)
                    let (a, b) = self.neighbour_nnz_luma(comp, bx, by);
                    let other = |m: &MbInfo| !(m.t8x8 || m.kind == Kind::IPcm);
                    let (ma, mb) = if self.mbaff {
                        (self.nb4_mbaff(-1, by as i32 * 4).map_or(&self.cur, |v| v.0), self.nb4_mbaff(bx as i32 * 4, -1).map_or(&self.cur, |v| v.0))
                    } else {
                        (self.left(), self.top())
                    };
                    let skip_a = bx == 0 && a.is_some() && other(ma);
                    let skip_b = by == 0 && b.is_some() && other(mb);
                    (a.map_or(un, |v| v > 0 && !skip_a), b.map_or(un, |v| v > 0 && !skip_b))
                }
                _ => {
                    let (a, b) = self.neighbour_nnz_luma(comp, bx, by);
                    (a.map_or(un, |v| v > 0), b.map_or(un, |v| v > 0))
                }
            };
            let Reader::Cabac(c) = &mut self.rd else { unreachable!() };
            let base = match cat {
                0..=4 => 85 + [0usize, 4, 8, 12, 16][cat],
                5 => 1012,
                6..=8 => 460 + 4 * (cat - 6),
                9 => 1016,
                10..=12 => 472 + 4 * (cat - 10),
                _ => 1020,
            };
            if c.decision(base + a as usize + 2 * b as usize) == 0 {
                return Ok((0, 0));
            }
        }
        let ch_shift = usize::from(self.pic.ch == 16);
        let Reader::Cabac(c) = &mut self.rd else { unreachable!() };
        let out = &mut self.cabac_lv;
        let mut sig = 0u64;
        let sig_base = SIG_OFF[fo][cat] as usize;
        let last_base = LAST_OFF[fo][cat] as usize;
        let last_idx = max - 1;
        let mut i = 0;
        if is8 {
            let sig_off = &SIG_OFF_8X8[fo];
            while i < last_idx {
                if c.decision(sig_base + sig_off[i] as usize) == 1 {
                    sig |= 1 << i;
                    if c.decision(last_base + LAST_OFF_8X8[i] as usize) == 1 {
                        break;
                    }
                }
                i += 1;
            }
        } else if cat == 3 {
            while i < last_idx {
                let inc = (i >> ch_shift).min(2);
                if c.decision(sig_base + inc) == 1 {
                    sig |= 1 << i;
                    if c.decision(last_base + inc) == 1 {
                        break;
                    }
                }
                i += 1;
            }
        } else {
            while i < last_idx {
                if c.decision(sig_base + i) == 1 {
                    sig |= 1 << i;
                    if c.decision(last_base + i) == 1 {
                        break;
                    }
                }
                i += 1;
            }
        }
        if i == last_idx {
            // reaching the last position means that coefficient is significant
            sig |= 1 << last_idx;
        }
        let sig_mask = sig;
        let n = sig.count_ones() as usize;
        let (mut eq1, mut gt1) = (0usize, 0usize);
        let base = ABS_OFF[cat] as usize;
        let max_gt1 = 4 - (cat == 3) as usize;
        // Levels arrive in reverse scan order. Remove the highest remaining position each time.
        while sig != 0 {
            let pos = (u64::BITS - 1 - sig.leading_zeros()) as usize;
            sig ^= 1 << pos;
            let inc0 = if gt1 != 0 { 0 } else { (1 + eq1).min(4) };
            let mut abs;
            if c.decision(base + inc0) == 0 {
                abs = 1;
                eq1 += 1;
            } else {
                let incn = 5 + gt1.min(max_gt1);
                let mut prefix = 1;
                while prefix < 14 && c.decision(base + incn) == 1 {
                    prefix += 1;
                }
                abs = prefix + 1;
                if prefix == 14 {
                    let mut kk = 0;
                    let mut v = 0i32;
                    while c.bypass() == 1 {
                        v += 1 << kk;
                        kk += 1;
                        if kk > 24 {
                            return Err(Error::invalid_input("H.264 CABAC level suffix is too long"));
                        }
                    }
                    abs += v + c.bypass_bits(kk) as i32;
                }
                gt1 += 1;
            }
            let neg = c.bypass() == 1;
            out[pos] = if neg { -abs } else { abs };
        }
        Ok((n, sig_mask))
    }

    // ---- reconstruction ----------------------------------------------------------------------------

    /// Distance between the current macroblock's rows in `plane`.
    fn stride(&self, plane: usize) -> usize {
        self.rs[(plane > 0) as usize]
    }

    /// Colour components coded like luma: three for 4:4:4, otherwise one.
    fn ncomp(&self) -> usize {
        if self.pic.cf == 3 {
            3
        } else {
            1
        }
    }

    /// QP' of luma-style component `c` (chroma QP for Cb and Cr).
    fn comp_qp(&self, c: usize) -> i32 {
        if c == 0 {
            self.qp + self.qp_off
        } else {
            chroma_qp(self.qp, self.pps.chroma_qp_offset[c - 1], self.bd) + self.qp_off
        }
    }

    /// Sample (x, y) of `plane`, where the current macroblock is at (mbx, mby) times its size and
    /// its rows (and those next to it) are `stride` apart.
    #[inline(always)]
    fn pix(&self, plane: usize, x: usize, y: usize) -> i32 {
        let k = (plane > 0) as usize;
        let idx = self.vb[k].wrapping_add(y * self.rs[k] + x);
        if self.use_u8 {
            self.plane8(plane)[idx] as i32
        } else {
            self.plane(plane)[idx] as i32
        }
    }

    fn reconstruct(&mut self, i16_mode: u8, _cbp: u32) -> Result<()> {
        for c in 0..self.ncomp() {
            self.reconstruct_comp(i16_mode, c)?;
        }
        self.reconstruct_chroma()
    }

    /// Lossless coding: qpprime_y_zero_transform_bypass_flag with QP'Y equal to 0.
    fn bypass(&self) -> bool {
        self.sps.transform_bypass && self.qp + self.qp_off == 0
    }

    /// `reconstruct_comp` for a lossless macroblock: levels are residual samples, with DPCM along
    /// horizontal and vertical intra prediction.
    fn reconstruct_comp_bypass(&mut self, i16_mode: u8, c: usize) -> Result<()> {
        let (mbx, mby) = (self.mbx, self.mby);
        let (la, ta, tla) = (self.avail_left_i(), self.avail_top_i(), self.avail_topleft_i());
        let ls = self.stride(c);
        let vb = self.vb[(c > 0) as usize];
        let maxv = self.maxv;
        match self.cur.kind {
            Kind::I16x16 => {
                if (i16_mode == 0 && !ta) || (i16_mode == 1 && !la) || (i16_mode == 3 && !(ta && la && tla)) {
                    return Err(Error::invalid_input("H.264 Intra16x16 prediction uses neighbours that are not available"));
                }
                let (x0, y0) = (mbx * 16, mby * 16);
                let mut top = [0i32; 16];
                let mut left = [0i32; 16];
                if ta {
                    for (i, t) in top.iter_mut().enumerate() {
                        *t = self.pix(c, x0 + i, y0 - 1);
                    }
                }
                if la {
                    for (j, l) in left.iter_mut().enumerate() {
                        *l = self.pix(c, x0 - 1, y0 + j);
                    }
                }
                let tl = if tla { self.pix(c, x0 - 1, y0 - 1) } else { 0 };
                let has_dc = self.cur.cbf_dc & (1 << c) != 0;
                let mut r = [0i32; 256];
                for b in 0..16 {
                    let (bx, by) = (b % 4, b / 4);
                    let has_ac = self.cur.nnz[c * 16 + b] != 0;
                    for k in 0..16 {
                        r[(by * 4 + k / 4) * 16 + bx * 4 + k % 4] = if k == 0 {
                            if has_dc { self.res.dc[c][b] } else { 0 }
                        } else if has_ac {
                            self.res.luma[c][b * 16 + k]
                        } else {
                            0
                        };
                    }
                }
                if i16_mode < 2 {
                    dpcm(&mut r, 16, 16, i16_mode == 1);
                }
                let off = vb.wrapping_add(y0 * ls + x0);
                if self.use_u8 {
                    let dst = self.plane8_mut(c);
                    predict_16x16_u8(i16_mode, &top, &left, tl, ta, la, &mut dst[off..], ls);
                    add_residual_u8(&mut dst[off..], ls, 16, 16, &r);
                } else {
                    let mut pred = [0u16; 256];
                    predict_16x16(i16_mode, &top, &left, tl, ta, la, &mut pred, self.bd);
                    let dst = self.plane_mut(c);
                    for y in 0..16 {
                        dst[vb.wrapping_add((y0 + y) * ls + x0)..vb.wrapping_add((y0 + y) * ls + x0 + 16)].copy_from_slice(&pred[y * 16..y * 16 + 16]);
                    }
                    add_residual(&mut dst[off..], ls, 16, 16, &r, maxv);
                }
            }
            Kind::I4x4 => {
                for n in 0..16 {
                    let (bx, by) = block_pos(n);
                    let mode = self.cur.ipm[by * 4 + bx];
                    let e = self.edges_4x4(c, bx, by);
                    check_mode(mode, &e)?;
                    let (x, y) = (mbx * 16 + bx * 4, mby * 16 + by * 4);
                    let mut r = [0i32; 16];
                    if self.cur.nnz[c * 16 + by * 4 + bx] != 0 {
                        r.copy_from_slice(&self.res.luma[c][(by * 4 + bx) * 16..(by * 4 + bx) * 16 + 16]);
                    }
                    if mode < 2 {
                        dpcm(&mut r, 4, 4, mode == H_PRED);
                    }
                    let off = vb.wrapping_add(y * ls + x);
                    if self.use_u8 {
                        let dst = self.plane8_mut(c);
                        predict_nxn_u8(4, mode, &e, &mut dst[off..], ls);
                        add_residual_u8(&mut dst[off..], ls, 4, 4, &r);
                    } else {
                        let mut pred = [0u16; 16];
                        predict_nxn(4, mode, &e, &mut pred, self.bd);
                        let dst = self.plane_mut(c);
                        for row in 0..4 {
                            dst[vb.wrapping_add((y + row) * ls + x)..vb.wrapping_add((y + row) * ls + x + 4)].copy_from_slice(&pred[row * 4..row * 4 + 4]);
                        }
                        add_residual(&mut dst[off..], ls, 4, 4, &r, maxv);
                    }
                }
            }
            Kind::I8x8 => {
                for i8 in 0..4 {
                    let (bx, by) = ((i8 & 1) * 2, (i8 >> 1) * 2);
                    let mode = self.cur.ipm[by * 4 + bx];
                    let mut e = self.edges_8x8(c, i8);
                    check_mode(mode, &e)?;
                    filter_8x8_edges(&mut e);
                    let (x, y) = (mbx * 16 + bx * 4, mby * 16 + by * 4);
                    let mut r = [0i32; 64];
                    let any_nz = (0..4usize).any(|j| self.cur.nnz[c * 16 + (by + (j >> 1)) * 4 + bx + (j & 1)] != 0);
                    if any_nz {
                        r.copy_from_slice(&self.res.luma[c][i8 * 64..i8 * 64 + 64]);
                    }
                    if mode < 2 {
                        dpcm(&mut r, 8, 8, mode == H_PRED);
                    }
                    let off = vb.wrapping_add(y * ls + x);
                    if self.use_u8 {
                        let dst = self.plane8_mut(c);
                        predict_nxn_u8(8, mode, &e, &mut dst[off..], ls);
                        add_residual_u8(&mut dst[off..], ls, 8, 8, &r);
                    } else {
                        let mut pred = [0u16; 64];
                        predict_nxn(8, mode, &e, &mut pred, self.bd);
                        let dst = self.plane_mut(c);
                        for row in 0..8 {
                            dst[vb.wrapping_add((y + row) * ls + x)..vb.wrapping_add((y + row) * ls + x + 8)].copy_from_slice(&pred[row * 8..row * 8 + 8]);
                        }
                        add_residual(&mut dst[off..], ls, 8, 8, &r, maxv);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Residual of an inter macroblock in lossless coding.
    fn add_inter_residual_bypass(&mut self, c: usize) {
        let ls = self.stride(c);
        let vb = self.vb[(c > 0) as usize];
        let (x0, y0) = (self.mbx * 16, self.mby * 16);
        let cbp = self.cur.cbp as u32;
        if self.cur.t8x8 {
            for i8 in 0..4usize {
                if cbp & (1 << i8) != 0 {
                    let (bx0, by0) = ((i8 & 1) * 2, (i8 >> 1) * 2);
                    if (0..4usize).any(|j| self.cur.nnz[c * 16 + (by0 + (j >> 1)) * 4 + bx0 + (j & 1)] != 0) {
                        let (x, y) = (x0 + (i8 & 1) * 8, y0 + (i8 >> 1) * 8);
                        let mut r = [0i32; 64];
                        r.copy_from_slice(&self.res.luma[c][i8 * 64..i8 * 64 + 64]);
                        self.add_res_bypass(c, vb.wrapping_add(y * ls + x), ls, 8, 8, &r);
                    }
                }
            }
        } else {
            for b in 0..16usize {
                if cbp & (1 << ((b / 8) * 2 + (b % 4) / 2)) != 0 && self.cur.nnz[c * 16 + b] != 0 {
                    let (x, y) = (x0 + (b % 4) * 4, y0 + (b / 4) * 4);
                    let mut r = [0i32; 16];
                    r.copy_from_slice(&self.res.luma[c][b * 16..b * 16 + 16]);
                    self.add_res_bypass(c, vb.wrapping_add(y * ls + x), ls, 4, 4, &r);
                }
            }
        }
    }

    fn reconstruct_comp(&mut self, i16_mode: u8, c: usize) -> Result<()> {
        if self.bypass() {
            return self.reconstruct_comp_bypass(i16_mode, c);
        }
        let qp = self.comp_qp(c);
        let (mbx, mby) = (self.mbx, self.mby);
        let (la, ta, tla) = (self.avail_left_i(), self.avail_top_i(), self.avail_topleft_i());
        let ls = self.stride(c);
        let vb = self.vb[(c > 0) as usize];
        match self.cur.kind {
            Kind::I16x16 => {
                if (i16_mode == 0 && !ta) || (i16_mode == 1 && !la) || (i16_mode == 3 && !(ta && la && tla)) {
                    return Err(Error::invalid_input("H.264 Intra16x16 prediction uses neighbours that are not available"));
                }
                let (x0, y0) = (mbx * 16, mby * 16);
                let mut top = [0i32; 16];
                let mut left = [0i32; 16];
                if ta {
                    for (i, t) in top.iter_mut().enumerate() {
                        *t = self.pix(c, x0 + i, y0 - 1);
                    }
                }
                if la {
                    for (j, l) in left.iter_mut().enumerate() {
                        *l = self.pix(c, x0 - 1, y0 + j);
                    }
                }
                let tl = if tla { self.pix(c, x0 - 1, y0 - 1) } else { 0 };
                if self.use_u8 {
                    let off = vb.wrapping_add(y0 * ls + x0);
                    let dst = self.plane8_mut(c);
                    predict_16x16_u8(i16_mode, &top, &left, tl, ta, la, &mut dst[off..], ls);
                } else {
                    let mut pred = [0u16; 256];
                    predict_16x16(i16_mode, &top, &left, tl, ta, la, &mut pred, self.bd);
                    let dst = self.plane_mut(c);
                    for y in 0..16 {
                        dst[vb.wrapping_add((y0 + y) * ls + x0)..vb.wrapping_add((y0 + y) * ls + x0 + 16)].copy_from_slice(&pred[y * 16..y * 16 + 16]);
                    }
                }
                // DC: inverse Hadamard, then scale
                let mut dcy = [0i32; 16];
                if self.cur.cbf_dc & (1 << c) != 0 {
                    let f = hadamard4(&self.res.dc[c]);
                    let lsd = self.scale.l4[c][(qp % 6) as usize][0];
                    for k in 0..16 {
                        dcy[k] = if qp >= 36 { f[k].wrapping_mul(lsd) << (qp / 6 - 6) } else { (f[k].wrapping_mul(lsd) + (1 << (5 - qp / 6))) >> (6 - qp / 6) };
                    }
                }
                for b in 0..16 {
                    let (bx, by) = (b % 4, b / 4);
                    let off = vb.wrapping_add((y0 + by * 4) * ls + x0 + bx * 4);
                    if self.cur.nnz[c * 16 + b] == 0 {
                        if dcy[b] != 0 {
                            self.add_idct4_dc(c, off, dcy[b], ls);
                        }
                    } else {
                        let mut co = self.scale4(&self.res.luma[c][b * 16..b * 16 + 16], c, qp, true);
                        co[0] = dcy[b];
                        if co.iter().any(|&v| v != 0) {
                            self.add_idct4(c, off, &co, ls);
                        }
                    }
                }
            }
            Kind::I4x4 => {
                for n in 0..16 {
                    let (bx, by) = block_pos(n);
                    let mode = self.cur.ipm[by * 4 + bx];
                    let e = self.edges_4x4(c, bx, by);
                    check_mode(mode, &e)?;
                    let (x, y) = (mbx * 16 + bx * 4, mby * 16 + by * 4);
                    let b = by * 4 + bx;
                    let nnz = self.cur.nnz[c * 16 + b];
                    let off = vb.wrapping_add(y * ls + x);
                    if self.use_u8 {
                        let dst = self.plane8_mut(c);
                        predict_nxn_u8(4, mode, &e, &mut dst[off..], ls);
                        if nnz == 0 {
                            continue;
                        }
                        if nnz == 1 && self.res.luma[c][b * 16] != 0 {
                            let v = self.res.luma[c][b * 16];
                            let ls0 = self.scale.l4[c][(qp % 6) as usize][0];
                            let dc = if qp >= 24 { v.wrapping_mul(ls0) << (qp / 6 - 4) } else { (v.wrapping_mul(ls0) + (1 << (3 - qp / 6))) >> (4 - qp / 6) };
                            self.add_idct4_dc(c, off, dc, ls);
                        } else {
                            let co = self.scale4(&self.res.luma[c][b * 16..b * 16 + 16], c, qp, false);
                            if co.iter().any(|&v| v != 0) {
                                self.add_idct4(c, off, &co, ls);
                            }
                        }
                        continue;
                    }
                    let mut pred = [0u16; 16];
                    predict_nxn(4, mode, &e, &mut pred, self.bd);
                    let maxv = self.maxv;
                    if nnz == 0 {
                        let dst = self.plane_mut(c);
                        for r in 0..4 {
                            dst[vb.wrapping_add((y + r) * ls + x)..vb.wrapping_add((y + r) * ls + x + 4)].copy_from_slice(&pred[r * 4..r * 4 + 4]);
                        }
                    } else if nnz == 1 && self.res.luma[c][b * 16] != 0 {
                        let v = self.res.luma[c][b * 16];
                        let ls0 = self.scale.l4[c][(qp % 6) as usize][0];
                        let dc = if qp >= 24 { v.wrapping_mul(ls0) << (qp / 6 - 4) } else { (v.wrapping_mul(ls0) + (1 << (3 - qp / 6))) >> (4 - qp / 6) };
                        let dst = self.plane_mut(c);
                        for r in 0..4 {
                            dst[vb.wrapping_add((y + r) * ls + x)..vb.wrapping_add((y + r) * ls + x + 4)].copy_from_slice(&pred[r * 4..r * 4 + 4]);
                        }
                        idct4_dc_add(dc, &mut dst[off..], ls, maxv);
                    } else {
                        let co = self.scale4(&self.res.luma[c][b * 16..b * 16 + 16], c, qp, false);
                        let has_avx2 = self.has_avx2;
                        let dst = self.plane_mut(c);
                        for r in 0..4 {
                            dst[vb.wrapping_add((y + r) * ls + x)..vb.wrapping_add((y + r) * ls + x + 4)].copy_from_slice(&pred[r * 4..r * 4 + 4]);
                        }
                        if co.iter().any(|&v| v != 0) {
                            idct4_add_with(&co, &mut dst[off..], ls, maxv, has_avx2);
                        }
                    }
                }
            }
            Kind::I8x8 => {
                for i8 in 0..4 {
                    let (bx, by) = ((i8 & 1) * 2, (i8 >> 1) * 2);
                    let mode = self.cur.ipm[by * 4 + bx];
                    let mut e = self.edges_8x8(c, i8);
                    check_mode(mode, &e)?;
                    filter_8x8_edges(&mut e);
                    let (x, y) = (mbx * 16 + bx * 4, mby * 16 + by * 4);
                    let off = vb.wrapping_add(y * ls + x);
                    let mut nz_count = 0u32;
                    for j in 0..4usize {
                        nz_count = nz_count.saturating_add(self.cur.nnz[c * 16 + (by + (j >> 1)) * 4 + bx + (j & 1)] as u32);
                    }
                    if self.use_u8 {
                        let dst = self.plane8_mut(c);
                        predict_nxn_u8(8, mode, &e, &mut dst[off..], ls);
                        if nz_count == 0 {
                            continue;
                        }
                        let lsv = &self.scale.l8[2 * c][(qp % 6) as usize];
                        let dc_lv = self.res.luma[c][i8 * 64];
                        if nz_count <= 4 && dc_lv != 0 && self.res.luma[c][i8 * 64 + 1..i8 * 64 + 64].iter().all(|&v| v == 0) {
                            let dc = if qp >= 36 { dc_lv.wrapping_mul(lsv[0]) << (qp / 6 - 6) } else { (dc_lv.wrapping_mul(lsv[0]) + (1 << (5 - qp / 6))) >> (6 - qp / 6) };
                            if dc != 0 {
                                self.add_idct8_dc(c, off, dc, ls);
                            }
                            continue;
                        }
                        let mut co = [0i32; 64];
                        let mut non_zero = false;
                        for k in 0..64 {
                            let v = self.res.luma[c][i8 * 64 + k];
                            if v != 0 {
                                co[k] = if qp >= 36 { v.wrapping_mul(lsv[k]) << (qp / 6 - 6) } else { (v.wrapping_mul(lsv[k]) + (1 << (5 - qp / 6))) >> (6 - qp / 6) };
                                non_zero |= co[k] != 0;
                            }
                        }
                        if non_zero {
                            self.add_idct8(c, off, &co, ls);
                        }
                        continue;
                    }
                    let mut pred = [0u16; 64];
                    predict_nxn(8, mode, &e, &mut pred, self.bd);
                    let maxv = self.maxv;
                    if nz_count == 0 {
                        let dst = self.plane_mut(c);
                        for r in 0..8 {
                            dst[vb.wrapping_add((y + r) * ls + x)..vb.wrapping_add((y + r) * ls + x + 8)].copy_from_slice(&pred[r * 8..r * 8 + 8]);
                        }
                        continue;
                    }
                    let lsv = &self.scale.l8[2 * c][(qp % 6) as usize];
                    let dc_lv = self.res.luma[c][i8 * 64];
                    if nz_count <= 4 && dc_lv != 0 && self.res.luma[c][i8 * 64 + 1..i8 * 64 + 64].iter().all(|&v| v == 0) {
                        let dc = if qp >= 36 { dc_lv.wrapping_mul(lsv[0]) << (qp / 6 - 6) } else { (dc_lv.wrapping_mul(lsv[0]) + (1 << (5 - qp / 6))) >> (6 - qp / 6) };
                        let dst = self.plane_mut(c);
                        for r in 0..8 {
                            dst[vb.wrapping_add((y + r) * ls + x)..vb.wrapping_add((y + r) * ls + x + 8)].copy_from_slice(&pred[r * 8..r * 8 + 8]);
                        }
                        if dc != 0 {
                            idct8_dc_add(dc, &mut dst[off..], ls, maxv);
                        }
                        continue;
                    }
                    let mut co = [0i32; 64];
                    let mut non_zero = false;
                    for k in 0..64 {
                        let v = self.res.luma[c][i8 * 64 + k];
                        if v != 0 {
                            co[k] = if qp >= 36 { v.wrapping_mul(lsv[k]) << (qp / 6 - 6) } else { (v.wrapping_mul(lsv[k]) + (1 << (5 - qp / 6))) >> (6 - qp / 6) };
                            non_zero |= co[k] != 0;
                        }
                    }
                    let has_avx2 = self.has_avx2;
                    let dst = self.plane_mut(c);
                    for r in 0..8 {
                        dst[vb.wrapping_add((y + r) * ls + x)..vb.wrapping_add((y + r) * ls + x + 8)].copy_from_slice(&pred[r * 8..r * 8 + 8]);
                    }
                    if non_zero {
                        idct8_add_with(&co, &mut dst[off..], ls, maxv, has_avx2);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    /// Scales one 4x4 block's levels. `list` selects the matrix (0 = intra Y, 1 = Cb, 2 = Cr);
    /// with `skip_dc` the DC position is left for the caller.
    fn scale4(&self, lv: &[i32], list: usize, qp: i32, skip_dc: bool) -> [i32; 16] {
        let mut c = [0i32; 16];
        let ls = &self.scale.l4[list][(qp % 6) as usize];
        for k in (skip_dc as usize)..16 {
            let v = lv[k];
            if v != 0 {
                c[k] = if qp >= 24 { v.wrapping_mul(ls[k]) << (qp / 6 - 4) } else { (v.wrapping_mul(ls[k]) + (1 << (3 - qp / 6))) >> (4 - qp / 6) };
            }
        }
        c
    }

    fn reconstruct_chroma(&mut self) -> Result<()> {
        if matches!(self.pic.cf, 0 | 3) {
            return Ok(());
        }
        let (mbx, mby) = (self.mbx, self.mby);
        let (la, ta, tla) = (self.avail_left_i(), self.avail_top_i(), self.avail_topleft_i());
        let mode = self.cur.chroma_mode;
        let inter = self.cur.kind == Kind::Inter;
        if !inter && ((mode == 1 && !la) || (mode == 2 && !ta) || (mode == 3 && !(la && ta && tla))) {
            return Err(Error::invalid_input("H.264 chroma prediction uses neighbours that are not available"));
        }
        let (cs, vb) = (self.rs[1], self.vb[1]);
        let chh = self.pic.ch;
        let (x0, y0) = (mbx * 8, mby * chh);
        let chroma_cbp = self.cur.cbp >> 4;
        for comp in 0..2usize {
            let plane = 1 + comp;
            if !inter {
                let mut top = [0i32; 8];
                let mut left = [0i32; 16];
                if ta {
                    for (i, t) in top.iter_mut().enumerate() {
                        *t = self.pix(plane, x0 + i, y0 - 1);
                    }
                }
                if la {
                    for (j, l) in left.iter_mut().enumerate().take(chh) {
                        *l = self.pix(plane, x0 - 1, y0 + j);
                    }
                }
                let tl = if tla { self.pix(plane, x0 - 1, y0 - 1) } else { 0 };
                if self.use_u8 {
                    let off = vb.wrapping_add(y0 * cs + x0);
                    let dst = self.plane8_mut(plane);
                    predict_chroma_u8(mode, &top, &left, tl, ta, la, &mut dst[off..], cs, chh);
                } else {
                    let mut pred = [0u16; 128];
                    predict_chroma(mode, &top, &left, tl, ta, la, &mut pred, self.bd, chh);
                    let dst = self.plane_mut(plane);
                    for y in 0..chh {
                        dst[vb.wrapping_add((y0 + y) * cs + x0)..vb.wrapping_add((y0 + y) * cs + x0 + 8)].copy_from_slice(&pred[y * 8..y * 8 + 8]);
                    }
                }
            }
            let list = if inter { 4 + comp } else { 1 + comp };
            if chroma_cbp == 0 {
                continue;
            }
            let has_dc = self.cur.cbf_dc & (2 << comp) != 0;
            if self.bypass() {
                // levels are residual samples; the DC levels sit at the first position of each block
                let mut dc = [0i32; 8];
                if has_dc {
                    let c = &self.res.cdc[comp];
                    if chh == 8 {
                        dc[..4].copy_from_slice(&c[..4]);
                    } else {
                        let m = [[c[0], c[2]], [c[1], c[5]], [c[3], c[6]], [c[4], c[7]]];
                        for r in 0..4 {
                            dc[2 * r] = m[r][0];
                            dc[2 * r + 1] = m[r][1];
                        }
                    }
                }
                let mut r = [0i32; 128];
                for blk in 0..chh / 2 {
                    let (bx, by) = (blk & 1, blk >> 1);
                    let has_ac = self.cur.nnz[16 + 8 * comp + by * 2 + bx] != 0;
                    for k in 0..16 {
                        r[(by * 4 + k / 4) * 8 + bx * 4 + k % 4] = if k == 0 {
                            dc[blk]
                        } else if has_ac {
                            self.res.cac[comp * 8 + blk][k]
                        } else {
                            0
                        };
                    }
                }
                if !inter && (mode == 1 || mode == 2) {
                    dpcm(&mut r, 8, chh, mode == 1);
                }
                self.add_res_bypass(plane, vb.wrapping_add(y0 * cs + x0), cs, 8, chh, &r);
                continue;
            }
            let qpc = chroma_qp(self.qp, self.pps.chroma_qp_offset[comp], self.bd) + self.qp_off;
            let mut dc = [0i32; 8];
            if has_dc {
                let c = &self.res.cdc[comp];
                if chh == 8 {
                    // 2x2 transform, then scale
                    let f = [c[0] + c[1] + c[2] + c[3], c[0] - c[1] + c[2] - c[3], c[0] + c[1] - c[2] - c[3], c[0] - c[1] - c[2] + c[3]];
                    let lsd = self.scale.l4[list][(qpc % 6) as usize][0];
                    for k in 0..4 {
                        dc[k] = (f[k].wrapping_mul(lsd) << (qpc / 6)) >> 5;
                    }
                } else {
                    // 2x4 transform of the DC levels, which are coded in a fixed non-raster order
                    let m = [[c[0], c[2]], [c[1], c[5]], [c[3], c[6]], [c[4], c[7]]];
                    const A: [[i32; 4]; 4] = [[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, -1, 1], [1, -1, 1, -1]];
                    let qdc = qpc + 3;
                    let lsd = self.scale.l4[list][(qdc % 6) as usize][0];
                    for r in 0..4 {
                        let (mut t0, mut t1) = (0i32, 0i32);
                        for k in 0..4 {
                            t0 += A[r][k] * m[k][0];
                            t1 += A[r][k] * m[k][1];
                        }
                        for (j, f) in [t0 + t1, t0 - t1].into_iter().enumerate() {
                            dc[2 * r + j] = if qdc >= 36 { f.wrapping_mul(lsd) << (qdc / 6 - 6) } else { (f.wrapping_mul(lsd) + (1 << (5 - qdc / 6))) >> (6 - qdc / 6) };
                        }
                    }
                }
            }
            for blk in 0..chh / 2 {
                let (bx, by) = (blk & 1, blk >> 1);
                let off = vb.wrapping_add((y0 + by * 4) * cs + x0 + bx * 4);
                if self.cur.nnz[16 + 8 * comp + by * 2 + bx] == 0 {
                    if dc[blk] != 0 {
                        self.add_idct4_dc(plane, off, dc[blk], cs);
                    }
                } else {
                    let mut cf = self.scale4(&self.res.cac[comp * 8 + blk], list, qpc, true);
                    cf[0] = dc[blk];
                    if cf.iter().any(|&v| v != 0) {
                        self.add_idct4(plane, off, &cf, cs);
                    }
                }
            }
        }
        Ok(())
    }

    fn edges_4x4(&self, c: usize, bx: usize, by: usize) -> Edges {
        let (la, ta, tla, tra) = (self.avail_left_i(), self.avail_top_i(), self.avail_topleft_i(), self.avail_topright_i());
        let have_left = bx > 0 || la;
        let have_top = by > 0 || ta;
        let have_tl = match (bx > 0, by > 0) {
            (true, true) => true,
            (false, true) => la,
            (true, false) => ta,
            (false, false) => tla,
        };
        let have_tr = if by == 0 {
            if bx < 3 {
                ta
            } else {
                tra
            }
        } else if bx == 3 {
            false
        } else {
            zorder(bx + 1, by - 1) < zorder(bx, by)
        };
        let (x0, y0) = (self.mbx * 16 + bx * 4, self.mby * 16 + by * 4);
        let mut e = Edges { top: [0; 16], left: [0; 8], topleft: 0, have_top, have_left, have_topleft: have_tl };
        if have_top {
            for i in 0..4 {
                e.top[i] = self.pix(c, x0 + i, y0 - 1);
            }
            for i in 4..8 {
                e.top[i] = if have_tr { self.pix(c, x0 + i, y0 - 1) } else { e.top[3] };
            }
        }
        if have_left {
            for j in 0..4 {
                e.left[j] = self.pix(c, x0 - 1, y0 + j);
            }
        }
        if have_tl {
            e.topleft = self.pix(c, x0 - 1, y0 - 1);
        }
        e
    }

    fn edges_8x8(&self, c: usize, i8: usize) -> Edges {
        let (la, ta, tla, tra) = (self.avail_left_i(), self.avail_top_i(), self.avail_topleft_i(), self.avail_topright_i());
        let (bx, by) = (i8 & 1, i8 >> 1);
        let have_left = bx > 0 || la;
        let have_top = by > 0 || ta;
        let have_tl = match (bx > 0, by > 0) {
            (true, true) => true,
            (false, true) => la,
            (true, false) => ta,
            (false, false) => tla,
        };
        let have_tr = match i8 {
            0 => ta,
            1 => tra,
            2 => true,
            _ => false,
        };
        let (x0, y0) = (self.mbx * 16 + bx * 8, self.mby * 16 + by * 8);
        let mut e = Edges { top: [0; 16], left: [0; 8], topleft: 0, have_top, have_left, have_topleft: have_tl };
        if have_top {
            for i in 0..8 {
                e.top[i] = self.pix(c, x0 + i, y0 - 1);
            }
            for i in 8..16 {
                e.top[i] = if have_tr { self.pix(c, x0 + i, y0 - 1) } else { e.top[7] };
            }
        }
        if have_left {
            for j in 0..8 {
                e.left[j] = self.pix(c, x0 - 1, y0 + j);
            }
        }
        if have_tl {
            e.topleft = self.pix(c, x0 - 1, y0 - 1);
        }
        e
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BlockKind {
    LumaDc,
    LumaAc,
    Luma4x4,
    ChromaDc,
    ChromaAc,
    Luma8x8,
}

/// A directional mode may only use neighbours the stream provides.
fn check_mode(mode: u8, e: &Edges) -> Result<()> {
    let ok = match mode {
        V_PRED | DDL_PRED | VL_PRED => e.have_top,
        H_PRED | HU_PRED => e.have_left,
        DC_PRED => true,
        DDR_PRED | VR_PRED | HD_PRED => e.have_top && e.have_left && e.have_topleft,
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(Error::invalid_input("H.264 intra prediction mode uses neighbours that are not available"))
    }
}
