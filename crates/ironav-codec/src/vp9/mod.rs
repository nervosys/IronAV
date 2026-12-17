//! A software VP9 decoder.
//!
//! Handles profiles 0 to 3 (8, 10 and 12 bit output), every subsampling (4:2:0, 4:2:2, 4:4:0, 4:4:4),
//! tiles, segmentation, compound prediction, and superframes. Reference frames of a different size
//! than the frame being decoded (spatial resampling) are refused.

#![allow(dead_code)]

mod adapt;
mod block;
mod dec;
mod enc;
mod header;
mod intrapred;
mod itx;
mod lpf;
mod lpf_dsp;
mod mvs;
mod rac;
mod recon;
mod tables;

pub use enc::Vp9Encoder;

use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use ironav_core::{ColorInfo, Decoder, Error, ErrorCode, Frame as OutFrame, Packet, PixelFormat, Result, VideoFrame};

use crate::plane_copy::{copy_u16_window, PlanePool};
use dec::*;
use header::*;
use rac::Rac;
use tables::*;

fn nolf_enabled() -> bool {
    static NOLF: OnceLock<bool> = OnceLock::new();
    *NOLF.get_or_init(|| std::env::var_os("IRONAV_VP9_NOLF").is_some())
}

fn recycle_arc(pool: &mut Vec<Pic>, old: Option<Arc<Pic>>) {
    if let Some(a) = old {
        if let Ok(p) = Arc::try_unwrap(a) {
            if pool.len() < 16 {
                pool.push(p);
            }
        }
    }
}

fn err(msg: &str) -> Error {
    Error::new(ErrorCode::UnsupportedCodec, msg.to_string())
}

fn bad(e: HeaderError) -> Error {
    match e {
        HeaderError::Invalid(m) => Error::new(ErrorCode::InvalidInput, m.to_string()),
        HeaderError::Unsupported(m) => err(m),
    }
}

pub struct Vp9Decoder {
    st: HeaderState,
    refs: [Option<Arc<Pic>>; 8],
    last_pic: Option<Arc<Pic>>,
    segmap_ref: Option<Vec<u8>>,
    prev_seg: (bool, bool),
    last_keyframe: bool,
    /// The colour of the latest key or intra-only frame, which is where VP9 states it.
    color: Option<ColorInfo>,
    out: Vec<OutFrame>,
    /// Picture buffers for the threads that decode tile columns, reused from frame to frame.
    pool: Vec<Pic>,
    /// Output plane buffers returned via `Decoder::recycle`.
    out_pool: PlanePool,
}

impl Vp9Decoder {
    pub fn new() -> Self {
        Vp9Decoder {
            st: HeaderState::new(),
            refs: Default::default(),
            last_pic: None,
            segmap_ref: None,
            prev_seg: (false, false),
            last_keyframe: false,
            color: None,
            out: Vec::new(),
            pool: Vec::new(),
            out_pool: PlanePool::default(),
        }
    }

    fn emit(&mut self, p: &Pic) -> Result<()> {
        let pix_fmt = match (p.bpp, p.ss_h, p.ss_v) {
            (8, true, true) => PixelFormat::Yuv420p,
            (8, true, false) => PixelFormat::Yuv422p,
            (8, false, true) => PixelFormat::Yuv440p,
            (8, false, false) => PixelFormat::Yuv444p,
            (10, true, true) => PixelFormat::Yuv420p10,
            (10, true, false) => PixelFormat::Yuv422p10,
            (10, false, true) => PixelFormat::Yuv440p10,
            (10, false, false) => PixelFormat::Yuv444p10,
            (12, true, true) => PixelFormat::Yuv420p12,
            (12, true, false) => PixelFormat::Yuv422p12,
            (12, false, true) => PixelFormat::Yuv440p12,
            (12, false, false) => PixelFormat::Yuv444p12,
            _ => return Err(err("VP9 pixel format has no output format")),
        };
        let wide = p.bpp > 8;
        let mut planes = Vec::with_capacity(3);
        for pl in 0..3 {
            let (w, h) = if pl == 0 { (p.w, p.h) } else { ((p.w + p.ss_h as usize) >> p.ss_h as usize, (p.h + p.ss_v as usize) >> p.ss_v as usize) };
            let buf = self.out_pool.take((w * h) << usize::from(wide));
            planes.push(copy_u16_window(buf, &p.planes[pl], p.stride[pl], (0, 0), (w, h), wide));
        }
        self.out.push(OutFrame::Video(VideoFrame { width: p.w as u32, height: p.h as u32, pix_fmt, pts: p.pts, planes }));
        Ok(())
    }

    fn decode_frame(&mut self, data: &[u8], pts: i64) -> Result<()> {
        let mut infos: [Option<RefInfo>; 8] = [None; 8];
        for i in 0..8 {
            infos[i] = self.refs[i].as_ref().map(|p| p.info());
        }
        let retain_segmap = self.segmap_ref.is_some() && (!self.prev_seg.0 || !self.prev_seg.1);
        let mut h = parse_uncompressed(data, &mut self.st, &infos).map_err(bad)?;
        if h.keyframe || h.intraonly {
            self.color = color_of(h.color_space, h.full_range);
        }
        if h.show_existing {
            let p = self.refs[h.show_existing_idx].clone().ok_or_else(|| Error::new(ErrorCode::InvalidInput, "requested reference not available".to_string()))?;
            return self.emit(&p);
        }
        let comp = &data[h.uncompressed_size..h.uncompressed_size + h.compressed_size];
        let (probs, coef) = parse_compressed(comp, &mut h, &self.st).map_err(bad)?;

        let intra = h.keyframe || h.intraonly;
        let src: Option<Arc<Pic>> = if !intra && !h.errorres { self.last_pic.clone() } else { None };
        if !retain_segmap || intra {
            self.segmap_ref = src.as_ref().map(|p| p.segmap.clone());
        }
        let (cur, cur_reused) = Pic::from_pool_raw(&mut self.pool, h.width, h.height, h.ss_h, h.ss_v, h.bpp, pts);
        if src.as_ref().is_none_or(|p| p.w != cur.w || p.h != cur.h) {
            self.segmap_ref = None;
        }

        let mut d = Dec::new(h.clone(), probs, coef, cur);
        d.segmap_ref = self.segmap_ref.clone();
        d.pool = std::mem::take(&mut self.pool);
        if !intra {
            for i in 0..3 {
                d.refs[i] = self.refs[h.refidx[i]].clone();
            }
        }
        d.prev = if h.use_last_frame_mvs { src.clone() } else { None };
        drop(src);

        if h.refreshctx && h.parallelmode {
            let ctx = &mut self.st.prob_ctx[h.framectxid];
            for i in 0..4 {
                for j in 0..2 {
                    for k in 0..2 {
                        for l in 0..6 {
                            for m in 0..6 {
                                ctx.coef[i][j][k][l][m].copy_from_slice(&d.coef[i][j][k][l][m][..3]);
                            }
                        }
                    }
                }
                if h.txfmmode as usize == i {
                    break;
                }
            }
            ctx.p = d.p;
        }

        let tiles = &data[h.uncompressed_size + h.compressed_size..];
        let res = d.decode_tiles(tiles, cur_reused);
        self.pool = std::mem::take(&mut d.pool);
        res.map_err(|m| Error::new(ErrorCode::InvalidInput, m.to_string()))?;

        if h.refreshctx && !h.parallelmode {
            adapt::adapt_probs(&d, &mut self.st, self.last_keyframe);
        }
        if !nolf_enabled() {
            d.loopfilter(h.lf_sharpness);
        }

        let Dec { cur, refs, prev, .. } = d;
        drop(refs);
        drop(prev);
        let pic = Arc::new(cur);
        for i in 0..8 {
            if h.refreshrefmask & (1 << i) != 0 {
                let old = self.refs[i].replace(pic.clone());
                recycle_arc(&mut self.pool, old);
            }
        }
        let old_last = self.last_pic.replace(pic.clone());
        recycle_arc(&mut self.pool, old_last);
        self.st.last_invisible = h.invisible;
        self.st.last_size = Some((h.width, h.height));
        self.last_keyframe = h.keyframe;
        self.prev_seg = (h.seg.enabled, h.seg.update_map);
        if !h.invisible {
            self.emit(&pic)?;
        }
        Ok(())
    }
}

impl Default for Vp9Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Splits a packet into its frames using the superframe index, if it has one.
fn split_superframe(data: &[u8]) -> Vec<&[u8]> {
    if let Some(&last) = data.last() {
        if last & 0xe0 == 0xc0 {
            let frames = (last & 7) as usize + 1;
            let mag = ((last >> 3) & 3) as usize + 1;
            let idx = 2 + mag * frames;
            if data.len() >= idx && data[data.len() - idx] == last {
                let mut out = Vec::new();
                let mut pos = 0;
                let table = &data[data.len() - idx + 1..];
                for f in 0..frames {
                    let mut sz = 0usize;
                    for b in 0..mag {
                        sz |= (table[f * mag + b] as usize) << (8 * b);
                    }
                    if pos + sz > data.len() - idx {
                        break;
                    }
                    if sz > 0 {
                        out.push(&data[pos..pos + sz]);
                    }
                    pos += sz;
                }
                return out;
            }
        }
    }
    vec![data]
}

/// The H.273 code points for a VP9 color_space. VP9 has no transfer field, so BT.2020 leaves it
/// unspecified (2): the stream could be SDR, PQ or HLG, and only the container says (the player
/// takes the container's description when the transfer is unspecified). `None` for an
/// unknown or reserved colour space.
fn color_of(color_space: u8, full_range: bool) -> Option<ColorInfo> {
    let (primaries, transfer, matrix) = match color_space {
        1 | 3 => (6, 6, 6),
        2 => (1, 1, 1),
        4 => (7, 7, 7),
        5 => (9, 2, 9),
        7 => (1, 13, 0),
        _ => return None,
    };
    Some(ColorInfo { primaries, transfer, matrix, full_range })
}

impl Decoder for Vp9Decoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<OutFrame>> {
        for f in split_superframe(&packet.data) {
            self.decode_frame(f, packet.pts)?;
        }
        Ok(std::mem::take(&mut self.out))
    }

    fn flush(&mut self) -> Result<Vec<OutFrame>> {
        Ok(std::mem::take(&mut self.out))
    }

    fn color_info(&self) -> Option<ColorInfo> {
        self.color
    }

    fn reset(&mut self) -> bool {
        let pool = std::mem::take(&mut self.pool);
        let out_pool = std::mem::take(&mut self.out_pool);
        *self = Self { pool, out_pool, ..Self::new() };
        true
    }

    fn recycle(&mut self, frame: OutFrame) {
        if let OutFrame::Video(v) = frame {
            self.out_pool.give(v.planes);
        }
    }
}

fn set_tile_offset(idx: usize, log2_n: u32, n: usize) -> (usize, usize) {
    let start = ((idx * n) >> log2_n).min(n) << 3;
    let end = (((idx + 1) * n) >> log2_n).min(n) << 3;
    (start, end)
}

impl Dec {
    fn decode_tiles(&mut self, mut data: &[u8], cur_reused: bool) -> std::result::Result<(), &'static str> {
        let tile_rows = 1usize << self.h.log2_tile_rows;
        let tile_cols = 1usize << self.h.log2_tile_cols;
        let keyintra = self.keyintra();

        for v in self.above_partition.iter_mut() {
            *v = 0;
        }
        for v in self.above_skip.iter_mut() {
            *v = 0;
        }
        for v in self.above_mode.iter_mut() {
            *v = if keyintra { DC_PRED } else { NEARESTMV };
        }
        for v in self.above_y_nnz.iter_mut() {
            *v = 0;
        }
        for p in 0..2 {
            for v in self.above_uv_nnz[p].iter_mut() {
                *v = 0;
            }
        }
        for v in self.above_segpred.iter_mut() {
            *v = 0;
        }

        // Every tile's data, by tile column and then tile row.
        let mut racs: Vec<Vec<Rac>> = (0..tile_cols).map(|_| Vec::with_capacity(tile_rows)).collect();
        for tile_row in 0..tile_rows {
            for tile_col in 0..tile_cols {
                let size = if tile_col == tile_cols - 1 && tile_row == tile_rows - 1 {
                    data.len()
                } else {
                    if data.len() < 4 {
                        return Err("truncated tile size");
                    }
                    let s = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as usize;
                    data = &data[4..];
                    s
                };
                if size > data.len() {
                    return Err("tile larger than the frame data");
                }
                let mut r = Rac::new(&data[..size]).ok_or("empty tile")?;
                if r.get(128) {
                    return Err("tile marker bit set");
                }
                racs[tile_col].push(r);
                data = &data[size..];
            }
        }

        // Tile columns depend on nothing outside themselves, so several are decoded at once, each by a
        // fork with its own picture, and their columns are merged back afterwards. Job 0 writes directly
        // into `self.cur` so its columns need no merge.
        let threads = thread_count().min(tile_cols);
        if threads <= 1 {
            if cur_reused {
                self.cur.clear_cols(0, self.sb_cols * 8);
            }
            for (tile_col, r) in racs.into_iter().enumerate() {
                self.decode_tile_col(tile_col, r)?;
            }
            return Ok(());
        }
        let per = tile_cols.div_ceil(threads);
        let (log2_cols, sb_cols) = (self.h.log2_tile_cols, self.sb_cols);
        let range = |first: usize| {
            let last = (first + per).min(tile_cols) - 1;
            (set_tile_offset(first, log2_cols, sb_cols).0, set_tile_offset(last, log2_cols, sb_cols).1)
        };
        struct Job {
            first: usize,
            cols_range: (usize, usize),
            racs: Vec<Vec<Rac>>,
            dec: Dec,
            reused: bool,
            res: std::result::Result<(), &'static str>,
        }
        let mut jobs: Vec<Mutex<Job>> = Vec::with_capacity(threads);
        let mut it = racs.into_iter();
        let like = self.cur.info();
        let pts = self.cur.pts;
        for (job_idx, first) in (0..tile_cols).step_by(per).enumerate() {
            let (cur, reused) = if job_idx == 0 {
                (std::mem::replace(&mut self.cur, Pic::empty()), cur_reused)
            } else {
                Pic::from_pool_raw(&mut self.pool, like.w, like.h, like.ss_h, like.ss_v, like.bpp, pts)
            };
            let dec = self.fork_with(cur);
            jobs.push(Mutex::new(Job {
                first,
                cols_range: range(first),
                racs: it.by_ref().take(per).collect(),
                dec,
                reused,
                res: Ok(()),
            }));
        }
        crate::pool::run(jobs.len(), |idx| {
            let mut j = jobs[idx].lock().unwrap_or_else(PoisonError::into_inner);
            let (col_start, col_end) = j.cols_range;
            if j.reused {
                j.dec.cur.clear_cols(col_start, col_end);
            }
            let first = j.first;
            let cols = std::mem::take(&mut j.racs);
            let mut r = Ok(());
            for (i, rac) in cols.into_iter().enumerate() {
                if let Err(e) = j.dec.decode_tile_col(first + i, rac) {
                    r = Err(e);
                    break;
                }
            }
            j.res = r;
        });
        let mut done: Vec<Job> = jobs.into_iter().map(|m| m.into_inner().unwrap_or_else(PoisonError::into_inner)).collect();
        let mut first_err = None;
        for j in &done {
            if j.res.is_err() && first_err.is_none() {
                first_err = Some(j.res);
            }
        }
        let job0 = done.remove(0);
        self.cur = job0.dec.cur;
        self.lflvl = job0.dec.lflvl;
        self.counts = job0.dec.counts;
        if let Some(err) = first_err {
            for j in done {
                if self.pool.len() < 16 {
                    self.pool.push(j.dec.cur);
                }
            }
            return err;
        }
        for j in done {
            let (col_start, col_end) = j.cols_range;
            self.merge_cols(&j.dec, col_start, col_end);
            if self.pool.len() < 16 {
                self.pool.push(j.dec.cur);
            }
        }
        Ok(())
    }

    /// Decodes one tile column, top to bottom through every tile row.
    fn decode_tile_col(&mut self, tile_col: usize, racs: Vec<Rac>) -> std::result::Result<(), &'static str> {
        let keyintra = self.keyintra();
        let (col_start, col_end) = set_tile_offset(tile_col, self.h.log2_tile_cols, self.sb_cols);
        self.tile_col_start = col_start;
        for (tile_row, rac) in racs.into_iter().enumerate() {
            let (row_start, row_end) = set_tile_offset(tile_row, self.h.log2_tile_rows, self.sb_rows);
            self.c = rac;
            let mut row = row_start;
            while row < row_end {
                self.left_partition = [0; 8];
                self.left_skip = [0; 8];
                self.left_mode = [if keyintra { DC_PRED } else { NEARESTMV }; 16];
                self.left_y_nnz = [0; 16];
                self.left_uv_nnz = [[0; 16]; 2];
                self.left_segpred = [0; 8];
                let mut col = col_start;
                while col < col_end {
                    let sb = (row >> 3) * self.sb_cols + (col >> 3);
                    self.lflvl[sb] = Filt::default();
                    self.decode_sb(row, col, 0)?;
                    col += 8;
                }
                row += 8;
            }
        }
        Ok(())
    }

    fn decode_sb(&mut self, row: usize, col: usize, bl: usize) -> std::result::Result<(), &'static str> {
        let c = ((self.above_partition[col] >> (3 - bl)) & 1) as usize | ((((self.left_partition[row & 7] >> (3 - bl)) & 1) as usize) << 1);
        let p: [u8; 3] = if self.keyintra() { DEFAULT_KF_PARTITION_PROBS[bl][c] } else { self.p.partition[bl][c] };
        let hbs = 4usize >> bl;
        let bp: usize;
        if bl == 3 {
            bp = self.c.tree(&PARTITION_TREE, &p);
            self.decode_block(row, col, bl, bp)?;
        } else if col + hbs < self.cols {
            if row + hbs < self.rows {
                bp = self.c.tree(&PARTITION_TREE, &p);
                match bp {
                    0 => self.decode_block(row, col, bl, bp)?,
                    1 => {
                        self.decode_block(row, col, bl, bp)?;
                        self.decode_block(row + hbs, col, bl, bp)?;
                    }
                    2 => {
                        self.decode_block(row, col, bl, bp)?;
                        self.decode_block(row, col + hbs, bl, bp)?;
                    }
                    _ => {
                        self.decode_sb(row, col, bl + 1)?;
                        self.decode_sb(row, col + hbs, bl + 1)?;
                        self.decode_sb(row + hbs, col, bl + 1)?;
                        self.decode_sb(row + hbs, col + hbs, bl + 1)?;
                    }
                }
            } else if self.c.get(p[1]) {
                bp = 3;
                self.decode_sb(row, col, bl + 1)?;
                self.decode_sb(row, col + hbs, bl + 1)?;
            } else {
                bp = 1;
                self.decode_block(row, col, bl, bp)?;
            }
        } else if row + hbs < self.rows {
            if self.c.get(p[2]) {
                bp = 3;
                self.decode_sb(row, col, bl + 1)?;
                self.decode_sb(row + hbs, col, bl + 1)?;
            } else {
                bp = 2;
                self.decode_block(row, col, bl, bp)?;
            }
        } else {
            bp = 3;
            self.decode_sb(row, col, bl + 1)?;
        }
        self.counts.partition[bl][c][bp] += 1;
        Ok(())
    }
}

#[cfg(test)]
mod color_tests {
    use super::*;

    #[test]
    fn color_spaces_map_to_code_points() {
        assert_eq!(color_of(2, false), Some(ColorInfo { primaries: 1, transfer: 1, matrix: 1, full_range: false }));
        assert_eq!(color_of(5, true), Some(ColorInfo { primaries: 9, transfer: 2, matrix: 9, full_range: true }));
        assert_eq!(color_of(7, true), Some(ColorInfo { primaries: 1, transfer: 13, matrix: 0, full_range: true }));
        assert_eq!(color_of(1, false).map(|c| c.matrix), Some(6));
        assert_eq!(color_of(0, true), None);
        assert_eq!(color_of(6, true), None);
    }
}
