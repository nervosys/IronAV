//! A software AV1 decoder: key, intra-only and inter frames at 8, 10 and 12 bits, every
//! subsampling, tiles, palettes, intra block filters, lossless coding, every inter tool (compound
//! modes, masks, inter-intra, OBMC, warped and global motion, reference scaling, temporal motion
//! vectors), intra block copy, the deblocking filter, CDEF, loop restoration, quantiser matrices
//! and film grain. Superres upscales the decoded frame after CDEF, before loop restoration.

pub mod block;
pub mod cdef;
pub mod cdf_tables;
pub mod enc;
pub use enc::Av1Encoder;
pub mod film_grain;
pub mod grain_tables;
pub mod inter;
pub mod inter_tables;
pub mod intermode;
pub mod ipred;
pub mod itx;
pub mod itx1d;
pub mod lf;
pub mod lr;
pub mod mvpred;
pub mod obu;
pub mod qm_tables;
pub mod quant_tables;
pub mod scan_tables;
pub mod superres;
pub mod symbol;
pub mod tables;

use std::sync::{Arc, Mutex, PoisonError};

use ironav_core::{ColorInfo, Decoder, Error, ErrorCode, Frame, HdrMetadata, Packet, PixelFormat, Result, VideoFrame};

use crate::plane_copy::{copy_u16_window, PlanePool};
use block::{FrameDec, Picture};
use ipred::Plane;
use obu::*;
use symbol::Cdfs;

fn unsupported(msg: &str) -> Error {
    Error::new(ErrorCode::UnsupportedFormat, format!("AV1: {msg}"))
}

/// The post filters of a decoded frame, in the spec's order: deblocking, CDEF on the frame at its
/// downscaled width, superres upscaling, then loop restoration on the upscaled frame. Restoration
/// reads the deblocked planes beside each stripe, so they are kept (and upscaled) before CDEF.
pub(crate) fn postfilter(f: &mut FrameDec, threads: usize) {
    if f.h.lf_level[0] != 0 || f.h.lf_level[1] != 0 {
        lf::deblock(f, threads);
    }
    let mut deblocked = f.h.uses_lr.then(|| f.planes.clone());
    cdef::cdef_with_pre(f, deblocked.as_ref(), threads);
    if let Some(pre) = deblocked.as_mut() {
        superres::upscale(f, pre);
    }
    superres::upscale_in_place(f);
    if let Some(pre) = deblocked {
        lr::loop_restore(f, &pre, threads);
    }
}

/// A plane's rows from `row0` on, for one thread to filter: `data` holds whole rows of `stride`.
pub(crate) struct Band<'a> {
    pub data: &'a mut [u16],
    pub stride: usize,
    pub row0: usize,
}

/// Splits a plane into bands of `rows` rows, each with its first row.
pub(crate) fn bands(p: &mut Plane, rows: usize) -> impl Iterator<Item = Band<'_>> {
    let stride = p.stride;
    p.data.chunks_mut(stride * rows).enumerate().map(move |(k, data)| Band { data, stride, row0: k * rows })
}

/// Runs `job` on every item, sharing the items round-robin over `threads` threads via the
/// persistent codec thread pool (on the caller's thread when that is 1).
pub(crate) fn for_each_par<T: Send>(items: Vec<T>, threads: usize, job: impl Fn(T) + Sync) {
    let n = threads.min(items.len()).max(1);
    if n == 1 {
        items.into_iter().for_each(job);
        return;
    }
    let mut per: Vec<Vec<T>> = (0..n).map(|_| Vec::new()).collect();
    for (i, it) in items.into_iter().enumerate() {
        per[i % n].push(it);
    }
    let buckets: Vec<std::sync::Mutex<Vec<T>>> = per.into_iter().map(std::sync::Mutex::new).collect();
    crate::pool::run(n, |i| {
        let batch = std::mem::take(&mut *buckets[i].lock().unwrap_or_else(std::sync::PoisonError::into_inner));
        batch.into_iter().for_each(&job);
    });
}

#[derive(Clone)]
struct RefSlot {
    pic: Arc<Picture>,
    state: RefState,
    /// The CDFs the frame ended with, for frames that load them.
    cdfs: Arc<Cdfs>,
}

/// The frame whose tile groups are being decoded.
struct Current {
    f: FrameDec,
    cdf: Box<Cdfs>,
    saved: Option<Box<Cdfs>>,
}

pub struct Av1Decoder {
    seq: Option<SequenceHeader>,
    refs: [Option<RefSlot>; 8],
    cur: Option<Current>,
    out: Vec<Frame>,
    /// The threads the tiles and the post filters may use (1: the caller's thread).
    threads: usize,
    /// HDR metadata from the metadata OBUs seen so far.
    hdr: HdrMetadata,
    /// Output plane buffers returned via `Decoder::recycle`.
    out_pool: PlanePool,
}

impl Av1Decoder {
    /// `extradata` is the av1C box (or Matroska CodecPrivate), whose config OBUs may hold the
    /// sequence header. The tiles of a frame and its post filters use up to as many threads as the
    /// machine has (12 at most).
    pub fn new(extradata: &[u8]) -> Self {
        Self::with_threads(extradata, std::thread::available_parallelism().map_or(1, |n| n.get()).min(12))
    }

    /// As `new`, with the tiles and post filters on up to `threads` threads; 1 runs them on the
    /// caller's thread. The output is the same either way.
    pub fn with_threads(extradata: &[u8], threads: usize) -> Self {
        let mut d = Av1Decoder {
            seq: None,
            refs: Default::default(),
            cur: None,
            out: Vec::new(),
            threads: threads.max(1),
            hdr: HdrMetadata::default(),
            out_pool: PlanePool::default(),
        };
        if extradata.len() > 4 && extradata[0] & 0x80 != 0 {
            if let Ok(obus) = split_obus(&extradata[4..]) {
                for o in obus.iter().filter(|o| o.kind == OBU_SEQUENCE_HEADER) {
                    d.seq = parse_sequence_header(o.payload).ok();
                }
            }
        }
        d
    }

    fn ref_info(&self) -> RefInfo {
        RefInfo { slots: std::array::from_fn(|i| self.refs[i].as_ref().map(|s| s.state.clone())) }
    }

    /// The frame's decoding state: its references, the CDFs and segment ids of its primary
    /// reference frame, and its motion field.
    fn start_frame(&self, seq: SequenceHeader, h: FrameHeader) -> Result<Current> {
        let primary = (h.primary_ref_frame != 7).then(|| h.ref_frame_idx[h.primary_ref_frame as usize]);
        let cdf = match primary {
            Some(i) => {
                let s = self.refs[i].as_ref().ok_or_else(|| invalid("the primary reference frame is missing"))?;
                Box::new((*s.cdfs).clone())
            }
            None => Cdfs::new(h.base_q_idx),
        };
        let intra = h.frame_is_intra();
        let mut f = FrameDec::new(seq, h);
        if !intra {
            for i in 0..7 {
                let s = self.refs[f.h.ref_frame_idx[i]].as_ref().ok_or_else(|| invalid("a reference frame is missing"))?;
                f.refs[i + 1] = Some(s.pic.clone());
            }
        }
        if let Some(s) = primary.and_then(|i| self.refs[i].as_ref()) {
            if s.pic.mi_rows == f.h.mi_rows && s.pic.mi_cols == f.h.mi_cols && !s.pic.seg_ids.is_empty() {
                f.prev_seg = Some(s.pic.clone());
            }
        }
        if f.h.use_ref_frame_mvs {
            f.setup_motion_field();
        }
        Ok(Current { f, cdf, saved: None })
    }

    fn temporal_unit(&mut self, data: &[u8], pts: i64) -> Result<()> {
        for o in split_obus(data)? {
            let (tid, sid) = o.ext.map_or((0, 0), |(t, s)| (t as u32, s as u32));
            if let (Some(_), Some(seq)) = (o.ext, &self.seq) {
                if seq.op_idc != 0 && ((seq.op_idc >> tid) & 1 == 0 || (seq.op_idc >> (sid + 8)) & 1 == 0) {
                    continue;
                }
            }
            match o.kind {
                OBU_SEQUENCE_HEADER => self.seq = Some(parse_sequence_header(o.payload)?),
                OBU_FRAME_HEADER | OBU_REDUNDANT_FRAME_HEADER | OBU_FRAME => {
                    if o.kind != OBU_FRAME && self.cur.is_some() {
                        continue;
                    }
                    let seq = self.seq.clone().ok_or_else(|| invalid("a frame before any sequence header"))?;
                    let h = parse_frame_header(o.payload, &seq, &self.ref_info(), tid, sid)?;
                    if h.show_existing_frame {
                        self.show_existing(&h, pts)?;
                        continue;
                    }
                    let rest = h.header_bytes;
                    self.cur = Some(self.start_frame(seq, h)?);
                    if o.kind == OBU_FRAME {
                        self.tile_group(&o.payload[rest..], pts)?;
                    }
                }
                OBU_TILE_GROUP => self.tile_group(o.payload, pts)?,
                OBU_METADATA => parse_metadata_obu(o.payload, &mut self.hdr),
                _ => {}
            }
        }
        Ok(())
    }

    fn tile_group(&mut self, data: &[u8], pts: i64) -> Result<()> {
        let Some(cur) = self.cur.as_mut() else {
            return Err(invalid("a tile group without a frame header"));
        };
        let res = Self::tiles(cur, data, self.threads);
        let last = match res {
            Ok(l) => l,
            Err(e) => {
                self.cur = None;
                return Err(e);
            }
        };
        if last {
            self.finish(pts)?;
        }
        Ok(())
    }

    /// Decodes a tile group's tiles; returns whether it held the frame's last tile.
    fn tiles(cur: &mut Current, data: &[u8], threads: usize) -> Result<bool> {
        let h = &cur.f.h;
        let num = h.num_tiles();
        let mut b = Bits::new(data);
        let (start, end) = if num > 1 && b.flag()? {
            let bits = h.tile_cols_log2 + h.tile_rows_log2;
            (b.f(bits)? as usize, b.f(bits)? as usize)
        } else {
            (0, num - 1)
        };
        if end >= num || start > end {
            return Err(invalid("tile group tile range out of bounds"));
        }
        b.byte_align();
        let mut p = b.byte_pos();
        let (cols, tsb, ctx_tile) = (h.tile_cols, h.tile_size_bytes, h.context_update_tile_id);
        let mut tiles = Vec::with_capacity(end + 1 - start);
        for tn in start..=end {
            let size = if tn == end {
                data.len().checked_sub(p).ok_or_else(|| invalid("tile group too short"))?
            } else {
                let b = data.get(p..p + tsb).ok_or_else(|| invalid("tile size runs past the tile group"))?;
                p += tsb;
                b.iter().rev().fold(0usize, |a, &x| (a << 8) | x as usize) + 1
            };
            tiles.push((tn, data.get(p..p + size).ok_or_else(|| invalid("tile runs past the tile group"))?));
            p += size;
        }
        // Intra block copy predicts from the frame being decoded, so its tiles decode in place.
        if threads > 1 && tiles.len() > 1 && !h.allow_intrabc {
            for (tn, res) in Self::tiles_par(&mut cur.f, &cur.cdf, &tiles, threads) {
                let out = res?;
                if tn == ctx_tile {
                    cur.saved = Some(out);
                }
            }
        } else {
            for (tn, tile) in tiles {
                let out = cur.f.decode_tile(tile, tn / cols, tn % cols, cur.cdf.clone())?;
                if tn == ctx_tile {
                    cur.saved = Some(out);
                }
            }
        }
        Ok(end == num - 1)
    }

    /// Decodes `tiles` (tile numbers and data) on up to `threads` threads: each tile from `cdf`
    /// into a worker of its own (`FrameShared::tile_worker`), which then writes its outputs into
    /// the tile's part of `f` (`FrameDec::split_outputs`). Returns each tile's final CDFs or
    /// error, in tile order. When a tile fails, `f` is left part decoded.
    fn tiles_par(f: &mut FrameDec, cdf: &Cdfs, tiles: &[(usize, &[u8])], threads: usize) -> Vec<(usize, Result<Box<Cdfs>>)> {
        let cols = f.h.tile_cols;
        let shared = f.shared();
        let next = std::sync::atomic::AtomicUsize::new(0);
        type Done = (usize, Result<Box<Cdfs>>, [lr::Units; 3], [usize; 4]);
        let mut done: Vec<Done> = {
            let outs: Vec<Mutex<Option<block::TileOut>>> = f.split_outputs().into_iter().map(|o| Mutex::new(Some(o))).collect();
            let nworkers = threads.min(tiles.len()).min(crate::pool::threads()).max(1);
            let buckets: Vec<Mutex<Vec<Done>>> = (0..nworkers).map(|_| Mutex::new(Vec::new())).collect();
            crate::pool::run(nworkers, |wi| {
                let mut out = Vec::new();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(tn, data)) = tiles.get(i) else { break };
                    let mut w = shared.tile_worker(tn / cols, tn % cols);
                    let res = w.decode_tile(data, tn / cols, tn % cols, Box::new(cdf.clone()));
                    if res.is_ok() {
                        if let Some(mut o) = outs[tn].lock().ok().and_then(|mut o| o.take()) {
                            w.write_out(&mut o);
                        }
                    }
                    // the worker's buffers are freed here, on its thread
                    out.push((i, res, std::mem::take(&mut w.lr), w.tile));
                }
                *buckets[wi].lock().unwrap_or_else(PoisonError::into_inner) = out;
            });
            buckets
                .into_iter()
                .flat_map(|b| b.into_inner().unwrap_or_else(PoisonError::into_inner))
                .collect()
        };
        done.sort_by_key(|d| d.0);
        done.into_iter()
            .map(|(i, res, lr, tile)| {
                if res.is_ok() {
                    f.merge_lr(&lr, tile);
                }
                (tiles[i].0, res)
            })
            .collect()
    }

    fn finish(&mut self, pts: i64) -> Result<()> {
        let Some(cur) = self.cur.take() else { return Ok(()) };
        let mut f = cur.f;
        postfilter(&mut f, self.threads);
        let mut cdfs = if f.h.disable_frame_end_update_cdf { cur.cdf } else { cur.saved.unwrap_or(cur.cdf) };
        cdfs.clear_counts();
        let h = &f.h;
        // SavedSegmentIds: libaom keeps the previous map where the frame does not update it.
        let seg_ids = if !h.seg_enabled {
            Vec::new()
        } else if !h.seg_update_map {
            f.prev_seg.as_ref().map_or_else(Vec::new, |p| p.seg_ids.clone())
        } else {
            f.mi.iter().map(|m| m.seg).collect()
        };
        let pic = Arc::new(Picture {
            width: h.upscaled_width as usize,
            height: h.height as usize,
            bd: f.bd,
            ss: f.ss,
            mono: f.num_planes == 1,
            rgb: f.seq.rgb,
            planes: std::mem::replace(&mut f.planes, [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)]),
            frame_type: h.frame_type,
            order_hint: h.order_hint,
            saved_hints: h.order_hints,
            mi_rows: h.mi_rows,
            mi_cols: h.mi_cols,
            mvs: std::mem::take(&mut f.saved_mvs),
            seg_ids,
        });
        let state = RefState {
            frame_type: h.frame_type,
            order_hint: h.order_hint,
            upscaled_width: h.upscaled_width,
            height: h.height,
            render_width: h.render_width,
            render_height: h.render_height,
            lf_ref_deltas: h.lf_ref_deltas,
            lf_mode_deltas: h.lf_mode_deltas,
            feature_enabled: h.feature_enabled,
            feature_data: h.feature_data,
            gm_params: h.gm_params,
            grain: h.grain.clone(),
        };
        let slot = RefSlot { pic: pic.clone(), state, cdfs: Arc::from(cdfs) };
        for i in 0..8 {
            if h.refresh_frame_flags >> i & 1 == 1 {
                self.refs[i] = Some(slot.clone());
            }
        }
        if h.show_frame {
            self.emit(&pic, h.grain.as_ref(), pts)?;
        }
        Ok(())
    }

    fn show_existing(&mut self, h: &FrameHeader, pts: i64) -> Result<()> {
        let slot = self.refs[h.frame_to_show].clone().ok_or_else(|| invalid("show_existing_frame of an empty reference slot"))?;
        if slot.state.frame_type == KEY_FRAME {
            for r in self.refs.iter_mut() {
                *r = Some(slot.clone());
            }
        }
        self.emit(&slot.pic, slot.state.grain.as_ref(), pts)
    }

    fn emit(&mut self, p: &Picture, grain: Option<&film_grain::FilmGrain>, pts: i64) -> Result<()> {
        let grained;
        let pix: &[Plane; 3] = match grain {
            Some(g) => {
                grained = film_grain::apply(g, &p.planes, p.width, p.height, p.bd, if p.mono { 1 } else { 3 }, p.rgb);
                &grained
            }
            None => &p.planes,
        };
        if p.rgb && !p.mono {
            if p.bd != 8 || p.ss != [0, 0] {
                return Err(unsupported("RGB above 8 bits or subsampled has no output format"));
            }
            let mut v = Vec::with_capacity(p.width * p.height * 3);
            let [g, b, r] = pix;
            for y in 0..p.height {
                for x in 0..p.width {
                    v.extend([r.at(x, y), g.at(x, y), b.at(x, y)].map(|s| s as u8));
                }
            }
            let f = VideoFrame { width: p.width as u32, height: p.height as u32, pix_fmt: PixelFormat::Rgb24, pts, planes: vec![v] };
            self.out.push(Frame::Video(f));
            return Ok(());
        }
        let pix_fmt = match (p.bd, p.mono, p.ss) {
            (8, true, _) => PixelFormat::Gray8,
            (_, true, _) => return Err(unsupported("monochrome above 8 bits has no output format")),
            (8, _, [1, 1]) => PixelFormat::Yuv420p,
            (8, _, [1, 0]) => PixelFormat::Yuv422p,
            (8, _, [0, 0]) => PixelFormat::Yuv444p,
            (10, _, [1, 1]) => PixelFormat::Yuv420p10,
            (10, _, [1, 0]) => PixelFormat::Yuv422p10,
            (10, _, [0, 0]) => PixelFormat::Yuv444p10,
            (12, _, [1, 1]) => PixelFormat::Yuv420p12,
            (12, _, [1, 0]) => PixelFormat::Yuv422p12,
            (12, _, [0, 0]) => PixelFormat::Yuv444p12,
            _ => return Err(unsupported("this subsampling has no output format")),
        };
        let wide = p.bd > 8;
        let mut planes = Vec::with_capacity(3);
        for pl in 0..if p.mono { 1 } else { 3 } {
            let (w, h) = if pl == 0 { (p.width, p.height) } else { ((p.width + p.ss[0]) >> p.ss[0], (p.height + p.ss[1]) >> p.ss[1]) };
            let src = &pix[pl];
            let buf = self.out_pool.take((w * h) << usize::from(wide));
            planes.push(copy_u16_window(buf, &src.data, src.stride, (0, 0), (w, h), wide));
        }
        self.out.push(Frame::Video(VideoFrame { width: p.width as u32, height: p.height as u32, pix_fmt, pts, planes }));
        Ok(())
    }
}

impl Decoder for Av1Decoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        self.temporal_unit(&packet.data, packet.pts)?;
        Ok(std::mem::take(&mut self.out))
    }

    fn reset(&mut self) -> bool {
        // the sequence header stays: a keyframe packet repeats it, but one without would need it
        self.refs = Default::default();
        self.cur = None;
        self.out.clear();
        true
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Video(v) = frame {
            self.out_pool.give(v.planes);
        }
    }

    fn color_info(&self) -> Option<ColorInfo> {
        self.seq.as_ref().map(|s| s.color)
    }

    fn hdr_metadata(&self) -> Option<HdrMetadata> {
        Some(self.hdr).filter(|h| !h.is_empty())
    }
}
