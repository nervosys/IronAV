//! A software H.264 encoder: High profile with CABAC and the 8x8 transform (or Main without it, or
//! Constrained Baseline with CAVLC), 8-bit or 10-bit (High 10) 4:2:0 with even dimensions. Pictures are I and P, a P picture
//! predicting from up to three reference pictures (`with_refs`), and with CABAC two non-reference B
//! pictures between each pair of P pictures.
//! Macroblocks are coded as Intra4x4, Intra8x8, Intra16x16, P_L0_16x16, P_L0_L0_16x8,
//! P_L0_L0_8x16, P_8x8 (8x8 sub-macroblocks, split into 8x4, 4x8 or 4x4 with `with_sub8x8`, at QP 20 and below) or P_Skip, and in B pictures as B_Skip,
//! B_Direct_16x16 (spatial direct), or 16x16, 16x8, 8x16 or 8x8 (8x8 blocks possibly direct)
//! partitions each from list 0, list 1 or both; motion is searched to
//! quarter samples. Pictures are cut into slices of macroblock rows that are coded on separate
//! threads. Output is Annex B with SPS and PPS ahead of every IDR picture.

pub(crate) mod bitw;
mod cabac;
mod cavlc;
mod frame;
mod subpel;

use super::deblock::{deblock_picture, deblock_picture_par};
use super::mb::{Picture, SliceParams};
use bitw::{put_nal, BitWriter};
use frame::{FrameCoder, Source};
use subpel::HalfPel;
use crate::change::{change_threads, LowRes, SCENE_CUT};
use ironav_core::{Encoder, Error, ErrorCode, Frame, Packet, PixelFormat, Rational, Result, StreamParams};

/// Pictures between IDR pictures.
const KEYINT: u64 = 250;
/// Bits per pixel at quantiser 26, roughly, for the rate control's first guess.
const BPP: f64 = 0.1;

/// The quantiser used when neither a quantiser nor a bit rate is set.
pub const DEFAULT_QP: u8 = 23;

/// Quantiser offsets of IDR, P and B pictures. B pictures go well above P ones: nothing predicts
/// from them, so their losses do not spread.
const QP_OFFSET: [i32; 3] = [-3, 0, 5];
/// B pictures between each pair of P pictures (with CABAC).
const BFRAMES: usize = 2;
/// Reference pictures a P picture may predict from by default (measured: `with_refs(3)` against
/// one saves 1 to 2 percent of the bytes on most settings, and raises the PSNR by up to 0.3 dB).
const REFS: usize = 3;

/// (level_idc, MaxFS in macroblocks, MaxMBPS) from Table A-1.
const LEVELS: [(u8, u32, u64); 19] = [
    (10, 99, 1485),
    (11, 396, 3000),
    (12, 396, 6000),
    (13, 396, 11880),
    (20, 396, 11880),
    (21, 792, 19800),
    (22, 1620, 20250),
    (30, 1620, 40500),
    (31, 3600, 108000),
    (32, 5120, 216000),
    (40, 8192, 245760),
    (41, 8192, 245760),
    (42, 8704, 522240),
    (50, 22080, 589824),
    (51, 36864, 983040),
    (52, 36864, 2073600),
    (60, 139264, 4177920),
    (61, 139264, 8355840),
    (62, 139264, 16711680),
];

pub struct H264Encoder {
    width: usize,
    height: usize,
    mb_w: usize,
    mb_h: usize,
    frame_rate: Rational,
    level: u8,
    /// A fixed quantiser, or a bit rate in bits per second to average.
    qp: Option<u8>,
    bitrate: Option<u32>,
    /// Rate control state: the quantiser the content alone calls for, before the bucket's pull.
    rc_qp: f64,
    /// Bits in the leaky bucket the rate drains: above zero, spending has run ahead of the rate;
    /// below, behind it. Held within the window either way.
    fullness: f64,
    /// What the bucket adds to `rc_qp` for the next picture, and the quantiser and bits of the last
    /// IDR picture, which says what a picture of all-new content costs.
    rc_adj: f64,
    idr_cost: Option<(f64, f64)>,
    /// The unit of picture timestamps, when the caller says (`with_time_base`), the last picture's
    /// timestamp, and a running average of the seconds between pictures.
    time_base: Option<Rational>,
    last_pts: Option<i64>,
    avg_dt: f64,
    /// The reference pictures as decoders reconstruct them, with their half samples and picture
    /// order counts, oldest first.
    refs: Vec<(Picture, HalfPel, i32)>,
    /// B pictures between the P pictures (with CABAC), and the pictures waiting to be coded as them.
    bframes: usize,
    /// The most reference pictures a P picture may predict from (and the stream keeps).
    nrefs: usize,
    /// Bits per sample: 8 (yuv420p), or 10 (yuv420p10le, High 10 profile).
    bd: u32,
    pending: Vec<(Source, i64, u64)>,
    /// Pictures between IDR pictures, and the seconds of bits the spending may run ahead or behind.
    keyint: u64,
    /// Leaves the reordering depth out of the VUI, as many cameras do.
    #[cfg(test)]
    no_reorder_info: bool,
    rc_window: f64,
    /// Display index of the last IDR picture.
    idr_at: u64,
    /// Set by `force_idr`: the next picture is coded as an IDR picture.
    force_idr: bool,
    /// The last picture's luma at a quarter of the size, to find scene cuts.
    last_low: Option<LowRes>,
    /// Every picture's reconstruction by its time stamp.
    #[cfg(test)]
    recon: Vec<(i64, [Vec<u16>; 3])>,
    /// Slices per picture, each coded on its own thread.
    slices: usize,
    /// CABAC (Main profile) rather than CAVLC (Constrained Baseline).
    cabac: bool,
    /// With CABAC, the 8x8 transform too (High profile).
    transform8: bool,
    /// P_8x8 macroblocks may use sub-partitions (see `with_sub8x8`).
    sub8x8: bool,
    /// Live coding (see `realtime`).
    fast: bool,
    /// The last picture's padded samples, written over by the next in live coding.
    spare_src: Option<Source>,
    /// The slices' pictures of the last picture, written over by the next in live coding.
    slice_pics: Vec<Picture>,
    count: u64,
    frame_num: u32,
    idr_id: u32,
}

impl H264Encoder {
    /// An encoder for `params` at a constant quantiser (`qp`, 0-51) or an average bit rate in bits per second.
    pub fn new(params: &StreamParams, qp: Option<u8>, bitrate: Option<u32>) -> Result<Self> {
        let StreamParams::Video { width, height, pix_fmt, frame_rate } = *params else {
            return Err(Error::invalid_arg("the H.264 encoder takes video"));
        };
        let bd = match pix_fmt {
            PixelFormat::Yuv420p => 8,
            PixelFormat::Yuv420p10 => 10,
            _ => {
                return Err(Error::new(ErrorCode::UnsupportedCodec, format!("the software H.264 encoder takes yuv420p or yuv420p10 frames, not {}", pix_fmt.name()))
                    .hint("add a format filter to convert to yuv420p or yuv420p10"));
            }
        };
        if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
            return Err(Error::invalid_arg(format!("the software H.264 encoder needs even dimensions, not {width}x{height}")).hint("scale or crop to an even width and height"));
        }
        let (mb_w, mb_h) = (width.div_ceil(16) as usize, height.div_ceil(16) as usize);
        if mb_w > 1024 || mb_h > 1024 {
            return Err(Error::invalid_arg(format!("{width}x{height} is larger than H.264 allows")));
        }
        let fs = (mb_w * mb_h) as u32;
        let fps = if frame_rate.num > 0 && frame_rate.den > 0 { frame_rate.num as f64 / frame_rate.den as f64 } else { 25.0 };
        let mbps = (fs as f64 * fps).ceil() as u64;
        let level = LEVELS.iter().find(|l| l.1 >= fs && l.2 >= mbps).or(LEVELS.iter().find(|l| l.1 >= fs)).map_or(62, |l| l.0);
        Ok(H264Encoder {
            width: width as usize,
            height: height as usize,
            mb_w,
            mb_h,
            frame_rate,
            level,
            qp: if bitrate.is_none() { Some(qp.unwrap_or(DEFAULT_QP).min(51)) } else { None },
            bitrate,
            // a first guess from the bits per pixel the rate allows: about a tenth at 26, half as
            // many for every 7 added (it varies a lot with the content)
            rc_qp: bitrate.map_or(26.0, |r| (26.0 - 7.0 * (r as f64 / (fps * width as f64 * height as f64) / BPP).log2()).clamp(10.0, 45.0)),
            fullness: 0.0,
            rc_adj: 0.0,
            idr_cost: None,
            time_base: None,
            last_pts: None,
            avg_dt: 1.0 / fps,
            refs: Vec::new(),
            bframes: BFRAMES,
            nrefs: REFS,
            bd,
            pending: Vec::new(),
            keyint: KEYINT,
            rc_window: 1.0,
            idr_at: 0,
            force_idr: false,
            last_low: None,
            #[cfg(test)]
            recon: Vec::new(),
            #[cfg(test)]
            no_reorder_info: false,
            // a slice per eight rows or so: more slices lose too much prediction across their edges
            slices: std::thread::available_parallelism().map_or(1, |n| n.get()).min((mb_h / 8).max(1)),
            cabac: true,
            transform8: true,
            sub8x8: false,
            fast: false,
            spare_src: None,
            slice_pics: Vec::new(),
            count: 0,
            frame_num: 0,
            idr_id: 0,
        })
    }

    /// Sets the encoder up for live delivery: no B pictures, so each picture is sent as soon as it
    /// is coded and none waits for a later one (the SPS then declares no reordering, so decoders
    /// show each at once too); an IDR picture every second, so a viewer joining late waits at most
    /// that long; and spending held to a quarter of a second's bits, so no burst outruns a small
    /// receive buffer.
    pub fn low_latency(mut self) -> Self {
        self.bframes = 0;
        self.keyint = self.fps().round().max(1.0) as u64;
        self.rc_window = 0.25;
        self
    }

    /// Says that picture timestamps count in `time_base` seconds (1/1000 for milliseconds). With it, the
    /// bit rate is followed in real time: a picture that comes after a gap is allowed the bits the gap
    /// earned, so a source that sends a picture only when the screen changes still gets the rate it asks
    /// for. Without it, each picture counts as one frame period (1/frame rate) whatever its timestamp, as
    /// before, which suits a constant frame rate whatever the timestamp unit. B pictures also count
    /// as a frame period each.
    pub fn with_time_base(mut self, time_base: Rational) -> Self {
        self.time_base = (time_base.num > 0 && time_base.den > 0).then_some(time_base);
        self
    }

    /// Codes Constrained Baseline: CAVLC, no B pictures and no 8x8 transform, with an SPS of profile 66 and
    /// constraint_set0 and 1 (`42c0xx`), which every WebRTC browser decodes. Costs bitrate against the default
    /// High. 8-bit input only (10-bit is always High 10).
    pub fn constrained_baseline(mut self) -> Self {
        self.cabac = false;
        self.transform8 = false;
        self.bframes = 0;
        self
    }

    /// Speeds coding up for live use, where a picture must be coded in a fraction of a frame time (the
    /// default is unchanged without it). Typically 4 to 5 times faster on a many-core machine, at
    /// about the same PSNR for the bytes: it codes in more slices (two macroblock rows or more each,
    /// up to one per thread), shares the loop filter, the reference's half samples, the input
    /// conversion and the scene-cut test among a pool of threads, reuses its picture buffers, predicts
    /// from one reference picture, searches 16x16 partitions only, with a shorter diamond, half
    /// samples only, and stopping at an integer vector that already matches, codes a macroblock that
    /// is within a twentieth of a quantiser step of the reference as P_Skip without transforming it,
    /// and gives flat intra macroblocks Intra16x16 alone. More slices cost a few bytes in headers and
    /// prediction across their edges. The stream is what the other settings make it: with
    /// `constrained_baseline` it is Constrained Baseline. Call `with_refs` after it to have more references.
    pub fn realtime(mut self) -> Self {
        self.fast = true;
        self.nrefs = 1;
        self.slices = std::thread::available_parallelism().map_or(1, |n| n.get()).min((self.mb_h / 2).max(1));
        self
    }

    /// IDR pictures every `n` frames (1 for IDR pictures only), in place of the default.
    pub fn with_keyint(mut self, n: u64) -> Self {
        self.keyint = n.max(1);
        self
    }

    /// The next picture is coded as an IDR picture, with the parameter sets ahead of it, whatever the
    /// GOP count says, and the count starts again from it. This is for a viewer that asked for a
    /// keyframe. With B pictures, the pictures still waiting for their P picture are coded first, as
    /// they are before any IDR picture.
    pub fn force_idr(&mut self) {
        self.force_idr = true;
    }

    /// P pictures may predict from up to `n` reference pictures (1 to 16, by default `REFS`), and
    /// their macroblocks pick one with `ref_idx`. The B pictures' two anchors are always kept.
    pub fn with_refs(mut self, n: usize) -> Self {
        self.nrefs = n.clamp(1, 16);
        self
    }

    /// Lets P_8x8 macroblocks split their 8x8 blocks into sub-partitions (8x4, 4x8, 4x4), chosen by
    /// rate-distortion cost, at QP 20 and below. Off by default: it saved up to 1.1 percent of the bytes
    /// on one 720p clip and 1.5 percent more on another, and slowed encoding by 8 to 30 percent.
    pub fn with_sub8x8(mut self, on: bool) -> Self {
        self.sub8x8 = on;
        self
    }

    /// The reference pictures the stream keeps: those a P picture may use, and the two anchors of
    /// B pictures.
    fn ref_count(&self) -> usize {
        self.nrefs.max(if self.b_frames() > 0 { 2 } else { 1 })
    }

    fn fps(&self) -> f64 {
        let r = self.frame_rate;
        if r.num > 0 && r.den > 0 { r.num as f64 / r.den as f64 } else { 25.0 }
    }

    fn sps(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        let high = (self.cabac && self.transform8) || self.bd > 8;
        if self.bd > 8 {
            w.put(8, 110); // High 10
            w.put(8, 0);
        } else if high {
            w.put(8, 100); // High
            w.put(8, 0);
        } else if self.cabac {
            w.put(8, 77); // Main
            w.put(8, 0b0100_0000); // constraint_set1: Main
        } else {
            w.put(8, 66); // Baseline
            w.put(8, 0b1100_0000); // constraint_set0 and constraint_set1: Constrained Baseline
        }
        w.put(8, self.level as u32);
        w.ue(0); // seq_parameter_set_id
        if high {
            w.ue(1); // chroma_format_idc: 4:2:0
            w.ue(self.bd - 8); // bit_depth_luma_minus8
            w.ue(self.bd - 8); // bit_depth_chroma_minus8
            w.flag(false); // qpprime_y_zero_transform_bypass_flag
            w.flag(false); // seq_scaling_matrix_present_flag
        }
        w.ue(4); // log2_max_frame_num_minus4: 8 bits
        if self.b_frames() > 0 {
            w.ue(0); // pic_order_cnt_type: counted in the slice headers
            w.ue(4); // log2_max_pic_order_cnt_lsb_minus4: 8 bits
        } else {
            w.ue(2); // pic_order_cnt_type: output order is decoding order
        }
        w.ue(self.ref_count() as u32); // max_num_ref_frames
        w.flag(false); // gaps_in_frame_num_value_allowed_flag
        w.ue(self.mb_w as u32 - 1);
        w.ue(self.mb_h as u32 - 1);
        w.flag(true); // frame_mbs_only_flag
        w.flag(true); // direct_8x8_inference_flag
        let (cr, cb) = ((self.mb_w * 16 - self.width) / 2, (self.mb_h * 16 - self.height) / 2);
        w.flag(cr > 0 || cb > 0);
        if cr > 0 || cb > 0 {
            w.ue(0);
            w.ue(cr as u32);
            w.ue(0);
            w.ue(cb as u32);
        }
        w.flag(true); // vui_parameters_present_flag
        w.flag(false); // aspect_ratio_info_present_flag
        w.flag(false); // overscan_info_present_flag
        w.flag(false); // video_signal_type_present_flag
        w.flag(false); // chroma_loc_info_present_flag
        let r = self.frame_rate;
        let timing = r.num > 0 && r.den > 0 && r.den <= u32::MAX as i64 && 2 * r.num <= u32::MAX as i64;
        w.flag(timing);
        if timing {
            w.put(32, r.den as u32); // num_units_in_tick
            w.put(32, 2 * r.num as u32); // time_scale: two ticks per frame
            w.flag(true); // fixed_frame_rate_flag
        }
        w.flag(false); // nal_hrd_parameters_present_flag
        w.flag(false); // vcl_hrd_parameters_present_flag
        w.flag(false); // pic_struct_present_flag
        #[cfg(not(test))]
        let restrict = true;
        #[cfg(test)]
        let restrict = !self.no_reorder_info;
        w.flag(restrict); // bitstream_restriction_flag
        if restrict {
            w.flag(true); // motion_vectors_over_pic_boundaries_flag
            w.ue(0); // max_bytes_per_pic_denom
            w.ue(0); // max_bits_per_mb_denom
            w.ue(15); // log2_max_mv_length_horizontal
            w.ue(15); // log2_max_mv_length_vertical
            // the P picture after B pictures is shown after them; B pictures are not kept
            let b = (self.b_frames() > 0) as u32;
            w.ue(b); // max_num_reorder_frames
            w.ue((1 + b).max(self.ref_count() as u32)); // max_dec_frame_buffering
        }
        w.finish()
    }

    fn pps(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.ue(0); // pic_parameter_set_id
        w.ue(0); // seq_parameter_set_id
        w.flag(self.cabac); // entropy_coding_mode_flag
        w.flag(false); // bottom_field_pic_order_in_frame_present_flag
        w.ue(0); // num_slice_groups_minus1
        w.ue(0); // num_ref_idx_l0_default_active_minus1
        w.ue(0); // num_ref_idx_l1_default_active_minus1
        w.flag(false); // weighted_pred_flag
        w.put(2, 0); // weighted_bipred_idc
        w.se(0); // pic_init_qp_minus26
        w.se(0); // pic_init_qs_minus26
        w.se(0); // chroma_qp_index_offset
        w.flag(false); // deblocking_filter_control_present_flag
        w.flag(false); // constrained_intra_pred_flag
        w.flag(false); // redundant_pic_cnt_present_flag
        if self.cabac && self.transform8 {
            w.flag(true); // transform_8x8_mode_flag
            w.flag(false); // pic_scaling_matrix_present_flag
            w.se(0); // second_chroma_qp_index_offset
        }
        w.finish()
    }

    /// The quantiser for the next picture of `kind` (0 IDR, 1 P, 2 B). As in x264, IDR pictures are
    /// a little finer, since later pictures inherit their quality, and B pictures coarser.
    fn next_qp(&self, kind: u8) -> i32 {
        let off = QP_OFFSET[kind as usize];
        match self.qp {
            Some(q) => (q as i32 + off).clamp(0, 51),
            None => {
                let mut q = self.rc_qp + self.rc_adj;
                if kind != 0 {
                    q = q.max(self.burst_floor());
                }
                (q.round() as i32 + off).clamp(1, 51)
            }
        }
    }

    /// The lowest quantiser (before the picture kind's offset) at which a picture of all-new content,
    /// which costs about what the last IDR picture did, stays within a window of bits, so a scroll
    /// after a quiet spell cannot burst past what a small receive buffer holds. It never asks for
    /// worse than 26: where even that is over a window, the burst is left to the picture.
    fn burst_floor(&self) -> f64 {
        let (Some(rate), Some((qp, bits))) = (self.bitrate, self.idr_cost) else {
            return 1.0;
        };
        (qp - QP_OFFSET[0] as f64 + 6.0 * (bits / (rate as f64 * self.rc_window)).max(1e-3).log2()).clamp(1.0, 26.0)
    }

    /// The seconds from the last picture to this one at `pts`: the timestamps' difference when the time
    /// base is known, there are no B pictures and the timestamps rise, else one frame period.
    fn picture_dt(&mut self, pts: i64) -> f64 {
        let nominal = 1.0 / self.fps();
        let (Some(tb), 0) = (self.time_base, self.b_frames()) else {
            return nominal;
        };
        let dt = match self.last_pts {
            Some(last) if pts > last => (pts - last) as f64 * tb.num as f64 / tb.den as f64,
            _ => nominal,
        };
        self.last_pts = Some(self.last_pts.map_or(pts, |l| l.max(pts)));
        dt
    }

    /// Steers the quantiser so the bits spent follow the bits the rate allows. A picture's size
    /// roughly halves for every 6 added to the quantiser, which says what quantiser the last
    /// picture would have needed to cost its share of the rate (the average time between pictures
    /// times the rate). The bucket of unspent or overspent bits, against a second's worth of bits
    /// (a quarter of one at low latency), scales that share: a surplus shrinks it, a deficit grows it.
    /// The bucket drains at the rate in real time, and idle time banks at most one window of credit.
    fn rate_update(&mut self, bits: usize, qp: i32, kind: u8, pts: i64) {
        let Some(rate) = self.bitrate else {
            return;
        };
        let window = rate as f64 * self.rc_window;
        let dt = self.picture_dt(pts);
        self.fullness = (self.fullness + bits as f64 - rate as f64 * dt).clamp(-window, 2.0 * window);
        self.avg_dt += 0.125 * (dt.min(self.rc_window) - self.avg_dt);
        if kind == 0 {
            self.idr_cost = Some((qp as f64, bits as f64));
        }
        let pressure = ((self.fullness + window) / window).clamp(0.25, 3.0);
        // the bucket's pull eases in: at most 1.5 steps a picture, so one large picture does not jolt the next
        self.rc_adj += (6.0 * pressure.log2() - self.rc_adj).clamp(-1.5, 1.5);
        // a B picture's size relative to its P pictures varies too much with the content to say
        // what quantiser it wanted; it only counts towards the bits spent and follows the P pictures
        if kind == 2 {
            return;
        }
        // an IDR picture is expected to cost several P pictures, and a P picture more than one
        // picture's worth when B pictures, which cost much less, lie between them
        let share = match kind {
            0 => 4.0,
            _ => 1.0 + 0.25 * self.b_frames() as f64,
        };
        let expected = rate as f64 * self.avg_dt * share;
        let wanted = (qp - QP_OFFSET[kind as usize]) as f64 + 6.0 * (bits as f64 / expected).max(1e-3).log2();
        let next = 0.5 * self.rc_qp + 0.5 * wanted;
        self.rc_qp = next.clamp(self.rc_qp - 4.0, self.rc_qp + 4.0).clamp(1.0, 51.0);
    }

    fn source(&mut self, v: &ironav_core::VideoFrame) -> Result<Source> {
        let want = if self.bd == 8 { PixelFormat::Yuv420p } else { PixelFormat::Yuv420p10 };
        if v.pix_fmt != want || v.width as usize != self.width || v.height as usize != self.height || v.planes.len() < 3 {
            return Err(Error::invalid_input(format!("the H.264 encoder was set up for {}x{} {} frames", self.width, self.height, want.name())));
        }
        // samples as u16 whatever the depth (two bytes each, little-endian, at 10 bits), padded to whole
        // macroblocks by repeating the edges
        let bytes = if self.bd == 8 { 1 } else { 2 };
        let (pw, ph) = (self.mb_w * 16, self.mb_h * 16);
        let (cw, ch) = (self.width / 2, self.height / 2);
        let dims = [(self.width, self.height, pw, ph), (cw, ch, pw / 2, ph / 2), (cw, ch, pw / 2, ph / 2)];
        for (p, d) in v.planes.iter().zip(&dims) {
            if p.len() < d.0 * d.1 * bytes {
                return Err(Error::invalid_input("a video frame plane is shorter than its dimensions"));
            }
        }
        let mut planes = match self.spare_src.take() {
            Some(s) if s.bd == self.bd && s.planes.iter().zip(&dims).all(|(p, d)| p.len() == d.2 * d.3) => s.planes,
            _ => dims.map(|d| vec![0u16; d.2 * d.3]),
        };
        let threads = if self.fast { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { 1 };
        for ((out, inp), &(w, h, pw, ph)) in planes.iter_mut().zip(&v.planes).zip(&dims) {
            let fill = |first: usize, rows: &mut [u16]| {
                for (r, o) in rows.chunks_mut(pw).enumerate() {
                    let sy = (first + r).min(h - 1);
                    let row = &inp[sy * w * bytes..(sy + 1) * w * bytes];
                    if bytes == 1 {
                        for (d, &s) in o.iter_mut().zip(row) {
                            *d = s as u16;
                        }
                    } else {
                        for (d, c) in o.iter_mut().zip(row.as_chunks::<2>().0) {
                            *d = u16::from_le_bytes(*c);
                        }
                    }
                    let last = o[w - 1];
                    o[w..].fill(last);
                }
            };
            let t = threads.clamp(1, (ph / 64).max(1));
            if t == 1 {
                fill(0, out);
            } else {
                let per = ph.div_ceil(t);
                crate::pool::each(out.chunks_mut(per * pw).collect(), |k, rows| fill(k * per, rows));
            }
        }
        Ok(Source { planes, bd: self.bd })
    }
}

impl H264Encoder {
    /// B pictures between P pictures (CABAC streams only).
    fn b_frames(&self) -> usize {
        if self.cabac { self.bframes } else { 0 }
    }

    /// Codes one picture of `kind` (0 IDR, 1 P, 2 B) shown at display index `d`.
    fn code_picture(&mut self, src: &Source, pts: i64, kind: u8, d: u64) -> Packet {
        let (idr, b) = (kind == 0, kind == 2);
        if idr {
            self.frame_num = 0;
            self.refs.clear();
            self.idr_at = d;
        }
        let poc = (2 * (d - self.idr_at)) as i32;
        let qp = self.next_qp(kind);
        let (frame_num, idr_id, poc_type0) = (self.frame_num, self.idr_id, self.b_frames() > 0);
        let (mb_w, mb_h, n, use_cabac, t8, sub8, fast) = (self.mb_w, self.mb_h, self.slices.clamp(1, self.mb_h), self.cabac, self.transform8, self.sub8x8, self.fast);
        // P: the last reference; B: the references before and after it
        let (l0, l1) = match kind {
            0 => (None, None),
            1 => (self.refs.last(), None),
            _ => (self.refs.iter().filter(|r| r.2 < poc).max_by_key(|r| r.2), self.refs.iter().filter(|r| r.2 > poc).min_by_key(|r| r.2)),
        };
        let refp = l0.map(|r| (&r.0, &r.1));
        let refp1 = l1.map(|r| (&r.0, &r.1));
        // P: the references, most recent first (the order of list 0), as many as the stream uses
        let plist: Vec<(&Picture, &HalfPel)> = if kind == 1 { self.refs.iter().rev().take(self.nrefs).map(|r| (&r.0, &r.1)).collect() } else { Vec::new() };
        let nact = plist.len();
        // a B picture's distances from its list 0 reference and between its references
        let dist = match (l0, l1) {
            (Some(a), Some(c)) => (poc - a.2, c.2 - a.2),
            _ => (1, 2),
        };
        let header = |w: &mut BitWriter, first_mb: usize| {
            w.ue(first_mb as u32); // first_mb_in_slice
            w.ue([7, 5, 6][kind as usize]); // slice_type: I, P or B, all slices of the picture alike
            w.ue(0); // pic_parameter_set_id
            w.put(8, frame_num);
            if idr {
                w.ue(idr_id);
            }
            if poc_type0 {
                w.put(8, poc as u32 & 255); // pic_order_cnt_lsb
            }
            if b {
                w.flag(true); // direct_spatial_mv_pred_flag
            }
            if !idr {
                if nact > 1 {
                    w.flag(true); // num_ref_idx_active_override_flag
                    w.ue(nact as u32 - 1); // num_ref_idx_l0_active_minus1
                } else {
                    w.flag(false); // num_ref_idx_active_override_flag
                }
                w.flag(false); // ref_pic_list_modification_flag_l0
                if b {
                    w.flag(false); // ref_pic_list_modification_flag_l1
                }
            }
            if idr {
                w.flag(false); // no_output_of_prior_pics_flag
                w.flag(false); // long_term_reference_flag
            } else if !b {
                w.flag(false); // adaptive_ref_pic_marking_mode_flag
            }
            if use_cabac && !idr {
                w.ue(0); // cabac_init_idc
            }
            w.se(qp - 26); // slice_qp_delta
        };
        let bands: Vec<_> = (0..n).map(|i| i * mb_h / n..(i + 1) * mb_h / n).collect();
        let plist = &plist;
        let spares: Vec<std::sync::Mutex<Option<Picture>>> = std::mem::take(&mut self.slice_pics).into_iter().map(|p| std::sync::Mutex::new(Some(p))).collect();
        let slice = |i: usize| {
            let rows = bands[i].clone();
            let mut coder = FrameCoder::new(src, refp, mb_w, mb_h, qp, rows.clone(), i as u16 + 1, use_cabac, t8).with_sub8x8(sub8).with_fast(fast);
            if let Some(p) = spares.get(i).and_then(|s| s.lock().unwrap_or_else(std::sync::PoisonError::into_inner).take()) {
                coder = coder.with_pic(p);
            }
            if kind == 1 {
                coder = coder.with_refs(plist.clone());
            }
            if let Some(r1) = refp1 {
                coder = coder.with_b(r1, dist);
            }
            coder.encode(|w| header(w, rows.start * mb_w))
        };
        let coded: Vec<_> = if fast {
            crate::pool::map(n, slice)
        } else {
            std::thread::scope(|s| {
                let slice = &slice;
                let jobs: Vec<_> = (0..n).map(|i| s.spawn(move || slice(i))).collect();
                jobs.into_iter().map(|j| j.join().expect("an H.264 slice thread panicked")).collect()
            })
        };
        // live coding writes the oldest reference's buffers over, which nothing needs again
        let spare = if fast && !b && self.refs.len() == self.ref_count() { Some(self.refs.remove(0)) } else { None };
        let (mut pic, spare_half) = match spare {
            Some((p, h, _)) => (p, Some(h)),
            None => (Picture::new(mb_w, mb_h, 1, self.bd), None),
        };
        let mut data = Vec::new();
        if idr {
            put_nal(&mut data, 3, 7, &self.sps());
            put_nal(&mut data, 3, 8, &self.pps());
            self.idr_id = (self.idr_id + 1) % 65536;
        }
        for (rows, (rbsp, part, _)) in bands.iter().zip(coded) {
            // B pictures are not references
            put_nal(&mut data, [3, 2, 0][kind as usize], if idr { 5 } else { 1 }, &rbsp);
            for (c, unit) in [(0, mb_w * 256), (1, mb_w * 64), (2, mb_w * 64)] {
                let span = rows.start * unit..rows.end * unit;
                pic.planes[c][span.clone()].copy_from_slice(&part.planes[c][span]);
            }
            pic.mbs[rows.start * mb_w..rows.end * mb_w].copy_from_slice(&part.mbs);
            if fast {
                self.slice_pics.push(part);
            }
        }
        pic.slices = vec![SliceParams { disable_deblocking: 0, alpha_offset: 0, beta_offset: 0, chroma_qp_offset: [0, 0] }; n];
        if fast { deblock_picture_par(&mut pic, self.bd) } else { deblock_picture(&mut pic, self.bd) }
        self.rate_update(data.len() * 8, qp, kind, pts);
        #[cfg(test)]
        self.recon.push((pts, pic.planes.clone()));
        if !b {
            let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
            let half = if fast { HalfPel::rebuild(spare_half, &pic.planes[0], mb_w * 16, mb_h * 16, self.bd, threads) } else { HalfPel::new(&pic.planes[0], mb_w * 16, mb_h * 16, self.bd) };
            // the references kept: the pictures either side of the B pictures, and as many more as
            // P pictures may use
            if self.refs.len() == self.ref_count() {
                self.refs.remove(0);
            }
            self.refs.push((pic, half, poc));
            self.frame_num = (self.frame_num + 1) % 256;
        }
        Packet { stream: 0, pts, duration: 1, data }
    }
}

impl H264Encoder {
    /// Codes the waiting pictures with no P picture after them: the last as P, the others as B.
    fn code_pending(&mut self) -> Vec<Packet> {
        let mut out = Vec::new();
        if let Some((s, pts, d)) = self.pending.pop() {
            out.push(self.code_picture(&s, pts, 1, d));
        }
        for (s, pts, d) in std::mem::take(&mut self.pending) {
            out.push(self.code_picture(&s, pts, 2, d));
        }
        out
    }
}

impl H264Encoder {
    /// The picture's luma averaged over 4x4 blocks.
    fn low_res(&self, src: &Source) -> LowRes {
        let pw = self.mb_w * 16;
        LowRes::of_u16_plane(&src.planes[0], pw, pw, self.mb_h * 16)
    }
}

impl Encoder for H264Encoder {
    /// Pictures are coded I P B B P B B ...: pictures that will be B pictures wait for the P picture
    /// after them, which is coded first. The last picture before an IDR picture, or of the stream,
    /// is coded as P instead.
    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>> {
        let Frame::Video(v) = frame else {
            return Err(Error::invalid_input("the H.264 encoder received an audio frame"));
        };
        let src = self.source(v)?;
        let d = self.count;
        self.count += 1;
        let low = self.low_res(&src);
        let cut = self.last_low.as_ref().is_some_and(|prev| {
            let (inter, intra) = change_threads(prev, &low, if self.fast { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { 1 });
            inter as f64 > SCENE_CUT * intra as f64
        });
        self.last_low = Some(low);
        let forced = std::mem::take(&mut self.force_idr);
        let idr = forced || d == 0 || d - self.idr_at >= self.keyint || cut;
        let mut out = Vec::new();
        if idr || self.pending.len() == self.b_frames() {
            if idr {
                out = self.code_pending();
            }
            out.push(self.code_picture(&src, v.pts, if idr { 0 } else { 1 }, d));
            if self.fast {
                self.spare_src = Some(src);
            }
            for (s, pts, pd) in std::mem::take(&mut self.pending) {
                out.push(self.code_picture(&s, pts, 2, pd));
            }
        } else {
            self.pending.push((src, v.pts, d));
        }
        Ok(out)
    }

    fn flush(&mut self) -> Result<Vec<Packet>> {
        Ok(self.code_pending())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::h264::H264Decoder;
    use ironav_core::{Decoder, VideoFrame};

    /// Moving content: a gradient, two squares sliding at different speeds and a little noise.
    fn scene(w: usize, h: usize, t: usize) -> VideoFrame {
        let mut seed = 7u32 + t as u32 * 1000;
        let mut noise = move || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            ((seed >> 16) % 9) as i32 - 4
        };
        let mut y = vec![0u8; w * h];
        for r in 0..h {
            for c in 0..w {
                let mut v = (c * 160 / w + r * 60 / h) as i32 + 20;
                if (c + 3 * t) % w < w / 4 && r > h / 5 && r < h / 2 {
                    v = 220 - ((c + r) % 7) as i32 * 10;
                }
                if (c + w - (2 * t) % w) % w > w / 2 && (c + w - (2 * t) % w) % w < w / 2 + w / 6 && r > h / 2 + 4 {
                    v = 30 + ((r * 5) % 40) as i32;
                }
                y[r * w + c] = (v + noise()).clamp(0, 255) as u8;
            }
        }
        let (cw, ch) = (w / 2, h / 2);
        let u = (0..cw * ch).map(|i| (100 + (i % cw) * 50 / cw + t) as u8).collect();
        let v = (0..cw * ch).map(|i| (150 - (i / cw) * 40 / ch) as u8).collect();
        VideoFrame { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, pts: t as i64, planes: vec![y, u, v] }
    }

    fn psnr(a: &[u8], b: &[u8]) -> f64 {
        let se: f64 = a.iter().zip(b).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / a.len() as f64;
        10.0 * (255.0f64 * 255.0 / se.max(1e-9)).log10()
    }

    fn run(w: usize, h: usize, frames: usize, qp: Option<u8>, bitrate: Option<u32>, slices: usize) -> (Vec<VideoFrame>, Vec<VideoFrame>, usize) {
        run_with(w, h, frames, qp, bitrate, slices, 2)
    }

    /// `mode`: 0 CAVLC (Constrained Baseline), 1 CABAC (Main), 2 CABAC, the 8x8 transform and B
    /// pictures (High), 3 High without B pictures.
    #[allow(clippy::too_many_arguments)]
    fn run_with(w: usize, h: usize, frames: usize, qp: Option<u8>, bitrate: Option<u32>, slices: usize, mode: u8) -> (Vec<VideoFrame>, Vec<VideoFrame>, usize) {
        run_refs(w, h, frames, qp, bitrate, slices, mode, 1, false)
    }
    /// `run_with` with up to `refs` reference pictures.
    #[allow(clippy::too_many_arguments)]
    fn run_refs(w: usize, h: usize, frames: usize, qp: Option<u8>, bitrate: Option<u32>, slices: usize, mode: u8, refs: usize, sub8: bool) -> (Vec<VideoFrame>, Vec<VideoFrame>, usize) {
        let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(25, 1) };
        let mut enc = H264Encoder::new(&params, qp, bitrate).unwrap().with_refs(refs).with_sub8x8(sub8);
        enc.slices = slices;
        enc.cabac = mode > 0;
        enc.transform8 = mode > 1;
        enc.bframes = if mode == 2 { BFRAMES } else { 0 };
        let mut dec = H264Decoder::new();
        let (mut src, mut pkts, mut bytes) = (Vec::new(), Vec::new(), 0);
        for t in 0..frames {
            let f = scene(w, h, t);
            pkts.extend(enc.encode(&Frame::Video(f.clone())).unwrap());
            src.push(f);
        }
        pkts.extend(enc.flush().unwrap());
        let mut out = Vec::new();
        for p in &pkts {
            bytes += p.data.len();
            out.extend(dec.decode(p).unwrap());
        }
        out.extend(dec.flush().unwrap());
        // the encoder's VUI has no video signal type
        assert_eq!(dec.color_info(), None);
        let out: Vec<VideoFrame> = out.into_iter().map(|f| match f { Frame::Video(v) => v, _ => unreachable!() }).collect();
        // the decoder rebuilds each picture as the encoder reconstructed it, in display order
        assert_eq!(out.len(), frames);
        let s = enc.mb_w * 16;
        for (t, d) in out.iter().enumerate() {
            assert_eq!(d.pts, t as i64, "{w}x{h}: output order");
            let recon = &enc.recon.iter().find(|r| r.0 == d.pts).unwrap().1;
            for r in 0..h {
                assert_eq!(&d.planes[0][r * w..r * w + w], recon[0][r * s..r * s + w].iter().map(|&v| v as u8).collect::<Vec<_>>().as_slice(), "{w}x{h} mode {mode} frame {t} luma row {r}");
            }
            for c in 1..3 {
                for r in 0..h / 2 {
                    assert_eq!(&d.planes[c][r * w / 2..r * w / 2 + w / 2], recon[c][r * s / 2..r * s / 2 + w / 2].iter().map(|&v| v as u8).collect::<Vec<_>>().as_slice(), "{w}x{h} mode {mode} frame {t} plane {c} row {r}");
                }
            }
        }
        (src, out, bytes)
    }

    /// SEI NAL units spliced before the first picture give the decoder the HDR metadata; a
    /// truncated message does not stop decoding.
    #[test]
    fn decoder_reports_sei_hdr_metadata() {
        use crate::hdr::{mdcv_payload, sei_message, sei_nal};
        let params = StreamParams::Video { width: 64, height: 64, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(25, 1) };
        let mut enc = H264Encoder::new(&params, Some(26), None).unwrap();
        let mut pkts = Vec::new();
        for t in 0..2 {
            pkts.extend(enc.encode(&Frame::Video(scene(64, 64, t))).unwrap());
        }
        pkts.extend(enc.flush().unwrap());
        let mdcv = mdcv_payload([(8500, 39850), (6550, 2300), (35400, 14600)], (15635, 16450), 10_000_000, 1);
        let mut sei = sei_nal(&[6], &[sei_message(137, &mdcv), sei_message(144, &[0x03, 0xE8, 0x01, 0x90])]);
        sei.extend(sei_nal(&[6], &[sei_message(144, &[1, 2, 3, 4])[..4].to_vec()]));
        sei.extend(&pkts[0].data);
        pkts[0].data = sei;
        let mut dec = H264Decoder::new();
        assert_eq!(dec.hdr_metadata(), None);
        let mut frames = 0;
        for p in &pkts {
            frames += dec.decode(p).unwrap().len();
        }
        frames += dec.flush().unwrap().len();
        assert_eq!(frames, 2);
        let m = dec.hdr_metadata().expect("metadata");
        assert_eq!((m.max_cll, m.max_fall), (Some(1000), Some(400)));
        assert_eq!(m.mastering.unwrap().max_luminance, 1000.0);
    }

    /// Frames that share their planes with the decoder hold the same pictures as owned ones, also
    /// when the caller keeps every one of them while later pictures are decoded, and whether the
    /// picture is cropped at the bottom (shared), at the right (copied) or not at all.
    #[test]
    fn shared_frames_match_owned_frames() {
        for (w, h) in [(64, 48), (64, 40), (200, 120)] {
            let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(25, 1) };
            let mut enc = H264Encoder::new(&params, Some(26), None).unwrap().with_refs(2);
            let mut pkts = Vec::new();
            for t in 0..12 {
                pkts.extend(enc.encode(&Frame::Video(scene(w, h, t))).unwrap());
            }
            pkts.extend(enc.flush().unwrap());
            for threads in [1, 4] {
                let mut dec = H264Decoder::with_threads(threads);
                let mut owned = Vec::new();
                for p in &pkts {
                    owned.extend(dec.decode(p).unwrap());
                }
                owned.extend(dec.flush().unwrap());
                let mut dec = H264Decoder::with_threads(threads);
                let mut shared = Vec::new();
                for p in &pkts {
                    shared.extend(dec.decode_shared(p).unwrap());
                }
                shared.extend(dec.flush_shared().unwrap());
                assert_eq!(owned.len(), 12, "{w}x{h}, {threads} threads");
                assert_eq!(shared.len(), owned.len(), "{w}x{h}, {threads} threads");
                for (i, (o, s)) in owned.iter().zip(&shared).enumerate() {
                    let (Frame::Video(o), ironav_core::SharedFrame::Video(s)) = (o, s) else { panic!("not video") };
                    assert_eq!((s.width, s.height, s.pix_fmt, s.pts), (o.width, o.height, o.pix_fmt, o.pts), "{w}x{h}, {threads} threads, frame {i}");
                    assert_eq!(s.planes(), o.planes.iter().map(Vec::as_slice).collect::<Vec<_>>(), "{w}x{h}, {threads} threads, frame {i}");
                }
                // the frames own what they hold once the decoder is gone
                drop(dec);
                let copies: Vec<_> = shared.into_iter().map(Frame::from).collect();
                for (o, c) in owned.iter().zip(&copies) {
                    let (Frame::Video(o), Frame::Video(c)) = (o, c) else { panic!("not video") };
                    assert_eq!(c.planes, o.planes);
                }
            }
        }
    }

    #[test]
    fn decoder_rebuilds_the_encoders_reference() {
        for (w, h, slices, mode) in [(64, 48, 1, 2), (200, 120, 3, 2), (16, 16, 1, 2), (34, 18, 2, 2), (96, 80, 5, 2), (64, 48, 1, 3), (64, 48, 1, 1), (200, 120, 3, 1), (64, 48, 1, 0), (200, 120, 3, 0)] {
            for qp in [0, 4, 20, 30, 45, 51] {
                let (src, out, _) = run_with(w, h, 6, Some(qp), None, slices, mode);
                assert_eq!(out.len(), src.len());
                if qp == 20 {
                    for (s, d) in src.iter().zip(&out) {
                        let p = psnr(&s.planes[0], &d.planes[0]);
                        assert!(p > 36.0, "{w}x{h} qp {qp}: luma PSNR {p:.1}");
                    }
                }
            }
        }
    }

    #[test]
    fn sub8x8_partitions_decode_to_the_encoders_reference() {
        // with the option on, each run asserts that the decoder rebuilds the encoder's pictures; at QP
        // 4 and 20 (the QPs it applies to), its stream must differ from the one without the option
        for (w, h, slices) in [(64, 48, 1), (200, 120, 3)] {
            for qp in [4, 20] {
                for mode in [0, 1, 2] {
                    let (_, _, on) = run_refs(w, h, 8, Some(qp), None, slices, mode, 3, true);
                    let (_, _, off) = run_refs(w, h, 8, Some(qp), None, slices, mode, 3, false);
                    assert_ne!(on, off, "{w}x{h} qp {qp} mode {mode}: no sub-partitions were coded");
                }
            }
        }
    }

    #[test]
    fn several_references_decode_to_the_encoders_reference() {
        for refs in [2, 3, 4] {
            for (w, h, slices) in [(64, 48, 1), (200, 120, 3)] {
                for mode in [0, 1, 2] {
                    // the picture decoded with several references differs from the one decoded with one, at some QP
                    let used = [4, 26, 40].into_iter().any(|qp| {
                        let (_, multi, _) = run_refs(w, h, 8, Some(qp), None, slices, mode, refs, false);
                        let (_, single, _) = run_refs(w, h, 8, Some(qp), None, slices, mode, 1, false);
                        multi.iter().zip(&single).any(|(m, s)| m.planes != s.planes)
                    });
                    assert!(used, "{w}x{h} mode {mode}: {refs} references are never used");
                }
            }
        }
    }

    /// `scene` at 10 bits: its samples scaled up, with the low two bits changing from picture to picture.
    fn scene10(w: usize, h: usize, t: usize) -> VideoFrame {
        let f8 = scene(w, h, t);
        let planes = f8.planes.iter().map(|p| p.iter().flat_map(|&v| ((v as u16) << 2 | (t as u16 & 3)).to_le_bytes()).collect::<Vec<u8>>()).collect();
        VideoFrame { width: f8.width, height: f8.height, pix_fmt: PixelFormat::Yuv420p10, pts: f8.pts, planes }
    }

    #[test]
    fn ten_bit_pictures_decode_to_the_encoders_reference() {
        // CABAC with B pictures and the 8x8 transform (High 10), and CAVLC (High 10 without them)
        for (w, h, slices, cabac) in [(64, 48, 1, true), (200, 120, 3, true), (64, 48, 1, false), (200, 120, 3, false)] {
            for qp in [4, 20, 36] {
                let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p10, frame_rate: Rational::new(25, 1) };
                let mut enc = H264Encoder::new(&params, Some(qp), None).unwrap();
                enc.slices = slices;
                enc.cabac = cabac;
                enc.transform8 = cabac;
                enc.bframes = if cabac { BFRAMES } else { 0 };
                let (mut src, mut pkts) = (Vec::new(), Vec::new());
                for t in 0..6 {
                    let f = scene10(w, h, t);
                    pkts.extend(enc.encode(&Frame::Video(f.clone())).unwrap());
                    src.push(f);
                }
                pkts.extend(enc.flush().unwrap());
                let mut dec = H264Decoder::new();
                let mut out = Vec::new();
                for p in &pkts {
                    out.extend(dec.decode(p).unwrap());
                }
                out.extend(dec.flush().unwrap());
                assert_eq!(out.len(), 6, "{w}x{h} qp {qp}");
                let s = enc.mb_w * 16;
                let samples = |p: &[u8]| -> Vec<u16> { p.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect() };
                for f in out {
                    let Frame::Video(d) = f else { unreachable!() };
                    assert_eq!(d.pix_fmt, PixelFormat::Yuv420p10);
                    let recon = &enc.recon.iter().find(|r| r.0 == d.pts).unwrap().1;
                    let luma = samples(&d.planes[0]);
                    for r in 0..h {
                        assert_eq!(&luma[r * w..r * w + w], &recon[0][r * s..r * s + w], "{w}x{h} qp {qp} frame {} luma row {r}", d.pts);
                    }
                    for c in 1..3 {
                        let plane = samples(&d.planes[c]);
                        for r in 0..h / 2 {
                            assert_eq!(&plane[r * w / 2..r * w / 2 + w / 2], &recon[c][r * s / 2..r * s / 2 + w / 2], "{w}x{h} qp {qp} frame {} plane {c} row {r}", d.pts);
                        }
                    }
                    let se: f64 = samples(&src[d.pts as usize].planes[0]).iter().zip(&luma).map(|(&a, &b)| (a as f64 - b as f64).powi(2)).sum::<f64>() / (w * h) as f64;
                    let p = 10.0 * (1023.0f64 * 1023.0 / se.max(1e-9)).log10();
                    // measured 31 to 61 dB across these settings (the low bits change from picture to picture)
                    let want = match qp {
                        0..=10 => 48.0,
                        11..=28 => 36.0,
                        _ => 28.0,
                    };
                    assert!(p > want, "{w}x{h} qp {qp} frame {}: luma PSNR {p:.1}", d.pts);
                }
            }
        }
    }

    #[test]
    fn low_delay_decoding_learns_the_reordering_a_stream_does_not_declare() {
        let (w, h) = (64, 48);
        let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(25, 1) };
        // B pictures, as cameras send them, without saying how deep the reordering goes
        let mut enc = H264Encoder::new(&params, Some(26), None).unwrap();
        enc.no_reorder_info = true;
        let mut pkts = Vec::new();
        for t in 0..20 {
            pkts.extend(enc.encode(&Frame::Video(scene(w, h, t))).unwrap());
        }
        pkts.extend(enc.flush().unwrap());
        assert!(pkts.iter().any(|p| p.data.windows(5).any(|b| b[..3] == [0, 0, 1] && b[3] & 0x1F == 1 && b[3] >> 5 == 0)), "the stream has unreferenced (B) pictures");
        let run = |mut dec: H264Decoder| {
            let (mut early, mut all) = (0, Vec::new());
            for p in &pkts {
                let shown = dec.decode(p).unwrap();
                early += shown.len();
                all.extend(shown);
            }
            all.extend(dec.flush().unwrap());
            let pts: Vec<i64> = all.iter().map(|f| match f { Frame::Video(v) => v.pts, _ => unreachable!() }).collect();
            (early, pts, dec.late_pictures())
        };
        // as the level allows, the usual decoder holds many pictures back (all 20, at this size)
        let (early, pts, _) = run(H264Decoder::new());
        assert_eq!(pts, (0..20).collect::<Vec<i64>>());
        assert!(early <= 4, "{early} shown before the end");
        // low delay shows them at once, and leaves out the first B pictures, which taught it the depth
        let (early, pts, late) = run(H264Decoder::low_delay());
        assert_eq!(late, BFRAMES as u64);
        assert_eq!(pts.len(), 20 - BFRAMES);
        assert!(pts.windows(2).all(|p| p[0] < p[1]), "shown in order: {pts:?}");
        assert!(early >= 20 - BFRAMES - 2, "only {early} shown before the end");
    }

    #[test]
    fn low_latency_sends_each_picture_as_it_is_coded() {
        let (w, h) = (64, 48);
        let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(25, 1) };
        let mut enc = H264Encoder::new(&params, None, Some(150_000)).unwrap().low_latency();
        // on one thread: decoding on several holds pictures back while others are decoded
        let mut dec = H264Decoder::with_threads(1);
        let mut idrs = Vec::new();
        for t in 0..60 {
            let pkts = enc.encode(&Frame::Video(scene(w, h, t))).unwrap();
            assert_eq!(pkts.len(), 1, "picture {t} leaves as soon as it is coded");
            assert_eq!(pkts[0].pts, t as i64);
            if pkts[0].data.windows(4).any(|b| b[..3] == [0, 0, 1] && b[3] & 0x1F == 5) {
                idrs.push(t);
            }
            // no reordering is declared, so the decoder shows each picture at once too
            assert_eq!(dec.decode(&pkts[0]).unwrap().len(), 1, "picture {t} decoded at once");
        }
        assert!(enc.flush().unwrap().is_empty());
        assert!([0, 25, 50].iter().all(|i| idrs.contains(i)), "an IDR picture each second: {idrs:?}");
    }

    /// The profile_idc, constraint flags and level_idc of the first SPS in an Annex B stream.
    fn sps_head(data: &[u8]) -> [u8; 3] {
        let at = data.windows(4).position(|w| w[..3] == [0, 0, 1] && w[3] & 31 == 7).unwrap();
        [data[at + 4], data[at + 5], data[at + 6]]
    }

    #[test]
    fn constrained_baseline_live_streams_declare_it_and_decode() {
        let (w, h) = (64, 48);
        let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(25, 1) };
        let mut enc = H264Encoder::new(&params, None, Some(300_000)).unwrap().low_latency().constrained_baseline();
        let mut dec = H264Decoder::with_threads(1);
        let (mut first, mut out) = (None, 0);
        for t in 0..30 {
            for p in enc.encode(&Frame::Video(scene(w, h, t))).unwrap() {
                first.get_or_insert_with(|| p.data.clone());
                out += dec.decode(&p).unwrap().len();
            }
        }
        assert_eq!(out, 30);
        let head = sps_head(&first.unwrap());
        // Baseline with constraint_set0 and 1, the id a browser offers as 42e01f / 42c01f
        assert_eq!((head[0], head[1] & 0xC0), (66, 0xC0));
        // the default is High
        let mut enc = H264Encoder::new(&params, None, Some(300_000)).unwrap().low_latency();
        let p = enc.encode(&Frame::Video(scene(w, h, 0))).unwrap();
        assert_eq!(sps_head(&p[0].data)[0], 100);
    }

    #[test]
    fn the_sps_level_follows_the_picture_size_and_rate() {
        let level = |w: u32, h: u32, fps: i64| {
            let params = StreamParams::Video { width: w, height: h, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(fps, 1) };
            let mut enc = H264Encoder::new(&params, Some(40), None).unwrap().low_latency();
            let f = Frame::Video(scene(w as usize, h as usize, 0));
            sps_head(&enc.encode(&f).unwrap()[0].data)[2]
        };
        assert_eq!(level(1280, 720, 30), 31);
        assert_eq!(level(1920, 1080, 30), 40);
        assert_eq!(level(1920, 1080, 60), 42);
        assert_eq!(level(2560, 1440, 30), 50);
        assert_eq!(level(3840, 2160, 30), 51);
    }

    #[test]
    fn a_scene_cut_starts_an_idr_picture() {
        let (w, h) = (96, 64);
        let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(25, 1) };
        let mut enc = H264Encoder::new(&params, Some(26), None).unwrap();
        let mut dec = H264Decoder::new();
        let mut pkts = Vec::new();
        for t in 0..10 {
            // from the sixth picture on, a vertical gradient instead
            let mut f = scene(w, h, t);
            if t >= 5 {
                for (i, v) in f.planes[0].iter_mut().enumerate() {
                    *v = (255 - i / w * 3) as u8;
                }
            }
            pkts.extend(enc.encode(&Frame::Video(f)).unwrap());
        }
        pkts.extend(enc.flush().unwrap());
        // NAL units of type 5 (IDR slices)
        let idr = |p: &Packet| p.data.windows(4).any(|w| w[..3] == [0, 0, 1] && w[3] & 31 == 5);
        let idrs: Vec<i64> = pkts.iter().filter(|p| idr(p)).map(|p| p.pts).collect();
        assert_eq!(idrs, [0, 5]);
        let mut out = Vec::new();
        for p in &pkts {
            out.extend(dec.decode(p).unwrap());
        }
        out.extend(dec.flush().unwrap());
        assert_eq!(out.len(), 10);
        for f in out {
            let Frame::Video(d) = f else { unreachable!() };
            let recon = &enc.recon.iter().find(|r| r.0 == d.pts).unwrap().1;
            let s = enc.mb_w * 16;
            for r in 0..h {
                assert_eq!(&d.planes[0][r * w..r * w + w], recon[0][r * s..r * s + w].iter().map(|&v| v as u8).collect::<Vec<_>>().as_slice(), "frame {} row {r}", d.pts);
            }
        }
    }

    #[test]
    fn a_forced_idr_picture_starts_a_new_gop_that_the_pictures_after_it_predict_from() {
        let (w, h) = (96, 64);
        let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(25, 1) };
        // without B pictures, and with them (the pictures waiting for their P picture are coded first)
        for bframes in [0, BFRAMES] {
            // an IDR picture every 5 pictures, and one forced at picture 3: the count starts again from it
            let mut enc = H264Encoder::new(&params, Some(26), None).unwrap().with_keyint(5);
            enc.bframes = bframes;
            let mut pkts = Vec::new();
            for t in 0..12 {
                if t == 3 {
                    enc.force_idr();
                }
                pkts.extend(enc.encode(&Frame::Video(scene(w, h, t))).unwrap());
            }
            pkts.extend(enc.flush().unwrap());
            // NAL units of a given type (5 IDR slices, 7 SPS, 8 PPS, 1 P slices)
            let has = |p: &Packet, want: u8| p.data.windows(4).any(|w| w[..3] == [0, 0, 1] && w[3] & 31 == want);
            let idrs: Vec<i64> = pkts.iter().filter(|p| has(p, 5)).map(|p| p.pts).collect();
            assert_eq!(idrs, [0, 3, 8], "bframes {bframes}");
            for t in [0, 3, 8] {
                let p = pkts.iter().find(|p| p.pts == t).unwrap();
                assert!(has(p, 7) && has(p, 8), "bframes {bframes}: the IDR picture at {t} has its parameter sets");
            }
            if bframes == 0 {
                // the pictures after the forced one are P pictures, predicted from it
                for t in 4..8 {
                    let p = pkts.iter().find(|p| p.pts == t).unwrap();
                    assert!(has(p, 1) && !has(p, 5), "picture {t} is a P picture");
                }
            }
            let mut dec = H264Decoder::new();
            let mut out = Vec::new();
            for p in &pkts {
                out.extend(dec.decode(p).unwrap());
            }
            out.extend(dec.flush().unwrap());
            assert_eq!(out.len(), 12, "bframes {bframes}");
            // each decoded picture is what the encoder reconstructed, so the pictures after the IDR picture
            // were predicted from the references it kept
            let s = enc.mb_w * 16;
            for f in out {
                let Frame::Video(d) = f else { unreachable!() };
                let recon = &enc.recon.iter().find(|r| r.0 == d.pts).unwrap().1;
                for r in 0..h {
                    assert_eq!(&d.planes[0][r * w..r * w + w], recon[0][r * s..r * s + w].iter().map(|&v| v as u8).collect::<Vec<_>>().as_slice(), "bframes {bframes} frame {} row {r}", d.pts);
                }
            }
        }
    }

    #[test]
    fn a_bit_rate_is_followed_on_average() {
        let target = 300_000;
        let (_, _, bytes) = run(160, 96, 75, None, Some(target), 2);
        let rate = bytes as f64 * 8.0 / 3.0;
        assert!((rate / target as f64 - 1.0).abs() < 0.25, "{rate:.0} bit/s against {target}");
    }

    /// Codes `frames` of `scene` with the live settings and `realtime`, decodes the packets, and checks
    /// each picture is what the encoder reconstructed. Returns the packets, the source pictures and the
    /// decoded ones.
    fn run_realtime(w: usize, h: usize, frames: usize, qp: Option<u8>, bitrate: Option<u32>) -> (Vec<Packet>, Vec<VideoFrame>, Vec<VideoFrame>) {
        let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(30, 1) };
        let mut enc = H264Encoder::new(&params, qp, bitrate).unwrap().low_latency().constrained_baseline().realtime();
        let (mut src, mut pkts) = (Vec::new(), Vec::new());
        for t in 0..frames {
            let f = scene(w, h, t);
            pkts.extend(enc.encode(&Frame::Video(f.clone())).unwrap());
            src.push(f);
        }
        pkts.extend(enc.flush().unwrap());
        assert_eq!(pkts.len(), frames, "{w}x{h}: one packet per picture, none held back");
        let mut dec = H264Decoder::new();
        let mut out = Vec::new();
        for p in &pkts {
            out.extend(dec.decode(p).unwrap());
        }
        out.extend(dec.flush().unwrap());
        let out: Vec<VideoFrame> = out.into_iter().map(|f| match f { Frame::Video(v) => v, _ => unreachable!() }).collect();
        assert_eq!(out.len(), frames, "{w}x{h}");
        let s = enc.mb_w * 16;
        for (t, d) in out.iter().enumerate() {
            assert_eq!(d.pts, t as i64);
            let recon = &enc.recon.iter().find(|r| r.0 == d.pts).unwrap().1;
            for r in 0..h {
                assert_eq!(&d.planes[0][r * w..r * w + w], recon[0][r * s..r * s + w].iter().map(|&v| v as u8).collect::<Vec<_>>().as_slice(), "{w}x{h} frame {t} luma row {r}");
            }
            for c in 1..3 {
                for r in 0..h / 2 {
                    assert_eq!(&d.planes[c][r * w / 2..r * w / 2 + w / 2], recon[c][r * s / 2..r * s / 2 + w / 2].iter().map(|&v| v as u8).collect::<Vec<_>>().as_slice(), "{w}x{h} frame {t} plane {c} row {r}");
                }
            }
        }
        (pkts, src, out)
    }

    /// The NAL units of an Annex B packet: (nal_unit_type, the bytes after the header).
    fn nals(data: &[u8]) -> Vec<(u8, Vec<u8>)> {
        let mut starts = Vec::new();
        let mut i = 0;
        while i + 3 < data.len() {
            if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
                starts.push(i + 3);
                i += 3;
            } else {
                i += 1;
            }
        }
        starts.iter().enumerate().map(|(k, &s)| (data[s] & 31, data[s + 1..starts.get(k + 1).map_or(data.len(), |&n| n - 3)].to_vec())).collect()
    }

    #[test]
    fn realtime_pictures_decode_to_what_was_reconstructed_at_a_sensible_quality() {
        // several slices (three rows or more each), a size that is not whole macroblocks, one slice, and
        // enough rows for the loop filter's wave to run several rows at once
        for (w, h) in [(176, 144), (100, 68), (64, 16), (320, 240)] {
            let (_, src, out) = run_realtime(w, h, 8, Some(26), None);
            for (s, d) in src.iter().zip(&out) {
                let p = psnr(&s.planes[0], &d.planes[0]);
                assert!(p > 30.0, "{w}x{h}: {p:.1} dB at picture {}", s.pts);
            }
        }
    }

    #[test]
    fn realtime_follows_a_bit_rate() {
        let target = 400_000u32;
        let (pkts, _, _) = run_realtime(176, 144, 60, None, Some(target));
        let bytes: usize = pkts.iter().map(|p| p.data.len()).sum();
        let rate = bytes as f64 * 8.0 / 2.0;
        assert!(rate < target as f64 * 1.6, "{rate:.0} bit/s against {target}");
    }

    #[test]
    fn realtime_streams_stay_constrained_baseline() {
        let (pkts, _, _) = run_realtime(176, 144, 4, Some(26), None);
        let n = nals(&pkts[0].data);
        let sps = n.iter().find(|n| n.0 == 7).expect("an SPS ahead of the IDR picture");
        assert_eq!(sps.1[0], 66, "profile_idc");
        assert_eq!(sps.1[1] & 0b1100_0000, 0b1100_0000, "constraint_set0 and 1");
        let pps = n.iter().find(|n| n.0 == 8).expect("a PPS");
        // pic_parameter_set_id and seq_parameter_set_id are ue(0), one bit each; then entropy_coding_mode_flag
        assert_eq!(pps.1[0] & 0b0010_0000, 0, "CAVLC: entropy_coding_mode_flag is 0");
        assert!(n.iter().any(|n| n.0 == 5));
        for p in &pkts[1..] {
            assert!(nals(&p.data).iter().all(|n| n.0 == 1), "P pictures only: no B pictures, no parameter sets");
        }
    }

    #[test]
    fn realtime_codes_a_keyframe_when_asked() {
        let params = StreamParams::Video { width: 96, height: 64, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(30, 1) };
        let mut enc = H264Encoder::new(&params, Some(26), None).unwrap().low_latency().constrained_baseline().realtime().with_keyint(1000);
        let mut kinds = Vec::new();
        for t in 0..9 {
            if t == 5 {
                enc.force_idr();
            }
            let pkts = enc.encode(&Frame::Video(scene(96, 64, t))).unwrap();
            assert_eq!(pkts.len(), 1);
            let n = nals(&pkts[0].data);
            kinds.push(n.iter().any(|n| n.0 == 5));
            if t == 5 {
                assert!(n.iter().any(|n| n.0 == 7) && n.iter().any(|n| n.0 == 8), "parameter sets ahead of a forced IDR picture");
            }
        }
        assert_eq!(kinds, [true, false, false, false, false, true, false, false, false]);
    }

    #[test]
    fn realtime_skips_a_still_picture_and_codes_a_change() {
        let (w, h) = (176, 144);
        let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(30, 1) };
        let mut enc = H264Encoder::new(&params, Some(26), None).unwrap().low_latency().constrained_baseline().realtime();
        let still = scene(w, h, 0);
        let mut sizes = Vec::new();
        for t in 0..6 {
            let mut f = still.clone();
            f.pts = t;
            if t == 5 {
                // a small change: a bright block at the top left
                for r in 0..16 {
                    f.planes[0][r * w..r * w + 16].fill(250);
                }
            }
            sizes.push(enc.encode(&Frame::Video(f)).unwrap()[0].data.len());
        }
        assert!(sizes[2..5].iter().all(|&s| s < 60), "a still picture costs little: {sizes:?}");
        assert!(sizes[5] > sizes[4] && sizes[5] < sizes[0] / 2, "a small change costs a little more: {sizes:?}");
    }

    #[test]
    fn the_threaded_half_sample_planes_equal_the_single_threaded_ones() {
        let (pw, ph) = (80usize, 112usize);
        let mut seed = 5u32;
        let luma: Vec<u16> = (0..pw * ph)
            .map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                ((seed >> 16) % 256) as u16
            })
            .collect();
        let one = HalfPel::new(&luma, pw, ph, 8);
        let spare = HalfPel::rebuild(None, &luma, pw, ph, 8, 5);
        // a second picture written over the first's buffers
        let luma2: Vec<u16> = luma.iter().map(|&v| 255 - v).collect();
        let two = HalfPel::rebuild(Some(spare), &luma2, pw, ph, 8, 7);
        let ref2 = HalfPel::new(&luma2, pw, ph, 8);
        let three = HalfPel::rebuild(None, &luma, pw, ph, 8, 3);
        for (x, y) in [(0, 0), (16, 16), (64, 96)] {
            for mv in [[0i16, 0], [1, 0], [2, 2], [3, -3], [-9, 14], [26, 31]] {
                let (mut a, mut b, mut c) = ([0u16; 256], [0u16; 256], [0u16; 256]);
                one.predict(x, y, mv, 16, 16, &mut a);
                three.predict(x, y, mv, 16, 16, &mut b);
                assert_eq!(a, b);
                two.predict(x, y, mv, 16, 16, &mut b);
                ref2.predict(x, y, mv, 16, 16, &mut c);
                assert_eq!(b, c);
            }
        }
    }

    // ---- live remote-desktop rate control: variable frame rate, text-like content ----

    /// A text-like page: a grid of 8x16 glyph cells, each drawn from its id.
    struct Page {
        cells: Vec<Vec<u32>>,
        seed: u32,
    }

    impl Page {
        fn rnd(&mut self) -> u32 {
            self.seed = self.seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            self.seed >> 8
        }
        fn new(w: usize, h: usize) -> Self {
            let mut p = Page { cells: Vec::new(), seed: 99 };
            for _ in 0..h / 16 {
                let line = (0..w / 8).map(|c| if c < 60 { p.rnd() | 1 } else { 0 }).collect();
                p.cells.push(line);
            }
            p
        }
        /// Re-rolls `n` glyphs in the text area.
        fn type_chars(&mut self, n: usize) {
            for _ in 0..n {
                let (r, c) = (self.rnd() as usize % self.cells.len(), self.rnd() as usize % 60);
                self.cells[r][c] = self.rnd() | 1;
            }
        }
        fn scroll(&mut self, lines: usize) {
            for _ in 0..lines {
                self.cells.remove(0);
                let line = (0..self.cells[0].len()).map(|c| if c < 60 { self.rnd() | 1 } else { 0 }).collect();
                self.cells.push(line);
            }
        }
        fn frame(&self, w: usize, h: usize, pts: i64) -> VideoFrame {
            let mut y = vec![240u8; w * h];
            for (r, line) in self.cells.iter().enumerate() {
                for (c, &id) in line.iter().enumerate() {
                    if id == 0 {
                        continue;
                    }
                    // a 5x9 dot matrix, the glyph's bits picking the dots
                    for gy in 0..9 {
                        for gx in 0..5 {
                            if (id.wrapping_mul(2_654_435_761).rotate_left((gy * 5 + gx) as u32) >> 3) & 3 == 0 {
                                y[(r * 16 + 3 + gy) * w + c * 8 + 1 + gx] = 40;
                            }
                        }
                    }
                }
            }
            let (cw, ch) = (w / 2, h / 2);
            VideoFrame { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, pts, planes: vec![y, vec![128; cw * ch], vec![128; cw * ch]] }
        }
    }

    fn frame_noise(px: &mut u8, v: u32) {
        *px = 60 + v as u8 + (v as u8 ^ 0x2a) % 40;
    }

    struct LivePic {
        qp: i32,
        bits: usize,
        idr: bool,
        /// The picture follows a scroll (within a few pictures) rather than steady typing.
        busy: bool,
        pts: i64,
    }

    /// Drives the encoder as the remote-desktop viewer does: 640x480 at 4 Mbit/s, 30 fps, live settings, a
    /// picture only when the screen changes (typing at 5 to 30 pictures a second with gaps up to a second),
    /// two scrolls and one asked-for keyframe. Gaps come from a fixed sequence, in 1/30 s pts ticks.
    fn live_run(rate: u32, noise: u32) -> Vec<LivePic> {
        let (w, h) = (640usize, 480usize);
        let params = StreamParams::Video { width: w as u32, height: h as u32, pix_fmt: PixelFormat::Yuv420p, frame_rate: Rational::new(30, 1) };
        let mut enc = H264Encoder::new(&params, None, Some(rate)).unwrap().low_latency().constrained_baseline().realtime().with_time_base(Rational::new(1, 30));
        let mut page = Page::new(w, h);
        let mut seed = 12345u32;
        let mut rnd = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 8) % n
        };
        let (mut pts, mut out, mut last_scroll) = (0i64, Vec::new(), -100i64);
        for i in 0..260i64 {
            let gap = match rnd(100) {
                0..=69 => 2 + rnd(3),
                70..=89 => 5 + rnd(6),
                90..=97 => 11 + rnd(10),
                _ => 30,
            } as i64;
            pts += gap;
            if i == 90 || i == 170 {
                page.scroll(1 + rnd(3) as usize);
                last_scroll = i;
            } else {
                page.type_chars(2 + rnd(3) as usize);
            }
            if i == 130 {
                enc.force_idr();
            }
            let mut frame = page.frame(w, h, pts);
            // a busy region, as a playing video or an animation is: up to `noise` macroblocks refilled with noise
            for _ in 0..if noise > 0 { rnd(noise + 1) } else { 0 } {
                let (mx, my) = (rnd(40) as usize, 20 + rnd(10) as usize);
                for r in 0..16 {
                    for c in 0..16 {
                        frame_noise(&mut frame.planes[0][(my * 16 + r) * w + mx * 16 + c], rnd(100));
                    }
                }
            }
            let qp = enc.next_qp(1);
            let pkts = enc.encode(&Frame::Video(frame)).unwrap();
            assert_eq!(pkts.len(), 1);
            let idr = nals(&pkts[0].data).iter().any(|n| n.0 == 5);
            out.push(LivePic { qp: if idr { enc.next_qp(0) } else { qp }, bits: pkts[0].data.len() * 8, idr, busy: i - last_scroll < 8, pts });
        }
        out
    }

    struct LiveStats {
        sd: f64,
        reversals: usize,
        rate_share: f64,
        burst_secs: f64,
    }

    fn live_measure(rate: u32, noise: u32) -> LiveStats {
        let pics = live_run(rate, noise);
        let rate = rate as f64;
        // steady typing: after the start-up, leaving out IDR pictures and the few pictures after a scroll
        let steady: Vec<&LivePic> = pics.iter().enumerate().filter(|(i, p)| *i >= 15 && !p.idr && !p.busy).map(|(_, p)| p).collect();
        let qps: Vec<f64> = steady.iter().map(|p| p.qp as f64).collect();
        let mean = qps.iter().sum::<f64>() / qps.len() as f64;
        let sd = (qps.iter().map(|q| (q - mean).powi(2)).sum::<f64>() / qps.len() as f64).sqrt();
        // direction reversals of the quantiser, a step up followed by a step down or the other way
        let steps: Vec<i32> = steady.windows(2).map(|p| (p[1].qp - p[0].qp).signum()).filter(|&d| d != 0).collect();
        let reversals = steps.windows(2).filter(|d| d[0] != d[1]).count();
        let total: usize = pics.iter().map(|p| p.bits).sum();
        let secs = (pics.last().unwrap().pts - pics[0].pts) as f64 / 30.0;
        let burst = pics.iter().filter(|p| !p.idr).map(|p| p.bits).max().unwrap() as f64;
        let maxjump = steady.windows(2).map(|p| (p[1].qp - p[0].qp).abs()).max().unwrap();
        eprintln!(
            "LIVE rate {rate} steady n={} qp mean {mean:.1} sd {sd:.2} reversals {reversals} maxjump {maxjump} | avg rate {:.0} bit/s ({:.1}% of target) over {secs:.1}s | largest non-IDR picture {burst:.0} bits = {:.0} ms of rate",
            steady.len(),
            total as f64 / secs,
            100.0 * total as f64 / secs / rate,
            1000.0 * burst / rate,
        );
        LiveStats { sd, reversals, rate_share: total as f64 / secs / rate, burst_secs: burst / rate }
    }

    /// Quiet typing at 4 Mbit/s asks for far less than the rate: the quantiser must settle, not wander, and
    /// the largest picture outside an IDR stays near a quarter second of bits. Before the leaky bucket this
    /// had 15 direction reversals and a 403 ms picture.
    #[test]
    fn live_typing_at_a_high_rate_has_a_steady_quantiser() {
        let s = live_measure(4_000_000, 0);
        assert!(s.sd < 2.5 && s.reversals <= 5, "qp sd {:.2}, {} reversals", s.sd, s.reversals);
        assert!(s.burst_secs < 0.35, "a burst of {:.0} ms", s.burst_secs * 1000.0);
    }

    /// With a busy region the rate binds. Pictures come on change only, so the rate must follow the time
    /// between them, not the picture count: before, the encoder used 21 percent of the rate at quantiser 40
    /// and its quantiser reversed direction 87 times (with only the clock fixed, 82 times and 1.4 s bursts).
    #[test]
    fn live_busy_screen_follows_the_rate_in_real_time() {
        let s = live_measure(1_000_000, 60);
        assert!(s.rate_share > 0.5 && s.rate_share < 1.1, "{:.0} percent of the rate", s.rate_share * 100.0);
        assert!(s.sd < 3.0 && s.reversals <= 12, "qp sd {:.2}, {} reversals", s.sd, s.reversals);
    }
}
