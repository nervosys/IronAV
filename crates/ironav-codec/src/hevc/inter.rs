//! Inter prediction: prediction unit syntax, motion vector derivation (merge, AMVP and temporal
//! candidates) and motion compensation with weighted prediction (ITU-T H.265 8.5.3).

use super::frame::*;
use super::ps::SliceType;
use super::shared::SharedFrame;
use super::slice::{bad, plane_mut_target, Dec, PartMode};
use super::tables::*;
use super::RefPic;
use ironav_core::Result;

const COMB: [(usize, usize); 12] = [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1), (0, 3), (3, 0), (1, 3), (3, 1), (2, 3), (3, 2)];

fn same_motion(a: &MvField, b: &MvField) -> bool {
    a.pred & 3 == b.pred & 3 && (!a.uses(0) || (a.mv[0] == b.mv[0] && a.ref_idx[0] == b.ref_idx[0])) && (!a.uses(1) || (a.mv[1] == b.mv[1] && a.ref_idx[1] == b.ref_idx[1]))
}

pub(super) fn scale_mv(mv: [i16; 2], td: i32, tb: i32) -> [i16; 2] {
    let td = td.clamp(-128, 127);
    let tb = tb.clamp(-128, 127);
    if td == 0 {
        return mv;
    }
    let tx = (16384 + (td.abs() >> 1)) / td;
    let f = ((tb * tx + 32) >> 6).clamp(-4096, 4095);
    let s = |v: i16| -> i16 {
        let p = f * v as i32;
        (p.signum() * ((p.abs() + 127) >> 8)).clamp(-32768, 32767) as i16
    };
    [s(mv[0]), s(mv[1])]
}

impl<'a> Dec<'a> {
    fn ref_of(&self, l: usize, idx: i8) -> Option<&RefPic> {
        self.refs[l].get(idx as usize)
    }

    /// Fills in the reference POCs and long-term bits of a motion field from its indices.
    fn complete(&self, m: &mut MvField) {
        for l in 0..2 {
            if m.uses(l) {
                match self.ref_of(l, m.ref_idx[l]) {
                    Some(r) => {
                        m.ref_poc[l] = r.poc;
                        if r.long_term {
                            m.pred |= 4 << l;
                        }
                    }
                    None => m.pred &= !(1 << l),
                }
            }
        }
    }

    #[inline(always)]
    fn mv_at(&self, x: usize, y: usize) -> MvField {
        self.pic.frame.mv[((y >> 2) & self.pic.mv_row_mask) * self.pic.w4 + (x >> 2)]
    }

    /// Availability of the prediction block covering (`xn`, `yn`) for the one at (`xp`, `yp`) (6.4.2).
    #[allow(clippy::too_many_arguments)]
    fn pb_avail(&self, xcb: usize, ycb: usize, ncbs: usize, xp: usize, yp: usize, w: usize, h: usize, part_idx: usize, xn: i32, yn: i32) -> bool {
        let same_cb = xn >= xcb as i32 && yn >= ycb as i32 && xn < (xcb + ncbs) as i32 && yn < (ycb + ncbs) as i32;
        let a = if !same_cb {
            self.avail(xp, yp, xn, yn)
        } else {
            !((w << 1) == ncbs && (h << 1) == ncbs && part_idx == 1 && ycb + h <= yn as usize && xcb + w > xn as usize)
        };
        a && self.pic.pred_mode[self.i4(xn as usize, yn as usize)] == PRED_INTER
    }

    // ------------------------------------------------------------ syntax

    pub(super) fn parse_inter_pus(&mut self, x0: usize, y0: usize, size: usize) -> Result<bool> {
        use PartMode::*;
        let s = size;
        let parts: &[(usize, usize, usize, usize)] = match self.part_mode {
            P2Nx2N => &[(0, 0, s, s)],
            P2NxN => &[(0, 0, s, s / 2), (0, s / 2, s, s / 2)],
            PNx2N => &[(0, 0, s / 2, s), (s / 2, 0, s / 2, s)],
            PNxN => &[(0, 0, s / 2, s / 2), (s / 2, 0, s / 2, s / 2), (0, s / 2, s / 2, s / 2), (s / 2, s / 2, s / 2, s / 2)],
            P2NxnU => &[(0, 0, s, s / 4), (0, s / 4, s, s * 3 / 4)],
            P2NxnD => &[(0, 0, s, s * 3 / 4), (0, s * 3 / 4, s, s / 4)],
            PnLx2N => &[(0, 0, s / 4, s), (s / 4, 0, s * 3 / 4, s)],
            PnRx2N => &[(0, 0, s * 3 / 4, s), (s * 3 / 4, 0, s / 4, s)],
        };
        let mut merge0 = false;
        for (i, &(dx, dy, w, h)) in parts.iter().enumerate() {
            let merged = self.pu(x0 + dx, y0 + dy, w, h, x0, y0, size, i, false)?;
            if i == 0 {
                merge0 = merged;
            }
        }
        Ok(merge0)
    }

    /// A skipped coding unit: one merged 2Nx2N prediction unit.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn prediction_unit(&mut self, x0: usize, y0: usize, w: usize, h: usize, xcb: usize, ycb: usize, ncbs: usize, part_idx: usize, skip: bool) -> Result<()> {
        self.pu(x0, y0, w, h, xcb, ycb, ncbs, part_idx, skip).map(|_| ())
    }

    fn parse_ref_idx(&mut self, n: usize) -> usize {
        let max = n - 1;
        let mut i = 0;
        while i < 2 && i < max && self.cab.decision(REF_IDX_L0_OFFSET + i) == 1 {
            i += 1;
        }
        if i == 2 {
            while i < max && self.cab.bypass() == 1 {
                i += 1;
            }
        }
        i
    }

    fn parse_mvd(&mut self) -> Result<[i32; 2]> {
        let g0 = [self.cab.decision(ABS_MVD_GREATER0_FLAG_OFFSET) == 1, self.cab.decision(ABS_MVD_GREATER0_FLAG_OFFSET) == 1];
        let mut g1 = [false; 2];
        for c in 0..2 {
            if g0[c] {
                g1[c] = self.cab.decision(ABS_MVD_GREATER1_FLAG_OFFSET + 1) == 1;
            }
        }
        let mut out = [0i32; 2];
        for c in 0..2 {
            if !g0[c] {
                continue;
            }
            let mut abs = 1i32;
            if g1[c] {
                let mut k = 1u32;
                let mut v = 0i32;
                while self.cab.bypass() == 1 {
                    v += 1 << k;
                    k += 1;
                    if k > 20 {
                        return Err(bad("motion vector difference is too large"));
                    }
                }
                v += self.cab.bypass_bits(k) as i32;
                abs = v + 2;
            }
            out[c] = if self.cab.bypass() == 1 { -abs } else { abs };
        }
        Ok(out)
    }

    /// One prediction unit: syntax, motion derivation and motion compensation. Returns the merge flag.
    #[allow(clippy::too_many_arguments)]
    fn pu(&mut self, x: usize, y: usize, w: usize, h: usize, xcb: usize, ycb: usize, ncbs: usize, part_idx: usize, skip: bool) -> Result<bool> {
        let hdr = self.hdr;
        let merge = skip || self.cab.decision(MERGE_FLAG_OFFSET) == 1;
        let mut m;
        if merge {
            let mut idx = 0;
            if hdr.max_num_merge_cand > 1 && self.cab.decision(MERGE_IDX_OFFSET) == 1 {
                idx = 1;
                while idx < hdr.max_num_merge_cand - 1 && self.cab.bypass() == 1 {
                    idx += 1;
                }
            }
            m = self.merge_candidate(x, y, w, h, xcb, ycb, ncbs, part_idx, idx);
            if m.pred & 3 == 3 && w + h == 12 {
                m.pred &= !2;
                m.ref_idx[1] = -1;
                m.mv[1] = [0, 0];
            }
        } else {
            let mut idc = 0; // 0 = L0, 1 = L1, 2 = bi
            if hdr.slice_type == SliceType::B {
                let depth = self.pic.ct_depth[self.i4(xcb, ycb)] as usize;
                idc = if w + h != 12 && self.cab.decision(INTER_PRED_IDC_OFFSET + depth) == 1 { 2 } else { self.cab.decision(INTER_PRED_IDC_OFFSET + 4) as usize };
            }
            m = MvField { ref_idx: [-1, -1], ..Default::default() };
            let mut mvd = [[0i32; 2]; 2];
            let mut mvp_flag = [0usize; 2];
            for l in 0..2 {
                if !(idc == 2 || idc == l) {
                    continue;
                }
                let n = hdr.num_ref_idx[l];
                if n == 0 {
                    return Err(bad("prediction from an empty reference list"));
                }
                m.ref_idx[l] = self.parse_ref_idx(n) as i8;
                m.pred |= 1 << l;
                mvd[l] = if l == 1 && hdr.mvd_l1_zero && idc == 2 { [0, 0] } else { self.parse_mvd()? };
                mvp_flag[l] = self.cab.decision(MVP_LX_FLAG_OFFSET) as usize;
            }
            self.complete(&mut m);
            for l in 0..2 {
                if m.uses(l) {
                    let p = self.amvp(x, y, w, h, xcb, ycb, ncbs, part_idx, l, m.ref_idx[l] as usize, mvp_flag[l]);
                    m.mv[l] = [(p[0] as i32 + mvd[l][0]) as i16, (p[1] as i32 + mvd[l][1]) as i16];
                }
            }
        }
        self.complete(&mut m);
        if m.pred & 3 == 0 {
            return Err(bad("prediction unit without a usable reference"));
        }
        // store the motion and mark the prediction block edges for the deblocking filter
        let (w4, mask) = (self.pic.w4, self.pic.mv_row_mask);
        let (x4, nw) = (x >> 2, w >> 2);
        let mv_buf = &mut self.pic.frame.mv;
        for yy in (y >> 2)..((y + h) >> 2) {
            mv_buf[(yy & mask) * w4 + x4..][..nw].fill(m);
        }
        self.mark_edges(x, y, w, h, EDGE_PU_V | EDGE_PU_H);
        self.motion_compensate(x, y, w, h, &m)?;
        Ok(merge)
    }

    // ------------------------------------------------------------ merge mode

    #[allow(clippy::too_many_arguments)]
    fn merge_candidate(&mut self, x: usize, y: usize, w: usize, h: usize, xcb: usize, ycb: usize, ncbs: usize, part_idx: usize, merge_idx: usize) -> MvField {
        let pps = self.pps;
        let (mut x, mut y, mut w, mut h, mut part_idx) = (x, y, w, h, part_idx);
        let mut part_mode = self.part_mode;
        // with a large parallel merge level the prediction units of an 8x8 CU share one candidate list
        if pps.log2_parallel_merge_level > 2 && ncbs == 8 {
            (x, y, w, h, part_idx) = (xcb, ycb, ncbs, ncbs, 0);
            part_mode = PartMode::P2Nx2N;
        }
        let pml = pps.log2_parallel_merge_level;
        let max = self.hdr.max_num_merge_cand;
        let mut list = [MvField::default(); 5];
        let mut count = 0;
        let (xi, yi, wi, hi) = (x as i32, y as i32, w as i32, h as i32);
        let get = |s: &Self, xn: i32, yn: i32| -> Option<MvField> {
            if (xi >> pml) == (xn >> pml) && (yi >> pml) == (yn >> pml) {
                return None;
            }
            if !s.pb_avail(xcb, ycb, ncbs, x, y, w, h, part_idx, xn, yn) {
                return None;
            }
            Some(s.mv_at(xn as usize, yn as usize))
        };
        let eq = |a: &Option<MvField>, b: &MvField| a.as_ref().is_some_and(|a| same_motion(a, b));
        // spatial candidates; the availability used for pruning ignores earlier pruning
        let a1 = if matches!(part_mode, PartMode::PNx2N | PartMode::PnLx2N | PartMode::PnRx2N) && part_idx == 1 { None } else { get(self, xi - 1, yi + hi - 1) };
        if let Some(c) = a1 {
            if merge_idx == 0 {
                return Self::strip(c);
            }
            list[0] = c;
            count = 1;
        }
        let b1 = if matches!(part_mode, PartMode::P2NxN | PartMode::P2NxnU | PartMode::P2NxnD) && part_idx == 1 { None } else { get(self, xi + wi - 1, yi - 1) };
        if let Some(c) = b1.filter(|c| !eq(&a1, c)) {
            if count == merge_idx {
                return Self::strip(c);
            }
            list[count] = c;
            count += 1;
        }
        if let Some(c) = get(self, xi + wi, yi - 1).filter(|c| !eq(&b1, c)) {
            if count == merge_idx {
                return Self::strip(c);
            }
            list[count] = c;
            count += 1;
        }
        if let Some(c) = get(self, xi - 1, yi + hi).filter(|c| !eq(&a1, c)) {
            if count == merge_idx {
                return Self::strip(c);
            }
            list[count] = c;
            count += 1;
        }
        if count < 4 {
            if let Some(c) = get(self, xi - 1, yi - 1).filter(|c| !eq(&a1, c) && !eq(&b1, c)) {
                if count == merge_idx {
                    return Self::strip(c);
                }
                list[count] = c;
                count += 1;
            }
        }
        // temporal candidate
        if self.hdr.temporal_mvp {
            let mut c = MvField { ref_idx: [-1, -1], ..Default::default() };
            if let Some(mv) = self.temporal_mv(x, y, w, h, 0, 0) {
                c.mv[0] = mv;
                c.ref_idx[0] = 0;
                c.pred |= 1;
            }
            if self.hdr.slice_type == SliceType::B {
                if let Some(mv) = self.temporal_mv(x, y, w, h, 0, 1) {
                    c.mv[1] = mv;
                    c.ref_idx[1] = 0;
                    c.pred |= 2;
                }
            }
            if c.pred & 3 != 0 {
                if count == merge_idx {
                    return Self::strip(c);
                }
                list[count] = c;
                count += 1;
            }
        }
        // combined bi-predictive candidates
        if self.hdr.slice_type == SliceType::B && count > 1 && count < max {
            let orig = count;
            for &(i0, i1) in COMB.iter().take(orig * (orig - 1)) {
                let (l0, l1) = (list[i0], list[i1]);
                if l0.uses(0) && l1.uses(1) {
                    let p0 = self.refs[0].get(l0.ref_idx[0] as usize).map(|r| r.poc);
                    let p1 = self.refs[1].get(l1.ref_idx[1] as usize).map(|r| r.poc);
                    if p0 != p1 || l0.mv[0] != l1.mv[1] {
                        if count == merge_idx {
                            return MvField { mv: [l0.mv[0], l1.mv[1]], ref_idx: [l0.ref_idx[0], l1.ref_idx[1]], pred: 3, ..Default::default() };
                        }
                        count += 1;
                    }
                }
            }
        }
        // zero candidates
        let nref = if self.hdr.slice_type == SliceType::P { self.hdr.num_ref_idx[0] } else { self.hdr.num_ref_idx[0].min(self.hdr.num_ref_idx[1]) };
        let zero = merge_idx - count;
        let r = if zero < nref { zero as i8 } else { 0 };
        let b = self.hdr.slice_type == SliceType::B;
        MvField { ref_idx: [r, if b { r } else { -1 }], pred: if b { 3 } else { 1 }, ..Default::default() }
    }

    /// Candidates carry their reference POCs only after `complete`; start clean.
    fn strip(mut m: MvField) -> MvField {
        m.ref_poc = [0; 2];
        m.pred &= 3;
        if m.pred & 1 == 0 {
            m.ref_idx[0] = -1;
            m.mv[0] = [0, 0];
        }
        if m.pred & 2 == 0 {
            m.ref_idx[1] = -1;
            m.mv[1] = [0, 0];
        }
        m
    }

    // ------------------------------------------------------------ temporal prediction

    fn no_backward_pred(&self) -> bool {
        self.refs.iter().all(|l| l.iter().all(|r| r.poc <= self.poc))
    }

    fn temporal_mv(&self, x: usize, y: usize, w: usize, h: usize, ref_idx: usize, list: usize) -> Option<[i16; 2]> {
        let hdr = self.hdr;
        let col_list = if hdr.slice_type == SliceType::B && !hdr.collocated_from_l0 { 1 } else { 0 };
        let col = &self.refs[col_list].get(hdr.collocated_ref_idx)?.frame;
        let (xbr, ybr) = (x + w, y + h);
        if (y >> self.sps.log2_ctb) == (ybr >> self.sps.log2_ctb) && ybr < self.sps.height && xbr < self.sps.width {
            if let Some(mv) = self.col_mv(col, (xbr >> 4) << 4, (ybr >> 4) << 4, ref_idx, list) {
                return Some(mv);
            }
        }
        let (xc, yc) = (x + w / 2, y + h / 2);
        self.col_mv(col, (xc >> 4) << 4, (yc >> 4) << 4, ref_idx, list)
    }

    fn col_mv(&self, col: &SharedFrame, x: usize, y: usize, ref_idx: usize, list: usize) -> Option<[i16; 2]> {
        // waits for the collocated picture to have decoded and filtered that far
        let m = col.mv(x, y)?;
        if m.pred & 3 == 0 {
            return None;
        }
        let l = if !m.uses(0) {
            1
        } else if !m.uses(1) {
            0
        } else if self.no_backward_pred() {
            list
        } else {
            self.hdr.collocated_from_l0 as usize
        };
        let cur = self.refs[list].get(ref_idx)?;
        if cur.long_term != m.long_term(l) {
            return None;
        }
        let col_diff = col.poc - m.ref_poc[l];
        let cur_diff = self.poc - cur.poc;
        if cur.long_term || col_diff == cur_diff || col_diff == 0 {
            Some(m.mv[l])
        } else {
            Some(scale_mv(m.mv[l], col_diff, cur_diff))
        }
    }

    // ------------------------------------------------------------ AMVP

    #[allow(clippy::too_many_arguments)]
    fn amvp(&self, x: usize, y: usize, w: usize, h: usize, xcb: usize, ycb: usize, ncbs: usize, part_idx: usize, l: usize, ref_idx: usize, mvp_flag: usize) -> [i16; 2] {
        let (xi, yi, wi, hi) = (x as i32, y as i32, w as i32, h as i32);
        let cur = &self.refs[l][ref_idx];
        let (cur_poc, cur_lt) = (cur.poc, cur.long_term);
        let nb = |xn: i32, yn: i32| -> Option<MvField> {
            if self.pb_avail(xcb, ycb, ncbs, x, y, w, h, part_idx, xn, yn) {
                Some(self.mv_at(xn as usize, yn as usize))
            } else {
                None
            }
        };
        let a = [nb(xi - 1, yi + hi), nb(xi - 1, yi + hi - 1)];
        let b = [nb(xi + wi, yi - 1), nb(xi + wi - 1, yi - 1), nb(xi - 1, yi - 1)];
        let is_scaled = a[0].is_some() || a[1].is_some();
        // a candidate pointing at the very same picture, from list l first and then the other list
        let direct = |m: &MvField| -> Option<[i16; 2]> {
            [l, 1 - l].into_iter().find(|&ll| m.uses(ll) && m.ref_poc[ll] == cur_poc).map(|ll| m.mv[ll])
        };
        // a candidate with the same long-term status, scaled by the POC distances when both are short-term
        let scaled = |m: &MvField| -> Option<[i16; 2]> {
            for ll in [l, 1 - l] {
                if m.uses(ll) && m.long_term(ll) == cur_lt {
                    let mv = m.mv[ll];
                    if !cur_lt {
                        return Some(scale_mv(mv, self.poc - m.ref_poc[ll], self.poc - cur_poc));
                    }
                    return Some(mv);
                }
            }
            None
        };
        let mut mva = a.iter().flatten().find_map(direct);
        if mva.is_none() {
            mva = a.iter().flatten().find_map(scaled);
        }
        let mut mvb = b.iter().flatten().find_map(direct);
        if !is_scaled {
            if mvb.is_some() {
                mva = mvb;
            }
            mvb = b.iter().flatten().find_map(scaled);
        }
        let mut pending = mvp_flag;
        for candidate in [mva, mvb.filter(|v| mva != Some(*v))].into_iter().flatten() {
            if pending == 0 {
                return candidate;
            }
            pending -= 1;
        }
        if pending == 0 && self.hdr.temporal_mvp {
            if let Some(v) = self.temporal_mv(x, y, w, h, ref_idx, l) {
                return v;
            }
        }
        [0, 0]
    }

    // ------------------------------------------------------------ motion compensation

    fn motion_compensate(&mut self, x: usize, y: usize, w: usize, h: usize, m: &MvField) -> Result<()> {
        let sps = self.sps;
        let mut refs = [None; 2];
        for (l, frame) in refs.iter_mut().enumerate() {
            if m.uses(l) {
                let r = self.refs[l].get(m.ref_idx[l] as usize).ok_or_else(|| bad("reference picture index is out of range"))?;
                *frame = Some(&*r.frame);
            }
        }
        let ncomp = if sps.chroma_format_idc == 0 { 1 } else { 3 };
        let weighted = match self.hdr.slice_type {
            SliceType::P => self.pps.weighted_pred,
            _ => self.pps.weighted_bipred,
        };
        let bi = m.uses(0) && m.uses(1);
        let l0 = usize::from(!m.uses(0));
        let wt = if weighted { self.hdr.pwt.as_ref() } else { None };
        let r0 = refs[l0].expect("active list reference checked above");
        // Luma (c = 0)
        {
            let bd = self.bd_y;
            let cw = self.pic.frame.width;
            let denom = wt.map_or(0, |t| t.luma_log2_denom);
            let unweighted = wt.is_none_or(|t| {
                (0..2).all(|l| {
                    !m.uses(l) || t.l[l].get(m.ref_idx[l] as usize).is_some_and(|p| p.weight[0] == 1 << denom && p.offset[0] == 0)
                })
            });
            let mut done = false;
            if unweighted {
                if let Some((a, sa)) = integer_reference(r0, 0, (x, y), (w, h), (0, 0), bd, sps.chroma_format_idc, m.mv[l0]) {
                    if !bi {
                        let (plane, stride, row0) = plane_mut_target(&mut self.follow, self.pic, 0);
                        copy_block(&mut plane[(y - row0) * stride + x..], stride, a, sa, w, h);
                        done = true;
                    } else if let Some((b, sb)) = integer_reference(refs[1].expect("bi-pred list 1"), 0, (x, y), (w, h), (0, 0), bd, sps.chroma_format_idc, m.mv[1]) {
                        let (plane, stride, row0) = plane_mut_target(&mut self.follow, self.pic, 0);
                        avg_block(&mut plane[(y - row0) * stride + x..], stride, a, sa, b, sb, (w, h));
                        done = true;
                    }
                }
            }
            if !done {
                let McScratch { pred, pad, tmp } = &mut self.mc;
                for (l, reference) in refs.into_iter().enumerate() {
                    let Some(f) = reference else { continue };
                    let out = &mut pred[l][..w * h];
                    let rows = required_reference_rows(y, h, f.height, m.mv[l][1], 0, 4);
                    let plane = f.plane(0, rows);
                    luma_mc_with(plane, f.width, f.height, x as i32, y as i32, m.mv[l], w, h, bd, out, pad, tmp);
                }
                let log2wd = denom as i32 + 14 - bd as i32;
                let params = |l: usize| -> (i32, i32) {
                    let wp = wt.unwrap().l[l].get(m.ref_idx[l] as usize).copied().unwrap_or_default();
                    (wp.weight[0], wp.offset[0] << (bd - 8))
                };
                let fin = Finish { bw: w, bh: h, stride: cw, maxv: (1i32 << bd) - 1, bd, bi, wt: !unweighted, log2wd, p: [params_or_zero(!unweighted, &params, l0), params_or_zero(!unweighted && bi, &params, 1)], l0 };
                let (plane, stride, row0) = plane_mut_target(&mut self.follow, self.pic, 0);
                finish(&mut plane[(y - row0) * stride + x..], &fin, &pred[0][..w * h], &pred[1][..w * h]);
            }
        }
        // Chroma (c = 1, 2): share reference waits and integer coordinate checks between Cb and Cr.
        if ncomp > 1 {
            let (sx, sy) = sps.chroma_shift();
            let (bx, by, bw, bh) = (x >> sx, y >> sy, w >> sx, h >> sy);
            let bd = self.bd_c;
            let cw = self.pic.frame.cwidth;
            let denom = wt.map_or(0, |t| t.chroma_log2_denom);
            let both_unweighted = wt.is_none_or(|t| {
                (1..3).all(|c| {
                    (0..2).all(|l| {
                        !m.uses(l) || t.l[l].get(m.ref_idx[l] as usize).is_some_and(|p| p.weight[c] == 1 << denom && p.offset[c] == 0)
                    })
                })
            });
            if both_unweighted {
                if let Some((off0, sa, wait0)) = integer_chroma_coords(r0, (bx, by), (bw, bh), (sx, sy), bd, sps.chroma_format_idc, m.mv[l0]) {
                    if !bi {
                        let (cb_src, cr_src) = r0.chroma_planes(wait0);
                        let (p1, s1, r1) = plane_mut_target(&mut self.follow, self.pic, 1);
                        copy_block(&mut p1[(by - r1) * s1 + bx..], s1, &cb_src[off0..], sa, bw, bh);
                        let (p2, s2, r2) = plane_mut_target(&mut self.follow, self.pic, 2);
                        copy_block(&mut p2[(by - r2) * s2 + bx..], s2, &cr_src[off0..], sa, bw, bh);
                        return Ok(());
                    } else if let Some((off1, sb, wait1)) = integer_chroma_coords(refs[1].expect("bi-pred list 1"), (bx, by), (bw, bh), (sx, sy), bd, sps.chroma_format_idc, m.mv[1]) {
                        let (cb0, cr0) = r0.chroma_planes(wait0);
                        let (cb1, cr1) = refs[1].expect("bi-pred list 1").chroma_planes(wait1);
                        let (p1, s1, r1) = plane_mut_target(&mut self.follow, self.pic, 1);
                        avg_block(&mut p1[(by - r1) * s1 + bx..], s1, &cb0[off0..], sa, &cb1[off1..], sb, (bw, bh));
                        let (p2, s2, r2) = plane_mut_target(&mut self.follow, self.pic, 2);
                        avg_block(&mut p2[(by - r2) * s2 + bx..], s2, &cr0[off0..], sa, &cr1[off1..], sb, (bw, bh));
                        return Ok(());
                    }
                }
            }
            let mut ref_chroma: [Option<(&[u16], &[u16], usize, usize)>; 2] = [None; 2];
            for (l, reference) in refs.into_iter().enumerate() {
                let Some(f) = reference else { continue };
                let rows = required_reference_rows(by, bh, f.cheight, m.mv[l][1], sy, 2);
                let (cb, cr) = f.chroma_planes(rows << sy);
                ref_chroma[l] = Some((cb, cr, f.cwidth, f.cheight));
            }
            let log2wd = denom as i32 + 14 - bd as i32;
            for c in 1..3 {
                let McScratch { pred, pad, tmp } = &mut self.mc;
                for (l, rc) in ref_chroma.into_iter().enumerate() {
                    let Some((cb, cr, pw, ph)) = rc else { continue };
                    let plane = if c == 1 { cb } else { cr };
                    let out = &mut pred[l][..bw * bh];
                    chroma_mc_with(plane, pw, ph, bx as i32, by as i32, m.mv[l], (sx, sy), bw, bh, bd, out, pad, tmp);
                }
                let params = |l: usize| -> (i32, i32) {
                    let wp = wt.unwrap().l[l].get(m.ref_idx[l] as usize).copied().unwrap_or_default();
                    (wp.weight[c], wp.offset[c] << (bd - 8))
                };
                let unweighted_c = both_unweighted
                    || wt.is_none_or(|t| {
                        (0..2).all(|l| {
                            !m.uses(l) || t.l[l].get(m.ref_idx[l] as usize).is_some_and(|p| p.weight[c] == 1 << denom && p.offset[c] == 0)
                        })
                    });
                let fin = Finish { bw, bh, stride: cw, maxv: (1i32 << bd) - 1, bd, bi, wt: !unweighted_c, log2wd, p: [params_or_zero(!unweighted_c, &params, l0), params_or_zero(!unweighted_c && bi, &params, 1)], l0 };
                let (plane, stride, row0) = plane_mut_target(&mut self.follow, self.pic, c);
                finish(&mut plane[(by - row0) * stride + bx..], &fin, &pred[0][..bw * bh], &pred[1][..bw * bh]);
            }
        }
        Ok(())
    }
}

/// Ready rows needed by interpolation, including the bottom taps only for a fractional
/// vertical displacement. Edge extension above the picture still reads its first row.
fn required_reference_rows(y: usize, height: usize, plane_height: usize, mv_y: i16, subsampling: usize, below: i32) -> usize {
    let shift = 2 + subsampling;
    let integer_y = y as i32 + i32::from(mv_y >> shift);
    let fractional = mv_y & ((1 << shift) - 1) != 0;
    let end = integer_y + height as i32 + i32::from(fractional) * below;
    (end.max(1) as usize).min(plane_height)
}

/// Copies a `bw` x `bh` block from `src` (row stride `src_stride`) into `dst` (row stride
/// `dst_stride`) without per-row `memcpy` calls for HEVC prediction block widths.
fn copy_block(dst: &mut [u16], dst_stride: usize, src: &[u16], src_stride: usize, bw: usize, bh: usize) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected just above.
        return unsafe { x86::copy_block(dst, dst_stride, src, src_stride, bw, bh) };
    }
    copy_block_scalar(dst, dst_stride, src, src_stride, bw, bh);
}

fn copy_block_scalar(dst: &mut [u16], dst_stride: usize, src: &[u16], src_stride: usize, bw: usize, bh: usize) {
    #[inline(always)]
    fn rows_fixed<const N: usize>(dst: &mut [u16], ds: usize, src: &[u16], ss: usize, bh: usize) {
        for row in 0..bh {
            let d: &mut [u16; N] = (&mut dst[row * ds..row * ds + N]).try_into().expect("rows of equal length");
            *d = *<&[u16; N]>::try_from(&src[row * ss..row * ss + N]).expect("rows of equal length");
        }
    }
    #[inline(always)]
    fn fixed<const N: usize>(dst: &mut [u16], src: &[u16], at: usize) {
        let d: &mut [u16; N] = (&mut dst[at..at + N]).try_into().expect("rows of equal length");
        *d = *<&[u16; N]>::try_from(&src[at..at + N]).expect("rows of equal length");
    }
    if bh == 0 || bw == 0 {
        return;
    }
    match bw {
        2 => rows_fixed::<2>(dst, dst_stride, src, src_stride, bh),
        4 => rows_fixed::<4>(dst, dst_stride, src, src_stride, bh),
        6 => rows_fixed::<6>(dst, dst_stride, src, src_stride, bh),
        8 => rows_fixed::<8>(dst, dst_stride, src, src_stride, bh),
        12 => rows_fixed::<12>(dst, dst_stride, src, src_stride, bh),
        16 => rows_fixed::<16>(dst, dst_stride, src, src_stride, bh),
        24 => rows_fixed::<24>(dst, dst_stride, src, src_stride, bh),
        32 => rows_fixed::<32>(dst, dst_stride, src, src_stride, bh),
        48 => {
            for row in 0..bh {
                let (d, s) = (&mut dst[row * dst_stride..][..48], &src[row * src_stride..][..48]);
                fixed::<32>(d, s, 0);
                fixed::<16>(d, s, 32);
            }
        }
        64 => {
            // Split 128-byte rows into two 64-byte copies so LLVM does not fold them into memcpy.
            for row in 0..bh {
                let (d, s) = (&mut dst[row * dst_stride..][..64], &src[row * src_stride..][..64]);
                fixed::<32>(d, s, 0);
                fixed::<32>(d, s, 32);
            }
        }
        _ => {
            for row in 0..bh {
                dst[row * dst_stride..][..bw].copy_from_slice(&src[row * src_stride..][..bw]);
            }
        }
    }
}

/// Averages two `bw` x `bh` integer-position prediction blocks with HEVC's rounding
/// `((a + b + 1) >> 1)` into `dst`.
fn avg_block(dst: &mut [u16], dst_stride: usize, a: &[u16], a_stride: usize, b: &[u16], b_stride: usize, (bw, bh): (usize, usize)) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected just above.
        return unsafe { x86::avg_block(dst, dst_stride, a, a_stride, b, b_stride, (bw, bh)) };
    }
    avg_block_scalar(dst, dst_stride, a, a_stride, b, b_stride, (bw, bh));
}

fn avg_block_scalar(dst: &mut [u16], dst_stride: usize, a: &[u16], a_stride: usize, b: &[u16], b_stride: usize, (bw, bh): (usize, usize)) {
    for row in 0..bh {
        let d = &mut dst[row * dst_stride..][..bw];
        let a = &a[row * a_stride..][..bw];
        let b = &b[row * b_stride..][..bw];
        for ((d, &a), &b) in d.iter_mut().zip(a).zip(b) {
            *d = ((u32::from(a) + u32::from(b) + 1) >> 1) as u16;
        }
    }
}

/// An in-bounds integer prediction has no interpolation or intermediate rounding.
#[inline(always)]
fn integer_reference(r: &SharedFrame, c: usize, (x, y): (usize, usize), (w, h): (usize, usize), (sx, sy): (usize, usize), bd: u32, chroma_format: u32, mv: [i16; 2]) -> Option<(&[u16], usize)> {
    let (stride, height) = if c == 0 {
        (r.width, r.height)
    } else {
        if r.chroma_format != chroma_format {
            return None;
        }
        (r.cwidth, r.cheight)
    };
    if r.bit_depth != bd || mv[0] & ((1 << (2 + sx)) - 1) != 0 || mv[1] & ((1 << (2 + sy)) - 1) != 0 {
        return None;
    }
    let x = x.checked_add_signed((mv[0] >> (2 + sx)) as isize)?;
    let y = y.checked_add_signed((mv[1] >> (2 + sy)) as isize)?;
    if x + w > stride || y + h > height {
        return None;
    }
    Some((&r.plane(c, (y + h) << sy)[y * stride + x..], stride))
}

/// Offset, stride and required luma rows for an in-bounds integer chroma prediction shared by Cb and Cr.
#[inline(always)]
fn integer_chroma_coords(r: &SharedFrame, (x, y): (usize, usize), (w, h): (usize, usize), (sx, sy): (usize, usize), bd: u32, chroma_format: u32, mv: [i16; 2]) -> Option<(usize, usize, usize)> {
    if r.chroma_format != chroma_format || r.bit_depth != bd || mv[0] & ((1 << (2 + sx)) - 1) != 0 || mv[1] & ((1 << (2 + sy)) - 1) != 0 {
        return None;
    }
    let x = x.checked_add_signed((mv[0] >> (2 + sx)) as isize)?;
    let y = y.checked_add_signed((mv[1] >> (2 + sy)) as isize)?;
    if x + w > r.cwidth || y + h > r.cheight {
        return None;
    }
    Some((y * r.cwidth + x, r.cwidth, (y + h) << sy))
}

fn params_or_zero(on: bool, params: &impl Fn(usize) -> (i32, i32), l: usize) -> (i32, i32) {
    if on {
        params(l)
    } else {
        (0, 0)
    }
}

/// Scratch space for motion compensation, kept from block to block and reused across pictures.
#[derive(Default)]
pub(super) struct McScratch {
    pred: [Vec<i16>; 2],
    pad: Vec<u16>,
    tmp: Vec<i16>,
}

impl McScratch {
    pub(super) fn new() -> Self {
        McScratch { pred: [vec![0; 64 * 64], vec![0; 64 * 64]], pad: vec![0; 71 * 71], tmp: vec![0; 71 * 64] }
    }

    pub(super) fn ensure(&mut self) {
        if self.pred[0].len() < 64 * 64 {
            self.pred[0].resize(64 * 64, 0);
        }
        if self.pred[1].len() < 64 * 64 {
            self.pred[1].resize(64 * 64, 0);
        }
        if self.pad.len() < 71 * 71 {
            self.pad.resize(71 * 71, 0);
        }
        if self.tmp.len() < 71 * 64 {
            self.tmp.resize(71 * 64, 0);
        }
    }
}

/// What turns the interpolated samples of a block into picture samples.
struct Finish {
    bw: usize,
    bh: usize,
    /// Distance between rows of the picture plane.
    stride: usize,
    maxv: i32,
    bd: u32,
    bi: bool,
    /// Explicit weighted prediction: `p` holds (weight, offset) of the list used (or of both for bi).
    wt: bool,
    log2wd: i32,
    p: [(i32, i32); 2],
    /// The list a single-list prediction comes from.
    l0: usize,
}

/// Writes the prediction of a block into the picture at `dst` (the block's top left sample), from the 14-bit
/// samples of list 0 (`p0`) and list 1 (`p1`), with default or explicit weighting (8.5.3.3.4).
fn finish(dst: &mut [u16], f: &Finish, p0: &[i16], p1: &[i16]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 was detected just above.
        return unsafe { finish_avx2(dst, f, p0, p1) };
    }
    finish_impl(dst, f, p0, p1)
}

/// Explicit AVX2 `finish` with `bi`/`wt` hoisted outside the row loop.
///
/// SAFETY: callers check that AVX2 is available.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn finish_avx2(dst: &mut [u16], f: &Finish, p0: &[i16], p1: &[i16]) {
    use std::arch::x86_64::*;

    let (bw, bh, stride, maxv) = (f.bw, f.bh, f.stride, f.maxv);
    if !f.wt {
        if !f.bi {
            // Unweighted uni-prediction: `((a + rnd) >> shift1).clamp(0, maxv)` in 16-wide `i16`.
            let src = if f.l0 == 0 { p0 } else { p1 };
            let shift1 = 14 - f.bd as i32;
            let rnd = 1i16 << (shift1 - 1);
            let vrnd256 = _mm256_set1_epi16(rnd);
            let zero256 = _mm256_setzero_si256();
            let vmax256 = _mm256_set1_epi16(maxv as i16);
            let vsh = _mm_cvtsi32_si128(shift1);
            let dp = dst.as_mut_ptr();
            let sp = src.as_ptr();
            for yy in 0..bh {
                let dr = dp.add(yy * stride);
                let sr = sp.add(yy * bw);
                let mut x = 0usize;
                while x + 16 <= bw {
                    let v = _mm256_loadu_si256(sr.add(x).cast());
                    let r = _mm256_sra_epi16(_mm256_add_epi16(v, vrnd256), vsh);
                    _mm256_storeu_si256(dr.add(x).cast(), _mm256_min_epi16(_mm256_max_epi16(r, zero256), vmax256));
                    x += 16;
                }
                if x + 8 <= bw {
                    let v = _mm_loadu_si128(sr.add(x).cast());
                    let r = _mm_sra_epi16(_mm_add_epi16(v, _mm256_castsi256_si128(vrnd256)), vsh);
                    _mm_storeu_si128(dr.add(x).cast(), _mm_min_epi16(_mm_max_epi16(r, _mm256_castsi256_si128(zero256)), _mm256_castsi256_si128(vmax256)));
                    x += 8;
                }
                if x + 4 <= bw {
                    let v = _mm_loadl_epi64(sr.add(x).cast());
                    let r = _mm_sra_epi16(_mm_add_epi16(v, _mm256_castsi256_si128(vrnd256)), vsh);
                    _mm_storel_epi64(dr.add(x).cast(), _mm_min_epi16(_mm_max_epi16(r, _mm256_castsi256_si128(zero256)), _mm256_castsi256_si128(vmax256)));
                    x += 4;
                }
                while x < bw {
                    *dr.add(x) = ((*sr.add(x) as i32 + rnd as i32) >> shift1).clamp(0, maxv) as u16;
                    x += 1;
                }
            }
            return;
        } else {
            // Unweighted bi-prediction: `((a as i32 + b as i32 + rnd) >> sh).clamp(0, maxv)`.
            let sh = 15 - f.bd as i32;
            let rnd = 1i32 << (14 - f.bd as i32);
            let vrnd = _mm256_set1_epi32(rnd);
            let zero = _mm256_setzero_si256();
            let vmax = _mm256_set1_epi32(maxv);
            let vsh = _mm_cvtsi32_si128(sh);
            let dp = dst.as_mut_ptr();
            let ap = p0.as_ptr();
            let bp = p1.as_ptr();
            for yy in 0..bh {
                let dr = dp.add(yy * stride);
                let ar = ap.add(yy * bw);
                let br = bp.add(yy * bw);
                let mut x = 0usize;
                while x + 16 <= bw {
                    let a0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(ar.add(x).cast()));
                    let b0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(br.add(x).cast()));
                    let s0 = _mm256_sra_epi32(_mm256_add_epi32(_mm256_add_epi32(a0, b0), vrnd), vsh);
                    let c0 = _mm256_min_epi32(_mm256_max_epi32(s0, zero), vmax);
                    let a1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(ar.add(x + 8).cast()));
                    let b1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(br.add(x + 8).cast()));
                    let s1 = _mm256_sra_epi32(_mm256_add_epi32(_mm256_add_epi32(a1, b1), vrnd), vsh);
                    let c1 = _mm256_min_epi32(_mm256_max_epi32(s1, zero), vmax);
                    let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(c0, c1));
                    _mm256_storeu_si256(dr.add(x).cast(), packed);
                    x += 16;
                }
                if x + 8 <= bw {
                    let a0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(ar.add(x).cast()));
                    let b0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(br.add(x).cast()));
                    let s0 = _mm256_sra_epi32(_mm256_add_epi32(_mm256_add_epi32(a0, b0), vrnd), vsh);
                    let c0 = _mm256_min_epi32(_mm256_max_epi32(s0, zero), vmax);
                    let packed = _mm_packus_epi32(_mm256_castsi256_si128(c0), _mm256_extracti128_si256::<1>(c0));
                    _mm_storeu_si128(dr.add(x).cast(), packed);
                    x += 8;
                }
                if x + 4 <= bw {
                    let a0 = _mm_cvtepi16_epi32(_mm_loadl_epi64(ar.add(x).cast()));
                    let b0 = _mm_cvtepi16_epi32(_mm_loadl_epi64(br.add(x).cast()));
                    let s0 = _mm_sra_epi32(_mm_add_epi32(_mm_add_epi32(a0, b0), _mm256_castsi256_si128(vrnd)), vsh);
                    let c0 = _mm_min_epi32(_mm_max_epi32(s0, _mm256_castsi256_si128(zero)), _mm256_castsi256_si128(vmax));
                    _mm_storel_epi64(dr.add(x).cast(), _mm_packus_epi32(c0, c0));
                    x += 4;
                }
                while x < bw {
                    *dr.add(x) = ((*ar.add(x) as i32 + *br.add(x) as i32 + rnd) >> sh).clamp(0, maxv) as u16;
                    x += 1;
                }
            }
            return;
        }
    } else if !f.bi && f.log2wd >= 1 {
        // Weighted uni-prediction: `(((a * w0 + rnd) >> sh) + o0).clamp(0, maxv)`.
        let src = if f.l0 == 0 { p0 } else { p1 };
        let (w0, o0) = f.p[0];
        let (rnd, sh) = (1i32 << (f.log2wd - 1), f.log2wd);
        let vw0 = _mm256_set1_epi32(w0);
        let vo0 = _mm256_set1_epi32(o0);
        let vrnd = _mm256_set1_epi32(rnd);
        let zero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(maxv);
        let vsh = _mm_cvtsi32_si128(sh);
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        for yy in 0..bh {
            let dr = dp.add(yy * stride);
            let sr = sp.add(yy * bw);
            let mut x = 0usize;
            while x + 8 <= bw {
                let a = _mm256_cvtepi16_epi32(_mm_loadu_si128(sr.add(x).cast()));
                let r = _mm256_add_epi32(_mm256_sra_epi32(_mm256_add_epi32(_mm256_mullo_epi32(a, vw0), vrnd), vsh), vo0);
                let c = _mm256_min_epi32(_mm256_max_epi32(r, zero), vmax);
                let packed = _mm_packus_epi32(_mm256_castsi256_si128(c), _mm256_extracti128_si256::<1>(c));
                _mm_storeu_si128(dr.add(x).cast(), packed);
                x += 8;
            }
            if x + 4 <= bw {
                let a = _mm_cvtepi16_epi32(_mm_loadl_epi64(sr.add(x).cast()));
                let r = _mm_add_epi32(_mm_sra_epi32(_mm_add_epi32(_mm_mullo_epi32(a, _mm256_castsi256_si128(vw0)), _mm256_castsi256_si128(vrnd)), vsh), _mm256_castsi256_si128(vo0));
                let c = _mm_min_epi32(_mm_max_epi32(r, _mm256_castsi256_si128(zero)), _mm256_castsi256_si128(vmax));
                _mm_storel_epi64(dr.add(x).cast(), _mm_packus_epi32(c, c));
                x += 4;
            }
            while x < bw {
                *dr.add(x) = (((*sr.add(x) as i32 * w0 + rnd) >> sh) + o0).clamp(0, maxv) as u16;
                x += 1;
            }
        }
        return;
    }
    finish_impl(dst, f, p0, p1)
}

#[inline(always)]
fn finish_impl(dst: &mut [u16], f: &Finish, p0: &[i16], p1: &[i16]) {
    let (bw, maxv) = (f.bw, f.maxv);
    let shift1 = 14 - f.bd as i32;
    if f.bi {
        if f.wt {
            let ((w0, o0), (w1, o1)) = (f.p[0], f.p[1]);
            let (rnd, sh) = ((o0 + o1 + 1) << f.log2wd, f.log2wd + 1);
            for yy in 0..f.bh {
                let d = &mut dst[yy * f.stride..yy * f.stride + bw];
                let a = &p0[yy * bw..yy * bw + bw];
                let b = &p1[yy * bw..yy * bw + bw];
                for ((d, &a), &b) in d.iter_mut().zip(a).zip(b) {
                    *d = ((a as i32 * w0 + b as i32 * w1 + rnd) >> sh).clamp(0, maxv) as u16;
                }
            }
        } else {
            let (rnd, sh) = (1 << (14 - f.bd as i32), 15 - f.bd as i32);
            for yy in 0..f.bh {
                let d = &mut dst[yy * f.stride..yy * f.stride + bw];
                let a = &p0[yy * bw..yy * bw + bw];
                let b = &p1[yy * bw..yy * bw + bw];
                for ((d, &a), &b) in d.iter_mut().zip(a).zip(b) {
                    *d = ((a as i32 + b as i32 + rnd) >> sh).clamp(0, maxv) as u16;
                }
            }
        }
    } else {
        let src = if f.l0 == 0 { p0 } else { p1 };
        if f.wt {
            let (w0, o0) = f.p[0];
            if f.log2wd >= 1 {
                let (rnd, sh) = (1 << (f.log2wd - 1), f.log2wd);
                for yy in 0..f.bh {
                    let d = &mut dst[yy * f.stride..yy * f.stride + bw];
                    let one = &src[yy * bw..yy * bw + bw];
                    for (d, &a) in d.iter_mut().zip(one) {
                        *d = (((a as i32 * w0 + rnd) >> sh) + o0).clamp(0, maxv) as u16;
                    }
                }
            } else {
                for yy in 0..f.bh {
                    let d = &mut dst[yy * f.stride..yy * f.stride + bw];
                    let one = &src[yy * bw..yy * bw + bw];
                    for (d, &a) in d.iter_mut().zip(one) {
                        *d = (a as i32 * w0 + o0).clamp(0, maxv) as u16;
                    }
                }
            }
        } else {
            let rnd = 1 << (shift1 - 1);
            for yy in 0..f.bh {
                let d = &mut dst[yy * f.stride..yy * f.stride + bw];
                let one = &src[yy * bw..yy * bw + bw];
                for (d, &a) in d.iter_mut().zip(one) {
                    *d = ((a as i32 + rnd) >> shift1).clamp(0, maxv) as u16;
                }
            }
        }
    }
}

/// Horizontal filter of `rows` rows of `s` (rows `ss` apart) into `out` (rows `bw` apart), from column `xs` on:
/// output sample x is the sum of `c[k] * s[x + k]`, shifted right by `shift`.
#[inline(always)]
fn filter_h<const T: usize>(s: &[u16], ss: usize, c: &[i8; T], bw: usize, rows: usize, shift: i32, out: &mut [i16], xs: usize) {
    if bw - xs <= 4 {
        for y in 0..rows {
            let row = &s[y * ss..y * ss + bw + T - 1];
            let o = &mut out[y * bw..y * bw + bw];
            for x in xs..bw {
                let mut sum = 0i32;
                for k in 0..T {
                    sum += c[k] as i32 * row[x + k] as i32;
                }
                o[x] = (sum >> shift) as i16;
            }
        }
        return;
    }
    for y in 0..rows {
        let row = &s[y * ss..y * ss + bw + T - 1];
        let mut acc = [0i32; 64];
        let acc = &mut acc[..bw - xs];
        for k in 0..T {
            let ck = c[k] as i32;
            for (a, &v) in acc.iter_mut().zip(&row[k + xs..k + bw]) {
                *a += ck * v as i32;
            }
        }
        for (o, &a) in out[y * bw + xs..y * bw + bw].iter_mut().zip(acc.iter()) {
            *o = (a >> shift) as i16;
        }
    }
}

/// Vertical filter from column `xs` on: output (x, y) is the sum of `c[k] * s[(y + k) * ss + x]`, shifted
/// right by `shift`.
#[inline(always)]
fn filter_v<const T: usize, S: Copy + Into<i32>>(s: &[S], ss: usize, c: &[i8; T], bw: usize, bh: usize, shift: i32, out: &mut [i16], xs: usize) {
    if bw - xs <= 4 {
        for y in 0..bh {
            let o = &mut out[y * bw..y * bw + bw];
            for x in xs..bw {
                let mut sum = 0i32;
                for k in 0..T {
                    sum += c[k] as i32 * s[(y + k) * ss + x].into();
                }
                o[x] = (sum >> shift) as i16;
            }
        }
        return;
    }
    for y in 0..bh {
        let mut acc = [0i32; 64];
        let acc = &mut acc[..bw - xs];
        for k in 0..T {
            let ck = c[k] as i32;
            for (a, &v) in acc.iter_mut().zip(&s[(y + k) * ss + xs..(y + k) * ss + bw]) {
                *a += ck * v.into();
            }
        }
        for (o, &a) in out[y * bw + xs..y * bw + bw].iter_mut().zip(acc.iter()) {
            *o = (a >> shift) as i16;
        }
    }
}

/// The horizontal filter, by AVX2 where `SIMD` says the caller runs with it.
#[inline(always)]
fn h_pass<const T: usize, const SIMD: bool>(s: &[u16], ss: usize, c: &[i8; T], bw: usize, rows: usize, shift: i32, out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SIMD is only set by the AVX2 entry points, which run after detecting AVX2
    let xs = if SIMD { unsafe { x86::filter_h::<T>(s, ss, c, bw, rows, shift, out) } } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let xs = 0;
    if xs < bw {
        filter_h::<T>(s, ss, c, bw, rows, shift, out, xs);
    }
}

/// The vertical filter, by AVX2 where `SIMD` says the caller runs with it.
#[inline(always)]
fn v_pass<const T: usize, const SIMD: bool, S: Copy + Into<i32>>(s: &[S], ss: usize, c: &[i8; T], bw: usize, bh: usize, shift: i32, out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SIMD is only set by the AVX2 entry points, which run after detecting AVX2
    let xs = if SIMD { unsafe { x86::filter_v::<T, S>(s, ss, c, bw, bh, shift, out) } } else { 0 };
    #[cfg(not(target_arch = "x86_64"))]
    let xs = 0;
    if xs < bw {
        filter_v::<T, S>(s, ss, c, bw, bh, shift, out, xs);
    }
}

/// Separable interpolation shared by luma (8 taps) and chroma (4 taps): 14-bit intermediate samples for
/// a `bw` x `bh` block whose integer position is (`ix`, `iy`). A reference block that reaches past the
/// picture edge is first copied, with its filter margins, into `pad` (clamping at the edges).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn interpolate_impl<const T: usize, const SIMD: bool>(src: &[u16], pw: usize, ph: usize, ix: i32, iy: i32, cx: Option<&[i8; T]>, cy: Option<&[i8; T]>, bw: usize, bh: usize, bd: u32, out: &mut [i16], pad: &mut [u16], tmp: &mut [i16]) {
    let before = (T / 2 - 1) as i32;
    let (pwid, phgt) = (bw + cx.is_some() as usize * (T - 1), bh + cy.is_some() as usize * (T - 1));
    let (x0, y0) = (ix - cx.is_some() as i32 * before, iy - cy.is_some() as i32 * before);
    let inside = x0 >= 0 && y0 >= 0 && x0 as usize + pwid <= pw && y0 as usize + phgt <= ph;
    let (s, ss): (&[u16], usize) = if inside {
        (&src[y0 as usize * pw + x0 as usize..], pw)
    } else {
        let start = x0.clamp(0, pw as i32) as usize;
        let end = (x0 + pwid as i32).clamp(0, pw as i32) as usize;
        let left = (-x0).clamp(0, pwid as i32) as usize;
        for (r, padded) in pad[..pwid * phgt].chunks_exact_mut(pwid).enumerate() {
            let sy = (y0 + r as i32).clamp(0, ph as i32 - 1) as usize;
            let row = &src[sy * pw..sy * pw + pw];
            let (prefix, rest) = padded.split_at_mut(left);
            let (valid, suffix) = rest.split_at_mut(end - start);
            prefix.fill(row[0]);
            valid.copy_from_slice(&row[start..end]);
            suffix.fill(row[pw - 1]);
        }
        (&pad[..pwid * phgt], pwid)
    };
    let shift1 = (bd as i32 - 8).min(4);
    let shift3 = 14 - bd as i32;
    match (cx, cy) {
        (None, None) => {
            for y in 0..bh {
                let row = &s[y * ss..y * ss + bw];
                for (o, &v) in out[y * bw..y * bw + bw].iter_mut().zip(row) {
                    *o = ((v as i32) << shift3) as i16;
                }
            }
        }
        (Some(cx), None) => h_pass::<T, SIMD>(s, ss, cx, bw, bh, shift1, out),
        (None, Some(cy)) => v_pass::<T, SIMD, u16>(s, ss, cy, bw, bh, shift1, out),
        (Some(cx), Some(cy)) => {
            h_pass::<T, SIMD>(s, ss, cx, bw, phgt, shift1, tmp);
            v_pass::<T, SIMD, i16>(tmp, bw, cy, bw, bh, 6, out);
        }
    }
}

macro_rules! interpolate_fn {
    ($name:ident, $avx2:ident, $t:literal) => {
        /// `interpolate_impl` for this tap count, compiled for AVX2 when the processor has it.
        #[allow(clippy::too_many_arguments)]
        fn $name(src: &[u16], pw: usize, ph: usize, ix: i32, iy: i32, cx: Option<&[i8; $t]>, cy: Option<&[i8; $t]>, bw: usize, bh: usize, bd: u32, out: &mut [i16], pad: &mut [u16], tmp: &mut [i16]) {
            #[cfg(target_arch = "x86_64")]
            if is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 was detected just above.
                return unsafe { $avx2(src, pw, ph, ix, iy, cx, cy, bw, bh, bd, out, pad, tmp) };
            }
            interpolate_impl::<$t, false>(src, pw, ph, ix, iy, cx, cy, bw, bh, bd, out, pad, tmp)
        }

        /// SAFETY: callers check that AVX2 is available.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $avx2(src: &[u16], pw: usize, ph: usize, ix: i32, iy: i32, cx: Option<&[i8; $t]>, cy: Option<&[i8; $t]>, bw: usize, bh: usize, bd: u32, out: &mut [i16], pad: &mut [u16], tmp: &mut [i16]) {
            interpolate_impl::<$t, true>(src, pw, ph, ix, iy, cx, cy, bw, bh, bd, out, pad, tmp)
        }
    };
}

interpolate_fn!(interpolate8, interpolate8_avx2, 8);
interpolate_fn!(interpolate4, interpolate4_avx2, 4);

/// Luma sample interpolation (8.5.3.3.3.1).
#[allow(clippy::too_many_arguments)]
fn luma_mc_with(src: &[u16], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], bw: usize, bh: usize, bd: u32, out: &mut [i16], pad: &mut [u16], tmp: &mut [i16]) {
    let (fx, fy) = ((mv[0] & 3) as usize, (mv[1] & 3) as usize);
    let (ix, iy) = (bx + (mv[0] >> 2) as i32, by + (mv[1] >> 2) as i32);
    interpolate8(src, pw, ph, ix, iy, if fx != 0 { Some(&QPEL_FILTERS[fx]) } else { None }, if fy != 0 { Some(&QPEL_FILTERS[fy]) } else { None }, bw, bh, bd, out, pad, tmp);
}

/// Chroma sample interpolation (8.5.3.3.3.2). The luma vector is in quarter samples, so it is in
/// eighths of a chroma sample along a subsampled axis and in quarters (taken as even eighths) along a full one.
#[allow(clippy::too_many_arguments)]
fn chroma_mc_with(src: &[u16], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], (sx, sy): (usize, usize), bw: usize, bh: usize, bd: u32, out: &mut [i16], pad: &mut [u16], tmp: &mut [i16]) {
    let split = |v: i16, s: usize| -> (i32, usize) {
        if s == 1 {
            ((v >> 3) as i32, (v & 7) as usize)
        } else {
            ((v >> 2) as i32, ((v & 3) << 1) as usize)
        }
    };
    let ((dx, fx), (dy, fy)) = (split(mv[0], sx), split(mv[1], sy));
    let (ix, iy) = (bx + dx, by + dy);
    interpolate4(src, pw, ph, ix, iy, if fx != 0 { Some(&EPEL_FILTERS[fx]) } else { None }, if fy != 0 { Some(&EPEL_FILTERS[fy]) } else { None }, bw, bh, bd, out, pad, tmp);
}

/// Luma sample interpolation for callers without scratch space (the encoder).
#[allow(clippy::too_many_arguments)]
pub(super) fn luma_mc(src: &[u16], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], bw: usize, bh: usize, bd: u32, out: &mut [i16]) {
    let mut s = McScratch::new();
    luma_mc_with(src, pw, ph, bx, by, mv, bw, bh, bd, out, &mut s.pad, &mut s.tmp);
}

/// Chroma sample interpolation for callers without scratch space (the encoder).
#[allow(clippy::too_many_arguments)]
pub(super) fn chroma_mc(src: &[u16], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], sub: (usize, usize), bw: usize, bh: usize, bd: u32, out: &mut [i16]) {
    let mut s = McScratch::new();
    chroma_mc_with(src, pw, ph, bx, by, mv, sub, bw, bh, bd, out, &mut s.pad, &mut s.tmp);
}

/// AVX2 interpolation filters. Each handles the columns in groups of eight or sixteen and returns how
/// many columns it did; the scalar filters finish the rest.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// The taps `c[2p]` and `c[2p + 1]` as the pair of 16-bit lanes that `madd` multiplies with two interleaved samples.
    #[inline(always)]
    fn pair<const T: usize>(c: &[i8; T], p: usize) -> i32 {
        (c[2 * p] as i16 as u16 as i32) | ((c[2 * p + 1] as i16 as i32) << 16)
    }

    /// `out[y * bw + x]` is the sum over k of `c[k] * s[y * ss + x + k]`, shifted right by `shift`, for
    /// `rows` rows and the first `bw & !3` columns. Samples must be below 2^15.
    ///
    /// SAFETY: AVX2 must be available; `s` must hold `bw + T - 1` samples in each of `rows` rows `ss` apart
    /// and `out` `bw` samples per row (checked by the slicing below).
    #[target_feature(enable = "avx2")]
    pub unsafe fn filter_h<const T: usize>(s: &[u16], ss: usize, c: &[i8; T], bw: usize, rows: usize, shift: i32, out: &mut [i16]) -> usize {
        let done = bw & !3;
        if done == 0 || rows == 0 {
            return done;
        }
        debug_assert!(s.len() >= (rows - 1) * ss + bw + T - 1);
        debug_assert!(out.len() >= rows * bw);
        let sh = _mm_cvtsi32_si128(shift);
        let cp: [__m256i; 4] = std::array::from_fn(|p| if p < T / 2 { _mm256_set1_epi32(pair(c, p)) } else { _mm256_setzero_si256() });
        let sp = s.as_ptr();
        let op = out.as_mut_ptr();
        for y in 0..rows {
            let row = sp.add(y * ss);
            let o = op.add(y * bw);
            let mut x = 0;
            while x + 16 <= done {
                // Direct even/odd vpmaddwd: 0 unpacks in the tap loop and 3 Port-5 shuffles total (vs 9).
                let mut even = _mm256_madd_epi16(_mm256_loadu_si256(row.add(x) as *const __m256i), cp[0]);
                let mut odd = _mm256_madd_epi16(_mm256_loadu_si256(row.add(x + 1) as *const __m256i), cp[0]);
                for p in 1..T / 2 {
                    even = _mm256_add_epi32(even, _mm256_madd_epi16(_mm256_loadu_si256(row.add(x + 2 * p) as *const __m256i), cp[p]));
                    odd = _mm256_add_epi32(odd, _mm256_madd_epi16(_mm256_loadu_si256(row.add(x + 2 * p + 1) as *const __m256i), cp[p]));
                }
                let es = _mm256_sra_epi32(even, sh);
                let os = _mm256_sra_epi32(odd, sh);
                let ep = _mm256_packs_epi32(es, es);
                let opk = _mm256_packs_epi32(os, os);
                _mm256_storeu_si256(o.add(x) as *mut __m256i, _mm256_unpacklo_epi16(ep, opk));
                x += 16;
            }
            if x + 8 <= done {
                let cq0 = _mm256_castsi256_si128(cp[0]);
                let mut even = _mm_madd_epi16(_mm_loadu_si128(row.add(x) as *const __m128i), cq0);
                let mut odd = _mm_madd_epi16(_mm_loadu_si128(row.add(x + 1) as *const __m128i), cq0);
                for p in 1..T / 2 {
                    let cq = _mm256_castsi256_si128(cp[p]);
                    even = _mm_add_epi32(even, _mm_madd_epi16(_mm_loadu_si128(row.add(x + 2 * p) as *const __m128i), cq));
                    odd = _mm_add_epi32(odd, _mm_madd_epi16(_mm_loadu_si128(row.add(x + 2 * p + 1) as *const __m128i), cq));
                }
                let es = _mm_sra_epi32(even, sh);
                let os = _mm_sra_epi32(odd, sh);
                _mm_storeu_si128(o.add(x) as *mut __m128i, _mm_unpacklo_epi16(_mm_packs_epi32(es, es), _mm_packs_epi32(os, os)));
                x += 8;
            }
            if x < done {
                let cq0 = _mm256_castsi256_si128(cp[0]);
                let mut even = _mm_madd_epi16(_mm_loadl_epi64(row.add(x) as *const __m128i), cq0);
                let mut odd = _mm_madd_epi16(_mm_loadl_epi64(row.add(x + 1) as *const __m128i), cq0);
                for p in 1..T / 2 {
                    let cq = _mm256_castsi256_si128(cp[p]);
                    even = _mm_add_epi32(even, _mm_madd_epi16(_mm_loadl_epi64(row.add(x + 2 * p) as *const __m128i), cq));
                    odd = _mm_add_epi32(odd, _mm_madd_epi16(_mm_loadl_epi64(row.add(x + 2 * p + 1) as *const __m128i), cq));
                }
                let es = _mm_sra_epi32(even, sh);
                let os = _mm_sra_epi32(odd, sh);
                _mm_storel_epi64(o.add(x) as *mut __m128i, _mm_unpacklo_epi16(_mm_packs_epi32(es, es), _mm_packs_epi32(os, os)));
            }
        }
        done
    }

    /// `out[y * bw + x]` is the sum over k of `c[k] * s[(y + k) * ss + x]`, shifted right by `shift`, for
    /// `bh` rows and the first `bw & !3` columns. Single-stripe widths (`done` in `4, 8, 16`) use a
    /// sliding register window (one load per row, with `r7` loaded after `r0` is dead to avoid YMM spills);
    /// wider blocks iterate row-major so wide 4K strides stay sequential in L1 cache.
    ///
    /// SAFETY: AVX2 must be available; `s` must hold `bw` samples in each of the rows 0 to `bh + T - 2`,
    /// `ss` apart, and `out` `bw` samples per row (checked by the assertions below).
    #[target_feature(enable = "avx2")]
    pub unsafe fn filter_v<const T: usize, S: Copy>(s: &[S], ss: usize, c: &[i8; T], bw: usize, bh: usize, shift: i32, out: &mut [i16]) -> usize {
        assert_eq!(std::mem::size_of::<S>(), 2);
        let done = bw & !3;
        if done == 0 || bh == 0 {
            return done;
        }
        // every read below is inside this many samples of `s`, and every write inside `out`
        assert!(s.len() >= (bh + T - 2) * ss + bw);
        assert!(out.len() >= bw * bh);
        let sh = _mm_cvtsi32_si128(shift);
        let (sp, op) = (s.as_ptr() as *const i16, out.as_mut_ptr());
        if done == 4 {
            let mut rp = sp;
            let mut dp = op;
            let zero = _mm_setzero_si128();
            let c0 = _mm_set1_epi32(pair(c, 0));
            let c1 = _mm_set1_epi32(pair(c, 1));
            if T == 8 {
                let (c2, c3) = (_mm_set1_epi32(pair(c, 2)), _mm_set1_epi32(pair(c, 3)));
                let mut r0 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r3 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r4 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r5 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r6 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), c0);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), c1));
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), c2));
                    let r7 = _mm_loadl_epi64(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), c3));
                    _mm_storel_epi64(dp.cast(), _mm_packs_epi32(_mm_sra_epi32(lo, sh), zero));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                    r3 = r4;
                    r4 = r5;
                    r5 = r6;
                    r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), c0);
                    let r3 = _mm_loadl_epi64(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), c1));
                    _mm_storel_epi64(dp.cast(), _mm_packs_epi32(_mm_sra_epi32(lo, sh), zero));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                }
            }
            return 4;
        }
        if done == 8 {
            let mut rp = sp;
            let mut dp = op;
            let c0 = _mm_set1_epi32(pair(c, 0));
            let c1 = _mm_set1_epi32(pair(c, 1));
            if T == 8 {
                let (c2, c3) = (_mm_set1_epi32(pair(c, 2)), _mm_set1_epi32(pair(c, 3)));
                let mut r0 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r3 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r4 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r5 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r6 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), c0);
                    let mut hi = _mm_madd_epi16(_mm_unpackhi_epi16(r0, r1), c0);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), c1));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r3), c1));
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), c2));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r4, r5), c2));
                    let r7 = _mm_loadu_si128(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), c3));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r6, r7), c3));
                    _mm_storeu_si128(dp.cast(), _mm_packs_epi32(_mm_sra_epi32(lo, sh), _mm_sra_epi32(hi, sh)));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                    r3 = r4;
                    r4 = r5;
                    r5 = r6;
                    r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), c0);
                    let mut hi = _mm_madd_epi16(_mm_unpackhi_epi16(r0, r1), c0);
                    let r3 = _mm_loadu_si128(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), c1));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r3), c1));
                    _mm_storeu_si128(dp.cast(), _mm_packs_epi32(_mm_sra_epi32(lo, sh), _mm_sra_epi32(hi, sh)));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                }
            }
            return 8;
        }
        if done == 16 {
            let mut rp = sp;
            let mut dp = op;
            let c0 = _mm256_set1_epi32(pair(c, 0));
            let c1 = _mm256_set1_epi32(pair(c, 1));
            if T == 8 {
                let (c2, c3) = (_mm256_set1_epi32(pair(c, 2)), _mm256_set1_epi32(pair(c, 3)));
                let mut r0 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r3 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r4 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r5 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r6 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), c0);
                    let mut hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), c0);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), c1));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), c1));
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r4, r5), c2));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r4, r5), c2));
                    let r7 = _mm256_loadu_si256(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r6, r7), c3));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r6, r7), c3));
                    _mm256_storeu_si256(dp.cast(), _mm256_packs_epi32(_mm256_sra_epi32(lo, sh), _mm256_sra_epi32(hi, sh)));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                    r3 = r4;
                    r4 = r5;
                    r5 = r6;
                    r6 = r7;
                }
            } else {
                let mut r0 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), c0);
                    let mut hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), c0);
                    let r3 = _mm256_loadu_si256(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), c1));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), c1));
                    _mm256_storeu_si256(dp.cast(), _mm256_packs_epi32(_mm256_sra_epi32(lo, sh), _mm256_sra_epi32(hi, sh)));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                }
            }
            return 16;
        }
        // Wide blocks (`done >= 24`, e.g. 24, 32, 48, 64): process in 16-col stripes with a
        // sliding YMM row window (1 load/row instead of 8), then any trailing 8/4-col stripe.
        let c0 = _mm256_set1_epi32(pair(c, 0));
        let c1 = _mm256_set1_epi32(pair(c, 1));
        let mut x = 0usize;
        while x + 16 <= done {
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (c2, c3) = (_mm256_set1_epi32(pair(c, 2)), _mm256_set1_epi32(pair(c, 3)));
                let mut r0 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r3 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r4 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r5 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r6 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), c0);
                    let mut hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), c0);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), c1));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), c1));
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r4, r5), c2));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r4, r5), c2));
                    let r7 = _mm256_loadu_si256(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r6, r7), c3));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r6, r7), c3));
                    _mm256_storeu_si256(dp.cast(), _mm256_packs_epi32(_mm256_sra_epi32(lo, sh), _mm256_sra_epi32(hi, sh)));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                    r3 = r4;
                    r4 = r5;
                    r5 = r6;
                    r6 = r7;
                }
            } else {
                let mut r0 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), c0);
                    let mut hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), c0);
                    let r3 = _mm256_loadu_si256(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), c1));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), c1));
                    _mm256_storeu_si256(dp.cast(), _mm256_packs_epi32(_mm256_sra_epi32(lo, sh), _mm256_sra_epi32(hi, sh)));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                }
            }
            x += 16;
        }
        if x + 8 <= done {
            let cq0 = _mm256_castsi256_si128(c0);
            let cq1 = _mm256_castsi256_si128(c1);
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (cq2, cq3) = (_mm_set1_epi32(pair(c, 2)), _mm_set1_epi32(pair(c, 3)));
                let mut r0 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r3 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r4 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r5 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r6 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    let mut hi = _mm_madd_epi16(_mm_unpackhi_epi16(r0, r1), cq0);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r3), cq1));
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), cq2));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r4, r5), cq2));
                    let r7 = _mm_loadu_si128(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), cq3));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r6, r7), cq3));
                    _mm_storeu_si128(dp.cast(), _mm_packs_epi32(_mm_sra_epi32(lo, sh), _mm_sra_epi32(hi, sh)));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                    r3 = r4;
                    r4 = r5;
                    r5 = r6;
                    r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    let mut hi = _mm_madd_epi16(_mm_unpackhi_epi16(r0, r1), cq0);
                    let r3 = _mm_loadu_si128(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r3), cq1));
                    _mm_storeu_si128(dp.cast(), _mm_packs_epi32(_mm_sra_epi32(lo, sh), _mm_sra_epi32(hi, sh)));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                }
            }
            x += 8;
        }
        if x < done {
            let zero = _mm_setzero_si128();
            let cq0 = _mm256_castsi256_si128(c0);
            let cq1 = _mm256_castsi256_si128(c1);
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (cq2, cq3) = (_mm_set1_epi32(pair(c, 2)), _mm_set1_epi32(pair(c, 3)));
                let mut r0 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r3 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r4 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r5 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r6 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), cq2));
                    let r7 = _mm_loadl_epi64(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), cq3));
                    _mm_storel_epi64(dp.cast(), _mm_packs_epi32(_mm_sra_epi32(lo, sh), zero));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                    r3 = r4;
                    r4 = r5;
                    r5 = r6;
                    r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast());
                rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    let r3 = _mm_loadl_epi64(rp.cast());
                    rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    _mm_storel_epi64(dp.cast(), _mm_packs_epi32(_mm_sra_epi32(lo, sh), zero));
                    dp = dp.add(bw);
                    r0 = r1;
                    r1 = r2;
                    r2 = r3;
                }
            }
        }
        done
    }

    /// Copies a `bw` x `bh` block with AVX2/SSE2 vector moves, dispatching once on `bw` to avoid
    /// per-row branches and `memcpy` calls.
    ///
    /// SAFETY: AVX2 must be available.
    #[target_feature(enable = "avx2")]
    pub unsafe fn copy_block(dst: &mut [u16], dst_stride: usize, src: &[u16], src_stride: usize, bw: usize, bh: usize) {
        if bh == 0 || bw == 0 {
            return;
        }
        assert!(dst.len() >= (bh - 1) * dst_stride + bw);
        assert!(src.len() >= (bh - 1) * src_stride + bw);
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());

        #[inline(always)]
        unsafe fn c16(d: *mut u16, s: *const u16, off: usize) {
            let v = _mm256_loadu_si256(s.add(off).cast());
            _mm256_storeu_si256(d.add(off).cast(), v);
        }
        #[inline(always)]
        unsafe fn c8(d: *mut u16, s: *const u16, off: usize) {
            let v = _mm_loadu_si128(s.add(off).cast());
            _mm_storeu_si128(d.add(off).cast(), v);
        }
        #[inline(always)]
        unsafe fn c4(d: *mut u16, s: *const u16, off: usize) {
            d.add(off).cast::<u64>().write_unaligned(s.add(off).cast::<u64>().read_unaligned());
        }
        #[inline(always)]
        unsafe fn c2(d: *mut u16, s: *const u16, off: usize) {
            d.add(off).cast::<u32>().write_unaligned(s.add(off).cast::<u32>().read_unaligned());
        }

        // SAFETY: every row r < bh stays within (bh - 1) * stride + bw <= slice.len().
        match bw {
            64 => {
                for r in 0..bh {
                    let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride));
                    c16(d, s, 0);
                    c16(d, s, 16);
                    c16(d, s, 32);
                    c16(d, s, 48);
                }
            }
            48 => {
                for r in 0..bh {
                    let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride));
                    c16(d, s, 0);
                    c16(d, s, 16);
                    c16(d, s, 32);
                }
            }
            32 => {
                for r in 0..bh {
                    let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride));
                    c16(d, s, 0);
                    c16(d, s, 16);
                }
            }
            24 => {
                for r in 0..bh {
                    let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride));
                    c16(d, s, 0);
                    c8(d, s, 16);
                }
            }
            16 => {
                for r in 0..bh {
                    c16(dp.add(r * dst_stride), sp.add(r * src_stride), 0);
                }
            }
            12 => {
                for r in 0..bh {
                    let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride));
                    c8(d, s, 0);
                    c4(d, s, 8);
                }
            }
            8 => {
                for r in 0..bh {
                    c8(dp.add(r * dst_stride), sp.add(r * src_stride), 0);
                }
            }
            6 => {
                for r in 0..bh {
                    let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride));
                    c4(d, s, 0);
                    c2(d, s, 4);
                }
            }
            4 => {
                for r in 0..bh {
                    c4(dp.add(r * dst_stride), sp.add(r * src_stride), 0);
                }
            }
            2 => {
                for r in 0..bh {
                    c2(dp.add(r * dst_stride), sp.add(r * src_stride), 0);
                }
            }
            _ => super::copy_block_scalar(dst, dst_stride, src, src_stride, bw, bh),
        }
    }

    /// Averages two `bw` x `bh` blocks with `vpavgw`/`pavgw` (`((a + b + 1) >> 1)`).
    ///
    /// SAFETY: AVX2 must be available.
    #[target_feature(enable = "avx2")]
    pub unsafe fn avg_block(dst: &mut [u16], dst_stride: usize, a: &[u16], a_stride: usize, b: &[u16], b_stride: usize, (bw, bh): (usize, usize)) {
        if bh == 0 || bw == 0 {
            return;
        }
        assert!(dst.len() >= (bh - 1) * dst_stride + bw);
        assert!(a.len() >= (bh - 1) * a_stride + bw);
        assert!(b.len() >= (bh - 1) * b_stride + bw);
        let (dp, ap, bp) = (dst.as_mut_ptr(), a.as_ptr(), b.as_ptr());

        #[inline(always)]
        unsafe fn a16(d: *mut u16, a: *const u16, b: *const u16, off: usize) {
            let va = _mm256_loadu_si256(a.add(off).cast());
            let vb = _mm256_loadu_si256(b.add(off).cast());
            _mm256_storeu_si256(d.add(off).cast(), _mm256_avg_epu16(va, vb));
        }
        #[inline(always)]
        unsafe fn a8(d: *mut u16, a: *const u16, b: *const u16, off: usize) {
            let va = _mm_loadu_si128(a.add(off).cast());
            let vb = _mm_loadu_si128(b.add(off).cast());
            _mm_storeu_si128(d.add(off).cast(), _mm_avg_epu16(va, vb));
        }
        #[inline(always)]
        unsafe fn a4(d: *mut u16, a: *const u16, b: *const u16, off: usize) {
            let va = _mm_loadl_epi64(a.add(off).cast());
            let vb = _mm_loadl_epi64(b.add(off).cast());
            _mm_storel_epi64(d.add(off).cast(), _mm_avg_epu16(va, vb));
        }
        #[inline(always)]
        unsafe fn a2(d: *mut u16, a: *const u16, b: *const u16, off: usize) {
            let va = _mm_cvtsi32_si128(a.add(off).cast::<i32>().read_unaligned());
            let vb = _mm_cvtsi32_si128(b.add(off).cast::<i32>().read_unaligned());
            d.add(off).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_avg_epu16(va, vb)));
        }

        // SAFETY: every row r < bh stays within (bh - 1) * stride + bw <= slice.len().
        match bw {
            64 => {
                for r in 0..bh {
                    let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride));
                    a16(d, a, b, 0);
                    a16(d, a, b, 16);
                    a16(d, a, b, 32);
                    a16(d, a, b, 48);
                }
            }
            48 => {
                for r in 0..bh {
                    let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride));
                    a16(d, a, b, 0);
                    a16(d, a, b, 16);
                    a16(d, a, b, 32);
                }
            }
            32 => {
                for r in 0..bh {
                    let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride));
                    a16(d, a, b, 0);
                    a16(d, a, b, 16);
                }
            }
            24 => {
                for r in 0..bh {
                    let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride));
                    a16(d, a, b, 0);
                    a8(d, a, b, 16);
                }
            }
            16 => {
                for r in 0..bh {
                    a16(dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride), 0);
                }
            }
            12 => {
                for r in 0..bh {
                    let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride));
                    a8(d, a, b, 0);
                    a4(d, a, b, 8);
                }
            }
            8 => {
                for r in 0..bh {
                    a8(dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride), 0);
                }
            }
            6 => {
                for r in 0..bh {
                    let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride));
                    a4(d, a, b, 0);
                    a2(d, a, b, 4);
                }
            }
            4 => {
                for r in 0..bh {
                    a4(dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride), 0);
                }
            }
            2 => {
                for r in 0..bh {
                    a2(dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride), 0);
                }
            }
            _ => super::avg_block_scalar(dst, dst_stride, a, a_stride, b, b_stride, (bw, bh)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_rows_include_only_the_vertical_filter_footprint() {
        assert_eq!(required_reference_rows(48, 16, 1080, 0, 0, 4), 64);
        assert_eq!(required_reference_rows(48, 16, 1080, -1, 0, 4), 67);
        assert_eq!(required_reference_rows(24, 8, 540, 4, 1, 2), 34);
        assert_eq!(required_reference_rows(24, 8, 540, 8, 1, 2), 33);
        assert_eq!(required_reference_rows(24, 8, 540, 4, 0, 2), 33);
        assert_eq!(required_reference_rows(0, 4, 1080, -64, 0, 4), 1);
        assert_eq!(required_reference_rows(1072, 8, 1080, 17, 0, 4), 1080);
    }

    fn rng(seed: &mut u32) -> u32 {
        *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *seed >> 8
    }

    /// The dispatching interpolation (AVX2 where the processor has it) against the portable code.
    #[test]
    fn interpolation_matches_the_scalar_code() {
        let mut seed = 99u32;
        let (pw, ph) = (80usize, 72usize);
        for bd in [8u32, 10, 12] {
            let src: Vec<u16> = (0..pw * ph).map(|_| (rng(&mut seed) % (1 << bd)) as u16).collect();
            for _ in 0..600 {
                let bw = [2usize, 4, 6, 8, 12, 16, 24, 32, 48, 64][rng(&mut seed) as usize % 10];
                let bh = [2usize, 4, 8, 12, 16, 32, 64][rng(&mut seed) as usize % 7];
                // positions near and beyond the edges as well as inside
                let (ix, iy) = (rng(&mut seed) as i32 % 110 - 20, rng(&mut seed) as i32 % 100 - 20);
                let (fx, fy) = (rng(&mut seed) as usize % 4, rng(&mut seed) as usize % 4);
                let (ex, ey) = (rng(&mut seed) as usize % 8, rng(&mut seed) as usize % 8);
                let (mut pad, mut tmp) = (vec![0u16; 71 * 71], vec![0i16; 71 * 64]);
                let (mut a, mut b) = (vec![0i16; bw * bh], vec![0i16; bw * bh]);
                let q = |f: usize| if f != 0 { Some(&QPEL_FILTERS[f]) } else { None };
                interpolate8(&src, pw, ph, ix, iy, q(fx), q(fy), bw, bh, bd, &mut a, &mut pad, &mut tmp);
                interpolate_impl::<8, false>(&src, pw, ph, ix, iy, q(fx), q(fy), bw, bh, bd, &mut b, &mut pad, &mut tmp);
                assert_eq!(a, b, "luma {bw}x{bh} at {ix},{iy} frac {fx},{fy}, {bd} bits");
                let e = |f: usize| if f != 0 { Some(&EPEL_FILTERS[f]) } else { None };
                interpolate4(&src, pw, ph, ix, iy, e(ex), e(ey), bw, bh, bd, &mut a, &mut pad, &mut tmp);
                interpolate_impl::<4, false>(&src, pw, ph, ix, iy, e(ex), e(ey), bw, bh, bd, &mut b, &mut pad, &mut tmp);
                assert_eq!(a, b, "chroma {bw}x{bh} at {ix},{iy} frac {ex},{ey}, {bd} bits");
            }
        }
    }

    #[test]
    fn integer_block_copy_and_average_match_scalar_across_widths() {
        let mut seed = 1337u32;
        let (ds, sa, sb) = (73usize, 79usize, 83usize);
        let bh_max = 17usize;
        let mut a: Vec<u16> = (0..sa * bh_max).map(|_| (rng(&mut seed) & 0xffff) as u16).collect();
        let mut b: Vec<u16> = (0..sb * bh_max).map(|_| (rng(&mut seed) & 0xffff) as u16).collect();
        // Exercise extreme u16 values including overflow boundaries of a + b + 1.
        a[0] = 0;
        b[0] = 0;
        a[1] = u16::MAX;
        b[1] = u16::MAX;
        a[2] = u16::MAX;
        b[2] = u16::MAX - 1;
        a[3] = 1023;
        b[3] = 1022;
        for bw in [1usize, 2, 3, 4, 6, 7, 8, 12, 15, 16, 24, 32, 48, 64, 65] {
            for bh in [1usize, 2, 4, 17] {
                let mut got = vec![0xbeefu16; (bh - 1) * ds + bw];
                let mut want = got.clone();
                copy_block(&mut got, ds, &a, sa, bw, bh);
                copy_block_scalar(&mut want, ds, &a, sa, bw, bh);
                assert_eq!(got, want, "copy_block mismatch for {bw}x{bh}");

                got.fill(0xcafe);
                want.fill(0xcafe);
                avg_block(&mut got, ds, &a, sa, &b, sb, (bw, bh));
                avg_block_scalar(&mut want, ds, &a, sa, &b, sb, (bw, bh));
                assert_eq!(got, want, "avg_block mismatch for {bw}x{bh}");
            }
        }
    }
}
