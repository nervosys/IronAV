//! Inter prediction: prediction unit syntax, motion vector derivation (merge, AMVP and temporal
//! candidates) and motion compensation with weighted prediction (ITU-T H.265 8.5.3).

use super::frame::*;
use super::ps::SliceType;
use super::shared::SharedFrame;
use super::slice::{bad, plane8_mut_target, plane_mut_target, Dec, PartMode};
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

    fn temporal_mv(&mut self, x: usize, y: usize, w: usize, h: usize, ref_idx: usize, list: usize) -> Option<[i16; 2]> {
        let hdr = self.hdr;
        let col_list = if hdr.slice_type == SliceType::B && !hdr.collocated_from_l0 { 1 } else { 0 };
        let col_idx = hdr.collocated_ref_idx;
        let col = &*self.refs[col_list].get(col_idx)?.frame;
        let (xbr, ybr) = (x + w, y + h);
        if (y >> self.sps.log2_ctb) == (ybr >> self.sps.log2_ctb) && ybr < self.sps.height && xbr < self.sps.width {
            if let Some(mv) = self.col_mv(col, col_list, col_idx, (xbr >> 4) << 4, (ybr >> 4) << 4, ref_idx, list) {
                return Some(mv);
            }
        }
        let (xc, yc) = (x + w / 2, y + h / 2);
        self.col_mv(col, col_list, col_idx, (xc >> 4) << 4, (yc >> 4) << 4, ref_idx, list)
    }

    #[allow(clippy::too_many_arguments)]
    fn col_mv(&mut self, col: &SharedFrame, col_list: usize, col_idx: usize, x: usize, y: usize, ref_idx: usize, list: usize) -> Option<[i16; 2]> {
        // waits for the collocated picture to have decoded and filtered that far
        let m = if col_idx < 16 {
            col.mv_cached(x, y, &mut self.ref_done[col_list][col_idx])?
        } else {
            col.mv(x, y)?
        };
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
    fn amvp(&mut self, x: usize, y: usize, w: usize, h: usize, xcb: usize, ycb: usize, ncbs: usize, part_idx: usize, l: usize, ref_idx: usize, mvp_flag: usize) -> [i16; 2] {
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
        if self.use_u8 {
            return self.motion_compensate_u8(x, y, w, h, m);
        }
        let sps = self.sps;
        let has_avx2 = self.has_avx2;
        let mut refs = [None; 2];
        let mut ridx = [0usize; 2];
        for l in 0..2 {
            if m.uses(l) {
                let idx = m.ref_idx[l] as usize;
                let r = self.refs[l].get(idx).ok_or_else(|| bad("reference picture index is out of range"))?;
                refs[l] = Some(&*r.frame);
                ridx[l] = idx;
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
            if unweighted && !r0.is_u8() {
                if let Some((off0, sa, wait0)) = integer_coords(r0, 0, (x, y), (w, h), (0, 0), bd, sps.chroma_format_idc, m.mv[l0]) {
                    if !bi {
                        let a = ref_plane_cached(r0, 0, wait0, &mut self.ref_done[l0], ridx[l0]);
                        let (plane, stride, row0) = plane_mut_target(&mut self.follow, self.pic, 0);
                        copy_block_with(&mut plane[(y - row0) * stride + x..], stride, &a[off0..], sa, w, h, has_avx2);
                        done = true;
                    } else {
                        let r1 = refs[1].expect("bi-pred list 1");
                        if !r1.is_u8() {
                            if let Some((off1, sb, wait1)) = integer_coords(r1, 0, (x, y), (w, h), (0, 0), bd, sps.chroma_format_idc, m.mv[1]) {
                                let a = ref_plane_cached(r0, 0, wait0, &mut self.ref_done[l0], ridx[l0]);
                                let b = ref_plane_cached(r1, 0, wait1, &mut self.ref_done[1], ridx[1]);
                                let (plane, stride, row0) = plane_mut_target(&mut self.follow, self.pic, 0);
                                avg_block_with(&mut plane[(y - row0) * stride + x..], stride, &a[off0..], sa, &b[off1..], sb, (w, h), has_avx2);
                                done = true;
                            }
                        }
                    }
                } else if !bi {
                    // Direct unweighted uni-prediction directly into destination plane (bypasses `pred[0]` and `finish`).
                    let rows = required_reference_rows(y, h, r0.height, m.mv[l0][1], 0, 4);
                    let src = ref_plane_cached(r0, 0, rows, &mut self.ref_done[l0], ridx[l0]);
                    let (plane, stride, row0) = plane_mut_target(&mut self.follow, self.pic, 0);
                    let McScratch { pad, tmp, .. } = &mut self.mc;
                    luma_mc_put_u16(src, r0.width, r0.height, x as i32, y as i32, m.mv[l0], w, h, bd, &mut plane[(y - row0) * stride + x..], stride, pad, tmp, has_avx2);
                    done = true;
                }
            }
            if !done {
                let McScratch { pred, pad, pad8, tmp } = &mut self.mc;
                for (l, reference) in refs.into_iter().enumerate() {
                    let Some(f) = reference else { continue };
                    let out = &mut pred[l][..w * h];
                    let rows = required_reference_rows(y, h, f.height, m.mv[l][1], 0, 4);
                    if f.is_u8() {
                        let plane = ref_plane8_cached(f, 0, rows, &mut self.ref_done[l], ridx[l]);
                        luma_mc_u8_with(plane, f.width, f.height, x as i32, y as i32, m.mv[l], w, h, out, pad8, tmp, has_avx2);
                    } else {
                        let plane = ref_plane_cached(f, 0, rows, &mut self.ref_done[l], ridx[l]);
                        luma_mc_with_avx2(plane, f.width, f.height, x as i32, y as i32, m.mv[l], w, h, bd, out, pad, tmp, has_avx2);
                    }
                }
                let log2wd = denom as i32 + 14 - bd as i32;
                let params = |l: usize| -> (i32, i32) {
                    let wp = wt.unwrap().l[l].get(m.ref_idx[l] as usize).copied().unwrap_or_default();
                    (wp.weight[0], wp.offset[0] << (bd - 8))
                };
                let fin = Finish { bw: w, bh: h, stride: cw, maxv: (1i32 << bd) - 1, bd, bi, wt: !unweighted, log2wd, p: [params_or_zero(!unweighted, &params, l0), params_or_zero(!unweighted && bi, &params, 1)], l0 };
                let (plane, stride, row0) = plane_mut_target(&mut self.follow, self.pic, 0);
                finish_with(&mut plane[(y - row0) * stride + x..], &fin, &pred[0][..w * h], &pred[1][..w * h], has_avx2);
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
            if both_unweighted && !r0.is_u8() {
                if let Some((off0, sa, wait0)) = integer_chroma_coords(r0, (bx, by), (bw, bh), (sx, sy), bd, sps.chroma_format_idc, m.mv[l0]) {
                    if !bi {
                        let (cb_src, cr_src) = ref_chroma_cached(r0, wait0, &mut self.ref_done[l0], ridx[l0]);
                        let (p1, s1, r1) = plane_mut_target(&mut self.follow, self.pic, 1);
                        copy_block_with(&mut p1[(by - r1) * s1 + bx..], s1, &cb_src[off0..], sa, bw, bh, has_avx2);
                        let (p2, s2, r2) = plane_mut_target(&mut self.follow, self.pic, 2);
                        copy_block_with(&mut p2[(by - r2) * s2 + bx..], s2, &cr_src[off0..], sa, bw, bh, has_avx2);
                        return Ok(());
                    } else {
                        let r1f = refs[1].expect("bi-pred list 1");
                        if !r1f.is_u8() {
                            if let Some((off1, sb, wait1)) = integer_chroma_coords(r1f, (bx, by), (bw, bh), (sx, sy), bd, sps.chroma_format_idc, m.mv[1]) {
                                let (cb0, cr0) = ref_chroma_cached(r0, wait0, &mut self.ref_done[l0], ridx[l0]);
                                let (cb1, cr1) = ref_chroma_cached(r1f, wait1, &mut self.ref_done[1], ridx[1]);
                                let (p1, s1, r1) = plane_mut_target(&mut self.follow, self.pic, 1);
                                avg_block_with(&mut p1[(by - r1) * s1 + bx..], s1, &cb0[off0..], sa, &cb1[off1..], sb, (bw, bh), has_avx2);
                                let (p2, s2, r2) = plane_mut_target(&mut self.follow, self.pic, 2);
                                avg_block_with(&mut p2[(by - r2) * s2 + bx..], s2, &cr0[off0..], sa, &cr1[off1..], sb, (bw, bh), has_avx2);
                                return Ok(());
                            }
                        }
                    }
                } else if !bi {
                    let rows = required_reference_rows(by, bh, r0.cheight, m.mv[l0][1], sy, 2);
                    let (cb_src, cr_src) = ref_chroma_cached(r0, rows << sy, &mut self.ref_done[l0], ridx[l0]);
                    let McScratch { pad, tmp, .. } = &mut self.mc;
                    let (p1, s1, r1) = plane_mut_target(&mut self.follow, self.pic, 1);
                    chroma_mc_put_u16(cb_src, r0.cwidth, r0.cheight, bx as i32, by as i32, m.mv[l0], (sx, sy), bw, bh, bd, &mut p1[(by - r1) * s1 + bx..], s1, pad, tmp, has_avx2);
                    let (p2, s2, r2) = plane_mut_target(&mut self.follow, self.pic, 2);
                    chroma_mc_put_u16(cr_src, r0.cwidth, r0.cheight, bx as i32, by as i32, m.mv[l0], (sx, sy), bw, bh, bd, &mut p2[(by - r2) * s2 + bx..], s2, pad, tmp, has_avx2);
                    return Ok(());
                }
            }
            enum RefChroma<'r> {
                U16(&'r [u16], &'r [u16], usize, usize),
                U8(&'r [u8], &'r [u8], usize, usize),
            }
            let mut ref_chroma: [Option<RefChroma<'_>>; 2] = [None, None];
            for (l, reference) in refs.into_iter().enumerate() {
                let Some(f) = reference else { continue };
                let rows = required_reference_rows(by, bh, f.cheight, m.mv[l][1], sy, 2);
                if f.is_u8() {
                    let (cb, cr) = ref_chroma8_cached(f, rows << sy, &mut self.ref_done[l], ridx[l]);
                    ref_chroma[l] = Some(RefChroma::U8(cb, cr, f.cwidth, f.cheight));
                } else {
                    let (cb, cr) = ref_chroma_cached(f, rows << sy, &mut self.ref_done[l], ridx[l]);
                    ref_chroma[l] = Some(RefChroma::U16(cb, cr, f.cwidth, f.cheight));
                }
            }
            let log2wd = denom as i32 + 14 - bd as i32;
            for c in 1..3 {
                let McScratch { pred, pad, pad8, tmp } = &mut self.mc;
                for (l, rc) in ref_chroma.iter().enumerate() {
                    let Some(rc) = rc else { continue };
                    let out = &mut pred[l][..bw * bh];
                    match *rc {
                        RefChroma::U16(cb, cr, pw, ph) => {
                            let plane = if c == 1 { cb } else { cr };
                            chroma_mc_with_avx2(plane, pw, ph, bx as i32, by as i32, m.mv[l], (sx, sy), bw, bh, bd, out, pad, tmp, has_avx2);
                        }
                        RefChroma::U8(cb, cr, pw, ph) => {
                            let plane = if c == 1 { cb } else { cr };
                            chroma_mc_u8_with(plane, pw, ph, bx as i32, by as i32, m.mv[l], (sx, sy), bw, bh, out, pad8, tmp, has_avx2);
                        }
                    }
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
                finish_with(&mut plane[(by - row0) * stride + bx..], &fin, &pred[0][..bw * bh], &pred[1][..bw * bh], has_avx2);
            }
        }
        Ok(())
    }

    /// Native 8-bit `u8 -> u8` motion compensation with 32-wide `vpmaddubsw` direct-put,
    /// `vpavgb` integer bi-pred, and `ref_done` cached waits.
    fn motion_compensate_u8(&mut self, x: usize, y: usize, w: usize, h: usize, m: &MvField) -> Result<()> {
        let sps = self.sps;
        let has_avx2 = self.has_avx2;
        let mut refs = [None; 2];
        let mut ridx = [0usize; 2];
        for l in 0..2 {
            if m.uses(l) {
                let idx = m.ref_idx[l] as usize;
                let r = self.refs[l].get(idx).ok_or_else(|| bad("reference picture index is out of range"))?;
                refs[l] = Some(&*r.frame);
                ridx[l] = idx;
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
            let cw = self.pic.frame.width;
            let denom = wt.map_or(0, |t| t.luma_log2_denom);
            let unweighted = wt.is_none_or(|t| {
                (0..2).all(|l| {
                    !m.uses(l) || t.l[l].get(m.ref_idx[l] as usize).is_some_and(|p| p.weight[0] == 1 << denom && p.offset[0] == 0)
                })
            });
            let mut done = false;
            if unweighted {
                if let Some((off0, sa, wait0)) = integer_coords(r0, 0, (x, y), (w, h), (0, 0), 8, sps.chroma_format_idc, m.mv[l0]) {
                    if !bi {
                        let a = ref_plane8_cached(r0, 0, wait0, &mut self.ref_done[l0], ridx[l0]);
                        let (plane, stride, row0) = plane8_mut_target(&mut self.follow, 0);
                        copy_block_u8(&mut plane[(y - row0) * stride + x..], stride, &a[off0..], sa, w, h, has_avx2);
                        done = true;
                    } else {
                        let r1 = refs[1].expect("bi-pred list 1");
                        if let Some((off1, sb, wait1)) = integer_coords(r1, 0, (x, y), (w, h), (0, 0), 8, sps.chroma_format_idc, m.mv[1]) {
                            let a = ref_plane8_cached(r0, 0, wait0, &mut self.ref_done[l0], ridx[l0]);
                            let b = ref_plane8_cached(r1, 0, wait1, &mut self.ref_done[1], ridx[1]);
                            let (plane, stride, row0) = plane8_mut_target(&mut self.follow, 0);
                            avg_block_u8(&mut plane[(y - row0) * stride + x..], stride, &a[off0..], sa, &b[off1..], sb, (w, h), has_avx2);
                            done = true;
                        }
                    }
                } else if !bi {
                    let rows = required_reference_rows(y, h, r0.height, m.mv[l0][1], 0, 4);
                    let src = ref_plane8_cached(r0, 0, rows, &mut self.ref_done[l0], ridx[l0]);
                    let (plane, stride, row0) = plane8_mut_target(&mut self.follow, 0);
                    let McScratch { pad8, tmp, .. } = &mut self.mc;
                    luma_mc_u8_put(src, r0.width, r0.height, x as i32, y as i32, m.mv[l0], w, h, &mut plane[(y - row0) * stride + x..], stride, pad8, tmp, has_avx2);
                    done = true;
                }
            }
            if !done {
                let McScratch { pred, pad8, tmp, .. } = &mut self.mc;
                for (l, reference) in refs.into_iter().enumerate() {
                    let Some(f) = reference else { continue };
                    let out = &mut pred[l][..w * h];
                    let rows = required_reference_rows(y, h, f.height, m.mv[l][1], 0, 4);
                    let plane = ref_plane8_cached(f, 0, rows, &mut self.ref_done[l], ridx[l]);
                    luma_mc_u8_with(plane, f.width, f.height, x as i32, y as i32, m.mv[l], w, h, out, pad8, tmp, has_avx2);
                }
                let log2wd = denom as i32 + 6;
                let params = |l: usize| -> (i32, i32) {
                    let wp = wt.unwrap().l[l].get(m.ref_idx[l] as usize).copied().unwrap_or_default();
                    (wp.weight[0], wp.offset[0])
                };
                let fin = Finish { bw: w, bh: h, stride: cw, maxv: 255, bd: 8, bi, wt: !unweighted, log2wd, p: [params_or_zero(!unweighted, &params, l0), params_or_zero(!unweighted && bi, &params, 1)], l0 };
                let (plane, stride, row0) = plane8_mut_target(&mut self.follow, 0);
                finish_u8(&mut plane[(y - row0) * stride + x..], &fin, &pred[0][..w * h], &pred[1][..w * h], has_avx2);
            }
        }
        // Chroma (c = 1, 2)
        if ncomp > 1 {
            let (sx, sy) = sps.chroma_shift();
            let (bx, by, bw, bh) = (x >> sx, y >> sy, w >> sx, h >> sy);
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
                if let Some((off0, sa, wait0)) = integer_chroma_coords(r0, (bx, by), (bw, bh), (sx, sy), 8, sps.chroma_format_idc, m.mv[l0]) {
                    if !bi {
                        let (cb_src, cr_src) = ref_chroma8_cached(r0, wait0, &mut self.ref_done[l0], ridx[l0]);
                        let (p1, s1, r1) = plane8_mut_target(&mut self.follow, 1);
                        copy_block_u8(&mut p1[(by - r1) * s1 + bx..], s1, &cb_src[off0..], sa, bw, bh, has_avx2);
                        let (p2, s2, r2) = plane8_mut_target(&mut self.follow, 2);
                        copy_block_u8(&mut p2[(by - r2) * s2 + bx..], s2, &cr_src[off0..], sa, bw, bh, has_avx2);
                        return Ok(());
                    } else if let Some((off1, sb, wait1)) = integer_chroma_coords(refs[1].expect("bi-pred list 1"), (bx, by), (bw, bh), (sx, sy), 8, sps.chroma_format_idc, m.mv[1]) {
                        let (cb0, cr0) = ref_chroma8_cached(r0, wait0, &mut self.ref_done[l0], ridx[l0]);
                        let (cb1, cr1) = ref_chroma8_cached(refs[1].expect("bi-pred list 1"), wait1, &mut self.ref_done[1], ridx[1]);
                        let (p1, s1, r1) = plane8_mut_target(&mut self.follow, 1);
                        avg_block_u8(&mut p1[(by - r1) * s1 + bx..], s1, &cb0[off0..], sa, &cb1[off1..], sb, (bw, bh), has_avx2);
                        let (p2, s2, r2) = plane8_mut_target(&mut self.follow, 2);
                        avg_block_u8(&mut p2[(by - r2) * s2 + bx..], s2, &cr0[off0..], sa, &cr1[off1..], sb, (bw, bh), has_avx2);
                        return Ok(());
                    }
                } else if !bi {
                    let rows = required_reference_rows(by, bh, r0.cheight, m.mv[l0][1], sy, 2);
                    let (cb_src, cr_src) = ref_chroma8_cached(r0, rows << sy, &mut self.ref_done[l0], ridx[l0]);
                    let McScratch { pad8, tmp, .. } = &mut self.mc;
                    let (p1, s1, r1) = plane8_mut_target(&mut self.follow, 1);
                    chroma_mc_u8_put(cb_src, r0.cwidth, r0.cheight, bx as i32, by as i32, m.mv[l0], (sx, sy), bw, bh, &mut p1[(by - r1) * s1 + bx..], s1, pad8, tmp, has_avx2);
                    let (p2, s2, r2) = plane8_mut_target(&mut self.follow, 2);
                    chroma_mc_u8_put(cr_src, r0.cwidth, r0.cheight, bx as i32, by as i32, m.mv[l0], (sx, sy), bw, bh, &mut p2[(by - r2) * s2 + bx..], s2, pad8, tmp, has_avx2);
                    return Ok(());
                }
            }
            let mut ref_chroma: [Option<(&[u8], &[u8], usize, usize)>; 2] = [None; 2];
            for (l, reference) in refs.into_iter().enumerate() {
                let Some(f) = reference else { continue };
                let rows = required_reference_rows(by, bh, f.cheight, m.mv[l][1], sy, 2);
                let (cb, cr) = ref_chroma8_cached(f, rows << sy, &mut self.ref_done[l], ridx[l]);
                ref_chroma[l] = Some((cb, cr, f.cwidth, f.cheight));
            }
            let log2wd = denom as i32 + 6;
            for c in 1..3 {
                let McScratch { pred, pad8, tmp, .. } = &mut self.mc;
                for (l, rc) in ref_chroma.into_iter().enumerate() {
                    let Some((cb, cr, pw, ph)) = rc else { continue };
                    let plane = if c == 1 { cb } else { cr };
                    let out = &mut pred[l][..bw * bh];
                    chroma_mc_u8_with(plane, pw, ph, bx as i32, by as i32, m.mv[l], (sx, sy), bw, bh, out, pad8, tmp, has_avx2);
                }
                let params = |l: usize| -> (i32, i32) {
                    let wp = wt.unwrap().l[l].get(m.ref_idx[l] as usize).copied().unwrap_or_default();
                    (wp.weight[c], wp.offset[c])
                };
                let unweighted_c = both_unweighted
                    || wt.is_none_or(|t| {
                        (0..2).all(|l| {
                            !m.uses(l) || t.l[l].get(m.ref_idx[l] as usize).is_some_and(|p| p.weight[c] == 1 << denom && p.offset[c] == 0)
                        })
                    });
                let fin = Finish { bw, bh, stride: cw, maxv: 255, bd: 8, bi, wt: !unweighted_c, log2wd, p: [params_or_zero(!unweighted_c, &params, l0), params_or_zero(!unweighted_c && bi, &params, 1)], l0 };
                let (plane, stride, row0) = plane8_mut_target(&mut self.follow, c);
                finish_u8(&mut plane[(by - row0) * stride + bx..], &fin, &pred[0][..bw * bh], &pred[1][..bw * bh], has_avx2);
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

#[inline(always)]
fn ref_plane_cached<'r>(f: &'r SharedFrame, c: usize, rows: usize, cache: &mut [usize; 16], ridx: usize) -> &'r [u16] {
    if ridx < 16 {
        f.plane_cached(c, rows, &mut cache[ridx])
    } else {
        f.plane(c, rows)
    }
}

#[inline(always)]
fn ref_chroma_cached<'r>(f: &'r SharedFrame, rows: usize, cache: &mut [usize; 16], ridx: usize) -> (&'r [u16], &'r [u16]) {
    if ridx < 16 {
        f.chroma_planes_cached(rows, &mut cache[ridx])
    } else {
        f.chroma_planes(rows)
    }
}

#[inline(always)]
fn ref_plane8_cached<'r>(f: &'r SharedFrame, c: usize, rows: usize, cache: &mut [usize; 16], ridx: usize) -> &'r [u8] {
    if ridx < 16 {
        f.plane8_cached(c, rows, &mut cache[ridx])
    } else {
        let mut dummy = 0;
        f.plane8_cached(c, rows, &mut dummy)
    }
}

#[inline(always)]
fn ref_chroma8_cached<'r>(f: &'r SharedFrame, rows: usize, cache: &mut [usize; 16], ridx: usize) -> (&'r [u8], &'r [u8]) {
    if ridx < 16 {
        f.chroma_planes8_cached(rows, &mut cache[ridx])
    } else {
        let mut dummy = 0;
        f.chroma_planes8_cached(rows, &mut dummy)
    }
}

/// Copies a `bw` x `bh` block from `src` (row stride `src_stride`) into `dst` (row stride
/// `dst_stride`) without per-row `memcpy` calls for HEVC prediction block widths.
fn copy_block_with(dst: &mut [u16], dst_stride: usize, src: &[u16], src_stride: usize, bw: usize, bh: usize, has_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: caller verified AVX2.
        return unsafe { x86::copy_block(dst, dst_stride, src, src_stride, bw, bh) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;
    copy_block_scalar(dst, dst_stride, src, src_stride, bw, bh);
}

#[cfg(test)]
fn copy_block(dst: &mut [u16], dst_stride: usize, src: &[u16], src_stride: usize, bw: usize, bh: usize) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    copy_block_with(dst, dst_stride, src, src_stride, bw, bh, has_avx2);
}

fn copy_block_u8(dst: &mut [u8], dst_stride: usize, src: &[u8], src_stride: usize, bw: usize, bh: usize, has_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: caller verified AVX2.
        return unsafe { x86::copy_block_u8(dst, dst_stride, src, src_stride, bw, bh) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;
    copy_block_u8_scalar(dst, dst_stride, src, src_stride, bw, bh);
}

fn copy_block_u8_scalar(dst: &mut [u8], dst_stride: usize, src: &[u8], src_stride: usize, bw: usize, bh: usize) {
    for row in 0..bh {
        dst[row * dst_stride..][..bw].copy_from_slice(&src[row * src_stride..][..bw]);
    }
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
fn avg_block_with(dst: &mut [u16], dst_stride: usize, a: &[u16], a_stride: usize, b: &[u16], b_stride: usize, (bw, bh): (usize, usize), has_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: caller verified AVX2.
        return unsafe { x86::avg_block(dst, dst_stride, a, a_stride, b, b_stride, (bw, bh)) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;
    avg_block_scalar(dst, dst_stride, a, a_stride, b, b_stride, (bw, bh));
}

#[cfg(test)]
fn avg_block(dst: &mut [u16], dst_stride: usize, a: &[u16], a_stride: usize, b: &[u16], b_stride: usize, (bw, bh): (usize, usize)) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    avg_block_with(dst, dst_stride, a, a_stride, b, b_stride, (bw, bh), has_avx2);
}

fn avg_block_u8(dst: &mut [u8], dst_stride: usize, a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, (bw, bh): (usize, usize), has_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: caller verified AVX2.
        return unsafe { x86::avg_block_u8(dst, dst_stride, a, a_stride, b, b_stride, (bw, bh)) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;
    avg_block_u8_scalar(dst, dst_stride, a, a_stride, b, b_stride, (bw, bh));
}

fn avg_block_u8_scalar(dst: &mut [u8], dst_stride: usize, a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, (bw, bh): (usize, usize)) {
    for row in 0..bh {
        let d = &mut dst[row * dst_stride..][..bw];
        let a = &a[row * a_stride..][..bw];
        let b = &b[row * b_stride..][..bw];
        for ((d, &a), &b) in d.iter_mut().zip(a).zip(b) {
            *d = ((u16::from(a) + u16::from(b) + 1) >> 1) as u8;
        }
    }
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

/// Offset, stride and required luma rows for an in-bounds integer prediction (zero interpolation/rounding).
#[inline(always)]
fn integer_coords(r: &SharedFrame, c: usize, (x, y): (usize, usize), (w, h): (usize, usize), (sx, sy): (usize, usize), bd: u32, chroma_format: u32, mv: [i16; 2]) -> Option<(usize, usize, usize)> {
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
    Some((y * stride + x, stride, (y + h) << sy))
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
    pad8: Vec<u8>,
    tmp: Vec<i16>,
}

impl McScratch {
    pub(super) fn new() -> Self {
        McScratch { pred: [vec![0; 64 * 64], vec![0; 64 * 64]], pad: vec![0; 71 * 71], pad8: vec![0; 71 * 71], tmp: vec![0; 71 * 64] }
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
        if self.pad8.len() < 71 * 71 {
            self.pad8.resize(71 * 71, 0);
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
fn finish_with(dst: &mut [u16], f: &Finish, p0: &[i16], p1: &[i16], has_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: caller verified AVX2.
        return unsafe { finish_avx2(dst, f, p0, p1) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;
    #[cfg(target_arch = "aarch64")]
    return finish_neon(dst, f, p0, p1);
    #[cfg(not(target_arch = "aarch64"))]
    finish_impl(dst, f, p0, p1)
}

fn finish_u8(dst: &mut [u8], f: &Finish, p0: &[i16], p1: &[i16], has_avx2: bool) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: caller verified AVX2.
        return unsafe { finish_u8_avx2(dst, f, p0, p1) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = has_avx2;
    #[cfg(target_arch = "aarch64")]
    return finish_neon(dst, f, p0, p1);
    #[cfg(not(target_arch = "aarch64"))]
    finish_u8_impl(dst, f, p0, p1)
}

/// `finish_impl` and `finish_u8_impl` in NEON.
#[cfg(target_arch = "aarch64")]
fn finish_neon<P: super::neon::Pixel>(dst: &mut [P], f: &Finish, p0: &[i16], p1: &[i16]) {
    use super::neon::Weight;
    let one = if f.l0 == 0 { p0 } else { p1 };
    let ((w0, o0), (w1, o1)) = (f.p[0], f.p[1]);
    let (how, shift) = match (f.bi, f.wt) {
        (false, false) => (Weight::One(one), 14 - f.bd as i32),
        (true, false) => (Weight::Two(p0, p1), 15 - f.bd as i32),
        (false, true) => (Weight::OneWeighted(one, w0, o0), f.log2wd.max(0)),
        (true, true) => (Weight::TwoWeighted(p0, p1, [w0, w1], (o0 + o1 + 1) << f.log2wd), f.log2wd + 1),
    };
    super::neon::finish(dst, f.stride, f.bw, f.bh, shift, f.maxv, how);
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
            // Unweighted bi-prediction: `((a as i32 + b as i32 + rnd) >> sh).clamp(0, maxv)` via 16-wide `vpmaddwd(..., 1)`.
            let sh = 15 - f.bd as i32;
            let rnd = 1i32 << (14 - f.bd as i32);
            let ones256 = _mm256_set1_epi16(1);
            let ones128 = _mm_set1_epi16(1);
            let vrnd = _mm256_set1_epi32(rnd);
            let vrnd128 = _mm256_castsi256_si128(vrnd);
            let zero = _mm256_setzero_si256();
            let zero128 = _mm_setzero_si128();
            let vmax = _mm256_set1_epi32(maxv);
            let vmax128 = _mm256_castsi256_si128(vmax);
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
                    let a = _mm256_loadu_si256(ar.add(x).cast());
                    let b = _mm256_loadu_si256(br.add(x).cast());
                    let lo = _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), ones256), vrnd), vsh);
                    let hi = _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), ones256), vrnd), vsh);
                    let cl = _mm256_min_epi32(_mm256_max_epi32(lo, zero), vmax);
                    let ch = _mm256_min_epi32(_mm256_max_epi32(hi, zero), vmax);
                    _mm256_storeu_si256(dr.add(x).cast(), _mm256_packus_epi32(cl, ch));
                    x += 16;
                }
                if x + 8 <= bw {
                    let a = _mm_loadu_si128(ar.add(x).cast());
                    let b = _mm_loadu_si128(br.add(x).cast());
                    let lo = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a, b), ones128), vrnd128), vsh);
                    let hi = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(a, b), ones128), vrnd128), vsh);
                    let cl = _mm_min_epi32(_mm_max_epi32(lo, zero128), vmax128);
                    let ch = _mm_min_epi32(_mm_max_epi32(hi, zero128), vmax128);
                    _mm_storeu_si128(dr.add(x).cast(), _mm_packus_epi32(cl, ch));
                    x += 8;
                }
                if x + 4 <= bw {
                    let a = _mm_loadl_epi64(ar.add(x).cast());
                    let b = _mm_loadl_epi64(br.add(x).cast());
                    let lo = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a, b), ones128), vrnd128), vsh);
                    let cl = _mm_min_epi32(_mm_max_epi32(lo, zero128), vmax128);
                    _mm_storel_epi64(dr.add(x).cast(), _mm_packus_epi32(cl, cl));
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
    } else if f.bi {
        // Weighted bi-prediction: `((a * w0 + b * w1 + rnd) >> sh).clamp(0, maxv)` via 16-wide `vpmaddwd`!
        let ((w0, o0), (w1, o1)) = (f.p[0], f.p[1]);
        let (rnd, sh) = ((o0 + o1 + 1) << f.log2wd, f.log2wd + 1);
        let wp = ((w0 as i16 as u16 as u32) | ((w1 as i16 as u16 as u32) << 16)) as i32;
        let vw256 = _mm256_set1_epi32(wp);
        let vw128 = _mm256_castsi256_si128(vw256);
        let vrnd256 = _mm256_set1_epi32(rnd);
        let vrnd128 = _mm256_castsi256_si128(vrnd256);
        let zero256 = _mm256_setzero_si256();
        let zero128 = _mm_setzero_si128();
        let vmax256 = _mm256_set1_epi32(maxv);
        let vmax128 = _mm256_castsi256_si128(vmax256);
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
                let a = _mm256_loadu_si256(ar.add(x).cast());
                let b = _mm256_loadu_si256(br.add(x).cast());
                let lo = _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), vw256), vrnd256), vsh);
                let hi = _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), vw256), vrnd256), vsh);
                let cl = _mm256_min_epi32(_mm256_max_epi32(lo, zero256), vmax256);
                let ch = _mm256_min_epi32(_mm256_max_epi32(hi, zero256), vmax256);
                // `unpacklo`=[0..4|8..12], `unpackhi`=[4..8|12..16] -> `packus_epi32(cl, ch)`=[0..16] linearly!
                _mm256_storeu_si256(dr.add(x).cast(), _mm256_packus_epi32(cl, ch));
                x += 16;
            }
            if x + 8 <= bw {
                let a = _mm_loadu_si128(ar.add(x).cast());
                let b = _mm_loadu_si128(br.add(x).cast());
                let lo = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a, b), vw128), vrnd128), vsh);
                let hi = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(a, b), vw128), vrnd128), vsh);
                let cl = _mm_min_epi32(_mm_max_epi32(lo, zero128), vmax128);
                let ch = _mm_min_epi32(_mm_max_epi32(hi, zero128), vmax128);
                _mm_storeu_si128(dr.add(x).cast(), _mm_packus_epi32(cl, ch));
                x += 8;
            }
            if x + 4 <= bw {
                let a = _mm_loadl_epi64(ar.add(x).cast());
                let b = _mm_loadl_epi64(br.add(x).cast());
                let lo = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a, b), vw128), vrnd128), vsh);
                let cl = _mm_min_epi32(_mm_max_epi32(lo, zero128), vmax128);
                _mm_storel_epi64(dr.add(x).cast(), _mm_packus_epi32(cl, cl));
                x += 4;
            }
            while x < bw {
                *dr.add(x) = ((*ar.add(x) as i32 * w0 + *br.add(x) as i32 * w1 + rnd) >> sh).clamp(0, maxv) as u16;
                x += 1;
            }
        }
        return;
    }
    finish_impl(dst, f, p0, p1)
}

/// Explicit AVX2 `finish` directly into 8-bit `u8` destination (`vpmaddwd` + `_mm_packus_epi16`).
///
/// SAFETY: caller verified AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn finish_u8_avx2(dst: &mut [u8], f: &Finish, p0: &[i16], p1: &[i16]) {
    use std::arch::x86_64::*;

    let (bw, bh, stride) = (f.bw, f.bh, f.stride);
    if !f.wt {
        if !f.bi {
            // Unweighted uni-pred 8-bit: `((a + 32) >> 6).clamp(0, 255) as u8`.
            let src = if f.l0 == 0 { p0 } else { p1 };
            let vrnd256 = _mm256_set1_epi16(32);
            let vrnd128 = _mm_set1_epi16(32);
            let dp = dst.as_mut_ptr();
            let sp = src.as_ptr();
            for yy in 0..bh {
                let dr = dp.add(yy * stride);
                let sr = sp.add(yy * bw);
                let mut x = 0usize;
                while x + 16 <= bw {
                    let v = _mm256_srai_epi16::<6>(_mm256_add_epi16(_mm256_loadu_si256(sr.add(x).cast()), vrnd256));
                    let p8 = _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                    _mm_storeu_si128(dr.add(x).cast(), p8);
                    x += 16;
                }
                if x + 8 <= bw {
                    let v = _mm_srai_epi16::<6>(_mm_add_epi16(_mm_loadu_si128(sr.add(x).cast()), vrnd128));
                    _mm_storel_epi64(dr.add(x).cast(), _mm_packus_epi16(v, v));
                    x += 8;
                }
                if x + 4 <= bw {
                    let v = _mm_srai_epi16::<6>(_mm_add_epi16(_mm_loadl_epi64(sr.add(x).cast()), vrnd128));
                    dr.add(x).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(v, v)));
                    x += 4;
                }
                while x < bw {
                    *dr.add(x) = ((*sr.add(x) as i32 + 32) >> 6).clamp(0, 255) as u8;
                    x += 1;
                }
            }
            return;
        } else {
            // Unweighted bi-pred 8-bit: `((a + b + 64) >> 7).clamp(0, 255) as u8` via 16-wide `vpmaddwd(..., 1)`.
            let ones256 = _mm256_set1_epi16(1);
            let ones128 = _mm_set1_epi16(1);
            let vrnd256 = _mm256_set1_epi32(64);
            let vrnd128 = _mm_set1_epi32(64);
            let dp = dst.as_mut_ptr();
            let ap = p0.as_ptr();
            let bp = p1.as_ptr();
            for yy in 0..bh {
                let dr = dp.add(yy * stride);
                let ar = ap.add(yy * bw);
                let br = bp.add(yy * bw);
                let mut x = 0usize;
                while x + 16 <= bw {
                    let a = _mm256_loadu_si256(ar.add(x).cast());
                    let b = _mm256_loadu_si256(br.add(x).cast());
                    let lo = _mm256_srai_epi32::<7>(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), ones256), vrnd256));
                    let hi = _mm256_srai_epi32::<7>(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), ones256), vrnd256));
                    let p16 = _mm256_packs_epi32(lo, hi);
                    let p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
                    _mm_storeu_si128(dr.add(x).cast(), p8);
                    x += 16;
                }
                if x + 8 <= bw {
                    let a = _mm_loadu_si128(ar.add(x).cast());
                    let b = _mm_loadu_si128(br.add(x).cast());
                    let lo = _mm_srai_epi32::<7>(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a, b), ones128), vrnd128));
                    let hi = _mm_srai_epi32::<7>(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(a, b), ones128), vrnd128));
                    let p16 = _mm_packs_epi32(lo, hi);
                    _mm_storel_epi64(dr.add(x).cast(), _mm_packus_epi16(p16, p16));
                    x += 8;
                }
                if x + 4 <= bw {
                    let a = _mm_loadl_epi64(ar.add(x).cast());
                    let b = _mm_loadl_epi64(br.add(x).cast());
                    let lo = _mm_srai_epi32::<7>(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a, b), ones128), vrnd128));
                    let p16 = _mm_packs_epi32(lo, lo);
                    dr.add(x).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(p16, p16)));
                    x += 4;
                }
                while x < bw {
                    *dr.add(x) = ((*ar.add(x) as i32 + *br.add(x) as i32 + 64) >> 7).clamp(0, 255) as u8;
                    x += 1;
                }
            }
            return;
        }
    } else if !f.bi && f.log2wd >= 1 {
        let src = if f.l0 == 0 { p0 } else { p1 };
        let (w0, o0) = f.p[0];
        let (rnd, sh) = (1i32 << (f.log2wd - 1), f.log2wd);
        let vw0 = _mm256_set1_epi32(w0);
        let vo0 = _mm256_set1_epi32(o0);
        let vrnd = _mm256_set1_epi32(rnd);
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
                let p16 = _mm_packs_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r));
                _mm_storel_epi64(dr.add(x).cast(), _mm_packus_epi16(p16, p16));
                x += 8;
            }
            if x + 4 <= bw {
                let a = _mm_cvtepi16_epi32(_mm_loadl_epi64(sr.add(x).cast()));
                let r = _mm_add_epi32(_mm_sra_epi32(_mm_add_epi32(_mm_mullo_epi32(a, _mm256_castsi256_si128(vw0)), _mm256_castsi256_si128(vrnd)), vsh), _mm256_castsi256_si128(vo0));
                let p16 = _mm_packs_epi32(r, r);
                dr.add(x).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(p16, p16)));
                x += 4;
            }
            while x < bw {
                *dr.add(x) = (((*sr.add(x) as i32 * w0 + rnd) >> sh) + o0).clamp(0, 255) as u8;
                x += 1;
            }
        }
        return;
    } else if f.bi {
        let ((w0, o0), (w1, o1)) = (f.p[0], f.p[1]);
        let (rnd, sh) = ((o0 + o1 + 1) << f.log2wd, f.log2wd + 1);
        let wp = ((w0 as i16 as u16 as u32) | ((w1 as i16 as u16 as u32) << 16)) as i32;
        let vw256 = _mm256_set1_epi32(wp);
        let vw128 = _mm256_castsi256_si128(vw256);
        let vrnd256 = _mm256_set1_epi32(rnd);
        let vrnd128 = _mm256_castsi256_si128(vrnd256);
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
                let a = _mm256_loadu_si256(ar.add(x).cast());
                let b = _mm256_loadu_si256(br.add(x).cast());
                let lo = _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), vw256), vrnd256), vsh);
                let hi = _mm256_sra_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), vw256), vrnd256), vsh);
                let p16 = _mm256_packs_epi32(lo, hi);
                let p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
                _mm_storeu_si128(dr.add(x).cast(), p8);
                x += 16;
            }
            if x + 8 <= bw {
                let a = _mm_loadu_si128(ar.add(x).cast());
                let b = _mm_loadu_si128(br.add(x).cast());
                let lo = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a, b), vw128), vrnd128), vsh);
                let hi = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(a, b), vw128), vrnd128), vsh);
                let p16 = _mm_packs_epi32(lo, hi);
                _mm_storel_epi64(dr.add(x).cast(), _mm_packus_epi16(p16, p16));
                x += 8;
            }
            if x + 4 <= bw {
                let a = _mm_loadl_epi64(ar.add(x).cast());
                let b = _mm_loadl_epi64(br.add(x).cast());
                let lo = _mm_sra_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(a, b), vw128), vrnd128), vsh);
                let p16 = _mm_packs_epi32(lo, lo);
                dr.add(x).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(p16, p16)));
                x += 4;
            }
            while x < bw {
                *dr.add(x) = ((*ar.add(x) as i32 * w0 + *br.add(x) as i32 * w1 + rnd) >> sh).clamp(0, 255) as u8;
                x += 1;
            }
        }
        return;
    }
    finish_u8_impl(dst, f, p0, p1)
}

#[inline(always)]
fn finish_u8_impl(dst: &mut [u8], f: &Finish, p0: &[i16], p1: &[i16]) {
    let bw = f.bw;
    if f.bi {
        if f.wt {
            let ((w0, o0), (w1, o1)) = (f.p[0], f.p[1]);
            let (rnd, sh) = ((o0 + o1 + 1) << f.log2wd, f.log2wd + 1);
            for yy in 0..f.bh {
                let d = &mut dst[yy * f.stride..yy * f.stride + bw];
                let a = &p0[yy * bw..yy * bw + bw];
                let b = &p1[yy * bw..yy * bw + bw];
                for ((d, &a), &b) in d.iter_mut().zip(a).zip(b) {
                    *d = ((a as i32 * w0 + b as i32 * w1 + rnd) >> sh).clamp(0, 255) as u8;
                }
            }
        } else {
            for yy in 0..f.bh {
                let d = &mut dst[yy * f.stride..yy * f.stride + bw];
                let a = &p0[yy * bw..yy * bw + bw];
                let b = &p1[yy * bw..yy * bw + bw];
                for ((d, &a), &b) in d.iter_mut().zip(a).zip(b) {
                    *d = ((a as i32 + b as i32 + 64) >> 7).clamp(0, 255) as u8;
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
                        *d = (((a as i32 * w0 + rnd) >> sh) + o0).clamp(0, 255) as u8;
                    }
                }
            } else {
                for yy in 0..f.bh {
                    let d = &mut dst[yy * f.stride..yy * f.stride + bw];
                    let one = &src[yy * bw..yy * bw + bw];
                    for (d, &a) in d.iter_mut().zip(one) {
                        *d = (a as i32 * w0 + o0).clamp(0, 255) as u8;
                    }
                }
            }
        } else {
            for yy in 0..f.bh {
                let d = &mut dst[yy * f.stride..yy * f.stride + bw];
                let one = &src[yy * bw..yy * bw + bw];
                for (d, &a) in d.iter_mut().zip(one) {
                    *d = ((a as i32 + 32) >> 6).clamp(0, 255) as u8;
                }
            }
        }
    }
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

/// The horizontal filter, by AVX2 or NEON where `SIMD` says so.
#[inline(always)]
fn h_pass<const T: usize, const SIMD: bool>(s: &[u16], ss: usize, c: &[i8; T], bw: usize, rows: usize, shift: i32, out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SIMD is only set by the AVX2 entry points, which run after detecting AVX2
    let xs = if SIMD { unsafe { x86::filter_h::<T>(s, ss, c, bw, rows, shift, out) } } else { 0 };
    #[cfg(target_arch = "aarch64")]
    let xs = if SIMD { super::neon::filter(s, ss, 1, c, bw, rows, shift, out) } else { 0 };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let xs = 0;
    if xs < bw {
        filter_h::<T>(s, ss, c, bw, rows, shift, out, xs);
    }
}

/// The sample types the vertical filter reads.
#[cfg(target_arch = "aarch64")]
trait Taps: Into<i32> + super::neon::Sample {}
#[cfg(target_arch = "aarch64")]
impl<S: Into<i32> + super::neon::Sample> Taps for S {}
#[cfg(not(target_arch = "aarch64"))]
trait Taps: Into<i32> + Copy {}
#[cfg(not(target_arch = "aarch64"))]
impl<S: Into<i32> + Copy> Taps for S {}

/// The vertical filter, by AVX2 or NEON where `SIMD` says so.
#[inline(always)]
fn v_pass<const T: usize, const SIMD: bool, S: Taps>(s: &[S], ss: usize, c: &[i8; T], bw: usize, bh: usize, shift: i32, out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SIMD is only set by the AVX2 entry points, which run after detecting AVX2
    let xs = if SIMD { unsafe { x86::filter_v::<T, S>(s, ss, c, bw, bh, shift, out) } } else { 0 };
    #[cfg(target_arch = "aarch64")]
    let xs = if SIMD { super::neon::filter(s, ss, ss, c, bw, bh, shift, out) } else { 0 };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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
            #[cfg(target_arch = "x86_64")]
            if SIMD && bw >= 4 {
                // SAFETY: SIMD is only set by AVX2 entry points; bounds verified by slicing below.
                unsafe { x86::shift_copy(s, ss, bw, bh, shift3, out) };
                return;
            }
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
        fn $name(src: &[u16], pw: usize, ph: usize, ix: i32, iy: i32, cx: Option<&[i8; $t]>, cy: Option<&[i8; $t]>, bw: usize, bh: usize, bd: u32, out: &mut [i16], pad: &mut [u16], tmp: &mut [i16], has_avx2: bool) {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                // SAFETY: caller verified AVX2.
                return unsafe { $avx2(src, pw, ph, ix, iy, cx, cy, bw, bh, bd, out, pad, tmp) };
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = has_avx2;
            interpolate_impl::<$t, { cfg!(target_arch = "aarch64") }>(src, pw, ph, ix, iy, cx, cy, bw, bh, bd, out, pad, tmp)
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

/// Direct unweighted uni-prediction interpolation for `u16` (8/10/12-bit): writes final clamped
/// pixels straight into `dst` (stride `dst_stride`) without touching `pred[0]` or `finish()`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn interpolate_put_u16_impl<const T: usize, const SIMD: bool>(
    src: &[u16],
    pw: usize,
    ph: usize,
    ix: i32,
    iy: i32,
    cx: Option<&[i8; T]>,
    cy: Option<&[i8; T]>,
    bw: usize,
    bh: usize,
    bd: u32,
    dst: &mut [u16],
    dst_stride: usize,
    pad: &mut [u16],
    tmp: &mut [i16],
) {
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
    let maxv = (1i32 << bd) - 1;
    let shift1 = (bd as i32 - 8).min(4);
    match (cx, cy) {
        (None, None) => {
            #[cfg(target_arch = "x86_64")]
            if SIMD {
                unsafe { x86::copy_block(dst, dst_stride, s, ss, bw, bh) };
                return;
            }
            copy_block_scalar(dst, dst_stride, s, ss, bw, bh);
        }
        (Some(cx), None) => {
            // Exact bit-exact identity for bd in 8..=12: ((sum >> (bd-8)) + (1 << (13-bd))) >> (14-bd) == (sum + 32) >> 6.
            #[cfg(target_arch = "x86_64")]
            let xs = if SIMD { unsafe { x86::filter_h_put_u16::<T>(s, ss, cx, bw, bh, maxv, dst, dst_stride) } } else { 0 };
            #[cfg(target_arch = "aarch64")]
            let xs = if SIMD { super::neon::filter_put(s, ss, 1, cx, bw, bh, 6, maxv, dst, dst_stride) } else { 0 };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let xs = 0;
            if xs < bw {
                for y in 0..bh {
                    let row = &s[y * ss..y * ss + bw + T - 1];
                    let d = &mut dst[y * dst_stride..y * dst_stride + bw];
                    for x in xs..bw {
                        let mut sum = 0i32;
                        for k in 0..T {
                            sum += cx[k] as i32 * row[x + k] as i32;
                        }
                        d[x] = ((sum + 32) >> 6).clamp(0, maxv) as u16;
                    }
                }
            }
        }
        (None, Some(cy)) => {
            #[cfg(target_arch = "x86_64")]
            let xs = if SIMD { unsafe { x86::filter_v_put_u16::<T, u16>(s, ss, cy, bw, bh, 32, 6, maxv, dst, dst_stride) } } else { 0 };
            #[cfg(target_arch = "aarch64")]
            let xs = if SIMD { super::neon::filter_put(s, ss, ss, cy, bw, bh, 6, maxv, dst, dst_stride) } else { 0 };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let xs = 0;
            if xs < bw {
                for y in 0..bh {
                    let d = &mut dst[y * dst_stride..y * dst_stride + bw];
                    for x in xs..bw {
                        let mut sum = 0i32;
                        for k in 0..T {
                            sum += cy[k] as i32 * s[(y + k) * ss + x] as i32;
                        }
                        d[x] = ((sum + 32) >> 6).clamp(0, maxv) as u16;
                    }
                }
            }
        }
        (Some(cx), Some(cy)) => {
            h_pass::<T, SIMD>(s, ss, cx, bw, phgt, shift1, tmp);
            let sh = 20 - bd as i32;
            let rnd = 1i32 << (sh - 1);
            #[cfg(target_arch = "x86_64")]
            let xs = if SIMD { unsafe { x86::filter_v_put_u16::<T, i16>(tmp, bw, cy, bw, bh, rnd, sh, maxv, dst, dst_stride) } } else { 0 };
            #[cfg(target_arch = "aarch64")]
            let xs = if SIMD { super::neon::filter_put(tmp, bw, bw, cy, bw, bh, sh, maxv, dst, dst_stride) } else { 0 };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let xs = 0;
            if xs < bw {
                for y in 0..bh {
                    let d = &mut dst[y * dst_stride..y * dst_stride + bw];
                    for x in xs..bw {
                        let mut sum = 0i32;
                        for k in 0..T {
                            sum += cy[k] as i32 * tmp[(y + k) * bw + x] as i32;
                        }
                        d[x] = ((sum + rnd) >> sh).clamp(0, maxv) as u16;
                    }
                }
            }
        }
    }
}

macro_rules! interpolate_put_u16_fn {
    ($name:ident, $avx2:ident, $t:literal) => {
        #[allow(clippy::too_many_arguments)]
        fn $name(src: &[u16], pw: usize, ph: usize, ix: i32, iy: i32, cx: Option<&[i8; $t]>, cy: Option<&[i8; $t]>, bw: usize, bh: usize, bd: u32, dst: &mut [u16], dst_stride: usize, pad: &mut [u16], tmp: &mut [i16], has_avx2: bool) {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                return unsafe { $avx2(src, pw, ph, ix, iy, cx, cy, bw, bh, bd, dst, dst_stride, pad, tmp) };
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = has_avx2;
            interpolate_put_u16_impl::<$t, { cfg!(target_arch = "aarch64") }>(src, pw, ph, ix, iy, cx, cy, bw, bh, bd, dst, dst_stride, pad, tmp)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $avx2(src: &[u16], pw: usize, ph: usize, ix: i32, iy: i32, cx: Option<&[i8; $t]>, cy: Option<&[i8; $t]>, bw: usize, bh: usize, bd: u32, dst: &mut [u16], dst_stride: usize, pad: &mut [u16], tmp: &mut [i16]) {
            interpolate_put_u16_impl::<$t, true>(src, pw, ph, ix, iy, cx, cy, bw, bh, bd, dst, dst_stride, pad, tmp)
        }
    };
}

interpolate_put_u16_fn!(interpolate8_put_u16, interpolate8_put_u16_avx2, 8);
interpolate_put_u16_fn!(interpolate4_put_u16, interpolate4_put_u16_avx2, 4);

/// Helper to prepare either a direct `&[u8]` slice or edge-clamped `pad8` window for 8-bit MC.
#[inline(always)]
fn prepare_src_u8<'a, const T: usize>(
    src: &'a [u8],
    pw: usize,
    ph: usize,
    ix: i32,
    iy: i32,
    has_cx: bool,
    has_cy: bool,
    bw: usize,
    bh: usize,
    pad8: &'a mut [u8],
) -> (&'a [u8], usize, usize) {
    let before = (T / 2 - 1) as i32;
    let (pwid, phgt) = (bw + has_cx as usize * (T - 1), bh + has_cy as usize * (T - 1));
    let (x0, y0) = (ix - has_cx as i32 * before, iy - has_cy as i32 * before);
    if x0 >= 0 && y0 >= 0 && x0 as usize + pwid <= pw && y0 as usize + phgt <= ph {
        (&src[y0 as usize * pw + x0 as usize..], pw, phgt)
    } else {
        let start = x0.clamp(0, pw as i32) as usize;
        let end = (x0 + pwid as i32).clamp(0, pw as i32) as usize;
        let left = (-x0).clamp(0, pwid as i32) as usize;
        for (r, padded) in pad8[..pwid * phgt].chunks_exact_mut(pwid).enumerate() {
            let sy = (y0 + r as i32).clamp(0, ph as i32 - 1) as usize;
            let row = &src[sy * pw..sy * pw + pw];
            let (prefix, rest) = padded.split_at_mut(left);
            let (valid, suffix) = rest.split_at_mut(end - start);
            prefix.fill(row[0]);
            valid.copy_from_slice(&row[start..end]);
            suffix.fill(row[pw - 1]);
        }
        (&pad8[..pwid * phgt], pwid, phgt)
    }
}

/// 8-bit `u8 -> i16` interpolation (14-bit intermediate for bi-pred or weighted pred).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn interpolate_u8_impl<const T: usize, const SIMD: bool>(
    src: &[u8],
    pw: usize,
    ph: usize,
    ix: i32,
    iy: i32,
    cx: Option<&[i8; T]>,
    cy: Option<&[i8; T]>,
    bw: usize,
    bh: usize,
    out: &mut [i16],
    pad8: &mut [u8],
    tmp: &mut [i16],
) {
    let (s, ss, phgt) = prepare_src_u8::<T>(src, pw, ph, ix, iy, cx.is_some(), cy.is_some(), bw, bh, pad8);
    match (cx, cy) {
        (None, None) => {
            #[cfg(target_arch = "x86_64")]
            if SIMD && bw >= 4 {
                unsafe { x86::shift_copy_u8(s, ss, bw, bh, out) };
                return;
            }
            for y in 0..bh {
                let row = &s[y * ss..y * ss + bw];
                for (o, &v) in out[y * bw..y * bw + bw].iter_mut().zip(row) {
                    *o = (v as i16) << 6;
                }
            }
        }
        (Some(cx), None) => {
            #[cfg(target_arch = "x86_64")]
            let xs = if SIMD { unsafe { x86::filter_h_u8_to_i16::<T>(s, ss, cx, bw, bh, out) } } else { 0 };
            #[cfg(target_arch = "aarch64")]
            let xs = if SIMD { super::neon::filter(s, ss, 1, cx, bw, bh, 0, out) } else { 0 };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let xs = 0;
            if xs < bw {
                for y in 0..bh {
                    let row = &s[y * ss..y * ss + bw + T - 1];
                    let o = &mut out[y * bw..y * bw + bw];
                    for x in xs..bw {
                        let mut sum = 0i32;
                        for k in 0..T {
                            sum += cx[k] as i32 * row[x + k] as i32;
                        }
                        o[x] = sum as i16;
                    }
                }
            }
        }
        (None, Some(cy)) => {
            #[cfg(target_arch = "x86_64")]
            let xs = if SIMD { unsafe { x86::filter_v_u8_to_i16::<T>(s, ss, cy, bw, bh, out) } } else { 0 };
            #[cfg(target_arch = "aarch64")]
            let xs = if SIMD { super::neon::filter(s, ss, ss, cy, bw, bh, 0, out) } else { 0 };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let xs = 0;
            if xs < bw {
                for y in 0..bh {
                    let o = &mut out[y * bw..y * bw + bw];
                    for x in xs..bw {
                        let mut sum = 0i32;
                        for k in 0..T {
                            sum += cy[k] as i32 * s[(y + k) * ss + x] as i32;
                        }
                        o[x] = sum as i16;
                    }
                }
            }
        }
        (Some(cx), Some(cy)) => {
            #[cfg(target_arch = "x86_64")]
            let xs_h = if SIMD { unsafe { x86::filter_h_u8_to_i16::<T>(s, ss, cx, bw, phgt, tmp) } } else { 0 };
            #[cfg(target_arch = "aarch64")]
            let xs_h = if SIMD { super::neon::filter(s, ss, 1, cx, bw, phgt, 0, tmp) } else { 0 };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let xs_h = 0;
            if xs_h < bw {
                for y in 0..phgt {
                    let row = &s[y * ss..y * ss + bw + T - 1];
                    let o = &mut tmp[y * bw..y * bw + bw];
                    for x in xs_h..bw {
                        let mut sum = 0i32;
                        for k in 0..T {
                            sum += cx[k] as i32 * row[x + k] as i32;
                        }
                        o[x] = sum as i16;
                    }
                }
            }
            v_pass::<T, SIMD, i16>(tmp, bw, cy, bw, bh, 6, out);
        }
    }
}

/// 8-bit direct unweighted uni-prediction `u8 -> u8` (32-wide `vpmaddubsw` for 1D, 16-wide
/// `vpmaddwd` + `packuswb` for 2D; writes straight into `dst` with zero intermediate `pred[0]`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn interpolate_u8_put_impl<const T: usize, const SIMD: bool>(
    src: &[u8],
    pw: usize,
    ph: usize,
    ix: i32,
    iy: i32,
    cx: Option<&[i8; T]>,
    cy: Option<&[i8; T]>,
    bw: usize,
    bh: usize,
    dst: &mut [u8],
    dst_stride: usize,
    pad8: &mut [u8],
    tmp: &mut [i16],
) {
    let (s, ss, phgt) = prepare_src_u8::<T>(src, pw, ph, ix, iy, cx.is_some(), cy.is_some(), bw, bh, pad8);
    match (cx, cy) {
        (None, None) => {
            #[cfg(target_arch = "x86_64")]
            if SIMD {
                unsafe { x86::copy_block_u8(dst, dst_stride, s, ss, bw, bh) };
                return;
            }
            copy_block_u8_scalar(dst, dst_stride, s, ss, bw, bh);
        }
        (Some(cx), None) => {
            #[cfg(target_arch = "x86_64")]
            let xs = if SIMD { unsafe { x86::filter_h_u8_put::<T>(s, ss, cx, bw, bh, dst, dst_stride) } } else { 0 };
            #[cfg(target_arch = "aarch64")]
            let xs = if SIMD { super::neon::filter_put(s, ss, 1, cx, bw, bh, 6, 255, dst, dst_stride) } else { 0 };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let xs = 0;
            if xs < bw {
                for y in 0..bh {
                    let row = &s[y * ss..y * ss + bw + T - 1];
                    let d = &mut dst[y * dst_stride..y * dst_stride + bw];
                    for x in xs..bw {
                        let mut sum = 0i32;
                        for k in 0..T {
                            sum += cx[k] as i32 * row[x + k] as i32;
                        }
                        d[x] = ((sum + 32) >> 6).clamp(0, 255) as u8;
                    }
                }
            }
        }
        (None, Some(cy)) => {
            #[cfg(target_arch = "x86_64")]
            let xs = if SIMD { unsafe { x86::filter_v_u8_put::<T>(s, ss, cy, bw, bh, dst, dst_stride) } } else { 0 };
            #[cfg(target_arch = "aarch64")]
            let xs = if SIMD { super::neon::filter_put(s, ss, ss, cy, bw, bh, 6, 255, dst, dst_stride) } else { 0 };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let xs = 0;
            if xs < bw {
                for y in 0..bh {
                    let d = &mut dst[y * dst_stride..y * dst_stride + bw];
                    for x in xs..bw {
                        let mut sum = 0i32;
                        for k in 0..T {
                            sum += cy[k] as i32 * s[(y + k) * ss + x] as i32;
                        }
                        d[x] = ((sum + 32) >> 6).clamp(0, 255) as u8;
                    }
                }
            }
        }
        (Some(cx), Some(cy)) => {
            #[cfg(target_arch = "x86_64")]
            let xs_h = if SIMD { unsafe { x86::filter_h_u8_to_i16::<T>(s, ss, cx, bw, phgt, tmp) } } else { 0 };
            #[cfg(target_arch = "aarch64")]
            let xs_h = if SIMD { super::neon::filter(s, ss, 1, cx, bw, phgt, 0, tmp) } else { 0 };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let xs_h = 0;
            if xs_h < bw {
                for y in 0..phgt {
                    let row = &s[y * ss..y * ss + bw + T - 1];
                    let o = &mut tmp[y * bw..y * bw + bw];
                    for x in xs_h..bw {
                        let mut sum = 0i32;
                        for k in 0..T {
                            sum += cx[k] as i32 * row[x + k] as i32;
                        }
                        o[x] = sum as i16;
                    }
                }
            }
            #[cfg(target_arch = "x86_64")]
            let xs_v = if SIMD { unsafe { x86::filter_v_i16_put_u8::<T>(tmp, bw, cy, bw, bh, dst, dst_stride) } } else { 0 };
            #[cfg(target_arch = "aarch64")]
            let xs_v = if SIMD { super::neon::filter_put(tmp, bw, bw, cy, bw, bh, 12, 255, dst, dst_stride) } else { 0 };
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            let xs_v = 0;
            if xs_v < bw {
                for y in 0..bh {
                    let d = &mut dst[y * dst_stride..y * dst_stride + bw];
                    for x in xs_v..bw {
                        let mut sum = 0i32;
                        for k in 0..T {
                            sum += cy[k] as i32 * tmp[(y + k) * bw + x] as i32;
                        }
                        d[x] = ((sum + 2048) >> 12).clamp(0, 255) as u8;
                    }
                }
            }
        }
    }
}

macro_rules! interpolate_u8_fn {
    ($name:ident, $avx2:ident, $put:ident, $put_avx2:ident, $t:literal) => {
        #[allow(clippy::too_many_arguments)]
        fn $name(src: &[u8], pw: usize, ph: usize, ix: i32, iy: i32, cx: Option<&[i8; $t]>, cy: Option<&[i8; $t]>, bw: usize, bh: usize, out: &mut [i16], pad8: &mut [u8], tmp: &mut [i16], has_avx2: bool) {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                return unsafe { $avx2(src, pw, ph, ix, iy, cx, cy, bw, bh, out, pad8, tmp) };
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = has_avx2;
            interpolate_u8_impl::<$t, { cfg!(target_arch = "aarch64") }>(src, pw, ph, ix, iy, cx, cy, bw, bh, out, pad8, tmp)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $avx2(src: &[u8], pw: usize, ph: usize, ix: i32, iy: i32, cx: Option<&[i8; $t]>, cy: Option<&[i8; $t]>, bw: usize, bh: usize, out: &mut [i16], pad8: &mut [u8], tmp: &mut [i16]) {
            interpolate_u8_impl::<$t, true>(src, pw, ph, ix, iy, cx, cy, bw, bh, out, pad8, tmp)
        }

        #[allow(clippy::too_many_arguments)]
        fn $put(src: &[u8], pw: usize, ph: usize, ix: i32, iy: i32, cx: Option<&[i8; $t]>, cy: Option<&[i8; $t]>, bw: usize, bh: usize, dst: &mut [u8], dst_stride: usize, pad8: &mut [u8], tmp: &mut [i16], has_avx2: bool) {
            #[cfg(target_arch = "x86_64")]
            if has_avx2 {
                return unsafe { $put_avx2(src, pw, ph, ix, iy, cx, cy, bw, bh, dst, dst_stride, pad8, tmp) };
            }
            #[cfg(not(target_arch = "x86_64"))]
            let _ = has_avx2;
            interpolate_u8_put_impl::<$t, { cfg!(target_arch = "aarch64") }>(src, pw, ph, ix, iy, cx, cy, bw, bh, dst, dst_stride, pad8, tmp)
        }

        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $put_avx2(src: &[u8], pw: usize, ph: usize, ix: i32, iy: i32, cx: Option<&[i8; $t]>, cy: Option<&[i8; $t]>, bw: usize, bh: usize, dst: &mut [u8], dst_stride: usize, pad8: &mut [u8], tmp: &mut [i16]) {
            interpolate_u8_put_impl::<$t, true>(src, pw, ph, ix, iy, cx, cy, bw, bh, dst, dst_stride, pad8, tmp)
        }
    };
}

interpolate_u8_fn!(interpolate8_u8, interpolate8_u8_avx2, interpolate8_u8_put, interpolate8_u8_put_avx2, 8);
interpolate_u8_fn!(interpolate4_u8, interpolate4_u8_avx2, interpolate4_u8_put, interpolate4_u8_put_avx2, 4);

/// Luma sample interpolation (8.5.3.3.3.1).
#[allow(clippy::too_many_arguments)]
fn luma_mc_with_avx2(src: &[u16], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], bw: usize, bh: usize, bd: u32, out: &mut [i16], pad: &mut [u16], tmp: &mut [i16], has_avx2: bool) {
    let (fx, fy) = ((mv[0] & 3) as usize, (mv[1] & 3) as usize);
    let (ix, iy) = (bx + (mv[0] >> 2) as i32, by + (mv[1] >> 2) as i32);
    interpolate8(src, pw, ph, ix, iy, if fx != 0 { Some(&QPEL_FILTERS[fx]) } else { None }, if fy != 0 { Some(&QPEL_FILTERS[fy]) } else { None }, bw, bh, bd, out, pad, tmp, has_avx2);
}

#[allow(clippy::too_many_arguments)]
fn luma_mc_put_u16(src: &[u16], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], bw: usize, bh: usize, bd: u32, dst: &mut [u16], dst_stride: usize, pad: &mut [u16], tmp: &mut [i16], has_avx2: bool) {
    let (fx, fy) = ((mv[0] & 3) as usize, (mv[1] & 3) as usize);
    let (ix, iy) = (bx + (mv[0] >> 2) as i32, by + (mv[1] >> 2) as i32);
    interpolate8_put_u16(src, pw, ph, ix, iy, if fx != 0 { Some(&QPEL_FILTERS[fx]) } else { None }, if fy != 0 { Some(&QPEL_FILTERS[fy]) } else { None }, bw, bh, bd, dst, dst_stride, pad, tmp, has_avx2);
}

#[allow(clippy::too_many_arguments)]
fn luma_mc_u8_with(src: &[u8], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], bw: usize, bh: usize, out: &mut [i16], pad8: &mut [u8], tmp: &mut [i16], has_avx2: bool) {
    let (fx, fy) = ((mv[0] & 3) as usize, (mv[1] & 3) as usize);
    let (ix, iy) = (bx + (mv[0] >> 2) as i32, by + (mv[1] >> 2) as i32);
    interpolate8_u8(src, pw, ph, ix, iy, if fx != 0 { Some(&QPEL_FILTERS[fx]) } else { None }, if fy != 0 { Some(&QPEL_FILTERS[fy]) } else { None }, bw, bh, out, pad8, tmp, has_avx2);
}

#[allow(clippy::too_many_arguments)]
fn luma_mc_u8_put(src: &[u8], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], bw: usize, bh: usize, dst: &mut [u8], dst_stride: usize, pad8: &mut [u8], tmp: &mut [i16], has_avx2: bool) {
    let (fx, fy) = ((mv[0] & 3) as usize, (mv[1] & 3) as usize);
    let (ix, iy) = (bx + (mv[0] >> 2) as i32, by + (mv[1] >> 2) as i32);
    interpolate8_u8_put(src, pw, ph, ix, iy, if fx != 0 { Some(&QPEL_FILTERS[fx]) } else { None }, if fy != 0 { Some(&QPEL_FILTERS[fy]) } else { None }, bw, bh, dst, dst_stride, pad8, tmp, has_avx2);
}

/// Chroma sample interpolation (8.5.3.3.3.2). The luma vector is in quarter samples, so it is in
/// eighths of a chroma sample along a subsampled axis and in quarters (taken as even eighths) along a full one.
#[allow(clippy::too_many_arguments)]
fn chroma_mc_with_avx2(src: &[u16], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], (sx, sy): (usize, usize), bw: usize, bh: usize, bd: u32, out: &mut [i16], pad: &mut [u16], tmp: &mut [i16], has_avx2: bool) {
    let split = |v: i16, s: usize| -> (i32, usize) {
        if s == 1 {
            ((v >> 3) as i32, (v & 7) as usize)
        } else {
            ((v >> 2) as i32, ((v & 3) << 1) as usize)
        }
    };
    let ((dx, fx), (dy, fy)) = (split(mv[0], sx), split(mv[1], sy));
    let (ix, iy) = (bx + dx, by + dy);
    interpolate4(src, pw, ph, ix, iy, if fx != 0 { Some(&EPEL_FILTERS[fx]) } else { None }, if fy != 0 { Some(&EPEL_FILTERS[fy]) } else { None }, bw, bh, bd, out, pad, tmp, has_avx2);
}

#[allow(clippy::too_many_arguments)]
fn chroma_mc_put_u16(src: &[u16], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], (sx, sy): (usize, usize), bw: usize, bh: usize, bd: u32, dst: &mut [u16], dst_stride: usize, pad: &mut [u16], tmp: &mut [i16], has_avx2: bool) {
    let split = |v: i16, s: usize| -> (i32, usize) {
        if s == 1 {
            ((v >> 3) as i32, (v & 7) as usize)
        } else {
            ((v >> 2) as i32, ((v & 3) << 1) as usize)
        }
    };
    let ((dx, fx), (dy, fy)) = (split(mv[0], sx), split(mv[1], sy));
    let (ix, iy) = (bx + dx, by + dy);
    interpolate4_put_u16(src, pw, ph, ix, iy, if fx != 0 { Some(&EPEL_FILTERS[fx]) } else { None }, if fy != 0 { Some(&EPEL_FILTERS[fy]) } else { None }, bw, bh, bd, dst, dst_stride, pad, tmp, has_avx2);
}

#[allow(clippy::too_many_arguments)]
fn chroma_mc_u8_with(src: &[u8], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], (sx, sy): (usize, usize), bw: usize, bh: usize, out: &mut [i16], pad8: &mut [u8], tmp: &mut [i16], has_avx2: bool) {
    let split = |v: i16, s: usize| -> (i32, usize) {
        if s == 1 {
            ((v >> 3) as i32, (v & 7) as usize)
        } else {
            ((v >> 2) as i32, ((v & 3) << 1) as usize)
        }
    };
    let ((dx, fx), (dy, fy)) = (split(mv[0], sx), split(mv[1], sy));
    let (ix, iy) = (bx + dx, by + dy);
    interpolate4_u8(src, pw, ph, ix, iy, if fx != 0 { Some(&EPEL_FILTERS[fx]) } else { None }, if fy != 0 { Some(&EPEL_FILTERS[fy]) } else { None }, bw, bh, out, pad8, tmp, has_avx2);
}

#[allow(clippy::too_many_arguments)]
fn chroma_mc_u8_put(src: &[u8], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], (sx, sy): (usize, usize), bw: usize, bh: usize, dst: &mut [u8], dst_stride: usize, pad8: &mut [u8], tmp: &mut [i16], has_avx2: bool) {
    let split = |v: i16, s: usize| -> (i32, usize) {
        if s == 1 {
            ((v >> 3) as i32, (v & 7) as usize)
        } else {
            ((v >> 2) as i32, ((v & 3) << 1) as usize)
        }
    };
    let ((dx, fx), (dy, fy)) = (split(mv[0], sx), split(mv[1], sy));
    let (ix, iy) = (bx + dx, by + dy);
    interpolate4_u8_put(src, pw, ph, ix, iy, if fx != 0 { Some(&EPEL_FILTERS[fx]) } else { None }, if fy != 0 { Some(&EPEL_FILTERS[fy]) } else { None }, bw, bh, dst, dst_stride, pad8, tmp, has_avx2);
}

/// Luma sample interpolation for callers without scratch space (the encoder).
#[allow(clippy::too_many_arguments)]
pub(super) fn luma_mc(src: &[u16], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], bw: usize, bh: usize, bd: u32, out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    let mut s = McScratch::new();
    luma_mc_with_avx2(src, pw, ph, bx, by, mv, bw, bh, bd, out, &mut s.pad, &mut s.tmp, has_avx2);
}

/// Chroma sample interpolation for callers without scratch space (the encoder).
#[allow(clippy::too_many_arguments)]
pub(super) fn chroma_mc(src: &[u16], pw: usize, ph: usize, bx: i32, by: i32, mv: [i16; 2], sub: (usize, usize), bw: usize, bh: usize, bd: u32, out: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    let mut s = McScratch::new();
    chroma_mc_with_avx2(src, pw, ph, bx, by, mv, sub, bw, bh, bd, out, &mut s.pad, &mut s.tmp, has_avx2);
}

/// AVX2 interpolation filters. Each handles the columns in groups of eight or sixteen and returns how
/// many columns it did; the scalar filters finish the rest.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    /// 16-wide AVX2 full-pel shift copy (`out[y*bw + x] = (s[y*ss + x] << shift3) as i16`) for
    /// bi-predicted or weighted full-pel motion vectors.
    #[target_feature(enable = "avx2")]
    pub unsafe fn shift_copy(s: &[u16], ss: usize, bw: usize, bh: usize, shift3: i32, out: &mut [i16]) {
        if bh == 0 || bw == 0 {
            return;
        }
        debug_assert!(s.len() >= (bh - 1) * ss + bw);
        debug_assert!(out.len() >= bh * bw);
        let sp = s.as_ptr();
        let op = out.as_mut_ptr();
        let vsh = _mm_cvtsi32_si128(shift3);
        for y in 0..bh {
            let sr = sp.add(y * ss);
            let dr = op.add(y * bw);
            let mut x = 0usize;
            while x + 16 <= bw {
                _mm256_storeu_si256(dr.add(x).cast(), _mm256_sll_epi16(_mm256_loadu_si256(sr.add(x).cast()), vsh));
                x += 16;
            }
            if x + 8 <= bw {
                _mm_storeu_si128(dr.add(x).cast(), _mm_sll_epi16(_mm_loadu_si128(sr.add(x).cast()), vsh));
                x += 8;
            }
            if x + 4 <= bw {
                _mm_storel_epi64(dr.add(x).cast(), _mm_sll_epi16(_mm_loadl_epi64(sr.add(x).cast()), vsh));
                x += 4;
            }
            while x < bw {
                *dr.add(x) = ((*sr.add(x) as i32) << shift3) as i16;
                x += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn shift_copy_u8(s: &[u8], ss: usize, bw: usize, bh: usize, out: &mut [i16]) {
        if bh == 0 || bw == 0 {
            return;
        }
        debug_assert!(s.len() >= (bh - 1) * ss + bw);
        debug_assert!(out.len() >= bh * bw);
        let sp = s.as_ptr();
        let op = out.as_mut_ptr();
        for y in 0..bh {
            let sr = sp.add(y * ss);
            let dr = op.add(y * bw);
            let mut x = 0usize;
            while x + 16 <= bw {
                let v = _mm256_slli_epi16::<6>(_mm256_cvtepu8_epi16(_mm_loadu_si128(sr.add(x).cast())));
                _mm256_storeu_si256(dr.add(x).cast(), v);
                x += 16;
            }
            if x + 8 <= bw {
                let v = _mm_slli_epi16::<6>(_mm_cvtepu8_epi16(_mm_loadl_epi64(sr.add(x).cast())));
                _mm_storeu_si128(dr.add(x).cast(), v);
                x += 8;
            }
            if x + 4 <= bw {
                let v = _mm_slli_epi16::<6>(_mm_cvtepu8_epi16(_mm_cvtsi32_si128(sr.add(x).cast::<i32>().read_unaligned())));
                _mm_storel_epi64(dr.add(x).cast(), v);
                x += 4;
            }
            while x < bw {
                *dr.add(x) = (*sr.add(x) as i16) << 6;
                x += 1;
            }
        }
    }

    #[inline(always)]
    fn pair8<const T: usize>(c: &[i8; T], p: usize) -> i16 {
        ((c[2 * p] as u8 as u16) | ((c[2 * p + 1] as u8 as u16) << 8)) as i16
    }

    /// 1D horizontal `u16 -> u16` direct unweighted uni-prediction (`((sum + 32) >> 6).clamp(0, maxv)`).
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn filter_h_put_u16<const T: usize>(s: &[u16], ss: usize, c: &[i8; T], bw: usize, rows: usize, maxv: i32, dst: &mut [u16], dst_stride: usize) -> usize {
        let done = bw & !3;
        if done == 0 || rows == 0 {
            return done;
        }
        assert!(s.len() >= (rows - 1) * ss + bw + T - 1);
        assert!(dst.len() >= (rows - 1) * dst_stride + bw);
        let cp: [__m256i; 4] = std::array::from_fn(|p| if p < T / 2 { _mm256_set1_epi32(pair(c, p)) } else { _mm256_setzero_si256() });
        let v32 = _mm256_set1_epi32(32);
        let v32_128 = _mm_set1_epi32(32);
        let zero256 = _mm256_setzero_si256();
        let zero128 = _mm_setzero_si128();
        let vmax256 = _mm256_set1_epi16(maxv as i16);
        let vmax128 = _mm_set1_epi16(maxv as i16);
        let sp = s.as_ptr();
        let dp = dst.as_mut_ptr();
        for y in 0..rows {
            let row = sp.add(y * ss);
            let o = dp.add(y * dst_stride);
            let mut x = 0;
            while x + 16 <= done {
                let mut even = _mm256_madd_epi16(_mm256_loadu_si256(row.add(x).cast()), cp[0]);
                let mut odd = _mm256_madd_epi16(_mm256_loadu_si256(row.add(x + 1).cast()), cp[0]);
                for p in 1..T / 2 {
                    even = _mm256_add_epi32(even, _mm256_madd_epi16(_mm256_loadu_si256(row.add(x + 2 * p).cast()), cp[p]));
                    odd = _mm256_add_epi32(odd, _mm256_madd_epi16(_mm256_loadu_si256(row.add(x + 2 * p + 1).cast()), cp[p]));
                }
                let es = _mm256_srai_epi32::<6>(_mm256_add_epi32(even, v32));
                let os = _mm256_srai_epi32::<6>(_mm256_add_epi32(odd, v32));
                let inter = _mm256_unpacklo_epi16(_mm256_packs_epi32(es, es), _mm256_packs_epi32(os, os));
                _mm256_storeu_si256(o.add(x).cast(), _mm256_min_epi16(_mm256_max_epi16(inter, zero256), vmax256));
                x += 16;
            }
            if x + 8 <= done {
                let cq0 = _mm256_castsi256_si128(cp[0]);
                let mut even = _mm_madd_epi16(_mm_loadu_si128(row.add(x).cast()), cq0);
                let mut odd = _mm_madd_epi16(_mm_loadu_si128(row.add(x + 1).cast()), cq0);
                for p in 1..T / 2 {
                    let cq = _mm256_castsi256_si128(cp[p]);
                    even = _mm_add_epi32(even, _mm_madd_epi16(_mm_loadu_si128(row.add(x + 2 * p).cast()), cq));
                    odd = _mm_add_epi32(odd, _mm_madd_epi16(_mm_loadu_si128(row.add(x + 2 * p + 1).cast()), cq));
                }
                let es = _mm_srai_epi32::<6>(_mm_add_epi32(even, v32_128));
                let os = _mm_srai_epi32::<6>(_mm_add_epi32(odd, v32_128));
                let inter = _mm_unpacklo_epi16(_mm_packs_epi32(es, es), _mm_packs_epi32(os, os));
                _mm_storeu_si128(o.add(x).cast(), _mm_min_epi16(_mm_max_epi16(inter, zero128), vmax128));
                x += 8;
            }
            if x < done {
                let cq0 = _mm256_castsi256_si128(cp[0]);
                let mut even = _mm_madd_epi16(_mm_loadl_epi64(row.add(x).cast()), cq0);
                let mut odd = _mm_madd_epi16(_mm_loadl_epi64(row.add(x + 1).cast()), cq0);
                for p in 1..T / 2 {
                    let cq = _mm256_castsi256_si128(cp[p]);
                    even = _mm_add_epi32(even, _mm_madd_epi16(_mm_loadl_epi64(row.add(x + 2 * p).cast()), cq));
                    odd = _mm_add_epi32(odd, _mm_madd_epi16(_mm_loadl_epi64(row.add(x + 2 * p + 1).cast()), cq));
                }
                let es = _mm_srai_epi32::<6>(_mm_add_epi32(even, v32_128));
                let os = _mm_srai_epi32::<6>(_mm_add_epi32(odd, v32_128));
                let inter = _mm_unpacklo_epi16(_mm_packs_epi32(es, es), _mm_packs_epi32(os, os));
                _mm_storel_epi64(o.add(x).cast(), _mm_min_epi16(_mm_max_epi16(inter, zero128), vmax128));
            }
        }
        done
    }

    /// Vertical 1D or 2D `S -> u16` direct unweighted uni-prediction (`((sum + rnd) >> shift).clamp(0, maxv)`).
    #[target_feature(enable = "avx2")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn filter_v_put_u16<const T: usize, S: Copy>(
        s: &[S],
        ss: usize,
        c: &[i8; T],
        bw: usize,
        bh: usize,
        rnd: i32,
        shift: i32,
        maxv: i32,
        dst: &mut [u16],
        dst_stride: usize,
    ) -> usize {
        assert_eq!(std::mem::size_of::<S>(), 2);
        let done = bw & !3;
        if done == 0 || bh == 0 {
            return done;
        }
        assert!(s.len() >= (bh + T - 2) * ss + bw);
        assert!(dst.len() >= (bh - 1) * dst_stride + bw);
        let sh = _mm_cvtsi32_si128(shift);
        let vrnd256 = _mm256_set1_epi32(rnd);
        let vrnd128 = _mm_set1_epi32(rnd);
        let zero256 = _mm256_setzero_si256();
        let zero128 = _mm_setzero_si128();
        let vmax256 = _mm256_set1_epi16(maxv as i16);
        let vmax128 = _mm_set1_epi16(maxv as i16);
        let (sp, op) = (s.as_ptr() as *const i16, dst.as_mut_ptr());
        let c0 = _mm256_set1_epi32(pair(c, 0));
        let c1 = _mm256_set1_epi32(pair(c, 1));
        let mut x = 0usize;
        while x + 16 <= done {
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (c2, c3) = (_mm256_set1_epi32(pair(c, 2)), _mm256_set1_epi32(pair(c, 3)));
                let mut r0 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), c0);
                    let mut hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), c0);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), c1));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), c1));
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r4, r5), c2));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r4, r5), c2));
                    let r7 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r6, r7), c3));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r6, r7), c3));
                    let pk = _mm256_packs_epi32(_mm256_sra_epi32(_mm256_add_epi32(lo, vrnd256), sh), _mm256_sra_epi32(_mm256_add_epi32(hi, vrnd256), sh));
                    _mm256_storeu_si256(dp.cast(), _mm256_min_epi16(_mm256_max_epi16(pk, zero256), vmax256));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), c0);
                    let mut hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), c0);
                    let r3 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), c1));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), c1));
                    let pk = _mm256_packs_epi32(_mm256_sra_epi32(_mm256_add_epi32(lo, vrnd256), sh), _mm256_sra_epi32(_mm256_add_epi32(hi, vrnd256), sh));
                    _mm256_storeu_si256(dp.cast(), _mm256_min_epi16(_mm256_max_epi16(pk, zero256), vmax256));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3;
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
                let mut r0 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    let mut hi = _mm_madd_epi16(_mm_unpackhi_epi16(r0, r1), cq0);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r3), cq1));
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), cq2));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r4, r5), cq2));
                    let r7 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), cq3));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r6, r7), cq3));
                    let pk = _mm_packs_epi32(_mm_sra_epi32(_mm_add_epi32(lo, vrnd128), sh), _mm_sra_epi32(_mm_add_epi32(hi, vrnd128), sh));
                    _mm_storeu_si128(dp.cast(), _mm_min_epi16(_mm_max_epi16(pk, zero128), vmax128));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    let mut hi = _mm_madd_epi16(_mm_unpackhi_epi16(r0, r1), cq0);
                    let r3 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r3), cq1));
                    let pk = _mm_packs_epi32(_mm_sra_epi32(_mm_add_epi32(lo, vrnd128), sh), _mm_sra_epi32(_mm_add_epi32(hi, vrnd128), sh));
                    _mm_storeu_si128(dp.cast(), _mm_min_epi16(_mm_max_epi16(pk, zero128), vmax128));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3;
                }
            }
            x += 8;
        }
        if x < done {
            let cq0 = _mm256_castsi256_si128(c0);
            let cq1 = _mm256_castsi256_si128(c1);
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (cq2, cq3) = (_mm_set1_epi32(pair(c, 2)), _mm_set1_epi32(pair(c, 3)));
                let mut r0 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), cq2));
                    let r7 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), cq3));
                    let pk = _mm_packs_epi32(_mm_sra_epi32(_mm_add_epi32(lo, vrnd128), sh), zero128);
                    _mm_storel_epi64(dp.cast(), _mm_min_epi16(_mm_max_epi16(pk, zero128), vmax128));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    let r3 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    let pk = _mm_packs_epi32(_mm_sra_epi32(_mm_add_epi32(lo, vrnd128), sh), zero128);
                    _mm_storel_epi64(dp.cast(), _mm_min_epi16(_mm_max_epi16(pk, zero128), vmax128));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3;
                }
            }
        }
        done
    }

    /// 32-wide `vpmaddubsw` horizontal filter `u8 -> i16` (14-bit intermediate, exact without bias
    /// because HEVC's max positive tap sum is `88 * 255 = 22,440 < 32,767`).
    #[target_feature(enable = "avx2")]
    pub unsafe fn filter_h_u8_to_i16<const T: usize>(s: &[u8], ss: usize, c: &[i8; T], bw: usize, rows: usize, out: &mut [i16]) -> usize {
        let done = bw & !3;
        if done == 0 || rows == 0 {
            return done;
        }
        assert!(s.len() >= (rows - 1) * ss + bw + T - 1);
        assert!(out.len() >= rows * bw);
        let cp: [__m256i; 4] = std::array::from_fn(|p| if p < T / 2 { _mm256_set1_epi16(pair8(c, p)) } else { _mm256_setzero_si256() });
        let sp = s.as_ptr();
        let op = out.as_mut_ptr();
        for y in 0..rows {
            let row = sp.add(y * ss);
            let o = op.add(y * bw);
            let mut x = 0usize;
            while x + 32 <= done {
                let mut even = _mm256_maddubs_epi16(_mm256_loadu_si256(row.add(x).cast()), cp[0]);
                let mut odd = _mm256_maddubs_epi16(_mm256_loadu_si256(row.add(x + 1).cast()), cp[0]);
                for p in 1..T / 2 {
                    even = _mm256_add_epi16(even, _mm256_maddubs_epi16(_mm256_loadu_si256(row.add(x + 2 * p).cast()), cp[p]));
                    odd = _mm256_add_epi16(odd, _mm256_maddubs_epi16(_mm256_loadu_si256(row.add(x + 2 * p + 1).cast()), cp[p]));
                }
                let lo = _mm256_unpacklo_epi16(even, odd);
                let hi = _mm256_unpackhi_epi16(even, odd);
                _mm256_storeu_si256(o.add(x).cast(), _mm256_permute2x128_si256::<0x20>(lo, hi));
                _mm256_storeu_si256(o.add(x + 16).cast(), _mm256_permute2x128_si256::<0x31>(lo, hi));
                x += 32;
            }
            if x + 16 <= done {
                let cq0 = _mm256_castsi256_si128(cp[0]);
                let mut even = _mm_maddubs_epi16(_mm_loadu_si128(row.add(x).cast()), cq0);
                let mut odd = _mm_maddubs_epi16(_mm_loadu_si128(row.add(x + 1).cast()), cq0);
                for p in 1..T / 2 {
                    let cq = _mm256_castsi256_si128(cp[p]);
                    even = _mm_add_epi16(even, _mm_maddubs_epi16(_mm_loadu_si128(row.add(x + 2 * p).cast()), cq));
                    odd = _mm_add_epi16(odd, _mm_maddubs_epi16(_mm_loadu_si128(row.add(x + 2 * p + 1).cast()), cq));
                }
                _mm_storeu_si128(o.add(x).cast(), _mm_unpacklo_epi16(even, odd));
                _mm_storeu_si128(o.add(x + 8).cast(), _mm_unpackhi_epi16(even, odd));
                x += 16;
            }
            if x + 8 <= done {
                let cq0 = _mm256_castsi256_si128(cp[0]);
                let mut even = _mm_maddubs_epi16(_mm_loadl_epi64(row.add(x).cast()), cq0);
                let mut odd = _mm_maddubs_epi16(_mm_loadl_epi64(row.add(x + 1).cast()), cq0);
                for p in 1..T / 2 {
                    let cq = _mm256_castsi256_si128(cp[p]);
                    even = _mm_add_epi16(even, _mm_maddubs_epi16(_mm_loadl_epi64(row.add(x + 2 * p).cast()), cq));
                    odd = _mm_add_epi16(odd, _mm_maddubs_epi16(_mm_loadl_epi64(row.add(x + 2 * p + 1).cast()), cq));
                }
                _mm_storeu_si128(o.add(x).cast(), _mm_unpacklo_epi16(even, odd));
                x += 8;
            }
            if x < done {
                let cq0 = _mm256_castsi256_si128(cp[0]);
                let mut even = _mm_maddubs_epi16(_mm_cvtsi32_si128(row.add(x).cast::<i32>().read_unaligned()), cq0);
                let mut odd = _mm_maddubs_epi16(_mm_cvtsi32_si128(row.add(x + 1).cast::<i32>().read_unaligned()), cq0);
                for p in 1..T / 2 {
                    let cq = _mm256_castsi256_si128(cp[p]);
                    even = _mm_add_epi16(even, _mm_maddubs_epi16(_mm_cvtsi32_si128(row.add(x + 2 * p).cast::<i32>().read_unaligned()), cq));
                    odd = _mm_add_epi16(odd, _mm_maddubs_epi16(_mm_cvtsi32_si128(row.add(x + 2 * p + 1).cast::<i32>().read_unaligned()), cq));
                }
                _mm_storel_epi64(o.add(x).cast(), _mm_unpacklo_epi16(even, odd));
            }
        }
        done
    }

    /// 32-wide `vpmaddubsw` horizontal filter `u8 -> u8` direct unweighted uni-prediction (ZERO permutes!).
    #[target_feature(enable = "avx2")]
    pub unsafe fn filter_h_u8_put<const T: usize>(s: &[u8], ss: usize, c: &[i8; T], bw: usize, rows: usize, dst: &mut [u8], dst_stride: usize) -> usize {
        let done = bw & !3;
        if done == 0 || rows == 0 {
            return done;
        }
        assert!(s.len() >= (rows - 1) * ss + bw + T - 1);
        assert!(dst.len() >= (rows - 1) * dst_stride + bw);
        let cp: [__m256i; 4] = std::array::from_fn(|p| if p < T / 2 { _mm256_set1_epi16(pair8(c, p)) } else { _mm256_setzero_si256() });
        let v32 = _mm256_set1_epi16(32);
        let v32_128 = _mm_set1_epi16(32);
        let sp = s.as_ptr();
        let dp = dst.as_mut_ptr();
        for y in 0..rows {
            let row = sp.add(y * ss);
            let o = dp.add(y * dst_stride);
            let mut x = 0usize;
            while x + 32 <= done {
                let mut even = _mm256_maddubs_epi16(_mm256_loadu_si256(row.add(x).cast()), cp[0]);
                let mut odd = _mm256_maddubs_epi16(_mm256_loadu_si256(row.add(x + 1).cast()), cp[0]);
                for p in 1..T / 2 {
                    even = _mm256_add_epi16(even, _mm256_maddubs_epi16(_mm256_loadu_si256(row.add(x + 2 * p).cast()), cp[p]));
                    odd = _mm256_add_epi16(odd, _mm256_maddubs_epi16(_mm256_loadu_si256(row.add(x + 2 * p + 1).cast()), cp[p]));
                }
                let lo = _mm256_srai_epi16::<6>(_mm256_add_epi16(_mm256_unpacklo_epi16(even, odd), v32));
                let hi = _mm256_srai_epi16::<6>(_mm256_add_epi16(_mm256_unpackhi_epi16(even, odd), v32));
                _mm256_storeu_si256(o.add(x).cast(), _mm256_packus_epi16(lo, hi));
                x += 32;
            }
            if x + 16 <= done {
                let cq0 = _mm256_castsi256_si128(cp[0]);
                let mut even = _mm_maddubs_epi16(_mm_loadu_si128(row.add(x).cast()), cq0);
                let mut odd = _mm_maddubs_epi16(_mm_loadu_si128(row.add(x + 1).cast()), cq0);
                for p in 1..T / 2 {
                    let cq = _mm256_castsi256_si128(cp[p]);
                    even = _mm_add_epi16(even, _mm_maddubs_epi16(_mm_loadu_si128(row.add(x + 2 * p).cast()), cq));
                    odd = _mm_add_epi16(odd, _mm_maddubs_epi16(_mm_loadu_si128(row.add(x + 2 * p + 1).cast()), cq));
                }
                let lo = _mm_srai_epi16::<6>(_mm_add_epi16(_mm_unpacklo_epi16(even, odd), v32_128));
                let hi = _mm_srai_epi16::<6>(_mm_add_epi16(_mm_unpackhi_epi16(even, odd), v32_128));
                _mm_storeu_si128(o.add(x).cast(), _mm_packus_epi16(lo, hi));
                x += 16;
            }
            if x + 8 <= done {
                let cq0 = _mm256_castsi256_si128(cp[0]);
                let mut even = _mm_maddubs_epi16(_mm_loadl_epi64(row.add(x).cast()), cq0);
                let mut odd = _mm_maddubs_epi16(_mm_loadl_epi64(row.add(x + 1).cast()), cq0);
                for p in 1..T / 2 {
                    let cq = _mm256_castsi256_si128(cp[p]);
                    even = _mm_add_epi16(even, _mm_maddubs_epi16(_mm_loadl_epi64(row.add(x + 2 * p).cast()), cq));
                    odd = _mm_add_epi16(odd, _mm_maddubs_epi16(_mm_loadl_epi64(row.add(x + 2 * p + 1).cast()), cq));
                }
                let r = _mm_srai_epi16::<6>(_mm_add_epi16(_mm_unpacklo_epi16(even, odd), v32_128));
                _mm_storel_epi64(o.add(x).cast(), _mm_packus_epi16(r, r));
                x += 8;
            }
            if x < done {
                let cq0 = _mm256_castsi256_si128(cp[0]);
                let mut even = _mm_maddubs_epi16(_mm_cvtsi32_si128(row.add(x).cast::<i32>().read_unaligned()), cq0);
                let mut odd = _mm_maddubs_epi16(_mm_cvtsi32_si128(row.add(x + 1).cast::<i32>().read_unaligned()), cq0);
                for p in 1..T / 2 {
                    let cq = _mm256_castsi256_si128(cp[p]);
                    even = _mm_add_epi16(even, _mm_maddubs_epi16(_mm_cvtsi32_si128(row.add(x + 2 * p).cast::<i32>().read_unaligned()), cq));
                    odd = _mm_add_epi16(odd, _mm_maddubs_epi16(_mm_cvtsi32_si128(row.add(x + 2 * p + 1).cast::<i32>().read_unaligned()), cq));
                }
                let r = _mm_srai_epi16::<6>(_mm_add_epi16(_mm_unpacklo_epi16(even, odd), v32_128));
                o.add(x).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(r, r)));
            }
        }
        done
    }

    /// 32-wide sliding-window `vpmaddubsw` vertical filter `u8 -> i16` (14-bit intermediate).
    #[target_feature(enable = "avx2")]
    pub unsafe fn filter_v_u8_to_i16<const T: usize>(s: &[u8], ss: usize, c: &[i8; T], bw: usize, bh: usize, out: &mut [i16]) -> usize {
        let done = bw & !3;
        if done == 0 || bh == 0 {
            return done;
        }
        assert!(s.len() >= (bh + T - 2) * ss + bw);
        assert!(out.len() >= bh * bw);
        let c0 = _mm256_set1_epi16(pair8(c, 0));
        let c1 = _mm256_set1_epi16(pair8(c, 1));
        let (sp, op) = (s.as_ptr(), out.as_mut_ptr());
        let mut x = 0usize;
        while x + 32 <= done {
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (c2, c3) = (_mm256_set1_epi16(pair8(c, 2)), _mm256_set1_epi16(pair8(c, 3)));
                let mut r0 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r0, r1), c0);
                    let mut hi = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r0, r1), c0);
                    lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r2, r3), c1));
                    hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r2, r3), c1));
                    lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r4, r5), c2));
                    hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r4, r5), c2));
                    let r7 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                    lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r6, r7), c3));
                    hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r6, r7), c3));
                    _mm256_storeu_si256(dp.cast(), _mm256_permute2x128_si256::<0x20>(lo, hi));
                    _mm256_storeu_si256(dp.add(16).cast(), _mm256_permute2x128_si256::<0x31>(lo, hi));
                    dp = dp.add(bw);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r0, r1), c0);
                    let mut hi = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r0, r1), c0);
                    let r3 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                    lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r2, r3), c1));
                    hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r2, r3), c1));
                    _mm256_storeu_si256(dp.cast(), _mm256_permute2x128_si256::<0x20>(lo, hi));
                    _mm256_storeu_si256(dp.add(16).cast(), _mm256_permute2x128_si256::<0x31>(lo, hi));
                    dp = dp.add(bw);
                    r0 = r1; r1 = r2; r2 = r3;
                }
            }
            x += 32;
        }
        if x + 16 <= done {
            let cq0 = _mm256_castsi256_si128(c0);
            let cq1 = _mm256_castsi256_si128(c1);
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (cq2, cq3) = (_mm_set1_epi16(pair8(c, 2)), _mm_set1_epi16(pair8(c, 3)));
                let mut r0 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    let mut hi = _mm_maddubs_epi16(_mm_unpackhi_epi8(r0, r1), cq0);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r2, r3), cq1));
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), cq2));
                    hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r4, r5), cq2));
                    let r7 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), cq3));
                    hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r6, r7), cq3));
                    _mm_storeu_si128(dp.cast(), lo);
                    _mm_storeu_si128(dp.add(8).cast(), hi);
                    dp = dp.add(bw);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    let mut hi = _mm_maddubs_epi16(_mm_unpackhi_epi8(r0, r1), cq0);
                    let r3 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r2, r3), cq1));
                    _mm_storeu_si128(dp.cast(), lo);
                    _mm_storeu_si128(dp.add(8).cast(), hi);
                    dp = dp.add(bw);
                    r0 = r1; r1 = r2; r2 = r3;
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
                let (cq2, cq3) = (_mm_set1_epi16(pair8(c, 2)), _mm_set1_epi16(pair8(c, 3)));
                let mut r0 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), cq2));
                    let r7 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), cq3));
                    _mm_storeu_si128(dp.cast(), lo);
                    dp = dp.add(bw);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    let r3 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    _mm_storeu_si128(dp.cast(), lo);
                    dp = dp.add(bw);
                    r0 = r1; r1 = r2; r2 = r3;
                }
            }
            x += 8;
        }
        if x < done {
            let cq0 = _mm256_castsi256_si128(c0);
            let cq1 = _mm256_castsi256_si128(c1);
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (cq2, cq3) = (_mm_set1_epi16(pair8(c, 2)), _mm_set1_epi16(pair8(c, 3)));
                let mut r0 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r1 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r2 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r3 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r4 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r5 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r6 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), cq2));
                    let r7 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), cq3));
                    _mm_storel_epi64(dp.cast(), lo);
                    dp = dp.add(bw);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r1 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r2 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    let r3 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    _mm_storel_epi64(dp.cast(), lo);
                    dp = dp.add(bw);
                    r0 = r1; r1 = r2; r2 = r3;
                }
            }
        }
        done
    }

    /// 32-wide sliding-window `vpmaddubsw` vertical filter `u8 -> u8` direct unweighted uni-prediction (ZERO permutes!).
    #[target_feature(enable = "avx2")]
    pub unsafe fn filter_v_u8_put<const T: usize>(s: &[u8], ss: usize, c: &[i8; T], bw: usize, bh: usize, dst: &mut [u8], dst_stride: usize) -> usize {
        let done = bw & !3;
        if done == 0 || bh == 0 {
            return done;
        }
        assert!(s.len() >= (bh + T - 2) * ss + bw);
        assert!(dst.len() >= (bh - 1) * dst_stride + bw);
        let c0 = _mm256_set1_epi16(pair8(c, 0));
        let c1 = _mm256_set1_epi16(pair8(c, 1));
        let v32 = _mm256_set1_epi16(32);
        let v32_128 = _mm_set1_epi16(32);
        let (sp, op) = (s.as_ptr(), dst.as_mut_ptr());
        let mut x = 0usize;
        while x + 32 <= done {
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (c2, c3) = (_mm256_set1_epi16(pair8(c, 2)), _mm256_set1_epi16(pair8(c, 3)));
                let mut r0 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r0, r1), c0);
                    let mut hi = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r0, r1), c0);
                    lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r2, r3), c1));
                    hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r2, r3), c1));
                    lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r4, r5), c2));
                    hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r4, r5), c2));
                    let r7 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                    lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r6, r7), c3));
                    hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r6, r7), c3));
                    let ls = _mm256_srai_epi16::<6>(_mm256_add_epi16(lo, v32));
                    let hs = _mm256_srai_epi16::<6>(_mm256_add_epi16(hi, v32));
                    _mm256_storeu_si256(dp.cast(), _mm256_packus_epi16(ls, hs));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r0, r1), c0);
                    let mut hi = _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r0, r1), c0);
                    let r3 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                    lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(_mm256_unpacklo_epi8(r2, r3), c1));
                    hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(_mm256_unpackhi_epi8(r2, r3), c1));
                    let ls = _mm256_srai_epi16::<6>(_mm256_add_epi16(lo, v32));
                    let hs = _mm256_srai_epi16::<6>(_mm256_add_epi16(hi, v32));
                    _mm256_storeu_si256(dp.cast(), _mm256_packus_epi16(ls, hs));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3;
                }
            }
            x += 32;
        }
        if x + 16 <= done {
            let cq0 = _mm256_castsi256_si128(c0);
            let cq1 = _mm256_castsi256_si128(c1);
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (cq2, cq3) = (_mm_set1_epi16(pair8(c, 2)), _mm_set1_epi16(pair8(c, 3)));
                let mut r0 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    let mut hi = _mm_maddubs_epi16(_mm_unpackhi_epi8(r0, r1), cq0);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r2, r3), cq1));
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), cq2));
                    hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r4, r5), cq2));
                    let r7 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), cq3));
                    hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r6, r7), cq3));
                    let ls = _mm_srai_epi16::<6>(_mm_add_epi16(lo, v32_128));
                    let hs = _mm_srai_epi16::<6>(_mm_add_epi16(hi, v32_128));
                    _mm_storeu_si128(dp.cast(), _mm_packus_epi16(ls, hs));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    let mut hi = _mm_maddubs_epi16(_mm_unpackhi_epi8(r0, r1), cq0);
                    let r3 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    hi = _mm_add_epi16(hi, _mm_maddubs_epi16(_mm_unpackhi_epi8(r2, r3), cq1));
                    let ls = _mm_srai_epi16::<6>(_mm_add_epi16(lo, v32_128));
                    let hs = _mm_srai_epi16::<6>(_mm_add_epi16(hi, v32_128));
                    _mm_storeu_si128(dp.cast(), _mm_packus_epi16(ls, hs));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3;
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
                let (cq2, cq3) = (_mm_set1_epi16(pair8(c, 2)), _mm_set1_epi16(pair8(c, 3)));
                let mut r0 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), cq2));
                    let r7 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), cq3));
                    let ls = _mm_srai_epi16::<6>(_mm_add_epi16(lo, v32_128));
                    _mm_storel_epi64(dp.cast(), _mm_packus_epi16(ls, ls));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    let r3 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    let ls = _mm_srai_epi16::<6>(_mm_add_epi16(lo, v32_128));
                    _mm_storel_epi64(dp.cast(), _mm_packus_epi16(ls, ls));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3;
                }
            }
            x += 8;
        }
        if x < done {
            let cq0 = _mm256_castsi256_si128(c0);
            let cq1 = _mm256_castsi256_si128(c1);
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (cq2, cq3) = (_mm_set1_epi16(pair8(c, 2)), _mm_set1_epi16(pair8(c, 3)));
                let mut r0 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r1 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r2 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r3 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r4 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r5 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r6 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r4, r5), cq2));
                    let r7 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r6, r7), cq3));
                    let ls = _mm_srai_epi16::<6>(_mm_add_epi16(lo, v32_128));
                    dp.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(ls, ls)));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r1 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                let mut r2 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(r0, r1), cq0);
                    let r3 = _mm_cvtsi32_si128(rp.cast::<i32>().read_unaligned()); rp = rp.add(ss);
                    lo = _mm_add_epi16(lo, _mm_maddubs_epi16(_mm_unpacklo_epi8(r2, r3), cq1));
                    let ls = _mm_srai_epi16::<6>(_mm_add_epi16(lo, v32_128));
                    dp.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(ls, ls)));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3;
                }
            }
        }
        done
    }

    /// 16-wide sliding-window `vpmaddwd` vertical 2D pass `i16 -> u8` (`((sum + 2048) >> 12).clamp(0, 255)`).
    #[target_feature(enable = "avx2")]
    pub unsafe fn filter_v_i16_put_u8<const T: usize>(s: &[i16], ss: usize, c: &[i8; T], bw: usize, bh: usize, dst: &mut [u8], dst_stride: usize) -> usize {
        let done = bw & !3;
        if done == 0 || bh == 0 {
            return done;
        }
        assert!(s.len() >= (bh + T - 2) * ss + bw);
        assert!(dst.len() >= (bh - 1) * dst_stride + bw);
        let vrnd256 = _mm256_set1_epi32(2048);
        let vrnd128 = _mm_set1_epi32(2048);
        let zero128 = _mm_setzero_si128();
        let (sp, op) = (s.as_ptr(), dst.as_mut_ptr());
        let c0 = _mm256_set1_epi32(pair(c, 0));
        let c1 = _mm256_set1_epi32(pair(c, 1));
        let mut x = 0usize;
        while x + 16 <= done {
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (c2, c3) = (_mm256_set1_epi32(pair(c, 2)), _mm256_set1_epi32(pair(c, 3)));
                let mut r0 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), c0);
                    let mut hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), c0);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), c1));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), c1));
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r4, r5), c2));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r4, r5), c2));
                    let r7 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r6, r7), c3));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r6, r7), c3));
                    let p16 = _mm256_packs_epi32(_mm256_srai_epi32::<12>(_mm256_add_epi32(lo, vrnd256)), _mm256_srai_epi32::<12>(_mm256_add_epi32(hi, vrnd256)));
                    let p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
                    _mm_storeu_si128(dp.cast(), p8);
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm256_madd_epi16(_mm256_unpacklo_epi16(r0, r1), c0);
                    let mut hi = _mm256_madd_epi16(_mm256_unpackhi_epi16(r0, r1), c0);
                    let r3 = _mm256_loadu_si256(rp.cast()); rp = rp.add(ss);
                    lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(r2, r3), c1));
                    hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(r2, r3), c1));
                    let p16 = _mm256_packs_epi32(_mm256_srai_epi32::<12>(_mm256_add_epi32(lo, vrnd256)), _mm256_srai_epi32::<12>(_mm256_add_epi32(hi, vrnd256)));
                    let p8 = _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256::<1>(p16));
                    _mm_storeu_si128(dp.cast(), p8);
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3;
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
                let mut r0 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    let mut hi = _mm_madd_epi16(_mm_unpackhi_epi16(r0, r1), cq0);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r3), cq1));
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), cq2));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r4, r5), cq2));
                    let r7 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), cq3));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r6, r7), cq3));
                    let p16 = _mm_packs_epi32(_mm_srai_epi32::<12>(_mm_add_epi32(lo, vrnd128)), _mm_srai_epi32::<12>(_mm_add_epi32(hi, vrnd128)));
                    _mm_storel_epi64(dp.cast(), _mm_packus_epi16(p16, p16));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    let mut hi = _mm_madd_epi16(_mm_unpackhi_epi16(r0, r1), cq0);
                    let r3 = _mm_loadu_si128(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    hi = _mm_add_epi32(hi, _mm_madd_epi16(_mm_unpackhi_epi16(r2, r3), cq1));
                    let p16 = _mm_packs_epi32(_mm_srai_epi32::<12>(_mm_add_epi32(lo, vrnd128)), _mm_srai_epi32::<12>(_mm_add_epi32(hi, vrnd128)));
                    _mm_storel_epi64(dp.cast(), _mm_packus_epi16(p16, p16));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3;
                }
            }
            x += 8;
        }
        if x < done {
            let cq0 = _mm256_castsi256_si128(c0);
            let cq1 = _mm256_castsi256_si128(c1);
            let mut rp = sp.add(x);
            let mut dp = op.add(x);
            if T == 8 {
                let (cq2, cq3) = (_mm_set1_epi32(pair(c, 2)), _mm_set1_epi32(pair(c, 3)));
                let mut r0 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r3 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r4 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r5 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r6 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r4, r5), cq2));
                    let r7 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r6, r7), cq3));
                    let p16 = _mm_packs_epi32(_mm_srai_epi32::<12>(_mm_add_epi32(lo, vrnd128)), zero128);
                    dp.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(p16, p16)));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; r5 = r6; r6 = r7;
                }
            } else {
                let mut r0 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r1 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                let mut r2 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                for _ in 0..bh {
                    let mut lo = _mm_madd_epi16(_mm_unpacklo_epi16(r0, r1), cq0);
                    let r3 = _mm_loadl_epi64(rp.cast()); rp = rp.add(ss);
                    lo = _mm_add_epi32(lo, _mm_madd_epi16(_mm_unpacklo_epi16(r2, r3), cq1));
                    let p16 = _mm_packs_epi32(_mm_srai_epi32::<12>(_mm_add_epi32(lo, vrnd128)), zero128);
                    dp.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(p16, p16)));
                    dp = dp.add(dst_stride);
                    r0 = r1; r1 = r2; r2 = r3;
                }
            }
        }
        done
    }

    /// 32-wide AVX2 `u8` block copy specialized for HEVC prediction block widths.
    #[target_feature(enable = "avx2")]
    pub unsafe fn copy_block_u8(dst: &mut [u8], dst_stride: usize, src: &[u8], src_stride: usize, bw: usize, bh: usize) {
        if bh == 0 || bw == 0 {
            return;
        }
        assert!(dst.len() >= (bh - 1) * dst_stride + bw);
        assert!(src.len() >= (bh - 1) * src_stride + bw);
        let (dp, sp) = (dst.as_mut_ptr(), src.as_ptr());
        #[inline(always)]
        unsafe fn c32(d: *mut u8, s: *const u8, off: usize) {
            _mm256_storeu_si256(d.add(off).cast(), _mm256_loadu_si256(s.add(off).cast()));
        }
        #[inline(always)]
        unsafe fn c16(d: *mut u8, s: *const u8, off: usize) {
            _mm_storeu_si128(d.add(off).cast(), _mm_loadu_si128(s.add(off).cast()));
        }
        #[inline(always)]
        unsafe fn c8(d: *mut u8, s: *const u8, off: usize) {
            d.add(off).cast::<u64>().write_unaligned(s.add(off).cast::<u64>().read_unaligned());
        }
        #[inline(always)]
        unsafe fn c4(d: *mut u8, s: *const u8, off: usize) {
            d.add(off).cast::<u32>().write_unaligned(s.add(off).cast::<u32>().read_unaligned());
        }
        #[inline(always)]
        unsafe fn c2(d: *mut u8, s: *const u8, off: usize) {
            d.add(off).cast::<u16>().write_unaligned(s.add(off).cast::<u16>().read_unaligned());
        }
        match bw {
            64 => for r in 0..bh { let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride)); c32(d, s, 0); c32(d, s, 32); },
            48 => for r in 0..bh { let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride)); c32(d, s, 0); c16(d, s, 32); },
            32 => for r in 0..bh { c32(dp.add(r * dst_stride), sp.add(r * src_stride), 0); },
            24 => for r in 0..bh { let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride)); c16(d, s, 0); c8(d, s, 16); },
            16 => for r in 0..bh { c16(dp.add(r * dst_stride), sp.add(r * src_stride), 0); },
            12 => for r in 0..bh { let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride)); c8(d, s, 0); c4(d, s, 8); },
            8 => for r in 0..bh { c8(dp.add(r * dst_stride), sp.add(r * src_stride), 0); },
            6 => for r in 0..bh { let (d, s) = (dp.add(r * dst_stride), sp.add(r * src_stride)); c4(d, s, 0); c2(d, s, 4); },
            4 => for r in 0..bh { c4(dp.add(r * dst_stride), sp.add(r * src_stride), 0); },
            2 => for r in 0..bh { c2(dp.add(r * dst_stride), sp.add(r * src_stride), 0); },
            _ => super::copy_block_u8_scalar(dst, dst_stride, src, src_stride, bw, bh),
        }
    }

    /// 32-wide AVX2 `u8` block average (`vpavgb`: `((a + b + 1) >> 1)`).
    #[target_feature(enable = "avx2")]
    pub unsafe fn avg_block_u8(dst: &mut [u8], dst_stride: usize, a: &[u8], a_stride: usize, b: &[u8], b_stride: usize, (bw, bh): (usize, usize)) {
        if bh == 0 || bw == 0 {
            return;
        }
        assert!(dst.len() >= (bh - 1) * dst_stride + bw);
        assert!(a.len() >= (bh - 1) * a_stride + bw);
        assert!(b.len() >= (bh - 1) * b_stride + bw);
        let (dp, ap, bp) = (dst.as_mut_ptr(), a.as_ptr(), b.as_ptr());
        #[inline(always)]
        unsafe fn a32(d: *mut u8, a: *const u8, b: *const u8, off: usize) {
            _mm256_storeu_si256(d.add(off).cast(), _mm256_avg_epu8(_mm256_loadu_si256(a.add(off).cast()), _mm256_loadu_si256(b.add(off).cast())));
        }
        #[inline(always)]
        unsafe fn a16(d: *mut u8, a: *const u8, b: *const u8, off: usize) {
            _mm_storeu_si128(d.add(off).cast(), _mm_avg_epu8(_mm_loadu_si128(a.add(off).cast()), _mm_loadu_si128(b.add(off).cast())));
        }
        #[inline(always)]
        unsafe fn a8(d: *mut u8, a: *const u8, b: *const u8, off: usize) {
            _mm_storel_epi64(d.add(off).cast(), _mm_avg_epu8(_mm_loadl_epi64(a.add(off).cast()), _mm_loadl_epi64(b.add(off).cast())));
        }
        #[inline(always)]
        unsafe fn a4(d: *mut u8, a: *const u8, b: *const u8, off: usize) {
            let va = _mm_cvtsi32_si128(a.add(off).cast::<i32>().read_unaligned());
            let vb = _mm_cvtsi32_si128(b.add(off).cast::<i32>().read_unaligned());
            d.add(off).cast::<i32>().write_unaligned(_mm_cvtsi128_si32(_mm_avg_epu8(va, vb)));
        }
        #[inline(always)]
        unsafe fn a2(d: *mut u8, a: *const u8, b: *const u8, off: usize) {
            *d.add(off) = ((u16::from(*a.add(off)) + u16::from(*b.add(off)) + 1) >> 1) as u8;
            *d.add(off + 1) = ((u16::from(*a.add(off + 1)) + u16::from(*b.add(off + 1)) + 1) >> 1) as u8;
        }
        match bw {
            64 => for r in 0..bh { let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride)); a32(d, a, b, 0); a32(d, a, b, 32); },
            48 => for r in 0..bh { let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride)); a32(d, a, b, 0); a16(d, a, b, 32); },
            32 => for r in 0..bh { a32(dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride), 0); },
            24 => for r in 0..bh { let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride)); a16(d, a, b, 0); a8(d, a, b, 16); },
            16 => for r in 0..bh { a16(dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride), 0); },
            12 => for r in 0..bh { let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride)); a8(d, a, b, 0); a4(d, a, b, 8); },
            8 => for r in 0..bh { a8(dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride), 0); },
            6 => for r in 0..bh { let (d, a, b) = (dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride)); a4(d, a, b, 0); a2(d, a, b, 4); },
            4 => for r in 0..bh { a4(dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride), 0); },
            2 => for r in 0..bh { a2(dp.add(r * dst_stride), ap.add(r * a_stride), bp.add(r * b_stride), 0); },
            _ => super::avg_block_u8_scalar(dst, dst_stride, a, a_stride, b, b_stride, (bw, bh)),
        }
    }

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
                #[cfg(target_arch = "x86_64")]
                let has_avx2 = is_x86_feature_detected!("avx2");
                #[cfg(not(target_arch = "x86_64"))]
                let has_avx2 = false;
                let (mut pad, mut pad8, mut tmp) = (vec![0u16; 71 * 71], vec![0u8; 71 * 71], vec![0i16; 71 * 64]);
                let (mut a, mut b) = (vec![0i16; bw * bh], vec![0i16; bw * bh]);
                let q = |f: usize| if f != 0 { Some(&QPEL_FILTERS[f]) } else { None };
                interpolate8(&src, pw, ph, ix, iy, q(fx), q(fy), bw, bh, bd, &mut a, &mut pad, &mut tmp, has_avx2);
                interpolate_impl::<8, false>(&src, pw, ph, ix, iy, q(fx), q(fy), bw, bh, bd, &mut b, &mut pad, &mut tmp);
                assert_eq!(a, b, "luma {bw}x{bh} at {ix},{iy} frac {fx},{fy}, {bd} bits");
                let e = |f: usize| if f != 0 { Some(&EPEL_FILTERS[f]) } else { None };
                interpolate4(&src, pw, ph, ix, iy, e(ex), e(ey), bw, bh, bd, &mut a, &mut pad, &mut tmp, has_avx2);
                interpolate_impl::<4, false>(&src, pw, ph, ix, iy, e(ex), e(ey), bw, bh, bd, &mut b, &mut pad, &mut tmp);
                assert_eq!(a, b, "chroma {bw}x{bh} at {ix},{iy} frac {ex},{ey}, {bd} bits");

                // Verify direct-put `u16` matches `interpolate + finish` bit-exactly across all depths & sizes.
                let stride = bw + 9;
                let maxv = (1i32 << bd) - 1;
                let fin = Finish { bw, bh, stride, maxv, bd, bi: false, wt: false, log2wd: 14 - bd as i32, p: [(0, 0); 2], l0: 0 };
                let mut ref_dst = vec![0xbeefu16; stride * bh];
                let mut put_dst = ref_dst.clone();
                interpolate8(&src, pw, ph, ix, iy, q(fx), q(fy), bw, bh, bd, &mut b, &mut pad, &mut tmp, false);
                finish_impl(&mut ref_dst, &fin, &b, &b);
                interpolate8_put_u16(&src, pw, ph, ix, iy, q(fx), q(fy), bw, bh, bd, &mut put_dst, stride, &mut pad, &mut tmp, has_avx2);
                assert_eq!(put_dst, ref_dst, "luma put_u16 {bw}x{bh} frac {fx},{fy} bd={bd}");

                if bd == 8 {
                    let src8: Vec<u8> = src.iter().map(|&v| v as u8).collect();
                    let mut a8 = vec![0i16; bw * bh];
                    interpolate8_u8(&src8, pw, ph, ix, iy, q(fx), q(fy), bw, bh, &mut a8, &mut pad8, &mut tmp, has_avx2);
                    assert_eq!(a8, b, "luma u8->i16 {bw}x{bh} frac {fx},{fy}");
                    let mut put8 = vec![0xabu8; stride * bh];
                    interpolate8_u8_put(&src8, pw, ph, ix, iy, q(fx), q(fy), bw, bh, &mut put8, stride, &mut pad8, &mut tmp, has_avx2);
                    for y in 0..bh {
                        for x in 0..bw {
                            assert_eq!(put8[y * stride + x] as u16, ref_dst[y * stride + x], "luma u8 put {bw}x{bh} frac {fx},{fy} ({x},{y})");
                        }
                    }
                    interpolate4(&src, pw, ph, ix, iy, e(ex), e(ey), bw, bh, 8, &mut b, &mut pad, &mut tmp, false);
                    interpolate4_u8(&src8, pw, ph, ix, iy, e(ex), e(ey), bw, bh, &mut a8, &mut pad8, &mut tmp, has_avx2);
                    assert_eq!(a8, b, "chroma u8->i16 {bw}x{bh} frac {ex},{ey}");
                    let mut ref_c = vec![0u16; stride * bh];
                    finish_impl(&mut ref_c, &fin, &b, &b);
                    let mut put8c = vec![0xabu8; stride * bh];
                    interpolate4_u8_put(&src8, pw, ph, ix, iy, e(ex), e(ey), bw, bh, &mut put8c, stride, &mut pad8, &mut tmp, has_avx2);
                    for y in 0..bh {
                        for x in 0..bw {
                            assert_eq!(put8c[y * stride + x] as u16, ref_c[y * stride + x], "chroma u8 put {bw}x{bh} frac {ex},{ey} ({x},{y})");
                        }
                    }
                }
            }
        }
    }

    /// The dispatching weighting of 14-bit samples against the portable code, over the range the filters
    /// make: two passes whose positive taps add up to at most 88 stay below 31000 at every bit depth.
    #[test]
    fn finish_matches_the_scalar_code() {
        let mut seed = 4242u32;
        #[cfg(target_arch = "x86_64")]
        let has_avx2 = is_x86_feature_detected!("avx2");
        #[cfg(not(target_arch = "x86_64"))]
        let has_avx2 = false;
        for bd in [8u32, 10, 12] {
            for case in 0..800 {
                let bw = [2usize, 4, 6, 8, 12, 16, 24, 32, 48, 64][rng(&mut seed) as usize % 10];
                let bh = [2usize, 4, 8, 16][rng(&mut seed) as usize % 4];
                let mut samples = || -> Vec<i16> {
                    (0..bw * bh).map(|_| ((rng(&mut seed) % 47000) as i32 - 16000) as i16).collect()
                };
                let (p0, p1) = (samples(), samples());
                let log2wd = 14 - bd as i32 + (rng(&mut seed) % 8) as i32;
                let mut weight = || ((rng(&mut seed) % 256) as i32 - 128, ((rng(&mut seed) % 256) as i32 - 128) << (bd - 8));
                let p = [weight(), weight()];
                let stride = bw + 5;
                let f = Finish { bw, bh, stride, maxv: (1 << bd) - 1, bd, bi: case % 2 == 0, wt: case % 4 < 2, log2wd, p, l0: case % 3 % 2 };
                let mut want = vec![7u16; stride * bh];
                let mut got = want.clone();
                finish_impl(&mut want, &f, &p0, &p1);
                finish_with(&mut got, &f, &p0, &p1, has_avx2);
                assert_eq!(got, want, "{bw}x{bh}, {bd} bits, bi {}, weighted {}", f.bi, f.wt);
                if bd == 8 {
                    let mut got = vec![7u8; stride * bh];
                    finish_u8(&mut got, &f, &p0, &p1, has_avx2);
                    assert!(got.iter().zip(&want).all(|(&a, &b)| a as u16 == b), "8-bit plane {bw}x{bh}, bi {}, weighted {}", f.bi, f.wt);
                }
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
