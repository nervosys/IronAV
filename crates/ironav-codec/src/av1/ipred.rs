//! Intra prediction (spec 7.11.2): edge preparation, the DC, smooth, Paeth, directional and filter
//! intra predictors, the intra edge filter and upsampling, and chroma from luma (7.11.5).
//! The smooth weights and derivative table follow rav1e 0.8.1 (src/predict.rs), BSD-2-Clause.

use super::quant_tables::SM_WEIGHTS;
use super::tables::*;

/// A plane of decoded samples, `stride` apart; the allocation covers whole superblocks.
#[derive(Clone)]
pub struct Plane {
    pub data: Vec<u16>,
    pub stride: usize,
}

impl Plane {
    pub fn new(w: usize, h: usize) -> Plane {
        Plane { data: vec![0; w * h], stride: w }
    }
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> i32 {
        self.data[y * self.stride + x] as i32
    }
}

/// An 8-bit plane of decoded samples, `stride` apart (half the memory bandwidth of `Plane`).
#[derive(Clone, Default)]
pub struct Plane8 {
    pub data: Vec<u8>,
    pub stride: usize,
}

impl Plane8 {
    pub fn new(w: usize, h: usize) -> Plane8 {
        Plane8 { data: vec![0; w * h], stride: w }
    }
    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> i32 {
        self.data[y * self.stride + x] as i32
    }
}

/// What the predictor knows about a block's surroundings.
pub struct Edges {
    pub have_left: bool,
    pub have_above: bool,
    pub have_above_right: bool,
    pub have_below_left: bool,
    /// The last sample column and row of the plane that the frame's decoded area covers.
    pub max_x: i32,
    pub max_y: i32,
}

const OFF: usize = 16;

fn round2(x: i32, n: u32) -> i32 {
    if n == 0 {
        x
    } else {
        (x + (1 << (n - 1))) >> n
    }
}

fn round2_signed(x: i32, n: u32) -> i32 {
    if x >= 0 {
        round2(x, n)
    } else {
        -round2(-x, n)
    }
}

fn strength(w: usize, h: usize, smooth: bool, delta: i32) -> u8 {
    let wh = w + h;
    let d = delta.unsigned_abs();
    if smooth {
        if wh <= 8 {
            if d >= 64 {
                return 2;
            }
            if d >= 40 {
                return 1;
            }
        } else if wh <= 16 {
            if d >= 48 {
                return 2;
            }
            if d >= 20 {
                return 1;
            }
        } else if wh <= 24 {
            if d >= 4 {
                return 3;
            }
        } else {
            return 3;
        }
    } else if wh <= 8 {
        if d >= 56 {
            return 1;
        }
    } else if wh <= 16 {
        if d >= 40 {
            return 1;
        }
    } else if wh <= 24 {
        if d >= 32 {
            return 3;
        }
        if d >= 16 {
            return 2;
        }
        if d >= 8 {
            return 1;
        }
    } else if wh <= 32 {
        if d >= 32 {
            return 3;
        }
        if d >= 4 {
            return 2;
        }
        return 1;
    } else {
        return 3;
    }
    0
}

fn use_upsample(w: usize, h: usize, smooth: bool, delta: i32) -> bool {
    let d = delta.unsigned_abs();
    if d == 0 || d >= 40 {
        false
    } else if smooth {
        w + h <= 8
    } else {
        w + h <= 16
    }
}

/// intra_edge_filter over `buf` (which holds the edge from index -1 at `OFF - 1`).
fn filter_edge(buf: &mut [i32], sz: usize, strength: u8) {
    if strength == 0 {
        return;
    }
    let mut edge = [0i32; 300];
    for i in 0..sz {
        edge[i] = buf[OFF - 1 + i];
    }
    for i in 1..sz {
        let mut s = 0;
        for j in 0..5 {
            let k = (i + j).saturating_sub(2).min(sz - 1);
            s += INTRA_EDGE_KERNEL[strength as usize - 1][j] * edge[k];
        }
        buf[OFF - 1 + i] = (s + 8) >> 4;
    }
}

/// intra edge upsampling over `buf` (index -1 at `OFF - 1`), doubling the edge resolution.
fn upsample_edge(buf: &mut [i32], num_px: usize, bd: u32) {
    let mut dup = [0i32; 300];
    dup[0] = buf[OFF - 1];
    for i in -1..num_px as i32 {
        dup[(i + 2) as usize] = buf[(OFF as i32 + i) as usize];
    }
    dup[num_px + 2] = buf[OFF + num_px - 1];
    buf[OFF - 2] = dup[0];
    let max = (1 << bd) - 1;
    for i in 0..num_px {
        let s = -dup[i] + 9 * dup[i + 1] + 9 * dup[i + 2] - dup[i + 3];
        buf[OFF + 2 * i - 1] = round2(s, 4).clamp(0, max);
        buf[OFF + 2 * i] = dup[i + 2];
    }
}

/// Predicts a `1 << log2w` by `1 << log2h` block at (x, y) of `p`, writing the prediction into the
/// plane. `filter` is the filter intra mode when filter intra is used (luma only); `smooth` is
/// get_filter_type's answer for the block's neighbours.
#[allow(clippy::too_many_arguments)]
pub fn predict_intra(p: &mut Plane, x: usize, y: usize, log2w: u32, log2h: u32, mode: u8, angle_delta: i32, filter: Option<u8>, e: &Edges, smooth: bool, edge_filter: bool, bd: u32) {
    let (w, h) = (1usize << log2w, 1usize << log2h);
    let base = 1i32 << (bd - 1);
    let mut above = [0i32; 288];
    let mut left = [0i32; 288];
    let (xi, yi) = (x as i32, y as i32);
    let n = w + h;
    if !e.have_above && e.have_left {
        let v = p.at(x - 1, y);
        above[OFF..OFF + n].fill(v);
    } else if !e.have_above {
        above[OFF..OFF + n].fill(base - 1);
    } else {
        let limit = e.max_x.min(xi + if e.have_above_right { 2 * w as i32 } else { w as i32 } - 1);
        let row = (y - 1) * p.stride;
        for i in 0..n {
            above[OFF + i] = p.data[row + limit.min(xi + i as i32) as usize] as i32;
        }
    }
    if !e.have_left && e.have_above {
        let v = p.at(x, y - 1);
        left[OFF..OFF + n].fill(v);
    } else if !e.have_left {
        left[OFF..OFF + n].fill(base + 1);
    } else {
        let limit = e.max_y.min(yi + if e.have_below_left { 2 * h as i32 } else { h as i32 } - 1);
        for i in 0..n {
            left[OFF + i] = p.at(x - 1, limit.min(yi + i as i32) as usize);
        }
    }
    let corner = if e.have_above && e.have_left {
        p.at(x - 1, y - 1)
    } else if e.have_above {
        p.at(x, y - 1)
    } else if e.have_left {
        p.at(x - 1, y)
    } else {
        base
    };
    above[OFF - 1] = corner;
    left[OFF - 1] = corner;

    // Fast paths writing directly into `p.data` without touching `PRED_SCRATCH`.
    if filter.is_none() && (mode == 1 || mode == 2) && angle_delta == 0 {
        if mode == 1 {
            // V_PRED (angle 90): copy `above[OFF..OFF+w]` to every row.
            let mut row_u16 = [0u16; 128];
            for j in 0..w {
                row_u16[j] = above[OFF + j] as u16;
            }
            for i in 0..h {
                let row = (y + i) * p.stride + x;
                p.data[row..row + w].copy_from_slice(&row_u16[..w]);
            }
        } else {
            // H_PRED (angle 180): fill each row with `left[OFF+i]`.
            for i in 0..h {
                let row = (y + i) * p.stride + x;
                p.data[row..row + w].fill(left[OFF + i] as u16);
            }
        }
        return;
    }

    // Fast paths writing directly into `p.data` without touching a scratch buffer.
    if filter.is_none() && !(1..=8).contains(&mode) {
        match mode {
            0 => {
                let v = if e.have_above && e.have_left {
                    let s: i32 = above[OFF..OFF + w].iter().sum::<i32>() + left[OFF..OFF + h].iter().sum::<i32>();
                    (s + ((w + h) >> 1) as i32) / (w + h) as i32
                } else if e.have_above {
                    let s: i32 = above[OFF..OFF + w].iter().sum();
                    (s + (w >> 1) as i32) >> log2w
                } else if e.have_left {
                    let s: i32 = left[OFF..OFF + h].iter().sum();
                    (s + (h >> 1) as i32) >> log2h
                } else {
                    base
                } as u16;
                for i in 0..h {
                    let row = (y + i) * p.stride + x;
                    p.data[row..row + w].fill(v);
                }
                return;
            }
            9 => {
                let wy = &SM_WEIGHTS[h..2 * h];
                let wx = &SM_WEIGHTS[w..2 * w];
                let bl = left[OFF + h - 1];
                let tr = above[OFF + w - 1];
                #[cfg(target_arch = "x86_64")]
                if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above; `above` and `left` cover `w`, `h`.
                    unsafe { smooth_avx2(&mut p.data[y * p.stride + x..], p.stride, w, h, &above[OFF..OFF + w], &left[OFF..OFF + h], wx, wy, bl, tr) };
                    return;
                }
                for i in 0..h {
                    let wyi = wy[i] as i32;
                    let wbl = (256 - wyi) * bl;
                    let li = left[OFF + i];
                    let row = &mut p.data[(y + i) * p.stride + x..(y + i) * p.stride + x + w];
                    for j in 0..w {
                        let wxj = wx[j] as i32;
                        let s = wyi * above[OFF + j] + wbl + wxj * li + (256 - wxj) * tr;
                        row[j] = round2(s, 9) as u16;
                    }
                }
                return;
            }
            10 => {
                let wy = &SM_WEIGHTS[h..2 * h];
                let bl = left[OFF + h - 1];
                #[cfg(target_arch = "x86_64")]
                if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above.
                    unsafe { smooth_v_avx2(&mut p.data[y * p.stride + x..], p.stride, w, h, &above[OFF..OFF + w], wy, bl) };
                    return;
                }
                for i in 0..h {
                    let wyi = wy[i] as i32;
                    let wbl = (256 - wyi) * bl;
                    let row = &mut p.data[(y + i) * p.stride + x..(y + i) * p.stride + x + w];
                    for j in 0..w {
                        row[j] = round2(wyi * above[OFF + j] + wbl, 8) as u16;
                    }
                }
                return;
            }
            11 => {
                let wx = &SM_WEIGHTS[w..2 * w];
                let tr = above[OFF + w - 1];
                #[cfg(target_arch = "x86_64")]
                if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above.
                    unsafe { smooth_h_avx2(&mut p.data[y * p.stride + x..], p.stride, w, h, &left[OFF..OFF + h], wx, tr) };
                    return;
                }
                for i in 0..h {
                    let li = left[OFF + i];
                    let row = &mut p.data[(y + i) * p.stride + x..(y + i) * p.stride + x + w];
                    for j in 0..w {
                        let wxj = wx[j] as i32;
                        row[j] = round2(wxj * li + (256 - wxj) * tr, 8) as u16;
                    }
                }
                return;
            }
            _ => {
                let tl = above[OFF - 1];
                #[cfg(target_arch = "x86_64")]
                if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above.
                    unsafe { paeth_avx2(&mut p.data[y * p.stride + x..], p.stride, w, h, &above[OFF..OFF + w], &left[OFF..OFF + h], tl) };
                    return;
                }
                for i in 0..h {
                    let l = left[OFF + i];
                    let row = &mut p.data[(y + i) * p.stride + x..(y + i) * p.stride + x + w];
                    for j in 0..w {
                        let t = above[OFF + j];
                        let b = t + l - tl;
                        let pl = (b - l).abs();
                        let pt = (b - t).abs();
                        let ptl = (b - tl).abs();
                        row[j] = (if pl <= pt && pl <= ptl {
                            l
                        } else if pt <= ptl {
                            t
                        } else {
                            tl
                        }) as u16;
                    }
                }
                return;
            }
        }
    }

    std::thread_local! {
        static PRED_SCRATCH: std::cell::RefCell<Vec<i32>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    PRED_SCRATCH.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.len() < w * h {
            guard.resize(w * h, 0);
        }
        let pred = &mut guard[..w * h];
        if let Some(fmode) = filter {
            filter_intra(pred, &mut above, &mut left, w, h, fmode, bd);
        } else {
            let p_angle = mode_to_angle(mode) + angle_delta * 3;
            directional(pred, &mut above, &mut left, w, h, p_angle, x, y, e, smooth, edge_filter, bd);
        }
        for i in 0..h {
            let row = (y + i) * p.stride + x;
            for j in 0..w {
                p.data[row + j] = pred[i * w + j] as u16;
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn directional(pred: &mut [i32], above: &mut [i32; 288], left: &mut [i32; 288], w: usize, h: usize, p_angle: i32, x: usize, y: usize, e: &Edges, smooth: bool, edge_filter: bool, bd: u32) {
    let mut up_above = false;
    let mut up_left = false;
    if edge_filter {
        if p_angle != 90 && p_angle != 180 {
            if p_angle > 90 && p_angle < 180 && w + h >= 24 {
                let v = round2(left[OFF] * 5 + above[OFF - 1] * 6 + above[OFF] * 5, 4);
                left[OFF - 1] = v;
                above[OFF - 1] = v;
            }
            if e.have_above {
                let s = strength(w, h, smooth, p_angle - 90);
                let num_px = w.min((e.max_x - x as i32 + 1) as usize) + if p_angle < 90 { h } else { 0 } + 1;
                filter_edge(above, num_px, s);
            }
            if e.have_left {
                let s = strength(w, h, smooth, p_angle - 180);
                let num_px = h.min((e.max_y - y as i32 + 1) as usize) + if p_angle > 180 { w } else { 0 } + 1;
                filter_edge(left, num_px, s);
            }
        }
        up_above = use_upsample(w, h, smooth, p_angle - 90);
        if up_above {
            let num_px = w + if p_angle < 90 { h } else { 0 };
            upsample_edge(above, num_px, bd);
        }
        up_left = use_upsample(w, h, smooth, p_angle - 180);
        if up_left {
            let num_px = h + if p_angle > 180 { w } else { 0 };
            upsample_edge(left, num_px, bd);
        }
    }
    let (ua, ul) = (up_above as i32, up_left as i32);
    let at = |buf: &[i32; 288], i: i32| buf[(OFF as i32 + i) as usize];
    if p_angle < 90 {
        let dx = dr(p_angle);
        let max_base_x = ((w + h - 1) as i32) << ua;
        for i in 0..h {
            for j in 0..w {
                let idx = (i as i32 + 1) * dx;
                let base = (idx >> (6 - ua)) + ((j as i32) << ua);
                let shift = ((idx << ua) >> 1) & 0x1F;
                pred[i * w + j] = if base < max_base_x {
                    round2(at(above, base) * (32 - shift) + at(above, base + 1) * shift, 5)
                } else {
                    at(above, max_base_x)
                };
            }
        }
    } else if p_angle > 90 && p_angle < 180 {
        let dx = dr(180 - p_angle);
        let dy = dr(p_angle - 90);
        for i in 0..h {
            for j in 0..w {
                let idx = ((j as i32) << 6) - (i as i32 + 1) * dx;
                let base = idx >> (6 - ua);
                if base >= -(1 << ua) {
                    let shift = ((idx << ua) >> 1) & 0x1F;
                    pred[i * w + j] = round2(at(above, base) * (32 - shift) + at(above, base + 1) * shift, 5);
                } else {
                    let idx = ((i as i32) << 6) - (j as i32 + 1) * dy;
                    let base = idx >> (6 - ul);
                    let shift = ((idx << ul) >> 1) & 0x1F;
                    pred[i * w + j] = round2(at(left, base) * (32 - shift) + at(left, base + 1) * shift, 5);
                }
            }
        }
    } else if p_angle > 180 {
        let dy = dr(270 - p_angle);
        for i in 0..h {
            for j in 0..w {
                let idx = (j as i32 + 1) * dy;
                let base = (idx >> (6 - ul)) + ((i as i32) << ul);
                let shift = ((idx << ul) >> 1) & 0x1F;
                pred[i * w + j] = round2(at(left, base) * (32 - shift) + at(left, base + 1) * shift, 5);
            }
        }
    } else if p_angle == 90 {
        for i in 0..h {
            for j in 0..w {
                pred[i * w + j] = above[OFF + j];
            }
        }
    } else {
        for i in 0..h {
            for j in 0..w {
                pred[i * w + j] = left[OFF + i];
            }
        }
    }
}

fn dr(angle: i32) -> i32 {
    dr_intra_derivative(angle)
}

/// The recursive filter intra predictor (7.11.2.3), four-by-two cells at a time.
fn filter_intra(pred: &mut [i32], above: &mut [i32; 288], left: &mut [i32; 288], w: usize, h: usize, mode: u8, bd: u32) {
    let max = (1 << bd) - 1;
    let taps = &INTRA_FILTER_TAPS[mode as usize];
    for i2 in 0..h / 2 {
        for j4 in 0..w / 4 {
            let mut pv = [0i32; 7];
            for (i, v) in pv.iter_mut().enumerate() {
                *v = if i < 5 {
                    if i2 == 0 {
                        above[(OFF as i32 + (j4 * 4) as i32 + i as i32 - 1) as usize]
                    } else if j4 == 0 && i == 0 {
                        left[OFF + (i2 * 2) - 1]
                    } else {
                        pred[(i2 * 2 - 1) * w + (j4 * 4 + i - 1)]
                    }
                } else if j4 == 0 {
                    left[OFF + (i2 * 2) + i - 5]
                } else {
                    pred[((i2 * 2) + i - 5) * w + (j4 * 4 - 1)]
                };
            }
            for i in 0..2 {
                for j in 0..4 {
                    let t = &taps[(i << 2) + j];
                    let pr: i32 = (0..7).map(|k| t[k] as i32 * pv[k]).sum();
                    pred[(i2 * 2 + i) * w + j4 * 4 + j] = round2_signed(pr, 4).clamp(0, max);
                }
            }
        }
    }
}

/// Chroma from luma (7.11.5): `dc` is the chroma prediction in place at (x, y) of size `w` by `h`;
/// `luma` is the reconstructed luma, read up to `max_w` by `max_h` samples (the coded luma extent).
#[allow(clippy::too_many_arguments)]
pub fn predict_cfl(c: &mut Plane, x: usize, y: usize, log2w: u32, log2h: u32, sub_x: u32, sub_y: u32, alpha: i32, luma: &Plane, max_w: usize, max_h: usize, bd: u32) {
    let (w, h) = (1usize << log2w, 1usize << log2h);
    let mut stack = [0i32; 1024];
    let mut heap = Vec::new();
    let l: &mut [i32] = if w * h <= stack.len() {
        &mut stack[..w * h]
    } else {
        heap.resize(w * h, 0);
        &mut heap[..w * h]
    };
    let mut sum = 0i32;
    for i in 0..h {
        for j in 0..w {
            let lx = ((x + j) << sub_x).min(max_w - (1 << sub_x));
            let ly = ((y + i) << sub_y).min(max_h - (1 << sub_y));
            let mut t = 0;
            for dy in 0..=sub_y as usize {
                for dx in 0..=sub_x as usize {
                    t += luma.at(lx + dx, ly + dy);
                }
            }
            let v = t << (3 - sub_x - sub_y);
            l[i * w + j] = v;
            sum += v;
        }
    }
    let avg = round2(sum, log2w + log2h);
    let max = (1 << bd) - 1;
    for i in 0..h {
        for j in 0..w {
            let idx = (y + i) * c.stride + x + j;
            let dc = c.data[idx] as i32;
            let scaled = round2_signed(alpha * (l[i * w + j] - avg), 6);
            c.data[idx] = (dc + scaled).clamp(0, max) as u16;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn smooth_avx2(dst: &mut [u16], stride: usize, w: usize, h: usize, above: &[i32], left: &[i32], wx: &[u8], wy: &[u8], bl: i32, tr: i32) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let ap = above.as_ptr();
    let wxp = wx.as_ptr();
    let v256 = _mm256_set1_epi32(256);
    let vtr = _mm256_set1_epi32(tr);
    let vrnd = _mm256_set1_epi32(256);
    for i in 0..h {
        let wyi = wy[i] as i32;
        let vwy = _mm256_set1_epi32(wyi);
        let vwbl = _mm256_set1_epi32((256 - wyi) * bl);
        let vli = _mm256_set1_epi32(left[i]);
        let dr = dp.add(i * stride);
        let mut j = 0usize;
        while j + 8 <= w {
            let va = _mm256_loadu_si256(ap.add(j).cast());
            let vwx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(wxp.add(j).cast()));
            let s = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(vwy, va), vwbl),
                _mm256_add_epi32(_mm256_mullo_epi32(vwx, vli), _mm256_mullo_epi32(_mm256_sub_epi32(v256, vwx), vtr)),
            );
            let r = _mm256_srai_epi32::<9>(_mm256_add_epi32(s, vrnd));
            _mm_storeu_si128(dr.add(j).cast(), _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r)));
            j += 8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn smooth_v_avx2(dst: &mut [u16], stride: usize, w: usize, h: usize, above: &[i32], wy: &[u8], bl: i32) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let ap = above.as_ptr();
    let vrnd = _mm256_set1_epi32(128);
    for i in 0..h {
        let wyi = wy[i] as i32;
        let vwy = _mm256_set1_epi32(wyi);
        let vwbl = _mm256_set1_epi32((256 - wyi) * bl);
        let dr = dp.add(i * stride);
        let mut j = 0usize;
        while j + 8 <= w {
            let va = _mm256_loadu_si256(ap.add(j).cast());
            let r = _mm256_srai_epi32::<8>(_mm256_add_epi32(_mm256_add_epi32(_mm256_mullo_epi32(vwy, va), vwbl), vrnd));
            _mm_storeu_si128(dr.add(j).cast(), _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r)));
            j += 8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn smooth_h_avx2(dst: &mut [u16], stride: usize, w: usize, h: usize, left: &[i32], wx: &[u8], tr: i32) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let wxp = wx.as_ptr();
    let v256 = _mm256_set1_epi32(256);
    let vtr = _mm256_set1_epi32(tr);
    let vrnd = _mm256_set1_epi32(128);
    for i in 0..h {
        let vli = _mm256_set1_epi32(left[i]);
        let dr = dp.add(i * stride);
        let mut j = 0usize;
        while j + 8 <= w {
            let vwx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(wxp.add(j).cast()));
            let s = _mm256_add_epi32(_mm256_mullo_epi32(vwx, vli), _mm256_mullo_epi32(_mm256_sub_epi32(v256, vwx), vtr));
            let r = _mm256_srai_epi32::<8>(_mm256_add_epi32(s, vrnd));
            _mm_storeu_si128(dr.add(j).cast(), _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r)));
            j += 8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn paeth_avx2(dst: &mut [u16], stride: usize, w: usize, h: usize, above: &[i32], left: &[i32], tl: i32) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let ap = above.as_ptr();
    let vtl = _mm256_set1_epi32(tl);
    for i in 0..h {
        let vl = _mm256_set1_epi32(left[i]);
        let vltl = _mm256_sub_epi32(vl, vtl);
        let dr = dp.add(i * stride);
        let mut j = 0usize;
        while j + 8 <= w {
            let vt = _mm256_loadu_si256(ap.add(j).cast());
            let vb = _mm256_add_epi32(vt, vltl);
            let pl = _mm256_abs_epi32(_mm256_sub_epi32(vb, vl));
            let pt = _mm256_abs_epi32(_mm256_sub_epi32(vb, vt));
            let ptl = _mm256_abs_epi32(_mm256_sub_epi32(vb, vtl));
            // `pl <= pt && pl <= ptl` -> `l`; else if `pt <= ptl` -> `t`; else `tl`.
            let t_le_tl = _mm256_or_si256(_mm256_cmpgt_epi32(ptl, pt), _mm256_cmpeq_epi32(pt, ptl));
            let t_or_tl = _mm256_blendv_epi8(vtl, vt, t_le_tl);
            let l_le_t = _mm256_or_si256(_mm256_cmpgt_epi32(pt, pl), _mm256_cmpeq_epi32(pl, pt));
            let l_le_tl = _mm256_or_si256(_mm256_cmpgt_epi32(ptl, pl), _mm256_cmpeq_epi32(pl, ptl));
            let res = _mm256_blendv_epi8(t_or_tl, vl, _mm256_and_si256(l_le_t, l_le_tl));
            _mm_storeu_si128(dr.add(j).cast(), _mm_packus_epi32(_mm256_castsi256_si128(res), _mm256_extracti128_si256::<1>(res)));
            j += 8;
        }
    }
}

/// Native 8-bit `filter_edge` over `u8` edge buffer (weights sum to 16 and are non-negative, so
/// results stay in `0..=255`).
fn filter_edge_u8(buf: &mut [u8], sz: usize, strength: u8) {
    if strength == 0 {
        return;
    }
    let mut edge = [0u8; 300];
    edge[..sz].copy_from_slice(&buf[OFF - 1..OFF - 1 + sz]);
    let k = &INTRA_EDGE_KERNEL[strength as usize - 1];
    for i in 1..sz {
        let s = k[0] * edge[i.saturating_sub(2)] as i32
            + k[1] * edge[i - 1] as i32
            + k[2] * edge[i] as i32
            + k[3] * edge[(i + 1).min(sz - 1)] as i32
            + k[4] * edge[(i + 2).min(sz - 1)] as i32;
        buf[OFF - 1 + i] = ((s + 8) >> 4) as u8;
    }
}

/// Native 8-bit `upsample_edge` over `u8` edge buffer.
fn upsample_edge_u8(buf: &mut [u8], num_px: usize) {
    let mut dup = [0u8; 300];
    dup[0] = buf[OFF - 1];
    dup[1..num_px + 2].copy_from_slice(&buf[OFF - 1..OFF + num_px]);
    dup[num_px + 2] = buf[OFF + num_px - 1];
    buf[OFF - 2] = dup[0];
    for i in 0..num_px {
        let s = -(dup[i] as i32) + 9 * dup[i + 1] as i32 + 9 * dup[i + 2] as i32 - dup[i + 3] as i32;
        buf[OFF + 2 * i - 1] = round2(s, 4).clamp(0, 255) as u8;
        buf[OFF + 2 * i] = dup[i + 2];
    }
}

/// Native 8-bit intra prediction directly into `Plane8` (zero `PRED_SCRATCH` TLS, AVX2 kernels).
#[allow(clippy::too_many_arguments)]
pub fn predict_intra_u8(p: &mut Plane8, x: usize, y: usize, log2w: u32, log2h: u32, mode: u8, angle_delta: i32, filter: Option<u8>, e: &Edges, smooth: bool, edge_filter: bool) {
    let (w, h) = (1usize << log2w, 1usize << log2h);
    let mut above = [0u8; 288];
    let mut left = [0u8; 288];
    let (xi, yi) = (x as i32, y as i32);
    let n = w + h;
    if !e.have_above && e.have_left {
        above[OFF..OFF + n].fill(p.data[y * p.stride + x - 1]);
    } else if !e.have_above {
        above[OFF..OFF + n].fill(127);
    } else {
        let limit = e.max_x.min(xi + if e.have_above_right { 2 * w as i32 } else { w as i32 } - 1);
        let row = (y - 1) * p.stride;
        let copy_n = ((limit - xi + 1).max(0) as usize).min(n);
        if copy_n > 0 {
            above[OFF..OFF + copy_n].copy_from_slice(&p.data[row + x..row + x + copy_n]);
        }
        if copy_n < n {
            let last = p.data[row + limit as usize];
            above[OFF + copy_n..OFF + n].fill(last);
        }
    }
    if !e.have_left && e.have_above {
        left[OFF..OFF + n].fill(p.data[(y - 1) * p.stride + x]);
    } else if !e.have_left {
        left[OFF..OFF + n].fill(129);
    } else {
        let limit = e.max_y.min(yi + if e.have_below_left { 2 * h as i32 } else { h as i32 } - 1);
        let copy_n = ((limit - yi + 1).max(0) as usize).min(n);
        let stride = p.stride;
        let mut idx = y * stride + x - 1;
        for i in 0..copy_n {
            left[OFF + i] = p.data[idx];
            idx += stride;
        }
        if copy_n < n {
            let last = p.data[limit as usize * stride + x - 1];
            left[OFF + copy_n..OFF + n].fill(last);
        }
    }
    let corner = if e.have_above && e.have_left {
        p.data[(y - 1) * p.stride + x - 1]
    } else if e.have_above {
        p.data[(y - 1) * p.stride + x]
    } else if e.have_left {
        p.data[y * p.stride + x - 1]
    } else {
        128
    };
    above[OFF - 1] = corner;
    left[OFF - 1] = corner;

    let stride = p.stride;
    if filter.is_none() && (mode == 1 || mode == 2) && angle_delta == 0 {
        if mode == 1 {
            let a = &above[OFF..OFF + w];
            for i in 0..h {
                let row = (y + i) * stride + x;
                p.data[row..row + w].copy_from_slice(a);
            }
        } else {
            for i in 0..h {
                let row = (y + i) * stride + x;
                p.data[row..row + w].fill(left[OFF + i]);
            }
        }
        return;
    }

    if filter.is_none() && !(1..=8).contains(&mode) {
        match mode {
            0 => {
                let v = if e.have_above && e.have_left {
                    let s: i32 = above[OFF..OFF + w].iter().map(|&v| v as i32).sum::<i32>() + left[OFF..OFF + h].iter().map(|&v| v as i32).sum::<i32>();
                    ((s + ((w + h) >> 1) as i32) / (w + h) as i32) as u8
                } else if e.have_above {
                    let s: i32 = above[OFF..OFF + w].iter().map(|&v| v as i32).sum();
                    ((s + (w >> 1) as i32) >> log2w) as u8
                } else if e.have_left {
                    let s: i32 = left[OFF..OFF + h].iter().map(|&v| v as i32).sum();
                    ((s + (h >> 1) as i32) >> log2h) as u8
                } else {
                    128
                };
                for i in 0..h {
                    let row = (y + i) * stride + x;
                    p.data[row..row + w].fill(v);
                }
                return;
            }
            9 => {
                let wy = &SM_WEIGHTS[h..2 * h];
                let wx = &SM_WEIGHTS[w..2 * w];
                let bl = left[OFF + h - 1] as i32;
                let tr = above[OFF + w - 1] as i32;
                #[cfg(target_arch = "x86_64")]
                if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above; slices cover `w` and `h`.
                    unsafe { smooth_u8_avx2(&mut p.data[y * stride + x..], stride, w, h, &above[OFF..OFF + w], &left[OFF..OFF + h], wx, wy, bl, tr) };
                    return;
                }
                for i in 0..h {
                    let wyi = wy[i] as i32;
                    let wbl = (256 - wyi) * bl;
                    let li = left[OFF + i] as i32;
                    let row = &mut p.data[(y + i) * stride + x..(y + i) * stride + x + w];
                    for j in 0..w {
                        let wxj = wx[j] as i32;
                        let s = wyi * above[OFF + j] as i32 + wbl + wxj * li + (256 - wxj) * tr;
                        row[j] = round2(s, 9) as u8;
                    }
                }
                return;
            }
            10 => {
                let wy = &SM_WEIGHTS[h..2 * h];
                let bl = left[OFF + h - 1] as i32;
                #[cfg(target_arch = "x86_64")]
                if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above.
                    unsafe { smooth_v_u8_avx2(&mut p.data[y * stride + x..], stride, w, h, &above[OFF..OFF + w], wy, bl) };
                    return;
                }
                for i in 0..h {
                    let wyi = wy[i] as i32;
                    let wbl = (256 - wyi) * bl;
                    let row = &mut p.data[(y + i) * stride + x..(y + i) * stride + x + w];
                    for j in 0..w {
                        row[j] = round2(wyi * above[OFF + j] as i32 + wbl, 8) as u8;
                    }
                }
                return;
            }
            11 => {
                let wx = &SM_WEIGHTS[w..2 * w];
                let tr = above[OFF + w - 1] as i32;
                #[cfg(target_arch = "x86_64")]
                if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above.
                    unsafe { smooth_h_u8_avx2(&mut p.data[y * stride + x..], stride, w, h, &left[OFF..OFF + h], wx, tr) };
                    return;
                }
                for i in 0..h {
                    let li = left[OFF + i] as i32;
                    let row = &mut p.data[(y + i) * stride + x..(y + i) * stride + x + w];
                    for j in 0..w {
                        let wxj = wx[j] as i32;
                        row[j] = round2(wxj * li + (256 - wxj) * tr, 8) as u8;
                    }
                }
                return;
            }
            _ => {
                let tl = above[OFF - 1] as i32;
                #[cfg(target_arch = "x86_64")]
                if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above.
                    unsafe { paeth_u8_avx2(&mut p.data[y * stride + x..], stride, w, h, &above[OFF..OFF + w], &left[OFF..OFF + h], tl) };
                    return;
                }
                for i in 0..h {
                    let l = left[OFF + i] as i32;
                    let row = &mut p.data[(y + i) * stride + x..(y + i) * stride + x + w];
                    for j in 0..w {
                        let t = above[OFF + j] as i32;
                        let b = t + l - tl;
                        let pl = (b - l).abs();
                        let pt = (b - t).abs();
                        let ptl = (b - tl).abs();
                        row[j] = (if pl <= pt && pl <= ptl {
                            l
                        } else if pt <= ptl {
                            t
                        } else {
                            tl
                        }) as u8;
                    }
                }
                return;
            }
        }
    }

    if let Some(fmode) = filter {
        filter_intra_u8(&mut p.data[y * stride + x..], stride, &above, &left, w, h, fmode);
    } else {
        let p_angle = mode_to_angle(mode) + angle_delta * 3;
        directional_u8(&mut p.data[y * stride + x..], stride, &mut above, &mut left, w, h, p_angle, x, y, e, smooth, edge_filter);
    }
}

#[allow(clippy::too_many_arguments)]
fn directional_u8(
    dst: &mut [u8],
    stride: usize,
    above: &mut [u8; 288],
    left: &mut [u8; 288],
    w: usize,
    h: usize,
    p_angle: i32,
    x: usize,
    y: usize,
    e: &Edges,
    smooth: bool,
    edge_filter: bool,
) {
    let mut up_above = false;
    let mut up_left = false;
    if edge_filter {
        if p_angle != 90 && p_angle != 180 {
            if p_angle > 90 && p_angle < 180 && w + h >= 24 {
                let v = round2(left[OFF] as i32 * 5 + above[OFF - 1] as i32 * 6 + above[OFF] as i32 * 5, 4) as u8;
                left[OFF - 1] = v;
                above[OFF - 1] = v;
            }
            if e.have_above {
                let s = strength(w, h, smooth, p_angle - 90);
                let num_px = w.min((e.max_x - x as i32 + 1) as usize) + if p_angle < 90 { h } else { 0 } + 1;
                filter_edge_u8(above, num_px, s);
            }
            if e.have_left {
                let s = strength(w, h, smooth, p_angle - 180);
                let num_px = h.min((e.max_y - y as i32 + 1) as usize) + if p_angle > 180 { w } else { 0 } + 1;
                filter_edge_u8(left, num_px, s);
            }
        }
        up_above = use_upsample(w, h, smooth, p_angle - 90);
        if up_above {
            let num_px = w + if p_angle < 90 { h } else { 0 };
            upsample_edge_u8(above, num_px);
        }
        up_left = use_upsample(w, h, smooth, p_angle - 180);
        if up_left {
            let num_px = h + if p_angle > 180 { w } else { 0 };
            upsample_edge_u8(left, num_px);
        }
    }
    let (ua, ul) = (up_above as i32, up_left as i32);
    let at = |buf: &[u8; 288], i: i32| buf[(OFF as i32 + i) as usize] as i32;
    if p_angle < 90 {
        let dx = dr(p_angle);
        let max_base_x = ((w + h - 1) as i32) << ua;
        #[cfg(target_arch = "x86_64")]
        if ua == 0 && w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 checked above; `ua == 0` so stride in `above` is 1 byte per column.
            unsafe { dir_z1_u8_avx2(dst, stride, above, w, h, dx, max_base_x) };
            return;
        }
        for i in 0..h {
            let row = &mut dst[i * stride..i * stride + w];
            let idx = (i as i32 + 1) * dx;
            let base0 = idx >> (6 - ua);
            let shift = ((idx << ua) >> 1) & 0x1F;
            let w0 = 32 - shift;
            let step = 1i32 << ua;
            let last_v = at(above, max_base_x) as u8;
            for (j, out) in row.iter_mut().enumerate() {
                let base = base0 + (j as i32) * step;
                *out = if base < max_base_x {
                    round2(at(above, base) * w0 + at(above, base + 1) * shift, 5) as u8
                } else {
                    last_v
                };
            }
        }
    } else if p_angle > 90 && p_angle < 180 {
        let dx = dr(180 - p_angle);
        let dy = dr(p_angle - 90);
        let min_base = -(1 << ua);
        for i in 0..h {
            let row = &mut dst[i * stride..i * stride + w];
            let a_off = (i as i32 + 1) * dx;
            for (j, out) in row.iter_mut().enumerate() {
                let idx = ((j as i32) << 6) - a_off;
                let base = idx >> (6 - ua);
                if base >= min_base {
                    let shift = ((idx << ua) >> 1) & 0x1F;
                    *out = round2(at(above, base) * (32 - shift) + at(above, base + 1) * shift, 5) as u8;
                } else {
                    let idx = ((i as i32) << 6) - (j as i32 + 1) * dy;
                    let base = idx >> (6 - ul);
                    let shift = ((idx << ul) >> 1) & 0x1F;
                    *out = round2(at(left, base) * (32 - shift) + at(left, base + 1) * shift, 5) as u8;
                }
            }
        }
    } else if p_angle > 180 {
        let dy = dr(270 - p_angle);
        for i in 0..h {
            let row = &mut dst[i * stride..i * stride + w];
            let i_ul = (i as i32) << ul;
            for (j, out) in row.iter_mut().enumerate() {
                let idx = (j as i32 + 1) * dy;
                let base = (idx >> (6 - ul)) + i_ul;
                let shift = ((idx << ul) >> 1) & 0x1F;
                *out = round2(at(left, base) * (32 - shift) + at(left, base + 1) * shift, 5) as u8;
            }
        }
    } else if p_angle == 90 {
        let a = &above[OFF..OFF + w];
        for i in 0..h {
            dst[i * stride..i * stride + w].copy_from_slice(a);
        }
    } else {
        for i in 0..h {
            dst[i * stride..i * stride + w].fill(left[OFF + i]);
        }
    }
}

/// Recursive 4x2 filter intra directly into strided `u8` destination (zero scratch buffer).
fn filter_intra_u8(dst: &mut [u8], stride: usize, above: &[u8; 288], left: &[u8; 288], w: usize, h: usize, mode: u8) {
    let taps = &INTRA_FILTER_TAPS[mode as usize];
    for i2 in 0..h / 2 {
        for j4 in 0..w / 4 {
            let mut pv = [0i32; 7];
            for (i, v) in pv.iter_mut().enumerate() {
                *v = if i < 5 {
                    if i2 == 0 {
                        above[(OFF as i32 + (j4 * 4) as i32 + i as i32 - 1) as usize] as i32
                    } else if j4 == 0 && i == 0 {
                        left[OFF + (i2 * 2) - 1] as i32
                    } else {
                        dst[(i2 * 2 - 1) * stride + (j4 * 4 + i - 1)] as i32
                    }
                } else if j4 == 0 {
                    left[OFF + (i2 * 2) + i - 5] as i32
                } else {
                    dst[(i2 * 2 + i - 5) * stride + (j4 * 4 - 1)] as i32
                };
            }
            for i in 0..2 {
                let row = &mut dst[(i2 * 2 + i) * stride + j4 * 4..];
                for j in 0..4 {
                    let t = &taps[(i << 2) + j];
                    let pr = t[0] as i32 * pv[0]
                        + t[1] as i32 * pv[1]
                        + t[2] as i32 * pv[2]
                        + t[3] as i32 * pv[3]
                        + t[4] as i32 * pv[4]
                        + t[5] as i32 * pv[5]
                        + t[6] as i32 * pv[6];
                    row[j] = round2_signed(pr, 4).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// Native 8-bit Chroma from Luma (7.11.5) directly on `Plane8` with AVX2 4:2:0 fast path.
#[allow(clippy::too_many_arguments)]
pub fn predict_cfl_u8(c: &mut Plane8, x: usize, y: usize, log2w: u32, log2h: u32, sub_x: u32, sub_y: u32, alpha: i32, luma: &Plane8, max_w: usize, max_h: usize) {
    let (w, h) = (1usize << log2w, 1usize << log2h);
    let mut stack = [0i16; 1024];
    let mut heap = Vec::new();
    let l: &mut [i16] = if w * h <= stack.len() {
        &mut stack[..w * h]
    } else {
        heap.resize(w * h, 0);
        &mut heap[..w * h]
    };
    let mut sum = 0i32;
    let inside = ((x + w) << sub_x) <= max_w && ((y + h) << sub_y) <= max_h;
    if inside && sub_x == 1 && sub_y == 1 {
        let lstride = luma.stride;
        for i in 0..h {
            let r0 = &luma.data[(2 * (y + i)) * lstride + 2 * x..];
            let r1 = &luma.data[(2 * (y + i) + 1) * lstride + 2 * x..];
            let dst = &mut l[i * w..i * w + w];
            for j in 0..w {
                let v = (r0[2 * j] as i32 + r0[2 * j + 1] as i32 + r1[2 * j] as i32 + r1[2 * j + 1] as i32) << 1;
                dst[j] = v as i16;
                sum += v;
            }
        }
    } else {
        let lstride = luma.stride;
        for i in 0..h {
            let ly = ((y + i) << sub_y).min(max_h - (1 << sub_y));
            let dst = &mut l[i * w..i * w + w];
            for j in 0..w {
                let lx = ((x + j) << sub_x).min(max_w - (1 << sub_x));
                let mut t = 0i32;
                for dy in 0..=sub_y as usize {
                    let row = (ly + dy) * lstride + lx;
                    for dx in 0..=sub_x as usize {
                        t += luma.data[row + dx] as i32;
                    }
                }
                let v = t << (3 - sub_x - sub_y);
                dst[j] = v as i16;
                sum += v;
            }
        }
    }
    let avg = round2(sum, log2w + log2h);
    let cstride = c.stride;
    #[cfg(target_arch = "x86_64")]
    if w >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 checked above; `l` has `w * h` elements and `c.data` covers `h` rows.
        unsafe { cfl_apply_u8_avx2(&mut c.data[y * cstride + x..], cstride, l, w, h, avg, alpha) };
        return;
    }
    for i in 0..h {
        let row = &mut c.data[(y + i) * cstride + x..(y + i) * cstride + x + w];
        let lrow = &l[i * w..i * w + w];
        for j in 0..w {
            let dc = row[j] as i32;
            let scaled = round2_signed(alpha * (lrow[j] as i32 - avg), 6);
            row[j] = (dc + scaled).clamp(0, 255) as u8;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dir_z1_u8_avx2(dst: &mut [u8], stride: usize, above: &[u8; 288], w: usize, h: usize, dx: i32, max_base_x: i32) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let ap = above.as_ptr().add(OFF);
    let last_v = *ap.add(max_base_x as usize);
    let v16 = _mm256_set1_epi16(16);
    let v16_128 = _mm_set1_epi16(16);
    for i in 0..h {
        let idx = (i as i32 + 1) * dx;
        let base0 = idx >> 6;
        let shift = (idx >> 1) & 0x1F;
        let dr = dp.add(i * stride);
        if base0 >= max_base_x {
            std::ptr::write_bytes(dr, last_v, w);
            continue;
        }
        let max_j = (max_base_x - base0).min(w as i32) as usize;
        if shift == 0 {
            std::ptr::copy_nonoverlapping(ap.add(base0 as usize), dr, max_j);
            if max_j < w {
                std::ptr::write_bytes(dr.add(max_j), last_v, w - max_j);
            }
            continue;
        }
        let pair_w = ((32 - shift) as u8 as u16) | ((shift as u8 as u16) << 8);
        let vw = _mm256_set1_epi16(pair_w as i16);
        let vw128 = _mm_set1_epi16(pair_w as i16);
        let sp = ap.add(base0 as usize);
        let mut j = 0usize;
        while j + 16 <= max_j {
            let a0 = _mm_loadu_si128(sp.add(j).cast());
            let a1 = _mm_loadu_si128(sp.add(j + 1).cast());
            let p_lo = _mm_unpacklo_epi8(a0, a1);
            let p_hi = _mm_unpackhi_epi8(a0, a1);
            let p = _mm256_set_m128i(p_hi, p_lo);
            let s = _mm256_srli_epi16::<5>(_mm256_add_epi16(_mm256_maddubs_epi16(p, vw), v16));
            let lo = _mm256_castsi256_si128(s);
            let hi = _mm256_extracti128_si256::<1>(s);
            _mm_storeu_si128(dr.add(j).cast(), _mm_packus_epi16(lo, hi));
            j += 16;
        }
        if j + 8 <= max_j {
            let a0 = _mm_loadl_epi64(sp.add(j).cast());
            let a1 = _mm_loadl_epi64(sp.add(j + 1).cast());
            let p = _mm_unpacklo_epi8(a0, a1);
            let s = _mm_srli_epi16::<5>(_mm_add_epi16(_mm_maddubs_epi16(p, vw128), v16_128));
            _mm_storel_epi64(dr.add(j).cast(), _mm_packus_epi16(s, s));
            j += 8;
        }
        let w0 = 32 - shift;
        while j < max_j {
            *dr.add(j) = ((*sp.add(j) as i32 * w0 + *sp.add(j + 1) as i32 * shift + 16) >> 5) as u8;
            j += 1;
        }
        if max_j < w {
            std::ptr::write_bytes(dr.add(max_j), last_v, w - max_j);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn smooth_u8_avx2(dst: &mut [u8], stride: usize, w: usize, h: usize, above: &[u8], left: &[u8], wx: &[u8], wy: &[u8], bl: i32, tr: i32) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let ap = above.as_ptr();
    let wxp = wx.as_ptr();
    let v256 = _mm256_set1_epi32(256);
    let vtr = _mm256_set1_epi32(tr);
    let vrnd = _mm256_set1_epi32(256);
    for i in 0..h {
        let wyi = wy[i] as i32;
        let vwy = _mm256_set1_epi32(wyi);
        let vwbl = _mm256_set1_epi32((256 - wyi) * bl);
        let vli = _mm256_set1_epi32(left[i] as i32);
        let dr = dp.add(i * stride);
        let mut j = 0usize;
        while j + 16 <= w {
            let va0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ap.add(j).cast()));
            let vwx0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(wxp.add(j).cast()));
            let s0 = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(vwy, va0), vwbl),
                _mm256_add_epi32(_mm256_mullo_epi32(vwx0, vli), _mm256_mullo_epi32(_mm256_sub_epi32(v256, vwx0), vtr)),
            );
            let r0 = _mm256_srai_epi32::<9>(_mm256_add_epi32(s0, vrnd));
            let va1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ap.add(j + 8).cast()));
            let vwx1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(wxp.add(j + 8).cast()));
            let s1 = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(vwy, va1), vwbl),
                _mm256_add_epi32(_mm256_mullo_epi32(vwx1, vli), _mm256_mullo_epi32(_mm256_sub_epi32(v256, vwx1), vtr)),
            );
            let r1 = _mm256_srai_epi32::<9>(_mm256_add_epi32(s1, vrnd));
            let p0 = _mm_packus_epi32(_mm256_castsi256_si128(r0), _mm256_extracti128_si256::<1>(r0));
            let p1 = _mm_packus_epi32(_mm256_castsi256_si128(r1), _mm256_extracti128_si256::<1>(r1));
            _mm_storeu_si128(dr.add(j).cast(), _mm_packus_epi16(p0, p1));
            j += 16;
        }
        if j + 8 <= w {
            let va = _mm256_cvtepu8_epi32(_mm_loadl_epi64(ap.add(j).cast()));
            let vwx = _mm256_cvtepu8_epi32(_mm_loadl_epi64(wxp.add(j).cast()));
            let s = _mm256_add_epi32(
                _mm256_add_epi32(_mm256_mullo_epi32(vwy, va), vwbl),
                _mm256_add_epi32(_mm256_mullo_epi32(vwx, vli), _mm256_mullo_epi32(_mm256_sub_epi32(v256, vwx), vtr)),
            );
            let r = _mm256_srai_epi32::<9>(_mm256_add_epi32(s, vrnd));
            let p16 = _mm_packus_epi32(_mm256_castsi256_si128(r), _mm256_extracti128_si256::<1>(r));
            _mm_storel_epi64(dr.add(j).cast(), _mm_packus_epi16(p16, p16));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn smooth_v_u8_avx2(dst: &mut [u8], stride: usize, w: usize, h: usize, above: &[u8], wy: &[u8], bl: i32) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let ap = above.as_ptr();
    let vrnd = _mm256_set1_epi16(128);
    let vrnd128 = _mm_set1_epi16(128);
    for i in 0..h {
        let wyi = wy[i] as i32;
        let vwy = _mm256_set1_epi16(wyi as i16);
        let vwbl = _mm256_set1_epi16(((256 - wyi) * bl) as u16 as i16);
        let dr = dp.add(i * stride);
        let mut j = 0usize;
        while j + 16 <= w {
            let va = _mm256_cvtepu8_epi16(_mm_loadu_si128(ap.add(j).cast()));
            // `wy * a + (256 - wy) * bl + 128 <= 256 * 255 + 128 = 65408 <= 65535`: exact in `u16`!
            let r = _mm256_srli_epi16::<8>(_mm256_add_epi16(_mm256_add_epi16(_mm256_mullo_epi16(vwy, va), vwbl), vrnd));
            let lo = _mm256_castsi256_si128(r);
            let hi = _mm256_extracti128_si256::<1>(r);
            _mm_storeu_si128(dr.add(j).cast(), _mm_packus_epi16(lo, hi));
            j += 16;
        }
        if j + 8 <= w {
            let va = _mm_cvtepu8_epi16(_mm_loadl_epi64(ap.add(j).cast()));
            let r = _mm_srli_epi16::<8>(_mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(_mm256_castsi256_si128(vwy), va), _mm256_castsi256_si128(vwbl)), vrnd128));
            _mm_storel_epi64(dr.add(j).cast(), _mm_packus_epi16(r, r));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn smooth_h_u8_avx2(dst: &mut [u8], stride: usize, w: usize, h: usize, left: &[u8], wx: &[u8], tr: i32) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let wxp = wx.as_ptr();
    let v256 = _mm256_set1_epi16(256);
    let vtr = _mm256_set1_epi16(tr as i16);
    let vrnd = _mm256_set1_epi16(128);
    for i in 0..h {
        let vli = _mm256_set1_epi16(left[i] as i16);
        let dr = dp.add(i * stride);
        let mut j = 0usize;
        while j + 16 <= w {
            let vwx = _mm256_cvtepu8_epi16(_mm_loadu_si128(wxp.add(j).cast()));
            let s = _mm256_add_epi16(_mm256_mullo_epi16(vwx, vli), _mm256_mullo_epi16(_mm256_sub_epi16(v256, vwx), vtr));
            let r = _mm256_srli_epi16::<8>(_mm256_add_epi16(s, vrnd));
            let lo = _mm256_castsi256_si128(r);
            let hi = _mm256_extracti128_si256::<1>(r);
            _mm_storeu_si128(dr.add(j).cast(), _mm_packus_epi16(lo, hi));
            j += 16;
        }
        if j + 8 <= w {
            let vwx = _mm_cvtepu8_epi16(_mm_loadl_epi64(wxp.add(j).cast()));
            let s = _mm_add_epi16(
                _mm_mullo_epi16(vwx, _mm256_castsi256_si128(vli)),
                _mm_mullo_epi16(_mm_sub_epi16(_mm256_castsi256_si128(v256), vwx), _mm256_castsi256_si128(vtr)),
            );
            let r = _mm_srli_epi16::<8>(_mm_add_epi16(s, _mm256_castsi256_si128(vrnd)));
            _mm_storel_epi64(dr.add(j).cast(), _mm_packus_epi16(r, r));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn paeth_u8_avx2(dst: &mut [u8], stride: usize, w: usize, h: usize, above: &[u8], left: &[u8], tl: i32) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let ap = above.as_ptr();
    let vtl = _mm256_set1_epi16(tl as i16);
    for i in 0..h {
        let vl = _mm256_set1_epi16(left[i] as i16);
        let vltl = _mm256_sub_epi16(vl, vtl);
        let dr = dp.add(i * stride);
        let mut j = 0usize;
        while j + 16 <= w {
            let vt = _mm256_cvtepu8_epi16(_mm_loadu_si128(ap.add(j).cast()));
            let vb = _mm256_add_epi16(vt, vltl);
            let pl = _mm256_abs_epi16(_mm256_sub_epi16(vb, vl));
            let pt = _mm256_abs_epi16(_mm256_sub_epi16(vb, vt));
            let ptl = _mm256_abs_epi16(_mm256_sub_epi16(vb, vtl));
            // `pl <= pt && pl <= ptl` -> `l`; else if `pt <= ptl` -> `t`; else `tl`.
            let t_le_tl = _mm256_cmpeq_epi16(_mm256_min_epi16(pt, ptl), pt);
            let t_or_tl = _mm256_blendv_epi8(vtl, vt, t_le_tl);
            let l_le_both = _mm256_cmpeq_epi16(_mm256_min_epi16(pl, _mm256_min_epi16(pt, ptl)), pl);
            let res = _mm256_blendv_epi8(t_or_tl, vl, l_le_both);
            let lo = _mm256_castsi256_si128(res);
            let hi = _mm256_extracti128_si256::<1>(res);
            _mm_storeu_si128(dr.add(j).cast(), _mm_packus_epi16(lo, hi));
            j += 16;
        }
        if j + 8 <= w {
            let vt = _mm_cvtepu8_epi16(_mm_loadl_epi64(ap.add(j).cast()));
            let vl1 = _mm256_castsi256_si128(vl);
            let vtl1 = _mm256_castsi256_si128(vtl);
            let vb = _mm_add_epi16(vt, _mm256_castsi256_si128(vltl));
            let pl = _mm_abs_epi16(_mm_sub_epi16(vb, vl1));
            let pt = _mm_abs_epi16(_mm_sub_epi16(vb, vt));
            let ptl = _mm_abs_epi16(_mm_sub_epi16(vb, vtl1));
            let t_le_tl = _mm_cmpeq_epi16(_mm_min_epi16(pt, ptl), pt);
            let t_or_tl = _mm_blendv_epi8(vtl1, vt, t_le_tl);
            let l_le_both = _mm_cmpeq_epi16(_mm_min_epi16(pl, _mm_min_epi16(pt, ptl)), pl);
            let res = _mm_blendv_epi8(t_or_tl, vl1, l_le_both);
            _mm_storel_epi64(dr.add(j).cast(), _mm_packus_epi16(res, res));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn cfl_apply_u8_avx2(dst: &mut [u8], stride: usize, l: &[i16], w: usize, h: usize, avg: i32, alpha: i32) {
    use std::arch::x86_64::*;
    let dp = dst.as_mut_ptr();
    let lp = l.as_ptr();
    let vavg = _mm256_set1_epi32(avg);
    let valpha = _mm256_set1_epi32(alpha);
    let v32 = _mm256_set1_epi32(32);
    for i in 0..h {
        let dr = dp.add(i * stride);
        let lr = lp.add(i * w);
        let mut j = 0usize;
        while j + 16 <= w {
            let d0 = _mm256_sub_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128(lr.add(j).cast())), vavg);
            let p0 = _mm256_mullo_epi32(valpha, d0);
            let s0 = _mm256_sign_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(_mm256_abs_epi32(p0), v32)), p0);
            let d1 = _mm256_sub_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128(lr.add(j + 8).cast())), vavg);
            let p1 = _mm256_mullo_epi32(valpha, d1);
            let s1 = _mm256_sign_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(_mm256_abs_epi32(p1), v32)), p1);
            let cur = _mm256_cvtepu8_epi16(_mm_loadu_si128(dr.add(j).cast()));
            let sc = _mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(s0, s1));
            let sum = _mm256_add_epi16(cur, sc);
            let lo = _mm256_castsi256_si128(sum);
            let hi = _mm256_extracti128_si256::<1>(sum);
            _mm_storeu_si128(dr.add(j).cast(), _mm_packus_epi16(lo, hi));
            j += 16;
        }
        if j + 8 <= w {
            let d0 = _mm256_sub_epi32(_mm256_cvtepi16_epi32(_mm_loadu_si128(lr.add(j).cast())), vavg);
            let p0 = _mm256_mullo_epi32(valpha, d0);
            let s0 = _mm256_sign_epi32(_mm256_srai_epi32::<6>(_mm256_add_epi32(_mm256_abs_epi32(p0), v32)), p0);
            let sc = _mm_packs_epi32(_mm256_castsi256_si128(s0), _mm256_extracti128_si256::<1>(s0));
            let cur = _mm_cvtepu8_epi16(_mm_loadl_epi64(dr.add(j).cast()));
            let sum = _mm_add_epi16(cur, sc);
            _mm_storel_epi64(dr.add(j).cast(), _mm_packus_epi16(sum, sum));
        }
    }
}

#[cfg(test)]
mod u8_tests {
    use super::*;

    #[test]
    fn ipred_u8_matches_u16_all_modes_and_sizes() {
        let mut state = 0x1234_5678u32;
        let mut next = || -> u8 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 24) as u8
        };
        let stride = 80usize;
        let mut base8 = Plane8 { data: (0..stride * 80).map(|_| next()).collect(), stride };
        let base16 = Plane { data: base8.data.iter().map(|&v| v as u16).collect(), stride };
        for &(lw, lh) in &[(2u32, 2u32), (3, 2), (2, 3), (3, 3), (4, 4), (5, 4), (5, 5)] {
            let (w, h) = (1usize << lw, 1usize << lh);
            for &(ha, hl, har, hbl) in &[(true, true, true, true), (true, true, false, false), (true, false, true, false), (false, true, false, true), (false, false, false, false)] {
                let e = Edges {
                    have_left: hl,
                    have_above: ha,
                    have_above_right: har,
                    have_below_left: hbl,
                    max_x: 75,
                    max_y: 75,
                };
                for mode in 0..=12u8 {
                    let deltas: &[i32] = if (1..=8).contains(&mode) { &[-3, 0, 2] } else { &[0] };
                    for &delta in deltas {
                        for &smooth in &[false, true] {
                            for &ef in &[false, true] {
                                let mut p8 = base8.clone();
                                let mut p16 = base16.clone();
                                predict_intra_u8(&mut p8, 8, 8, lw, lh, mode, delta, None, &e, smooth, ef);
                                predict_intra(&mut p16, 8, 8, lw, lh, mode, delta, None, &e, smooth, ef, 8);
                                for r in 0..h {
                                    for c in 0..w {
                                        assert_eq!(p8.at(8 + c, 8 + r), p16.at(8 + c, 8 + r), "w={w} h={h} mode={mode} delta={delta} smooth={smooth} ef={ef} r={r} c={c}");
                                    }
                                }
                            }
                        }
                    }
                }
                if lw <= 5 && lh <= 5 {
                    for fmode in 0..5u8 {
                        let mut p8 = base8.clone();
                        let mut p16 = base16.clone();
                        predict_intra_u8(&mut p8, 8, 8, lw, lh, 0, 0, Some(fmode), &e, false, true);
                        predict_intra(&mut p16, 8, 8, lw, lh, 0, 0, Some(fmode), &e, false, true, 8);
                        for r in 0..h {
                            for c in 0..w {
                                assert_eq!(p8.at(8 + c, 8 + r), p16.at(8 + c, 8 + r), "filter={fmode} w={w} h={h}");
                            }
                        }
                    }
                }
            }
        }
        // CfL parity across 4:2:0, 4:2:2, 4:4:4 and clipped extents.
        let luma8 = Plane8 { data: (0..stride * 80).map(|_| next()).collect(), stride };
        let luma16 = Plane { data: luma8.data.iter().map(|&v| v as u16).collect(), stride };
        for &(sx, sy) in &[(1u32, 1u32), (1, 0), (0, 0)] {
            for &(lw, lh) in &[(2u32, 2u32), (3, 3), (4, 4), (5, 4)] {
                let (w, h) = (1usize << lw, 1usize << lh);
                for &alpha in &[-16i32, -5, 0, 7, 16] {
                    let mw = (4 + w - 1) << sx;
                    let mh = (4 + h - 1) << sy;
                    let mut c8 = base8.clone();
                    let mut c16 = base16.clone();
                    predict_cfl_u8(&mut c8, 4, 4, lw, lh, sx, sy, alpha, &luma8, mw.min(72), mh.min(72));
                    predict_cfl(&mut c16, 4, 4, lw, lh, sx, sy, alpha, &luma16, mw.min(72), mh.min(72), 8);
                    for r in 0..h {
                        for c in 0..w {
                            assert_eq!(c8.at(4 + c, 4 + r), c16.at(4 + c, 4 + r), "cfl sx={sx} sy={sy} w={w} h={h} alpha={alpha}");
                        }
                    }
                }
            }
        }
        base8.data[0] = 0;
    }
}
