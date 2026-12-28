//! The deblocking loop filter (spec 7.14).

use super::block::{plane_block, FrameDec, Mi};
use super::ipred::Plane;
use super::{bands, for_each_par, Band};
use super::mvpred::{GLOBALMV, GLOBAL_GLOBALMV};
use super::tables::{MI_H_LOG2, MI_W_LOG2, TX_H_LOG2, TX_W_LOG2};

/// The mode-info rows of a band of plane rows: 64 luma rows, which is 16 mode-info rows.
const BAND_MI: usize = 16;

/// Disjoint column-strip handle for pass 1 (horizontal edges only touch columns `x..x+4`).
#[derive(Clone, Copy)]
struct SharedPlane<'a> {
    ptr: *mut u16,
    len: usize,
    stride: usize,
    _lt: std::marker::PhantomData<&'a mut [u16]>,
}

// SAFETY: pass 1 jobs operate on strictly disjoint column ranges `[col0, col1)`.
unsafe impl Send for SharedPlane<'_> {}
unsafe impl Sync for SharedPlane<'_> {}

/// Filters the edges of the frame. Each plane's vertical edges (pass 0) come first, then its
/// horizontal ones (pass 1). Vertical edges change samples of their own rows only, so bands of
/// rows run in parallel for pass 0; horizontal edges change samples of their own columns only, so
/// vertical column strips run in parallel for pass 1.
pub fn deblock(f: &mut FrameDec, threads: usize) {
    let on = |f: &FrameDec, p: usize| p == 0 || f.h.lf_level[p + 1] != 0;
    let mut planes = std::mem::replace(&mut f.planes, [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)]);
    {
        let f: &FrameDec = f;
        let geo = |p: usize| if p == 0 { (0, 0) } else { (f.ss[0], f.ss[1]) };
        let mut jobs = Vec::new();
        for (p, plane) in planes.iter_mut().enumerate().take(f.num_planes) {
            if !on(f, p) {
                continue;
            }
            let rows = 64 >> geo(p).1;
            for (k, band) in bands(plane, rows).enumerate() {
                jobs.push((p, k * BAND_MI, band));
            }
        }
        #[cfg(target_arch = "x86_64")]
        let has_sse41 = std::arch::is_x86_feature_detected!("sse4.1");
        // On AArch64 this stands for NEON, which is always there.
        #[cfg(not(target_arch = "x86_64"))]
        let has_sse41 = cfg!(target_arch = "aarch64");

        for_each_par(jobs, threads, |(p, mi0, mut band)| {
            let (sx, sy) = geo(p);
            for row in (mi0..(mi0 + BAND_MI).min(f.h.mi_rows)).step_by(1 << sy) {
                let mut col = 0;
                while col < f.h.mi_cols {
                    col += edge(f, &mut band, p, 0, row, col, sx, sy, has_sse41);
                }
            }
        });
        // Pass 1 (horizontal edges): parallel across 16-MI-col (64 luma px) vertical strips.
        let mut hjobs = Vec::new();
        for (p, plane) in planes.iter_mut().enumerate().take(f.num_planes) {
            if !on(f, p) {
                continue;
            }
            let sp = SharedPlane {
                ptr: plane.data.as_mut_ptr(),
                len: plane.data.len(),
                stride: plane.stride,
                _lt: std::marker::PhantomData,
            };
            let mut col0 = 0usize;
            while col0 < f.h.mi_cols {
                let col1 = (col0 + BAND_MI).min(f.h.mi_cols);
                hjobs.push((p, col0, col1, sp));
                col0 = col1;
            }
        }
        for_each_par(hjobs, threads, |(p, col0, col1, sp)| {
            let (sx, sy) = geo(p);
            for row in (0..f.h.mi_rows).step_by(1 << sy) {
                let mut col = col0;
                while col < col1 {
                    col += edge_raw(f, sp.ptr, sp.len, sp.stride, 0, p, 1, row, col, sx, sy, has_sse41);
                }
            }
        });
    }
    f.planes = planes;
}

/// Streams deblocking on one 64-row band of native `u8` planes: vertical edges over `vert_mi`
/// (shifted 2 MI rows ahead so Pass 1 never reads un-vertically-filtered pixels), then horizontal
/// edges over `horiz_mi`. `planes[p]` starts at plane row `row0s[p]` (`<=` every accessed row).
pub(crate) fn deblock_band_u8(
    f: &FrameDec,
    planes: &mut [&mut [u8]; 3],
    strides: [usize; 3],
    row0s: [usize; 3],
    vert_mi: std::ops::Range<usize>,
    horiz_mi: std::ops::Range<usize>,
) {
    let on = |p: usize| p == 0 || f.h.lf_level[p + 1] != 0;
    #[cfg(target_arch = "x86_64")]
    let has_sse41 = std::arch::is_x86_feature_detected!("sse4.1");
    // On AArch64 this stands for NEON, which is always there.
    #[cfg(not(target_arch = "x86_64"))]
    let has_sse41 = cfg!(target_arch = "aarch64");

    for p in 0..f.num_planes {
        if !on(p) {
            continue;
        }
        let (sx, sy) = if p == 0 { (0, 0) } else { (f.ss[0], f.ss[1]) };
        let stride = strides[p];
        let row0 = row0s[p];
        let ptr = planes[p].as_mut_ptr();
        let len = planes[p].len();
        // Align start to multiple of `1 << sy`.
        let vstart = (vert_mi.start + sy) & !sy;
        for row in (vstart..vert_mi.end).step_by(1 << sy) {
            let mut col = 0;
            while col < f.h.mi_cols {
                col += edge_raw_u8(f, ptr, len, stride, row0, p, 0, row, col, sx, sy, has_sse41);
            }
        }
        let hstart = (horiz_mi.start + sy) & !sy;
        for row in (hstart..horiz_mi.end).step_by(1 << sy) {
            let mut col = 0;
            while col < f.h.mi_cols {
                col += edge_raw_u8(f, ptr, len, stride, row0, p, 1, row, col, sx, sy, has_sse41);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn edge_raw_u8(
    f: &FrameDec,
    ptr: *mut u8,
    len: usize,
    stride: usize,
    row0: usize,
    plane: usize,
    pass: usize,
    row: usize,
    col: usize,
    sx: usize,
    sy: usize,
    has_sse41: bool,
) -> usize {
    let (xp, yp) = ((col * 4) >> sx, (row * 4) >> sy);
    let (step, found) = find_edge(f, plane, pass, row, col, sx, sy);
    let Some((size, lvl)) = found else { return step };
    let sh = f.h.lf_sharpness as i32;
    let shift = if sh > 4 { 2 } else if sh > 0 { 1 } else { 0 };
    let limit = if sh > 0 { (lvl >> shift).clamp(1, 9 - sh) } else { (lvl >> shift).max(1) };
    let lim = [limit, 2 * (lvl + 2) + limit, lvl >> 4];

    #[cfg(target_arch = "x86_64")]
    if has_sse41 {
        let n: usize = if size == 4 { 2 } else if plane > 0 { 3 } else if size == 8 { 4 } else { 7 };
        if pass == 1 {
            let base = (yp - row0) * stride + xp;
            if base >= n * stride && base + (n - 1) * stride + 3 < len {
                // SAFETY: SSE4.1 checked once per band; all reads/writes are inside `[0, len)`.
                unsafe { filter4_horiz_u8_sse41(ptr, base, stride, size, plane > 0, lim) };
                return step;
            }
        } else if xp >= n && xp + n <= stride && (yp - row0 + 3) * stride + xp + n <= len {
            // SAFETY: SSE4.1 checked once per band; 4 rows x `2*n` cols around `xp` are in-bounds.
            unsafe { filter4_vert_u8_sse41(ptr, (yp - row0) * stride + xp, stride, n, size, plane > 0, lim) };
            return step;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_sse41 {
        let n: usize = if size == 4 { 2 } else if plane > 0 { 3 } else if size == 8 { 4 } else { 7 };
        let base = (yp - row0) * stride + xp;
        if pass == 1 && base >= n * stride && base + (n - 1) * stride + 3 < len {
            // SAFETY: the `n` rows on both sides of the edge are inside `[0, len)`.
            unsafe { super::neon::deblock4::<false, _>(ptr.add(base), stride, size, plane > 0, lim, 8) };
            return step;
        }
        if pass == 0 && xp >= n && xp + n <= stride && base + 3 * stride + n <= len {
            // SAFETY: the `n` columns on both sides of the edge are in bounds in all four rows.
            unsafe { super::neon::deblock4::<true, _>(ptr.add(base), stride, size, plane > 0, lim, 8) };
            return step;
        }
    }
    let _ = has_sse41;

    for i in 0..4 {
        let (px, py) = if pass == 0 { (xp, yp + i) } else { (xp + i, yp) };
        filter_raw_u8(ptr, len, stride, row0, px, py, pass == 0, size, plane > 0, lim);
    }
    step
}

/// edge_loop_filter: the edge on the left (pass 0) or top (pass 1) of the 4x4 at (`row`, `col`).
#[allow(clippy::too_many_arguments)]
fn edge(f: &FrameDec, p: &mut Band, plane: usize, pass: usize, row: usize, col: usize, sx: usize, sy: usize, has_sse41: bool) -> usize {
    edge_raw(f, p.data.as_mut_ptr(), p.data.len(), p.stride, p.row0, plane, pass, row, col, sx, sy, has_sse41)
}

#[allow(clippy::too_many_arguments)]
fn edge_raw(
    f: &FrameDec,
    ptr: *mut u16,
    len: usize,
    stride: usize,
    row0: usize,
    plane: usize,
    pass: usize,
    row: usize,
    col: usize,
    sx: usize,
    sy: usize,
    has_sse41: bool,
) -> usize {
    let (xp, yp) = ((col * 4) >> sx, (row * 4) >> sy);
    let (step, found) = find_edge(f, plane, pass, row, col, sx, sy);
    let Some((size, lvl)) = found else { return step };
    let sh = f.h.lf_sharpness as i32;
    let shift = if sh > 4 { 2 } else if sh > 0 { 1 } else { 0 };
    let limit = if sh > 0 { (lvl >> shift).clamp(1, 9 - sh) } else { (lvl >> shift).max(1) };
    let bd = f.bd;
    let lim = [limit << (bd - 8), (2 * (lvl + 2) + limit) << (bd - 8), (lvl >> 4) << (bd - 8)];

    #[cfg(target_arch = "x86_64")]
    if bd <= 10 && has_sse41 {
        let n: usize = if size == 4 { 2 } else if plane > 0 { 3 } else if size == 8 { 4 } else { 7 };
        if pass == 1 {
            // Horizontal edge: 4 adjacent columns are contiguous in every row -> zero transpose!
            let base = (yp - row0) * stride + xp;
            if base >= n * stride && base + (n - 1) * stride + 3 < len {
                // SAFETY: SSE4.1 checked once per frame; all reads/writes are within `[0, len)` and strictly inside columns `xp..xp+4`.
                unsafe { filter4_horiz_sse41(ptr, base, stride, size, plane > 0, lim, bd) };
                return step;
            }
        } else if xp >= n && xp + n <= stride && (yp - row0 + 3) * stride + xp + n <= len {
            // SAFETY: SSE4.1 checked once per frame; all 4 rows x `2*n` columns around `xp` are in-bounds within this band.
            unsafe { filter4_vert_sse41(ptr, (yp - row0) * stride + xp, stride, n, size, plane > 0, lim, bd) };
            return step;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if bd <= 10 && has_sse41 {
        let n: usize = if size == 4 { 2 } else if plane > 0 { 3 } else if size == 8 { 4 } else { 7 };
        let base = (yp - row0) * stride + xp;
        if pass == 1 && base >= n * stride && base + (n - 1) * stride + 3 < len {
            // SAFETY: the `n` rows on both sides of the edge are inside `[0, len)`.
            unsafe { super::neon::deblock4::<false, _>(ptr.add(base), stride, size, plane > 0, lim, bd) };
            return step;
        }
        if pass == 0 && xp >= n && xp + n <= stride && base + 3 * stride + n <= len {
            // SAFETY: the `n` columns on both sides of the edge are in bounds in all four rows.
            unsafe { super::neon::deblock4::<true, _>(ptr.add(base), stride, size, plane > 0, lim, bd) };
            return step;
        }
    }
    let _ = has_sse41;

    for i in 0..4 {
        let (px, py) = if pass == 0 { (xp, yp + i) } else { (xp + i, yp) };
        filter_raw(ptr, len, stride, row0, px, py, pass == 0, size, plane > 0, lim, bd);
    }
    step
}

/// The edge on the left (pass 0) or top (pass 1) of the 4x4 of `plane` at (`row`, `col`): how many
/// columns on the next one to look at is, and the edge's filter size and level if it is filtered.
///
/// Transforms lie at multiples of their size, so nothing is filtered between here and the next one
/// in pass 0, nor all along this one in pass 1 when `row` is inside it.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn find_edge(f: &FrameDec, plane: usize, pass: usize, row: usize, col: usize, sx: usize, sy: usize) -> (usize, Option<(usize, i32)>) {
    let (x, y) = (col * 4, row * 4);
    if x >= f.h.width as usize || y >= f.h.height as usize || (pass == 1 && y == 0) {
        return (f.h.mi_cols, None);
    }
    let (xp, yp) = (x >> sx, y >> sy);
    let (row, col) = (row | sy, col | sx);
    let ls = f.lf_stride[plane];
    let at = (row >> sy) * ls + (col >> sx);
    let tx = f.lf_tx[plane][at] as usize;
    let tw = 1usize << TX_W_LOG2[tx];
    let next = ((tw - (xp & (tw - 1))) >> 2) << sx;
    let (pos, tl) = if pass == 0 { (xp, TX_W_LOG2[tx]) } else { (yp, TX_H_LOG2[tx]) };
    if pos == 0 || pos & ((1 << tl) - 1) != 0 {
        return (next, None);
    }
    let (step, prow, pcol, ptx) = if pass == 0 {
        (next, row, col - (1 << sx), f.lf_tx[plane][at - 1] as usize)
    } else {
        (1 << sx, row - (1 << sy), col, f.lf_tx[plane][at - ls] as usize)
    };
    let ptl = if pass == 0 { TX_W_LOG2[ptx] } else { TX_H_LOG2[ptx] };
    // Inside a block, an edge between two skipped inter transform blocks is not filtered.
    let (m, pm) = (f.mi_at(row, col), f.mi_at(prow, pcol));
    let psz = plane_block(m.size() as usize, sx, sy);
    let bl = if pass == 0 { MI_W_LOG2[psz] } else { MI_H_LOG2[psz] } + 2;
    if pos & ((1 << bl) - 1) != 0 && m.skip() && m.ref_frame[0] > 0 && pm.skip() && pm.ref_frame[0] > 0 {
        return (step, None);
    }
    let size = (1usize << tl.min(ptl)).min(if plane == 0 { 16 } else { 8 });
    let mut lvl = level(f, &m, row, col, plane, pass);
    if lvl == 0 {
        lvl = level(f, &pm, prow, pcol, plane, pass);
    }
    (step, (lvl != 0).then_some((size, lvl)))
}

/// adaptive_filter_strength_selection for the block `m` that covers the 4x4 at (`row`, `col`).
#[inline]
fn level(f: &FrameDec, m: &Mi, row: usize, col: usize, plane: usize, pass: usize) -> i32 {
    let h = &f.h;
    let at = row * f.mi_stride + col;
    let i = if plane == 0 { pass } else { plane + 1 };
    let dlf = f.delta_lf.get(at).map_or(0, |d| if h.delta_lf_multi { d[i] } else { d[0] } as i32);
    let mut lvl = (dlf + h.lf_level[i] as i32).clamp(0, 63);
    let seg = m.seg() as usize;
    if h.seg_enabled && h.feature_enabled[seg][1 + i] {
        lvl = (lvl + h.feature_data[seg][1 + i]).clamp(0, 63);
    }
    if h.lf_delta_enabled {
        let scale = 1 << (lvl >> 5);
        let rf = m.ref_frame[0].max(0) as usize;
        lvl += h.lf_ref_deltas[rf] * scale;
        if rf > 0 {
            let ym = m.y_mode();
            lvl += h.lf_mode_deltas[(ym != GLOBALMV && ym != GLOBAL_GLOBALMV) as usize] * scale;
        }
        lvl = lvl.clamp(0, 63);
    }
    lvl
}

/// Filters 4 contiguous horizontal-edge positions in parallel using SSE4.1 `i16` (exact for `bd <= 10`).
/// Returns the half-width of modified rows around `base` (`0` = unchanged, `2`, `3`, or `6`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter4_horiz_sse41(ptr: *mut u16, base: usize, stride: usize, size: usize, chroma: bool, lim: [i32; 3], bd: u32) -> usize {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn ad(a: __m128i, b: __m128i) -> __m128i {
        _mm_abs_epi16(_mm_sub_epi16(a, b))
    }
    #[inline(always)]
    unsafe fn le(a: __m128i, b: __m128i) -> __m128i {
        _mm_cmpeq_epi16(_mm_max_epi16(a, b), b)
    }

    let len = if size == 4 { 4 } else if chroma { 6 } else if size == 8 { 8 } else { 16 };
    let q0p = ptr.add(base);
    let s6 = _mm_loadl_epi64(q0p.sub(2 * stride).cast()); // p1
    let s7 = _mm_loadl_epi64(q0p.sub(stride).cast()); // p0
    let s8 = _mm_loadl_epi64(q0p.cast()); // q0
    let s9 = _mm_loadl_epi64(q0p.add(stride).cast()); // q1

    let vlim = _mm_set1_epi16(lim[0] as i16);
    let vblim = _mm_set1_epi16(lim[1] as i16);
    let vthr = _mm_set1_epi16(lim[2] as i16);

    let e_lhs = _mm_add_epi16(_mm_slli_epi16(ad(s7, s8), 1), _mm_srai_epi16(ad(s6, s9), 1));
    let mut active = _mm_and_si128(_mm_and_si128(le(ad(s6, s7), vlim), le(ad(s9, s8), vlim)), le(e_lhs, vblim));

    let (mut s5, mut s10, mut s4, mut s11) = (_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128());
    if len >= 6 {
        s5 = _mm_loadl_epi64(q0p.sub(3 * stride).cast());
        s10 = _mm_loadl_epi64(q0p.add(2 * stride).cast());
        active = _mm_and_si128(active, _mm_and_si128(le(ad(s5, s6), vlim), le(ad(s10, s9), vlim)));
    }
    if len >= 8 {
        s4 = _mm_loadl_epi64(q0p.sub(4 * stride).cast());
        s11 = _mm_loadl_epi64(q0p.add(3 * stride).cast());
        active = _mm_and_si128(active, _mm_and_si128(le(ad(s4, s5), vlim), le(ad(s11, s10), vlim)));
    }
    // Mask to low 4 lanes (64 bits).
    let mask_lo = _mm_cvtsi64_si128(-1i64);
    active = _mm_and_si128(active, mask_lo);
    if _mm_movemask_epi8(active) == 0 {
        return 0;
    }

    let vone = _mm_set1_epi16((1i32 << (bd - 8)) as i16);
    let flat_active = if size >= 8 {
        let mut f = _mm_and_si128(le(ad(s6, s7), vone), le(ad(s9, s8), vone));
        f = _mm_and_si128(f, _mm_and_si128(le(ad(s5, s7), vone), le(ad(s10, s8), vone)));
        if len >= 8 {
            f = _mm_and_si128(f, _mm_and_si128(le(ad(s4, s7), vone), le(ad(s11, s8), vone)));
        }
        _mm_and_si128(active, f)
    } else {
        _mm_setzero_si128()
    };

    let mut out = [_mm_setzero_si128(); 16];
    out[4] = s4;
    out[5] = s5;
    out[6] = s6;
    out[7] = s7;
    out[8] = s8;
    out[9] = s9;
    out[10] = s10;
    out[11] = s11;

    let mut flat2_active = _mm_setzero_si128();
    let mut flat2_any = false;
    if size >= 16 && _mm_movemask_epi8(flat_active) != 0 {
        let s3 = _mm_loadl_epi64(q0p.sub(5 * stride).cast());
        let s2 = _mm_loadl_epi64(q0p.sub(6 * stride).cast());
        let s1 = _mm_loadl_epi64(q0p.sub(7 * stride).cast());
        let s12 = _mm_loadl_epi64(q0p.add(4 * stride).cast());
        let s13 = _mm_loadl_epi64(q0p.add(5 * stride).cast());
        let s14 = _mm_loadl_epi64(q0p.add(6 * stride).cast());
        out[1] = s1;
        out[2] = s2;
        out[3] = s3;
        out[12] = s12;
        out[13] = s13;
        out[14] = s14;
        let g = _mm_and_si128(
            _mm_and_si128(le(ad(s3, s7), vone), le(ad(s12, s8), vone)),
            _mm_and_si128(
                _mm_and_si128(le(ad(s2, s7), vone), le(ad(s13, s8), vone)),
                _mm_and_si128(le(ad(s1, s7), vone), le(ad(s14, s8), vone)),
            ),
        );
        flat2_active = _mm_and_si128(flat_active, g);
        if _mm_movemask_epi8(flat2_active) != 0 {
            flat2_any = true;
            let s = [
                _mm_setzero_si128(),
                s1,
                s2,
                s3,
                s4,
                s5,
                s6,
                s7,
                s8,
                s9,
                s10,
                s11,
                s12,
                s13,
                s14,
                _mm_setzero_si128(),
            ];
            let v8 = _mm_set1_epi16(8);
            // win(i = -6) = 6 * s[1] + s[2] + ... + s[8]
            let mut win = _mm_add_epi16(_mm_slli_epi16(s[1], 2), _mm_slli_epi16(s[1], 1));
            for &sv in &s[2..=8] {
                win = _mm_add_epi16(win, sv);
            }
            for i in -6isize..6 {
                let idx = (8 + i) as usize;
                let t = _mm_add_epi16(win, _mm_add_epi16(_mm_add_epi16(s[idx - 1], s[idx]), s[idx + 1]));
                let sm = _mm_srai_epi16(_mm_add_epi16(t, v8), 4);
                out[idx] = _mm_blendv_epi8(out[idx], sm, flat2_active);
                let add_idx = (8 + (i + 7).min(6)) as usize;
                let sub_idx = (8 + (i - 6).max(-7)) as usize;
                win = _mm_sub_epi16(_mm_add_epi16(win, s[add_idx]), s[sub_idx]);
            }
        }
    }

    let flat1_mask = _mm_andnot_si128(flat2_active, flat_active);
    if _mm_movemask_epi8(flat1_mask) != 0 {
        let v4 = _mm_set1_epi16(4);
        if chroma {
            let w0 = _mm_add_epi16(
                _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(s5, 1), s5), _mm_slli_epi16(_mm_add_epi16(s6, s7), 1)),
                s8,
            );
            let w1 = _mm_add_epi16(_mm_add_epi16(s5, s9), _mm_slli_epi16(_mm_add_epi16(_mm_add_epi16(s6, s7), s8), 1));
            let w2 = _mm_add_epi16(_mm_add_epi16(s6, s10), _mm_slli_epi16(_mm_add_epi16(_mm_add_epi16(s7, s8), s9), 1));
            let w3 = _mm_add_epi16(
                _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(s10, 1), s10), _mm_slli_epi16(_mm_add_epi16(s8, s9), 1)),
                s7,
            );
            out[6] = _mm_blendv_epi8(out[6], _mm_srai_epi16(_mm_add_epi16(w0, v4), 3), flat1_mask);
            out[7] = _mm_blendv_epi8(out[7], _mm_srai_epi16(_mm_add_epi16(w1, v4), 3), flat1_mask);
            out[8] = _mm_blendv_epi8(out[8], _mm_srai_epi16(_mm_add_epi16(w2, v4), 3), flat1_mask);
            out[9] = _mm_blendv_epi8(out[9], _mm_srai_epi16(_mm_add_epi16(w3, v4), 3), flat1_mask);
        } else {
            let s = [s4, s5, s6, s7, s8, s9, s10, s11];
            let mut win = _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(s4, 1), s4), _mm_add_epi16(s5, s6));
            win = _mm_add_epi16(win, _mm_add_epi16(s7, s8));
            for c in 1..7 {
                let sm = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(win, s[c]), v4), 3);
                out[4 + c] = _mm_blendv_epi8(out[4 + c], sm, flat1_mask);
                win = _mm_sub_epi16(_mm_add_epi16(win, s[(c + 4).min(7)]), s[c.saturating_sub(3)]);
            }
        }
    }

    let narrow_mask = _mm_andnot_si128(flat_active, active);
    if _mm_movemask_epi8(narrow_mask) != 0 {
        let sclip = bd - 1;
        let slim = ((1i32 << sclip) - 1) as i16;
        let smin = -(1i32 << sclip) as i16;
        let pmax = ((1i32 << bd) - 1) as i16;
        let vslim = _mm_set1_epi16(slim);
        let vsmin = _mm_set1_epi16(smin);
        let vpmax = _mm_set1_epi16(pmax);
        let zero = _mm_setzero_si128();
        let v1 = _mm_set1_epi16(1);
        let v3 = _mm_set1_epi16(3);
        let v4 = _mm_set1_epi16(4);

        let hev = _mm_or_si128(_mm_cmpgt_epi16(ad(s6, s7), vthr), _mm_cmpgt_epi16(ad(s9, s8), vthr));
        let d0 = _mm_sub_epi16(s8, s7);
        let d0_3 = _mm_add_epi16(_mm_slli_epi16(d0, 1), d0);
        let d1_clip = _mm_min_epi16(_mm_max_epi16(_mm_sub_epi16(s6, s9), vsmin), vslim);
        let fl = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(d0_3, _mm_and_si128(hev, d1_clip)), vsmin), vslim);
        let f1 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(fl, v4), vslim), 3);
        let f2 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(fl, v3), vslim), 3);

        let np0 = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(s7, f2), zero), vpmax);
        let nq0 = _mm_min_epi16(_mm_max_epi16(_mm_sub_epi16(s8, f1), zero), vpmax);
        out[7] = _mm_blendv_epi8(out[7], np0, narrow_mask);
        out[8] = _mm_blendv_epi8(out[8], nq0, narrow_mask);

        let p1q1_mask = _mm_andnot_si128(hev, narrow_mask);
        if _mm_movemask_epi8(p1q1_mask) != 0 {
            let fp1 = _mm_srai_epi16(_mm_add_epi16(f1, v1), 1);
            let np1 = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(s6, fp1), zero), vpmax);
            let nq1 = _mm_min_epi16(_mm_max_epi16(_mm_sub_epi16(s9, fp1), zero), vpmax);
            out[6] = _mm_blendv_epi8(out[6], np1, p1q1_mask);
            out[9] = _mm_blendv_epi8(out[9], nq1, p1q1_mask);
        }
    }

    let mut wrad = 2usize;
    if flat2_any {
        _mm_storel_epi64(q0p.sub(6 * stride).cast(), out[2]);
        _mm_storel_epi64(q0p.sub(5 * stride).cast(), out[3]);
        _mm_storel_epi64(q0p.sub(4 * stride).cast(), out[4]);
        _mm_storel_epi64(q0p.add(3 * stride).cast(), out[11]);
        _mm_storel_epi64(q0p.add(4 * stride).cast(), out[12]);
        _mm_storel_epi64(q0p.add(5 * stride).cast(), out[13]);
        wrad = 6;
    }
    if len >= 8 && _mm_movemask_epi8(flat_active) != 0 {
        _mm_storel_epi64(q0p.sub(3 * stride).cast(), out[5]);
        _mm_storel_epi64(q0p.add(2 * stride).cast(), out[10]);
        wrad = wrad.max(3);
    }
    _mm_storel_epi64(q0p.sub(2 * stride).cast(), out[6]);
    _mm_storel_epi64(q0p.sub(stride).cast(), out[7]);
    _mm_storel_epi64(q0p.cast(), out[8]);
    _mm_storel_epi64(q0p.add(stride).cast(), out[9]);
    wrad
}

/// Filters 4 consecutive vertical-edge rows using SSE4.1 via a 4x4 `u16` register transpose into a
/// tiny stack buffer, delegating to `filter4_horiz_sse41` and writing back only modified columns.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter4_vert_sse41(ptr: *mut u16, base: usize, stride: usize, n: usize, size: usize, chroma: bool, lim: [i32; 3], bd: u32) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load_t4x4(src: *const u16, stride: usize, dst: *mut u16) {
        let r0 = _mm_loadl_epi64(src.cast());
        let r1 = _mm_loadl_epi64(src.add(stride).cast());
        let r2 = _mm_loadl_epi64(src.add(2 * stride).cast());
        let r3 = _mm_loadl_epi64(src.add(3 * stride).cast());
        let t0 = _mm_unpacklo_epi16(r0, r1);
        let t1 = _mm_unpacklo_epi16(r2, r3);
        let c01 = _mm_unpacklo_epi32(t0, t1);
        let c23 = _mm_unpackhi_epi32(t0, t1);
        _mm_storeu_si128(dst.cast(), c01);
        _mm_storeu_si128(dst.add(8).cast(), c23);
    }

    #[inline(always)]
    unsafe fn store_t4x4(src: *const u16, dst: *mut u16, stride: usize) {
        let c0 = _mm_loadl_epi64(src.cast());
        let c1 = _mm_loadl_epi64(src.add(4).cast());
        let c2 = _mm_loadl_epi64(src.add(8).cast());
        let c3 = _mm_loadl_epi64(src.add(12).cast());
        let t0 = _mm_unpacklo_epi16(c0, c1);
        let t1 = _mm_unpacklo_epi16(c2, c3);
        let r01 = _mm_unpacklo_epi32(t0, t1);
        let r23 = _mm_unpackhi_epi32(t0, t1);
        _mm_storel_epi64(dst.cast(), r01);
        _mm_storel_epi64(dst.add(stride).cast(), _mm_srli_si128(r01, 8));
        _mm_storel_epi64(dst.add(2 * stride).cast(), r23);
        _mm_storel_epi64(dst.add(3 * stride).cast(), _mm_srli_si128(r23, 8));
    }

    let mut buf = [0u16; 16 * 4];
    let bp = buf.as_mut_ptr();
    let q0 = ptr.add(base);
    match n {
        2 => {
            load_t4x4(q0.sub(2), stride, bp.add(6 * 4));
        }
        3 => {
            load_t4x4(q0.sub(3), stride, bp.add(5 * 4));
            load_t4x4(q0.sub(1), stride, bp.add(7 * 4));
        }
        4 => {
            load_t4x4(q0.sub(4), stride, bp.add(4 * 4));
            load_t4x4(q0, stride, bp.add(8 * 4));
        }
        _ => {
            load_t4x4(q0.sub(7), stride, bp.add(4));
            load_t4x4(q0.sub(3), stride, bp.add(5 * 4));
            load_t4x4(q0.add(1), stride, bp.add(9 * 4));
            load_t4x4(q0.add(3), stride, bp.add(11 * 4));
        }
    }
    let wrad = filter4_horiz_sse41(bp, 8 * 4, 4, size, chroma, lim, bd);
    match wrad {
        0 => {}
        2 => {
            store_t4x4(bp.add(6 * 4), q0.sub(2), stride);
        }
        3 => {
            store_t4x4(bp.add(5 * 4), q0.sub(3), stride);
            store_t4x4(bp.add(7 * 4), q0.sub(1), stride);
        }
        _ => {
            store_t4x4(bp.add(2 * 4), q0.sub(6), stride);
            store_t4x4(bp.add(6 * 4), q0.sub(2), stride);
            store_t4x4(bp.add(10 * 4), q0.add(2), stride);
        }
    }
}

/// Native 8-bit SSE4.1 horizontal edge filter for 4 contiguous `u8` pixels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter4_horiz_u8_sse41(ptr: *mut u8, base: usize, stride: usize, size: usize, chroma: bool, lim: [i32; 3]) -> usize {
    use std::arch::x86_64::*;
    #[inline(always)]
    unsafe fn load4(p: *const u8) -> __m128i {
        _mm_cvtepu8_epi16(_mm_cvtsi32_si128((p as *const i32).read_unaligned()))
    }
    #[inline(always)]
    unsafe fn store4(p: *mut u8, v: __m128i) {
        (p as *mut i32).write_unaligned(_mm_cvtsi128_si32(_mm_packus_epi16(v, v)));
    }
    #[inline(always)]
    unsafe fn ad(a: __m128i, b: __m128i) -> __m128i {
        _mm_abs_epi16(_mm_sub_epi16(a, b))
    }
    #[inline(always)]
    unsafe fn le(a: __m128i, b: __m128i) -> __m128i {
        _mm_cmpeq_epi16(_mm_max_epi16(a, b), b)
    }

    let len = if size == 4 { 4 } else if chroma { 6 } else if size == 8 { 8 } else { 16 };
    let q0p = ptr.add(base);
    let s6 = load4(q0p.sub(2 * stride));
    let s7 = load4(q0p.sub(stride));
    let s8 = load4(q0p);
    let s9 = load4(q0p.add(stride));

    let vlim = _mm_set1_epi16(lim[0] as i16);
    let vblim = _mm_set1_epi16(lim[1] as i16);
    let vthr = _mm_set1_epi16(lim[2] as i16);

    let e_lhs = _mm_add_epi16(_mm_slli_epi16(ad(s7, s8), 1), _mm_srai_epi16(ad(s6, s9), 1));
    let mut active = _mm_and_si128(_mm_and_si128(le(ad(s6, s7), vlim), le(ad(s9, s8), vlim)), le(e_lhs, vblim));

    let (mut s5, mut s10, mut s4, mut s11) = (_mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128(), _mm_setzero_si128());
    if len >= 6 {
        s5 = load4(q0p.sub(3 * stride));
        s10 = load4(q0p.add(2 * stride));
        active = _mm_and_si128(active, _mm_and_si128(le(ad(s5, s6), vlim), le(ad(s10, s9), vlim)));
    }
    if len >= 8 {
        s4 = load4(q0p.sub(4 * stride));
        s11 = load4(q0p.add(3 * stride));
        active = _mm_and_si128(active, _mm_and_si128(le(ad(s4, s5), vlim), le(ad(s11, s10), vlim)));
    }
    active = _mm_and_si128(active, _mm_cvtsi64_si128(-1i64));
    if _mm_movemask_epi8(active) == 0 {
        return 0;
    }

    let vone = _mm_set1_epi16(1);
    let flat_active = if size >= 8 {
        let mut f = _mm_and_si128(le(ad(s6, s7), vone), le(ad(s9, s8), vone));
        f = _mm_and_si128(f, _mm_and_si128(le(ad(s5, s7), vone), le(ad(s10, s8), vone)));
        if len >= 8 {
            f = _mm_and_si128(f, _mm_and_si128(le(ad(s4, s7), vone), le(ad(s11, s8), vone)));
        }
        _mm_and_si128(active, f)
    } else {
        _mm_setzero_si128()
    };

    let mut out = [_mm_setzero_si128(); 16];
    out[4] = s4;
    out[5] = s5;
    out[6] = s6;
    out[7] = s7;
    out[8] = s8;
    out[9] = s9;
    out[10] = s10;
    out[11] = s11;

    let mut flat2_active = _mm_setzero_si128();
    let mut flat2_any = false;
    if size >= 16 && _mm_movemask_epi8(flat_active) != 0 {
        let s3 = load4(q0p.sub(5 * stride));
        let s2 = load4(q0p.sub(6 * stride));
        let s1 = load4(q0p.sub(7 * stride));
        let s12 = load4(q0p.add(4 * stride));
        let s13 = load4(q0p.add(5 * stride));
        let s14 = load4(q0p.add(6 * stride));
        out[1] = s1;
        out[2] = s2;
        out[3] = s3;
        out[12] = s12;
        out[13] = s13;
        out[14] = s14;
        let g = _mm_and_si128(
            _mm_and_si128(le(ad(s3, s7), vone), le(ad(s12, s8), vone)),
            _mm_and_si128(
                _mm_and_si128(le(ad(s2, s7), vone), le(ad(s13, s8), vone)),
                _mm_and_si128(le(ad(s1, s7), vone), le(ad(s14, s8), vone)),
            ),
        );
        flat2_active = _mm_and_si128(flat_active, g);
        if _mm_movemask_epi8(flat2_active) != 0 {
            flat2_any = true;
            let s = [_mm_setzero_si128(), s1, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13, s14, _mm_setzero_si128()];
            let v8 = _mm_set1_epi16(8);
            let mut win = _mm_add_epi16(_mm_slli_epi16(s[1], 2), _mm_slli_epi16(s[1], 1));
            for &sv in &s[2..=8] {
                win = _mm_add_epi16(win, sv);
            }
            for i in -6isize..6 {
                let idx = (8 + i) as usize;
                let t = _mm_add_epi16(win, _mm_add_epi16(_mm_add_epi16(s[idx - 1], s[idx]), s[idx + 1]));
                let sm = _mm_srai_epi16(_mm_add_epi16(t, v8), 4);
                out[idx] = _mm_blendv_epi8(out[idx], sm, flat2_active);
                let add_idx = (8 + (i + 7).min(6)) as usize;
                let sub_idx = (8 + (i - 6).max(-7)) as usize;
                win = _mm_sub_epi16(_mm_add_epi16(win, s[add_idx]), s[sub_idx]);
            }
        }
    }

    let flat1_mask = _mm_andnot_si128(flat2_active, flat_active);
    if _mm_movemask_epi8(flat1_mask) != 0 {
        let v4 = _mm_set1_epi16(4);
        if chroma {
            let w0 = _mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(s5, 1), s5), _mm_slli_epi16(_mm_add_epi16(s6, s7), 1)), s8);
            let w1 = _mm_add_epi16(_mm_add_epi16(s5, s9), _mm_slli_epi16(_mm_add_epi16(_mm_add_epi16(s6, s7), s8), 1));
            let w2 = _mm_add_epi16(_mm_add_epi16(s6, s10), _mm_slli_epi16(_mm_add_epi16(_mm_add_epi16(s7, s8), s9), 1));
            let w3 = _mm_add_epi16(_mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(s10, 1), s10), _mm_slli_epi16(_mm_add_epi16(s8, s9), 1)), s7);
            out[6] = _mm_blendv_epi8(out[6], _mm_srai_epi16(_mm_add_epi16(w0, v4), 3), flat1_mask);
            out[7] = _mm_blendv_epi8(out[7], _mm_srai_epi16(_mm_add_epi16(w1, v4), 3), flat1_mask);
            out[8] = _mm_blendv_epi8(out[8], _mm_srai_epi16(_mm_add_epi16(w2, v4), 3), flat1_mask);
            out[9] = _mm_blendv_epi8(out[9], _mm_srai_epi16(_mm_add_epi16(w3, v4), 3), flat1_mask);
        } else {
            let s = [s4, s5, s6, s7, s8, s9, s10, s11];
            let mut win = _mm_add_epi16(_mm_add_epi16(_mm_slli_epi16(s4, 1), s4), _mm_add_epi16(s5, s6));
            win = _mm_add_epi16(win, _mm_add_epi16(s7, s8));
            for c in 1..7 {
                let sm = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(win, s[c]), v4), 3);
                out[4 + c] = _mm_blendv_epi8(out[4 + c], sm, flat1_mask);
                win = _mm_sub_epi16(_mm_add_epi16(win, s[(c + 4).min(7)]), s[c.saturating_sub(3)]);
            }
        }
    }

    let narrow_mask = _mm_andnot_si128(flat_active, active);
    if _mm_movemask_epi8(narrow_mask) != 0 {
        let vslim = _mm_set1_epi16(127);
        let vsmin = _mm_set1_epi16(-128);
        let v1 = _mm_set1_epi16(1);
        let v3 = _mm_set1_epi16(3);
        let v4 = _mm_set1_epi16(4);

        let hev = _mm_or_si128(_mm_cmpgt_epi16(ad(s6, s7), vthr), _mm_cmpgt_epi16(ad(s9, s8), vthr));
        let d0 = _mm_sub_epi16(s8, s7);
        let d0_3 = _mm_add_epi16(_mm_slli_epi16(d0, 1), d0);
        let d1_clip = _mm_min_epi16(_mm_max_epi16(_mm_sub_epi16(s6, s9), vsmin), vslim);
        let fl = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(d0_3, _mm_and_si128(hev, d1_clip)), vsmin), vslim);
        let f1 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(fl, v4), vslim), 3);
        let f2 = _mm_srai_epi16(_mm_min_epi16(_mm_add_epi16(fl, v3), vslim), 3);

        // `store4` uses `packus_epi16`, which clamps `[0, 255]` for free!
        out[7] = _mm_blendv_epi8(out[7], _mm_add_epi16(s7, f2), narrow_mask);
        out[8] = _mm_blendv_epi8(out[8], _mm_sub_epi16(s8, f1), narrow_mask);

        let p1q1_mask = _mm_andnot_si128(hev, narrow_mask);
        if _mm_movemask_epi8(p1q1_mask) != 0 {
            let fp1 = _mm_srai_epi16(_mm_add_epi16(f1, v1), 1);
            out[6] = _mm_blendv_epi8(out[6], _mm_add_epi16(s6, fp1), p1q1_mask);
            out[9] = _mm_blendv_epi8(out[9], _mm_sub_epi16(s9, fp1), p1q1_mask);
        }
    }

    let mut wrad = 2usize;
    if flat2_any {
        store4(q0p.sub(6 * stride), out[2]);
        store4(q0p.sub(5 * stride), out[3]);
        store4(q0p.sub(4 * stride), out[4]);
        store4(q0p.add(3 * stride), out[11]);
        store4(q0p.add(4 * stride), out[12]);
        store4(q0p.add(5 * stride), out[13]);
        wrad = 6;
    }
    if len >= 8 && _mm_movemask_epi8(flat_active) != 0 {
        store4(q0p.sub(3 * stride), out[5]);
        store4(q0p.add(2 * stride), out[10]);
        wrad = wrad.max(3);
    }
    store4(q0p.sub(2 * stride), out[6]);
    store4(q0p.sub(stride), out[7]);
    store4(q0p, out[8]);
    store4(q0p.add(stride), out[9]);
    wrad
}

/// Native 8-bit SSE4.1 vertical edge filter via 4x4 `u8` register transpose (64-byte stack buffer).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter4_vert_u8_sse41(ptr: *mut u8, base: usize, stride: usize, n: usize, size: usize, chroma: bool, lim: [i32; 3]) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load_t4x4_u8(src: *const u8, stride: usize, dst: *mut u8) {
        let r0 = _mm_cvtsi32_si128((src as *const i32).read_unaligned());
        let r1 = _mm_cvtsi32_si128((src.add(stride) as *const i32).read_unaligned());
        let r2 = _mm_cvtsi32_si128((src.add(2 * stride) as *const i32).read_unaligned());
        let r3 = _mm_cvtsi32_si128((src.add(3 * stride) as *const i32).read_unaligned());
        let t0 = _mm_unpacklo_epi8(r0, r1);
        let t1 = _mm_unpacklo_epi8(r2, r3);
        _mm_storeu_si128(dst.cast(), _mm_unpacklo_epi16(t0, t1));
    }

    #[inline(always)]
    unsafe fn store_t4x4_u8(src: *const u8, dst: *mut u8, stride: usize) {
        let c = _mm_loadu_si128(src.cast());
        let t0 = _mm_unpacklo_epi8(c, _mm_srli_si128::<4>(c));
        let t1 = _mm_unpacklo_epi8(_mm_srli_si128::<8>(c), _mm_srli_si128::<12>(c));
        let r = _mm_unpacklo_epi16(t0, t1);
        (dst as *mut i32).write_unaligned(_mm_cvtsi128_si32(r));
        (dst.add(stride) as *mut i32).write_unaligned(_mm_extract_epi32::<1>(r));
        (dst.add(2 * stride) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(r));
        (dst.add(3 * stride) as *mut i32).write_unaligned(_mm_extract_epi32::<3>(r));
    }

    let mut buf = [0u8; 16 * 4];
    let bp = buf.as_mut_ptr();
    let q0 = ptr.add(base);
    match n {
        2 => {
            load_t4x4_u8(q0.sub(2), stride, bp.add(6 * 4));
        }
        3 => {
            load_t4x4_u8(q0.sub(3), stride, bp.add(5 * 4));
            load_t4x4_u8(q0.sub(1), stride, bp.add(7 * 4));
        }
        4 => {
            load_t4x4_u8(q0.sub(4), stride, bp.add(4 * 4));
            load_t4x4_u8(q0, stride, bp.add(8 * 4));
        }
        _ => {
            load_t4x4_u8(q0.sub(7), stride, bp.add(4));
            load_t4x4_u8(q0.sub(3), stride, bp.add(5 * 4));
            load_t4x4_u8(q0.add(1), stride, bp.add(9 * 4));
            load_t4x4_u8(q0.add(3), stride, bp.add(11 * 4));
        }
    }
    let wrad = filter4_horiz_u8_sse41(bp, 8 * 4, 4, size, chroma, lim);
    match wrad {
        0 => {}
        2 => {
            store_t4x4_u8(bp.add(6 * 4), q0.sub(2), stride);
        }
        3 => {
            store_t4x4_u8(bp.add(5 * 4), q0.sub(3), stride);
            store_t4x4_u8(bp.add(7 * 4), q0.sub(1), stride);
        }
        _ => {
            store_t4x4_u8(bp.add(2 * 4), q0.sub(6), stride);
            store_t4x4_u8(bp.add(6 * 4), q0.sub(2), stride);
            store_t4x4_u8(bp.add(10 * 4), q0.add(2), stride);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_raw_u8(ptr: *mut u8, len_buf: usize, stride: usize, row0: usize, x: usize, y: usize, vertical: bool, size: usize, chroma: bool, lim: [i32; 3]) {
    let step = if vertical { 1 } else { stride as isize };
    let base = ((y - row0) * stride + x) as isize;
    let len = if size == 4 { 4 } else if chroma { 6 } else if size == 8 { 8 } else { 16 };
    let n = match len { 4 => 2, 6 => 3, 8 => 4, _ => 7 };
    debug_assert!(base - n * step >= 0 && ((base + (n - 1) * step) as usize) < len_buf);
    let mut s = [0i32; 16];
    for k in -n..n {
        s[(8 + k) as usize] = unsafe { *ptr.offset(base + k * step) } as i32;
    }
    let ad = |a: usize, b: usize| (s[a] - s[b]).abs();
    let [limit, blimit, thresh] = lim;
    let hev = ad(6, 7) > thresh || ad(9, 8) > thresh;
    let mut mask = ad(6, 7) > limit || ad(9, 8) > limit || ad(7, 8) * 2 + ad(6, 9) / 2 > blimit;
    if len >= 6 { mask |= ad(5, 6) > limit || ad(10, 9) > limit; }
    if len >= 8 { mask |= ad(4, 5) > limit || ad(11, 10) > limit; }
    if mask { return; }
    let flat_to = |k: usize| ad(7 - k, 7) <= 1 && ad(8 + k, 8) <= 1;
    let flat = size >= 8 && (1..if len == 6 { 3 } else { 4 }).all(flat_to);
    let flat2 = size >= 16 && flat && (4..7).all(flat_to);
    let put = |k: isize, v: i32| unsafe { *ptr.offset(base + k * step) = v as u8; };
    if size == 4 || !flat {
        let c = |v: i32| v.clamp(-128, 127);
        let (ps1, ps0, qs0, qs1) = (s[6] - 128, s[7] - 128, s[8] - 128, s[9] - 128);
        let mut fl = if hev { c(ps1 - qs1) } else { 0 };
        fl = c(fl + 3 * (qs0 - ps0));
        let f1 = c(fl + 4) >> 3;
        let f2 = c(fl + 3) >> 3;
        put(0, c(qs0 - f1) + 128);
        put(-1, c(ps0 + f2) + 128);
        if !hev {
            let fl = (f1 + 1) >> 1;
            put(1, c(qs1 - fl) + 128);
            put(-2, c(ps1 + fl) + 128);
        }
        return;
    }
    if size == 16 && flat2 {
        let mut win = 6 * s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7] + s[8];
        let mut out = [0i32; 12];
        for i in -6isize..6 {
            let idx = (8 + i) as usize;
            out[(i + 6) as usize] = (win + s[idx - 1] + s[idx] + s[idx + 1] + 8) >> 4;
            win += s[(8 + (i + 7).min(6)) as usize] - s[(8 + (i - 6).max(-7)) as usize];
        }
        for i in -6isize..6 { put(i, out[(i + 6) as usize]); }
    } else if chroma {
        put(-2, (3 * s[5] + 2 * (s[6] + s[7]) + s[8] + 4) >> 3);
        put(-1, (s[5] + 2 * (s[6] + s[7] + s[8]) + s[9] + 4) >> 3);
        put(0, (s[6] + 2 * (s[7] + s[8] + s[9]) + s[10] + 4) >> 3);
        put(1, (s[7] + 2 * (s[8] + s[9]) + 3 * s[10] + 4) >> 3);
    } else {
        let mut win = 3 * s[4] + s[5] + s[6] + s[7] + s[8];
        let mut out = [0i32; 6];
        for i in 0..6usize {
            out[i] = (win + s[5 + i] + 4) >> 3;
            win += s[(9 + i).min(11)] - s[4 + i.saturating_sub(2)];
        }
        for (i, &v) in out.iter().enumerate() { put(i as isize - 3, v); }
    }
}

/// sample_filtering across the edge just before (`x`, `y`); `lim` is limit, blimit and thresh.
#[allow(clippy::too_many_arguments)]
fn filter_raw(ptr: *mut u16, len_buf: usize, stride: usize, row0: usize, x: usize, y: usize, vertical: bool, size: usize, chroma: bool, lim: [i32; 3], bd: u32) {
    let step = if vertical { 1 } else { stride as isize };
    let base = ((y - row0) * stride + x) as isize;
    let len = if size == 4 { 4 } else if chroma { 6 } else if size == 8 { 8 } else { 16 };
    let n = match len {
        4 => 2,
        6 => 3,
        8 => 4,
        _ => 7,
    };
    debug_assert!(base - n * step >= 0 && ((base + (n - 1) * step) as usize) < len_buf);
    // s[8 + k] is the sample k across the edge: q_k for k >= 0, p_(-k-1) for k < 0.
    let mut s = [0i32; 16];
    for k in -n..n {
        // SAFETY: callers guarantee `(base + k * step)` is within `[0, len_buf)` and disjoint across threads.
        s[(8 + k) as usize] = unsafe { *ptr.offset(base + k * step) } as i32;
    }
    let ad = |a: usize, b: usize| (s[a] - s[b]).abs();
    let [limit, blimit, thresh] = lim;
    let hev = ad(6, 7) > thresh || ad(9, 8) > thresh;
    let mut mask = ad(6, 7) > limit || ad(9, 8) > limit || ad(7, 8) * 2 + ad(6, 9) / 2 > blimit;
    if len >= 6 {
        mask |= ad(5, 6) > limit || ad(10, 9) > limit;
    }
    if len >= 8 {
        mask |= ad(4, 5) > limit || ad(11, 10) > limit;
    }
    if mask {
        return;
    }
    let one = 1 << (bd - 8);
    let flat_to = |k: usize| ad(7 - k, 7) <= one && ad(8 + k, 8) <= one;
    let flat = size >= 8 && (1..if len == 6 { 3 } else { 4 }).all(flat_to);
    let flat2 = size >= 16 && flat && (4..7).all(flat_to);
    let put = |k: isize, v: i32| unsafe {
        *ptr.offset(base + k * step) = v as u16;
    };
    if size == 4 || !flat {
        let off = 0x80 << (bd - 8);
        let c = |v: i32| v.clamp(-(1 << (bd - 1)), (1 << (bd - 1)) - 1);
        let (ps1, ps0, qs0, qs1) = (s[6] - off, s[7] - off, s[8] - off, s[9] - off);
        let mut fl = if hev { c(ps1 - qs1) } else { 0 };
        fl = c(fl + 3 * (qs0 - ps0));
        let f1 = c(fl + 4) >> 3;
        let f2 = c(fl + 3) >> 3;
        put(0, c(qs0 - f1) + off);
        put(-1, c(ps0 + f2) + off);
        if !hev {
            let fl = (f1 + 1) >> 1;
            put(1, c(qs1 - fl) + off);
            put(-2, c(ps1 + fl) + off);
        }
        return;
    }
    // O(n) sliding-window flat filters (exact match to the spec's 6-, 8-, and 14-tap sums).
    if size == 16 && flat2 {
        let mut win = 6 * s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7] + s[8];
        let mut out = [0i32; 12];
        for i in -6isize..6 {
            let idx = (8 + i) as usize;
            out[(i + 6) as usize] = (win + s[idx - 1] + s[idx] + s[idx + 1] + 8) >> 4;
            win += s[(8 + (i + 7).min(6)) as usize] - s[(8 + (i - 6).max(-7)) as usize];
        }
        for i in -6isize..6 {
            put(i, out[(i + 6) as usize]);
        }
    } else if chroma {
        let o0 = (3 * s[5] + 2 * (s[6] + s[7]) + s[8] + 4) >> 3;
        let o1 = (s[5] + 2 * (s[6] + s[7] + s[8]) + s[9] + 4) >> 3;
        let o2 = (s[6] + 2 * (s[7] + s[8] + s[9]) + s[10] + 4) >> 3;
        let o3 = (s[7] + 2 * (s[8] + s[9]) + 3 * s[10] + 4) >> 3;
        put(-2, o0);
        put(-1, o1);
        put(0, o2);
        put(1, o3);
    } else {
        let mut win = 3 * s[4] + s[5] + s[6] + s[7] + s[8];
        let mut out = [0i32; 6];
        for i in 0..6usize {
            out[i] = (win + s[5 + i] + 4) >> 3;
            win += s[(9 + i).min(11)] - s[4 + i.saturating_sub(2)];
        }
        for (i, &v) in out.iter().enumerate() {
            put(i as isize - 3, v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_filter(buf: &mut [u16], stride: usize, x: usize, y: usize, vertical: bool, size: usize, chroma: bool, lim: [i32; 3], bd: u32) {
        let step = if vertical { 1 } else { stride as isize };
        let base = (y * stride + x) as isize;
        let len = if size == 4 { 4 } else if chroma { 6 } else if size == 8 { 8 } else { 16 };
        let n = match len { 4 => 2, 6 => 3, 8 => 4, _ => 7 };
        let mut s = [0i32; 16];
        for k in -n..n {
            s[(8 + k) as usize] = buf[(base + k * step) as usize] as i32;
        }
        let ad = |a: usize, b: usize| (s[a] - s[b]).abs();
        let [limit, blimit, thresh] = lim;
        let hev = ad(6, 7) > thresh || ad(9, 8) > thresh;
        let mut mask = ad(6, 7) > limit || ad(9, 8) > limit || ad(7, 8) * 2 + ad(6, 9) / 2 > blimit;
        if len >= 6 { mask |= ad(5, 6) > limit || ad(10, 9) > limit; }
        if len >= 8 { mask |= ad(4, 5) > limit || ad(11, 10) > limit; }
        if mask { return; }
        let one = 1 << (bd - 8);
        let flat_to = |k: usize| ad(7 - k, 7) <= one && ad(8 + k, 8) <= one;
        let flat = size >= 8 && (1..if len == 6 { 3 } else { 4 }).all(flat_to);
        let flat2 = size >= 16 && flat && (4..7).all(flat_to);
        let mut put = |k: isize, v: i32| buf[(base + k * step) as usize] = v as u16;
        if size == 4 || !flat {
            let off = 0x80 << (bd - 8);
            let c = |v: i32| v.clamp(-(1 << (bd - 1)), (1 << (bd - 1)) - 1);
            let (ps1, ps0, qs0, qs1) = (s[6] - off, s[7] - off, s[8] - off, s[9] - off);
            let mut fl = if hev { c(ps1 - qs1) } else { 0 };
            fl = c(fl + 3 * (qs0 - ps0));
            let f1 = c(fl + 4) >> 3;
            let f2 = c(fl + 3) >> 3;
            put(0, c(qs0 - f1) + off);
            put(-1, c(ps0 + f2) + off);
            if !hev {
                let fl = (f1 + 1) >> 1;
                put(1, c(qs1 - fl) + off);
                put(-2, c(ps1 + fl) + off);
            }
            return;
        }
        let log2 = if size == 8 || !flat2 { 3 } else { 4 };
        let n: isize = if log2 == 4 { 6 } else if chroma { 2 } else { 3 };
        let n2 = if log2 == 3 && !chroma { 0 } else { 1 };
        let mut out = [0i32; 12];
        for i in -n..n {
            let mut t = 0;
            for j in -n..=n {
                let k = (i + j).clamp(-(n + 1), n);
                t += s[(8 + k) as usize] * if j.abs() <= n2 { 2 } else { 1 };
            }
            out[(i + n) as usize] = (t + (1 << (log2 - 1))) >> log2;
        }
        for i in -n..n {
            put(i, out[(i + n) as usize]);
        }
    }

    #[test]
    fn fast_and_simd_lf_match_reference() {
        let mut state = 0x1234_9876u32;
        let mut next = |mask: u32| -> u16 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) & mask) as u16
        };
        for &bd in &[8u32, 10, 12] {
            let mask = (1u32 << bd) - 1;
            let sh = bd - 8;
            for &(size, chroma) in &[(4, false), (4, true), (8, false), (8, true), (16, false)] {
                for &lvl in &[8i32, 24, 52] {
                    let lim = [lvl << sh, (2 * (lvl + 2) + lvl) << sh, (lvl >> 4) << sh];
                    for trial in 0..8 {
                        let stride = 24usize;
                        let base_v = next(mask) & !7;
                        let mut a = vec![0u16; stride * 24];
                        for v in &mut a {
                            *v = match trial % 4 {
                                0 => (base_v as i32 + (next(3) as i32 - 1)).clamp(0, mask as i32) as u16,
                                1 => (base_v as i32 + (next(15) as i32 - 7)).clamp(0, mask as i32) as u16,
                                2 => (base_v as i32 + (next(63) as i32 - 31)).clamp(0, mask as i32) as u16,
                                _ => next(mask),
                            };
                        }
                        let mut b = a.clone();
                        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                        let mut c = a.clone();
                        #[cfg(target_arch = "aarch64")]
                        let orig = a.clone();
                        for i in 0..4 {
                            ref_filter(&mut a, stride, 8 + i, 12, false, size, chroma, lim, bd);
                            filter_raw(b.as_mut_ptr(), b.len(), stride, 0, 8 + i, 12, false, size, chroma, lim, bd);
                        }
                        assert_eq!(a, b, "sliding mismatch bd={bd} size={size} chroma={chroma} lvl={lvl} trial={trial}");
                        #[cfg(target_arch = "aarch64")]
                        if bd <= 10 {
                            use super::super::neon::deblock4;
                            unsafe { deblock4::<false, _>(c.as_mut_ptr().add(12 * stride + 8), stride, size, chroma, lim, bd) };
                            assert_eq!(a, c, "neon horiz bd={bd} size={size} chroma={chroma} lvl={lvl} trial={trial}");
                            // The same picture turned over, for the vertical edge.
                            let turn = |v: &[u16]| -> Vec<u16> { (0..stride * 24).map(|i| v[i % stride * stride + i / stride]).collect() };
                            let mut v = turn(&orig);
                            unsafe { deblock4::<true, _>(v.as_mut_ptr().add(8 * stride + 12), stride, size, chroma, lim, bd) };
                            assert_eq!(turn(&a), v, "neon vert bd={bd} size={size} chroma={chroma} lvl={lvl} trial={trial}");
                            if bd == 8 {
                                let narrow = |v: &[u16]| -> Vec<u8> { v.iter().map(|&x| x as u8).collect() };
                                let (mut h8, mut v8) = (narrow(&orig), narrow(&turn(&orig)));
                                unsafe {
                                    deblock4::<false, _>(h8.as_mut_ptr().add(12 * stride + 8), stride, size, chroma, lim, 8);
                                    deblock4::<true, _>(v8.as_mut_ptr().add(8 * stride + 12), stride, size, chroma, lim, 8);
                                }
                                assert_eq!(narrow(&a), h8, "neon u8 horiz size={size} chroma={chroma} lvl={lvl} trial={trial}");
                                assert_eq!(narrow(&turn(&a)), v8, "neon u8 vert size={size} chroma={chroma} lvl={lvl} trial={trial}");
                            }
                        }
                        #[cfg(target_arch = "x86_64")]
                        if bd <= 10 && std::arch::is_x86_feature_detected!("sse4.1") {
                            unsafe { filter4_horiz_sse41(c.as_mut_ptr(), 12 * stride + 8, stride, size, chroma, lim, bd) };
                            assert_eq!(a, c, "sse41 horiz mismatch bd={bd} size={size} chroma={chroma} lvl={lvl} trial={trial}");
                            let mut va = vec![0u16; stride * 24];
                            for v in &mut va {
                                *v = match trial % 4 {
                                    0 => (base_v as i32 + (next(3) as i32 - 1)).clamp(0, mask as i32) as u16,
                                    1 => (base_v as i32 + (next(15) as i32 - 7)).clamp(0, mask as i32) as u16,
                                    2 => (base_v as i32 + (next(63) as i32 - 31)).clamp(0, mask as i32) as u16,
                                    _ => next(mask),
                                };
                            }
                            let mut vc = va.clone();
                            for i in 0..4 {
                                ref_filter(&mut va, stride, 12, 8 + i, true, size, chroma, lim, bd);
                            }
                            let n: usize = if size == 4 { 2 } else if chroma { 3 } else if size == 8 { 4 } else { 7 };
                            unsafe { filter4_vert_sse41(vc.as_mut_ptr(), 8 * stride + 12, stride, n, size, chroma, lim, bd) };
                            assert_eq!(va, vc, "sse41 vert mismatch bd={bd} size={size} chroma={chroma} lvl={lvl} trial={trial}");
                            if bd == 8 {
                                let mut c8: Vec<u8> = b.iter().map(|&x| x as u8).collect();
                                // Reload original before filtering.
                                for (dst, &src) in c8.iter_mut().zip(&a) {
                                    let _ = (dst, src);
                                }
                                let mut a8: Vec<u8> = (0..stride * 24).map(|_| next(255) as u8).collect();
                                let mut a16: Vec<u16> = a8.iter().map(|&x| x as u16).collect();
                                for i in 0..4 {
                                    ref_filter(&mut a16, stride, 8 + i, 12, false, size, chroma, lim, 8);
                                }
                                unsafe { filter4_horiz_u8_sse41(a8.as_mut_ptr(), 12 * stride + 8, stride, size, chroma, lim) };
                                let want8: Vec<u8> = a16.iter().map(|&x| x as u8).collect();
                                assert_eq!(a8, want8, "u8 sse41 horiz mismatch size={size} chroma={chroma} lvl={lvl} trial={trial}");

                                let mut va8: Vec<u8> = (0..stride * 24).map(|_| next(255) as u8).collect();
                                let mut va16: Vec<u16> = va8.iter().map(|&x| x as u16).collect();
                                for i in 0..4 {
                                    ref_filter(&mut va16, stride, 12, 8 + i, true, size, chroma, lim, 8);
                                }
                                unsafe { filter4_vert_u8_sse41(va8.as_mut_ptr(), 8 * stride + 12, stride, n, size, chroma, lim) };
                                let vwant8: Vec<u8> = va16.iter().map(|&x| x as u8).collect();
                                assert_eq!(va8, vwant8, "u8 sse41 vert mismatch size={size} chroma={chroma} lvl={lvl} trial={trial}");
                            }
                        }
                    }
                }
            }
        }
    }
}
