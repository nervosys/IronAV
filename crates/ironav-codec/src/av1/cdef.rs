//! The constrained directional enhancement filter (spec 7.15), applied after deblocking.

use super::block::FrameDec;
use super::ipred::Plane;
use super::{bands, for_each_par, Band};

const DIV_TABLE: [i64; 9] = [0, 840, 420, 280, 210, 168, 140, 120, 105];
/// Cdef_Uv_Dir by [subsampling_x][subsampling_y] and the luma direction.
const UV_DIR: [[[usize; 8]; 2]; 2] = [[[0, 1, 2, 3, 4, 5, 6, 7], [1, 2, 2, 2, 3, 4, 6, 0]], [[7, 0, 2, 4, 5, 6, 6, 6], [0, 1, 2, 3, 4, 5, 6, 7]]];
const DIRS: [[[i32; 2]; 2]; 8] = [
    [[-1, 1], [-2, 2]],
    [[0, 1], [-1, 2]],
    [[0, 1], [0, 2]],
    [[0, 1], [1, 2]],
    [[1, 1], [2, 2]],
    [[1, 0], [2, 1]],
    [[1, 0], [2, 0]],
    [[1, 0], [2, -1]],
];
const PRI_TAPS: [[i32; 2]; 2] = [[4, 2], [3, 3]];
const SEC_TAPS: [i32; 2] = [2, 1];

fn floor_log2(x: u32) -> i32 {
    31 - x.leading_zeros() as i32
}

/// The damping shift of constrain for strength `thr` (spec 7.15.2): it depends on the strength only.
fn constrain_shift(thr: i32, damping: i32) -> i32 {
    if thr == 0 {
        0
    } else {
        (damping - floor_log2(thr as u32)).max(0)
    }
}

/// constrain (spec 7.15.2) with the shift from `constrain_shift`.
fn constrain(diff: i32, thr: i32, adj: i32) -> i32 {
    if thr == 0 {
        return 0;
    }
    let a = diff.abs();
    let v = a.min((thr - (a >> adj)).max(0));
    if diff < 0 {
        -v
    } else {
        v
    }
}

fn copy(p: &Plane) -> Plane {
    Plane { data: p.data.clone(), stride: p.stride }
}

/// cdef_direction: the dominant edge direction of the 8x8 luma block at mi (`r`, `c`) and its
/// variance.
fn direction(p: &Plane, bd: u32, r: usize, c: usize) -> (usize, i32) {
    let mut cost = [0i64; 8];
    let mut part = [[0i32; 15]; 8];
    let (x0, y0) = (c * 4, r * 4);
    let shift = bd - 8;
    let stride = p.stride;
    for i in 0..8 {
        let row = &p.data[(y0 + i) * stride + x0..(y0 + i) * stride + x0 + 8];
        let ih = i >> 1;
        for j in 0..8 {
            let x = (row[j] >> shift) as i32 - 128;
            part[0][i + j] += x;
            part[1][i + (j >> 1)] += x;
            part[2][i] += x;
            part[3][3 + i - (j >> 1)] += x;
            part[4][7 + i - j] += x;
            part[5][3 - ih + j] += x;
            part[6][j] += x;
            part[7][ih + j] += x;
        }
    }
    for i in 0..8 {
        let p2 = part[2][i] as i64;
        let p6 = part[6][i] as i64;
        cost[2] += p2 * p2;
        cost[6] += p6 * p6;
    }
    cost[2] *= DIV_TABLE[8];
    cost[6] *= DIV_TABLE[8];
    for i in 0..7 {
        let a0 = part[0][i] as i64;
        let b0 = part[0][14 - i] as i64;
        let a4 = part[4][i] as i64;
        let b4 = part[4][14 - i] as i64;
        cost[0] += (a0 * a0 + b0 * b0) * DIV_TABLE[i + 1];
        cost[4] += (a4 * a4 + b4 * b4) * DIV_TABLE[i + 1];
    }
    let m0 = part[0][7] as i64;
    let m4 = part[4][7] as i64;
    cost[0] += m0 * m0 * DIV_TABLE[8];
    cost[4] += m4 * m4 * DIV_TABLE[8];
    for i in [1, 3, 5, 7] {
        for j in 0..5 {
            let v = part[i][3 + j] as i64;
            cost[i] += v * v;
        }
        cost[i] *= DIV_TABLE[8];
        for j in 0..3 {
            let a = part[i][j] as i64;
            let b = part[i][10 - j] as i64;
            cost[i] += (a * a + b * b) * DIV_TABLE[2 * j + 2];
        }
    }
    let (mut best, mut dir) = (0i64, 0usize);
    for (i, &c) in cost.iter().enumerate() {
        if c > best {
            best = c;
            dir = i;
        }
    }
    (dir, ((best - cost[(dir + 4) & 7]) >> 10) as i32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter_interior_sse41(
    src: &Plane,
    dst: &mut Band,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    pri: i32,
    sec: i32,
    pri_adj: i32,
    sec_adj: i32,
    pt: [i32; 2],
    dir: usize,
) {
    use std::arch::x86_64::*;
    let sstride = src.stride as isize;
    let sp = src.data.as_ptr();
    let dp = dst.data.as_mut_ptr();
    let dstride = dst.stride;
    let ybase = y0 - dst.row0;

    let vpri = _mm_set1_epi16(pri as i16);
    let vsec = _mm_set1_epi16(sec as i16);
    let vpri_adj = _mm_cvtsi32_si128(pri_adj);
    let vsec_adj = _mm_cvtsi32_si128(sec_adj);
    let zero = _mm_setzero_si128();
    let v8 = _mm_set1_epi16(8);

    let d0 = DIRS[dir];
    let d1 = DIRS[(dir + 6) & 7];
    let d2 = DIRS[(dir + 2) & 7];
    let off_p = [
        (-d0[0][0] as isize) * sstride - d0[0][1] as isize,
        (d0[0][0] as isize) * sstride + d0[0][1] as isize,
        (-d0[1][0] as isize) * sstride - d0[1][1] as isize,
        (d0[1][0] as isize) * sstride + d0[1][1] as isize,
    ];
    let off_s = [
        (-d1[0][0] as isize) * sstride - d1[0][1] as isize,
        (-d2[0][0] as isize) * sstride - d2[0][1] as isize,
        (d1[0][0] as isize) * sstride + d1[0][1] as isize,
        (d2[0][0] as isize) * sstride + d2[0][1] as isize,
        (-d1[1][0] as isize) * sstride - d1[1][1] as isize,
        (-d2[1][0] as isize) * sstride - d2[1][1] as isize,
        (d1[1][0] as isize) * sstride + d1[1][1] as isize,
        (d2[1][0] as isize) * sstride + d2[1][1] as isize,
    ];
    let vpt0 = _mm_set1_epi16(pt[0] as i16);
    let vpt1 = _mm_set1_epi16(pt[1] as i16);

    #[inline(always)]
    unsafe fn constrain_v(diff: __m128i, thr: __m128i, adj: __m128i, zero: __m128i) -> __m128i {
        let a = _mm_abs_epi16(diff);
        let t = _mm_max_epi16(_mm_sub_epi16(thr, _mm_sra_epi16(a, adj)), zero);
        _mm_sign_epi16(_mm_min_epi16(a, t), diff)
    }

    for i in 0..h {
        let base = sp.offset(((y0 + i) as isize) * sstride + x0 as isize);
        let x = if w == 8 { _mm_loadu_si128(base.cast()) } else { _mm_loadl_epi64(base.cast()) };
        let mut sum = zero;
        let mut mx = x;
        let mut mn = x;

        for (idx, &off) in off_p.iter().enumerate() {
            let p = if w == 8 {
                _mm_loadu_si128(base.offset(off).cast())
            } else {
                _mm_loadl_epi64(base.offset(off).cast())
            };
            mx = _mm_max_epi16(mx, p);
            mn = _mm_min_epi16(mn, p);
            if pri != 0 {
                let c = constrain_v(_mm_sub_epi16(p, x), vpri, vpri_adj, zero);
                let wt = if idx < 2 { vpt0 } else { vpt1 };
                sum = _mm_add_epi16(sum, _mm_mullo_epi16(c, wt));
            }
        }
        for (idx, &off) in off_s.iter().enumerate() {
            let s = if w == 8 {
                _mm_loadu_si128(base.offset(off).cast())
            } else {
                _mm_loadl_epi64(base.offset(off).cast())
            };
            mx = _mm_max_epi16(mx, s);
            mn = _mm_min_epi16(mn, s);
            if sec != 0 {
                let c = constrain_v(_mm_sub_epi16(s, x), vsec, vsec_adj, zero);
                let term = if idx < 4 { _mm_slli_epi16(c, 1) } else { c };
                sum = _mm_add_epi16(sum, term);
            }
        }
        // v = x + ((8 + sum - (sum < 0)) >> 4), clamped to [mn, mx]
        let neg = _mm_cmpgt_epi16(zero, sum);
        let delta = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(v8, sum), neg), 4);
        let res = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(x, delta), mn), mx);
        let out_ptr = dp.add((ybase + i) * dstride + x0);
        if w == 8 {
            _mm_storeu_si128(out_ptr.cast(), res);
        } else {
            _mm_storel_epi64(out_ptr.cast(), res);
        }
    }
}

/// Filters one plane's 8x8 (or 4x4 chroma) block at mi (`r`, `c`) from `src` into `dst`.
#[allow(clippy::too_many_arguments)]
fn filter(src: &Plane, dst: &mut Band, geo: (usize, usize, usize, usize, u32), r: usize, c: usize, str_: (i32, i32, i32, usize)) {
    let (sx, sy, mi_rows, mi_cols, bd) = geo;
    let (pri, sec, damping, dir) = str_;
    let shift = bd - 8;
    let (x0, y0) = ((c * 4) >> sx, (r * 4) >> sy);
    let (w, h) = (8 >> sx, 8 >> sy);
    let pt = PRI_TAPS[((pri >> shift) & 1) as usize];
    let (pri_adj, sec_adj) = (constrain_shift(pri, damping), constrain_shift(sec, damping));

    // Fast path for interior blocks (all 12 neighbor taps lie strictly inside the frame grid).
    let max_x = (mi_cols * 4) >> sx;
    let max_y = (mi_rows * 4) >> sy;
    #[cfg(target_arch = "x86_64")]
    if (w == 8 || w == 4)
        && x0 >= 2
        && y0 >= 2
        && x0 + w + 2 <= max_x
        && y0 + h + 2 <= max_y
        && std::arch::is_x86_feature_detected!("sse4.1")
    {
        // SAFETY: SSE4.1 verified above and all offsets in [-2..=2] stay strictly inside `src.data`.
        unsafe { filter_interior_sse41(src, dst, x0, y0, w, h, pri, sec, pri_adj, sec_adj, pt, dir) };
        return;
    }

    let (mr, mc) = (mi_rows as isize, mi_cols as isize);
    // The block with a margin of 2 samples, the reach of the taps. A sample outside the frame's
    // mode-info grid is unavailable and is left out of the sums and of the clamp.
    let mut win = [[0i32; 12]; 12];
    let mut ok = [[false; 12]; 12];
    for (i, (wr, okr)) in win.iter_mut().zip(ok.iter_mut()).enumerate().take(h + 4) {
        let yy = (y0 + i) as isize - 2;
        for (j, (wv, okv)) in wr.iter_mut().zip(okr.iter_mut()).enumerate().take(w + 4) {
            let xx = (x0 + j) as isize - 2;
            let (cr, cc) = ((yy << sy) >> 2, (xx << sx) >> 2);
            if cr >= 0 && cr < mr && cc >= 0 && cc < mc {
                *okv = true;
                *wv = src.at(xx as usize, yy as usize);
            }
        }
    }
    let dirs = [dir, (dir + 6) & 7, (dir + 2) & 7];
    for i in 0..h {
        for j in 0..w {
            let (ci, cj) = (i + 2, j + 2);
            let x = win[ci][cj];
            let (mut sum, mut mx, mut mn) = (0i32, x, x);
            for k in 0..2 {
                for sign in [-1i32, 1] {
                    let d = DIRS[dir][k];
                    let (py, px) = ((ci as i32 + sign * d[0]) as usize, (cj as i32 + sign * d[1]) as usize);
                    if ok[py][px] {
                        let p = win[py][px];
                        sum += pt[k] * constrain(p - x, pri, pri_adj);
                        mx = mx.max(p);
                        mn = mn.min(p);
                    }
                    for &dd in &dirs[1..] {
                        let d = DIRS[dd][k];
                        let (sy_, sx_) = ((ci as i32 + sign * d[0]) as usize, (cj as i32 + sign * d[1]) as usize);
                        if ok[sy_][sx_] {
                            let s = win[sy_][sx_];
                            sum += SEC_TAPS[k] * constrain(s - x, sec, sec_adj);
                            mx = mx.max(s);
                            mn = mn.min(s);
                        }
                    }
                }
            }
            let v = x + ((8 + sum - (sum < 0) as i32) >> 4);
            dst.data[(y0 + i - dst.row0) * dst.stride + x0 + j] = v.clamp(mn, mx) as u16;
        }
    }
}

/// The 64x64 blocks of a frame are filtered in parallel: each reads only the pre-CDEF copy and
/// writes its own rows of the output, so a band of 16 mode-info rows is one job.
pub fn cdef(f: &mut FrameDec, threads: usize) {
    cdef_with_pre(f, None, threads);
}

/// Like `cdef`, reusing an existing pre-CDEF plane copy (`pre`) when available to avoid a duplicate
/// full-frame clone.
pub(crate) fn cdef_with_pre(f: &mut FrameDec, pre: Option<&[Plane; 3]>, threads: usize) {
    if f.cdef_idx.iter().all(|&i| i < 0) {
        return;
    }
    let owned_src: Option<Vec<Plane>> = if pre.is_none() {
        Some(f.planes.iter().map(copy).collect())
    } else {
        None
    };
    let src: &[Plane] = match pre {
        Some(p) => p,
        None => owned_src.as_deref().unwrap(),
    };
    let mut planes = std::mem::replace(&mut f.planes, [Plane::new(0, 0), Plane::new(0, 0), Plane::new(0, 0)]);
    {
        let f: &FrameDec = f;
        let (mi_rows, mi_cols, bd) = (f.h.mi_rows, f.h.mi_cols, f.bd);
        let shift = bd - 8;
        let ss = f.ss;
        let num_planes = f.num_planes;
        let skip = |r: usize, c: usize| f.mi[r * f.mi_stride + c].skip;
        // Per band, one output band of each plane.
        let mut per_plane: Vec<_> = planes.iter_mut().enumerate().take(num_planes).map(|(p, pl)| bands(pl, 64 >> if p == 0 { 0 } else { ss[1] })).collect();
        let mut jobs = Vec::new();
        for k in 0..mi_rows.div_ceil(16) {
            let outs: Vec<Band> = per_plane.iter_mut().map(|it| it.next().expect("a band per 64 rows")).collect();
            jobs.push((k, outs));
        }
        for_each_par(jobs, threads, |(k, mut outs)| {
            for r in (k * 16..(k * 16 + 16).min(mi_rows)).step_by(2) {
                for c in (0..mi_cols).step_by(2) {
                    let idx = f.cdef_idx[(r >> 4) * f.cdef_stride + (c >> 4)];
                    if idx < 0 || (skip(r, c) && skip(r + 1, c) && skip(r, c + 1) && skip(r + 1, c + 1)) {
                        continue;
                    }
                    let idx = idx as usize;
                    let (ydir, var) = direction(&src[0], bd, r, c);
                    let h = &f.h;
                    let pri = (h.cdef_y_pri[idx] as i32) << shift;
                    let sec = (h.cdef_y_sec[idx] as i32) << shift;
                    let dir = if pri == 0 { 0 } else { ydir };
                    let vs = if var >> 6 != 0 { floor_log2((var >> 6) as u32).min(12) } else { 0 };
                    let pri_adj = if var != 0 { (pri * (4 + vs) + 8) >> 4 } else { 0 };
                    let damping = h.cdef_damping as i32 + shift as i32;
                    filter(&src[0], &mut outs[0], (0, 0, mi_rows, mi_cols, bd), r, c, (pri_adj, sec, damping, dir));
                    if num_planes == 1 {
                        continue;
                    }
                    let pri = (h.cdef_uv_pri[idx] as i32) << shift;
                    let sec = (h.cdef_uv_sec[idx] as i32) << shift;
                    let dir = if pri == 0 { 0 } else { UV_DIR[ss[0]][ss[1]][ydir] };
                    let geo_c = (ss[0], ss[1], mi_rows, mi_cols, bd);
                    for pl in 1..3 {
                        filter(&src[pl], &mut outs[pl], geo_c, r, c, (pri, sec, damping - 1, dir));
                    }
                }
            }
        });
    }
    f.planes = planes;
}

#[cfg(all(test, target_arch = "x86_64"))]
mod simd_tests {
    use super::*;

    #[test]
    fn cdef_interior_sse41_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return;
        }
        let mut state = 0x1357_9BDFu32;
        let mut next = |mask: u32| -> u16 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) & mask) as u16
        };
        for &bd in &[8u32, 10, 12] {
            let mask = (1u32 << bd) - 1;
            let shift = bd - 8;
            let stride = 32usize;
            let src = Plane { data: (0..stride * 32).map(|_| next(mask)).collect(), stride };
            for &(sx, sy) in &[(0usize, 0usize), (1, 1)] {
                let (w, h) = (8 >> sx, 8 >> sy);
                let (r, c) = (4usize, 4usize);
                let (x0, y0) = ((c * 4) >> sx, (r * 4) >> sy);
                for dir in 0..8 {
                    for &(pri_raw, sec_raw) in &[(0i32, 2i32), (5, 0), (11, 4), (15, 2)] {
                        let pri = pri_raw << shift;
                        let sec = sec_raw << shift;
                        let damping = 5 + shift as i32;
                        let pt = PRI_TAPS[((pri >> shift) & 1) as usize];
                        let (pri_adj, sec_adj) = (constrain_shift(pri, damping), constrain_shift(sec, damping));

                        let mut a_data = vec![0u16; stride * 32];
                        let mut b_data = vec![0u16; stride * 32];
                        let mut band_a = Band { data: &mut a_data, stride, row0: 0 };
                        unsafe { filter_interior_sse41(&src, &mut band_a, x0, y0, w, h, pri, sec, pri_adj, sec_adj, pt, dir) };

                        // Scalar reference directly on interior block
                        let dirs = [dir, (dir + 6) & 7, (dir + 2) & 7];
                        for i in 0..h {
                            for j in 0..w {
                                let x = src.at(x0 + j, y0 + i);
                                let (mut sum, mut mx, mut mn) = (0i32, x, x);
                                for k in 0..2 {
                                    for sign in [-1i32, 1] {
                                        let d = DIRS[dir][k];
                                        let p = src.at(((x0 + j) as isize + (sign * d[1]) as isize) as usize, ((y0 + i) as isize + (sign * d[0]) as isize) as usize);
                                        sum += pt[k] * constrain(p - x, pri, pri_adj);
                                        mx = mx.max(p);
                                        mn = mn.min(p);
                                        for &dd in &dirs[1..] {
                                            let d = DIRS[dd][k];
                                            let s = src.at(((x0 + j) as isize + (sign * d[1]) as isize) as usize, ((y0 + i) as isize + (sign * d[0]) as isize) as usize);
                                            sum += SEC_TAPS[k] * constrain(s - x, sec, sec_adj);
                                            mx = mx.max(s);
                                            mn = mn.min(s);
                                        }
                                    }
                                }
                                let v = x + ((8 + sum - (sum < 0) as i32) >> 4);
                                b_data[(y0 + i) * stride + x0 + j] = v.clamp(mn, mx) as u16;
                            }
                        }
                        assert_eq!(a_data, b_data, "bd={bd} sx={sx} dir={dir} pri={pri} sec={sec}");
                    }
                }
            }
        }
    }
}
