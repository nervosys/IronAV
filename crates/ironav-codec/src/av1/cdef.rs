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
#[target_feature(enable = "avx2")]
unsafe fn direction_avx2(p: &Plane, bd: u32, r: usize, c: usize) -> (usize, i32) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256_i32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_srli_si128::<8>(s));
        let s = _mm_add_epi32(s, _mm_srli_si128::<4>(s));
        _mm_cvtsi128_si32(s)
    }

    #[inline(always)]
    unsafe fn weighted_sq_cost(lo: __m128i, hi: __m128i, w_lo: __m256i, w_hi: __m256i) -> i64 {
        let vl = _mm256_cvtepi16_epi32(lo);
        let vh = _mm256_cvtepi16_epi32(hi);
        let sl = _mm256_mullo_epi32(_mm256_mullo_epi32(vl, vl), w_lo);
        let sh = _mm256_mullo_epi32(_mm256_mullo_epi32(vh, vh), w_hi);
        hsum256_i32(_mm256_add_epi32(sl, sh)) as i64
    }

    let (x0, y0) = (c * 4, r * 4);
    let stride = p.stride;
    let sp = p.data.as_ptr().add(y0 * stride + x0);
    let vshift = _mm_cvtsi32_si128((bd - 8) as i32);
    let v128 = _mm_set1_epi16(128);
    let mut rows = [_mm_setzero_si128(); 8];
    for (i, slot) in rows.iter_mut().enumerate() {
        let raw = _mm_loadu_si128(sp.add(i * stride).cast());
        *slot = _mm_sub_epi16(_mm_srl_epi16(raw, vshift), v128);
    }

    let mut cost = [0i64; 8];

    // Dir 2 (horizontal lines -> row sums) and pairwise row sums for Dir 1 & 3.
    let h01 = _mm_hadd_epi16(rows[0], rows[1]);
    let h23 = _mm_hadd_epi16(rows[2], rows[3]);
    let h45 = _mm_hadd_epi16(rows[4], rows[5]);
    let h67 = _mm_hadd_epi16(rows[6], rows[7]);
    let row_sums = _mm_hadd_epi16(_mm_hadd_epi16(h01, h23), _mm_hadd_epi16(h45, h67));
    let sq2 = _mm_madd_epi16(row_sums, row_sums);
    let s2 = _mm_add_epi32(sq2, _mm_srli_si128::<8>(sq2));
    let s2 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    cost[2] = _mm_cvtsi128_si32(s2) as i64 * 105;

    // Dir 6 (vertical lines -> col sums) and pairwise col sums for Dir 5 & 7.
    let p0 = _mm_add_epi16(rows[0], rows[1]);
    let p1 = _mm_add_epi16(rows[2], rows[3]);
    let p2 = _mm_add_epi16(rows[4], rows[5]);
    let p3 = _mm_add_epi16(rows[6], rows[7]);
    let col_sums = _mm_add_epi16(_mm_add_epi16(p0, p1), _mm_add_epi16(p2, p3));
    let sq6 = _mm_madd_epi16(col_sums, col_sums);
    let s6 = _mm_add_epi32(sq6, _mm_srli_si128::<8>(sq6));
    let s6 = _mm_add_epi32(s6, _mm_srli_si128::<4>(s6));
    cost[6] = _mm_cvtsi128_si32(s6) as i64 * 105;

    // Weights for 11-element partial sums (Dirs 1, 3, 5, 7):
    // lo[0..8]: DIV_TABLE[2,4,6,8,8,8,8,8], hi[8..11]: DIV_TABLE[6,4,2,0,0,0,0,0]
    let w11_lo = _mm256_setr_epi32(420, 210, 140, 105, 105, 105, 105, 105);
    let w11_hi = _mm256_setr_epi32(140, 210, 420, 0, 0, 0, 0, 0);

    // Dir 7: p0 at +0, p1 at +1, p2 at +2, p3 at +3.
    let lo7 = _mm_add_epi16(
        _mm_add_epi16(p0, _mm_slli_si128::<2>(p1)),
        _mm_add_epi16(_mm_slli_si128::<4>(p2), _mm_slli_si128::<6>(p3)),
    );
    let hi7 = _mm_add_epi16(
        _mm_srli_si128::<14>(p1),
        _mm_add_epi16(_mm_srli_si128::<12>(p2), _mm_srli_si128::<10>(p3)),
    );
    cost[7] = weighted_sq_cost(lo7, hi7, w11_lo, w11_hi);

    // Dir 5: p3 at +0, p2 at +1, p1 at +2, p0 at +3.
    let lo5 = _mm_add_epi16(
        _mm_add_epi16(p3, _mm_slli_si128::<2>(p2)),
        _mm_add_epi16(_mm_slli_si128::<4>(p1), _mm_slli_si128::<6>(p0)),
    );
    let hi5 = _mm_add_epi16(
        _mm_srli_si128::<14>(p2),
        _mm_add_epi16(_mm_srli_si128::<12>(p1), _mm_srli_si128::<10>(p0)),
    );
    cost[5] = weighted_sq_cost(lo5, hi5, w11_lo, w11_hi);

    // Dir 1 & Dir 3: 4-element pairwise sums q[0..8] shifted by i.
    let mask_lo4 = _mm_setr_epi32(-1, -1, 0, 0);
    let q0 = _mm_and_si128(h01, mask_lo4);
    let q1 = _mm_srli_si128::<8>(h01);
    let q2 = _mm_and_si128(h23, mask_lo4);
    let q3 = _mm_srli_si128::<8>(h23);
    let q4 = _mm_and_si128(h45, mask_lo4);
    let q5 = _mm_srli_si128::<8>(h45);
    let q6 = _mm_and_si128(h67, mask_lo4);
    let q7 = _mm_srli_si128::<8>(h67);

    let lo1 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(q0, _mm_slli_si128::<2>(q1)), _mm_add_epi16(_mm_slli_si128::<4>(q2), _mm_slli_si128::<6>(q3))),
        _mm_add_epi16(_mm_add_epi16(_mm_slli_si128::<8>(q4), _mm_slli_si128::<10>(q5)), _mm_add_epi16(_mm_slli_si128::<12>(q6), _mm_slli_si128::<14>(q7))),
    );
    let hi1 = _mm_add_epi16(
        _mm_add_epi16(_mm_srli_si128::<6>(q5), _mm_srli_si128::<4>(q6)),
        _mm_srli_si128::<2>(q7),
    );
    cost[1] = weighted_sq_cost(lo1, hi1, w11_lo, w11_hi);

    let rev4 = |q: __m128i| _mm_shufflelo_epi16::<0x1B>(q);
    let r0 = rev4(q0);
    let r1 = rev4(q1);
    let r2 = rev4(q2);
    let r3 = rev4(q3);
    let r4 = rev4(q4);
    let r5 = rev4(q5);
    let r6 = rev4(q6);
    let r7 = rev4(q7);
    let lo3 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(r0, _mm_slli_si128::<2>(r1)), _mm_add_epi16(_mm_slli_si128::<4>(r2), _mm_slli_si128::<6>(r3))),
        _mm_add_epi16(_mm_add_epi16(_mm_slli_si128::<8>(r4), _mm_slli_si128::<10>(r5)), _mm_add_epi16(_mm_slli_si128::<12>(r6), _mm_slli_si128::<14>(r7))),
    );
    let hi3 = _mm_add_epi16(
        _mm_add_epi16(_mm_srli_si128::<6>(r5), _mm_srli_si128::<4>(r6)),
        _mm_srli_si128::<2>(r7),
    );
    cost[3] = weighted_sq_cost(lo3, hi3, w11_lo, w11_hi);

    // Weights for 15-element diagonal partial sums (Dirs 0 & 4):
    let w15_lo = _mm256_setr_epi32(840, 420, 280, 210, 168, 140, 120, 105);
    let w15_hi = _mm256_setr_epi32(120, 140, 168, 210, 280, 420, 840, 0);

    // Dir 0: rows[i] shifted left by i elements (lo: 0..8, hi: 8..15).
    let lo0 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(rows[0], _mm_slli_si128::<2>(rows[1])), _mm_add_epi16(_mm_slli_si128::<4>(rows[2]), _mm_slli_si128::<6>(rows[3]))),
        _mm_add_epi16(_mm_add_epi16(_mm_slli_si128::<8>(rows[4]), _mm_slli_si128::<10>(rows[5])), _mm_add_epi16(_mm_slli_si128::<12>(rows[6]), _mm_slli_si128::<14>(rows[7]))),
    );
    let hi0 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(_mm_srli_si128::<14>(rows[1]), _mm_srli_si128::<12>(rows[2])), _mm_add_epi16(_mm_srli_si128::<10>(rows[3]), _mm_srli_si128::<8>(rows[4]))),
        _mm_add_epi16(_mm_add_epi16(_mm_srli_si128::<6>(rows[5]), _mm_srli_si128::<4>(rows[6])), _mm_srli_si128::<2>(rows[7])),
    );
    cost[0] = weighted_sq_cost(lo0, hi0, w15_lo, w15_hi);

    // Dir 4: reversed rows[i] shifted left by i elements.
    let rev_mask = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    let rr: [__m128i; 8] = std::array::from_fn(|i| _mm_shuffle_epi8(rows[i], rev_mask));
    let lo4 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(rr[0], _mm_slli_si128::<2>(rr[1])), _mm_add_epi16(_mm_slli_si128::<4>(rr[2]), _mm_slli_si128::<6>(rr[3]))),
        _mm_add_epi16(_mm_add_epi16(_mm_slli_si128::<8>(rr[4]), _mm_slli_si128::<10>(rr[5])), _mm_add_epi16(_mm_slli_si128::<12>(rr[6]), _mm_slli_si128::<14>(rr[7]))),
    );
    let hi4 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(_mm_srli_si128::<14>(rr[1]), _mm_srli_si128::<12>(rr[2])), _mm_add_epi16(_mm_srli_si128::<10>(rr[3]), _mm_srli_si128::<8>(rr[4]))),
        _mm_add_epi16(_mm_add_epi16(_mm_srli_si128::<6>(rr[5]), _mm_srli_si128::<4>(rr[6])), _mm_srli_si128::<2>(rr[7])),
    );
    cost[4] = weighted_sq_cost(lo4, hi4, w15_lo, w15_hi);

    let (mut best, mut dir) = (0i64, 0usize);
    for (i, &cv) in cost.iter().enumerate() {
        if cv > best {
            best = cv;
            dir = i;
        }
    }
    (dir, ((best - cost[(dir + 4) & 7]) >> 10) as i32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter_interior_avx2(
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

    let vpri = _mm256_set1_epi16(pri as i16);
    let vsec = _mm256_set1_epi16(sec as i16);
    let vpri_adj = _mm_cvtsi32_si128(pri_adj);
    let vsec_adj = _mm_cvtsi32_si128(sec_adj);
    let zero = _mm256_setzero_si256();
    let v8 = _mm256_set1_epi16(8);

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
    let vpt0 = _mm256_set1_epi16(pt[0] as i16);
    let vpt1 = _mm256_set1_epi16(pt[1] as i16);

    #[inline(always)]
    unsafe fn constrain_v256(diff: __m256i, thr: __m256i, adj: __m128i, zero: __m256i) -> __m256i {
        let a = _mm256_abs_epi16(diff);
        let t = _mm256_max_epi16(_mm256_sub_epi16(thr, _mm256_sra_epi16(a, adj)), zero);
        _mm256_sign_epi16(_mm256_min_epi16(a, t), diff)
    }

    if w == 8 && h >= 2 {
        // Process 2 luma rows (16 pixels) per iteration in AVX2.
        let mut i = 0;
        while i + 2 <= h {
            let b0 = sp.offset(((y0 + i) as isize) * sstride + x0 as isize);
            let b1 = b0.offset(sstride);
            let x = _mm256_set_m128i(_mm_loadu_si128(b1.cast()), _mm_loadu_si128(b0.cast()));
            let mut sum = zero;
            let mut mx = x;
            let mut mn = x;
            for (idx, &off) in off_p.iter().enumerate() {
                let p = _mm256_set_m128i(_mm_loadu_si128(b1.offset(off).cast()), _mm_loadu_si128(b0.offset(off).cast()));
                mx = _mm256_max_epi16(mx, p);
                mn = _mm256_min_epi16(mn, p);
                if pri != 0 {
                    let c = constrain_v256(_mm256_sub_epi16(p, x), vpri, vpri_adj, zero);
                    let wt = if idx < 2 { vpt0 } else { vpt1 };
                    sum = _mm256_add_epi16(sum, _mm256_mullo_epi16(c, wt));
                }
            }
            for (idx, &off) in off_s.iter().enumerate() {
                let s = _mm256_set_m128i(_mm_loadu_si128(b1.offset(off).cast()), _mm_loadu_si128(b0.offset(off).cast()));
                mx = _mm256_max_epi16(mx, s);
                mn = _mm256_min_epi16(mn, s);
                if sec != 0 {
                    let c = constrain_v256(_mm256_sub_epi16(s, x), vsec, vsec_adj, zero);
                    let term = if idx < 4 { _mm256_slli_epi16::<1>(c) } else { c };
                    sum = _mm256_add_epi16(sum, term);
                }
            }
            let neg = _mm256_cmpgt_epi16(zero, sum);
            let delta = _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(v8, sum), neg));
            let res = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(x, delta), mn), mx);
            _mm_storeu_si128(dp.add((ybase + i) * dstride + x0).cast(), _mm256_castsi256_si128(res));
            _mm_storeu_si128(dp.add((ybase + i + 1) * dstride + x0).cast(), _mm256_extracti128_si256::<1>(res));
            i += 2;
        }
        return;
    }

    if w == 4 && h == 4 {
        // Process all 4x4 = 16 chroma pixels in a single YMM register!
        let b0 = sp.offset((y0 as isize) * sstride + x0 as isize);
        let b1 = b0.offset(sstride);
        let b2 = b1.offset(sstride);
        let b3 = b2.offset(sstride);
        #[inline(always)]
        unsafe fn load4x4(b0: *const u16, b1: *const u16, b2: *const u16, b3: *const u16, off: isize) -> __m256i {
            let lo = _mm_unpacklo_epi64(_mm_loadl_epi64(b0.offset(off).cast()), _mm_loadl_epi64(b1.offset(off).cast()));
            let hi = _mm_unpacklo_epi64(_mm_loadl_epi64(b2.offset(off).cast()), _mm_loadl_epi64(b3.offset(off).cast()));
            _mm256_set_m128i(hi, lo)
        }
        let x = load4x4(b0, b1, b2, b3, 0);
        let mut sum = zero;
        let mut mx = x;
        let mut mn = x;
        for (idx, &off) in off_p.iter().enumerate() {
            let p = load4x4(b0, b1, b2, b3, off);
            mx = _mm256_max_epi16(mx, p);
            mn = _mm256_min_epi16(mn, p);
            if pri != 0 {
                let c = constrain_v256(_mm256_sub_epi16(p, x), vpri, vpri_adj, zero);
                let wt = if idx < 2 { vpt0 } else { vpt1 };
                sum = _mm256_add_epi16(sum, _mm256_mullo_epi16(c, wt));
            }
        }
        for (idx, &off) in off_s.iter().enumerate() {
            let s = load4x4(b0, b1, b2, b3, off);
            mx = _mm256_max_epi16(mx, s);
            mn = _mm256_min_epi16(mn, s);
            if sec != 0 {
                let c = constrain_v256(_mm256_sub_epi16(s, x), vsec, vsec_adj, zero);
                let term = if idx < 4 { _mm256_slli_epi16::<1>(c) } else { c };
                sum = _mm256_add_epi16(sum, term);
            }
        }
        let neg = _mm256_cmpgt_epi16(zero, sum);
        let delta = _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(v8, sum), neg));
        let res = _mm256_min_epi16(_mm256_max_epi16(_mm256_add_epi16(x, delta), mn), mx);
        let lo = _mm256_castsi256_si128(res);
        let hi = _mm256_extracti128_si256::<1>(res);
        _mm_storel_epi64(dp.add(ybase * dstride + x0).cast(), lo);
        _mm_storel_epi64(dp.add((ybase + 1) * dstride + x0).cast(), _mm_srli_si128::<8>(lo));
        _mm_storel_epi64(dp.add((ybase + 2) * dstride + x0).cast(), hi);
        _mm_storel_epi64(dp.add((ybase + 3) * dstride + x0).cast(), _mm_srli_si128::<8>(hi));
        return;
    }

    filter_interior_sse41(src, dst, x0, y0, w, h, pri, sec, pri_adj, sec_adj, pt, dir);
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
fn filter(src: &Plane, dst: &mut Band, geo: (usize, usize, usize, usize, u32), r: usize, c: usize, str_: (i32, i32, i32, usize), simd: (bool, bool)) {
    let (sx, sy, mi_rows, mi_cols, bd) = geo;
    let (pri, sec, damping, dir) = str_;
    let (has_avx2, has_sse41) = simd;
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
    {
        if has_avx2 {
            // SAFETY: AVX2 verified by caller and all offsets in [-2..=2] stay strictly inside `src.data`.
            unsafe { filter_interior_avx2(src, dst, x0, y0, w, h, pri, sec, pri_adj, sec_adj, pt, dir) };
            return;
        }
        if has_sse41 {
            // SAFETY: SSE4.1 verified by caller and all offsets in [-2..=2] stay strictly inside `src.data`.
            unsafe { filter_interior_sse41(src, dst, x0, y0, w, h, pri, sec, pri_adj, sec_adj, pt, dir) };
            return;
        }
    }
    let _ = (has_avx2, has_sse41);

    let (mr, mc) = (mi_rows as isize, mi_cols as isize);
    #[cfg(target_arch = "aarch64")]
    if has_avx2 {
        let at = (y0 - dst.row0) * dst.stride + x0;
        assert!(at + (h - 1) * dst.stride + w <= dst.data.len(), "CDEF block outside its picture");
        let (strengths, dstride) = (((pri, pri_adj), (sec, sec_adj)), dst.stride);
        if x0 >= 2 && y0 >= 2 && x0 + w + 2 <= max_x && y0 + h + 2 <= max_y {
            assert!((y0 + h + 1) * src.stride + x0 + w + 2 <= src.data.len(), "CDEF block outside its picture");
            // SAFETY: the block and the two samples around it are in bounds (checked above).
            unsafe {
                let s = src.data.as_ptr().add(y0 * src.stride + x0);
                filter_neon::<false>(s, src.stride, std::ptr::null(), dst.data.as_mut_ptr().add(at), dstride, (w, h), strengths.0, strengths.1, pt, dir);
            }
            return;
        }
        // At the picture's edge: a copy of the block's window, and which samples are inside.
        const WS: usize = 16;
        let (mut win, mut avail) = ([0u16; 12 * WS], [0u16; 12 * WS]);
        for i in 0..h + 4 {
            let yy = (y0 + i) as isize - 2;
            let cr = (yy << sy) >> 2;
            if cr < 0 || cr >= mr {
                continue;
            }
            for j in 0..w + 4 {
                let xx = (x0 + j) as isize - 2;
                let cc = (xx << sx) >> 2;
                if cc >= 0 && cc < mc {
                    win[i * WS + j] = src.at(xx as usize, yy as usize) as u16;
                    avail[i * WS + j] = 0xFFFF;
                }
            }
        }
        // SAFETY: the kernel reads rows `0..h + 4` and columns `0..w + 4` of the 12-row windows,
        // and the block lies in `dst` (asserted above).
        unsafe {
            let (s, a) = (win.as_ptr().add(2 * WS + 2), avail.as_ptr().add(2 * WS + 2));
            filter_neon::<true>(s, WS, a, dst.data.as_mut_ptr().add(at), dstride, (w, h), strengths.0, strengths.1, pt, dir);
        }
        return;
    }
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
        let skip = |r: usize, c: usize| f.mi_at(r, c).skip();
        // Per band, one output band of each plane.
        let mut per_plane: Vec<_> = planes.iter_mut().enumerate().take(num_planes).map(|(p, pl)| bands(pl, 64 >> if p == 0 { 0 } else { ss[1] })).collect();
        let mut jobs = Vec::new();
        for k in 0..mi_rows.div_ceil(16) {
            let outs: Vec<Band> = per_plane.iter_mut().map(|it| it.next().expect("a band per 64 rows")).collect();
            jobs.push((k, outs));
        }
        #[cfg(target_arch = "x86_64")]
        let simd = (std::arch::is_x86_feature_detected!("avx2"), std::arch::is_x86_feature_detected!("sse4.1"));
        // On AArch64 the first stands for NEON, which is always there.
        #[cfg(not(target_arch = "x86_64"))]
        let simd = (cfg!(target_arch = "aarch64"), false);

        for_each_par(jobs, threads, |(k, mut outs)| {
            let h = &f.h;
            let damping = h.cdef_damping as i32 + shift as i32;
            let geo_y = (0, 0, mi_rows, mi_cols, bd);
            let geo_c = (ss[0], ss[1], mi_rows, mi_cols, bd);
            for r in (k * 16..(k * 16 + 16).min(mi_rows)).step_by(2) {
                for c in (0..mi_cols).step_by(2) {
                    let idx = f.cdef_idx[(r >> 4) * f.cdef_stride + (c >> 4)];
                    if idx < 0 || (skip(r, c) && skip(r + 1, c) && skip(r, c + 1) && skip(r + 1, c + 1)) {
                        continue;
                    }
                    let idx = idx as usize;
                    let pri = (h.cdef_y_pri[idx] as i32) << shift;
                    let sec = (h.cdef_y_sec[idx] as i32) << shift;
                    let uv_pri = if num_planes > 1 { (h.cdef_uv_pri[idx] as i32) << shift } else { 0 };
                    let uv_sec = if num_planes > 1 { (h.cdef_uv_sec[idx] as i32) << shift } else { 0 };
                    if pri == 0 && sec == 0 && uv_pri == 0 && uv_sec == 0 {
                        continue;
                    }
                    let (ydir, var) = if pri != 0 || uv_pri != 0 {
                        #[cfg(target_arch = "x86_64")]
                        if simd.0 {
                            // SAFETY: AVX2 checked once outside loop; block (r, c) lies in frame grid.
                            unsafe { direction_avx2(&src[0], bd, r, c) }
                        } else {
                            direction(&src[0], bd, r, c)
                        }
                        #[cfg(target_arch = "aarch64")]
                        let found = direction_neon(&src[0], bd, r, c);
                        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                        let found = direction(&src[0], bd, r, c);
                        #[cfg(not(target_arch = "x86_64"))]
                        found
                    } else {
                        (0, 0)
                    };
                    if pri != 0 || sec != 0 {
                        let dir = if pri == 0 { 0 } else { ydir };
                        let vs = if var >> 6 != 0 { floor_log2((var >> 6) as u32).min(12) } else { 0 };
                        let pri_adj = if var != 0 { (pri * (4 + vs) + 8) >> 4 } else { 0 };
                        if pri_adj != 0 || sec != 0 {
                            filter(&src[0], &mut outs[0], geo_y, r, c, (pri_adj, sec, damping, dir), simd);
                        }
                    }
                    if num_planes > 1 && (uv_pri != 0 || uv_sec != 0) {
                        let dir = if uv_pri == 0 { 0 } else { UV_DIR[ss[0]][ss[1]][ydir] };
                        for pl in 1..3 {
                            filter(&src[pl], &mut outs[pl], geo_c, r, c, (uv_pri, uv_sec, damping - 1, dir), simd);
                        }
                    }
                }
            }
        });
    }
    f.planes = planes;
}

/// Native 8-bit `cdef_direction` on a `u8` buffer (`src_y0` is the row offset of `r * 4` in `src`).
fn direction_u8(src: &[u8], stride: usize, x0: usize, src_y0: usize) -> (usize, i32) {
    let mut cost = [0i64; 8];
    let mut part = [[0i32; 15]; 8];
    for i in 0..8 {
        let row = &src[(src_y0 + i) * stride + x0..(src_y0 + i) * stride + x0 + 8];
        let ih = i >> 1;
        for j in 0..8 {
            let x = row[j] as i32 - 128;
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

/// As `direction_u8`, with NEON.
#[cfg(target_arch = "aarch64")]
fn direction_u8_neon(src: &[u8], stride: usize, x0: usize, src_y0: usize) -> (usize, i32) {
    let at = src_y0 * stride + x0;
    assert!(at + 7 * stride + 8 <= src.len(), "CDEF direction block outside luma input");
    // SAFETY: the 8x8 block is in bounds (asserted above).
    best_direction(unsafe { super::neon::cdef_costs(src.as_ptr().add(at), stride) })
}

/// As `direction`, with NEON.
#[cfg(target_arch = "aarch64")]
fn direction_neon(p: &Plane, bd: u32, r: usize, c: usize) -> (usize, i32) {
    let at = r * 4 * p.stride + c * 4;
    assert!(at + 7 * p.stride + 8 <= p.data.len(), "CDEF direction block outside luma input");
    // SAFETY: the 8x8 block is in bounds (asserted above).
    best_direction(unsafe { super::neon::cdef_costs_u16(p.data.as_ptr().add(at), p.stride, bd) })
}

#[cfg(target_arch = "aarch64")]
fn best_direction(cost: [i64; 8]) -> (usize, i32) {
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
#[target_feature(enable = "avx2")]
unsafe fn direction_u8_avx2(src: &[u8], stride: usize, x0: usize, src_y0: usize) -> (usize, i32) {
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256_i32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_srli_si128::<8>(s));
        let s = _mm_add_epi32(s, _mm_srli_si128::<4>(s));
        _mm_cvtsi128_si32(s)
    }

    #[inline(always)]
    unsafe fn weighted_sq_cost(lo: __m128i, hi: __m128i, w_lo: __m256i, w_hi: __m256i) -> i64 {
        let vl = _mm256_cvtepi16_epi32(lo);
        let vh = _mm256_cvtepi16_epi32(hi);
        let sl = _mm256_mullo_epi32(_mm256_mullo_epi32(vl, vl), w_lo);
        let sh = _mm256_mullo_epi32(_mm256_mullo_epi32(vh, vh), w_hi);
        hsum256_i32(_mm256_add_epi32(sl, sh)) as i64
    }

    let sp = src.as_ptr().add(src_y0 * stride + x0);
    let v128 = _mm_set1_epi16(128);
    let mut rows = [_mm_setzero_si128(); 8];
    for (i, slot) in rows.iter_mut().enumerate() {
        let raw = _mm_cvtepu8_epi16(_mm_loadl_epi64(sp.add(i * stride).cast()));
        *slot = _mm_sub_epi16(raw, v128);
    }

    let mut cost = [0i64; 8];
    let h01 = _mm_hadd_epi16(rows[0], rows[1]);
    let h23 = _mm_hadd_epi16(rows[2], rows[3]);
    let h45 = _mm_hadd_epi16(rows[4], rows[5]);
    let h67 = _mm_hadd_epi16(rows[6], rows[7]);
    let row_sums = _mm_hadd_epi16(_mm_hadd_epi16(h01, h23), _mm_hadd_epi16(h45, h67));
    let sq2 = _mm_madd_epi16(row_sums, row_sums);
    let s2 = _mm_add_epi32(sq2, _mm_srli_si128::<8>(sq2));
    let s2 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    cost[2] = _mm_cvtsi128_si32(s2) as i64 * 105;

    let p0 = _mm_add_epi16(rows[0], rows[1]);
    let p1 = _mm_add_epi16(rows[2], rows[3]);
    let p2 = _mm_add_epi16(rows[4], rows[5]);
    let p3 = _mm_add_epi16(rows[6], rows[7]);
    let col_sums = _mm_add_epi16(_mm_add_epi16(p0, p1), _mm_add_epi16(p2, p3));
    let sq6 = _mm_madd_epi16(col_sums, col_sums);
    let s6 = _mm_add_epi32(sq6, _mm_srli_si128::<8>(sq6));
    let s6 = _mm_add_epi32(s6, _mm_srli_si128::<4>(s6));
    cost[6] = _mm_cvtsi128_si32(s6) as i64 * 105;

    let w11_lo = _mm256_setr_epi32(420, 210, 140, 105, 105, 105, 105, 105);
    let w11_hi = _mm256_setr_epi32(140, 210, 420, 0, 0, 0, 0, 0);

    let lo7 = _mm_add_epi16(_mm_add_epi16(p0, _mm_slli_si128::<2>(p1)), _mm_add_epi16(_mm_slli_si128::<4>(p2), _mm_slli_si128::<6>(p3)));
    let hi7 = _mm_add_epi16(_mm_srli_si128::<14>(p1), _mm_add_epi16(_mm_srli_si128::<12>(p2), _mm_srli_si128::<10>(p3)));
    cost[7] = weighted_sq_cost(lo7, hi7, w11_lo, w11_hi);

    let lo5 = _mm_add_epi16(_mm_add_epi16(p3, _mm_slli_si128::<2>(p2)), _mm_add_epi16(_mm_slli_si128::<4>(p1), _mm_slli_si128::<6>(p0)));
    let hi5 = _mm_add_epi16(_mm_srli_si128::<14>(p2), _mm_add_epi16(_mm_srli_si128::<12>(p1), _mm_srli_si128::<10>(p0)));
    cost[5] = weighted_sq_cost(lo5, hi5, w11_lo, w11_hi);

    let mask_lo4 = _mm_setr_epi32(-1, -1, 0, 0);
    let q0 = _mm_and_si128(h01, mask_lo4);
    let q1 = _mm_srli_si128::<8>(h01);
    let q2 = _mm_and_si128(h23, mask_lo4);
    let q3 = _mm_srli_si128::<8>(h23);
    let q4 = _mm_and_si128(h45, mask_lo4);
    let q5 = _mm_srli_si128::<8>(h45);
    let q6 = _mm_and_si128(h67, mask_lo4);
    let q7 = _mm_srli_si128::<8>(h67);

    let lo1 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(q0, _mm_slli_si128::<2>(q1)), _mm_add_epi16(_mm_slli_si128::<4>(q2), _mm_slli_si128::<6>(q3))),
        _mm_add_epi16(_mm_add_epi16(_mm_slli_si128::<8>(q4), _mm_slli_si128::<10>(q5)), _mm_add_epi16(_mm_slli_si128::<12>(q6), _mm_slli_si128::<14>(q7))),
    );
    let hi1 = _mm_add_epi16(_mm_add_epi16(_mm_srli_si128::<6>(q5), _mm_srli_si128::<4>(q6)), _mm_srli_si128::<2>(q7));
    cost[1] = weighted_sq_cost(lo1, hi1, w11_lo, w11_hi);

    let rev4 = |q: __m128i| _mm_shufflelo_epi16::<0x1B>(q);
    let (r0, r1, r2, r3, r4, r5, r6, r7) = (rev4(q0), rev4(q1), rev4(q2), rev4(q3), rev4(q4), rev4(q5), rev4(q6), rev4(q7));
    let lo3 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(r0, _mm_slli_si128::<2>(r1)), _mm_add_epi16(_mm_slli_si128::<4>(r2), _mm_slli_si128::<6>(r3))),
        _mm_add_epi16(_mm_add_epi16(_mm_slli_si128::<8>(r4), _mm_slli_si128::<10>(r5)), _mm_add_epi16(_mm_slli_si128::<12>(r6), _mm_slli_si128::<14>(r7))),
    );
    let hi3 = _mm_add_epi16(_mm_add_epi16(_mm_srli_si128::<6>(r5), _mm_srli_si128::<4>(r6)), _mm_srli_si128::<2>(r7));
    cost[3] = weighted_sq_cost(lo3, hi3, w11_lo, w11_hi);

    let w15_lo = _mm256_setr_epi32(840, 420, 280, 210, 168, 140, 120, 105);
    let w15_hi = _mm256_setr_epi32(120, 140, 168, 210, 280, 420, 840, 0);

    let lo0 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(rows[0], _mm_slli_si128::<2>(rows[1])), _mm_add_epi16(_mm_slli_si128::<4>(rows[2]), _mm_slli_si128::<6>(rows[3]))),
        _mm_add_epi16(_mm_add_epi16(_mm_slli_si128::<8>(rows[4]), _mm_slli_si128::<10>(rows[5])), _mm_add_epi16(_mm_slli_si128::<12>(rows[6]), _mm_slli_si128::<14>(rows[7]))),
    );
    let hi0 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(_mm_srli_si128::<14>(rows[1]), _mm_srli_si128::<12>(rows[2])), _mm_add_epi16(_mm_srli_si128::<10>(rows[3]), _mm_srli_si128::<8>(rows[4]))),
        _mm_add_epi16(_mm_add_epi16(_mm_srli_si128::<6>(rows[5]), _mm_srli_si128::<4>(rows[6])), _mm_srli_si128::<2>(rows[7])),
    );
    cost[0] = weighted_sq_cost(lo0, hi0, w15_lo, w15_hi);

    let rev_mask = _mm_setr_epi8(14, 15, 12, 13, 10, 11, 8, 9, 6, 7, 4, 5, 2, 3, 0, 1);
    let rr: [__m128i; 8] = std::array::from_fn(|i| _mm_shuffle_epi8(rows[i], rev_mask));
    let lo4 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(rr[0], _mm_slli_si128::<2>(rr[1])), _mm_add_epi16(_mm_slli_si128::<4>(rr[2]), _mm_slli_si128::<6>(rr[3]))),
        _mm_add_epi16(_mm_add_epi16(_mm_slli_si128::<8>(rr[4]), _mm_slli_si128::<10>(rr[5])), _mm_add_epi16(_mm_slli_si128::<12>(rr[6]), _mm_slli_si128::<14>(rr[7]))),
    );
    let hi4 = _mm_add_epi16(
        _mm_add_epi16(_mm_add_epi16(_mm_srli_si128::<14>(rr[1]), _mm_srli_si128::<12>(rr[2])), _mm_add_epi16(_mm_srli_si128::<10>(rr[3]), _mm_srli_si128::<8>(rr[4]))),
        _mm_add_epi16(_mm_add_epi16(_mm_srli_si128::<6>(rr[5]), _mm_srli_si128::<4>(rr[6])), _mm_srli_si128::<2>(rr[7])),
    );
    cost[4] = weighted_sq_cost(lo4, hi4, w15_lo, w15_hi);

    let (mut best, mut dir) = (0i64, 0usize);
    for (i, &cv) in cost.iter().enumerate() {
        if cv > best {
            best = cv;
            dir = i;
        }
    }
    (dir, ((best - cost[(dir + 4) & 7]) >> 10) as i32)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter_interior_u8_avx2<const MASKED: bool>(
    src: &[u8],
    sstride: usize,
    dst: &mut [u8],
    dstride: usize,
    x0: usize,
    src_y0: usize,
    dst_y0: usize,
    dst_x0: usize,
    avail: *const u8,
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
    let ss = sstride as isize;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    // With `MASKED`, `avail` has `src`'s layout and is 0xFF where a pixel is available: a tap on an
    // unavailable pixel takes the centre pixel's value instead, which adds nothing to the sum and
    // cannot move the min or max, as the spec's exclusion of unavailable pixels requires.
    let ap = avail;
    #[inline(always)]
    unsafe fn rows4(base: *const u8, y: usize, ss: isize, x0: usize) -> [*const u8; 4] {
        let b0 = base.wrapping_offset(y as isize * ss + x0 as isize);
        [b0, b0.wrapping_offset(ss), b0.wrapping_offset(2 * ss), b0.wrapping_offset(3 * ss)]
    }
    #[inline(always)]
    unsafe fn sel256<const M: bool>(x: __m256i, p: __m256i, m: [*const u8; 4], off: isize) -> __m256i {
        if !M {
            return p;
        }
        let lo = _mm_unpacklo_epi64(_mm_loadl_epi64(m[0].offset(off).cast()), _mm_loadl_epi64(m[1].offset(off).cast()));
        let hi = _mm_unpacklo_epi64(_mm_loadl_epi64(m[2].offset(off).cast()), _mm_loadl_epi64(m[3].offset(off).cast()));
        _mm256_blendv_epi8(x, p, _mm256_set_m128i(hi, lo))
    }
    #[inline(always)]
    unsafe fn sel128<const M: bool>(x: __m128i, p: __m128i, m: [*const u8; 4], off: isize) -> __m128i {
        if !M {
            return p;
        }
        let ld = |r: *const u8| (r.offset(off) as *const i32).read_unaligned();
        _mm_blendv_epi8(x, p, _mm_setr_epi32(ld(m[0]), ld(m[1]), ld(m[2]), ld(m[3])))
    }

    let d0 = DIRS[dir];
    let d1 = DIRS[(dir + 6) & 7];
    let d2 = DIRS[(dir + 2) & 7];
    let off_p = [
        (-d0[0][0] as isize) * ss - d0[0][1] as isize,
        (d0[0][0] as isize) * ss + d0[0][1] as isize,
        (-d0[1][0] as isize) * ss - d0[1][1] as isize,
        (d0[1][0] as isize) * ss + d0[1][1] as isize,
    ];
    let off_s = [
        (-d1[0][0] as isize) * ss - d1[0][1] as isize,
        (-d2[0][0] as isize) * ss - d2[0][1] as isize,
        (d1[0][0] as isize) * ss + d1[0][1] as isize,
        (d2[0][0] as isize) * ss + d2[0][1] as isize,
        (-d1[1][0] as isize) * ss - d1[1][1] as isize,
        (-d2[1][0] as isize) * ss - d2[1][1] as isize,
        (d1[1][0] as isize) * ss + d1[1][1] as isize,
        (d2[1][0] as isize) * ss + d2[1][1] as isize,
    ];

    let pri_mask_u8 = 0xFFu8.checked_shr(pri_adj as u32).unwrap_or(0) as i8;
    let sec_mask_u8 = 0xFFu8.checked_shr(sec_adj as u32).unwrap_or(0) as i8;
    let vpri_adj = _mm_cvtsi32_si128(pri_adj);
    let vsec_adj = _mm_cvtsi32_si128(sec_adj);

    // Native 8-bit `u8` CDEF (32 pixels = 4 rows of 8x8 per YMM pass!).
    // Proof of zero `u8` overflow: 8-bit AV1 has `pri <= 15`, `sec <= 4`, so
    // `max_pos_sum <= 12*15 + 12*4 = 228 <= 255` and `max_neg_sum <= 228 <= 255`.
    if w == 8 && h == 8 {
        let zero = _mm256_setzero_si256();
        let vpri = _mm256_set1_epi8(pri as i8);
        let vsec = _mm256_set1_epi8(sec as i8);
        let vpri_mask = _mm256_set1_epi8(pri_mask_u8);
        let vsec_mask = _mm256_set1_epi8(sec_mask_u8);
        let v8 = _mm256_set1_epi16(8);

        #[inline(always)]
        unsafe fn load4x8(b0: *const u8, b1: *const u8, b2: *const u8, b3: *const u8, off: isize) -> __m256i {
            let lo = _mm_unpacklo_epi64(_mm_loadl_epi64(b0.offset(off).cast()), _mm_loadl_epi64(b1.offset(off).cast()));
            let hi = _mm_unpacklo_epi64(_mm_loadl_epi64(b2.offset(off).cast()), _mm_loadl_epi64(b3.offset(off).cast()));
            _mm256_set_m128i(hi, lo)
        }

        #[inline(always)]
        unsafe fn constrain_u8_256(
            p: __m256i,
            x: __m256i,
            vthr: __m256i,
            vadj: __m128i,
            vmask: __m256i,
            zero: __m256i,
        ) -> (__m256i, __m256i) {
            let pos_d = _mm256_subs_epu8(p, x);
            let neg_d = _mm256_subs_epu8(x, p);
            let abs_d = _mm256_or_si256(pos_d, neg_d);
            let a_shr = _mm256_and_si256(_mm256_srl_epi16(abs_d, vadj), vmask);
            let t = _mm256_subs_epu8(vthr, a_shr);
            let mag = _mm256_min_epu8(abs_d, t);
            let is_neg = _mm256_cmpeq_epi8(pos_d, zero);
            (_mm256_andnot_si256(is_neg, mag), _mm256_and_si256(is_neg, mag))
        }

        for half in 0..2 {
            let y_off = half * 4;
            let b0 = sp.offset(((src_y0 + y_off) as isize) * ss + x0 as isize);
            let b1 = b0.offset(ss);
            let b2 = b1.offset(ss);
            let b3 = b2.offset(ss);
            let mr = rows4(ap, src_y0 + y_off, ss, x0);
            let x = load4x8(b0, b1, b2, b3, 0);
            let mut mx = x;
            let mut mn = x;
            let mut pos_sum = zero;
            let mut neg_sum = zero;

            if pri != 0 {
                let mut p01_p = zero;
                let mut p01_n = zero;
                for &off in &off_p[..2] {
                    let p = sel256::<MASKED>(x, load4x8(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, p);
                    mn = _mm256_min_epu8(mn, p);
                    let (mp, mn_) = constrain_u8_256(p, x, vpri, vpri_adj, vpri_mask, zero);
                    p01_p = _mm256_add_epi8(p01_p, mp);
                    p01_n = _mm256_add_epi8(p01_n, mn_);
                }
                let mut p23_p = zero;
                let mut p23_n = zero;
                for &off in &off_p[2..] {
                    let p = sel256::<MASKED>(x, load4x8(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, p);
                    mn = _mm256_min_epu8(mn, p);
                    let (mp, mn_) = constrain_u8_256(p, x, vpri, vpri_adj, vpri_mask, zero);
                    p23_p = _mm256_add_epi8(p23_p, mp);
                    p23_n = _mm256_add_epi8(p23_n, mn_);
                }
                if pt[0] == 4 {
                    // weights [4, 2]
                    let p01_p2 = _mm256_add_epi8(p01_p, p01_p);
                    let p01_n2 = _mm256_add_epi8(p01_n, p01_n);
                    pos_sum = _mm256_add_epi8(_mm256_add_epi8(p01_p2, p01_p2), _mm256_add_epi8(p23_p, p23_p));
                    neg_sum = _mm256_add_epi8(_mm256_add_epi8(p01_n2, p01_n2), _mm256_add_epi8(p23_n, p23_n));
                } else {
                    // weights [3, 3]
                    let ap = _mm256_add_epi8(p01_p, p23_p);
                    let an = _mm256_add_epi8(p01_n, p23_n);
                    pos_sum = _mm256_add_epi8(ap, _mm256_add_epi8(ap, ap));
                    neg_sum = _mm256_add_epi8(an, _mm256_add_epi8(an, an));
                }
            } else {
                for &off in &off_p {
                    let p = sel256::<MASKED>(x, load4x8(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, p);
                    mn = _mm256_min_epu8(mn, p);
                }
            }

            if sec != 0 {
                let mut s03_p = zero;
                let mut s03_n = zero;
                for &off in &off_s[..4] {
                    let s = sel256::<MASKED>(x, load4x8(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, s);
                    mn = _mm256_min_epu8(mn, s);
                    let (mp, mn_) = constrain_u8_256(s, x, vsec, vsec_adj, vsec_mask, zero);
                    s03_p = _mm256_add_epi8(s03_p, mp);
                    s03_n = _mm256_add_epi8(s03_n, mn_);
                }
                let mut s47_p = zero;
                let mut s47_n = zero;
                for &off in &off_s[4..] {
                    let s = sel256::<MASKED>(x, load4x8(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, s);
                    mn = _mm256_min_epu8(mn, s);
                    let (mp, mn_) = constrain_u8_256(s, x, vsec, vsec_adj, vsec_mask, zero);
                    s47_p = _mm256_add_epi8(s47_p, mp);
                    s47_n = _mm256_add_epi8(s47_n, mn_);
                }
                pos_sum = _mm256_add_epi8(pos_sum, _mm256_add_epi8(_mm256_add_epi8(s03_p, s03_p), s47_p));
                neg_sum = _mm256_add_epi8(neg_sum, _mm256_add_epi8(_mm256_add_epi8(s03_n, s03_n), s47_n));
            } else {
                for &off in &off_s {
                    let s = sel256::<MASKED>(x, load4x8(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, s);
                    mn = _mm256_min_epu8(mn, s);
                }
            }

            // Finish rows 0,1 (lo 128b) and rows 2,3 (hi 128b).
            let sum_lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(pos_sum)), _mm256_cvtepu8_epi16(_mm256_castsi256_si128(neg_sum)));
            let d_lo = _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(v8, sum_lo), _mm256_cmpgt_epi16(zero, sum_lo)));
            let r_lo = _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(x)), d_lo);
            let p_lo = _mm_packus_epi16(_mm256_castsi256_si128(r_lo), _mm256_extracti128_si256::<1>(r_lo));
            let c_lo = _mm_min_epu8(_mm_max_epu8(p_lo, _mm256_castsi256_si128(mn)), _mm256_castsi256_si128(mx));

            let sum_hi = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(pos_sum)),
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(neg_sum)),
            );
            let d_hi = _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(v8, sum_hi), _mm256_cmpgt_epi16(zero, sum_hi)));
            let r_hi = _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(x)), d_hi);
            let p_hi = _mm_packus_epi16(_mm256_castsi256_si128(r_hi), _mm256_extracti128_si256::<1>(r_hi));
            let c_hi = _mm_min_epu8(_mm_max_epu8(p_hi, _mm256_extracti128_si256::<1>(mn)), _mm256_extracti128_si256::<1>(mx));

            _mm_storel_epi64(dp.add((dst_y0 + y_off) * dstride + dst_x0).cast(), c_lo);
            _mm_storel_epi64(dp.add((dst_y0 + y_off + 1) * dstride + dst_x0).cast(), _mm_srli_si128::<8>(c_lo));
            _mm_storel_epi64(dp.add((dst_y0 + y_off + 2) * dstride + dst_x0).cast(), c_hi);
            _mm_storel_epi64(dp.add((dst_y0 + y_off + 3) * dstride + dst_x0).cast(), _mm_srli_si128::<8>(c_hi));
        }
        return;
    }

    // Native 8-bit 16-pixel single-XMM pass for 4x4 chroma (or 8x4)!
    if (w == 4 && h == 4) || (w == 8 && h == 4) {
        let zero128 = _mm_setzero_si128();
        let zero256 = _mm256_setzero_si256();
        let vpri = _mm_set1_epi8(pri as i8);
        let vsec = _mm_set1_epi8(sec as i8);
        let vpri_mask = _mm_set1_epi8(pri_mask_u8);
        let vsec_mask = _mm_set1_epi8(sec_mask_u8);
        let v8 = _mm256_set1_epi16(8);

        #[inline(always)]
        unsafe fn constrain_u8_128(
            p: __m128i,
            x: __m128i,
            vthr: __m128i,
            vadj: __m128i,
            vmask: __m128i,
            zero: __m128i,
        ) -> (__m128i, __m128i) {
            let pos_d = _mm_subs_epu8(p, x);
            let neg_d = _mm_subs_epu8(x, p);
            let abs_d = _mm_or_si128(pos_d, neg_d);
            let a_shr = _mm_and_si128(_mm_srl_epi16(abs_d, vadj), vmask);
            let t = _mm_subs_epu8(vthr, a_shr);
            let mag = _mm_min_epu8(abs_d, t);
            let is_neg = _mm_cmpeq_epi8(pos_d, zero);
            (_mm_andnot_si128(is_neg, mag), _mm_and_si128(is_neg, mag))
        }

        let b0 = sp.offset((src_y0 as isize) * ss + x0 as isize);
        let b1 = b0.offset(ss);
        let b2 = b1.offset(ss);
        let b3 = b2.offset(ss);
        let mr = rows4(ap, src_y0, ss, x0);

        if w == 4 {
            #[inline(always)]
            unsafe fn load4x4_128(b0: *const u8, b1: *const u8, b2: *const u8, b3: *const u8, off: isize) -> __m128i {
                let v0 = (b0.offset(off) as *const i32).read_unaligned();
                let v1 = (b1.offset(off) as *const i32).read_unaligned();
                let v2 = (b2.offset(off) as *const i32).read_unaligned();
                let v3 = (b3.offset(off) as *const i32).read_unaligned();
                _mm_setr_epi32(v0, v1, v2, v3)
            }
            let x = load4x4_128(b0, b1, b2, b3, 0);
            let mut mx = x;
            let mut mn = x;
            let mut pos_sum = zero128;
            let mut neg_sum = zero128;
            if pri != 0 {
                let mut p01_p = zero128;
                let mut p01_n = zero128;
                for &off in &off_p[..2] {
                    let p = sel128::<MASKED>(x, load4x4_128(b0, b1, b2, b3, off), mr, off);
                    mx = _mm_max_epu8(mx, p);
                    mn = _mm_min_epu8(mn, p);
                    let (mp, mn_) = constrain_u8_128(p, x, vpri, vpri_adj, vpri_mask, zero128);
                    p01_p = _mm_add_epi8(p01_p, mp);
                    p01_n = _mm_add_epi8(p01_n, mn_);
                }
                let mut p23_p = zero128;
                let mut p23_n = zero128;
                for &off in &off_p[2..] {
                    let p = sel128::<MASKED>(x, load4x4_128(b0, b1, b2, b3, off), mr, off);
                    mx = _mm_max_epu8(mx, p);
                    mn = _mm_min_epu8(mn, p);
                    let (mp, mn_) = constrain_u8_128(p, x, vpri, vpri_adj, vpri_mask, zero128);
                    p23_p = _mm_add_epi8(p23_p, mp);
                    p23_n = _mm_add_epi8(p23_n, mn_);
                }
                if pt[0] == 4 {
                    let p01_p2 = _mm_add_epi8(p01_p, p01_p);
                    let p01_n2 = _mm_add_epi8(p01_n, p01_n);
                    pos_sum = _mm_add_epi8(_mm_add_epi8(p01_p2, p01_p2), _mm_add_epi8(p23_p, p23_p));
                    neg_sum = _mm_add_epi8(_mm_add_epi8(p01_n2, p01_n2), _mm_add_epi8(p23_n, p23_n));
                } else {
                    let ap = _mm_add_epi8(p01_p, p23_p);
                    let an = _mm_add_epi8(p01_n, p23_n);
                    pos_sum = _mm_add_epi8(ap, _mm_add_epi8(ap, ap));
                    neg_sum = _mm_add_epi8(an, _mm_add_epi8(an, an));
                }
            } else {
                for &off in &off_p {
                    let p = sel128::<MASKED>(x, load4x4_128(b0, b1, b2, b3, off), mr, off);
                    mx = _mm_max_epu8(mx, p);
                    mn = _mm_min_epu8(mn, p);
                }
            }
            if sec != 0 {
                let mut s03_p = zero128;
                let mut s03_n = zero128;
                for &off in &off_s[..4] {
                    let s = sel128::<MASKED>(x, load4x4_128(b0, b1, b2, b3, off), mr, off);
                    mx = _mm_max_epu8(mx, s);
                    mn = _mm_min_epu8(mn, s);
                    let (mp, mn_) = constrain_u8_128(s, x, vsec, vsec_adj, vsec_mask, zero128);
                    s03_p = _mm_add_epi8(s03_p, mp);
                    s03_n = _mm_add_epi8(s03_n, mn_);
                }
                let mut s47_p = zero128;
                let mut s47_n = zero128;
                for &off in &off_s[4..] {
                    let s = sel128::<MASKED>(x, load4x4_128(b0, b1, b2, b3, off), mr, off);
                    mx = _mm_max_epu8(mx, s);
                    mn = _mm_min_epu8(mn, s);
                    let (mp, mn_) = constrain_u8_128(s, x, vsec, vsec_adj, vsec_mask, zero128);
                    s47_p = _mm_add_epi8(s47_p, mp);
                    s47_n = _mm_add_epi8(s47_n, mn_);
                }
                pos_sum = _mm_add_epi8(pos_sum, _mm_add_epi8(_mm_add_epi8(s03_p, s03_p), s47_p));
                neg_sum = _mm_add_epi8(neg_sum, _mm_add_epi8(_mm_add_epi8(s03_n, s03_n), s47_n));
            } else {
                for &off in &off_s {
                    let s = sel128::<MASKED>(x, load4x4_128(b0, b1, b2, b3, off), mr, off);
                    mx = _mm_max_epu8(mx, s);
                    mn = _mm_min_epu8(mn, s);
                }
            }
            let sum = _mm256_sub_epi16(_mm256_cvtepu8_epi16(pos_sum), _mm256_cvtepu8_epi16(neg_sum));
            let delta = _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(v8, sum), _mm256_cmpgt_epi16(zero256, sum)));
            let res = _mm256_add_epi16(_mm256_cvtepu8_epi16(x), delta);
            let packed = _mm_packus_epi16(_mm256_castsi256_si128(res), _mm256_extracti128_si256::<1>(res));
            let clamped = _mm_min_epu8(_mm_max_epu8(packed, mn), mx);
            (dp.add(dst_y0 * dstride + dst_x0) as *mut i32).write_unaligned(_mm_cvtsi128_si32(clamped));
            (dp.add((dst_y0 + 1) * dstride + dst_x0) as *mut i32).write_unaligned(_mm_extract_epi32::<1>(clamped));
            (dp.add((dst_y0 + 2) * dstride + dst_x0) as *mut i32).write_unaligned(_mm_extract_epi32::<2>(clamped));
            (dp.add((dst_y0 + 3) * dstride + dst_x0) as *mut i32).write_unaligned(_mm_extract_epi32::<3>(clamped));
        } else {
            // w == 8 && h == 4 (4:2:2 chroma): 1 YMM pass!
            let zero = zero256;
            let vpri256 = _mm256_set1_epi8(pri as i8);
            let vsec256 = _mm256_set1_epi8(sec as i8);
            let vpri_m256 = _mm256_set1_epi8(pri_mask_u8);
            let vsec_m256 = _mm256_set1_epi8(sec_mask_u8);
            #[inline(always)]
            unsafe fn load4x8_2(b0: *const u8, b1: *const u8, b2: *const u8, b3: *const u8, off: isize) -> __m256i {
                let lo = _mm_unpacklo_epi64(_mm_loadl_epi64(b0.offset(off).cast()), _mm_loadl_epi64(b1.offset(off).cast()));
                let hi = _mm_unpacklo_epi64(_mm_loadl_epi64(b2.offset(off).cast()), _mm_loadl_epi64(b3.offset(off).cast()));
                _mm256_set_m128i(hi, lo)
            }
            #[inline(always)]
            unsafe fn c256(p: __m256i, x: __m256i, vt: __m256i, va: __m128i, vm: __m256i, z: __m256i) -> (__m256i, __m256i) {
                let pd = _mm256_subs_epu8(p, x);
                let nd = _mm256_subs_epu8(x, p);
                let ad = _mm256_or_si256(pd, nd);
                let mag = _mm256_min_epu8(ad, _mm256_subs_epu8(vt, _mm256_and_si256(_mm256_srl_epi16(ad, va), vm)));
                let neg = _mm256_cmpeq_epi8(pd, z);
                (_mm256_andnot_si256(neg, mag), _mm256_and_si256(neg, mag))
            }
            let x = load4x8_2(b0, b1, b2, b3, 0);
            let mut mx = x;
            let mut mn = x;
            let mut pos_sum = zero;
            let mut neg_sum = zero;
            if pri != 0 {
                let (mut p01_p, mut p01_n) = (zero, zero);
                for &off in &off_p[..2] {
                    let p = sel256::<MASKED>(x, load4x8_2(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, p);
                    mn = _mm256_min_epu8(mn, p);
                    let (mp, mn_) = c256(p, x, vpri256, vpri_adj, vpri_m256, zero);
                    p01_p = _mm256_add_epi8(p01_p, mp);
                    p01_n = _mm256_add_epi8(p01_n, mn_);
                }
                let (mut p23_p, mut p23_n) = (zero, zero);
                for &off in &off_p[2..] {
                    let p = sel256::<MASKED>(x, load4x8_2(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, p);
                    mn = _mm256_min_epu8(mn, p);
                    let (mp, mn_) = c256(p, x, vpri256, vpri_adj, vpri_m256, zero);
                    p23_p = _mm256_add_epi8(p23_p, mp);
                    p23_n = _mm256_add_epi8(p23_n, mn_);
                }
                if pt[0] == 4 {
                    let p01_p2 = _mm256_add_epi8(p01_p, p01_p);
                    let p01_n2 = _mm256_add_epi8(p01_n, p01_n);
                    pos_sum = _mm256_add_epi8(_mm256_add_epi8(p01_p2, p01_p2), _mm256_add_epi8(p23_p, p23_p));
                    neg_sum = _mm256_add_epi8(_mm256_add_epi8(p01_n2, p01_n2), _mm256_add_epi8(p23_n, p23_n));
                } else {
                    let ap = _mm256_add_epi8(p01_p, p23_p);
                    let an = _mm256_add_epi8(p01_n, p23_n);
                    pos_sum = _mm256_add_epi8(ap, _mm256_add_epi8(ap, ap));
                    neg_sum = _mm256_add_epi8(an, _mm256_add_epi8(an, an));
                }
            } else {
                for &off in &off_p {
                    let p = sel256::<MASKED>(x, load4x8_2(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, p);
                    mn = _mm256_min_epu8(mn, p);
                }
            }
            if sec != 0 {
                let (mut s03_p, mut s03_n) = (zero, zero);
                for &off in &off_s[..4] {
                    let s = sel256::<MASKED>(x, load4x8_2(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, s);
                    mn = _mm256_min_epu8(mn, s);
                    let (mp, mn_) = c256(s, x, vsec256, vsec_adj, vsec_m256, zero);
                    s03_p = _mm256_add_epi8(s03_p, mp);
                    s03_n = _mm256_add_epi8(s03_n, mn_);
                }
                let (mut s47_p, mut s47_n) = (zero, zero);
                for &off in &off_s[4..] {
                    let s = sel256::<MASKED>(x, load4x8_2(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, s);
                    mn = _mm256_min_epu8(mn, s);
                    let (mp, mn_) = c256(s, x, vsec256, vsec_adj, vsec_m256, zero);
                    s47_p = _mm256_add_epi8(s47_p, mp);
                    s47_n = _mm256_add_epi8(s47_n, mn_);
                }
                pos_sum = _mm256_add_epi8(pos_sum, _mm256_add_epi8(_mm256_add_epi8(s03_p, s03_p), s47_p));
                neg_sum = _mm256_add_epi8(neg_sum, _mm256_add_epi8(_mm256_add_epi8(s03_n, s03_n), s47_n));
            } else {
                for &off in &off_s {
                    let s = sel256::<MASKED>(x, load4x8_2(b0, b1, b2, b3, off), mr, off);
                    mx = _mm256_max_epu8(mx, s);
                    mn = _mm256_min_epu8(mn, s);
                }
            }
            let sum_lo = _mm256_sub_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(pos_sum)), _mm256_cvtepu8_epi16(_mm256_castsi256_si128(neg_sum)));
            let d_lo = _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(v8, sum_lo), _mm256_cmpgt_epi16(zero, sum_lo)));
            let r_lo = _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_castsi256_si128(x)), d_lo);
            let p_lo = _mm_packus_epi16(_mm256_castsi256_si128(r_lo), _mm256_extracti128_si256::<1>(r_lo));
            let c_lo = _mm_min_epu8(_mm_max_epu8(p_lo, _mm256_castsi256_si128(mn)), _mm256_castsi256_si128(mx));

            let sum_hi = _mm256_sub_epi16(
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(pos_sum)),
                _mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(neg_sum)),
            );
            let d_hi = _mm256_srai_epi16::<4>(_mm256_add_epi16(_mm256_add_epi16(v8, sum_hi), _mm256_cmpgt_epi16(zero, sum_hi)));
            let r_hi = _mm256_add_epi16(_mm256_cvtepu8_epi16(_mm256_extracti128_si256::<1>(x)), d_hi);
            let p_hi = _mm_packus_epi16(_mm256_castsi256_si128(r_hi), _mm256_extracti128_si256::<1>(r_hi));
            let c_hi = _mm_min_epu8(_mm_max_epu8(p_hi, _mm256_extracti128_si256::<1>(mn)), _mm256_extracti128_si256::<1>(mx));

            _mm_storel_epi64(dp.add(dst_y0 * dstride + dst_x0).cast(), c_lo);
            _mm_storel_epi64(dp.add((dst_y0 + 1) * dstride + dst_x0).cast(), _mm_srli_si128::<8>(c_lo));
            _mm_storel_epi64(dp.add((dst_y0 + 2) * dstride + dst_x0).cast(), c_hi);
            _mm_storel_epi64(dp.add((dst_y0 + 3) * dstride + dst_x0).cast(), _mm_srli_si128::<8>(c_hi));
        }
    }
}

/// True when the CPU has the AVX-512 subsets the 8-bit CDEF kernel uses (F, BW and VBMI) and
/// `IRONAV_NO_AVX512` is not set. Checked once per process.
#[cfg(target_arch = "x86_64")]
pub(crate) fn has_avx512_vbmi() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        std::env::var_os("IRONAV_NO_AVX512").is_none()
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vbmi")
    })
}

/// The filter shared by the AVX-512 kernels: `tap(dy, dx)` gives the 64 pixels at that offset
/// from each output pixel (`tap(0, 0)` is the pixels themselves). Returns the filtered pixels.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn cdef_core_avx512<F: Fn(i32, i32) -> std::arch::x86_64::__m512i>(
    tap: F,
    pri: i32,
    sec: i32,
    pri_adj: i32,
    sec_adj: i32,
    pt: [i32; 2],
    dir: usize,
) -> std::arch::x86_64::__m512i {
    use std::arch::x86_64::*;
    let d0 = DIRS[dir];
    let d1 = DIRS[(dir + 6) & 7];
    let d2 = DIRS[(dir + 2) & 7];
    // The same order as the AVX2 kernel's `off_p` and `off_s`.
    let taps_p = [(-d0[0][0], -d0[0][1]), (d0[0][0], d0[0][1]), (-d0[1][0], -d0[1][1]), (d0[1][0], d0[1][1])];
    let taps_s = [
        (-d1[0][0], -d1[0][1]),
        (-d2[0][0], -d2[0][1]),
        (d1[0][0], d1[0][1]),
        (d2[0][0], d2[0][1]),
        (-d1[1][0], -d1[1][1]),
        (-d2[1][0], -d2[1][1]),
        (d1[1][0], d1[1][1]),
        (d2[1][0], d2[1][1]),
    ];

    let zero = _mm512_setzero_si512();
    let x = tap(0, 0);
    let mut mx = x;
    let mut mn = x;
    // Adds the constrained differences of `taps` to `(pos, neg)` and widens the min and max.
    let mut acc = |taps: &[(i32, i32)], thr: i32, adj: i32, pos: &mut __m512i, neg: &mut __m512i| {
        let vthr = _mm512_set1_epi8(thr as i8);
        let vadj = _mm_cvtsi32_si128(adj);
        let vmask = _mm512_set1_epi8(0xFFu8.checked_shr(adj as u32).unwrap_or(0) as i8);
        for &(dy, dx) in taps {
            let p = tap(dy, dx);
            mx = _mm512_max_epu8(mx, p);
            mn = _mm512_min_epu8(mn, p);
            if thr != 0 {
                let pd = _mm512_subs_epu8(p, x);
                let nd = _mm512_subs_epu8(x, p);
                let ad = _mm512_or_si512(pd, nd);
                let t = _mm512_subs_epu8(vthr, _mm512_and_si512(_mm512_srl_epi16(ad, vadj), vmask));
                let mag = _mm512_min_epu8(ad, t);
                let is_neg = _mm512_cmpeq_epi8_mask(pd, zero);
                *pos = _mm512_mask_add_epi8(*pos, !is_neg, *pos, mag);
                *neg = _mm512_mask_add_epi8(*neg, is_neg, *neg, mag);
            }
        }
    };
    let (mut p01_p, mut p01_n, mut p23_p, mut p23_n) = (zero, zero, zero, zero);
    acc(&taps_p[..2], pri, pri_adj, &mut p01_p, &mut p01_n);
    acc(&taps_p[2..], pri, pri_adj, &mut p23_p, &mut p23_n);
    let (mut s03_p, mut s03_n, mut s47_p, mut s47_n) = (zero, zero, zero, zero);
    acc(&taps_s[..4], sec, sec_adj, &mut s03_p, &mut s03_n);
    acc(&taps_s[4..], sec, sec_adj, &mut s47_p, &mut s47_n);
    let (mut pos, mut neg) = (zero, zero);
    if pri != 0 {
        let a = |v: __m512i| _mm512_add_epi8(v, v);
        if pt[0] == 4 {
            // weights [4, 2]
            pos = _mm512_add_epi8(a(a(p01_p)), a(p23_p));
            neg = _mm512_add_epi8(a(a(p01_n)), a(p23_n));
        } else {
            // weights [3, 3]
            let (sp, sn) = (_mm512_add_epi8(p01_p, p23_p), _mm512_add_epi8(p01_n, p23_n));
            pos = _mm512_add_epi8(sp, a(sp));
            neg = _mm512_add_epi8(sn, a(sn));
        }
    }
    if sec != 0 {
        // weights [2, 1]
        pos = _mm512_add_epi8(pos, _mm512_add_epi8(_mm512_add_epi8(s03_p, s03_p), s47_p));
        neg = _mm512_add_epi8(neg, _mm512_add_epi8(_mm512_add_epi8(s03_n, s03_n), s47_n));
    }

    // x + ((8 + sum - (sum < 0)) >> 4), clamped to [mn, mx], 32 pixels a half.
    let v8 = _mm512_set1_epi16(8);
    let half = |lo: bool| {
        let w = |v: __m512i| _mm512_cvtepu8_epi16(if lo { _mm512_castsi512_si256(v) } else { _mm512_extracti64x4_epi64::<1>(v) });
        let sum = _mm512_sub_epi16(w(pos), w(neg));
        let d = _mm512_srai_epi16::<4>(_mm512_add_epi16(_mm512_add_epi16(v8, sum), _mm512_srai_epi16::<15>(sum)));
        _mm512_cvtusepi16_epi8(_mm512_max_epi16(_mm512_add_epi16(w(x), d), zero))
    };
    let r = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(half(true)), half(false));
    _mm512_min_epu8(_mm512_max_epu8(r, mn), mx)
}

/// The 8-bit CDEF of one interior 8x8 block, with all 64 pixels in one ZMM register.
///
/// The twelve source rows the taps reach (`src_y0 - 2 ..= src_y0 + 9`) are loaded once, 16 bytes
/// from column `x0 - 2`, as nine overlapping four-row registers. Each tap is then one `vpermt2b`
/// from two of them, where the AVX2 kernel gathers every tap from memory again, eight bytes a row.
/// The arithmetic is that kernel's (see the overflow note there), so the output is identical.
///
/// # Safety
/// The CPU must have AVX-512 F, BW and VBMI. `x0 >= 2`, `src_y0 >= 2`, the bytes up to
/// `(src_y0 + 9) * sstride + x0 + 14` must lie in `src`, and the block's eight rows of eight
/// bytes at `(dst_y0, x0)` must lie in `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter8x8_u8_avx512(
    src: &[u8],
    sstride: usize,
    dst: &mut [u8],
    dstride: usize,
    x0: usize,
    src_y0: usize,
    dst_y0: usize,
    pri: i32,
    sec: i32,
    pri_adj: i32,
    sec_adj: i32,
    pt: [i32; 2],
    dir: usize,
) {
    use std::arch::x86_64::*;
    let base = src.as_ptr().add((src_y0 - 2) * sstride + x0 - 2);
    let mut rows = [_mm_setzero_si128(); 12];
    for (k, r) in rows.iter_mut().enumerate() {
        *r = _mm_loadu_si128(base.add(k * sstride).cast());
    }
    // `pairs[k]`: rows k, k + 1; `quads[k]`: rows k ..= k + 3, 16 bytes each.
    let mut pairs = [_mm256_setzero_si256(); 11];
    for (k, p) in pairs.iter_mut().enumerate() {
        *p = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(rows[k]), rows[k + 1]);
    }
    let mut quads = [_mm512_setzero_si512(); 9];
    for (k, q) in quads.iter_mut().enumerate() {
        *q = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(pairs[k]), pairs[k + 2]);
    }
    // Output byte `j` is row `j / 8`, column `j % 8`: byte `(row % 4) * 16 + 2 + col` of the
    // four-row register for rows 0-3 (indices 0-63) or for rows 4-7 (64-127). A tap's column
    // offset adds to every index.
    const IDX: [u8; 64] = {
        let mut t = [0u8; 64];
        let mut j = 0;
        while j < 64 {
            t[j] = (((j >> 3) & 3) * 16 + 2 + (j & 7) + if j >= 32 { 64 } else { 0 }) as u8;
            j += 1;
        }
        t
    };
    let idx0 = _mm512_loadu_si512(IDX.as_ptr().cast());
    let tap = |dy: i32, dx: i32| {
        let i = _mm512_add_epi8(idx0, _mm512_set1_epi8(dx as i8));
        _mm512_permutex2var_epi8(quads[(dy + 2) as usize], i, quads[(dy + 6) as usize])
    };

    let r = cdef_core_avx512(tap, pri, sec, pri_adj, sec_adj, pt, dir);

    let dp = dst.as_mut_ptr().add(dst_y0 * dstride + x0);
    let lanes = [
        _mm512_castsi512_si128(r),
        _mm512_extracti32x4_epi32::<1>(r),
        _mm512_extracti32x4_epi32::<2>(r),
        _mm512_extracti32x4_epi32::<3>(r),
    ];
    for (i, l) in lanes.into_iter().enumerate() {
        _mm_storel_epi64(dp.add(2 * i * dstride).cast(), l);
        _mm_storeh_pd(dp.add((2 * i + 1) * dstride).cast(), _mm_castsi128_pd(l));
    }
}

/// The 8-bit CDEF of the U and V 4x4 blocks at one position (4:2:0 chroma) in one register.
///
/// Each plane's 8x8 window (rows `src_y0 - 2 ..= src_y0 + 5`, columns `x0 - 2 ..= x0 + 5`) fills
/// one ZMM, and each tap is one `vpermt2b` of the two windows, with U in bytes 0-15 and V in bytes
/// 16-31. The AVX2 path filters each 4x4 block on its own and gathers every tap from memory.
///
/// # Safety
/// The CPU must have AVX-512 F, BW and VBMI. `x0 >= 2`, `src_y0 >= 2`, the bytes up to
/// `(src_y0 + 5) * stride + x0 + 6` must lie in each `src`, and four rows of four bytes at
/// `(dst_y0, x0)` must lie in each `dst`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter4x4_uv_u8_avx512(
    src: [&[u8]; 2],
    sstride: [usize; 2],
    dst: [&mut [u8]; 2],
    dstride: [usize; 2],
    x0: usize,
    src_y0: usize,
    dst_y0: usize,
    pri: i32,
    sec: i32,
    pri_adj: i32,
    sec_adj: i32,
    pt: [i32; 2],
    dir: usize,
) {
    use std::arch::x86_64::*;
    let win = |s: &[u8], ss: usize| {
        let b = s.as_ptr().add((src_y0 - 2) * ss + x0 - 2);
        let q = |k: usize| (b.add(k * ss) as *const i64).read_unaligned();
        _mm512_set_epi64(q(7), q(6), q(5), q(4), q(3), q(2), q(1), q(0))
    };
    let (wu, wv) = (win(src[0], sstride[0]), win(src[1], sstride[1]));
    // Output byte `j` is plane `(j / 16) % 2`, row `(j / 4) % 4`, column `j % 4`: byte
    // `(row + 2) * 8 + col + 2` of that plane's window (V's at 64-127). A tap at `(dy, dx)` adds
    // `dy * 8 + dx`, which stays inside the window. Bytes 32-63 repeat 0-31 and are unused.
    const IDX: [u8; 64] = {
        let mut t = [0u8; 64];
        let mut j = 0;
        while j < 64 {
            t[j] = ((((j >> 2) & 3) + 2) * 8 + (j & 3) + 2 + if (j >> 4) & 1 == 1 { 64 } else { 0 }) as u8;
            j += 1;
        }
        t
    };
    let idx0 = _mm512_loadu_si512(IDX.as_ptr().cast());
    let tap = |dy: i32, dx: i32| _mm512_permutex2var_epi8(wu, _mm512_add_epi8(idx0, _mm512_set1_epi8((dy * 8 + dx) as i8)), wv);
    let r = cdef_core_avx512(tap, pri, sec, pri_adj, sec_adj, pt, dir);
    let [du, dv] = dst;
    for (d, ds, l) in [(du, dstride[0], _mm512_castsi512_si128(r)), (dv, dstride[1], _mm512_extracti32x4_epi32::<1>(r))] {
        let dp = d.as_mut_ptr().add(dst_y0 * ds + x0);
        let rows: [i32; 4] = std::mem::transmute(l);
        for (i, v) in rows.into_iter().enumerate() {
            (dp.add(i * ds) as *mut i32).write_unaligned(v);
        }
    }
}

/// CDEF of the U and V 4x4 blocks at mi (`r`, `c`) with the AVX-512 kernel, when both planes are
/// 4:2:0 and the blocks are interior. Returns false, having done nothing, otherwise.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn filter_uv_u8_avx512(
    src: [&[u8]; 2],
    sstride: [usize; 2],
    dst: [&mut [u8]; 2],
    y0_stripe: usize,
    geo: (usize, usize, usize, usize),
    r: usize,
    c: usize,
    str_: (i32, i32, i32, usize),
) -> bool {
    let (sx, sy, mi_rows, mi_cols) = geo;
    if (sx, sy) != (1, 1) {
        return false;
    }
    let (pri, sec, damping, dir) = str_;
    let (x0, y0) = ((c * 4) >> 1, (r * 4) >> 1);
    let (max_x, max_y) = ((mi_cols * 4) >> 1, (mi_rows * 4) >> 1);
    let src_y0 = (y0 - y0_stripe) + 2;
    let dst_y0 = y0 - y0_stripe;
    let fits = |s: &[u8], ss: usize| (src_y0 + 5) * ss + x0 + 6 <= s.len();
    let dfits = |d: &[u8], ds: usize| (dst_y0 + 3) * ds + x0 + 4 <= d.len();
    if !(x0 >= 2 && y0 >= 2 && x0 + 6 <= max_x && y0 + 6 <= max_y) || !(fits(src[0], sstride[0]) && fits(src[1], sstride[1]) && dfits(dst[0], sstride[0]) && dfits(dst[1], sstride[1])) {
        return false;
    }
    let pt = PRI_TAPS[(pri & 1) as usize];
    let (pri_adj, sec_adj) = (constrain_shift(pri, damping), constrain_shift(sec, damping));
    // SAFETY: the caller checked AVX-512 F/BW/VBMI; the windows and the blocks are in bounds
    // (checked above).
    unsafe { filter4x4_uv_u8_avx512(src, sstride, dst, sstride, x0, src_y0, dst_y0, pri, sec, pri_adj, sec_adj, pt, dir) };
    true
}

/// The offsets of the taps along direction `dir`, in the order the NEON kernels take them.
#[cfg(target_arch = "aarch64")]
fn tap_offsets(dir: usize, sstride: usize) -> [isize; 12] {
    let off = |d: usize, k: usize| {
        let [y, x] = DIRS[d & 7][k];
        y as isize * sstride as isize + x as isize
    };
    let (p, a, b) = ([off(dir, 0), off(dir, 1)], [off(dir + 6, 0), off(dir + 6, 1)], [off(dir + 2, 0), off(dir + 2, 1)]);
    [p[0], -p[0], p[1], -p[1], a[0], -a[0], b[0], -b[0], a[1], -a[1], b[1], -b[1]]
}

/// Runs the NEON kernel for a block of `w` by `h` pixels (8x8, 8x4, 4x8 or 4x4).
///
/// # Safety
/// The block at `src` and the two pixels on every side of it must be readable, in `avail` too
/// with `MASKED`, and the block at `dst` writable.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter_u8_neon<const MASKED: bool>(
    src: *const u8,
    sstride: usize,
    avail: *const u8,
    dst: *mut u8,
    dstride: usize,
    (w, h): (usize, usize),
    pri: (i32, i32),
    sec: (i32, i32),
    pt: [i32; 2],
    dir: usize,
) {
    let offs = tap_offsets(dir, sstride);
    if w == 8 {
        super::neon::cdef_block::<8, MASKED>(src, sstride, avail, dst, dstride, h, pri, sec, pt, &offs);
    } else {
        super::neon::cdef_block::<4, MASKED>(src, sstride, avail, dst, dstride, h, pri, sec, pt, &offs);
    }
}

/// As `filter_u8_neon`, for more than 8 bits, for a block of `w` by `h` pixels (8x8, 8x4, 4x8 or 4x4).
///
/// # Safety
/// The block at `src` and the two pixels on every side of it must be readable, in `avail` too
/// with `MASKED`, and the block at `dst` writable.
#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn filter_neon<const MASKED: bool>(
    src: *const u16,
    sstride: usize,
    avail: *const u16,
    dst: *mut u16,
    dstride: usize,
    (w, h): (usize, usize),
    pri: (i32, i32),
    sec: (i32, i32),
    pt: [i32; 2],
    dir: usize,
) {
    let offs = tap_offsets(dir, sstride);
    if w == 8 {
        super::neon::cdef_block_u16::<8, MASKED>(src, sstride, avail, dst, dstride, h, pri, sec, pt, &offs);
    } else {
        super::neon::cdef_block_u16::<4, MASKED>(src, sstride, avail, dst, dstride, h, pri, sec, pt, &offs);
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_u8(
    src: &[u8],
    sstride: usize,
    dst: &mut [u8],
    dstride: usize,
    y0_stripe: usize,
    geo: (usize, usize, usize, usize),
    r: usize,
    c: usize,
    str_: (i32, i32, i32, usize),
    simd: bool,
    has_avx512: bool,
) {
    let (sx, sy, mi_rows, mi_cols) = geo;
    let (pri, sec, damping, dir) = str_;
    let (x0, y0) = ((c * 4) >> sx, (r * 4) >> sy);
    let (w, h) = (8 >> sx, 8 >> sy);
    let pt = PRI_TAPS[(pri & 1) as usize];
    let (pri_adj, sec_adj) = (constrain_shift(pri, damping), constrain_shift(sec, damping));
    let src_y0 = (y0 - y0_stripe) + 2;
    let dst_y0 = y0 - y0_stripe;
    let max_x = (mi_cols * 4) >> sx;
    let max_y = (mi_rows * 4) >> sy;
    #[cfg(target_arch = "x86_64")]
    if has_avx512 && w == 8 && h == 8 && x0 >= 2 && y0 >= 2 && x0 + 10 <= max_x && y0 + 10 <= max_y && (src_y0 + 9) * sstride + x0 + 14 <= src.len() {
        // SAFETY: AVX-512 F/BW/VBMI checked by the caller; the rows and columns the kernel reads
        // are inside `src` (checked above), and the block lies in `dst` as for the AVX2 kernel.
        unsafe { filter8x8_u8_avx512(src, sstride, dst, dstride, x0, src_y0, dst_y0, pri, sec, pri_adj, sec_adj, pt, dir) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd && ((w == 8 && (h == 8 || h == 4)) || (w == 4 && h == 4)) && x0 >= 2 && y0 >= 2 && x0 + w + 2 <= max_x && y0 + h + 2 <= max_y {
        // SAFETY: AVX2 checked once; all offsets in [-2..=2] lie inside `src`.
        unsafe { filter_interior_u8_avx2::<false>(src, sstride, dst, dstride, x0, src_y0, dst_y0, x0, std::ptr::null(), w, h, pri, sec, pri_adj, sec_adj, pt, dir) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if simd && x0 >= 2 && y0 >= 2 && x0 + w + 2 <= max_x && y0 + h + 2 <= max_y {
        assert!((src_y0 + h + 1) * sstride + x0 + w + 2 <= src.len() && (dst_y0 + h - 1) * dstride + x0 + w <= dst.len(), "CDEF block outside its picture");
        // SAFETY: the block and the two pixels around it are in bounds (checked above).
        unsafe {
            let d = dst.as_mut_ptr().add(dst_y0 * dstride + x0);
            filter_u8_neon::<false>(src.as_ptr().add(src_y0 * sstride + x0), sstride, std::ptr::null(), d, dstride, (w, h), (pri, pri_adj), (sec, sec_adj), pt, dir);
        }
        return;
    }
    let (mr, mc) = (mi_rows as isize, mi_cols as isize);
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    if simd && ((w == 8 && (h == 8 || h == 4)) || (w == 4 && h == 4)) {
        // A block at the picture's edge: the same kernel over a copy of its window, with a mask
        // of the pixels inside the picture.
        const WS: usize = 16;
        let mut win = [0u8; 12 * WS];
        let mut avail = [0u8; 12 * WS];
        for i in 0..h + 4 {
            let yy = (y0 + i) as isize - 2;
            let cr = (yy << sy) >> 2;
            if cr < 0 || cr >= mr {
                continue;
            }
            let srow = &src[(src_y0 + i - 2) * sstride..];
            for j in 0..w + 4 {
                let xx = (x0 + j) as isize - 2;
                let cc = (xx << sx) >> 2;
                if cc >= 0 && cc < mc {
                    win[i * WS + j] = srow[xx as usize];
                    avail[i * WS + j] = 0xFF;
                }
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            assert!((dst_y0 + h - 1) * dstride + x0 + w <= dst.len(), "CDEF block outside its picture");
            // SAFETY: the kernel reads rows `0..h + 4` and columns `0..w + 4` of the 12-row
            // windows, and the block lies in `dst` (asserted above).
            unsafe {
                let (s, a) = (win.as_ptr().add(2 * WS + 2), avail.as_ptr().add(2 * WS + 2));
                let d = dst.as_mut_ptr().add(dst_y0 * dstride + x0);
                filter_u8_neon::<true>(s, WS, a, d, dstride, (w, h), (pri, pri_adj), (sec, sec_adj), pt, dir);
            }
        }
        #[cfg(target_arch = "x86_64")]
        // SAFETY: AVX2 checked once; the kernel reads rows `0..h + 4` and columns `0..w + 4` of
        // the 12-row windows, and writes the block's `w` by `h` pixels of `dst`.
        unsafe { filter_interior_u8_avx2::<true>(&win, WS, dst, dstride, 2, 2, dst_y0, x0, avail.as_ptr(), w, h, pri, sec, pri_adj, sec_adj, pt, dir) };
        return;
    }
    let _ = (simd, has_avx512);

    let mut win = [[0i32; 12]; 12];
    let mut ok = [[false; 12]; 12];
    for (i, (wr, okr)) in win.iter_mut().zip(ok.iter_mut()).enumerate().take(h + 4) {
        let yy = (y0 + i) as isize - 2;
        for (j, (wv, okv)) in wr.iter_mut().zip(okr.iter_mut()).enumerate().take(w + 4) {
            let xx = (x0 + j) as isize - 2;
            let (cr, cc) = ((yy << sy) >> 2, (xx << sx) >> 2);
            if cr >= 0 && cr < mr && cc >= 0 && cc < mc {
                *okv = true;
                *wv = src[(src_y0 + i - 2) * sstride + xx as usize] as i32;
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
            dst[(dst_y0 + i) * dstride + x0 + j] = v.clamp(mn, mx) as u8;
        }
    }
}

/// Runs native 8-bit CDEF over one 64-luma-row stripe `r0..r1` (even MI rows), reading from L2-hot
/// `cdef_in[p]` (where row `2` corresponds to frame row `y0s[p]`) and writing directly into
/// `dst[p]` (whose row `0` corresponds to frame row `y0s[p]`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn cdef_stripe_u8(
    f: &FrameDec,
    cdef_in: &[&[u8]; 3],
    dst: &mut [&mut [u8]; 3],
    strides: [usize; 3],
    y0s: [usize; 3],
    r0: usize,
    r1: usize,
) {
    let h = &f.h;
    let (mi_rows, mi_cols) = (h.mi_rows, h.mi_cols);
    let ss = f.ss;
    let num_planes = f.num_planes;
    let damping = h.cdef_damping as i32;
    let geo_y = (0, 0, mi_rows, mi_cols);
    let geo_c = (ss[0], ss[1], mi_rows, mi_cols);
    let skip = |r: usize, c: usize| f.mi_at(r, c).skip();
    let has_avx2 = f.has_avx2;
    // The vector kernels: AVX2 where the processor has it, NEON on every AArch64 one.
    let simd = has_avx2 || cfg!(target_arch = "aarch64");
    #[cfg(target_arch = "x86_64")]
    let has_avx512 = has_avx2 && has_avx512_vbmi();
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx512 = false;
    let r_end = r1.min(mi_rows);
    let mut b_r = r0;
    while b_r < r_end {
        let blk_r_end = ((b_r & !15) + 16).min(r_end);
        let cr = b_r >> 4;
        for c64 in (0..mi_cols).step_by(16) {
            let idx = f.cdef_idx[cr * f.cdef_stride + (c64 >> 4)];
            if idx < 0 {
                continue;
            }
            let idx = idx as usize;
            let pri = h.cdef_y_pri[idx] as i32;
            let sec = h.cdef_y_sec[idx] as i32;
            let uv_pri = if num_planes > 1 { h.cdef_uv_pri[idx] as i32 } else { 0 };
            let uv_sec = if num_planes > 1 { h.cdef_uv_sec[idx] as i32 } else { 0 };
            if pri == 0 && sec == 0 && uv_pri == 0 && uv_sec == 0 {
                continue;
            }
            let need_dir = pri != 0 || uv_pri != 0;
            let do_y = pri != 0 || sec != 0;
            let do_uv = num_planes > 1 && (uv_pri != 0 || uv_sec != 0);
            let c_end = (c64 + 16).min(mi_cols);
            for r in (b_r..blk_r_end).step_by(2) {
                let src_y_luma = (r * 4 - y0s[0]) + 2;
                for c in (c64..c_end).step_by(2) {
                    if skip(r, c) && skip(r + 1, c) && skip(r, c + 1) && skip(r + 1, c + 1) {
                        continue;
                    }
                    let (ydir, var) = if need_dir {
                        #[cfg(target_arch = "x86_64")]
                        if has_avx2 {
                            // The kernel reads the 8x8 block unchecked: check it here.
                            assert!((src_y_luma + 7) * strides[0] + c * 4 + 8 <= cdef_in[0].len(), "CDEF direction block outside luma input");
                            // SAFETY: AVX2 checked once; the block is in bounds (asserted above).
                            unsafe { direction_u8_avx2(cdef_in[0], strides[0], c * 4, src_y_luma) }
                        } else {
                            direction_u8(cdef_in[0], strides[0], c * 4, src_y_luma)
                        }
                        #[cfg(target_arch = "aarch64")]
                        let found = direction_u8_neon(cdef_in[0], strides[0], c * 4, src_y_luma);
                        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                        let found = direction_u8(cdef_in[0], strides[0], c * 4, src_y_luma);
                        #[cfg(not(target_arch = "x86_64"))]
                        found
                    } else {
                        (0, 0)
                    };
                    if do_y {
                        let dir = if pri == 0 { 0 } else { ydir };
                        let vs = if var >> 6 != 0 { floor_log2((var >> 6) as u32).min(12) } else { 0 };
                        let pri_adj = if var != 0 { (pri * (4 + vs) + 8) >> 4 } else { 0 };
                        if pri_adj != 0 || sec != 0 {
                            filter_u8(cdef_in[0], strides[0], dst[0], strides[0], y0s[0], geo_y, r, c, (pri_adj, sec, damping, dir), simd, has_avx512);
                        }
                    }
                    if do_uv {
                        let dir = if uv_pri == 0 { 0 } else { UV_DIR[ss[0]][ss[1]][ydir] };
                        let str_uv = (uv_pri, uv_sec, damping - 1, dir);
                        #[cfg(target_arch = "x86_64")]
                        if has_avx512 && strides[1] == strides[2] && y0s[1] == y0s[2] {
                            let [_, d1, d2] = &mut *dst;
                            if filter_uv_u8_avx512([cdef_in[1], cdef_in[2]], [strides[1], strides[2]], [&mut **d1, &mut **d2], y0s[1], geo_c, r, c, str_uv) {
                                continue;
                            }
                        }
                        for pl in 1..3 {
                            filter_u8(cdef_in[pl], strides[pl], dst[pl], strides[pl], y0s[pl], geo_c, r, c, str_uv, simd, has_avx512);
                        }
                    }
                }
            }
        }
        b_r = blk_r_end;
    }
}

#[cfg(all(test, any(target_arch = "x86_64", target_arch = "aarch64")))]
mod simd_tests {
    use super::*;

    #[cfg(target_arch = "x86_64")]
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
                        if std::arch::is_x86_feature_detected!("avx2") {
                            let mut avx_data = vec![0u16; stride * 32];
                            let mut band_avx = Band { data: &mut avx_data, stride, row0: 0 };
                            unsafe { filter_interior_avx2(&src, &mut band_avx, x0, y0, w, h, pri, sec, pri_adj, sec_adj, pt, dir) };
                            assert_eq!(avx_data, b_data, "avx2 bd={bd} sx={sx} dir={dir} pri={pri} sec={sec}");
                            if bd == 8 {
                                let src8: Vec<u8> = src.data.iter().map(|&v| v as u8).collect();
                                let mut dst8 = vec![0u8; stride * 32];
                                unsafe { filter_interior_u8_avx2::<false>(&src8, stride, &mut dst8, stride, x0, y0, y0, x0, std::ptr::null(), w, h, pri, sec, pri_adj, sec_adj, pt, dir) };
                                let want8: Vec<u8> = b_data.iter().map(|&v| v as u8).collect();
                                assert_eq!(dst8, want8, "u8 avx2 sx={sx} dir={dir} pri={pri} sec={sec}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn cdef_direction_neon_matches_scalar() {
        let mut state = 0x2468_ACE1u32;
        let stride = 32usize;
        for round in 0..600 {
            let src: Vec<u8> = (0..stride * 16)
                .map(|i| {
                    state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    // Noise, near-black and near-white extremes, and slopes with a clear direction.
                    match round % 3 {
                        0 => (state >> 16) as u8,
                        1 => ((state >> 16) & 1) as u8 * 255,
                        _ => ((i % stride) * (round % 13) + (i / stride) * (round % 17) + (state >> 30) as usize) as u8,
                    }
                })
                .collect();
            assert_eq!(direction_u8_neon(&src, stride, 8, 4), direction_u8(&src, stride, 8, 4), "round={round}");
            for bd in [10, 12] {
                let wide = Plane { data: src.iter().enumerate().map(|(i, &v)| ((v as u16) << (bd - 8)) | (i % 4) as u16).collect(), stride };
                assert_eq!(direction_neon(&wide, bd, 1, 2), direction(&wide, bd, 1, 2), "round={round} bd={bd}");
            }
        }
    }

    /// Blocks at every edge of a small picture and inside it, in 10 and 12 bits.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn cdef_u16_blocks_match_scalar() {
        let mut state = 0x0DD0_F00Du32;
        let mut next = |m: u32| -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % m
        };
        let (mi_rows, mi_cols) = (6usize, 8usize);
        for (sx, sy) in [(0usize, 0usize), (1, 1), (0, 1), (1, 0)] {
            let (pw, ph) = ((mi_cols * 4) >> sx, (mi_rows * 4) >> sy);
            for round in 0..80 {
                let bd = [10, 12][round / 2 % 2];
                let smooth = round % 2 == 0;
                let data = (0..pw * ph).map(|i| if smooth { (400 + (i % 7) as u32 * 4 + next(24)) as u16 } else { next(1 << bd) as u16 }).collect();
                let src = Plane { data, stride: pw };
                let (pri, sec) = ((next(16) as i32) << (bd - 8), [0, 1, 2, 4][next(4) as usize] << (bd - 8));
                let str_ = (pri, sec, 3 + next(4) as i32 + bd as i32 - 8, next(8) as usize);
                let (mut a, mut b) = (vec![0u16; pw * ph], vec![0u16; pw * ph]);
                for (out, simd) in [(&mut a, true), (&mut b, false)] {
                    let mut band = Band { data: out, stride: pw, row0: 0 };
                    for r in (0..mi_rows).step_by(2) {
                        for c in (0..mi_cols).step_by(2) {
                            filter(&src, &mut band, (sx, sy, mi_rows, mi_cols, bd), r, c, str_, (simd, false));
                        }
                    }
                }
                assert_eq!(a, b, "sx={sx} sy={sy} round={round} bd={bd} strengths={str_:?}");
            }
        }
    }

    /// Blocks at every edge of a small picture, and inside it: the vector path against the scalar one.
    #[test]
    fn cdef_u8_edge_blocks_match_scalar() {
        #[cfg(target_arch = "x86_64")]
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut state = 0x0BAD_F00Du32;
        let mut next = |m: u32| -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % m
        };
        let (mi_rows, mi_cols) = (6usize, 8usize);
        for (sx, sy) in [(0usize, 0usize), (1, 1), (0, 1), (1, 0)] {
            let (pw, ph) = ((mi_cols * 4) >> sx, (mi_rows * 4) >> sy);
            // Two rows above the picture, as `cdef_in` has.
            let sstride = pw + 8;
            for round in 0..40 {
                let smooth = round % 2 == 0;
                let src: Vec<u8> = (0..sstride * (ph + 4)).map(|i| if smooth { (100 + (i % 7) as u32 + next(6)) as u8 } else { next(256) as u8 }).collect();
                let (pri, sec, damping, dir) = (next(16) as i32, [0, 1, 2, 4][next(4) as usize], 3 + next(4) as i32, next(8) as usize);
                let mut a = vec![0u8; pw * ph];
                let mut b = vec![0u8; pw * ph];
                for r in (0..mi_rows).step_by(2) {
                    for c in (0..mi_cols).step_by(2) {
                        let geo = (sx, sy, mi_rows, mi_cols);
                        filter_u8(&src, sstride, &mut a, pw, 0, geo, r, c, (pri, sec, damping, dir), true, false);
                        filter_u8(&src, sstride, &mut b, pw, 0, geo, r, c, (pri, sec, damping, dir), false, false);
                    }
                }
                assert_eq!(a, b, "sx={sx} sy={sy} round={round} pri={pri} sec={sec} damping={damping} dir={dir}");
            }
        }
    }

    /// Interior 8x8 blocks: the AVX-512 kernel against the AVX2 kernel and the scalar filter.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cdef_u8_avx512_matches_avx2_and_scalar() {
        if !(std::arch::is_x86_feature_detected!("avx2") && has_avx512_vbmi()) {
            return;
        }
        let mut state = 0x5EED_CDEFu32;
        let mut next = |m: u32| -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % m
        };
        let (mi_rows, mi_cols) = (12usize, 16usize);
        let (pw, ph) = (mi_cols * 4, mi_rows * 4);
        // Two rows above the picture, as `cdef_in` has, and no spare bytes at the end, so the
        // last rows' blocks take the fallback when the kernel's 16-byte row loads would overrun.
        let sstride = pw;
        for round in 0..400 {
            let smooth = round % 3 != 0;
            let src: Vec<u8> = (0..sstride * (ph + 4)).map(|i| if smooth { (90 + (i % 11) as u32 + next(9 + round % 40)) as u8 } else { next(256) as u8 }).collect();
            let pri = [0, 1, 2, 3, 5, 8, 15, next(16) as i32][next(8) as usize];
            let (sec, damping, dir) = ([0, 1, 2, 4][next(4) as usize], 3 + next(4) as i32, next(8) as usize);
            if pri == 0 && sec == 0 {
                continue;
            }
            let geo = (0, 0, mi_rows, mi_cols);
            let mut out = [vec![0u8; pw * ph], vec![0u8; pw * ph], vec![0u8; pw * ph]];
            for (o, (a2, a5)) in out.iter_mut().zip([(true, true), (true, false), (false, false)]) {
                for r in (0..mi_rows).step_by(2) {
                    for c in (0..mi_cols).step_by(2) {
                        filter_u8(&src, sstride, o, pw, 0, geo, r, c, (pri, sec, damping, dir), a2, a5);
                    }
                }
            }
            let ctx = format!("round={round} pri={pri} sec={sec} damping={damping} dir={dir}");
            assert_eq!(out[0], out[1], "AVX-512 vs AVX2, {ctx}");
            assert_eq!(out[1], out[2], "AVX2 vs scalar, {ctx}");
        }
    }

    /// 4:2:0 chroma: the joint U/V AVX-512 kernel against the AVX2 and scalar filters per plane.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cdef_uv_avx512_matches_avx2_and_scalar() {
        if !(std::arch::is_x86_feature_detected!("avx2") && has_avx512_vbmi()) {
            return;
        }
        let mut state = 0x0C0F_FEE5u32;
        let mut next = |m: u32| -> u32 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) % m
        };
        let (mi_rows, mi_cols) = (12usize, 16usize);
        let (pw, ph) = ((mi_cols * 4) >> 1, (mi_rows * 4) >> 1);
        let sstride = pw;
        let geo = (1, 1, mi_rows, mi_cols);
        let mut joint = 0;
        for round in 0..400 {
            let smooth = round % 3 != 0;
            let mut plane = || -> Vec<u8> { (0..sstride * (ph + 4)).map(|i| if smooth { (90 + (i % 11) as u32 + next(9 + round % 40)) as u8 } else { next(256) as u8 }).collect() };
            let (u, v) = (plane(), plane());
            let pri = [0, 1, 2, 3, 5, 8, 15, next(16) as i32][next(8) as usize];
            let (sec, damping, dir) = ([0, 1, 2, 4][next(4) as usize], 2 + next(4) as i32, next(8) as usize);
            if pri == 0 && sec == 0 {
                continue;
            }
            let str_ = (pri, sec, damping, dir);
            let mut out = [[vec![0u8; pw * ph], vec![0u8; pw * ph]], [vec![0u8; pw * ph], vec![0u8; pw * ph]], [vec![0u8; pw * ph], vec![0u8; pw * ph]]];
            for r in (0..mi_rows).step_by(2) {
                for c in (0..mi_cols).step_by(2) {
                    let [ou, ov] = &mut out[0];
                    if filter_uv_u8_avx512([&u, &v], [sstride, sstride], [ou, ov], 0, geo, r, c, str_) {
                        joint += 1;
                    } else {
                        filter_u8(&u, sstride, ou, pw, 0, geo, r, c, str_, true, false);
                        filter_u8(&v, sstride, ov, pw, 0, geo, r, c, str_, true, false);
                    }
                    for (k, a2) in [(1, true), (2, false)] {
                        let [ou, ov] = &mut out[k];
                        filter_u8(&u, sstride, ou, pw, 0, geo, r, c, str_, a2, false);
                        filter_u8(&v, sstride, ov, pw, 0, geo, r, c, str_, a2, false);
                    }
                }
            }
            let ctx = format!("round={round} pri={pri} sec={sec} damping={damping} dir={dir}");
            assert_eq!(out[0], out[1], "AVX-512 vs AVX2, {ctx}");
            assert_eq!(out[1], out[2], "AVX2 vs scalar, {ctx}");
        }
        assert!(joint > 0, "no block took the joint kernel");
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn cdef_direction_avx2_matches_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut state = 0x2468_ACE1u32;
        let mut next = |mask: u32| -> u16 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 16) & mask) as u16
        };
        for &bd in &[8u32, 10, 12] {
            let mask = (1u32 << bd) - 1;
            let stride = 32usize;
            for _ in 0..200 {
                let src = Plane { data: (0..stride * 16).map(|_| next(mask)).collect(), stride };
                let a = unsafe { direction_avx2(&src, bd, 1, 2) };
                let b = direction(&src, bd, 1, 2);
                assert_eq!(a, b, "bd={bd}");
                if bd == 8 {
                    let src8: Vec<u8> = src.data.iter().map(|&v| v as u8).collect();
                    assert_eq!(unsafe { direction_u8_avx2(&src8, stride, 8, 4) }, b, "u8 dir avx2");
                    assert_eq!(direction_u8(&src8, stride, 8, 4), b, "u8 dir scalar");
                }
            }
        }
    }
}
