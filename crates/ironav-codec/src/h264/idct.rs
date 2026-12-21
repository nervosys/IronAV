//! Inverse transforms (ITU-T H.264 8.5). Coefficients are in raster order (row * N + column).

#[inline]
fn clip(v: i32, maxv: i32) -> u16 {
    v.clamp(0, maxv) as u16
}

fn idct4_add_u8_scalar(c: &[i32; 16], dst: &mut [u8], stride: usize) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let d = &c[i * 4..i * 4 + 4];
        let e0 = d[0].wrapping_add(d[2]);
        let e1 = d[0].wrapping_sub(d[2]);
        let e2 = (d[1] >> 1).wrapping_sub(d[3]);
        let e3 = d[1].wrapping_add(d[3] >> 1);
        t[i * 4] = e0.wrapping_add(e3);
        t[i * 4 + 1] = e1.wrapping_add(e2);
        t[i * 4 + 2] = e1.wrapping_sub(e2);
        t[i * 4 + 3] = e0.wrapping_sub(e3);
    }
    for j in 0..4 {
        let g0 = t[j].wrapping_add(t[8 + j]);
        let g1 = t[j].wrapping_sub(t[8 + j]);
        let g2 = (t[4 + j] >> 1).wrapping_sub(t[12 + j]);
        let g3 = t[4 + j].wrapping_add(t[12 + j] >> 1);
        let h = [g0.wrapping_add(g3), g1.wrapping_add(g2), g1.wrapping_sub(g2), g0.wrapping_sub(g3)];
        for (i, v) in h.iter().enumerate() {
            let p = &mut dst[i * stride + j];
            *p = (*p as i32 + (v.wrapping_add(32) >> 6)).clamp(0, 255) as u8;
        }
    }
}

fn idct4_add_scalar(c: &[i32; 16], dst: &mut [u16], stride: usize, maxv: i32) {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let d = &c[i * 4..i * 4 + 4];
        let e0 = d[0].wrapping_add(d[2]);
        let e1 = d[0].wrapping_sub(d[2]);
        let e2 = (d[1] >> 1).wrapping_sub(d[3]);
        let e3 = d[1].wrapping_add(d[3] >> 1);
        t[i * 4] = e0.wrapping_add(e3);
        t[i * 4 + 1] = e1.wrapping_add(e2);
        t[i * 4 + 2] = e1.wrapping_sub(e2);
        t[i * 4 + 3] = e0.wrapping_sub(e3);
    }
    for j in 0..4 {
        let g0 = t[j].wrapping_add(t[8 + j]);
        let g1 = t[j].wrapping_sub(t[8 + j]);
        let g2 = (t[4 + j] >> 1).wrapping_sub(t[12 + j]);
        let g3 = t[4 + j].wrapping_add(t[12 + j] >> 1);
        let h = [g0.wrapping_add(g3), g1.wrapping_add(g2), g1.wrapping_sub(g2), g0.wrapping_sub(g3)];
        for (i, v) in h.iter().enumerate() {
            let p = &mut dst[i * stride + j];
            *p = clip(*p as i32 + (v.wrapping_add(32) >> 6), maxv);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_4x4_i32(r: [__m128i; 4]) -> [__m128i; 4] {
        let t0 = _mm_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm_unpackhi_epi32(r[2], r[3]);
        [
            _mm_unpacklo_epi64(t0, t2),
            _mm_unpackhi_epi64(t0, t2),
            _mm_unpacklo_epi64(t1, t3),
            _mm_unpackhi_epi64(t1, t3),
        ]
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn idct4_add(c: &[i32; 16], dst: &mut [u16], stride: usize, maxv: i32) {
        let cp = c.as_ptr();
        let r = [
            _mm_loadu_si128(cp.cast()),
            _mm_loadu_si128(cp.add(4).cast()),
            _mm_loadu_si128(cp.add(8).cast()),
            _mm_loadu_si128(cp.add(12).cast()),
        ];
        // Transpose so d[k] holds column k across all 4 rows.
        let d = unsafe { transpose_4x4_i32(r) };
        let e0 = _mm_add_epi32(d[0], d[2]);
        let e1 = _mm_sub_epi32(d[0], d[2]);
        let e2 = _mm_sub_epi32(_mm_srai_epi32::<1>(d[1]), d[3]);
        let e3 = _mm_add_epi32(d[1], _mm_srai_epi32::<1>(d[3]));
        let t = [
            _mm_add_epi32(e0, e3),
            _mm_add_epi32(e1, e2),
            _mm_sub_epi32(e1, e2),
            _mm_sub_epi32(e0, e3),
        ];
        // Transpose back: tr[k] holds all 4 columns of row k.
        let tr = unsafe { transpose_4x4_i32(t) };
        let g0 = _mm_add_epi32(tr[0], tr[2]);
        let g1 = _mm_sub_epi32(tr[0], tr[2]);
        let g2 = _mm_sub_epi32(_mm_srai_epi32::<1>(tr[1]), tr[3]);
        let g3 = _mm_add_epi32(tr[1], _mm_srai_epi32::<1>(tr[3]));
        let h = [
            _mm_add_epi32(g0, g3),
            _mm_add_epi32(g1, g2),
            _mm_sub_epi32(g1, g2),
            _mm_sub_epi32(g0, g3),
        ];
        let v32 = _mm_set1_epi32(32);
        let zero = _mm_setzero_si128();
        let vmax = _mm_set1_epi32(maxv);
        let dp = dst.as_mut_ptr();
        for (i, &hv) in h.iter().enumerate() {
            // SAFETY: caller guarantees `dst.len() >= 3 * stride + 4`.
            let row_ptr = unsafe { dp.add(i * stride) };
            let cur16 = unsafe { _mm_loadl_epi64(row_ptr.cast()) };
            let cur32 = _mm_cvtepu16_epi32(cur16);
            let res = _mm_srai_epi32::<6>(_mm_add_epi32(hv, v32));
            let sum = _mm_min_epi32(_mm_max_epi32(_mm_add_epi32(cur32, res), zero), vmax);
            let out16 = _mm_packus_epi32(sum, sum);
            unsafe { _mm_storel_epi64(row_ptr.cast(), out16) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn idct4_add_u8(c: &[i32; 16], dst: &mut [u8], stride: usize) {
        let cp = c.as_ptr();
        let r = [
            _mm_loadu_si128(cp.cast()),
            _mm_loadu_si128(cp.add(4).cast()),
            _mm_loadu_si128(cp.add(8).cast()),
            _mm_loadu_si128(cp.add(12).cast()),
        ];
        let d = unsafe { transpose_4x4_i32(r) };
        let e0 = _mm_add_epi32(d[0], d[2]);
        let e1 = _mm_sub_epi32(d[0], d[2]);
        let e2 = _mm_sub_epi32(_mm_srai_epi32::<1>(d[1]), d[3]);
        let e3 = _mm_add_epi32(d[1], _mm_srai_epi32::<1>(d[3]));
        let t = [
            _mm_add_epi32(e0, e3),
            _mm_add_epi32(e1, e2),
            _mm_sub_epi32(e1, e2),
            _mm_sub_epi32(e0, e3),
        ];
        let tr = unsafe { transpose_4x4_i32(t) };
        let g0 = _mm_add_epi32(tr[0], tr[2]);
        let g1 = _mm_sub_epi32(tr[0], tr[2]);
        let g2 = _mm_sub_epi32(_mm_srai_epi32::<1>(tr[1]), tr[3]);
        let g3 = _mm_add_epi32(tr[1], _mm_srai_epi32::<1>(tr[3]));
        let h = [
            _mm_add_epi32(g0, g3),
            _mm_add_epi32(g1, g2),
            _mm_sub_epi32(g1, g2),
            _mm_sub_epi32(g0, g3),
        ];
        let v32 = _mm_set1_epi32(32);
        let dp = dst.as_mut_ptr();
        for (i, &hv) in h.iter().enumerate() {
            // SAFETY: caller guarantees `dst.len() >= 3 * stride + 4`.
            let row_ptr = unsafe { dp.add(i * stride) };
            let cur8 = _mm_cvtsi32_si128(unsafe { row_ptr.cast::<i32>().read_unaligned() });
            let cur32 = _mm_cvtepu8_epi32(cur8);
            let res = _mm_srai_epi32::<6>(_mm_add_epi32(hv, v32));
            let sum = _mm_add_epi32(cur32, res);
            let out16 = _mm_packs_epi32(sum, sum);
            let out8 = _mm_packus_epi16(out16, out16);
            unsafe { row_ptr.cast::<i32>().write_unaligned(_mm_cvtsi128_si32(out8)) };
        }
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_8x8_i32(r: [__m256i; 8]) -> [__m256i; 8] {
        let t0 = _mm256_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm256_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm256_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm256_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm256_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm256_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm256_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm256_unpackhi_epi32(r[6], r[7]);

        let s0 = _mm256_unpacklo_epi64(t0, t2);
        let s1 = _mm256_unpackhi_epi64(t0, t2);
        let s2 = _mm256_unpacklo_epi64(t1, t3);
        let s3 = _mm256_unpackhi_epi64(t1, t3);
        let s4 = _mm256_unpacklo_epi64(t4, t6);
        let s5 = _mm256_unpackhi_epi64(t4, t6);
        let s6 = _mm256_unpacklo_epi64(t5, t7);
        let s7 = _mm256_unpackhi_epi64(t5, t7);

        [
            _mm256_permute2x128_si256::<0x20>(s0, s4),
            _mm256_permute2x128_si256::<0x20>(s1, s5),
            _mm256_permute2x128_si256::<0x20>(s2, s6),
            _mm256_permute2x128_si256::<0x20>(s3, s7),
            _mm256_permute2x128_si256::<0x31>(s0, s4),
            _mm256_permute2x128_si256::<0x31>(s1, s5),
            _mm256_permute2x128_si256::<0x31>(s2, s6),
            _mm256_permute2x128_si256::<0x31>(s3, s7),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transform8_vec(d: [__m256i; 8]) -> [__m256i; 8] {
        let a0 = _mm256_add_epi32(d[0], d[4]);
        let a4 = _mm256_sub_epi32(d[0], d[4]);
        let a2 = _mm256_sub_epi32(_mm256_srai_epi32::<1>(d[2]), d[6]);
        let a6 = _mm256_add_epi32(d[2], _mm256_srai_epi32::<1>(d[6]));
        let b0 = _mm256_add_epi32(a0, a6);
        let b2 = _mm256_add_epi32(a4, a2);
        let b4 = _mm256_sub_epi32(a4, a2);
        let b6 = _mm256_sub_epi32(a0, a6);

        let a1 = _mm256_sub_epi32(_mm256_sub_epi32(_mm256_sub_epi32(d[5], d[3]), d[7]), _mm256_srai_epi32::<1>(d[7]));
        let a3 = _mm256_sub_epi32(_mm256_sub_epi32(_mm256_add_epi32(d[1], d[7]), d[3]), _mm256_srai_epi32::<1>(d[3]));
        let a5 = _mm256_add_epi32(_mm256_add_epi32(_mm256_sub_epi32(d[7], d[1]), d[5]), _mm256_srai_epi32::<1>(d[5]));
        let a7 = _mm256_add_epi32(_mm256_add_epi32(_mm256_add_epi32(d[3], d[5]), d[1]), _mm256_srai_epi32::<1>(d[1]));

        let b1 = _mm256_add_epi32(a1, _mm256_srai_epi32::<2>(a7));
        let b7 = _mm256_sub_epi32(a7, _mm256_srai_epi32::<2>(a1));
        let b3 = _mm256_add_epi32(a3, _mm256_srai_epi32::<2>(a5));
        let b5 = _mm256_sub_epi32(_mm256_srai_epi32::<2>(a3), a5);

        [
            _mm256_add_epi32(b0, b7),
            _mm256_add_epi32(b2, b5),
            _mm256_add_epi32(b4, b3),
            _mm256_add_epi32(b6, b1),
            _mm256_sub_epi32(b6, b1),
            _mm256_sub_epi32(b4, b3),
            _mm256_sub_epi32(b2, b5),
            _mm256_sub_epi32(b0, b7),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transpose_8x8_i16(r: [__m128i; 8]) -> [__m128i; 8] {
        let t0 = _mm_unpacklo_epi16(r[0], r[1]);
        let t1 = _mm_unpackhi_epi16(r[0], r[1]);
        let t2 = _mm_unpacklo_epi16(r[2], r[3]);
        let t3 = _mm_unpackhi_epi16(r[2], r[3]);
        let t4 = _mm_unpacklo_epi16(r[4], r[5]);
        let t5 = _mm_unpackhi_epi16(r[4], r[5]);
        let t6 = _mm_unpacklo_epi16(r[6], r[7]);
        let t7 = _mm_unpackhi_epi16(r[6], r[7]);

        let u0 = _mm_unpacklo_epi32(t0, t2);
        let u1 = _mm_unpackhi_epi32(t0, t2);
        let u2 = _mm_unpacklo_epi32(t1, t3);
        let u3 = _mm_unpackhi_epi32(t1, t3);
        let u4 = _mm_unpacklo_epi32(t4, t6);
        let u5 = _mm_unpackhi_epi32(t4, t6);
        let u6 = _mm_unpacklo_epi32(t5, t7);
        let u7 = _mm_unpackhi_epi32(t5, t7);

        [
            _mm_unpacklo_epi64(u0, u4),
            _mm_unpackhi_epi64(u0, u4),
            _mm_unpacklo_epi64(u1, u5),
            _mm_unpackhi_epi64(u1, u5),
            _mm_unpacklo_epi64(u2, u6),
            _mm_unpackhi_epi64(u2, u6),
            _mm_unpacklo_epi64(u3, u7),
            _mm_unpackhi_epi64(u3, u7),
        ]
    }

    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn transform8_vec_i16(d: [__m128i; 8]) -> [__m128i; 8] {
        let a0 = _mm_add_epi16(d[0], d[4]);
        let a4 = _mm_sub_epi16(d[0], d[4]);
        let a2 = _mm_sub_epi16(_mm_srai_epi16::<1>(d[2]), d[6]);
        let a6 = _mm_add_epi16(d[2], _mm_srai_epi16::<1>(d[6]));
        let b0 = _mm_add_epi16(a0, a6);
        let b2 = _mm_add_epi16(a4, a2);
        let b4 = _mm_sub_epi16(a4, a2);
        let b6 = _mm_sub_epi16(a0, a6);

        let a1 = _mm_sub_epi16(_mm_sub_epi16(_mm_sub_epi16(d[5], d[3]), d[7]), _mm_srai_epi16::<1>(d[7]));
        let a3 = _mm_sub_epi16(_mm_sub_epi16(_mm_add_epi16(d[1], d[7]), d[3]), _mm_srai_epi16::<1>(d[3]));
        let a5 = _mm_add_epi16(_mm_add_epi16(_mm_sub_epi16(d[7], d[1]), d[5]), _mm_srai_epi16::<1>(d[5]));
        let a7 = _mm_add_epi16(_mm_add_epi16(_mm_add_epi16(d[3], d[5]), d[1]), _mm_srai_epi16::<1>(d[1]));

        let b1 = _mm_add_epi16(a1, _mm_srai_epi16::<2>(a7));
        let b7 = _mm_sub_epi16(a7, _mm_srai_epi16::<2>(a1));
        let b3 = _mm_add_epi16(a3, _mm_srai_epi16::<2>(a5));
        let b5 = _mm_sub_epi16(_mm_srai_epi16::<2>(a3), a5);

        [
            _mm_add_epi16(b0, b7),
            _mm_add_epi16(b2, b5),
            _mm_add_epi16(b4, b3),
            _mm_add_epi16(b6, b1),
            _mm_sub_epi16(b6, b1),
            _mm_sub_epi16(b4, b3),
            _mm_sub_epi16(b2, b5),
            _mm_sub_epi16(b0, b7),
        ]
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn idct8_add(c: &[i32; 64], dst: &mut [u16], stride: usize, maxv: i32) {
        let cp = c.as_ptr();
        let r = [
            _mm256_loadu_si256(cp.cast()),
            _mm256_loadu_si256(cp.add(8).cast()),
            _mm256_loadu_si256(cp.add(16).cast()),
            _mm256_loadu_si256(cp.add(24).cast()),
            _mm256_loadu_si256(cp.add(32).cast()),
            _mm256_loadu_si256(cp.add(40).cast()),
            _mm256_loadu_si256(cp.add(48).cast()),
            _mm256_loadu_si256(cp.add(56).cast()),
        ];

        // 16-bit in-lane XMM fast path (zero cross-lane permutes): exact whenever
        // max(|c|) <= 4000 and max(|pass1|) <= 4000 (7.875 * 4000 + 32 = 31532 < 32767).
        if maxv <= 4095 {
            let mut amax = _mm256_abs_epi32(r[0]);
            for &v in &r[1..] {
                amax = _mm256_max_epi32(amax, _mm256_abs_epi32(v));
            }
            if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(amax, _mm256_set1_epi32(4000)))) == 0 {
                let r16 = [
                    _mm_packs_epi32(_mm256_castsi256_si128(r[0]), _mm256_extracti128_si256::<1>(r[0])),
                    _mm_packs_epi32(_mm256_castsi256_si128(r[1]), _mm256_extracti128_si256::<1>(r[1])),
                    _mm_packs_epi32(_mm256_castsi256_si128(r[2]), _mm256_extracti128_si256::<1>(r[2])),
                    _mm_packs_epi32(_mm256_castsi256_si128(r[3]), _mm256_extracti128_si256::<1>(r[3])),
                    _mm_packs_epi32(_mm256_castsi256_si128(r[4]), _mm256_extracti128_si256::<1>(r[4])),
                    _mm_packs_epi32(_mm256_castsi256_si128(r[5]), _mm256_extracti128_si256::<1>(r[5])),
                    _mm_packs_epi32(_mm256_castsi256_si128(r[6]), _mm256_extracti128_si256::<1>(r[6])),
                    _mm_packs_epi32(_mm256_castsi256_si128(r[7]), _mm256_extracti128_si256::<1>(r[7])),
                ];
                let d16 = unsafe { transpose_8x8_i16(r16) };
                let t16 = unsafe { transform8_vec_i16(d16) };
                let mut tmax = _mm_abs_epi16(t16[0]);
                for &v in &t16[1..] {
                    tmax = _mm_max_epi16(tmax, _mm_abs_epi16(v));
                }
                if _mm_movemask_epi8(_mm_cmpgt_epi16(tmax, _mm_set1_epi16(4000))) == 0 {
                    let tr16 = unsafe { transpose_8x8_i16(t16) };
                    let h16 = unsafe { transform8_vec_i16(tr16) };
                    let v32 = _mm_set1_epi16(32);
                    let zero = _mm_setzero_si128();
                    let vmax = _mm_set1_epi16(maxv as i16);
                    let dp = dst.as_mut_ptr();
                    for (i, &hv) in h16.iter().enumerate() {
                        // SAFETY: caller guarantees `dst.len() >= 7 * stride + 8`.
                        let row_ptr = unsafe { dp.add(i * stride) };
                        let cur = unsafe { _mm_loadu_si128(row_ptr.cast()) };
                        let res = _mm_srai_epi16::<6>(_mm_add_epi16(hv, v32));
                        let sum = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(cur, res), zero), vmax);
                        unsafe { _mm_storeu_si128(row_ptr.cast(), sum) };
                    }
                    return;
                }
            }
        }

        // Transpose -> row transform (8 rows at once) -> transpose back -> col transform (8 cols at once).
        let d = unsafe { transpose_8x8_i32(r) };
        let t = unsafe { transform8_vec(d) };
        let tr = unsafe { transpose_8x8_i32(t) };
        let h = unsafe { transform8_vec(tr) };

        let v32 = _mm256_set1_epi32(32);
        let zero = _mm256_setzero_si256();
        let vmax = _mm256_set1_epi32(maxv);
        let dp = dst.as_mut_ptr();
        for (i, &hv) in h.iter().enumerate() {
            // SAFETY: caller guarantees `dst.len() >= 7 * stride + 8`.
            let row_ptr = unsafe { dp.add(i * stride) };
            let cur16 = unsafe { _mm_loadu_si128(row_ptr.cast()) };
            let cur32 = _mm256_cvtepu16_epi32(cur16);
            let res = _mm256_srai_epi32::<6>(_mm256_add_epi32(hv, v32));
            let sum = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(cur32, res), zero), vmax);
            let packed = _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(sum, sum));
            unsafe { _mm_storeu_si128(row_ptr.cast(), _mm256_castsi256_si128(packed)) };
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn idct8_add_u8(c: &[i32; 64], dst: &mut [u8], stride: usize) {
        let cp = c.as_ptr();
        let r = [
            _mm256_loadu_si256(cp.cast()),
            _mm256_loadu_si256(cp.add(8).cast()),
            _mm256_loadu_si256(cp.add(16).cast()),
            _mm256_loadu_si256(cp.add(24).cast()),
            _mm256_loadu_si256(cp.add(32).cast()),
            _mm256_loadu_si256(cp.add(40).cast()),
            _mm256_loadu_si256(cp.add(48).cast()),
            _mm256_loadu_si256(cp.add(56).cast()),
        ];

        let mut amax = _mm256_abs_epi32(r[0]);
        for &v in &r[1..] {
            amax = _mm256_max_epi32(amax, _mm256_abs_epi32(v));
        }
        if _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(amax, _mm256_set1_epi32(4000)))) == 0 {
            let r16 = [
                _mm_packs_epi32(_mm256_castsi256_si128(r[0]), _mm256_extracti128_si256::<1>(r[0])),
                _mm_packs_epi32(_mm256_castsi256_si128(r[1]), _mm256_extracti128_si256::<1>(r[1])),
                _mm_packs_epi32(_mm256_castsi256_si128(r[2]), _mm256_extracti128_si256::<1>(r[2])),
                _mm_packs_epi32(_mm256_castsi256_si128(r[3]), _mm256_extracti128_si256::<1>(r[3])),
                _mm_packs_epi32(_mm256_castsi256_si128(r[4]), _mm256_extracti128_si256::<1>(r[4])),
                _mm_packs_epi32(_mm256_castsi256_si128(r[5]), _mm256_extracti128_si256::<1>(r[5])),
                _mm_packs_epi32(_mm256_castsi256_si128(r[6]), _mm256_extracti128_si256::<1>(r[6])),
                _mm_packs_epi32(_mm256_castsi256_si128(r[7]), _mm256_extracti128_si256::<1>(r[7])),
            ];
            let d16 = unsafe { transpose_8x8_i16(r16) };
            let t16 = unsafe { transform8_vec_i16(d16) };
            let mut tmax = _mm_abs_epi16(t16[0]);
            for &v in &t16[1..] {
                tmax = _mm_max_epi16(tmax, _mm_abs_epi16(v));
            }
            if _mm_movemask_epi8(_mm_cmpgt_epi16(tmax, _mm_set1_epi16(4000))) == 0 {
                let tr16 = unsafe { transpose_8x8_i16(t16) };
                let h16 = unsafe { transform8_vec_i16(tr16) };
                let v32 = _mm_set1_epi16(32);
                let dp = dst.as_mut_ptr();
                for (i, &hv) in h16.iter().enumerate() {
                    // SAFETY: caller guarantees `dst.len() >= 7 * stride + 8`.
                    let row_ptr = unsafe { dp.add(i * stride) };
                    let cur = _mm_cvtepu8_epi16(unsafe { _mm_loadl_epi64(row_ptr.cast()) });
                    let res = _mm_srai_epi16::<6>(_mm_add_epi16(hv, v32));
                    let sum = _mm_add_epi16(cur, res);
                    unsafe { _mm_storel_epi64(row_ptr.cast(), _mm_packus_epi16(sum, sum)) };
                }
                return;
            }
        }

        let d = unsafe { transpose_8x8_i32(r) };
        let t = unsafe { transform8_vec(d) };
        let tr = unsafe { transpose_8x8_i32(t) };
        let h = unsafe { transform8_vec(tr) };

        let v32 = _mm256_set1_epi32(32);
        let dp = dst.as_mut_ptr();
        for (i, &hv) in h.iter().enumerate() {
            // SAFETY: caller guarantees `dst.len() >= 7 * stride + 8`.
            let row_ptr = unsafe { dp.add(i * stride) };
            let cur32 = _mm256_cvtepu8_epi32(unsafe { _mm_loadl_epi64(row_ptr.cast()) });
            let res = _mm256_srai_epi32::<6>(_mm256_add_epi32(hv, v32));
            let sum = _mm256_add_epi32(cur32, res);
            let pk16 = _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0xD8>(_mm256_packs_epi32(sum, sum)));
            unsafe { _mm_storel_epi64(row_ptr.cast(), _mm_packus_epi16(pk16, pk16)) };
        }
    }
}

/// Fast DC-only 4x4 inverse transform add: adds `(dc + 32) >> 6` to every sample of the 4x4 block.
#[inline]
pub fn idct4_dc_add(dc: i32, dst: &mut [u16], stride: usize, maxv: i32) {
    let d = dc.wrapping_add(32) >> 6;
    if d == 0 {
        return;
    }
    assert!(dst.len() >= 3 * stride + 4);
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let dc_clamped = d.clamp(-(maxv + 1), maxv + 1) as i16;
        // SAFETY: SSE2 is baseline on x86_64; `dst` bounds asserted above.
        unsafe {
            let vd = _mm_set1_epi16(dc_clamped);
            let zero = _mm_setzero_si128();
            let vmax = _mm_set1_epi16(maxv as i16);
            let dp = dst.as_mut_ptr();
            for i in 0..4 {
                let p = dp.add(i * stride);
                let v = _mm_loadl_epi64(p.cast());
                let s = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(v, vd), zero), vmax);
                _mm_storel_epi64(p.cast(), s);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..4 {
        for p in &mut dst[i * stride..i * stride + 4] {
            *p = clip(*p as i32 + d, maxv);
        }
    }
}

/// Fast DC-only 8x8 inverse transform add: adds `(dc + 32) >> 6` to every sample of the 8x8 block.
#[inline]
pub fn idct8_dc_add(dc: i32, dst: &mut [u16], stride: usize, maxv: i32) {
    let d = dc.wrapping_add(32) >> 6;
    if d == 0 {
        return;
    }
    assert!(dst.len() >= 7 * stride + 8);
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        let dc_clamped = d.clamp(-(maxv + 1), maxv + 1) as i16;
        // SAFETY: SSE2 is baseline on x86_64; `dst` bounds asserted above.
        unsafe {
            let vd = _mm_set1_epi16(dc_clamped);
            let zero = _mm_setzero_si128();
            let vmax = _mm_set1_epi16(maxv as i16);
            let dp = dst.as_mut_ptr();
            for i in 0..8 {
                let p = dp.add(i * stride);
                let v = _mm_loadu_si128(p.cast());
                let s = _mm_min_epi16(_mm_max_epi16(_mm_add_epi16(v, vd), zero), vmax);
                _mm_storeu_si128(p.cast(), s);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..8 {
        for p in &mut dst[i * stride..i * stride + 8] {
            *p = clip(*p as i32 + d, maxv);
        }
    }
}

/// Inverse 4x4 transform of scaled coefficients, added to the prediction already in `dst`.
pub fn idct4_add(c: &[i32; 16], dst: &mut [u16], stride: usize, maxv: i32) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    idct4_add_with(c, dst, stride, maxv, has_avx2);
}

#[inline]
pub fn idct4_add_with(c: &[i32; 16], dst: &mut [u16], stride: usize, maxv: i32, has_avx2: bool) {
    assert!(dst.len() >= 3 * stride + 4);
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: AVX2 checked by caller and `dst` bounds asserted.
        unsafe { avx2::idct4_add(c, dst, stride, maxv) };
        return;
    }
    let _ = has_avx2;
    idct4_add_scalar(c, dst, stride, maxv);
}

fn row8(d: [i32; 8]) -> [i32; 8] {
    let a0 = d[0].wrapping_add(d[4]);
    let a4 = d[0].wrapping_sub(d[4]);
    let a2 = (d[2] >> 1).wrapping_sub(d[6]);
    let a6 = d[2].wrapping_add(d[6] >> 1);
    let b0 = a0.wrapping_add(a6);
    let b2 = a4.wrapping_add(a2);
    let b4 = a4.wrapping_sub(a2);
    let b6 = a0.wrapping_sub(a6);
    let a1 = d[5].wrapping_sub(d[3]).wrapping_sub(d[7]).wrapping_sub(d[7] >> 1);
    let a3 = d[1].wrapping_add(d[7]).wrapping_sub(d[3]).wrapping_sub(d[3] >> 1);
    let a5 = d[7].wrapping_sub(d[1]).wrapping_add(d[5]).wrapping_add(d[5] >> 1);
    let a7 = d[3].wrapping_add(d[5]).wrapping_add(d[1]).wrapping_add(d[1] >> 1);
    let b1 = a1.wrapping_add(a7 >> 2);
    let b7 = a7.wrapping_sub(a1 >> 2);
    let b3 = a3.wrapping_add(a5 >> 2);
    let b5 = (a3 >> 2).wrapping_sub(a5);
    [b0.wrapping_add(b7), b2.wrapping_add(b5), b4.wrapping_add(b3), b6.wrapping_add(b1), b6.wrapping_sub(b1), b4.wrapping_sub(b3), b2.wrapping_sub(b5), b0.wrapping_sub(b7)]
}

fn idct8_add_scalar(c: &[i32; 64], dst: &mut [u16], stride: usize, maxv: i32) {
    let mut t = [0i32; 64];
    for i in 0..8 {
        let mut d = [0i32; 8];
        d.copy_from_slice(&c[i * 8..i * 8 + 8]);
        t[i * 8..i * 8 + 8].copy_from_slice(&row8(d));
    }
    for j in 0..8 {
        let mut d = [0i32; 8];
        for i in 0..8 {
            d[i] = t[i * 8 + j];
        }
        let h = row8(d);
        for (i, v) in h.iter().enumerate() {
            let p = &mut dst[i * stride + j];
            *p = clip(*p as i32 + (v.wrapping_add(32) >> 6), maxv);
        }
    }
}

/// Inverse 8x8 transform of scaled coefficients, added to the prediction in `dst`.
pub fn idct8_add(c: &[i32; 64], dst: &mut [u16], stride: usize, maxv: i32) {
    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let has_avx2 = false;
    idct8_add_with(c, dst, stride, maxv, has_avx2);
}

#[inline]
pub fn idct8_add_with(c: &[i32; 64], dst: &mut [u16], stride: usize, maxv: i32, has_avx2: bool) {
    assert!(dst.len() >= 7 * stride + 8);
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: AVX2 checked by caller and `dst` bounds asserted.
        unsafe { avx2::idct8_add(c, dst, stride, maxv) };
        return;
    }
    let _ = has_avx2;
    idct8_add_scalar(c, dst, stride, maxv);
}

/// Fast DC-only 4x4 inverse transform add onto `u8` samples.
#[inline]
pub fn idct4_dc_add_u8(dc: i32, dst: &mut [u8], stride: usize) {
    let d = dc.wrapping_add(32) >> 6;
    if d == 0 {
        return;
    }
    assert!(dst.len() >= 3 * stride + 4);
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is baseline on x86_64; `dst` bounds asserted above.
        unsafe {
            let dp = dst.as_mut_ptr();
            if d > 0 {
                let vd = _mm_set1_epi8(d.min(255) as u8 as i8);
                for i in 0..4 {
                    let p = dp.add(i * stride).cast::<i32>();
                    let v = _mm_cvtsi32_si128(p.read_unaligned());
                    p.write_unaligned(_mm_cvtsi128_si32(_mm_adds_epu8(v, vd)));
                }
            } else {
                let vd = _mm_set1_epi8((-d).min(255) as u8 as i8);
                for i in 0..4 {
                    let p = dp.add(i * stride).cast::<i32>();
                    let v = _mm_cvtsi32_si128(p.read_unaligned());
                    p.write_unaligned(_mm_cvtsi128_si32(_mm_subs_epu8(v, vd)));
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..4 {
        for p in &mut dst[i * stride..i * stride + 4] {
            *p = (*p as i32 + d).clamp(0, 255) as u8;
        }
    }
}

/// Fast DC-only 8x8 inverse transform add onto `u8` samples.
#[inline]
pub fn idct8_dc_add_u8(dc: i32, dst: &mut [u8], stride: usize) {
    let d = dc.wrapping_add(32) >> 6;
    if d == 0 {
        return;
    }
    assert!(dst.len() >= 7 * stride + 8);
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::*;
        // SAFETY: SSE2 is baseline on x86_64; `dst` bounds asserted above.
        unsafe {
            let dp = dst.as_mut_ptr();
            if d > 0 {
                let vd = _mm_set1_epi8(d.min(255) as u8 as i8);
                for i in 0..8 {
                    let p = dp.add(i * stride);
                    let v = _mm_loadl_epi64(p.cast());
                    _mm_storel_epi64(p.cast(), _mm_adds_epu8(v, vd));
                }
            } else {
                let vd = _mm_set1_epi8((-d).min(255) as u8 as i8);
                for i in 0..8 {
                    let p = dp.add(i * stride);
                    let v = _mm_loadl_epi64(p.cast());
                    _mm_storel_epi64(p.cast(), _mm_subs_epu8(v, vd));
                }
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    for i in 0..8 {
        for p in &mut dst[i * stride..i * stride + 8] {
            *p = (*p as i32 + d).clamp(0, 255) as u8;
        }
    }
}

#[inline]
pub fn idct4_add_u8_with(c: &[i32; 16], dst: &mut [u8], stride: usize, has_avx2: bool) {
    assert!(dst.len() >= 3 * stride + 4);
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: AVX2 checked by caller and `dst` bounds asserted.
        unsafe { avx2::idct4_add_u8(c, dst, stride) };
        return;
    }
    let _ = has_avx2;
    idct4_add_u8_scalar(c, dst, stride);
}

fn idct8_add_u8_scalar(c: &[i32; 64], dst: &mut [u8], stride: usize) {
    let mut t = [0i32; 64];
    for i in 0..8 {
        let mut d = [0i32; 8];
        d.copy_from_slice(&c[i * 8..i * 8 + 8]);
        t[i * 8..i * 8 + 8].copy_from_slice(&row8(d));
    }
    for j in 0..8 {
        let mut d = [0i32; 8];
        for i in 0..8 {
            d[i] = t[i * 8 + j];
        }
        let h = row8(d);
        for (i, v) in h.iter().enumerate() {
            let p = &mut dst[i * stride + j];
            *p = (*p as i32 + (v.wrapping_add(32) >> 6)).clamp(0, 255) as u8;
        }
    }
}

#[inline]
pub fn idct8_add_u8_with(c: &[i32; 64], dst: &mut [u8], stride: usize, has_avx2: bool) {
    assert!(dst.len() >= 7 * stride + 8);
    #[cfg(target_arch = "x86_64")]
    if has_avx2 {
        // SAFETY: AVX2 checked by caller and `dst` bounds asserted.
        unsafe { avx2::idct8_add_u8(c, dst, stride) };
        return;
    }
    let _ = has_avx2;
    idct8_add_u8_scalar(c, dst, stride);
}

/// Inverse 4x4 Hadamard transform of the Intra16x16 luma DC coefficients (before scaling).
pub fn hadamard4(c: &[i32; 16]) -> [i32; 16] {
    let mut t = [0i32; 16];
    for i in 0..4 {
        let d = &c[i * 4..i * 4 + 4];
        let (s0, s1, s2, s3) = (d[0].wrapping_add(d[1]), d[0].wrapping_sub(d[1]), d[2].wrapping_add(d[3]), d[2].wrapping_sub(d[3]));
        t[i * 4] = s0.wrapping_add(s2);
        t[i * 4 + 1] = s0.wrapping_sub(s2);
        t[i * 4 + 2] = s1.wrapping_sub(s3);
        t[i * 4 + 3] = s1.wrapping_add(s3);
    }
    let mut o = [0i32; 16];
    for j in 0..4 {
        let (s0, s1, s2, s3) = (t[j].wrapping_add(t[4 + j]), t[j].wrapping_sub(t[4 + j]), t[8 + j].wrapping_add(t[12 + j]), t[8 + j].wrapping_sub(t[12 + j]));
        o[j] = s0.wrapping_add(s2);
        o[4 + j] = s0.wrapping_sub(s2);
        o[8 + j] = s1.wrapping_sub(s3);
        o[12 + j] = s1.wrapping_add(s3);
    }
    o
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn avx2_idct_matches_scalar() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as i32
        };
        for maxv in [255, 1023] {
            for _ in 0..500 {
                let mut c4 = [0i32; 16];
                for v in &mut c4 {
                    *v = next() % 4096;
                }
                let mut d1 = [0u16; 64];
                for v in &mut d1 {
                    *v = (next().unsigned_abs() % (maxv as u32 + 1)) as u16;
                }
                let mut d2 = d1;
                idct4_add_scalar(&c4, &mut d1, 8, maxv);
                idct4_add(&c4, &mut d2, 8, maxv);
                assert_eq!(d1, d2);

                let mut c8 = [0i32; 64];
                let range = if next() & 1 == 0 { 16384 } else { 4000 };
                for v in &mut c8 {
                    *v = next() % range;
                }
                let mut e1 = [0u16; 128];
                for v in &mut e1 {
                    *v = (next().unsigned_abs() % (maxv as u32 + 1)) as u16;
                }
                let mut e2 = e1;
                idct8_add_scalar(&c8, &mut e1, 12, maxv);
                idct8_add(&c8, &mut e2, 12, maxv);
                assert_eq!(e1, e2);

                if maxv == 255 {
                    let mut d8_s = d1.map(|x| x as u8);
                    let mut d8_v = d8_s;
                    idct4_add_u8_with(&c4, &mut d8_s, 8, false);
                    idct4_add_u8_with(&c4, &mut d8_v, 8, true);
                    assert_eq!(d8_s, d8_v);

                    let mut d8_dc = [100u8; 64];
                    let mut d16_dc = [100u16; 64];
                    let dc = next() % 65536;
                    idct4_dc_add(dc, &mut d16_dc, 8, 255);
                    idct4_dc_add_u8(dc, &mut d8_dc, 8);
                    assert_eq!(d8_dc.map(u16::from), d16_dc);

                    let mut e8_s = e1.map(|x| x as u8);
                    let mut e8_v = e8_s;
                    idct8_add_u8_with(&c8, &mut e8_s, 12, false);
                    idct8_add_u8_with(&c8, &mut e8_v, 12, true);
                    assert_eq!(e8_s, e8_v);

                    let mut e8_dc = [120u8; 128];
                    let mut e16_dc = [120u16; 128];
                    idct8_dc_add(dc, &mut e16_dc, 12, 255);
                    idct8_dc_add_u8(dc, &mut e8_dc, 12);
                    assert_eq!(e8_dc.map(u16::from), e16_dc);
                }
            }
        }
    }
}
