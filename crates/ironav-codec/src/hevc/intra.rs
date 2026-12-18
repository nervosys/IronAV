//! HEVC intra sample prediction (ITU-T H.265 8.4.4.2).
//!
//! The neighbouring samples arrive as one line `p` of `4n + 1` samples running from the bottom of the
//! left column up to the corner and then along the top row to the right:
//! `p[2n - 1 - y]` is the left neighbour of row `y`, `p[2n]` the corner and `p[2n + 1 + x]` the top
//! neighbour of column `x`.

const ANGLE: [i32; 35] = [0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5, 9, 13, 17, 21, 26, 32];
/// Inverse angles for modes 11..=25.
const INV_ANGLE: [i32; 15] = [-4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638, -4096];

/// Fills in the unavailable entries of `p` (8.4.4.2.2). `avail[i]` says whether `p[i]` was reconstructed.
pub fn substitute(p: &mut [u16], avail: &[bool], bd: u32) {
    let Some(first) = avail.iter().position(|&a| a) else {
        p.fill(1 << (bd - 1));
        return;
    };
    let v = p[first];
    p[..first].fill(v);
    for i in first + 1..p.len() {
        if !avail[i] {
            p[i] = p[i - 1];
        }
    }
}

/// Predicts an `n` x `n` block (`n = 1 << log2`) into `out` (row-major, stride `n`).
///
/// `filter` allows reference smoothing (luma, or chroma in 4:4:4), `edges` the DC and the pure
/// horizontal/vertical boundary smoothing (luma only), `strong` the strong 32x32 smoothing.
#[allow(clippy::too_many_arguments)]
pub fn predict(p: &[u16], log2: u32, mode: u32, filter: bool, edges: bool, strong: bool, bd: u32, out: &mut [u16]) {
    predict_strided(p, log2, mode, filter, edges, strong, bd, out, 1usize << log2);
}

/// Predicts an `n` x `n` block (`n = 1 << log2`) directly into `out` with row stride `stride`.
#[allow(clippy::too_many_arguments)]
pub fn predict_strided(p: &[u16], log2: u32, mode: u32, filter: bool, edges: bool, strong: bool, bd: u32, out: &mut [u16], stride: usize) {
    let n = 1usize << log2;
    debug_assert_eq!(p.len(), 4 * n + 1);
    debug_assert!(stride >= n);
    let len = 4 * n + 1;
    let mut f = [0u16; 129];
    f[..len].copy_from_slice(p);
    if filter && mode != 1 && n != 4 {
        let dist = (mode as i32 - 26).abs().min((mode as i32 - 10).abs());
        let thres = match n {
            8 => 7,
            16 => 1,
            _ => 0,
        };
        if dist > thres {
            let (corner, bl, tr) = (f[2 * n] as i32, f[0] as i32, f[4 * n] as i32);
            if strong && n == 32 && (corner + tr - 2 * f[2 * n + n] as i32).abs() < (1 << (bd - 5)) && (corner + bl - 2 * f[n] as i32).abs() < (1 << (bd - 5)) {
                let mut g = [0u16; 129];
                g[0] = bl as u16;
                g[2 * n] = corner as u16;
                g[4 * n] = tr as u16;
                for i in 1..64 {
                    let y = i as i32;
                    g[2 * n - i] = (((64 - y) * corner + y * bl + 32) >> 6) as u16;
                    g[2 * n + i] = (((64 - y) * corner + y * tr + 32) >> 6) as u16;
                }
                f[..len].copy_from_slice(&g[..len]);
            } else {
                let mut g = [0u16; 129];
                g[0] = f[0];
                g[len - 1] = f[len - 1];
                for i in 1..len - 1 {
                    g[i] = ((f[i - 1] as i32 + 2 * f[i] as i32 + f[i + 1] as i32 + 2) >> 2) as u16;
                }
                f[..len].copy_from_slice(&g[..len]);
            }
        }
    }
    let left = |y: i32| f[(2 * n as i32 - 1 - y) as usize] as i32;
    let top = |x: i32| f[(2 * n as i32 + 1 + x) as usize] as i32;
    let maxv = (1i32 << bd) - 1;
    let ni = n as i32;
    match mode {
        0 => {
            let tn = top(ni);
            let ln = left(ni);
            #[cfg(target_arch = "x86_64")]
            if bd <= 10 && n >= 8 && std::is_x86_feature_detected!("avx2") {
                // SAFETY: AVX2 checked; for bd <= 10 and n <= 32, max intermediate is 32 * 1023 + 16 < 32767 (fits i16).
                unsafe {
                    planar_avx2(&f[..len], n, log2, tn as i16, ln as i16, out, stride);
                    return;
                }
            }
            for y in 0..n {
                let row = &mut out[y * stride..y * stride + n];
                let yi = y as i32;
                let ly = left(yi);
                for (x, dst) in row.iter_mut().enumerate() {
                    let xi = x as i32;
                    let v = ((ni - 1 - xi) * ly + (xi + 1) * tn + (ni - 1 - yi) * top(xi) + (yi + 1) * ln + ni) >> (log2 + 1);
                    *dst = v as u16;
                }
            }
        }
        1 => {
            let mut sum = ni;
            for i in 0..ni {
                sum += left(i) + top(i);
            }
            let dc = sum >> (log2 + 1);
            for y in 0..n {
                out[y * stride..y * stride + n].fill(dc as u16);
            }
            if edges && n < 32 {
                out[0] = ((left(0) + 2 * dc + top(0) + 2) >> 2) as u16;
                for x in 1..n {
                    out[x] = ((top(x as i32) + 3 * dc + 2) >> 2) as u16;
                }
                for y in 1..n {
                    out[y * stride] = ((left(y as i32) + 3 * dc + 2) >> 2) as u16;
                }
            }
        }
        26 => {
            let top_slice = &f[2 * n + 1..3 * n + 1];
            for y in 0..n {
                out[y * stride..y * stride + n].copy_from_slice(top_slice);
            }
            if edges && n < 32 {
                let t0 = top(0);
                let corner = f[2 * n] as i32;
                for y in 0..n {
                    out[y * stride] = (t0 + ((left(y as i32) - corner) >> 1)).clamp(0, maxv) as u16;
                }
            }
        }
        10 => {
            for y in 0..n {
                out[y * stride..y * stride + n].fill(f[2 * n - 1 - y]);
            }
            if edges && n < 32 {
                let l0 = left(0);
                let corner = f[2 * n] as i32;
                for x in 0..n {
                    out[x] = (l0 + ((top(x as i32) - corner) >> 1)).clamp(0, maxv) as u16;
                }
            }
        }
        _ => {
            let angle = ANGLE[mode as usize];
            let vertical = mode >= 18;
            let mut r = [0u16; 3 * 64 + 2];
            let o = 64usize;
            if vertical {
                r[o..o + n + 1].copy_from_slice(&f[2 * n..3 * n + 1]);
                if angle < 0 {
                    let last = (ni * angle) >> 5;
                    if last < -1 {
                        let inv = INV_ANGLE[mode as usize - 11];
                        for k in last..=-1 {
                            let idx = -1 + ((k * inv + 128) >> 8);
                            r[(o as i32 + k) as usize] = if idx < 0 { f[2 * n] } else { f[(2 * n as i32 - 1 - idx) as usize] };
                        }
                    }
                } else {
                    r[o + n + 1..o + 2 * n + 1].copy_from_slice(&f[3 * n + 1..4 * n + 1]);
                }
                #[cfg(target_arch = "x86_64")]
                if bd <= 10 && n >= 8 && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked; `r` holds valid reference samples for `base0..base0 + n + 1`.
                    unsafe {
                        angular_vert_avx2(&r, o, n, angle, out, stride);
                        return;
                    }
                }
                for y in 0..n {
                    let idx = ((y as i32 + 1) * angle) >> 5;
                    let fact = ((y as i32 + 1) * angle) & 31;
                    let row = &mut out[y * stride..y * stride + n];
                    let base0 = (o as i32 + idx + 1) as usize;
                    if fact != 0 {
                        let c0 = 32 - fact;
                        for (x, dst) in row.iter_mut().enumerate() {
                            *dst = ((c0 * r[base0 + x] as i32 + fact * r[base0 + x + 1] as i32 + 16) >> 5) as u16;
                        }
                    } else {
                        row.copy_from_slice(&r[base0..base0 + n]);
                    }
                }
            } else {
                r[o] = f[2 * n];
                for k in 1..=n {
                    r[o + k] = f[2 * n - k];
                }
                if angle < 0 {
                    let last = (ni * angle) >> 5;
                    if last < -1 {
                        let inv = INV_ANGLE[mode as usize - 11];
                        for k in last..=-1 {
                            let idx = -1 + ((k * inv + 128) >> 8);
                            r[(o as i32 + k) as usize] = if idx < 0 { f[2 * n] } else { f[(2 * n as i32 + 1 + idx) as usize] };
                        }
                    }
                } else {
                    for k in n + 1..=2 * n {
                        r[o + k] = f[2 * n - k];
                    }
                }
                for a in 0..n {
                    let idx = ((a as i32 + 1) * angle) >> 5;
                    let fact = ((a as i32 + 1) * angle) & 31;
                    let base0 = (o as i32 + idx + 1) as usize;
                    if fact != 0 {
                        let c0 = 32 - fact;
                        for b in 0..n {
                            out[b * stride + a] = ((c0 * r[base0 + b] as i32 + fact * r[base0 + b + 1] as i32 + 16) >> 5) as u16;
                        }
                    } else {
                        for b in 0..n {
                            out[b * stride + a] = r[base0 + b];
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn planar_avx2(f: &[u16], n: usize, log2: u32, tn: i16, ln: i16, out: &mut [u16], stride: usize) {
    use std::arch::x86_64::*;
    let top_ptr = f.as_ptr().add(2 * n + 1);
    let left_base = f.as_ptr().add(2 * n - 1);
    let dp = out.as_mut_ptr();
    let vtn = _mm256_set1_epi16(tn);
    let vln = _mm256_set1_epi16(ln);
    let vni = _mm256_set1_epi16(n as i16);
    let vsh = _mm_cvtsi32_si128(log2 as i32 + 1);
    let ramp = _mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    let ones = _mm256_set1_epi16(1);
    let ni_m1 = _mm256_set1_epi16(n as i16 - 1);
    for y in 0..n {
        let ly = *left_base.sub(y) as i16;
        let vly = _mm256_set1_epi16(ly);
        let wy_t = _mm256_set1_epi16((n - 1 - y) as i16);
        let wy_ln = _mm256_set1_epi16(((y as i16 + 1).wrapping_mul(ln)).wrapping_add(n as i16));
        let dr = dp.add(y * stride);
        let mut x = 0usize;
        while x + 16 <= n {
            let vx = _mm256_add_epi16(ramp, _mm256_set1_epi16(x as i16));
            let wx_l = _mm256_sub_epi16(ni_m1, vx);
            let wx_r = _mm256_add_epi16(vx, ones);
            let vt = _mm256_loadu_si256(top_ptr.add(x) as *const __m256i);
            let h = _mm256_add_epi16(_mm256_mullo_epi16(wx_l, vly), _mm256_mullo_epi16(wx_r, vtn));
            let v = _mm256_add_epi16(_mm256_mullo_epi16(wy_t, vt), wy_ln);
            let res = _mm256_srl_epi16(_mm256_add_epi16(h, v), vsh);
            _mm256_storeu_si256(dr.add(x) as *mut __m256i, res);
            x += 16;
        }
        if x + 8 <= n {
            let vx = _mm_add_epi16(_mm256_castsi256_si128(ramp), _mm_set1_epi16(x as i16));
            let wx_l = _mm_sub_epi16(_mm256_castsi256_si128(ni_m1), vx);
            let wx_r = _mm_add_epi16(vx, _mm256_castsi256_si128(ones));
            let vt = _mm_loadu_si128(top_ptr.add(x) as *const __m128i);
            let h = _mm_add_epi16(_mm_mullo_epi16(wx_l, _mm256_castsi256_si128(vly)), _mm_mullo_epi16(wx_r, _mm256_castsi256_si128(vtn)));
            let v = _mm_add_epi16(_mm_mullo_epi16(_mm256_castsi256_si128(wy_t), vt), _mm256_castsi256_si128(wy_ln));
            let res = _mm_srl_epi16(_mm_add_epi16(h, v), vsh);
            _mm_storeu_si128(dr.add(x) as *mut __m128i, res);
        }
    }
    let _ = (vln, vni);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn angular_vert_avx2(r: &[u16; 3 * 64 + 2], o: usize, n: usize, angle: i32, out: &mut [u16], stride: usize) {
    use std::arch::x86_64::*;
    let rp = r.as_ptr();
    let dp = out.as_mut_ptr();
    let rnd256 = _mm256_set1_epi16(16);
    let rnd128 = _mm_set1_epi16(16);
    for y in 0..n {
        let idx = ((y as i32 + 1) * angle) >> 5;
        let fact = ((y as i32 + 1) * angle) & 31;
        let base0 = (o as i32 + idx + 1) as usize;
        let sr = rp.add(base0);
        let dr = dp.add(y * stride);
        if fact == 0 {
            std::ptr::copy_nonoverlapping(sr, dr, n);
            continue;
        }
        let c0 = 32 - fact;
        let mut x = 0usize;
        if n >= 16 {
            let vc0 = _mm256_set1_epi16(c0 as i16);
            let vc1 = _mm256_set1_epi16(fact as i16);
            while x + 16 <= n {
                let a = _mm256_loadu_si256(sr.add(x) as *const __m256i);
                let b = _mm256_loadu_si256(sr.add(x + 1) as *const __m256i);
                let s = _mm256_add_epi16(_mm256_add_epi16(_mm256_mullo_epi16(a, vc0), _mm256_mullo_epi16(b, vc1)), rnd256);
                _mm256_storeu_si256(dr.add(x) as *mut __m256i, _mm256_srli_epi16::<5>(s));
                x += 16;
            }
        }
        if x + 8 <= n {
            let vc0 = _mm_set1_epi16(c0 as i16);
            let vc1 = _mm_set1_epi16(fact as i16);
            let a = _mm_loadu_si128(sr.add(x) as *const __m128i);
            let b = _mm_loadu_si128(sr.add(x + 1) as *const __m128i);
            let s = _mm_add_epi16(_mm_add_epi16(_mm_mullo_epi16(a, vc0), _mm_mullo_epi16(b, vc1)), rnd128);
            _mm_storeu_si128(dr.add(x) as *mut __m128i, _mm_srli_epi16::<5>(s));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(n: usize, f: impl Fn(usize) -> u16) -> Vec<u16> {
        (0..4 * n + 1).map(f).collect()
    }

    #[test]
    fn flat_neighbours_predict_flat_blocks_in_every_mode() {
        for log2 in 2..=5 {
            let n = 1 << log2;
            let p = line(n, |_| 77);
            for mode in 0..35 {
                let mut out = vec![0u16; n * n];
                predict(&p, log2, mode, true, true, true, 8, &mut out);
                assert!(out.iter().all(|&v| v == 77), "mode {mode} size {n}");
            }
        }
    }

    #[test]
    fn substitution_copies_the_nearest_available_sample() {
        let mut p = [0u16, 0, 5, 0, 9];
        substitute(&mut p, &[false, false, true, false, true], 8);
        assert_eq!(p, [5, 5, 5, 5, 9]);
        let mut q = [1u16; 5];
        substitute(&mut q, &[false; 5], 10);
        assert_eq!(q, [512; 5]);
    }

    #[test]
    fn vertical_mode_copies_the_row_above() {
        let n = 8;
        let p = line(n, |i| if i > 2 * n { (10 + i - 2 * n) as u16 } else { 50 });
        let mut out = vec![0u16; n * n];
        predict(&p, 3, 26, false, false, false, 8, &mut out);
        for y in 0..n {
            for x in 0..n {
                assert_eq!(out[y * n + x], (11 + x) as u16);
            }
        }
    }

    #[test]
    fn strided_prediction_matches_packed_across_all_modes() {
        let stride = 73usize;
        for log2 in 2..=5u32 {
            let n = 1usize << log2;
            let p = line(n, |i| ((i * 37 + 13) % 1024) as u16);
            for mode in 0..35u32 {
                let mut packed = vec![0u16; n * n];
                let mut strided = vec![0xbeefu16; stride * n];
                predict(&p, log2, mode, true, true, true, 10, &mut packed);
                predict_strided(&p, log2, mode, true, true, true, 10, &mut strided, stride);
                for y in 0..n {
                    assert_eq!(&strided[y * stride..y * stride + n], &packed[y * n..y * n + n], "mode {mode} size {n} row {y}");
                    assert!(strided[y * stride + n..(y + 1) * stride].iter().all(|&v| v == 0xbeef));
                }
            }
        }
    }
}
