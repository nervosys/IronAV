//! The VC-1 pixel kernels: the inverse transforms, the overlap smoothing filters, the in-loop
//! deblocking kernels, the bicubic (MSPEL) and bilinear motion compensation filters, and the
//! half-pel and chroma interpolators. A translation of FFmpeg's `vc1dsp.c` (C versions) and the
//! rounding-variant averages of `hpeldsp.c` and `h264chroma_template.c`.
//!
//! Pixel buffers are given as a slice, an index of the first sample and a stride in bytes.

#[inline]
fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// `vc1_inv_trans_8x8_c`: the 8x8 inverse transform of `block` (row-major), in place.
pub(super) fn inv_trans_8x8(block: &mut [i16; 64]) {
    let mut temp = [0i16; 64];
    for i in 0..8 {
        let s = |k: usize| block[i + k] as i32;
        let t1 = 12 * (s(0) + s(32)) + 4;
        let t2 = 12 * (s(0) - s(32)) + 4;
        let t3 = 16 * s(16) + 6 * s(48);
        let t4 = 6 * s(16) - 16 * s(48);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        let t1 = 16 * s(8) + 15 * s(24) + 9 * s(40) + 4 * s(56);
        let t2 = 15 * s(8) - 4 * s(24) - 16 * s(40) - 9 * s(56);
        let t3 = 9 * s(8) - 16 * s(24) + 4 * s(40) + 15 * s(56);
        let t4 = 4 * s(8) - 9 * s(24) + 15 * s(40) - 16 * s(56);
        let mut d = |k: usize, v: i32| temp[i * 8 + k] = v as i16;
        d(0, (t5 + t1) >> 3);
        d(1, (t6 + t2) >> 3);
        d(2, (t7 + t3) >> 3);
        d(3, (t8 + t4) >> 3);
        d(4, (t8 - t4) >> 3);
        d(5, (t7 - t3) >> 3);
        d(6, (t6 - t2) >> 3);
        d(7, (t5 - t1) >> 3);
    }
    for i in 0..8 {
        let s = |k: usize| temp[i + k] as i32;
        let t1 = 12 * (s(0) + s(32)) + 64;
        let t2 = 12 * (s(0) - s(32)) + 64;
        let t3 = 16 * s(16) + 6 * s(48);
        let t4 = 6 * s(16) - 16 * s(48);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        let t1 = 16 * s(8) + 15 * s(24) + 9 * s(40) + 4 * s(56);
        let t2 = 15 * s(8) - 4 * s(24) - 16 * s(40) - 9 * s(56);
        let t3 = 9 * s(8) - 16 * s(24) + 4 * s(40) + 15 * s(56);
        let t4 = 4 * s(8) - 9 * s(24) + 15 * s(40) - 16 * s(56);
        let mut d = |k: usize, v: i32| block[i + k] = v as i16;
        d(0, (t5 + t1) >> 7);
        d(8, (t6 + t2) >> 7);
        d(16, (t7 + t3) >> 7);
        d(24, (t8 + t4) >> 7);
        d(32, (t8 - t4 + 1) >> 7);
        d(40, (t7 - t3 + 1) >> 7);
        d(48, (t6 - t2 + 1) >> 7);
        d(56, (t5 - t1 + 1) >> 7);
    }
}

/// `vc1_inv_trans_8x8_dc_c`: the 8x8 block whose only coefficient is the DC, added to `dst`.
pub(super) fn inv_trans_8x8_dc(dst: &mut [u8], pos: usize, stride: usize, block: &[i16]) {
    let mut dc = block[0] as i32;
    dc = (3 * dc + 1) >> 1;
    dc = (3 * dc + 16) >> 5;
    for y in 0..8 {
        for x in 0..8 {
            let p = &mut dst[pos + y * stride + x];
            *p = clip8(*p as i32 + dc);
        }
    }
}

/// `vc1_inv_trans_8x4_c`: two 8x4 transforms (the rows of `block` at `off`, 8 wide) added to `dst`.
pub(super) fn inv_trans_8x4(dst: &mut [u8], pos: usize, stride: usize, block: &mut [i16]) {
    for i in 0..4 {
        let b = i * 8;
        let s = |k: usize| block[b + k] as i32;
        let t1 = 12 * (s(0) + s(4)) + 4;
        let t2 = 12 * (s(0) - s(4)) + 4;
        let t3 = 16 * s(2) + 6 * s(6);
        let t4 = 6 * s(2) - 16 * s(6);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        let t1 = 16 * s(1) + 15 * s(3) + 9 * s(5) + 4 * s(7);
        let t2 = 15 * s(1) - 4 * s(3) - 16 * s(5) - 9 * s(7);
        let t3 = 9 * s(1) - 16 * s(3) + 4 * s(5) + 15 * s(7);
        let t4 = 4 * s(1) - 9 * s(3) + 15 * s(5) - 16 * s(7);
        let d = [(t5 + t1) >> 3, (t6 + t2) >> 3, (t7 + t3) >> 3, (t8 + t4) >> 3, (t8 - t4) >> 3, (t7 - t3) >> 3, (t6 - t2) >> 3, (t5 - t1) >> 3];
        for k in 0..8 {
            block[b + k] = d[k] as i16;
        }
    }
    for i in 0..8 {
        let s = |k: usize| block[i + k] as i32;
        let t1 = 17 * (s(0) + s(16)) + 64;
        let t2 = 17 * (s(0) - s(16)) + 64;
        let t3 = 22 * s(8) + 10 * s(24);
        let t4 = 22 * s(24) - 10 * s(8);
        let p = pos + i;
        let put = |dst: &mut [u8], r: usize, v: i32| {
            let q = &mut dst[p + r * stride];
            *q = clip8(*q as i32 + v);
        };
        put(dst, 0, (t1 + t3) >> 7);
        put(dst, 1, (t2 - t4) >> 7);
        put(dst, 2, (t2 + t4) >> 7);
        put(dst, 3, (t1 - t3) >> 7);
    }
}

/// `vc1_inv_trans_8x4_dc_c`.
pub(super) fn inv_trans_8x4_dc(dst: &mut [u8], pos: usize, stride: usize, block: &[i16]) {
    let mut dc = block[0] as i32;
    dc = (3 * dc + 1) >> 1;
    dc = (17 * dc + 64) >> 7;
    for y in 0..4 {
        for x in 0..8 {
            let p = &mut dst[pos + y * stride + x];
            *p = clip8(*p as i32 + dc);
        }
    }
}

/// `vc1_inv_trans_4x8_c`: a 4x8 transform of the 8-row block at `block` (rows 8 apart), added to `dst`.
pub(super) fn inv_trans_4x8(dst: &mut [u8], pos: usize, stride: usize, block: &mut [i16]) {
    for i in 0..8 {
        let b = i * 8;
        let s = |k: usize| block[b + k] as i32;
        let t1 = 17 * (s(0) + s(2)) + 4;
        let t2 = 17 * (s(0) - s(2)) + 4;
        let t3 = 22 * s(1) + 10 * s(3);
        let t4 = 22 * s(3) - 10 * s(1);
        let d = [(t1 + t3) >> 3, (t2 - t4) >> 3, (t2 + t4) >> 3, (t1 - t3) >> 3];
        for k in 0..4 {
            block[b + k] = d[k] as i16;
        }
    }
    for i in 0..4 {
        let s = |k: usize| block[i + k] as i32;
        let t1 = 12 * (s(0) + s(32)) + 64;
        let t2 = 12 * (s(0) - s(32)) + 64;
        let t3 = 16 * s(16) + 6 * s(48);
        let t4 = 6 * s(16) - 16 * s(48);
        let t5 = t1 + t3;
        let t6 = t2 + t4;
        let t7 = t2 - t4;
        let t8 = t1 - t3;
        let t1 = 16 * s(8) + 15 * s(24) + 9 * s(40) + 4 * s(56);
        let t2 = 15 * s(8) - 4 * s(24) - 16 * s(40) - 9 * s(56);
        let t3 = 9 * s(8) - 16 * s(24) + 4 * s(40) + 15 * s(56);
        let t4 = 4 * s(8) - 9 * s(24) + 15 * s(40) - 16 * s(56);
        let v = [
            (t5 + t1) >> 7,
            (t6 + t2) >> 7,
            (t7 + t3) >> 7,
            (t8 + t4) >> 7,
            (t8 - t4 + 1) >> 7,
            (t7 - t3 + 1) >> 7,
            (t6 - t2 + 1) >> 7,
            (t5 - t1 + 1) >> 7,
        ];
        for (r, &x) in v.iter().enumerate() {
            let q = &mut dst[pos + r * stride + i];
            *q = clip8(*q as i32 + x);
        }
    }
}

/// `vc1_inv_trans_4x8_dc_c`.
pub(super) fn inv_trans_4x8_dc(dst: &mut [u8], pos: usize, stride: usize, block: &[i16]) {
    let mut dc = block[0] as i32;
    dc = (17 * dc + 4) >> 3;
    dc = (12 * dc + 64) >> 7;
    for y in 0..8 {
        for x in 0..4 {
            let p = &mut dst[pos + y * stride + x];
            *p = clip8(*p as i32 + dc);
        }
    }
}

/// `vc1_inv_trans_4x4_c`: a 4x4 transform of the block at `block` (rows 8 apart), added to `dst`.
pub(super) fn inv_trans_4x4(dst: &mut [u8], pos: usize, stride: usize, block: &mut [i16]) {
    for i in 0..4 {
        let b = i * 8;
        let s = |k: usize| block[b + k] as i32;
        let t1 = 17 * (s(0) + s(2)) + 4;
        let t2 = 17 * (s(0) - s(2)) + 4;
        let t3 = 22 * s(1) + 10 * s(3);
        let t4 = 22 * s(3) - 10 * s(1);
        let d = [(t1 + t3) >> 3, (t2 - t4) >> 3, (t2 + t4) >> 3, (t1 - t3) >> 3];
        for k in 0..4 {
            block[b + k] = d[k] as i16;
        }
    }
    for i in 0..4 {
        let s = |k: usize| block[i + k] as i32;
        let t1 = 17 * (s(0) + s(16)) + 64;
        let t2 = 17 * (s(0) - s(16)) + 64;
        let t3 = 22 * s(8) + 10 * s(24);
        let t4 = 22 * s(24) - 10 * s(8);
        let v = [(t1 + t3) >> 7, (t2 - t4) >> 7, (t2 + t4) >> 7, (t1 - t3) >> 7];
        for (r, &x) in v.iter().enumerate() {
            let q = &mut dst[pos + r * stride + i];
            *q = clip8(*q as i32 + x);
        }
    }
}

/// `vc1_inv_trans_4x4_dc_c`.
pub(super) fn inv_trans_4x4_dc(dst: &mut [u8], pos: usize, stride: usize, block: &[i16]) {
    let mut dc = block[0] as i32;
    dc = (17 * dc + 4) >> 3;
    dc = (17 * dc + 64) >> 7;
    for y in 0..4 {
        for x in 0..4 {
            let p = &mut dst[pos + y * stride + x];
            *p = clip8(*p as i32 + dc);
        }
    }
}

/// `put_pixels_clamped` of an 8x8 block: the samples are the clipped values.
pub(super) fn put_pixels_clamped(block: &[i16; 64], dst: &mut [u8], pos: usize, stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            dst[pos + y * stride + x] = clip8(block[y * 8 + x] as i32);
        }
    }
}

/// `put_signed_pixels_clamped` of an 8x8 block: the samples are the clipped values plus 128.
pub(super) fn put_signed_pixels_clamped(block: &[i16; 64], dst: &mut [u8], pos: usize, stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            dst[pos + y * stride + x] = clip8(block[y * 8 + x] as i32 + 128);
        }
    }
}

/// `add_pixels_clamped` of an 8x8 block.
pub(super) fn add_pixels_clamped(block: &[i16; 64], dst: &mut [u8], pos: usize, stride: usize) {
    for y in 0..8 {
        for x in 0..8 {
            let p = &mut dst[pos + y * stride + x];
            *p = clip8(*p as i32 + block[y * 8 + x] as i32);
        }
    }
}

/// `vc1_v_s_overlap_c`: the smoothing of the bottom 8 columns of the block `top` (its rows 6 and 7)
/// with the top 8 values of `bottom` (its rows 0 and 1), per column. Both blocks are 8x8.
pub(super) fn v_s_overlap(top: &mut [i16; 64], bottom: &mut [i16; 64]) {
    let mut rnd1 = 4;
    let mut rnd2 = 3;
    for i in 0..8 {
        let a = top[48 + i] as i32;
        let b = top[56 + i] as i32;
        let c = bottom[i] as i32;
        let d = bottom[8 + i] as i32;
        let d1 = a - d;
        let d2 = a - d + b - c;
        top[48 + i] = (((a * 8) - d1 + rnd1) >> 3) as i16;
        top[56 + i] = (((b * 8) - d2 + rnd2) >> 3) as i16;
        bottom[i] = (((c * 8) + d2 + rnd1) >> 3) as i16;
        bottom[8 + i] = (((d * 8) + d1 + rnd2) >> 3) as i16;
        rnd2 = 7 - rnd2;
        rnd1 = 7 - rnd1;
    }
}

/// `vc1_h_s_overlap_c`: horizontal overlap smoothing of 8 rows of two blocks with arbitrary row
/// strides (`left_stride`, `right_stride`) and starting offsets (`loff`, `roff`).
#[allow(clippy::too_many_arguments)]
pub(super) fn h_s_overlap_strided(
    left: &mut [i16],
    loff: usize,
    right: &mut [i16],
    roff: usize,
    left_stride: usize,
    right_stride: usize,
    flags: u32,
) {
    let mut rnd1 = if flags & 2 != 0 { 3 } else { 4 };
    let mut rnd2 = 7 - rnd1;
    for i in 0..8 {
        let lp = loff + i * left_stride;
        let rp = roff + i * right_stride;
        let a = left[lp + 6] as i32;
        let b = left[lp + 7] as i32;
        let c = right[rp] as i32;
        let d = right[rp + 1] as i32;
        let d1 = a - d;
        let d2 = a - d + b - c;
        left[lp + 6] = (((a * 8) - d1 + rnd1) >> 3) as i16;
        left[lp + 7] = (((b * 8) - d2 + rnd2) >> 3) as i16;
        right[rp] = (((c * 8) + d2 + rnd1) >> 3) as i16;
        right[rp + 1] = (((d * 8) + d1 + rnd2) >> 3) as i16;
        if flags & 1 != 0 {
            rnd2 = 7 - rnd2;
            rnd1 = 7 - rnd1;
        }
    }
}

/// `vc1_h_s_overlap_c` with the 8-sample row stride of progressive blocks: the smoothing of the
/// right two columns of `left` with the left two of `right`, row by row.
pub(super) fn h_s_overlap(left: &mut [i16; 64], right: &mut [i16; 64], flags: u32) {
    h_s_overlap_strided(left, 0, right, 0, 8, 8, flags);
}

/// `vc1_filter_line`: one line of the in-loop filter across the edge between `src[-stride]` and
/// `src[0]`. Returns whether the filter was tested as applicable (its `a1`/`a2` decision).
fn filter_line(buf: &mut [u8], pos: usize, stride: usize, pq: i32) -> bool {
    let p = |k: isize| buf[(pos as isize + k * stride as isize) as usize] as i32;
    let mut a0 = (2 * (p(-2) - p(1)) - 5 * (p(-1) - p(0)) + 4) >> 3;
    let a0_sign = a0 >> 31;
    a0 = (a0 ^ a0_sign) - a0_sign;
    if a0 < pq {
        let a1 = ((2 * (p(-4) - p(-1)) - 5 * (p(-3) - p(-2)) + 4) >> 3).abs();
        let a2 = ((2 * (p(0) - p(3)) - 5 * (p(1) - p(2)) + 4) >> 3).abs();
        if a1 < a0 || a2 < a0 {
            let mut clip = p(-1) - p(0);
            let clip_sign = clip >> 31;
            clip = ((clip ^ clip_sign) - clip_sign) >> 1;
            if clip != 0 {
                let a3 = a1.min(a2);
                let mut d = (5 * (a0 - a3)) >> 3;
                if (a0_sign ^ clip_sign) != 0 {
                    d = d.min(clip);
                    d = (d ^ clip_sign) - clip_sign;
                    let i1 = (pos as isize - stride as isize) as usize;
                    buf[i1] = clip8(buf[i1] as i32 - d);
                    buf[pos] = clip8(buf[pos] as i32 + d);
                }
                return true;
            }
        }
    }
    false
}

/// `vc1_loop_filter`: the in-loop filter of `len` samples along an edge. `step` moves along the
/// edge and `stride` across it.
pub(super) fn loop_filter(buf: &mut [u8], pos: usize, step: usize, stride: usize, len: usize, pq: i32) {
    let mut p = pos;
    let mut i = 0;
    while i < len {
        let filt3 = filter_line(buf, p + 2 * step, stride, pq);
        if filt3 {
            filter_line(buf, p, stride, pq);
            filter_line(buf, p + step, stride, pq);
            filter_line(buf, p + 3 * step, stride, pq);
        }
        p += step * 4;
        i += 4;
    }
}

/// The 4-, 8- and 16-sample edge filters, vertical (`v`, across rows) and horizontal (`h`, across
/// columns) of `vc1dsp.c`.
pub(super) fn v_loop_filter(buf: &mut [u8], pos: usize, stride: usize, len: usize, pq: i32) {
    loop_filter(buf, pos, 1, stride, len, pq);
}

pub(super) fn h_loop_filter(buf: &mut [u8], pos: usize, stride: usize, len: usize, pq: i32) {
    loop_filter(buf, pos, stride, 1, len, pq);
}

/// The MSPEL filter taps of one output sample at `src` (stride `stride`) for the sub-sample
/// position `mode` (1 to 3), before the rounding and the shift: `t` is the tap sum.
fn mspel_taps(get: impl Fn(isize) -> i32, mode: u32) -> i32 {
    match mode {
        1 => -4 * get(-1) + 53 * get(0) + 18 * get(1) - 3 * get(2),
        2 => -get(-1) + 9 * get(0) + 9 * get(1) - get(2),
        3 => -3 * get(-1) + 18 * get(0) + 53 * get(1) - 4 * get(2),
        _ => 0,
    }
}

/// `vc1_mspel_filter`: the one-dimensional MSPEL filter with the rounding `r`.
fn mspel_filter(get: impl Fn(isize) -> i32, mode: u32, r: i32) -> i32 {
    match mode {
        0 => get(0),
        1 => (mspel_taps(&get, 1) + 32 - r) >> 6,
        2 => (mspel_taps(&get, 2) + 8 - r) >> 4,
        3 => (mspel_taps(&get, 3) + 32 - r) >> 6,
        _ => 0,
    }
}

/// `vc1_mspel_mc` / `vc1_mspel_mc_16`: the bicubic motion compensation of an `n`x`n` block (8 or
/// 16) from `src` (the sample at the integer position) to `dst`. `hmode` and `vmode` are the
/// quarter-sample fractions (0 to 3), `avg` averages with the existing `dst` samples.
#[allow(clippy::too_many_arguments)]
pub(super) fn mspel_mc(
    dst: &mut [u8],
    dpos: usize,
    dstride: usize,
    src: &[u8],
    spos: usize,
    sstride: usize,
    n: usize,
    hmode: u32,
    vmode: u32,
    rnd: i32,
    avg: bool,
) {
    let put = |dst: &mut [u8], idx: usize, v: i32| {
        dst[idx] = if avg {
            let a = dst[idx] as i32;
            ((a + clip8(v) as i32 + 1) >> 1) as u8
        } else {
            clip8(v)
        };
    };
    let at = |p: usize, k: isize| src[(p as isize + k) as usize] as i32;
    if vmode != 0 {
        if hmode != 0 {
            // vertical filter into a temporary of n + 3 columns per row, then the horizontal filter
            let shift_value = [0u32, 5, 1, 5];
            let shift = (shift_value[hmode as usize] + shift_value[vmode as usize]) >> 1;
            let r = (1 << (shift - 1)) + rnd - 1;
            let mut tmp = vec![0i32; (n + 3) * n];
            // the vertical filter reads the rows above and below each sample
            for j in 0..n {
                for i in 0..n + 3 {
                    let base = spos + j * sstride + i - 1;
                    let v = mspel_taps(|k| at(base, k * sstride as isize), vmode);
                    tmp[j * (n + 3) + i] = (v + r) >> shift;
                }
            }
            let r2 = 64 - rnd;
            for j in 0..n {
                for i in 0..n {
                    let t = &tmp[j * (n + 3)..];
                    // the horizontal taps of output i are centred on tmp[i + 1] (FFmpeg's tmp + 1)
                    let val = mspel_taps(|k| t[(i as isize + 1 + k) as usize], hmode);
                    put(dst, dpos + j * dstride + i, (val + r2) >> 7);
                }
            }
        } else {
            let r = 1 - rnd;
            for j in 0..n {
                for i in 0..n {
                    let base = spos + j * sstride + i;
                    let v = mspel_filter(|k| at(base, k * sstride as isize), vmode, r);
                    put(dst, dpos + j * dstride + i, v);
                }
            }
        }
    } else {
        for j in 0..n {
            for i in 0..n {
                let base = spos + j * sstride + i;
                let v = mspel_filter(|k| at(base, k), hmode, rnd);
                put(dst, dpos + j * dstride + i, v);
            }
        }
    }
}

/// The bilinear half-sample motion compensation (`hpeldsp`) of a `w`x`h` block: `dxy` bit 0 is a
/// horizontal half sample and bit 1 a vertical one. `rnd` selects the rounding of the averages.
/// With `avg`, the result is averaged into `dst` (rounding up).
#[allow(clippy::too_many_arguments)]
pub(super) fn hpel_mc(
    dst: &mut [u8],
    dpos: usize,
    dstride: usize,
    src: &[u8],
    spos: usize,
    sstride: usize,
    w: usize,
    h: usize,
    dxy: u32,
    rnd: bool,
    avg: bool,
) {
    for j in 0..h {
        for i in 0..w {
            let p = spos + j * sstride + i;
            let a = src[p] as u32;
            let b = src[p + 1] as u32;
            let c = src[p + sstride] as u32;
            let d = src[p + sstride + 1] as u32;
            let v = match (dxy & 3, rnd) {
                (0, _) => a,
                (1, true) => (a + b + 1) >> 1,
                (1, false) => (a + b) >> 1,
                (2, true) => (a + c + 1) >> 1,
                (2, false) => (a + c) >> 1,
                (_, true) => (a + b + c + d + 2) >> 2,
                (_, false) => (a + b + c + d + 1) >> 2,
            };
            let q = dpos + j * dstride + i;
            dst[q] = if avg { ((dst[q] as u32 + v + 1) >> 1) as u8 } else { v as u8 };
        }
    }
}

/// The bilinear chroma interpolator of 1/8-sample offsets (`x`, `y` in 0 to 7) for a `w`x`h` block.
/// `rnd` false is the VC-1 no-rounding variant (rounding offset 28 rather than 32).
#[allow(clippy::too_many_arguments)]
pub(super) fn chroma_mc(
    dst: &mut [u8],
    dpos: usize,
    dstride: usize,
    src: &[u8],
    spos: usize,
    sstride: usize,
    w: usize,
    h: usize,
    x: u32,
    y: u32,
    rnd: bool,
    avg: bool,
) {
    let (x, y) = (x as i32, y as i32);
    let a = (8 - x) * (8 - y);
    let b = x * (8 - y);
    let c = (8 - x) * y;
    let d = x * y;
    let off = if rnd { 32 } else { 32 - 4 };
    for j in 0..h {
        for i in 0..w {
            let p = spos + j * sstride + i;
            let s = |k: usize| src[k] as i32;
            let v = (a * s(p) + b * s(p + 1) + c * s(p + sstride) + d * s(p + sstride + 1) + off) >> 6;
            let q = dpos + j * dstride + i;
            dst[q] = if avg { ((dst[q] as i32 + v + 1) >> 1) as u8 } else { v as u8 };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_only_8x8_transform_is_flat_and_matches_the_dc_shortcut() {
        // full transform of a DC of 100: (1204>>3)=150, then (12*150+64)>>7 = 14 everywhere
        let mut full = [0i16; 64];
        full[0] = 100;
        inv_trans_8x8(&mut full);
        assert!(full.iter().all(|&v| v == 14));
        // the shortcut: (3*100+1)>>1 = 150, then (3*150+16)>>5 = 14
        let block = {
            let mut b = [0i16; 64];
            b[0] = 100;
            b
        };
        let mut dst = [128u8; 64];
        inv_trans_8x8_dc(&mut dst, 0, 8, &block);
        assert!(dst.iter().all(|&v| v == 142));
    }

    #[test]
    fn chroma_half_sample_rounds_up_and_no_rounding_rounds_down() {
        // 1/8 sample to the right: (32*10 + 32*13 + off) >> 6 with off 32 (rounding) or 28 (no rounding)
        let src = [10u8, 13, 10, 13, 10, 13, 10, 13, 10, 13, 10, 13, 10, 13, 10, 13, 10, 13];
        let mut d1 = [0u8; 8];
        chroma_mc(&mut d1, 0, 8, &src, 0, 9, 8, 1, 4, 0, true, false);
        assert_eq!(d1[0], 12);
        let mut d2 = [0u8; 8];
        chroma_mc(&mut d2, 0, 8, &src, 0, 9, 8, 1, 4, 0, false, false);
        assert_eq!(d2[0], 11);
    }
}
