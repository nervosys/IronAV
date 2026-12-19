//! Intra sample prediction (ITU-T H.264 8.3).

pub const V_PRED: u8 = 0;
pub const H_PRED: u8 = 1;
pub const DC_PRED: u8 = 2;
pub const DDL_PRED: u8 = 3;
pub const DDR_PRED: u8 = 4;
pub const VR_PRED: u8 = 5;
pub const HD_PRED: u8 = 6;
pub const VL_PRED: u8 = 7;
pub const HU_PRED: u8 = 8;

fn clip(v: i32, bd: u32) -> u16 {
    v.clamp(0, (1 << bd) - 1) as u16
}

/// Neighbouring samples of an NxN block. `top` holds 2N samples (the second half is the
/// above-right row, already substituted when it is unavailable), `left` N samples.
pub struct Edges {
    pub top: [i32; 16],
    pub left: [i32; 8],
    pub topleft: i32,
    pub have_top: bool,
    pub have_left: bool,
    pub have_topleft: bool,
}

/// Predicts a 4x4 or 8x8 block (`n` is 4 or 8) in one of the nine directional modes. Samples the
/// mode needs but the stream did not provide read as zero; callers reject those modes first.
pub fn predict_nxn(n: usize, mode: u8, e: &Edges, out: &mut [u16], bd: u32) {
    let t = |i: i32| -> i32 {
        if i < 0 {
            e.topleft
        } else {
            e.top[i as usize]
        }
    };
    let l = |j: i32| -> i32 {
        if j < 0 {
            e.topleft
        } else {
            e.left[j as usize]
        }
    };
    let ni = n as i32;
    match mode {
        V_PRED => {
            let mut row = [0u16; 8];
            for x in 0..n {
                row[x] = e.top[x] as u16;
            }
            for y in 0..n {
                out[y * n..y * n + n].copy_from_slice(&row[..n]);
            }
        }
        H_PRED => {
            for y in 0..n {
                out[y * n..y * n + n].fill(e.left[y] as u16);
            }
        }
        DC_PRED => {
            let shift = n.trailing_zeros();
            let v = match (e.have_top, e.have_left) {
                (true, true) => {
                    let st: i32 = e.top[..n].iter().sum();
                    let sl: i32 = e.left[..n].iter().sum();
                    (st + sl + ni) >> (shift + 1)
                }
                (false, true) => {
                    let sl: i32 = e.left[..n].iter().sum();
                    (sl + (ni >> 1)) >> shift
                }
                (true, false) => {
                    let st: i32 = e.top[..n].iter().sum();
                    (st + (ni >> 1)) >> shift
                }
                (false, false) => 1 << (bd - 1),
            };
            out[..n * n].fill(v as u16);
        }
        DDL_PRED => {
            let mut diag = [0u16; 16];
            for k in 0..2 * n - 2 {
                diag[k] = ((e.top[k] + 2 * e.top[k + 1] + e.top[k + 2] + 2) >> 2) as u16;
            }
            diag[2 * n - 2] = ((e.top[2 * n - 2] + 3 * e.top[2 * n - 1] + 2) >> 2) as u16;
            for y in 0..n {
                out[y * n..y * n + n].copy_from_slice(&diag[y..y + n]);
            }
        }
        DDR_PRED => {
            let mut edge = [0i32; 17];
            for j in 0..n {
                edge[n - 1 - j] = e.left[j];
            }
            edge[n] = e.topleft;
            for i in 0..n {
                edge[n + 1 + i] = e.top[i];
            }
            let mut filt = [0u16; 15];
            for k in 0..2 * n - 1 {
                filt[k] = ((edge[k] + 2 * edge[k + 1] + edge[k + 2] + 2) >> 2) as u16;
            }
            for y in 0..n {
                let start = n - 1 - y;
                out[y * n..y * n + n].copy_from_slice(&filt[start..start + n]);
            }
        }
        VL_PRED => {
            let mut ev = [0u16; 15];
            let mut od = [0u16; 14];
            let m = n + (n >> 1);
            for i in 0..m {
                ev[i] = ((e.top[i] + e.top[i + 1] + 1) >> 1) as u16;
            }
            for i in 0..m {
                od[i] = ((e.top[i] + 2 * e.top[i + 1] + e.top[i + 2] + 2) >> 2) as u16;
            }
            for y in 0..n {
                let k = y >> 1;
                if y & 1 == 0 {
                    out[y * n..y * n + n].copy_from_slice(&ev[k..k + n]);
                } else {
                    out[y * n..y * n + n].copy_from_slice(&od[k..k + n]);
                }
            }
        }
        VR_PRED => {
            for y in 0..ni {
                let row = &mut out[(y * ni) as usize..((y + 1) * ni) as usize];
                for x in 0..ni {
                    let z = 2 * x - y;
                    let v = if z >= 0 && z & 1 == 0 {
                        (t(x - (y >> 1) - 1) + t(x - (y >> 1)) + 1) >> 1
                    } else if z >= 0 {
                        (t(x - (y >> 1) - 2) + 2 * t(x - (y >> 1) - 1) + t(x - (y >> 1)) + 2) >> 2
                    } else if z == -1 {
                        (l(0) + 2 * e.topleft + t(0) + 2) >> 2
                    } else {
                        (l(y - 2 * x - 1) + 2 * l(y - 2 * x - 2) + l(y - 2 * x - 3) + 2) >> 2
                    };
                    row[x as usize] = v as u16;
                }
            }
        }
        HD_PRED => {
            for y in 0..ni {
                let row = &mut out[(y * ni) as usize..((y + 1) * ni) as usize];
                for x in 0..ni {
                    let z = 2 * y - x;
                    let v = if z >= 0 && z & 1 == 0 {
                        (l(y - (x >> 1) - 1) + l(y - (x >> 1)) + 1) >> 1
                    } else if z >= 0 {
                        (l(y - (x >> 1) - 2) + 2 * l(y - (x >> 1) - 1) + l(y - (x >> 1)) + 2) >> 2
                    } else if z == -1 {
                        (l(0) + 2 * e.topleft + t(0) + 2) >> 2
                    } else {
                        (t(x - 2 * y - 1) + 2 * t(x - 2 * y - 2) + t(x - 2 * y - 3) + 2) >> 2
                    };
                    row[x as usize] = v as u16;
                }
            }
        }
        _ => {
            // HU_PRED
            let edge = 2 * ni - 3;
            for y in 0..ni {
                let row = &mut out[(y * ni) as usize..((y + 1) * ni) as usize];
                for x in 0..ni {
                    let z = x + 2 * y;
                    let v = if z > edge {
                        l(ni - 1)
                    } else if z == edge {
                        (l(ni - 2) + 3 * l(ni - 1) + 2) >> 2
                    } else if z & 1 == 0 {
                        (l(y + (x >> 1)) + l(y + (x >> 1) + 1) + 1) >> 1
                    } else {
                        (l(y + (x >> 1)) + 2 * l(y + (x >> 1) + 1) + l(y + (x >> 1) + 2) + 2) >> 2
                    };
                    row[x as usize] = v as u16;
                }
            }
        }
    }
}

/// The reference-sample smoothing that precedes Intra 8x8 prediction (8.3.2.2.1).
pub fn filter_8x8_edges(e: &mut Edges) {
    let p = Edges { top: e.top, left: e.left, topleft: e.topleft, have_top: e.have_top, have_left: e.have_left, have_topleft: e.have_topleft };
    if p.have_top {
        e.top[0] = if p.have_topleft { (p.topleft + 2 * p.top[0] + p.top[1] + 2) >> 2 } else { (3 * p.top[0] + p.top[1] + 2) >> 2 };
        for x in 1..15 {
            e.top[x] = (p.top[x - 1] + 2 * p.top[x] + p.top[x + 1] + 2) >> 2;
        }
        e.top[15] = (p.top[14] + 3 * p.top[15] + 2) >> 2;
    }
    if p.have_topleft {
        e.topleft = if p.have_top && p.have_left {
            (p.top[0] + 2 * p.topleft + p.left[0] + 2) >> 2
        } else if p.have_top {
            (3 * p.topleft + p.top[0] + 2) >> 2
        } else if p.have_left {
            (3 * p.topleft + p.left[0] + 2) >> 2
        } else {
            p.topleft
        };
    }
    if p.have_left {
        e.left[0] = if p.have_topleft { (p.topleft + 2 * p.left[0] + p.left[1] + 2) >> 2 } else { (3 * p.left[0] + p.left[1] + 2) >> 2 };
        for y in 1..7 {
            e.left[y] = (p.left[y - 1] + 2 * p.left[y] + p.left[y + 1] + 2) >> 2;
        }
        e.left[7] = (p.left[6] + 3 * p.left[7] + 2) >> 2;
    }
}

/// Intra 16x16 (`n` = 16, luma) or chroma 8x8 (`n` = 8) prediction for the non-DC modes and the
/// whole-block DC. `mode` follows the Intra16x16 numbering: 0 vertical, 1 horizontal, 2 DC, 3 plane.
pub fn predict_16x16(mode: u8, top: &[i32; 16], left: &[i32; 16], topleft: i32, have_top: bool, have_left: bool, out: &mut [u16], bd: u32) {
    match mode {
        0 => {
            for y in 0..16 {
                for x in 0..16 {
                    out[y * 16 + x] = top[x] as u16;
                }
            }
        }
        1 => {
            for y in 0..16 {
                for x in 0..16 {
                    out[y * 16 + x] = left[y] as u16;
                }
            }
        }
        2 => {
            let st: i32 = top.iter().sum();
            let sl: i32 = left.iter().sum();
            let v = match (have_top, have_left) {
                (true, true) => (st + sl + 16) >> 5,
                (false, true) => (sl + 8) >> 4,
                (true, false) => (st + 8) >> 4,
                (false, false) => 1 << (bd - 1),
            };
            out[..256].fill(v as u16);
        }
        _ => {
            let tt = |i: i32| if i < 0 { topleft } else { top[i as usize] };
            let ll = |j: i32| if j < 0 { topleft } else { left[j as usize] };
            let mut h = 0;
            let mut v = 0;
            for k in 0..8 {
                h += (k + 1) * (tt(8 + k) - tt(6 - k));
                v += (k + 1) * (ll(8 + k) - ll(6 - k));
            }
            let a = 16 * (left[15] + top[15]);
            let b = (5 * h + 32) >> 6;
            let c = (5 * v + 32) >> 6;
            for y in 0..16 {
                for x in 0..16 {
                    out[y as usize * 16 + x as usize] = clip((a + b * (x - 7) + c * (y - 7) + 16) >> 5, bd);
                }
            }
        }
    }
}

/// Chroma prediction for one component of 8 samples across and `h` (8 or 16) down. `mode` follows
/// intra_chroma_pred_mode: 0 DC, 1 horizontal, 2 vertical, 3 plane.
#[allow(clippy::too_many_arguments)]
pub fn predict_chroma(mode: u8, top: &[i32; 8], left: &[i32; 16], topleft: i32, have_top: bool, have_left: bool, out: &mut [u16], bd: u32, h: usize) {
    match mode {
        0 => {
            for by in 0..h / 4 {
                for bx in 0..2 {
                    let st: i32 = top[bx * 4..bx * 4 + 4].iter().sum();
                    let sl: i32 = left[by * 4..by * 4 + 4].iter().sum();
                    let v = if (bx == 0 && by == 0) || (bx > 0 && by > 0) {
                        match (have_top, have_left) {
                            (true, true) => (st + sl + 4) >> 3,
                            (false, true) => (sl + 2) >> 2,
                            (true, false) => (st + 2) >> 2,
                            (false, false) => 1 << (bd - 1),
                        }
                    } else if bx > 0 {
                        // a block on the top row, right of the first, prefers the row above
                        if have_top {
                            (st + 2) >> 2
                        } else if have_left {
                            (sl + 2) >> 2
                        } else {
                            1 << (bd - 1)
                        }
                    } else if have_left {
                        // a block in the left column, below the first, prefers the column to its left
                        (sl + 2) >> 2
                    } else if have_top {
                        (st + 2) >> 2
                    } else {
                        1 << (bd - 1)
                    };
                    for y in 0..4 {
                        for x in 0..4 {
                            out[(by * 4 + y) * 8 + bx * 4 + x] = v as u16;
                        }
                    }
                }
            }
        }
        1 => {
            for y in 0..h {
                for x in 0..8 {
                    out[y * 8 + x] = left[y] as u16;
                }
            }
        }
        2 => {
            for y in 0..h {
                for x in 0..8 {
                    out[y * 8 + x] = top[x] as u16;
                }
            }
        }
        _ => {
            let yc = (h as i32 - 8) / 2;
            let tt = |i: i32| if i < 0 { topleft } else { top[i as usize] };
            let ll = |j: i32| if j < 0 { topleft } else { left[j as usize] };
            let mut hh = 0;
            let mut vv = 0;
            for k in 0..4 {
                hh += (k + 1) * (tt(4 + k) - tt(2 - k));
            }
            for k in 0..4 + yc {
                vv += (k + 1) * (ll(4 + yc + k) - ll(2 + yc - k));
            }
            let a = 16 * (left[h - 1] + top[7]);
            let b = (34 * hh + 32) >> 6;
            let c = ((if h == 16 { 5 } else { 34 }) * vv + 32) >> 6;
            for y in 0..h as i32 {
                for x in 0..8i32 {
                    out[y as usize * 8 + x as usize] = clip((a + b * (x - 3) + c * (y - 3 - yc) + 16) >> 5, bd);
                }
            }
        }
    }
}

/// Direct strided 8-bit 4x4 or 8x8 intra prediction (writes straight into destination plane).
pub fn predict_nxn_u8(n: usize, mode: u8, e: &Edges, dst: &mut [u8], stride: usize) {
    let t = |i: i32| -> i32 { if i < 0 { e.topleft } else { e.top[i as usize] } };
    let l = |j: i32| -> i32 { if j < 0 { e.topleft } else { e.left[j as usize] } };
    let ni = n as i32;
    match mode {
        V_PRED => {
            let mut row = [0u8; 8];
            for x in 0..n {
                row[x] = e.top[x] as u8;
            }
            for y in 0..n {
                dst[y * stride..y * stride + n].copy_from_slice(&row[..n]);
            }
        }
        H_PRED => {
            for y in 0..n {
                dst[y * stride..y * stride + n].fill(e.left[y] as u8);
            }
        }
        DC_PRED => {
            let shift = n.trailing_zeros();
            let v = match (e.have_top, e.have_left) {
                (true, true) => {
                    let st: i32 = e.top[..n].iter().sum();
                    let sl: i32 = e.left[..n].iter().sum();
                    (st + sl + ni) >> (shift + 1)
                }
                (false, true) => {
                    let sl: i32 = e.left[..n].iter().sum();
                    (sl + (ni >> 1)) >> shift
                }
                (true, false) => {
                    let st: i32 = e.top[..n].iter().sum();
                    (st + (ni >> 1)) >> shift
                }
                (false, false) => 128,
            } as u8;
            for y in 0..n {
                dst[y * stride..y * stride + n].fill(v);
            }
        }
        DDL_PRED => {
            let mut diag = [0u8; 16];
            for k in 0..2 * n - 2 {
                diag[k] = ((e.top[k] + 2 * e.top[k + 1] + e.top[k + 2] + 2) >> 2) as u8;
            }
            diag[2 * n - 2] = ((e.top[2 * n - 2] + 3 * e.top[2 * n - 1] + 2) >> 2) as u8;
            for y in 0..n {
                dst[y * stride..y * stride + n].copy_from_slice(&diag[y..y + n]);
            }
        }
        DDR_PRED => {
            let mut edge = [0i32; 17];
            for j in 0..n {
                edge[n - 1 - j] = e.left[j];
            }
            edge[n] = e.topleft;
            for i in 0..n {
                edge[n + 1 + i] = e.top[i];
            }
            let mut filt = [0u8; 15];
            for k in 0..2 * n - 1 {
                filt[k] = ((edge[k] + 2 * edge[k + 1] + edge[k + 2] + 2) >> 2) as u8;
            }
            for y in 0..n {
                let start = n - 1 - y;
                dst[y * stride..y * stride + n].copy_from_slice(&filt[start..start + n]);
            }
        }
        VL_PRED => {
            let mut ev = [0u8; 15];
            let mut od = [0u8; 14];
            let m = n + (n >> 1);
            for i in 0..m {
                ev[i] = ((e.top[i] + e.top[i + 1] + 1) >> 1) as u8;
            }
            for i in 0..m {
                od[i] = ((e.top[i] + 2 * e.top[i + 1] + e.top[i + 2] + 2) >> 2) as u8;
            }
            for y in 0..n {
                let k = y >> 1;
                if y & 1 == 0 {
                    dst[y * stride..y * stride + n].copy_from_slice(&ev[k..k + n]);
                } else {
                    dst[y * stride..y * stride + n].copy_from_slice(&od[k..k + n]);
                }
            }
        }
        VR_PRED => {
            for y in 0..ni {
                let row = &mut dst[y as usize * stride..y as usize * stride + n];
                for x in 0..ni {
                    let z = 2 * x - y;
                    let v = if z >= 0 && z & 1 == 0 {
                        (t(x - (y >> 1) - 1) + t(x - (y >> 1)) + 1) >> 1
                    } else if z >= 0 {
                        (t(x - (y >> 1) - 2) + 2 * t(x - (y >> 1) - 1) + t(x - (y >> 1)) + 2) >> 2
                    } else if z == -1 {
                        (l(0) + 2 * e.topleft + t(0) + 2) >> 2
                    } else {
                        (l(y - 2 * x - 1) + 2 * l(y - 2 * x - 2) + l(y - 2 * x - 3) + 2) >> 2
                    };
                    row[x as usize] = v as u8;
                }
            }
        }
        HD_PRED => {
            for y in 0..ni {
                let row = &mut dst[y as usize * stride..y as usize * stride + n];
                for x in 0..ni {
                    let z = 2 * y - x;
                    let v = if z >= 0 && z & 1 == 0 {
                        (l(y - (x >> 1) - 1) + l(y - (x >> 1)) + 1) >> 1
                    } else if z >= 0 {
                        (l(y - (x >> 1) - 2) + 2 * l(y - (x >> 1) - 1) + l(y - (x >> 1)) + 2) >> 2
                    } else if z == -1 {
                        (l(0) + 2 * e.topleft + t(0) + 2) >> 2
                    } else {
                        (t(x - 2 * y - 1) + 2 * t(x - 2 * y - 2) + t(x - 2 * y - 3) + 2) >> 2
                    };
                    row[x as usize] = v as u8;
                }
            }
        }
        _ => {
            let edge = 2 * ni - 3;
            for y in 0..ni {
                let row = &mut dst[y as usize * stride..y as usize * stride + n];
                for x in 0..ni {
                    let z = x + 2 * y;
                    let v = if z > edge {
                        l(ni - 1)
                    } else if z == edge {
                        (l(ni - 2) + 3 * l(ni - 1) + 2) >> 2
                    } else if z & 1 == 0 {
                        (l(y + (x >> 1)) + l(y + (x >> 1) + 1) + 1) >> 1
                    } else {
                        (l(y + (x >> 1)) + 2 * l(y + (x >> 1) + 1) + l(y + (x >> 1) + 2) + 2) >> 2
                    };
                    row[x as usize] = v as u8;
                }
            }
        }
    }
}

/// Direct strided 8-bit Intra 16x16 prediction.
#[allow(clippy::too_many_arguments)]
pub fn predict_16x16_u8(mode: u8, top: &[i32; 16], left: &[i32; 16], topleft: i32, have_top: bool, have_left: bool, dst: &mut [u8], stride: usize) {
    match mode {
        0 => {
            let mut row = [0u8; 16];
            for x in 0..16 {
                row[x] = top[x] as u8;
            }
            for y in 0..16 {
                dst[y * stride..y * stride + 16].copy_from_slice(&row);
            }
        }
        1 => {
            for y in 0..16 {
                dst[y * stride..y * stride + 16].fill(left[y] as u8);
            }
        }
        2 => {
            let st: i32 = top.iter().sum();
            let sl: i32 = left.iter().sum();
            let v = match (have_top, have_left) {
                (true, true) => (st + sl + 16) >> 5,
                (false, true) => (sl + 8) >> 4,
                (true, false) => (st + 8) >> 4,
                (false, false) => 128,
            } as u8;
            for y in 0..16 {
                dst[y * stride..y * stride + 16].fill(v);
            }
        }
        _ => {
            let tt = |i: i32| if i < 0 { topleft } else { top[i as usize] };
            let ll = |j: i32| if j < 0 { topleft } else { left[j as usize] };
            let mut h = 0;
            let mut v = 0;
            for k in 0..8 {
                h += (k + 1) * (tt(8 + k) - tt(6 - k));
                v += (k + 1) * (ll(8 + k) - ll(6 - k));
            }
            let a = 16 * (left[15] + top[15]);
            let b = (5 * h + 32) >> 6;
            let c = (5 * v + 32) >> 6;
            for y in 0..16 {
                let row = &mut dst[y as usize * stride..y as usize * stride + 16];
                let base = a + c * (y - 7) + 16;
                for x in 0..16 {
                    row[x as usize] = ((base + b * (x - 7)) >> 5).clamp(0, 255) as u8;
                }
            }
        }
    }
}

/// Direct strided 8-bit chroma prediction (`8 x h`, where `h` is 8 or 16).
#[allow(clippy::too_many_arguments)]
pub fn predict_chroma_u8(mode: u8, top: &[i32; 8], left: &[i32; 16], topleft: i32, have_top: bool, have_left: bool, dst: &mut [u8], stride: usize, h: usize) {
    match mode {
        0 => {
            for by in 0..h / 4 {
                for bx in 0..2 {
                    let st: i32 = top[bx * 4..bx * 4 + 4].iter().sum();
                    let sl: i32 = left[by * 4..by * 4 + 4].iter().sum();
                    let v = if (bx == 0 && by == 0) || (bx > 0 && by > 0) {
                        match (have_top, have_left) {
                            (true, true) => (st + sl + 4) >> 3,
                            (false, true) => (sl + 2) >> 2,
                            (true, false) => (st + 2) >> 2,
                            (false, false) => 128,
                        }
                    } else if bx > 0 {
                        if have_top { (st + 2) >> 2 } else if have_left { (sl + 2) >> 2 } else { 128 }
                    } else if have_left {
                        (sl + 2) >> 2
                    } else if have_top {
                        (st + 2) >> 2
                    } else {
                        128
                    } as u8;
                    for y in 0..4 {
                        let o = (by * 4 + y) * stride + bx * 4;
                        dst[o..o + 4].fill(v);
                    }
                }
            }
        }
        1 => {
            for y in 0..h {
                dst[y * stride..y * stride + 8].fill(left[y] as u8);
            }
        }
        2 => {
            let mut row = [0u8; 8];
            for x in 0..8 {
                row[x] = top[x] as u8;
            }
            for y in 0..h {
                dst[y * stride..y * stride + 8].copy_from_slice(&row);
            }
        }
        _ => {
            let yc = (h as i32 - 8) / 2;
            let tt = |i: i32| if i < 0 { topleft } else { top[i as usize] };
            let ll = |j: i32| if j < 0 { topleft } else { left[j as usize] };
            let mut hh = 0;
            let mut vv = 0;
            for k in 0..4 {
                hh += (k + 1) * (tt(4 + k) - tt(2 - k));
            }
            for k in 0..4 + yc {
                vv += (k + 1) * (ll(4 + yc + k) - ll(2 + yc - k));
            }
            let a = 16 * (left[h - 1] + top[7]);
            let b = (34 * hh + 32) >> 6;
            let c = ((if h == 16 { 5 } else { 34 }) * vv + 32) >> 6;
            for y in 0..h as i32 {
                let row = &mut dst[y as usize * stride..y as usize * stride + 8];
                let base = a + c * (y - 3 - yc) + 16;
                for x in 0..8i32 {
                    row[x as usize] = ((base + b * (x - 3)) >> 5).clamp(0, 255) as u8;
                }
            }
        }
    }
}
