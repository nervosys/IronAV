//! The overlap smoothing and the in-loop filter of the progressive profiles (`ff_vc1_i_overlap_filter`,
//! `ff_vc1_i_loop_filter` of FFmpeg's `vc1_loopfilter.c`).

use super::dsp::*;
use super::{Mbs, Picture, Vc1};

/// A block of the store: (macroblock index, slot).
type Slot = (usize, usize);

/// Applies `f` to two blocks of the store (the two must be different slots).
fn pair(m: &mut Mbs, a: Slot, b: Slot, f: impl FnOnce(&mut [i16; 64], &mut [i16; 64])) {
    let mut x = m.blocks[a.0][a.1];
    let mut y = m.blocks[b.0][b.1];
    f(&mut x, &mut y);
    m.blocks[a.0][a.1] = x;
    m.blocks[b.0][b.1] = y;
}

/// The vertical overlap (`vc1_v_overlap_filter`) of the blocks of macroblock `bot` with those of
/// the macroblock `top` above it, for the block number `i` (a slot number).
fn v_case(m: &mut Mbs, top: usize, bot: usize, i: usize) {
    match i {
        0 => pair(m, (top, 1), (bot, 0), v_s_overlap),
        1 => pair(m, (top, 3), (bot, 2), v_s_overlap),
        2 => pair(m, (bot, 0), (bot, 1), v_s_overlap),
        3 => pair(m, (bot, 2), (bot, 3), v_s_overlap),
        _ => pair(m, (top, i), (bot, i), v_s_overlap),
    }
}

/// Horizontal overlap smoothing (`vc1_h_overlap_filter`) of block `i` of macroblock `cur` with
/// `left` (same as `cur` when `x == 0`), taking `left_fieldtx` and `right_fieldtx` for interlaced
/// frame pictures.
fn h_overlap_block(m: &mut Mbs, left: usize, cur: usize, left_ftx: bool, right_ftx: bool, i: usize) {
    match i {
        0 => {
            if left_ftx != right_ftx {
                let mut lb = [0i16; 128];
                lb[..64].copy_from_slice(&m.blocks[left][2]);
                lb[64..].copy_from_slice(&m.blocks[left][3]);
                let mut rb = [0i16; 128];
                rb[..64].copy_from_slice(&m.blocks[cur][0]);
                rb[64..].copy_from_slice(&m.blocks[cur][1]);
                let ls = if left_ftx { 8 } else { 16 };
                let rs = if right_ftx { 8 } else { 16 };
                h_s_overlap_strided(&mut lb, 0, &mut rb, 0, ls, rs, 0);
                m.blocks[left][2].copy_from_slice(&lb[..64]);
                m.blocks[left][3].copy_from_slice(&lb[64..]);
                m.blocks[cur][0].copy_from_slice(&rb[..64]);
                m.blocks[cur][1].copy_from_slice(&rb[64..]);
            } else {
                let flags = if left_ftx { 0 } else { 1 };
                pair(m, (left, 2), (cur, 0), |l, r| h_s_overlap(l, r, flags));
            }
        }
        1 => {
            let flags = if right_ftx { 0 } else { 1 };
            pair(m, (cur, 0), (cur, 2), |l, r| h_s_overlap(l, r, flags));
        }
        2 => {
            if left_ftx != right_ftx {
                let mut lb = [0i16; 128];
                lb[..64].copy_from_slice(&m.blocks[left][2]);
                lb[64..].copy_from_slice(&m.blocks[left][3]);
                let mut rb = [0i16; 128];
                rb[..64].copy_from_slice(&m.blocks[cur][0]);
                rb[64..].copy_from_slice(&m.blocks[cur][1]);
                let (loff, ls) = if !left_ftx && right_ftx { (8, 16) } else { (64, 8) };
                let (roff, rs) = if left_ftx && !right_ftx { (8, 16) } else { (64, 8) };
                h_s_overlap_strided(&mut lb, loff, &mut rb, roff, ls, rs, 2);
                m.blocks[left][2].copy_from_slice(&lb[..64]);
                m.blocks[left][3].copy_from_slice(&lb[64..]);
                m.blocks[cur][0].copy_from_slice(&rb[..64]);
                m.blocks[cur][1].copy_from_slice(&rb[64..]);
            } else {
                let flags = if left_ftx { 2 } else { 1 };
                pair(m, (left, 3), (cur, 1), |l, r| h_s_overlap(l, r, flags));
            }
        }
        3 => {
            let flags = if right_ftx { 2 } else { 1 };
            pair(m, (cur, 1), (cur, 3), |l, r| h_s_overlap(l, r, flags));
        }
        _ => pair(m, (left, i), (cur, i), |l, r| h_s_overlap(l, r, 1)),
    }
}

/// The overlap smoothing of the intra macroblock at (`x`, `y`), stored as `cur` (`ff_vc1_i_overlap_filter`).
/// The order is FFmpeg's: the horizontal smoothing of the macroblock with its left neighbour, then the
/// vertical smoothing of the left neighbour with its upper neighbours, and on the last column the
/// vertical smoothing of the macroblock itself. `pq9` smooths every edge (the Simple and Main
/// profiles, and an Advanced picture with pq >= 9). Otherwise the edges are smoothed as the overlap
/// control of an Advanced intra picture asks: `cond` is (CONDOVER_ALL, the OVERFLAGS plane).
/// For interlaced frame pictures (`fieldtx` is `Some`), only horizontal smoothing runs.
#[allow(clippy::too_many_arguments)]
pub(super) fn i_overlap_filter(m: &mut Mbs, x: usize, y: usize, cur: usize, pq9: bool, cond: Option<(bool, &[u8])>, fieldtx: Option<&[u8]>) {
    let mb_w = m.mb_w;
    let left = if x > 0 { Some(cur - 1) } else { None };
    let last = x == mb_w - 1;
    let all = cond.is_some_and(|c| c.0);
    let flags = cond.map(|c| c.1);
    // the overflag of a macroblock (the flags only matter with an OVERFLAGS plane)
    let of = |mb: usize| flags.is_some_and(|f| f[mb] != 0);
    let left_ftx = fieldtx.is_some_and(|f| x > 0 && f[cur - 1] != 0);
    let right_ftx = fieldtx.is_some_and(|f| f[cur] != 0);

    // horizontal smoothing (`vc1_h_overlap_filter`), for block numbers with the left neighbour
    // for the cases 0, 2, 4 and 5, and within the macroblock for 1 and 3
    for i in 0..6 {
        if x == 0 && (i & 5) != 1 {
            continue;
        }
        let gate = pq9 || all || (of(cur) && ((i & 5) == 1 || left.is_some_and(of)));
        if !gate {
            continue;
        }
        h_overlap_block(m, left.unwrap_or(cur), cur, left_ftx, right_ftx, i);
    }

    if fieldtx.is_some() {
        return;
    }

    // vertical smoothing (`vc1_v_overlap_filter`): the left neighbour with its upper neighbours,
    // then (last column) the macroblock itself with its upper neighbour
    let first = y == 0;
    for i in 0..6 {
        if first && (i & 2) == 0 {
            continue;
        }
        if let Some(l) = left {
            let top = if first { l } else { l - mb_w };
            if pq9 || all || (of(l) && ((i & 2) != 0 || of(top))) {
                v_case(m, top, l, i);
            }
        }
        if last {
            let top = if first { cur } else { cur - mb_w };
            if pq9 || all || (of(cur) && ((i & 2) != 0 || of(top))) {
                v_case(m, top, cur, i);
            }
        }
    }
}

/// The in-loop filter of an intra picture (and of the blocks of a picture after the overlap
/// smoothing): every horizontal edge over the whole picture, then every vertical edge. The
/// horizontal edges are the top edges of the macroblocks below the first row and the internal edge
/// at row 8 of luma; the vertical edges are the left edges of the macroblocks right of the first
/// column and the internal edge at column 8 of luma. Chroma has the macroblock edges only.
pub(super) fn i_loop_filter(cur: &mut Picture, m: &Mbs, v: &Vc1, slice_top: &[bool]) {
    // FFmpeg's order (`vc1_i_loop_filter`): within a macroblock the vertical-direction edges run
    // before the horizontal ones, and the horizontal edges of a row run after the vertical edges
    // of the next row (its top edge included), so the row's vertical pass is done first.
    let pq = v.pq as i32;
    let ys = m.mb_w * 16;
    let cs = m.mb_w * 8;
    let intfr = v.fcm == super::field::FCM_FRAME;
    let v_row = |cur: &mut Picture, r: usize| {
        for c in 0..m.mb_w {
            let (lx, ly) = (c * 16, r * 16);
            let (cx, cy) = (c * 8, r * 8);
            if intfr {
                let ftx = v.fieldtx_plane[r * m.mb_w + c] != 0;
                if r != 0 && !slice_top[r] {
                    v_loop_filter(&mut cur.y, ly * ys + lx, 2 * ys, 16, pq);
                    v_loop_filter(&mut cur.y, (ly + 1) * ys + lx, 2 * ys, 16, pq);
                    v_loop_filter(&mut cur.u, cy * cs + cx, 2 * cs, 8, pq);
                    v_loop_filter(&mut cur.u, (cy + 1) * cs + cx, 2 * cs, 8, pq);
                    v_loop_filter(&mut cur.v, cy * cs + cx, 2 * cs, 8, pq);
                    v_loop_filter(&mut cur.v, (cy + 1) * cs + cx, 2 * cs, 8, pq);
                }
                if !ftx {
                    v_loop_filter(&mut cur.y, (ly + 8) * ys + lx, 2 * ys, 16, pq);
                    v_loop_filter(&mut cur.y, (ly + 9) * ys + lx, 2 * ys, 16, pq);
                }
            } else {
                // the top edge of a slice's first row is not filtered (FFmpeg's TOP_EDGE)
                if r != 0 && !slice_top[r] {
                    v_loop_filter(&mut cur.y, ly * ys + lx, ys, 16, pq);
                    v_loop_filter(&mut cur.u, cy * cs + cx, cs, 8, pq);
                    v_loop_filter(&mut cur.v, cy * cs + cx, cs, 8, pq);
                }
                v_loop_filter(&mut cur.y, (ly + 8) * ys + lx, ys, 16, pq);
            }
        }
    };
    let h_row = |cur: &mut Picture, r: usize| {
        for c in 0..m.mb_w {
            let (lx, ly) = (c * 16, r * 16);
            let (cx, cy) = (c * 8, r * 8);
            if intfr {
                if c != 0 {
                    h_loop_filter(&mut cur.y, ly * ys + lx, 2 * ys, 8, pq);
                    h_loop_filter(&mut cur.y, (ly + 1) * ys + lx, 2 * ys, 8, pq);
                    h_loop_filter(&mut cur.u, cy * cs + cx, 2 * cs, 4, pq);
                    h_loop_filter(&mut cur.u, (cy + 1) * cs + cx, 2 * cs, 4, pq);
                    h_loop_filter(&mut cur.v, cy * cs + cx, 2 * cs, 4, pq);
                    h_loop_filter(&mut cur.v, (cy + 1) * cs + cx, 2 * cs, 4, pq);
                }
                h_loop_filter(&mut cur.y, ly * ys + lx + 8, 2 * ys, 8, pq);
                h_loop_filter(&mut cur.y, (ly + 1) * ys + lx + 8, 2 * ys, 8, pq);
            } else {
                if c != 0 {
                    h_loop_filter(&mut cur.y, ly * ys + lx, ys, 16, pq);
                    h_loop_filter(&mut cur.u, cy * cs + cx, cs, 8, pq);
                    h_loop_filter(&mut cur.v, cy * cs + cx, cs, 8, pq);
                }
                h_loop_filter(&mut cur.y, ly * ys + lx + 8, ys, 16, pq);
            }
        }
    };
    for r in 0..m.mb_h {
        v_row(cur, r);
        if r > 0 {
            h_row(cur, r - 1);
        }
    }
    if m.mb_h > 0 {
        h_row(cur, m.mb_h - 1);
    }
}

/// The in-loop filter of a B field (`ff_vc1_b_intfi_loop_filter`) over the whole picture, in FFmpeg's
/// order: the macroblocks of a row run their horizontal-edge pass one row behind (the row above's
/// top edge included), and their vertical-edge pass one column behind. Every 8x8 block edge is
/// filtered (the right edge of the last column is not), and the 4x4 edges of the transformed blocks
/// by their coded pattern; the pattern of an intra macroblock is zero.
pub(super) fn b_loop_filter(cur: &mut Picture, m: &Mbs, v: &Vc1) {
    let (last_r, last_c) = (m.mb_h - 1, m.mb_w - 1);
    for r in 0..m.mb_h {
        for c in 0..m.mb_w {
            if r > 0 {
                b_v_mb(cur, m, v, c, r - 1, false);
            }
            if r == last_r {
                b_v_mb(cur, m, v, c, r, true);
            }
            if r > 0 && c > 0 {
                b_h_mb(cur, m, v, c - 1, r - 1, false);
            }
            if r > 0 && c == last_c {
                b_h_mb(cur, m, v, c, r - 1, true);
            }
            if r == last_r && c > 0 {
                b_h_mb(cur, m, v, c - 1, r, false);
            }
            if r == last_r && c == last_c {
                b_h_mb(cur, m, v, c, r, true);
            }
        }
    }
}

/// The plane buffer of block `i` of a macroblock (0 to 3 luma, 4 and 5 the chroma planes) and the
/// position of the block's top-left sample, with the plane's stride.
fn b_block<'a>(cur: &'a mut Picture, m: &Mbs, c: usize, r: usize, i: usize) -> (&'a mut Vec<u8>, usize, usize) {
    let (ys, cs) = (m.mb_w * 16, m.mb_w * 8);
    if i < 4 {
        (&mut cur.y, r * 16 * ys + c * 16 + (i & 2) * 4 * ys + (i & 1) * 8, ys)
    } else {
        let buf = if i == 4 { &mut cur.u } else { &mut cur.v };
        (buf, r * 8 * cs + c * 8, cs)
    }
}

/// The horizontal-edge pass of macroblock (`c`, `r`) of a B field (`vc1_b_v_intfi_loop_filter`): the
/// edge below each block (the bottom edges of a picture's last row are left, `bottom`), then the 4x4
/// edge of a transformed block.
fn b_v_mb(cur: &mut Picture, m: &Mbs, v: &Vc1, c: usize, r: usize, bottom: bool) {
    let pq = v.pq as i32;
    let pos = m.mb_pos(c as isize, r as isize);
    let (cbp, ttb) = (m.cbp[pos], m.ttblk[pos]);
    for i in 0..6 {
        let (buf, dst, lin) = b_block(cur, m, c, r, i);
        if !bottom || i < 2 {
            v_loop_filter(buf, dst + 8 * lin, lin, 8, pq);
        }
        let tt = (ttb >> (i * 4)) & 0xf;
        if tt == TT_4X4 || tt == TT_8X4 {
            let bc = cbp >> (i * 4);
            let idx = (bc | (bc >> 2)) & 3;
            if idx & 1 != 0 {
                v_loop_filter(buf, dst + 4 * lin + 4, lin, 4, pq);
            }
            if idx & 2 != 0 {
                v_loop_filter(buf, dst + 4 * lin, lin, 4, pq);
            }
        }
    }
}

/// The vertical-edge pass of macroblock (`c`, `r`) of a B field (`vc1_b_h_intfi_loop_filter`): the edge
/// at the right of each block (the right edge of the last column, `right`, is left), then the 4x4
/// edges of a transformed block.
fn b_h_mb(cur: &mut Picture, m: &Mbs, v: &Vc1, c: usize, r: usize, right: bool) {
    let pq = v.pq as i32;
    let pos = m.mb_pos(c as isize, r as isize);
    let (cbp, ttb) = (m.cbp[pos], m.ttblk[pos]);
    for i in 0..6 {
        let (buf, dst, lin) = b_block(cur, m, c, r, i);
        if !right || (i & 5) == 0 {
            h_loop_filter(buf, dst + 8, lin, 8, pq);
        }
        let tt = (ttb >> (i * 4)) & 0xf;
        if tt == TT_4X4 || tt == TT_4X8 {
            let bc = cbp >> (i * 4);
            let idx = (bc | (bc >> 1)) & 5;
            if idx & 1 != 0 {
                h_loop_filter(buf, dst + 4 * lin + 4, lin, 4, pq);
            }
            if idx & 4 != 0 {
                h_loop_filter(buf, dst + 4, lin, 4, pq);
            }
        }
    }
}

/// The overlap smoothing of the intra blocks of a P picture at macroblock (`x`, `y`)
/// (`ff_vc1_p_overlap_filter`): a neighbouring block takes part only when it is intra as well.
/// The blocks are the stored intra blocks; the order is FFmpeg's: the horizontal smoothing, then
/// the vertical smoothing with the left and upper neighbours (horizontal only for interlaced frame
/// pictures, when `fieldtx` is `Some`).
pub(super) fn p_overlap_filter(m: &mut Mbs, x: usize, y: usize, fieldtx: Option<&[u8]>) {
    let mb_w = m.mb_w;
    let cur = y * mb_w + x;
    let idx = m.block_index(x, y);
    let first = y == 0;
    let last_col = x == mb_w - 1;
    let left = if x > 0 { Some(cur - 1) } else { None };
    let wraps = [m.b8, m.b8, m.b8, m.b8, m.mb_stride, m.mb_stride];
    let left_ftx = fieldtx.is_some_and(|f| x > 0 && f[cur - 1] != 0);
    let right_ftx = fieldtx.is_some_and(|f| f[cur] != 0);

    for i in 0..6 {
        if x == 0 && (i & 5) != 1 {
            continue;
        }
        if m.mb_type[idx[i]] != 0 && m.mb_type[idx[i] - 1] != 0 {
            h_overlap_block(m, left.unwrap_or(cur), cur, left_ftx, right_ftx, i);
        }
    }

    if fieldtx.is_some() {
        return;
    }

    for i in 0..6 {
        if first && (i & 2) == 0 {
            continue;
        }
        let sub = (i > 3) as usize;
        if let Some(l) = left {
            if m.mb_type[idx[i] + sub - 2] != 0 && m.mb_type[idx[i] + sub - wraps[i] - 2] != 0 {
                let top = if first { l } else { l - mb_w };
                v_case(m, top, l, i);
            }
        }
        if last_col && m.mb_type[idx[i]] != 0 && m.mb_type[idx[i] - wraps[i]] != 0 {
            let top = if first { cur } else { cur - mb_w };
            v_case(m, top, cur, i);
        }
    }
}

/// The plane of block `b` of macroblock (`r`, `c`): 0 luma, 1 U, 2 V; its first sample, and the
/// stride of the plane. Luma blocks are the 8x8 quadrants, chroma blocks the 8x8 chroma blocks.
fn block_pos(m: &Mbs, r: usize, c: usize, b: usize) -> (usize, usize, usize) {
    if b < 4 {
        let (ys, x0, y0) = (m.mb_w * 16, c * 16 + (b & 1) * 8, r * 16 + (b >> 1) * 8);
        (0, y0 * ys + x0, ys)
    } else {
        let cs = m.mb_w * 8;
        (b - 3, r * 8 * cs + c * 8, cs)
    }
}

/// The transform types as the block layer stores them (`TransformTypes`).
const TT_8X4: u32 = 3;
const TT_4X8: u32 = 6;
const TT_4X4: u32 = 7;

/// The edges across the horizontal boundaries of block `b` of macroblock (`r`, `c`)
/// (`vc1_p_v_loop_filter`): the edge at the bottom of the upper blocks, or the macroblock's bottom
/// edge (which the next row's macroblock would otherwise own), then the 4x4 transform edges.
#[allow(clippy::too_many_arguments)]
fn p_v_block(cur: &mut Picture, m: &Mbs, r: usize, c: usize, b: usize, pq: i32, slice_bottom: bool, field: bool) {
    let pos = m.mb_pos(c as isize, r as isize);
    let below = m.mb_pos(c as isize, r as isize + 1);
    let (plane, dst, lin) = block_pos(m, r, c, b);
    let Picture { y, u, v, mv, .. } = cur;
    let buf: &mut Vec<u8> = match plane {
        0 => y,
        1 => u,
        _ => v,
    };
    let mvg = &mv[0];
    let top_cbp = m.cbp[pos] >> (b * 4);
    let tt = (m.ttblk[pos] >> (b * 4)) & 0xf;
    if !slice_bottom || b < 2 {
        let top_intra = (m.is_intra[pos] >> b) & 1 != 0;
        let i = m.block_index(c, r);
        // the block below: in this macroblock, the next row's, or the next row's chroma block
        let (bot_intra, bot_cbp, mv_top, mv_bot, other) = if b < 2 {
            ((m.is_intra[pos] >> (b + 2)) & 1 != 0, m.cbp[pos] >> ((b + 2) * 4), mvg[i[b]], mvg[i[b + 2]], i[b + 2])
        } else if b < 4 {
            ((m.is_intra[below] >> (b - 2)) & 1 != 0, m.cbp[below] >> ((b - 2) * 4), mvg[i[b]], mvg[i[b] + m.b8], i[b] + m.b8)
        } else {
            ((m.is_intra[below] >> b) & 1 != 0, m.cbp[below] >> (b * 4), m.luma_mv[pos], m.luma_mv[below], i[b] + m.mb_stride)
        };
        // in a field picture, blocks predicted from fields of different parities differ too
        let parity_differs = field && m.mv_f[0][i[b]] != m.mv_f[0][other];
        if top_intra || bot_intra || mv_top != mv_bot || parity_differs {
            v_loop_filter(buf, dst + 8 * lin, lin, 8, pq);
        } else {
            let sel = (top_cbp | (bot_cbp >> 2)) & 3;
            if sel & 1 != 0 {
                v_loop_filter(buf, dst + 8 * lin + 4, lin, 4, pq);
            }
            if sel & 2 != 0 {
                v_loop_filter(buf, dst + 8 * lin, lin, 4, pq);
            }
        }
    }
    if tt == TT_4X4 || tt == TT_8X4 {
        if top_cbp & 5 != 0 {
            v_loop_filter(buf, dst + 4 * lin + 4, lin, 4, pq);
        }
        if top_cbp & 10 != 0 {
            v_loop_filter(buf, dst + 4 * lin, lin, 4, pq);
        }
    }
}

/// The edges across the vertical boundaries of block `b` of macroblock (`r`, `c`)
/// (`vc1_p_h_loop_filter`): the edge at the right of the block (the next macroblock's left edge
/// for the right blocks, not filtered at the last column), then the 4x4 transform edges.
#[allow(clippy::too_many_arguments)]
fn p_h_block(cur: &mut Picture, m: &Mbs, r: usize, c: usize, b: usize, pq: i32, field: bool) {
    let pos = m.mb_pos(c as isize, r as isize);
    let right = m.mb_pos(c as isize + 1, r as isize);
    let (plane, dst, lin) = block_pos(m, r, c, b);
    let Picture { y, u, v, mv, .. } = cur;
    let buf: &mut Vec<u8> = match plane {
        0 => y,
        1 => u,
        _ => v,
    };
    let mvg = &mv[0];
    let left_cbp = m.cbp[pos] >> (b * 4);
    let tt = (m.ttblk[pos] >> (b * 4)) & 0xf;
    let last_col = c + 1 == m.mb_w;
    if !last_col || (b & 5) == 0 {
        let left_intra = (m.is_intra[pos] >> b) & 1 != 0;
        let i = m.block_index(c, r);
        let (right_intra, right_cbp, mv_left, mv_right) = if b > 3 {
            ((m.is_intra[right] >> b) & 1 != 0, m.cbp[right] >> (b * 4), m.luma_mv[pos], m.luma_mv[right])
        } else if b & 1 == 1 {
            ((m.is_intra[right] >> (b - 1)) & 1 != 0, m.cbp[right] >> ((b - 1) * 4), mvg[i[b]], mvg[i[b] + 1])
        } else {
            ((m.is_intra[pos] >> (b + 1)) & 1 != 0, m.cbp[pos] >> ((b + 1) * 4), mvg[i[b]], mvg[i[b] + 1])
        };
        let parity_differs = field && m.mv_f[0][i[b]] != m.mv_f[0][i[b] + 1];
        if left_intra || right_intra || mv_left != mv_right || parity_differs {
            h_loop_filter(buf, dst + 8, lin, 8, pq);
        } else {
            let sel = (left_cbp | (right_cbp >> 1)) & 5;
            if sel & 1 != 0 {
                h_loop_filter(buf, dst + 4 * lin + 8, lin, 4, pq);
            }
            if sel & 4 != 0 {
                h_loop_filter(buf, dst + 8, lin, 4, pq);
            }
        }
    }
    if tt == TT_4X4 || tt == TT_4X8 {
        if left_cbp & 3 != 0 {
            h_loop_filter(buf, dst + 4 * lin + 4, lin, 4, pq);
        }
        if left_cbp & 12 != 0 {
            h_loop_filter(buf, dst + 4, lin, 4, pq);
        }
    }
}

/// The in-loop filter of a P picture (`ff_vc1_p_loop_filter`): the horizontal edges of every
/// macroblock, then its vertical edges, in raster order. Each edge is filtered with the 8-sample
/// filter when the blocks on either side are intra or have different vectors, else with the 4-sample
/// filters where the coded blocks lie. The edge between two slices is not filtered: FFmpeg gives the
/// last row of a slice `BOTTOM_EDGE`, so its blocks 2 to 5 keep their bottom edges (`slice_top` marks
/// the first row of each slice).
pub(super) fn p_loop_filter(cur: &mut Picture, m: &Mbs, v: &Vc1, slice_top: &[bool]) {
    let pq = v.pq as i32;
    let field = v.fcm == super::field::FCM_FIELD;
    for r in 0..m.mb_h {
        let slice_bottom = r + 1 >= m.mb_h || slice_top.get(r + 1).copied().unwrap_or(false);
        for c in 0..m.mb_w {
            for b in 0..6 {
                p_v_block(cur, m, r, c, b, pq, slice_bottom, field);
            }
        }
    }
    for r in 0..m.mb_h {
        for c in 0..m.mb_w {
            for b in 0..6 {
                p_h_block(cur, m, r, c, b, pq, field);
            }
        }
    }
}

/// The in-loop filter of a P or B interlaced frame picture (`ff_vc1_p_intfr_loop_filter`):
/// horizontal edges (by field, with stride 2 * linesize), then vertical edges, in raster order.
pub(super) fn p_intfr_loop_filter(cur: &mut Picture, m: &Mbs, v: &Vc1, slice_top: &[bool]) {
    let pq = v.pq as i32;
    let (ys, cs) = (m.mb_w * 16, m.mb_w * 8);
    // horizontal edges (`vc1_p_v_intfr_loop_filter`)
    for r in 0..m.mb_h {
        let top_edge = slice_top[r];
        let bottom_edge = r + 1 >= m.mb_h || slice_top.get(r + 1).copied().unwrap_or(false);
        for c in 0..m.mb_w {
            let pos = m.mb_pos(c as isize, r as isize);
            let ttb = m.ttblk[pos];
            let ftx = v.fieldtx_plane[r * m.mb_w + c] != 0;
            for b in 0..6 {
                let tt = (ttb >> (b * 4)) & 0xf;
                if b < 4 {
                    let dst = (r * 16 + (b & 2) * 4) * ys + c * 16 + (b & 1) * 8;
                    if ftx {
                        if b < 2 {
                            if tt == TT_4X4 || tt == TT_8X4 {
                                v_loop_filter(&mut cur.y, dst + 8 * ys, 2 * ys, 8, pq);
                            }
                            if !bottom_edge {
                                v_loop_filter(&mut cur.y, dst + 16 * ys, 2 * ys, 8, pq);
                            }
                        } else {
                            if tt == TT_4X4 || tt == TT_8X4 {
                                v_loop_filter(&mut cur.y, dst + ys, 2 * ys, 8, pq);
                            }
                            if !bottom_edge {
                                v_loop_filter(&mut cur.y, dst + 9 * ys, 2 * ys, 8, pq);
                            }
                        }
                    } else if b < 2 {
                        if !top_edge && (tt == TT_4X4 || tt == TT_8X4) {
                            v_loop_filter(&mut cur.y, dst + 4 * ys, 2 * ys, 8, pq);
                            v_loop_filter(&mut cur.y, dst + 5 * ys, 2 * ys, 8, pq);
                        }
                        v_loop_filter(&mut cur.y, dst + 8 * ys, 2 * ys, 8, pq);
                        v_loop_filter(&mut cur.y, dst + 9 * ys, 2 * ys, 8, pq);
                    } else if !bottom_edge {
                        if tt == TT_4X4 || tt == TT_8X4 {
                            v_loop_filter(&mut cur.y, dst + 4 * ys, 2 * ys, 8, pq);
                            v_loop_filter(&mut cur.y, dst + 5 * ys, 2 * ys, 8, pq);
                        }
                        v_loop_filter(&mut cur.y, dst + 8 * ys, 2 * ys, 8, pq);
                        v_loop_filter(&mut cur.y, dst + 9 * ys, 2 * ys, 8, pq);
                    }
                } else if !bottom_edge {
                    let buf = if b == 4 { &mut cur.u } else { &mut cur.v };
                    let dst = r * 8 * cs + c * 8;
                    if !top_edge && (tt == TT_4X4 || tt == TT_8X4) {
                        v_loop_filter(buf, dst + 4 * cs, 2 * cs, 8, pq);
                        v_loop_filter(buf, dst + 5 * cs, 2 * cs, 8, pq);
                    }
                    v_loop_filter(buf, dst + 8 * cs, 2 * cs, 8, pq);
                    v_loop_filter(buf, dst + 9 * cs, 2 * cs, 8, pq);
                }
            }
        }
    }
    // vertical edges (`vc1_p_h_intfr_loop_filter`)
    for r in 0..m.mb_h {
        for c in 0..m.mb_w {
            let right_edge = c + 1 == m.mb_w;
            let pos = m.mb_pos(c as isize, r as isize);
            let ttb = m.ttblk[pos];
            let ftx = v.fieldtx_plane[r * m.mb_w + c] != 0;
            for b in 0..6 {
                let tt = (ttb >> (b * 4)) & 0xf;
                if b < 4 {
                    let dst = (r * 16 + (b & 2) * 4) * ys + c * 16 + (b & 1) * 8;
                    if ftx {
                        if b < 2 {
                            if tt == TT_4X4 || tt == TT_4X8 {
                                h_loop_filter(&mut cur.y, dst + 4, 2 * ys, 8, pq);
                            }
                            if !right_edge || b == 0 {
                                h_loop_filter(&mut cur.y, dst + 8, 2 * ys, 8, pq);
                            }
                        } else {
                            if tt == TT_4X4 || tt == TT_4X8 {
                                h_loop_filter(&mut cur.y, dst - 7 * ys + 4, 2 * ys, 8, pq);
                            }
                            if !right_edge || b == 2 {
                                h_loop_filter(&mut cur.y, dst - 7 * ys + 8, 2 * ys, 8, pq);
                            }
                        }
                    } else {
                        if tt == TT_4X4 || tt == TT_4X8 {
                            h_loop_filter(&mut cur.y, dst + 4, 2 * ys, 4, pq);
                            h_loop_filter(&mut cur.y, dst + ys + 4, 2 * ys, 4, pq);
                        }
                        if !right_edge || (b & 5) == 0 {
                            h_loop_filter(&mut cur.y, dst + 8, 2 * ys, 4, pq);
                            h_loop_filter(&mut cur.y, dst + ys + 8, 2 * ys, 4, pq);
                        }
                    }
                } else {
                    let buf = if b == 4 { &mut cur.u } else { &mut cur.v };
                    let dst = r * 8 * cs + c * 8;
                    if tt == TT_4X4 || tt == TT_4X8 {
                        h_loop_filter(buf, dst + 4, 2 * cs, 4, pq);
                        h_loop_filter(buf, dst + cs + 4, 2 * cs, 4, pq);
                    }
                    if !right_edge {
                        h_loop_filter(buf, dst + 8, 2 * cs, 4, pq);
                        h_loop_filter(buf, dst + cs + 8, 2 * cs, 4, pq);
                    }
                }
            }
        }
    }
}
