//! The tables of H.263 that MPEG-4 Part 2 does not share (the Advanced Intra Coding run-level code,
//! the modified quantiser steps, the deblocking strengths and the format sizes), from FFmpeg's
//! `h263data.c` and `h263dsp.c` (Fabrice Bellard, Michael Niedermayer and the FFmpeg developers,
//! LGPL-2.1-or-later). The shared ones (MCBPC, CBPY, vector and inter run-level codes, the zigzag and
//! alternate scans) are `mpeg4::tables`.

/// The picture sizes of the source formats 1 to 5 (sub-QCIF, QCIF, CIF, 4CIF, 16CIF).
pub(crate) const FORMAT: [(usize, usize); 8] = [(0, 0), (128, 96), (176, 144), (352, 288), (704, 576), (1408, 1152), (0, 0), (0, 0)];

pub(crate) const LOOP_STRENGTH: [u8; 32] = [
    0, 1, 1, 2, 2, 3, 3, 4, 4, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10, 10, 11, 11, 11, 12, 12, 12,
];

pub(crate) const MODIFIED_QUANT: [[u8; 32]; 2] = [
    [0, 3, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28],
    [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31, 31, 31, 26],
];

/// The chroma quantiser of each luma quantiser when Modified Quantization is on.
pub(crate) const CHROMA_QSCALE: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 10, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15,
];

/// The largest macroblock count each macroblock address length covers, and those lengths.
pub(crate) const MBA_MAX: [usize; 6] = [47, 98, 395, 1583, 6335, 9215];
pub(crate) const MBA_LENGTH: [u32; 7] = [6, 7, 9, 11, 13, 14, 14];

// The run-level code of intra blocks under Advanced Intra Coding: 102 (code, length) pairs and the
// escape, then the run and level of each symbol; the symbols from 58 are the last coefficients.
pub(crate) const INTRA_AIC_VLC: [u16; 206] = [
    2, 2, 6, 3, 14, 4, 12, 5, 13, 5, 16, 6, 17, 6, 18, 6, 22, 7, 27, 8, 32, 9, 33, 9, 26, 9,
    27, 9, 28, 9, 29, 9, 30, 9, 31, 9, 35, 11, 34, 11, 87, 12, 86, 12, 85, 12, 84, 12, 83, 12, 15, 4,
    20, 6, 20, 7, 30, 8, 15, 10, 33, 11, 80, 12, 11, 5, 21, 7, 14, 10, 9, 10, 21, 6, 29, 8, 13, 10,
    81, 12, 19, 6, 35, 9, 7, 11, 23, 7, 34, 9, 82, 12, 28, 8, 12, 10, 31, 8, 11, 10, 37, 9, 10, 10,
    36, 9, 6, 11, 33, 10, 32, 10, 8, 10, 32, 11, 7, 4, 12, 6, 16, 7, 19, 8, 17, 9, 18, 9, 4, 10,
    39, 11, 38, 11, 95, 12, 15, 6, 19, 9, 5, 10, 37, 11, 14, 6, 20, 9, 36, 11, 13, 6, 6, 10, 94, 12,
    17, 7, 7, 10, 19, 7, 93, 12, 18, 7, 92, 12, 20, 8, 91, 12, 21, 8, 26, 8, 25, 8, 24, 8, 23, 8,
    22, 8, 25, 9, 21, 9, 22, 9, 24, 9, 23, 9, 4, 11, 5, 11, 88, 12, 89, 12, 90, 12, 3, 7,
];

pub(crate) const INTRA_AIC_RUN: [i8; 102] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1,
    1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 11, 12, 13, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3,
    4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23,
];

pub(crate) const INTRA_AIC_LEVEL: [i8; 102] = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 1,
    2, 3, 4, 5, 6, 7, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 1, 2, 1, 2, 1, 2,
    1, 2, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3,
    1, 2, 1, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];
