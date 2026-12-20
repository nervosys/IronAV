//! Copying and filling small rectangles of 8-bit samples a row at a time. Blocks are 4 to 128
//! samples wide; for those widths a `copy_from_slice` or `fill` per row is a call into the C
//! runtime's `memcpy` or `memset` that costs more than the row itself, so the common widths are
//! done with fixed-size moves the compiler keeps inline.

#[inline(always)]
fn copy_n<const N: usize>(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, h: usize) {
    for r in 0..h {
        let s: &[u8; N] = src[r * sstride..][..N].try_into().unwrap();
        let d: &mut [u8; N] = (&mut dst[r * dstride..][..N]).try_into().unwrap();
        *d = *s;
    }
}

/// Copies `h` rows of `w` samples from `src` (rows `sstride` apart) to `dst` (rows `dstride`
/// apart).
#[inline(always)]
pub(crate) fn copy_rows(dst: &mut [u8], dstride: usize, src: &[u8], sstride: usize, w: usize, h: usize) {
    match w {
        4 => copy_n::<4>(dst, dstride, src, sstride, h),
        8 => copy_n::<8>(dst, dstride, src, sstride, h),
        16 => copy_n::<16>(dst, dstride, src, sstride, h),
        32 => copy_n::<32>(dst, dstride, src, sstride, h),
        64 => copy_n::<64>(dst, dstride, src, sstride, h),
        _ => {
            for r in 0..h {
                dst[r * dstride..][..w].copy_from_slice(&src[r * sstride..][..w]);
            }
        }
    }
}

#[inline(always)]
fn fill_n<const N: usize>(dst: &mut [u8], stride: usize, h: usize, v: impl Fn(usize) -> u8) {
    for r in 0..h {
        let d: &mut [u8; N] = (&mut dst[r * stride..][..N]).try_into().unwrap();
        *d = [v(r); N];
    }
}

/// Fills row `r` of the `w` by `h` rectangle at the start of `dst` (rows `stride` apart) with
/// `v(r)`.
#[inline(always)]
pub(crate) fn fill_rows(dst: &mut [u8], stride: usize, w: usize, h: usize, v: impl Fn(usize) -> u8) {
    match w {
        4 => fill_n::<4>(dst, stride, h, v),
        8 => fill_n::<8>(dst, stride, h, v),
        16 => fill_n::<16>(dst, stride, h, v),
        32 => fill_n::<32>(dst, stride, h, v),
        64 => fill_n::<64>(dst, stride, h, v),
        _ => {
            for r in 0..h {
                dst[r * stride..][..w].fill(v(r));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_and_fill_touch_only_the_rectangle() {
        for w in [1, 4, 8, 12, 16, 32, 64, 128] {
            for h in [1, 4, 7] {
                let (ss, ds) = (w + 3, w + 5);
                let src: Vec<u8> = (0..ss * h).map(|i| (i * 7 + 1) as u8).collect();
                let mut dst = vec![0xAAu8; ds * h];
                copy_rows(&mut dst, ds, &src, ss, w, h);
                for r in 0..h {
                    assert_eq!(&dst[r * ds..r * ds + w], &src[r * ss..r * ss + w]);
                    assert!(dst[r * ds + w..(r + 1) * ds].iter().all(|&v| v == 0xAA));
                }
                let mut dst = vec![0xAAu8; ds * h];
                fill_rows(&mut dst, ds, w, h, |r| r as u8 + 1);
                for r in 0..h {
                    assert!(dst[r * ds..r * ds + w].iter().all(|&v| v == r as u8 + 1));
                    assert!(dst[r * ds + w..(r + 1) * ds].iter().all(|&v| v == 0xAA));
                }
            }
        }
    }
}
