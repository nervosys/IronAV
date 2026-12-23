//! Packing of decoded sample planes.

use std::sync::{Mutex, PoisonError};

/// Output plane buffers the caller handed back (`Decoder::recycle`), for later frames to reuse. Writing
/// a frame into memory that has held one before saves allocating it, and the operating system mapping
/// in and zeroing its pages, frame after frame.
#[derive(Default)]
pub(crate) struct PlanePool(Mutex<Vec<Vec<u8>>>);

/// Buffers kept at most: enough for worker threads + DPB + output queue in flight.
const MAX_POOLED_PLANES: usize = 128;

impl ironav_core::PlaneRecycler for PlanePool {
    fn recycle(&self, planes: Vec<Vec<u8>>) {
        self.give(planes);
    }
}

impl PlanePool {
    pub(crate) fn give(&self, planes: Vec<Vec<u8>>) {
        let mut pool = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        for plane in planes {
            if pool.len() < MAX_POOLED_PLANES && plane.capacity() != 0 {
                pool.push(plane);
            }
        }
    }

    /// An empty buffer with room for `bytes`: the smallest pooled one that has it, or a new one.
    pub(crate) fn take(&self, bytes: usize) -> Vec<u8> {
        if bytes == 0 {
            return Vec::new();
        }
        let mut pool = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        let best = pool.iter().enumerate().rev().filter(|(_, p)| p.capacity() >= bytes).min_by_key(|(_, p)| p.capacity()).map(|(i, _)| i);
        match best {
            Some(i) => {
                let mut plane = pool.swap_remove(i);
                plane.clear();
                plane
            }
            None => Vec::with_capacity(bytes),
        }
    }

    /// A buffer of exactly `bytes` bytes for a picture that will write every one of them. A pooled
    /// buffer keeps the samples of the frame it last held, and only bytes past its old length are
    /// set to `fill`; a new one is all `fill`. That saves setting a whole frame (a memset of about
    /// 3 MB at 1080p) that decoding overwrites anyway. Should a damaged stream leave macroblocks
    /// undecoded, they show the older frame's samples rather than `fill`.
    #[cfg_attr(not(feature = "h264"), allow(dead_code))]
    pub(crate) fn take_overwritten(&self, bytes: usize, fill: u8) -> Vec<u8> {
        if bytes == 0 {
            return Vec::new();
        }
        let mut pool = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        // The smallest pooled buffer with room, so that planes of each size keep to their own buffers
        // (a cropped 1080p luma plane is longer than a chroma one, but shorter than the next luma
        // request); of those, the one with most bytes initialized.
        let best = pool
            .iter()
            .enumerate()
            .rev()
            .filter(|(_, p)| p.capacity() >= bytes)
            .min_by_key(|(_, p)| (p.capacity(), std::cmp::Reverse(p.len())))
            .map(|(i, _)| i);
        let mut plane = match best {
            Some(i) => pool.swap_remove(i),
            None => Vec::with_capacity(bytes),
        };
        drop(pool);
        if plane.len() >= bytes {
            plane.truncate(bytes);
        } else {
            plane.resize(bytes, fill);
        }
        plane
    }
}

/// Copies a window of 8-bit decoded samples directly into `out` (emptied first, grown only if needed).
pub(crate) fn copy_u8_window(mut out: Vec<u8>, src: &[u8], stride: usize, (x, y): (usize, usize), (w, h): (usize, usize)) -> Vec<u8> {
    out.clear();
    append_u8_window(&mut out, src, stride, (x, y), (w, h));
    out
}

/// Appends a window of 8-bit decoded samples directly into `out`.
pub(crate) fn append_u8_window(out: &mut Vec<u8>, src: &[u8], stride: usize, (x, y): (usize, usize), (w, h): (usize, usize)) {
    let count = w * h;
    if count == 0 {
        return;
    }
    out.reserve(count);
    if x == 0 && w == stride {
        out.extend_from_slice(&src[y * stride..][..count]);
    } else {
        let start = out.len();
        let dest = &mut out.spare_capacity_mut()[..count];
        for (dr, r) in (y..y + h).enumerate() {
            // SAFETY: `src` and `dest` do not overlap; each row has `w` initialized bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(r * stride + x), dest.as_mut_ptr().add(dr * w).cast::<u8>(), w);
            }
        }
        // SAFETY: all `h` rows of `w` bytes in `dest` were initialized above.
        unsafe { out.set_len(start + count) };
    }
}

/// Copies a window of decoded samples into an 8-bit or little-endian 16-bit output plane, written
/// into `out` (emptied first, and grown only if it is too small).
pub(crate) fn copy_u16_window(mut out: Vec<u8>, src: &[u16], stride: usize, (x, y): (usize, usize), (w, h): (usize, usize), wide: bool) -> Vec<u8> {
    out.clear();
    append_u16_window(&mut out, src, stride, (x, y), (w, h), wide);
    out
}

/// Appends a window of decoded samples into an 8-bit or little-endian 16-bit output plane.
pub(crate) fn append_u16_window(out: &mut Vec<u8>, src: &[u16], stride: usize, (x, y): (usize, usize), (w, h): (usize, usize), wide: bool) {
    let count = w * h;
    if count == 0 {
        return;
    }
    out.reserve(count << usize::from(wide));
    if wide {
        #[cfg(target_endian = "little")]
        {
            let mut copy = |samples: &[u16]| {
                // SAFETY: u16 has two initialized bytes in little-endian order on this target.
                // The byte view has alignment 1 and stays within the borrowed sample slice.
                let bytes = unsafe { std::slice::from_raw_parts(samples.as_ptr().cast::<u8>(), std::mem::size_of_val(samples)) };
                out.extend_from_slice(bytes);
            };
            if x == 0 && w == stride {
                copy(&src[y * stride..][..count]);
            } else {
                for r in y..y + h {
                    copy(&src[r * stride + x..][..w]);
                }
            }
        }
        #[cfg(target_endian = "big")]
        for r in y..y + h {
            out.extend(src[r * stride + x..][..w].iter().flat_map(|&v| v.to_le_bytes()));
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        let start = out.len();
        if x == 0 && w == stride && count >= 32 {
            let dest = &mut out.spare_capacity_mut()[..count];
            // SAFETY: AVX2 was detected and the source and destination slices have the same length.
            unsafe {
                narrow_avx2(&src[y * stride..][..count], dest);
                // `narrow_avx2` initializes every destination sample, including the scalar tail.
                out.set_len(start + count);
            }
            return;
        } else if w >= 32 {
            let dest = &mut out.spare_capacity_mut()[..count];
            for (dr, r) in (y..y + h).enumerate() {
                // SAFETY: AVX2 was detected and each row's source and destination slices have length `w`.
                unsafe {
                    narrow_avx2(&src[r * stride + x..][..w], &mut dest[dr * w..][..w]);
                }
            }
            // SAFETY: every row `0..h` of `w` bytes in `dest` has been initialized.
            unsafe { out.set_len(start + count) };
            return;
        }
    }
    for r in y..y + h {
        out.extend(src[r * stride + x..][..w].iter().map(|&v| v as u8));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn narrow_avx2(src: &[u16], out: &mut [std::mem::MaybeUninit<u8>]) {
    use std::arch::x86_64::*;

    let mask = _mm256_set1_epi16(0xff);
    for (input, output) in src.as_chunks::<32>().0.iter().zip(out.as_chunks_mut::<32>().0) {
        // SAFETY: the input chunk contains two 32-byte vectors and the output one vector.
        unsafe {
            let a = _mm256_and_si256(_mm256_loadu_si256(input.as_ptr().cast()), mask);
            let b = _mm256_and_si256(_mm256_loadu_si256(input.as_ptr().add(16).cast()), mask);
            let bytes = _mm256_permute4x64_epi64::<0xd8>(_mm256_packus_epi16(a, b));
            _mm256_storeu_si256(output.as_mut_ptr().cast(), bytes);
        }
    }
    let tail = src.len() / 32 * 32;
    for (&input, output) in src[tail..].iter().zip(&mut out[tail..]) {
        output.write(input as u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pooled_planes_are_reused_smallest_first_and_written_from_empty() {
        let pool = PlanePool::default();
        let (small, large) = (vec![7u8; 100], vec![7u8; 400]);
        let (small_at, large_at) = (small.as_ptr(), large.as_ptr());
        pool.give(vec![large, small]);
        let a = pool.take(50);
        assert_eq!((a.as_ptr(), a.len()), (small_at, 0));
        let b = pool.take(50);
        assert_eq!((b.as_ptr(), b.len()), (large_at, 0));
        assert!(pool.take(50).capacity() >= 50);
        let src: Vec<u16> = (0..64).map(|i| i * 3).collect();
        for wide in [false, true] {
            let fresh = copy_u16_window(Vec::new(), &src, 8, (1, 2), (5, 4), wide);
            assert_eq!(copy_u16_window(vec![9; 500], &src, 8, (1, 2), (5, 4), wide), fresh);
            assert_eq!(copy_u16_window(vec![9; 3], &src, 8, (1, 2), (5, 4), wide), fresh);
        }
    }

    #[test]
    fn overwritten_planes_keep_old_samples_and_fill_only_new_bytes() {
        let pool = PlanePool::default();
        let mut short = vec![5u8; 60];
        short.reserve(100);
        let (short_at, full_at) = (short.as_ptr(), {
            let full = vec![7u8; 100];
            let at = full.as_ptr();
            pool.give(vec![full]);
            at
        });
        pool.give(vec![short]);
        // A buffer that already holds 80 bytes wins over a smaller-capacity one that doesn't.
        let a = pool.take_overwritten(80, 1);
        assert_eq!((a.as_ptr(), a.len()), (full_at, 80));
        assert!(a.iter().all(|&v| v == 7));
        // Only the bytes past the old length get the fill.
        let b = pool.take_overwritten(90, 1);
        assert_eq!((b.as_ptr(), b.len()), (short_at, 90));
        assert!(b[..60].iter().all(|&v| v == 5) && b[60..].iter().all(|&v| v == 1));
        let c = pool.take_overwritten(10, 2);
        assert_eq!(c, vec![2; 10]);
        assert!(pool.take_overwritten(0, 2).is_empty());
    }

    #[test]
    fn decoder_plane_windows_keep_crop_and_sample_order() {
        let stride = 49;
        let input: Vec<_> = (0..stride * 5).map(|i| (i * 911) as u16).collect();
        for (x, w) in [(0, stride), (3, 31), (3, 32), (3, 37)] {
            let wanted: Vec<_> = (1..4).flat_map(|y| &input[y * stride + x..][..w]).copied().collect();
            assert_eq!(copy_u16_window(Vec::new(), &input, stride, (x, 1), (w, 3), false), wanted.iter().map(|&s| s as u8).collect::<Vec<_>>());
            assert_eq!(copy_u16_window(Vec::new(), &input, stride, (x, 1), (w, 3), true), wanted.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<_>>());
        }
        assert!(copy_u16_window(Vec::new(), &[], stride, (0, 1), (stride, 0), true).is_empty());
    }

    #[test]
    fn pool_prefers_most_recently_returned_buffer_of_equal_size() {
        let pool = PlanePool::default();
        let (old_y, old_c) = (vec![0u8; 256], vec![0u8; 64]);
        let (new_y, new_c) = (vec![0u8; 256], vec![0u8; 64]);
        let (new_y_at, new_c_at) = (new_y.as_ptr(), new_c.as_ptr());
        pool.give(vec![old_y, old_c]);
        pool.give(vec![new_y, new_c]);
        let y = pool.take(256);
        let c = pool.take(64);
        assert_eq!(y.as_ptr(), new_y_at);
        assert_eq!(c.as_ptr(), new_c_at);
    }

    #[test]
    fn incremental_window_append_matches_full_copy() {
        let stride = 73;
        let height = 9;
        let input: Vec<_> = (0..stride * height).map(|i| (i * 757 + 13) as u16).collect();
        for (x, w) in [(0, stride), (5, 31), (5, 32), (5, 64), (1, 17)] {
            for wide in [false, true] {
                let full = copy_u16_window(Vec::new(), &input, stride, (x, 2), (w, 6), wide);
                let mut inc = Vec::with_capacity(full.len());
                append_u16_window(&mut inc, &input, stride, (x, 2), (w, 0), wide);
                append_u16_window(&mut inc, &input, stride, (x, 2), (w, 2), wide);
                append_u16_window(&mut inc, &input, stride, (x, 4), (w, 3), wide);
                append_u16_window(&mut inc, &input, stride, (x, 7), (w, 1), wide);
                assert_eq!(inc, full);
            }
        }
    }

    #[test]
    fn u8_window_copy_and_append_match_u16() {
        let stride = 73;
        let height = 9;
        let input8: Vec<u8> = (0..stride * height).map(|i| ((i * 197 + 11) & 0xff) as u8).collect();
        let input16: Vec<u16> = input8.iter().map(|&v| v as u16).collect();
        for (x, w) in [(0, stride), (5, 31), (5, 32), (5, 64), (1, 17)] {
            let expected = copy_u16_window(Vec::new(), &input16, stride, (x, 2), (w, 6), false);
            assert_eq!(copy_u8_window(Vec::new(), &input8, stride, (x, 2), (w, 6)), expected);
            let mut inc = Vec::with_capacity(expected.len());
            append_u8_window(&mut inc, &input8, stride, (x, 2), (w, 2));
            append_u8_window(&mut inc, &input8, stride, (x, 4), (w, 4));
            assert_eq!(inc, expected);
        }
    }

    /// 1080p pictures are decoded as 1088 rows and handed back cropped, so no pooled plane is as
    /// long as the next request. Chroma must still not take a luma buffer, which would leave the
    /// next luma plane to be filled again.
    #[test]
    fn cropped_planes_go_back_to_planes_of_their_own_size() {
        let (luma, chroma) = (1920 * 1088, 960 * 544);
        let pool = PlanePool::default();
        for _ in 0..4 {
            let pictures: Vec<_> = (0..3).map(|_| [luma, chroma, chroma].map(|n| pool.take_overwritten(n, 0))).collect();
            for mut planes in pictures {
                assert_eq!(planes.each_ref().map(Vec::capacity), [luma, chroma, chroma]);
                planes[0].truncate(1920 * 1080);
                planes[1].truncate(960 * 540);
                planes[2].truncate(960 * 540);
                pool.give(planes.into());
            }
        }
    }
}
