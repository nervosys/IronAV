//! Packing of decoded sample planes.

use std::sync::{Mutex, PoisonError};

/// Output plane buffers the caller handed back (`Decoder::recycle`), for later frames to reuse. Writing
/// a frame into memory that has held one before saves allocating it, and the operating system mapping
/// in and zeroing its pages, frame after frame.
#[derive(Default)]
pub(crate) struct PlanePool(Mutex<Vec<Vec<u8>>>);

/// Buffers kept at most: those of a few frames in flight, whatever the chroma format.
const MAX_POOLED_PLANES: usize = 48;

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
        let best = pool.iter().enumerate().filter(|(_, p)| p.capacity() >= bytes).min_by_key(|(_, p)| p.capacity()).map(|(i, _)| i);
        match best {
            Some(i) => {
                let mut plane = pool.swap_remove(i);
                plane.clear();
                plane
            }
            None => Vec::with_capacity(bytes),
        }
    }
}

/// Copies a window of decoded samples into an 8-bit or little-endian 16-bit output plane, written
/// into `out` (emptied first, and grown only if it is too small).
pub(crate) fn copy_u16_window(mut out: Vec<u8>, src: &[u16], stride: usize, (x, y): (usize, usize), (w, h): (usize, usize), wide: bool) -> Vec<u8> {
    let count = w * h;
    out.clear();
    out.reserve(count * if wide { 2 } else { 1 });
    let rows = (y..y + h).map(|r| &src[r * stride + x..][..w]);
    if wide {
        #[cfg(target_endian = "little")]
        {
            let mut copy = |samples: &[u16]| {
                // SAFETY: u16 has two initialized bytes in little-endian order on this target.
                // The byte view has alignment 1 and stays within the borrowed sample slice.
                let bytes = unsafe { std::slice::from_raw_parts(samples.as_ptr().cast::<u8>(), std::mem::size_of_val(samples)) };
                out.extend_from_slice(bytes);
            };
            if h != 0 && x == 0 && w == stride {
                copy(&src[y * stride..][..count]);
            } else {
                for row in rows {
                    copy(row);
                }
            }
        }
        #[cfg(target_endian = "big")]
        for row in rows {
            out.extend(row.iter().flat_map(|&v| v.to_le_bytes()));
        }
        return out;
    }
    #[cfg(target_arch = "x86_64")]
    if w == stride && x == 0 && count >= 32 && is_x86_feature_detected!("avx2") {
        let dest = &mut out.spare_capacity_mut()[..count];
        // SAFETY: AVX2 was detected and the source and destination slices have the same length.
        unsafe {
            narrow_avx2(&src[y * stride..][..count], dest);
            // `narrow_avx2` initializes every destination sample, including the scalar tail.
            out.set_len(count);
        }
        return out;
    }
    for row in rows {
        out.extend(row.iter().map(|&v| v as u8));
    }
    out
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
}
