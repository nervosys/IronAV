use ironav_core::{AudioFrame, Decoder, Encoder, Error, Frame, Packet, Result, SampleFormat};

pub struct PcmDecoder {
    fmt: SampleFormat,
    sample_rate: u32,
    channels: u16,
    pool: Vec<Vec<f64>>,
}

impl PcmDecoder {
    pub fn new(fmt: SampleFormat, sample_rate: u32, channels: u16) -> Self {
        Self { fmt, sample_rate, channels, pool: Vec::new() }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_s16_avx2(d: &[u8], out: &mut Vec<f64>) {
    use std::arch::x86_64::*;

    let n = d.len() / 2;
    out.clear();
    out.reserve(n);
    let scale = _mm256_set1_pd(1.0 / 32768.0);
    let sp = d.as_ptr();
    let dp = out.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n` implies `2*(i+8) <= d.len()` and `i+8 <= out.capacity()`.
        unsafe {
            let v16 = _mm_loadu_si128(sp.add(i * 2).cast());
            let lo = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepi16_epi32(v16)), scale);
            let hi = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_cvtepi16_epi32(_mm_srli_si128::<8>(v16))), scale);
            _mm256_storeu_pd(dp.add(i), lo);
            _mm256_storeu_pd(dp.add(i + 4), hi);
        }
        i += 8;
    }
    while i < n {
        let s = i16::from_le_bytes([d[i * 2], d[i * 2 + 1]]);
        unsafe { *dp.add(i) = s as f64 / 32768.0 };
        i += 1;
    }
    // SAFETY: all `n` elements initialized above.
    unsafe { out.set_len(n) };
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn encode_s16_avx2(samples: &[f64], out: &mut Vec<u8>) {
    use std::arch::x86_64::*;

    let n = samples.len();
    let base = out.len();
    out.reserve(n * 2);
    let vscale = _mm256_set1_pd(32768.0);
    let vlo = _mm256_set1_pd(-32768.0);
    let vhi = _mm256_set1_pd(32767.0);
    let vhalf = _mm256_set1_pd(0.5);
    let vsign = _mm256_set1_pd(-0.0);

    let sp = samples.as_ptr();
    let dp = unsafe { out.as_mut_ptr().add(base) };
    let mut i = 0usize;
    while i + 8 <= n {
        // SAFETY: `i + 8 <= n`, output buffer has `n * 2` bytes reserved.
        unsafe {
            let v0 = _mm256_mul_pd(_mm256_loadu_pd(sp.add(i)), vscale);
            let s0 = _mm256_and_pd(v0, vsign);
            let r0 = _mm256_or_pd(_mm256_floor_pd(_mm256_add_pd(_mm256_andnot_pd(vsign, v0), vhalf)), s0);
            let i0 = _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_max_pd(r0, vlo), vhi));

            let v1 = _mm256_mul_pd(_mm256_loadu_pd(sp.add(i + 4)), vscale);
            let s1 = _mm256_and_pd(v1, vsign);
            let r1 = _mm256_or_pd(_mm256_floor_pd(_mm256_add_pd(_mm256_andnot_pd(vsign, v1), vhalf)), s1);
            let i1 = _mm256_cvttpd_epi32(_mm256_min_pd(_mm256_max_pd(r1, vlo), vhi));

            let packed = _mm_packs_epi32(i0, i1);
            _mm_storeu_si128(dp.add(i * 2).cast(), packed);
        }
        i += 8;
    }
    // SAFETY: `i * 2` bytes written above.
    unsafe { out.set_len(base + i * 2) };
    for &s in &samples[i..] {
        out.extend_from_slice(&((s * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes());
    }
}

impl Decoder for PcmDecoder {
    fn decode(&mut self, packet: &Packet) -> Result<Vec<Frame>> {
        let d = &packet.data;
        let width = self.fmt.bytes() * self.channels as usize;
        if width == 0 || !d.len().is_multiple_of(width) {
            return Err(Error::invalid_input(format!(
                "PCM packet of {} bytes is not a whole number of {}-channel {} frames",
                d.len(),
                self.channels,
                self.fmt.name()
            )));
        }
        let mut samples = self.pool.pop().unwrap_or_default();
        samples.clear();
        match self.fmt {
            SampleFormat::U8 => samples.extend(d.iter().map(|&b| (b as f64 - 128.0) / 128.0)),
            SampleFormat::S16 => {
                #[cfg(target_arch = "x86_64")]
                if d.len() >= 16 && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above.
                    unsafe { decode_s16_avx2(d, &mut samples) };
                } else {
                    samples.extend(d.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes([c[0], c[1]]) as f64 / 32768.0));
                }
                #[cfg(not(target_arch = "x86_64"))]
                {
                    samples.extend(d.as_chunks::<2>().0.iter().map(|c| i16::from_le_bytes([c[0], c[1]]) as f64 / 32768.0));
                }
            }
            SampleFormat::S24 => samples.extend(
                d.as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| (((i32::from_le_bytes([0, c[0], c[1], c[2]])) >> 8) as f64) / 8388608.0),
            ),
            SampleFormat::S32 => {
                samples.extend(d.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64 / 2147483648.0));
            }
            SampleFormat::F32 => samples.extend(d.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]) as f64)),
            SampleFormat::F64 => samples.extend(
                d.as_chunks::<8>()
                    .0
                    .iter()
                    .map(|c| f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])),
            ),
        };
        Ok(vec![Frame::Audio(AudioFrame { sample_rate: self.sample_rate, channels: self.channels, pts: packet.pts, samples })])
    }

    fn recycle(&mut self, frame: Frame) {
        if let Frame::Audio(a) = frame {
            if self.pool.len() < 8 {
                self.pool.push(a.samples);
            }
        }
    }
}

pub struct PcmEncoder {
    fmt: SampleFormat,
}

impl PcmEncoder {
    pub fn new(fmt: SampleFormat) -> Self {
        Self { fmt }
    }
}

impl Encoder for PcmEncoder {
    fn encode(&mut self, frame: &Frame) -> Result<Vec<Packet>> {
        let Frame::Audio(a) = frame else {
            return Err(Error::invalid_input("PCM encoder received a video frame"));
        };
        let mut out = Vec::with_capacity(a.samples.len() * self.fmt.bytes());
        match self.fmt {
            SampleFormat::U8 => out.extend(a.samples.iter().map(|&s| (s * 128.0 + 128.0).round().clamp(0.0, 255.0) as u8)),
            SampleFormat::S16 => {
                #[cfg(target_arch = "x86_64")]
                if a.samples.len() >= 8 && std::is_x86_feature_detected!("avx2") {
                    // SAFETY: AVX2 checked above.
                    unsafe { encode_s16_avx2(&a.samples, &mut out) };
                } else {
                    for &s in &a.samples {
                        out.extend_from_slice(&((s * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes());
                    }
                }
                #[cfg(not(target_arch = "x86_64"))]
                for &s in &a.samples {
                    out.extend_from_slice(&((s * 32768.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes());
                }
            }
            SampleFormat::S24 => {
                for &s in &a.samples {
                    let v = (s * 8388608.0).round().clamp(-8388608.0, 8388607.0) as i32;
                    out.extend_from_slice(&v.to_le_bytes()[..3]);
                }
            }
            SampleFormat::S32 => {
                for &s in &a.samples {
                    out.extend_from_slice(&((s * 2147483648.0).round().clamp(-2147483648.0, 2147483647.0) as i32).to_le_bytes());
                }
            }
            SampleFormat::F32 => {
                for &s in &a.samples {
                    out.extend_from_slice(&(s as f32).to_le_bytes());
                }
            }
            SampleFormat::F64 => {
                for &s in &a.samples {
                    out.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        Ok(vec![Packet { stream: 0, pts: a.pts, duration: a.frames() as i64, data: out }])
    }
}
