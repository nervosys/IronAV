//! Raw DV (`.dv`, `.dif`): a file of DIF sequences, one frame after another, each frame's size
//! given by its flavour (120000 bytes for 525/60 DV25, 144000 for 625/50, up to 576000 for DVCPRO HD).
//! The video is one stream of frames (every one a key frame; its time base is the flavour's frame
//! duration); the audio packed in each frame is read as PCM s16 little-endian, one stereo stream for
//! each pair of channels the frame's audio pack announces, at the frame's sample rate (48, 44.1 or
//! 32 kHz; 12-bit non-linear audio is expanded to 16 bits).
//!
//! A translation of FFmpeg's `libavformat/dv.c` (`dv_extract_audio`, `dv_extract_audio_info`,
//! `avpriv_dv_produce_packet`, `dv_read_seek` and `dv_probe`) and `dv_audio_12to16`, to the same
//! packets. The audio of a frame comes after its video packet, as FFmpeg interleaves them. A frame cut
//! short by the end of the file is not read; a frame whose header matches no flavour is an error.
//! Copyright (c) 2002 Fabrice Bellard, 2004 Roman Shaposhnik; LGPL-2.1-or-later.

use std::collections::VecDeque;
use std::io::{BufRead, Read, Seek, SeekFrom};

use ironav_codec::dv::profile::{frame_profile, Profile, DIF_BLOCK, PROFILES, PROFILE_BYTES};
use ironav_core::{CodecId, Demuxer, Error, Packet, Rational, Result, StreamInfo, StreamParams};

/// The sample rates an audio pack's frequency field names (FFmpeg's `dv_audio_frequency`).
const AUDIO_FREQUENCY: [u32; 3] = [48000, 44100, 32000];
/// Channel pairs by the audio pack's `stype` (FFmpeg's `{ 1, 0, 2, 4 }`).
const AUDIO_PAIRS: [usize; 4] = [1, 0, 2, 4];
/// Audio buffers per frame: one per channel pair (up to four).
const MAX_PAIRS: usize = 4;
/// Bytes of one pair's audio buffer (FFmpeg's `audio_buf`).
const AUDIO_BUF: usize = 8192;

const PACK_AUDIO_SOURCE: u8 = 0x50;
const PACK_AUDIO_CONTROL: u8 = 0x51;
const PACK_VIDEO_CONTROL: u8 = 0x61;
const PACK_TIMECODE: u8 = 0x13;

/// Whether the first bytes of a file are the start of a raw DV stream: the header block, then the
/// subcode sections of the first two DIF blocks.
pub fn looks_like_dv(magic: &[u8]) -> bool {
    magic.len() >= 162 && magic[..3] == [0x1f, 0x07, 0x00] && magic[3] & 0x7f == 0x3f && magic[80] & 0x7f == 0x3f && magic[81] == 0x07 && magic[160] & 0x7f == 0x3f && magic[161] == 0x07
}

/// The offset in a frame of the pack of type `t`, searched over the sequences as FFmpeg's
/// `dv_extract_pack` does.
fn extract_pack(frame: &[u8], t: u8) -> Option<usize> {
    for c in 0..10usize {
        let offs = match t {
            PACK_AUDIO_SOURCE => {
                if c & 1 != 0 {
                    80 * 6 + 3 + c * 12000
                } else {
                    80 * 6 + 80 * 16 * 3 + 3 + c * 12000
                }
            }
            PACK_AUDIO_CONTROL => {
                if c & 1 != 0 {
                    80 * 6 + 80 * 16 + 3 + c * 12000
                } else {
                    80 * 6 + 80 * 16 * 4 + 3 + c * 12000
                }
            }
            PACK_VIDEO_CONTROL => {
                if c & 1 != 0 {
                    80 * 3 + 8 + c * 12000
                } else {
                    80 * 5 + 48 + 5 + c * 12000
                }
            }
            PACK_TIMECODE => 80 + 3 + 3,
            _ => return None,
        };
        if frame.get(offs) == Some(&t) {
            return Some(offs);
        }
    }
    None
}

/// The 16-bit sample of the 12-bit non-linear audio of a DV frame, expanded (FFmpeg's `dv_audio_12to16`).
fn audio_12to16(sample: u16) -> u16 {
    let sample = if sample < 0x800 { sample as i32 } else { (sample | 0xf000) as i32 };
    let shift = (sample & 0xf00) >> 8;
    let result = if !(2..=0xd).contains(&shift) {
        sample
    } else if shift < 8 {
        let shift = shift - 1;
        (sample - 256 * shift) << shift
    } else {
        let shift = 0xe - shift;
        ((sample + (256 * shift) + 1) << shift) - 1
    };
    result as u16
}

/// The audio of one frame, as the audio pack of the frame describes it.
#[derive(Clone, Copy)]
struct AudioInfo {
    /// Channel pairs.
    pairs: usize,
    freq: usize,
    quant: u8,
    /// Samples beyond the flavour's minimum (the pack's `smpls`).
    extra: usize,
}

/// The audio pack of a frame, read as FFmpeg's `dv_extract_audio_info` does; `None` for a frame
/// without audio (or with audio IronAV does not decode).
fn audio_info(frame: &[u8]) -> Option<AudioInfo> {
    let at = extract_pack(frame, PACK_AUDIO_SOURCE)?;
    let p = &frame[at..];
    let extra = (p[1] & 0x3f) as usize;
    let freq = ((p[4] >> 3) & 0x07) as usize;
    let stype = (p[3] & 0x1f) as usize;
    let quant = p[4] & 0x07;
    if freq >= AUDIO_FREQUENCY.len() || stype > 3 {
        return None;
    }
    let mut pairs = AUDIO_PAIRS[stype];
    if pairs == 1 && quant != 0 && freq == 2 {
        pairs = 2;
    }
    Some(AudioInfo { pairs, freq, quant, extra })
}

/// Copy the PCM of a frame's audio into the pairs' buffers (FFmpeg's `dv_extract_audio`). Nothing is
/// written if the frame's audio is malformed, as FFmpeg does.
fn extract_audio(frame: &[u8], info: AudioInfo, p: &Profile, bufs: &mut [Vec<u8>; MAX_PAIRS]) {
    let size = (p.audio_min_samples[info.freq] as usize + info.extra) * 4;
    let (n_difchan, difseg_size, stride) = (p.n_difchan, p.difseg_size, p.audio_stride);
    let shuffle = p.audio_shuffle;
    let half_ch = difseg_size / 2;
    let twelve = info.quant == 1;
    // 720p frames are split in halves, one with channels 0 and 1, the other with 2 and 3
    let mut ipcm = if p.height == 720 && frame.get(1).is_some_and(|b| (b & 0x0c) == 0) { 2 } else { 0 };
    if ipcm + n_difchan > if twelve { 2 } else { 4 } {
        return;
    }
    // a present pair is one below the pair count; an absent one ends the copy, as FFmpeg's NULL does
    let present = |k: usize| k < info.pairs;
    let sh = |i: usize, j: usize| shuffle[i * 9 + j] as usize;
    let mut fo = 0usize;
    for _chan in 0..n_difchan {
        let mut pcm = present(ipcm).then_some(ipcm);
        ipcm += 1;
        let Some(mut cur) = pcm else { break };
        for i in 0..difseg_size {
            fo += 6 * DIF_BLOCK;
            if twelve && i == half_ch {
                pcm = present(ipcm).then_some(ipcm);
                ipcm += 1;
                match pcm {
                    Some(p) => cur = p,
                    None => break,
                }
            }
            for j in 0..9 {
                let mut d = 8usize;
                while d < 80 {
                    let at = |k: usize| frame.get(fo + k).copied().unwrap_or(0);
                    if !twelve {
                        let of = sh(i, j) + (d - 8) / 2 * stride;
                        if of * 2 < size {
                            let buf = &mut bufs[cur];
                            buf[of * 2] = at(d + 1);
                            buf[of * 2 + 1] = at(d);
                            if buf[of * 2 + 1] == 0x80 && buf[of * 2] == 0x00 {
                                buf[of * 2 + 1] = 0;
                            }
                        }
                    } else {
                        let (a, b, c) = (at(d) as u16, at(d + 1) as u16, at(d + 2) as u16);
                        let mut lc = (a << 4) | (c >> 4);
                        let mut rc = (b << 4) | (c & 0x0f);
                        lc = if lc == 0x800 { 0 } else { audio_12to16(lc) };
                        rc = if rc == 0x800 { 0 } else { audio_12to16(rc) };
                        let of = sh(i % half_ch, j) + (d - 8) / 3 * stride;
                        if of * 2 < size {
                            let buf = &mut bufs[cur];
                            buf[of * 2] = (lc & 0xff) as u8;
                            buf[of * 2 + 1] = (lc >> 8) as u8;
                            let of = sh(i % half_ch + half_ch, j) + (d - 8) / 3 * stride;
                            buf[of * 2] = (rc & 0xff) as u8;
                            buf[of * 2 + 1] = (rc >> 8) as u8;
                            d += 1;
                        }
                    }
                    d += 2;
                }
                fo += 16 * DIF_BLOCK;
            }
        }
    }
}

/// The DV demuxer: video frames, and the audio of each frame as PCM streams after the video.
pub struct DvDemuxer<R: BufRead + Seek + Send> {
    r: R,
    streams: Vec<StreamInfo>,
    /// The index in [`PROFILES`] of the current flavour.
    profile: usize,
    frame: i64,
    frames: i64,
    /// Next audio presentation time, in samples of the audio rate.
    next_audio: i64,
    /// Audio packets of the last frame, to return after its video packet.
    queue: VecDeque<Packet>,
    audio_rate: u32,
    audio_pairs: usize,
    bufs: [Vec<u8>; MAX_PAIRS],
}

impl<R: BufRead + Seek + Send> DvDemuxer<R> {
    pub fn open(mut r: R) -> Result<Self> {
        r.seek(SeekFrom::Start(0))?;
        let mut head = vec![0u8; PROFILE_BYTES];
        let got = read_full(&mut r, &mut head)?;
        let profile = frame_profile(None, &head[..got]).ok_or_else(|| Error::invalid_input("cannot determine the DV profile of the stream"))?;
        let p = PROFILES[profile];
        let total = r.seek(SeekFrom::End(0))?;
        r.seek(SeekFrom::Start(0))?;
        let frames = (total / p.frame_size as u64) as i64;

        // the first frame says which audio streams the file has
        let mut first = vec![0u8; p.frame_size];
        let got = read_full(&mut r, &mut first)?;
        r.seek(SeekFrom::Start(0))?;
        let audio = if got == p.frame_size { audio_info(&first) } else { None };
        let audio_rate = audio.map_or(48000, |a| AUDIO_FREQUENCY[a.freq]);
        let audio_pairs = audio.map_or(0, |a| a.pairs);

        let (num, den) = p.time_base;
        let mut streams = vec![StreamInfo {
            index: 0,
            codec: CodecId::DvVideo,
            time_base: Rational::new(num as i64, den as i64),
            duration: Some(frames),
            bits: None,
            extradata: Vec::new(),
            lead_in: 0,
            params: StreamParams::Video { width: p.width as u32, height: p.height as u32, pix_fmt: p.pix_fmt, frame_rate: Rational::new(den as i64, num as i64) },
        }];
        for i in 0..audio_pairs {
            streams.push(StreamInfo {
                index: 1 + i,
                codec: CodecId::PcmS16Le,
                time_base: Rational::new(1, audio_rate as i64),
                duration: None,
                bits: Some(16),
                extradata: Vec::new(),
                lead_in: 0,
                params: StreamParams::Audio { sample_rate: audio_rate, channels: 2 },
            });
        }
        Ok(Self {
            r,
            streams,
            profile,
            frame: 0,
            frames,
            next_audio: 0,
            queue: VecDeque::new(),
            audio_rate,
            audio_pairs,
            bufs: std::array::from_fn(|_| vec![0u8; AUDIO_BUF]),
        })
    }

    /// The audio of a frame, queued after its video packet (FFmpeg's `avpriv_dv_produce_packet`).
    fn queue_audio(&mut self, frame: &[u8], index: i64) {
        let Some(info) = audio_info(frame) else { return };
        if info.pairs == 0 {
            return;
        }
        let p = PROFILES[self.profile];
        let size = (p.audio_min_samples[info.freq] as usize + info.extra) * 4;
        let duration = (size / 4) as i64;
        // the frame's presentation time in samples, and the audio's own clock, resynchronised when they part by a frame
        let rate = AUDIO_FREQUENCY[info.freq] as i64;
        let (num, den) = (p.time_base.0 as i64, p.time_base.1 as i64);
        let video = (index * num * rate * 2 + den) / (den * 2);
        let pts = if (video - self.next_audio).abs() >= duration { video } else { self.next_audio };
        self.next_audio = pts + duration;

        extract_audio(frame, info, &p, &mut self.bufs);

        // the 720p halves: the frame carries either channels 0 and 1 or 2 and 3, and FFmpeg keeps the first
        let half = if p.height == 720 { frame.get(1).map(|b| b & 0x0c != 0) } else { None };
        for i in 0..info.pairs.min(MAX_PAIRS) {
            let skip = match half {
                Some(true) => i >= 2,
                Some(false) => i < 2,
                None => false,
            };
            if skip {
                continue;
            }
            self.queue.push_back(Packet { stream: 1 + i, pts, duration, data: self.bufs[i][..size].to_vec() });
        }
    }
}

/// Fill `buf` from `r` as far as the stream goes; the count read.
fn read_full<R: Read>(r: &mut R, buf: &mut [u8]) -> Result<usize> {
    let mut n = 0;
    while n < buf.len() {
        match r.read(&mut buf[n..])? {
            0 => break,
            k => n += k,
        }
    }
    Ok(n)
}

impl<R: BufRead + Seek + Send> Demuxer for DvDemuxer<R> {
    fn format_name(&self) -> &'static str {
        "dv"
    }

    fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }

    fn read_packet(&mut self) -> Result<Option<Packet>> {
        if let Some(p) = self.queue.pop_front() {
            return Ok(Some(p));
        }
        let size = PROFILES[self.profile].frame_size;
        let mut frame = vec![0u8; size];
        // a last frame cut short by the end of the file is not a frame
        if read_full(&mut self.r, &mut frame)? < size {
            return Ok(None);
        }
        let profile = frame_profile(Some(self.profile), &frame)
            .ok_or_else(|| Error::invalid_input(format!("DV frame {} has no known profile", self.frame)))?;
        self.profile = profile;
        let index = self.frame;
        self.frame += 1;
        if self.audio_pairs > 0 {
            self.queue_audio(&frame, index);
        }
        Ok(Some(Packet { stream: 0, pts: index, duration: 1, data: frame }))
    }

    fn seek(&mut self, seconds: f64) -> Result<f64> {
        let p = PROFILES[self.profile];
        let fps = p.frame_rate().0 as f64 / p.frame_rate().1 as f64;
        let last = (self.frames - 1).max(0);
        let frame = ((seconds.max(0.0) * fps).floor() as i64).min(last);
        self.r.seek(SeekFrom::Start(frame as u64 * p.frame_size as u64))?;
        self.frame = frame;
        self.queue.clear();
        let (num, den) = (p.time_base.0 as i64, p.time_base.1 as i64);
        self.next_audio = (frame * num * self.audio_rate as i64 * 2 + den) / (den * 2);
        Ok(frame as f64 / fps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twelve_bit_samples_expand_as_ffmpeg_does() {
        // a sample whose exponent (the top nibble, as a shift) is 0 or 1 keeps its value; 0x200 has
        // exponent 2, which doubles the low part: (512 - 256) << 1
        assert_eq!(audio_12to16(0x123), 0x123);
        assert_eq!(audio_12to16(0x000), 0x000);
        assert_eq!(audio_12to16(0x200), 0x200);
    }

    #[test]
    fn the_magic_of_a_dif_stream_is_recognised() {
        let mut m = vec![0u8; 200];
        m[..4].copy_from_slice(&[0x1f, 0x07, 0x00, 0x3f]);
        m[80..82].copy_from_slice(&[0x3f, 0x07]);
        m[160..162].copy_from_slice(&[0x3f, 0x07]);
        assert!(looks_like_dv(&m));
        m[0] = 0x20;
        assert!(!looks_like_dv(&m));
    }
}
