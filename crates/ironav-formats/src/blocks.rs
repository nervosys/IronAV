//! A reader for a byte range of a file that holds blocks of one length, each of the same number of
//! frames (IMA ADPCM in QuickTime form, as AIFF-C `ima4` has it): packets are runs of whole blocks,
//! the times follow from the block length, and a seek lands on a block. A last block cut short by the
//! end of the range is left out.

use ironav_core::{CodecId, Demuxer, Error, Packet, Rational, Result, StreamInfo, StreamParams};
use std::io::{Read, Seek, SeekFrom};

/// Frames a packet holds, about.
const FRAMES_PER_PACKET: u64 = 4096;

pub(crate) struct BlockDemuxer<R: Read + Seek + Send> {
    name: &'static str,
    r: R,
    streams: Vec<StreamInfo>,
    block_bytes: u64,
    block_frames: u64,
    start: u64,
    total_blocks: u64,
    pos_block: u64,
}

impl<R: Read + Seek + Send> BlockDemuxer<R> {
    /// `len` bytes of blocks start `start` bytes into `r`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        name: &'static str,
        mut r: R,
        start: u64,
        len: u64,
        codec: CodecId,
        rate: u32,
        channels: u16,
        extradata: Vec<u8>,
        block_bytes: u64,
        block_frames: u64,
    ) -> Result<Self> {
        if block_bytes == 0 || block_frames == 0 || rate == 0 || channels == 0 {
            return Err(Error::invalid_input(format!("{name}: no channels, sample rate or block length")));
        }
        let total_blocks = len / block_bytes;
        let stream = StreamInfo {
            index: 0,
            codec,
            time_base: Rational::new(1, rate as i64),
            duration: Some((total_blocks * block_frames) as i64),
            bits: None,
            extradata,
            lead_in: 0,
            params: StreamParams::Audio { sample_rate: rate, channels },
        };
        r.seek(SeekFrom::Start(start))?;
        Ok(Self { name, r, streams: vec![stream], block_bytes, block_frames, start, total_blocks, pos_block: 0 })
    }
}

impl<R: Read + Seek + Send> Demuxer for BlockDemuxer<R> {
    fn format_name(&self) -> &'static str {
        self.name
    }
    fn streams(&self) -> &[StreamInfo] {
        &self.streams
    }
    fn read_packet(&mut self) -> Result<Option<Packet>> {
        let blocks = (self.total_blocks - self.pos_block).min((FRAMES_PER_PACKET / self.block_frames).max(1));
        if blocks == 0 {
            return Ok(None);
        }
        let mut data = vec![0u8; (blocks * self.block_bytes) as usize];
        self.r.read_exact(&mut data).map_err(|_| Error::invalid_input(format!("{}: the sound data is cut short", self.name)))?;
        let pts = (self.pos_block * self.block_frames) as i64;
        self.pos_block += blocks;
        Ok(Some(Packet { stream: 0, pts, duration: (blocks * self.block_frames) as i64, data }))
    }
    fn seek(&mut self, seconds: f64) -> Result<f64> {
        let rate = self.streams[0].time_base.invert().as_f64();
        let frame = (seconds.max(0.0) * rate).round() as u64;
        let block = (frame / self.block_frames).min(self.total_blocks);
        self.r.seek(SeekFrom::Start(self.start + block * self.block_bytes))?;
        self.pos_block = block;
        Ok((block * self.block_frames) as f64 / rate)
    }
}
