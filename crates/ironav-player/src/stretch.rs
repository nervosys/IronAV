//! Playing sound faster or slower at its own pitch.
//!
//! The method is WSOLA: the output is made of short pieces of the input, taken further apart than they are laid down
//! (or closer together, to slow down) and cross-faded. Each piece may move a little from its place, to where it best
//! continues the one before.

/// How long a cross-fade is, and how far a piece may move either way, in seconds.
const FADE: f64 = 0.015;
const REACH: f64 = 0.010;
/// The search first looks at every fourth place and sample.
const COARSE: usize = 4;

pub struct Stretch {
    channels: usize,
    tempo: f64,
    fade: usize,
    reach: usize,
    /// Interleaved input, and its channels added up for the search. Both start at frame `start` of the whole input.
    input: Vec<f32>,
    mono: Vec<f32>,
    start: usize,
    /// Where the piece that is playing would go on.
    follow: usize,
    /// Pieces laid down.
    count: u64,
}

impl Stretch {
    pub fn new(rate: u32, channels: usize, tempo: f64) -> Self {
        let frames = |seconds: f64| ((f64::from(rate) * seconds) as usize).max(COARSE);
        Self { channels: channels.max(1), tempo, fade: frames(FADE), reach: frames(REACH), input: Vec::new(), mono: Vec::new(), start: 0, follow: 0, count: 0 }
    }

    /// Takes whole interleaved frames and gives those that are ready.
    pub fn process(&mut self, samples: &[f32]) -> Vec<f32> {
        self.input.extend_from_slice(samples);
        self.mono.extend(samples.chunks_exact(self.channels).map(|f| f.iter().sum::<f32>()));
        let mut out = Vec::with_capacity((samples.len() as f64 / self.tempo) as usize + 2 * self.fade * self.channels);
        loop {
            // The piece's place, and all the input a search around it can touch.
            let place = (self.count as f64 * self.fade as f64 * self.tempo).round() as usize;
            let end = self.start + self.mono.len();
            if place + self.reach + self.fade > end || self.follow + self.fade > end {
                break;
            }
            let at = if self.count == 0 { 0 } else { self.best(place) };
            let c = self.channels;
            let (old, new) = ((self.follow - self.start) * c, (at - self.start) * c);
            for i in 0..self.fade {
                let w = (i as f32 + 0.5) / self.fade as f32;
                for ch in 0..c {
                    let (a, b) = (self.input[old + i * c + ch], self.input[new + i * c + ch]);
                    out.push(a + (b - a) * w);
                }
            }
            self.follow = at + self.fade;
            self.count += 1;
            self.forget();
        }
        out
    }

    /// What is left at the end of the input.
    pub fn finish(&mut self) -> Vec<f32> {
        let whole = self.start + self.mono.len();
        let wanted = (whole as f64 / self.tempo) as u64;
        let given = self.count * self.fade as u64;
        let silence = vec![0.0; (self.reach + 2 * self.fade + (self.fade as f64 * self.tempo) as usize) * self.channels];
        let mut out = self.process(&silence);
        out.truncate(wanted.saturating_sub(given) as usize * self.channels);
        out
    }

    /// The place near `place` whose sound is most like what would follow the last piece.
    fn best(&self, place: usize) -> usize {
        let from = place.saturating_sub(self.reach).max(self.start);
        let to = place + self.reach;
        let follow = &self.mono[self.follow - self.start..][..self.fade];
        let likeness = |at: usize, step: usize| {
            let piece = &self.mono[at - self.start..][..self.fade];
            let (mut dot, mut power) = (0f32, 1e-9f32);
            for (a, b) in follow.iter().zip(piece).step_by(step) {
                dot += a * b;
                power += b * b;
            }
            dot / power.sqrt()
        };
        // Without a reason to move, as in silence, it stays: only something better replaces the first candidate.
        let search = |start: usize, places: &mut dyn Iterator<Item = usize>, step: usize| {
            places.fold((start, likeness(start, step)), |best, at| {
                let l = likeness(at, step);
                if l > best.1 { (at, l) } else { best }
            })
        };
        let near = search(place.max(from), &mut (from..=to).step_by(COARSE), COARSE).0;
        search(near, &mut (near.saturating_sub(COARSE - 1).max(from)..=(near + COARSE - 1).min(to)), 1).0
    }

    /// Drops input that no later piece can use.
    fn forget(&mut self) {
        let next = (self.count as f64 * self.fade as f64 * self.tempo).round() as usize;
        let keep = next.saturating_sub(self.reach).min(self.follow);
        let gone = keep.saturating_sub(self.start).min(self.mono.len());
        // Not each time: moving the rest down costs more than the memory.
        if gone > 8 * self.fade {
            self.mono.drain(..gone);
            self.input.drain(..gone * self.channels);
            self.start += gone;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f64, frames: usize) -> Vec<f32> {
        (0..frames).flat_map(|i| [(i as f64 * hz * std::f64::consts::TAU / 48000.0).sin() as f32 * 0.5; 2]).collect()
    }

    /// The pitch, by counting the crossings of zero on the left channel.
    fn pitch(s: &[f32]) -> f64 {
        let left: Vec<f32> = s.iter().step_by(2).copied().collect();
        let ups = left.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0).count();
        ups as f64 * 48000.0 / left.len() as f64
    }

    #[test]
    fn the_length_changes_and_the_pitch_does_not() {
        for tempo in [0.5, 0.75, 1.25, 1.5, 2.0, 3.0, 4.0] {
            let input = tone(440.0, 96_000);
            let mut s = Stretch::new(48000, 2, tempo);
            let mut out = Vec::new();
            for packet in input.chunks(2 * 1024) {
                out.extend(s.process(packet));
            }
            out.extend(s.finish());
            let expected = 96_000.0 / tempo;
            assert!((out.len() as f64 / 2.0 - expected).abs() < 2.0, "{tempo}: {} frames, not {expected}", out.len() / 2);
            assert!((pitch(&out) - 440.0).abs() < 8.0, "{tempo}: {} Hz", pitch(&out));
            // Pieces that did not fit would cancel each other or click.
            let body = &out[2000..out.len() - 8000];
            assert!(body.chunks(400).all(|c| c.iter().fold(0f32, |m, v| m.max(v.abs())) > 0.45), "{tempo}: the tone drops out");
            assert!(body.iter().step_by(2).copied().collect::<Vec<_>>().windows(2).all(|w| (w[1] - w[0]).abs() < 0.06), "{tempo}: it clicks");
        }
    }

    #[test]
    fn it_does_not_hoard_its_input() {
        let mut s = Stretch::new(48000, 2, 2.0);
        for _ in 0..200 {
            s.process(&tone(300.0, 2048));
        }
        assert!(s.mono.len() < 20_000, "keeps {} frames", s.mono.len());
    }

    #[test]
    fn silence_and_short_input_are_fine() {
        let mut s = Stretch::new(8000, 1, 1.5);
        assert!(s.process(&[0.0; 3000]).iter().all(|v| *v == 0.0));
        assert!(s.finish().len() < 3000);
        let mut s = Stretch::new(8000, 1, 0.5);
        s.process(&[0.1; 5]);
        assert!(s.finish().len() <= 10);
    }
}
