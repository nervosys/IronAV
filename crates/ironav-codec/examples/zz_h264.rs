use ironav_codec::h264::H264Decoder;
use ironav_core::{Decoder, Frame, Packet};
// zz_h264 <threads> <rounds> <annex-b files with access unit delimiters>
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (t, rounds): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    for f in &a[3..] {
        let d = std::fs::read(f).unwrap();
        let mut at: Vec<usize> = (0..d.len() - 4).filter(|&i| d[i..i + 4] == [0, 0, 0, 1] && d[i + 4] & 31 == 9).collect();
        at.push(d.len());
        let (mut best, mut h, mut n) = (f64::MAX, 0u64, 0);
        for round in 0..=rounds {
            let mut dec = H264Decoder::with_threads(t);
            n = 0; if round == 0 { h = 0xcbf29ce484222325; }
            let whole = std::time::Instant::now();
            let mut spent = 0.0;
            for k in 0..at.len() {
                let p = (k + 1 < at.len()).then(|| Packet { stream: 0, pts: k as i64, duration: 0, data: d[at[k]..at[k + 1]].to_vec() });
                let s = std::time::Instant::now();
                let fr = match &p { Some(p) => dec.decode(p), None => dec.flush() }.unwrap();
                spent += s.elapsed().as_secs_f64();
                for f in &fr { if let Frame::Video(v) = f { n += 1; if round == 0 { for p in &v.planes { for c in p.chunks(8) { let mut b = [0u8; 8]; b[..c.len()].copy_from_slice(c); h = (h ^ u64::from_le_bytes(b)).wrapping_mul(0x100000001b3).rotate_left(23); } } } } }
            }
            let _ = spent;
            if round > 0 { best = best.min(whole.elapsed().as_secs_f64()); }
        }
        println!("{} {n} frames {h:016x} {:.1} fps", f.rsplit(['/', '\\']).next().unwrap(), n as f64 / best);
    }
}
