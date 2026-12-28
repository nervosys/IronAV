use ironav_codec::av1::Av1Decoder;
use ironav_core::{Decoder, Frame, Packet};
// zz_av1 <threads> <rounds> <ivf files>
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (t, rounds): (usize, usize) = (a[1].parse().unwrap(), a[2].parse().unwrap());
    for f in &a[3..] {
        let d = std::fs::read(f).unwrap();
        let mut pk = Vec::new();
        let mut i = u16::from_le_bytes([d[6], d[7]]) as usize;
        while i + 12 <= d.len() {
            let n = u32::from_le_bytes(d[i..i + 4].try_into().unwrap()) as usize;
            pk.push(d[i + 12..i + 12 + n].to_vec());
            i += 12 + n;
        }
        let (mut best, mut h, mut n) = (f64::MAX, 0u64, 0);
        for round in 0..=rounds {
            let mut dec = Av1Decoder::with_threads(&[], t);
            n = 0; if round == 0 { h = 0xcbf29ce484222325; }
            let whole = std::time::Instant::now();
            let mut spent = 0.0;
            for k in 0..=pk.len() {
                let s = std::time::Instant::now();
                let fr = if k < pk.len() { dec.decode(&Packet { stream: 0, pts: k as i64, duration: 0, data: pk[k].clone() }) } else { dec.flush() }.unwrap();
                spent += s.elapsed().as_secs_f64();
                for f in &fr { if let Frame::Video(v) = f { n += 1; if round == 0 { for p in &v.planes { for c in p.chunks(8) { let mut b = [0u8; 8]; b[..c.len()].copy_from_slice(c); h = (h ^ u64::from_le_bytes(b)).wrapping_mul(0x100000001b3).rotate_left(23); } } } } }
            }
            let _ = spent;
            if round > 0 { best = best.min(whole.elapsed().as_secs_f64()); }
        }
        println!("{} {n} frames {h:016x} {:.1} fps", f.rsplit(['/', '\\']).next().unwrap(), n as f64 / best);
    }
}
