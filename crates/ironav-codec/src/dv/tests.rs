use super::profile::{frame_profile, PROFILES};
use super::*;

/// A frame of the given profile whose header packs say so, and whose data is `fill`.
fn header_frame(profile: usize, fill: impl Fn(usize) -> u8) -> Vec<u8> {
    let d = PROFILES[profile];
    let mut f: Vec<u8> = (0..d.frame_size).map(fill).collect();
    // the header: dsf in the first DIF block, the VAUX source pack's stype and PAL flag
    f[3] = (f[3] & 0x7f) | ((d.dsf & 1) << 7);
    let vaux = 80 * 5 + 48 + 3;
    f[vaux] = (f[vaux] & 0xe0) | d.video_stype;
    if profile == 2 {
        // the 4:1:1 PAL flavour is told apart by a non-zero APT field
        f[4] = 1;
    }
    f
}

/// A deterministic pseudo-random byte stream.
fn noise(seed: u32) -> impl Fn(usize) -> u8 {
    move |i| {
        let mut x = (i as u32).wrapping_mul(2654435761).wrapping_add(seed);
        x ^= x >> 15;
        x = x.wrapping_mul(0x2c1b3c6d);
        (x >> 13) as u8
    }
}

#[test]
fn the_profile_of_a_header_is_found() {
    for (i, d) in PROFILES.iter().enumerate() {
        if i == 2 {
            // the 4:1:1 PAL flavour is told apart by its APT field, not its stype
            continue;
        }
        let f = header_frame(i, |_| 0);
        assert_eq!(frame_profile(None, &f), Some(i), "profile {i}");
        assert_eq!(d.frame_size, f.len());
    }
}

#[test]
fn a_pal_411_frame_is_told_by_its_apt_field() {
    let mut f = header_frame(2, |_| 0);
    f[4] = 0x01;
    assert_eq!(frame_profile(None, &f), Some(2));
}

#[test]
fn every_profile_decodes_a_blank_frame_to_its_size() {
    for i in 0..PROFILES.len() {
        let d = PROFILES[i];
        let f = header_frame(i, |_| 0);
        let v = DvDecoder::new().decode_frame(&f, 7).unwrap_or_else(|e| panic!("profile {i}: {e:?}"));
        assert_eq!((v.width as usize, v.height as usize), (d.width, d.height));
        assert_eq!(v.pix_fmt, d.pix_fmt);
        assert_eq!(v.pts, 7);
        let total: usize = v.planes.iter().map(Vec::len).sum();
        let expected: usize = d.pix_fmt.planes(d.width, d.height).iter().map(|&(w, h, b)| w * h * b).sum();
        assert_eq!(total, expected, "profile {i}");
    }
}

#[test]
fn damaged_frames_decode_without_panic() {
    for i in 0..PROFILES.len() {
        for seed in 0..4u32 {
            let f = header_frame(i, noise(seed * 977 + i as u32));
            // the decode must finish: a picture or an error, never a panic or a hang
            let _ = DvDecoder::new().decode_frame(&f, 0);
        }
    }
}

#[test]
fn a_truncated_frame_is_an_error() {
    let f = header_frame(0, |_| 0);
    assert!(DvDecoder::new().decode_frame(&f[..f.len() - 1], 0).is_err());
    assert!(DvDecoder::new().decode_frame(&f[..100], 0).is_err());
}

#[test]
fn a_packet_without_a_header_is_an_error() {
    // stype 31 is no flavour's, and the frame has no QuickTime 3 filler either
    let mut f = vec![0u8; 200_000];
    f[80 * 5 + 48 + 3] = 0x1f;
    assert!(DvDecoder::new().decode_frame(&f, 0).is_err());
}

#[test]
fn the_ac_code_is_complete() {
    // every 16-bit prefix starts a code, so the lookup never meets an unassigned entry
    assert!(rl_table().iter().all(|e| e.len > 0));
}
