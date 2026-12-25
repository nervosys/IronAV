//! Finds the pictures that no other picture needs, so that a decoder that is late can do without them.

use ironav_core::CodecId;

pub(crate) struct Disposable {
    codec: CodecId,
    /// The highest temporal layer seen in HEVC.
    top_layer: u8,
}

impl Disposable {
    pub fn new(codec: CodecId) -> Self {
        Self { codec, top_layer: 0 }
    }

    /// Whether all other pictures can be decoded without this one. Every packet should come past here. `false` when
    /// in doubt, and for codecs that hide it deep in their headers.
    pub fn is(&mut self, packet: &[u8]) -> bool {
        match self.codec {
            // nal_ref_idc is 0. All slices of a picture agree on that.
            CodecId::H264 => nal_units(packet).find(|n| matches!(n[0] & 31, 1..=5)).is_some_and(|n| n[0] >> 5 & 3 == 0),
            CodecId::Hevc => {
                let Some(n) = nal_units(packet).find(|n| n.len() > 1 && n[0] >> 1 & 63 < 32) else { return false };
                let (kind, layer) = (n[0] >> 1 & 63, (n[1] & 7).saturating_sub(1));
                self.top_layer = self.top_layer.max(layer);
                // The even types below 16 are not referred to from their own layer, but may be from a higher one.
                kind < 16 && kind % 2 == 0 && layer == self.top_layer
            }
            _ => false,
        }
    }
}

/// What follows each start code. None is empty.
fn nal_units(data: &[u8]) -> impl Iterator<Item = &[u8]> {
    data.windows(3).enumerate().filter(|(_, w)| *w == [0, 0, 1]).map(|(i, _)| &data[i + 3..]).filter(|n| !n.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h264_says_so_in_the_first_byte() {
        let mut d = Disposable::new(CodecId::H264);
        assert!(d.is(&[0, 0, 0, 1, 9, 0xf0, 0, 0, 1, 0x01, 0x9a]), "a B picture after a delimiter");
        assert!(!d.is(&[0, 0, 1, 0x41, 0x9a]));
        assert!(!d.is(&[0, 0, 1, 6, 5, 0, 0, 1, 0x65, 0x88]));
        assert!(!d.is(&[0, 0, 1]));
    }

    #[test]
    fn hevc_pictures_are_disposable_in_the_top_layer_only() {
        let mut d = Disposable::new(CodecId::Hevc);
        let unit = |kind: u8, layer: u8| [0, 0, 1, kind << 1, layer + 1, 0x80];
        assert!(d.is(&unit(0, 0)));
        assert!(!d.is(&unit(1, 0)));
        assert!(!d.is(&unit(19, 0)));
        assert!(d.is(&unit(2, 1)));
        assert!(!d.is(&unit(0, 0)), "the layer above may need it");
    }

    #[test]
    fn other_codecs_keep_everything() {
        assert!(!Disposable::new(CodecId::Vp9).is(&[0, 0, 1, 1, 1]));
    }
}
