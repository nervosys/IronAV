//! GUI-independent state: what the user has chosen, and how that becomes an engine [`Job`].
//! Kept free of egui so it can be unit-tested.

use ironav_codec::{implemented, FILTERS};
use ironav_core::{MediaType, Result, StreamInfo};
use ironav_engine::{FilterCall, Job, Latency, OpusJob, OpusMode, OpusSignal, ProResProfile};
use ironav_formats::{find_format, open_demuxer, FormatSpec, FORMATS};
use ironav_hwaccel::{provider_codecs, Direction};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::path::Path;

/// A probed input file.
#[derive(Debug, Clone)]
pub struct Source {
    pub path: String,
    pub format: &'static str,
    pub size: u64,
    pub duration: Option<f64>,
    pub streams: Vec<StreamInfo>,
}

impl Source {
    pub fn open(path: &str) -> Result<Source> {
        let d = open_demuxer(Path::new(path))?;
        let duration = d.streams().iter().filter_map(|s| s.duration_secs()).fold(None, |a: Option<f64>, x| Some(a.map_or(x, |a| a.max(x))));
        Ok(Source {
            path: path.to_string(),
            format: d.format_name(),
            size: std::fs::metadata(path).map(|m| m.len()).unwrap_or(0),
            duration,
            streams: d.streams().to_vec(),
        })
    }

    pub fn has_media(&self, m: MediaType) -> bool {
        self.streams.iter().any(|s| s.params.media_type() == m)
    }
}

/// Container formats that can be written and that suit the source's media types.
pub fn writable_formats(src: Option<&Source>) -> Vec<&'static FormatSpec> {
    FORMATS.iter().filter(|f| f.mux && src.is_none_or(|s| s.has_media(f.media))).collect()
}

/// Codecs the engine can encode (software or linked hardware) *and* the container can hold.
pub fn encodable_codecs(f: &FormatSpec) -> Vec<&'static str> {
    let imp = implemented();
    let hw = provider_codecs(Direction::Encode);
    f.codecs
        .iter()
        .filter(|c| imp.iter().any(|i| i.codec == **c && i.encode) || hw.contains(c))
        .map(|c| c.name())
        .collect()
}

/// Codecs of `media` type the engine can encode (software or linked hardware) and `f` can hold.
pub fn encodable_codecs_for(f: &FormatSpec, media: MediaType) -> Vec<&'static str> {
    let imp = implemented();
    let hw = provider_codecs(Direction::Encode);
    f.codecs
        .iter()
        .filter(|c| c.media_type() == media)
        .filter(|c| imp.iter().any(|i| i.codec == **c && i.encode) || hw.contains(c))
        .map(|c| c.name())
        .collect()
}

/// Whether the container can store streams of `media` type.
pub fn format_supports_media(f: &FormatSpec, media: MediaType) -> bool {
    f.media == media || f.codecs.iter().any(|c| c.media_type() == media)
}

/// A curated HandBrake-style conversion preset mapping directly to declarative `Job` fields.
#[derive(Debug, Clone, Copy)]
pub struct Preset {
    pub name: &'static str,
    pub format: &'static str,
    pub suffix: &'static str,
    pub vcodec: Option<&'static str>,
    pub qp: Option<u8>,
    pub prores_profile: Option<ProResProfile>,
    pub acodec: Option<&'static str>,
    pub abitrate_kbps: Option<u32>,
}

impl Preset {
    /// Whether this preset applies to `src` (video presets require a video stream; audio-only require audio).
    pub fn fits(&self, src: &Source) -> bool {
        if self.vcodec.is_some() {
            src.has_media(MediaType::Video)
        } else {
            src.has_media(MediaType::Audio)
        }
    }
}

pub const PRESETS: &[Preset] = &[
    Preset { name: "H.264 MP4", format: "mp4", suffix: "-h264.mp4", vcodec: Some("h264"), qp: Some(23), prores_profile: None, acodec: Some("aac"), abitrate_kbps: None },
    Preset { name: "HEVC MP4", format: "mp4", suffix: "-hevc.mp4", vcodec: Some("hevc"), qp: Some(26), prores_profile: None, acodec: Some("aac"), abitrate_kbps: None },
    Preset { name: "VP9 WebM", format: "webm", suffix: "-vp9.webm", vcodec: Some("vp9"), qp: Some(30), prores_profile: None, acodec: Some("opus"), abitrate_kbps: None },
    // WebM, not MP4: the MP4 writer takes AV1 only copied from a file with its av1C record, and holds no Opus.
    Preset { name: "AV1 WebM", format: "webm", suffix: "-av1.webm", vcodec: Some("av1"), qp: Some(32), prores_profile: None, acodec: Some("opus"), abitrate_kbps: None },
    Preset { name: "ProRes HQ MOV", format: "mov", suffix: "-prores.mov", vcodec: Some("prores"), qp: None, prores_profile: Some(ProResProfile::Hq), acodec: Some("pcm_s16le"), abitrate_kbps: None },
    Preset { name: "Opus Ogg", format: "ogg", suffix: "-audio.ogg", vcodec: None, qp: None, prores_profile: None, acodec: Some("opus"), abitrate_kbps: Some(128) },
    Preset { name: "FLAC Lossless", format: "flac", suffix: "-audio.flac", vcodec: None, qp: None, prores_profile: None, acodec: Some("flac"), abitrate_kbps: None },
];

#[derive(Debug, Clone, Default)]
pub struct FilterState {
    pub enabled: bool,
    pub params: BTreeMap<String, f64>,
}

#[derive(Debug, Clone)]
pub struct Settings {
    pub format: &'static str,
    pub extra_inputs: Vec<String>,
    pub fragment_seconds: Option<f64>,
    pub vcodec: String,
    pub vbitrate_kbps: Option<u32>,
    pub qp: Option<u8>,
    pub latency: Option<Latency>,
    pub keyint: Option<u32>,
    pub refs: Option<u32>,
    pub bframes: Option<u32>,
    pub tiles: Option<String>,
    pub quarter_mv: bool,
    pub altref: Option<u32>,
    pub prores_profile: Option<ProResProfile>,
    pub acodec: String,
    pub abitrate_kbps: Option<u32>,
    pub opus: Option<OpusJob>,
    pub filters: BTreeMap<String, FilterState>,
    pub hwaccel: String,
    pub output: String,
    pub overwrite: bool,
}

impl Settings {
    /// Sensible defaults for a freshly opened source: same container if writable, stream copy.
    pub fn for_source(src: &Source) -> Option<Settings> {
        let f = writable_formats(Some(src)).into_iter().find(|f| f.name == src.format).or_else(|| writable_formats(Some(src)).into_iter().next())?;
        let mut s = Settings {
            format: f.name,
            extra_inputs: Vec::new(),
            fragment_seconds: None,
            vcodec: "copy".into(),
            vbitrate_kbps: None,
            qp: None,
            latency: None,
            keyint: None,
            refs: None,
            bframes: None,
            tiles: None,
            quarter_mv: false,
            altref: None,
            prores_profile: None,
            acodec: "copy".into(),
            abitrate_kbps: None,
            opus: None,
            filters: BTreeMap::new(),
            hwaccel: "auto".into(),
            output: String::new(),
            overwrite: false,
        };
        s.set_format(Some(src), f.name);
        Some(s)
    }

    /// Switch container; keeps `copy` when the source codec fits, else picks a valid encoder.
    pub fn set_format(&mut self, src: Option<&Source>, name: &str) {
        let Ok(f) = find_format(name) else { return };
        self.format = f.name;
        let pick_for = |media: MediaType| -> Option<String> {
            if !format_supports_media(f, media) {
                return None;
            }
            let ok = encodable_codecs_for(f, media);
            let fallback = || ["pcm_s16le", "flac", "opus", "h264", "rawvideo"].into_iter().find(|c| ok.contains(c)).or(ok.first().copied()).unwrap_or("copy").to_string();
            Some(match src.and_then(|s| s.streams.iter().find(|st| st.params.media_type() == media)) {
                Some(st) if f.codecs.contains(&st.codec) => "copy".to_string(),
                _ => fallback(),
            })
        };
        if let Some(v) = pick_for(MediaType::Video) {
            self.vcodec = v;
        }
        if let Some(a) = pick_for(MediaType::Audio) {
            self.acodec = a;
        }
        if let Some(s) = src {
            self.output = default_output(&s.path, f);
        }
    }

    pub fn spec(&self) -> &'static FormatSpec {
        find_format(self.format).expect("format name comes from the registry")
    }

    /// Apply a curated [`Preset`] cleanly, updating container, codecs, encoder params, and output path.
    pub fn apply_preset(&mut self, src: &Source, p: &Preset) {
        self.set_format(Some(src), p.format);
        self.vbitrate_kbps = None;
        self.qp = p.qp;
        self.latency = None;
        self.keyint = None;
        self.prores_profile = p.prores_profile;
        self.abitrate_kbps = p.abitrate_kbps;
        if let Some(vc) = p.vcodec {
            self.vcodec = vc.to_string();
        }
        if let Some(ac) = p.acodec {
            self.acodec = ac.to_string();
        }
        let path = Path::new(&src.path);
        let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
        self.output = path.with_file_name(format!("{stem}{}", p.suffix)).display().to_string();
    }

    pub fn job(&self, src: &Source) -> Job {
        let spec = self.spec();
        let mut j = Job {
            input: src.path.clone(),
            extra_inputs: self.extra_inputs.clone(),
            output: self.output.clone(),
            format: Some(spec.name.to_string()),
            fragment_seconds: self.fragment_seconds,
            hwaccel: self.hwaccel.clone(),
            overwrite: self.overwrite,
            ..Job::default()
        };
        let has_video = src.has_media(MediaType::Video) && format_supports_media(spec, MediaType::Video);
        let has_audio = src.has_media(MediaType::Audio) && format_supports_media(spec, MediaType::Audio);
        if has_video {
            j.video.codec = Some(self.vcodec.clone());
            if !matches!(self.vcodec.as_str(), "copy" | "none") {
                j.video.bitrate_kbps = self.vbitrate_kbps;
                j.video.qp = self.qp;
                j.video.latency = self.latency;
                // Encoder-specific options go only to the encoder that takes them (the planner refuses the rest),
                // so a value left over from another codec, preset or loaded job stays in the form, unsent.
                // By canonical name: a loaded job may say `h265`, `avc` or `H264`, which the planner accepts.
                let vc = ironav_core::CodecId::parse(&self.vcodec).map_or(self.vcodec.as_str(), |c| c.name());
                j.video.keyint = self.keyint.filter(|_| matches!(vc, "h264" | "hevc" | "vp8" | "vp9" | "av1" | "mpeg4" | "mpeg2video"));
                j.video.refs = self.refs.filter(|_| vc == "h264");
                j.video.bframes = self.bframes.filter(|_| matches!(vc, "hevc" | "mpeg4" | "mpeg2video"));
                j.video.tiles = self.tiles.clone().filter(|_| vc == "av1");
                j.video.quarter_mv = self.quarter_mv && vc == "av1";
                j.video.altref = self.altref.filter(|_| vc == "av1");
                j.video.prores_profile = self.prores_profile.filter(|_| vc == "prores");
            }
        }
        if has_audio {
            j.audio.codec = Some(self.acodec.clone());
            if !matches!(self.acodec.as_str(), "copy" | "none") {
                j.audio.bitrate_kbps = self.abitrate_kbps;
                j.audio.opus = self.opus.clone().filter(|_| ironav_core::CodecId::parse(&self.acodec).is_ok_and(|c| c.name() == "opus"));
            }
        }
        for f in FILTERS.iter().filter(|f| {
            let active = (f.media == MediaType::Video && has_video) || (f.media == MediaType::Audio && has_audio);
            active && f.params.iter().all(|p| p.ty != "string")
        }) {
            let Some(st) = self.filters.get(f.name).filter(|s| s.enabled) else { continue };
            let mut args = Map::new();
            for p in f.params {
                if let Some(v) = st.params.get(p.name).copied().or(p.default) {
                    args.insert(p.name.to_string(), Value::from(v));
                }
            }
            j.filters.push(FilterCall { name: f.name.to_string(), args });
        }
        j
    }

    /// Apply a declarative [`Job`] (for instance edited by an agent or pasted in the Agent tab)
    /// back onto this form state without dropping advanced encoder options.
    pub fn apply_job(&mut self, job: &Job) -> Result<()> {
        if let Some(fmt) = &job.format {
            self.format = find_format(fmt)?.name;
        } else if let Some(ext) = Path::new(&job.output).extension().and_then(|e| e.to_str()) {
            if let Some(spec) = FORMATS.iter().find(|f| f.mux && f.extensions.iter().any(|e| e.eq_ignore_ascii_case(ext))) {
                self.format = spec.name;
            }
        }
        self.extra_inputs = job.extra_inputs.clone();
        self.fragment_seconds = job.fragment_seconds;
        if !job.output.is_empty() {
            self.output = job.output.clone();
        }
        if let Some(v) = &job.video.codec {
            self.vcodec = v.clone();
        }
        self.vbitrate_kbps = job.video.bitrate_kbps;
        self.qp = job.video.qp;
        self.latency = job.video.latency;
        self.keyint = job.video.keyint;
        self.refs = job.video.refs;
        self.bframes = job.video.bframes;
        self.tiles = job.video.tiles.clone();
        self.quarter_mv = job.video.quarter_mv;
        self.altref = job.video.altref;
        self.prores_profile = job.video.prores_profile;
        if let Some(a) = &job.audio.codec {
            self.acodec = a.clone();
        }
        self.abitrate_kbps = job.audio.bitrate_kbps;
        self.opus = job.audio.opus.clone();
        self.hwaccel = job.hwaccel.clone();
        self.overwrite = job.overwrite;
        for st in self.filters.values_mut() {
            st.enabled = false;
        }
        for fc in &job.filters {
            let entry = self.filters.entry(fc.name.clone()).or_default();
            entry.enabled = true;
            for (k, v) in &fc.args {
                if let Some(n) = v.as_f64() {
                    entry.params.insert(k.clone(), n);
                }
            }
        }
        Ok(())
    }
}

/// `<dir>/<stem>.<ext>`, or `<stem>-converted.<ext>` when that would overwrite the source.
pub fn default_output(input: &str, f: &FormatSpec) -> String {
    let p = Path::new(input);
    let ext = f.extensions[0];
    let same = p.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext));
    let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("output");
    let name = if same { format!("{stem}-converted.{ext}") } else { format!("{stem}.{ext}") };
    p.with_file_name(name).display().to_string()
}

/// The equivalent `ironav convert` command line, for the Agent tab.
pub fn cli_line(j: &Job) -> String {
    let q = |s: &str| if s.contains([' ', '"']) { format!("\"{}\"", s.replace('"', "\\\"")) } else { s.to_string() };
    let mut c = format!("ironav convert -i {}", q(&j.input));
    for extra in &j.extra_inputs {
        c += &format!(" -i {}", q(extra));
    }
    c += &format!(" -o {}", q(&j.output));
    if let Some(f) = &j.format {
        c += &format!(" -f {f}");
    }
    if let Some(a) = &j.audio.codec {
        c += &format!(" --acodec {a}");
    }
    if let Some(b) = j.audio.bitrate_kbps {
        c += &format!(" --abitrate {b}");
    }
    if let Some(opus) = &j.audio.opus {
        if let Some(m) = opus.mode {
            let m = match m {
                OpusMode::Celt => "celt",
                OpusMode::Silk => "silk",
                OpusMode::Hybrid => "hybrid",
                OpusMode::Auto => "auto",
            };
            c += &format!(" --opus-mode {m}");
        }
        if let Some(s) = opus.signal {
            let s = match s {
                OpusSignal::Auto => "auto",
                OpusSignal::Voice => "voice",
                OpusSignal::Music => "music",
            };
            c += &format!(" --opus-signal {s}");
        }
        if let Some(ms) = opus.frame_ms {
            c += &format!(" --opus-frame-ms {ms}");
        }
        if let Some(fec) = opus.fec_loss_percent {
            c += &format!(" --opus-fec {fec}");
        }
        if opus.dtx {
            c += " --opus-dtx";
        }
    }
    if let Some(v) = &j.video.codec {
        c += &format!(" --vcodec {v}");
    }
    if let Some(b) = j.video.bitrate_kbps {
        c += &format!(" --vbitrate {b}");
    }
    if let Some(qp) = j.video.qp {
        c += &format!(" --qp {qp}");
    }
    if let Some(l) = j.video.latency {
        c += match l {
            Latency::Low => " --latency low",
            Latency::Normal => " --latency normal",
        };
    }
    if let Some(k) = j.video.keyint {
        c += &format!(" --keyint {k}");
    }
    if let Some(r) = j.video.refs {
        c += &format!(" --refs {r}");
    }
    if let Some(b) = j.video.bframes {
        c += &format!(" --bframes {b}");
    }
    if let Some(t) = &j.video.tiles {
        c += &format!(" --tiles {t}");
    }
    if j.video.quarter_mv {
        c += " --quarter-mv";
    }
    if let Some(a) = j.video.altref {
        c += &format!(" --altref {a}");
    }
    if let Some(p) = j.video.prores_profile {
        let p = match p {
            ProResProfile::Proxy => "proxy",
            ProResProfile::Lt => "lt",
            ProResProfile::Standard => "standard",
            ProResProfile::Hq => "hq",
            ProResProfile::Fourfour => "4444",
            ProResProfile::FourfourXq => "4444xq",
        };
        c += &format!(" --prores-profile {p}");
    }
    if let Some(fs) = j.fragment_seconds {
        c += &format!(" --fragment-seconds {fs}");
    }
    for f in &j.filters {
        let args: Vec<String> = f.args.iter().map(|(k, v)| format!("{k}={v}")).collect();
        c += &format!(" --filter {}{}", f.name, if args.is_empty() { String::new() } else { format!(":{}", args.join(",")) });
    }
    if j.hwaccel != "auto" {
        c += &format!(" --hwaccel {}", j.hwaccel);
    }
    if j.overwrite {
        c += " -y";
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use ironav_core::{CodecId, Rational, StreamParams};

    fn wav_source() -> Source {
        Source {
            path: "C:/media/my song.wav".into(),
            format: "wav",
            size: 1000,
            duration: Some(1.0),
            streams: vec![StreamInfo {
                index: 0,
                codec: CodecId::PcmS16Le,
                time_base: Rational::new(1, 48000),
                duration: Some(48000),
                bits: Some(16),
                extradata: Vec::new(),
                lead_in: 0,
                params: StreamParams::Audio { sample_rate: 48000, channels: 2 },
            }],
        }
    }

    #[test]
    fn audio_source_only_offers_audio_containers() {
        let fmts = writable_formats(Some(&wav_source()));
        let names: Vec<_> = fmts.iter().map(|f| f.name).collect();
        assert!(names.contains(&"wav") && names.contains(&"flac"), "{names:?}");
        assert!(fmts.iter().all(|f| f.media == MediaType::Audio), "video containers must not be offered for audio");
    }

    #[test]
    fn switching_to_flac_picks_flac_and_back_to_wav_avoids_pcm_u8() {
        let src = wav_source();
        let mut s = Settings::for_source(&src).unwrap();
        s.set_format(Some(&src), "flac");
        assert_eq!(s.acodec, "flac");
        assert!(s.output.ends_with(".flac"), "{}", s.output);
        // A FLAC source going to WAV must not default to the lossy-feeling first-listed pcm_u8.
        let mut flac_src = src.clone();
        flac_src.streams[0].codec = ironav_core::CodecId::Flac;
        s.set_format(Some(&flac_src), "wav");
        assert_eq!(s.acodec, "pcm_s16le");
    }

    #[test]
    fn defaults_copy_and_avoid_clobbering_source() {
        let src = wav_source();
        let s = Settings::for_source(&src).unwrap();
        assert_eq!(s.acodec, "copy");
        assert!(s.output.ends_with("my song-converted.wav"), "{}", s.output);
    }

    #[test]
    fn job_includes_only_enabled_filters_with_defaults() {
        let src = wav_source();
        let mut s = Settings::for_source(&src).unwrap();
        s.acodec = "pcm_f32le".into();
        s.filters.insert("volume".into(), FilterState { enabled: true, params: BTreeMap::from([("gain".to_string(), 0.5)]) });
        s.filters.insert("hflip".into(), FilterState { enabled: true, params: BTreeMap::new() }); // video filter: ignored for wav
        s.filters.insert("deinterlace".into(), FilterState { enabled: true, params: BTreeMap::from([("mode".to_string(), 1.0)]) }); // likewise
        let j = s.job(&src);
        assert_eq!(j.audio.codec.as_deref(), Some("pcm_f32le"));
        assert!(j.video.codec.is_none());
        assert_eq!(j.filters.len(), 1);
        assert_eq!(j.filters[0].args["gain"], 0.5);
        // Paths with spaces are quoted; the output separator is platform-native.
        let expected = format!("ironav convert -i \"C:/media/my song.wav\" -o \"{}\" -f wav --acodec pcm_f32le --filter volume:gain=0.5", j.output);
        assert_eq!(cli_line(&j), expected);
        assert!(j.output.ends_with("my song-converted.wav"));
    }

    #[test]
    fn job_from_gui_passes_engine_planner() {
        let dir = std::env::temp_dir().join(format!("ironav-gui-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("a.wav");
        let mut f = Vec::new();
        let data = [0u8; 400];
        f.extend_from_slice(b"RIFF\0\0\0\0WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data");
        f.extend_from_slice(&(data.len() as u32).to_le_bytes());
        f.extend_from_slice(&data);
        std::fs::write(&p, f).unwrap();
        let src = Source::open(p.to_str().unwrap()).unwrap();
        let s = Settings::for_source(&src).unwrap();
        let plan = ironav_engine::plan(&s.job(&src)).unwrap();
        assert_eq!(plan.steps.len(), 1);
    }

    #[test]
    fn apply_job_round_trips_into_settings_and_cli_line_covers_advanced_options() {
        let src = wav_source();
        let mut s = Settings::for_source(&src).unwrap();
        let mut job: Job = serde_json::from_value(serde_json::json!({
            "input": "C:/media/my song.wav",
            "extra_inputs": ["C:/media/voice.wav"],
            "output": "C:/media/out.mp4",
            "format": "mp4",
            "fragment_seconds": 2.0,
            "audio": { "codec": "opus", "bitrate_kbps": 128, "opus": { "mode": "hybrid", "signal": "voice", "frame_ms": 20.0, "fec_loss_percent": 10, "dtx": true } },
            "video": { "codec": "h264", "qp": 20, "latency": "low", "keyint": 30, "refs": 2, "bframes": 0 },
            "filters": [{ "name": "volume", "args": { "gain": 0.75 } }],
            "hwaccel": "off",
            "overwrite": true
        }))
        .unwrap();
        s.apply_job(&job).unwrap();
        assert_eq!(s.format, "mp4");
        assert_eq!(s.acodec, "opus");
        assert_eq!(s.vcodec, "h264");
        assert_eq!(s.hwaccel, "off");
        assert!(s.overwrite);
        assert!(s.filters["volume"].enabled);
        assert_eq!(s.filters["volume"].params["gain"], 0.75);
        assert_eq!(s.qp, Some(20));
        assert_eq!(s.latency, Some(Latency::Low));
        assert_eq!(s.keyint, Some(30));
        assert_eq!(s.refs, Some(2));
        assert_eq!(s.bframes, Some(0));
        assert_eq!(s.abitrate_kbps, Some(128));
        assert_eq!(s.fragment_seconds, Some(2.0));
        assert_eq!(s.extra_inputs, vec!["C:/media/voice.wav".to_string()]);
        assert!(s.opus.as_ref().is_some_and(|o| o.dtx && o.fec_loss_percent == Some(10)));

        let cli = cli_line(&job);
        for flag in [
            "-i \"C:/media/my song.wav\"",
            "-i C:/media/voice.wav",
            "-o C:/media/out.mp4",
            "-f mp4",
            "--acodec opus",
            "--abitrate 128",
            "--opus-mode hybrid",
            "--opus-signal voice",
            "--opus-frame-ms 20",
            "--opus-fec 10",
            "--opus-dtx",
            "--vcodec h264",
            "--qp 20",
            "--latency low",
            "--keyint 30",
            "--refs 2",
            "--bframes 0",
            "--fragment-seconds 2",
            "--filter volume:gain=0.75",
            "--hwaccel off",
            "-y",
        ] {
            assert!(cli.contains(flag), "missing '{flag}' in {cli}");
        }
        job.video.codec = Some("av1".into());
        job.video.tiles = Some("2x1".into());
        job.video.quarter_mv = true;
        job.video.altref = Some(8);
        let av1_cli = cli_line(&job);
        assert!(av1_cli.contains("--tiles 2x1") && av1_cli.contains("--quarter-mv") && av1_cli.contains("--altref 8"), "{av1_cli}");
    }

    #[test]
    fn multistream_video_source_exposes_both_video_and_audio_codecs_for_mp4() {
        let mp4 = find_format("mp4").unwrap();
        assert!(format_supports_media(mp4, MediaType::Video));
        assert!(format_supports_media(mp4, MediaType::Audio));
        let av_src = Source {
            path: "C:/media/clip.mp4".into(),
            format: "mp4",
            size: 4096,
            duration: Some(2.0),
            streams: vec![
                StreamInfo {
                    index: 0,
                    codec: CodecId::H264,
                    time_base: Rational::new(1, 30),
                    duration: Some(60),
                    bits: None,
                    extradata: Vec::new(),
                    lead_in: 0,
                    params: StreamParams::Video { width: 320, height: 240, pix_fmt: ironav_core::PixelFormat::Yuv420p, frame_rate: Rational::new(30, 1) },
                },
                StreamInfo {
                    index: 1,
                    codec: CodecId::Aac,
                    time_base: Rational::new(1, 48000),
                    duration: Some(96000),
                    bits: None,
                    extradata: Vec::new(),
                    lead_in: 0,
                    params: StreamParams::Audio { sample_rate: 48000, channels: 2 },
                },
            ],
        };
        let s = Settings::for_source(&av_src).unwrap();
        let j = s.job(&av_src);
        assert_eq!(j.video.codec.as_deref(), Some("copy"));
        assert_eq!(j.audio.codec.as_deref(), Some("copy"));

        // Curated presets fit and populate container/codecs/QP cleanly
        let mut ps = s.clone();
        let h264 = PRESETS.iter().find(|p| p.name == "H.264 MP4").unwrap();
        assert!(h264.fits(&av_src));
        ps.apply_preset(&av_src, h264);
        let pj = ps.job(&av_src);
        assert_eq!(pj.video.codec.as_deref(), Some("h264"));
        assert_eq!(pj.video.qp, Some(23));
        assert_eq!(pj.audio.codec.as_deref(), Some("aac"));
        assert!(pj.output.ends_with("-h264.mp4"));

        let flac = PRESETS.iter().find(|p| p.name == "FLAC Lossless").unwrap();
        assert!(flac.fits(&av_src));
        ps.apply_preset(&av_src, flac);
        let fj = ps.job(&av_src);
        assert_eq!(fj.format.as_deref(), Some("flac"));
        assert_eq!(fj.audio.codec.as_deref(), Some("flac"));
    }
    #[test]
    fn every_preset_plans_on_a_real_clip_even_with_another_encoders_options_left_over() {
        let clip = concat!(env!("CARGO_MANIFEST_DIR"), "/../ironav-engine/tests/data/bframes_aac.mkv");
        let src = Source::open(clip).unwrap();
        let out_dir = std::env::temp_dir();
        for p in PRESETS.iter().filter(|p| p.fits(&src)) {
            let mut s = Settings::for_source(&src).unwrap();
            // What a loaded job or an earlier codec choice can leave behind: options only one encoder takes.
            s.refs = Some(4);
            s.bframes = Some(2);
            s.tiles = Some("2x1".into());
            s.quarter_mv = true;
            s.altref = Some(4);
            s.prores_profile = Some(ProResProfile::Hq);
            s.opus = Some(OpusJob::default());
            s.apply_preset(&src, p);
            let name = Path::new(&s.output).file_name().unwrap().to_owned();
            s.output = out_dir.join(name).display().to_string();
            let job = s.job(&src);
            if let Err(e) = ironav_engine::plan(&job) {
                panic!("preset {:?} builds a job the planner refuses: {}\n{}", p.name, e.message, serde_json::to_string_pretty(&job).unwrap());
            }
        }
        // The ProRes preset, then another codec in the Video codec box: its profile stays in the form, unsent.
        let mut s = Settings::for_source(&src).unwrap();
        s.apply_preset(&src, PRESETS.iter().find(|p| p.vcodec == Some("prores")).unwrap());
        (s.refs, s.bframes, s.opus) = (Some(4), Some(2), Some(OpusJob::default()));
        s.output = out_dir.join("prores-then-h264.mov").display().to_string();
        s.vcodec = "h264".into();
        assert!(ironav_engine::plan(&s.job(&src)).is_ok(), "a hidden ProRes profile must not reach an h264 job");
        assert_eq!(s.prores_profile, Some(ProResProfile::Hq), "switching back to prores finds it again");

        // A loaded job may name codecs by alias or in capitals, as the planner allows: their options still go.
        s.vcodec = "H265".into();
        s.acodec = "OPUS".into();
        let job = s.job(&src);
        assert_eq!((job.video.bframes, job.video.refs), (Some(2), None), "hevc by its alias keeps B-frames");
        assert!(job.audio.opus.is_some(), "opus in capitals keeps its settings");
        s.vcodec = "avc".into();
        assert_eq!(s.job(&src).video.refs, Some(4), "h264 by its alias keeps refs");
    }
}
