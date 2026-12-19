//! Audio track discovery and decoding for `--speech` mode.
//!
//! Container audio is decoded in-binary with symphonia (Matroska MKV/WebM
//! and plain audio files: WAV, FLAC, MP3, MP4/M4A, OGG, ...). Codecs
//! symphonia lacks (AC-3, E-AC-3, DTS, TrueHD, Opus, ...) and MPEG-TS
//! inputs — which symphonia does not demux at all — fall back to an ffmpeg
//! subprocess (see [`ffmpeg`]). Output is always 16 kHz mono float, what
//! whisper.cpp consumes.

pub mod ffmpeg;
mod resample;

pub use resample::{Resampler, TARGET_RATE};

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use symphonia::core::audio::GenericAudioBufferRef;
use symphonia::core::codecs::audio::{AudioCodecId, AudioDecoderOptions};
use symphonia::core::codecs::CodecParameters;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, Track};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;
use symphonia::core::units::TimeBase;
use symphonia::default::{get_codecs, get_probe};

use crate::mkvpull::MkvPuller;

/// What kind of input file this is, for audio purposes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputKind {
    /// Matroska (MKV/WebM); track metadata comes from our own MKV parser.
    Mkv,
    /// MPEG transport stream (M2TS/TS); ffmpeg-only.
    Ts,
    /// A plain audio file (WAV/FLAC/MP3/M4A/OGG/...); symphonia probes it.
    AudioFile,
}

/// One audio track as presented to the user via `--list`/`--track`.
#[derive(Debug, Clone)]
pub struct AudioTrackInfo {
    /// User-facing track ID: the Matroska TrackNumber for MKV, the 0-based
    /// audio-stream ordinal otherwise.
    pub track_id: u32,
    /// 0-based index among the file's audio tracks (ffmpeg `-map 0:a:N`).
    pub ordinal: usize,
    pub codec: Option<String>,
    pub language: Option<String>,
    pub name: Option<String>,
    pub channels: Option<u16>,
    pub sample_rate: Option<u32>,
    pub flag_default: bool,
}

/// Fully decoded audio: 16 kHz mono float samples plus the presentation
/// time (ms) of the first sample on the file's timeline.
pub struct DecodedAudio {
    pub samples: Vec<f32>,
    pub first_sample_ms: f64,
}

/// An opened input file with its audio track list.
pub struct AudioSource {
    path: PathBuf,
    kind: InputKind,
    tracks: Vec<AudioTrackInfo>,
}

/// Why a symphonia decode attempt cannot proceed with symphonia.
enum DecodeError {
    /// The codec (or container) is not covered by symphonia's decoders;
    /// the caller may fall back to ffmpeg.
    Unsupported(String),
    /// A hard failure — falling back would not help.
    Other(anyhow::Error),
}

impl AudioSource {
    /// Open the file, detect its kind, and enumerate the audio tracks.
    pub fn open(path: &Path) -> Result<Self> {
        let mut magic = [0u8; 4];
        let is_ebml = File::open(path)
            .and_then(|mut f| f.read_exact(&mut magic))
            .is_ok()
            && magic == [0x1A, 0x45, 0xDF, 0xA3];

        if is_ebml {
            let puller = MkvPuller::open(path)
                .with_context(|| format!("failed to parse MKV metadata of {}", path.display()))?;
            let tracks = puller
                .audio_tracks()
                .iter()
                .enumerate()
                .map(|(ordinal, t)| AudioTrackInfo {
                    track_id: t.track_number as u32,
                    ordinal,
                    codec: t.codec_id.clone(),
                    language: t.language.clone(),
                    name: t.name.clone(),
                    channels: t.channels,
                    sample_rate: t.sample_rate,
                    flag_default: t.flag_default.unwrap_or(false),
                })
                .collect::<Vec<_>>();
            if tracks.is_empty() {
                bail!("no audio tracks found in {}", path.display());
            }
            return Ok(Self {
                path: path.to_path_buf(),
                kind: InputKind::Mkv,
                tracks,
            });
        }

        if is_mpegts(path)? {
            let tracks = ffmpeg::probe_audio_tracks(path)?
                .into_iter()
                .map(|t| AudioTrackInfo {
                    track_id: t.audio_ordinal as u32,
                    ordinal: t.audio_ordinal,
                    codec: Some(t.codec),
                    language: t.language,
                    name: None,
                    channels: t.channels,
                    sample_rate: t.sample_rate,
                    flag_default: false,
                })
                .collect::<Vec<_>>();
            if tracks.is_empty() {
                bail!("no audio tracks found in {}", path.display());
            }
            return Ok(Self {
                path: path.to_path_buf(),
                kind: InputKind::Ts,
                tracks,
            });
        }

        match probe_audio_file(path) {
            Ok(tracks) if !tracks.is_empty() => Ok(Self {
                path: path.to_path_buf(),
                kind: InputKind::AudioFile,
                tracks,
            }),
            Ok(_) => bail!("no audio tracks found in {}", path.display()),
            Err(e) => {
                let why = e
                    .chain()
                    .next()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| e.to_string());
                bail!(
                    "{}: not a supported --speech input ({why}). Supported: MKV/WebM \
                     with an audio track, M2TS/TS (needs ffmpeg), and plain audio \
                     files (WAV/FLAC/MP3/M4A/OGG/...)",
                    path.display()
                )
            }
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn kind(&self) -> InputKind {
        self.kind
    }

    pub fn tracks(&self) -> &[AudioTrackInfo] {
        &self.tracks
    }

    /// Decode `track` (optionally trimmed to `[start_ms, end_ms)`) to
    /// 16 kHz mono float samples.
    pub fn decode(
        &self,
        track: &AudioTrackInfo,
        start_ms: Option<f64>,
        end_ms: Option<f64>,
    ) -> Result<DecodedAudio> {
        if let (Some(s), Some(e)) = (start_ms, end_ms) {
            if e <= s {
                bail!("--end ({e} ms) must be after --start ({s} ms)");
            }
        }
        match self.kind {
            // Symphonia does not demux MPEG-TS; ffmpeg handles it natively.
            InputKind::Ts => ffmpeg::decode(&self.path, Some(track.ordinal), start_ms, end_ms),
            InputKind::Mkv | InputKind::AudioFile => {
                match symphonia_decode(&self.path, self.kind, track, start_ms, end_ms) {
                    Ok(d) => Ok(d),
                    Err(DecodeError::Unsupported(why)) => {
                        if !ffmpeg::available() {
                            bail!(
                                "audio track {} uses {}, which symphonia cannot decode, \
                                 and ffmpeg was not found in PATH (install ffmpeg to \
                                 transcribe this track)",
                                track.track_id,
                                track.codec.as_deref().unwrap_or("an unknown codec")
                            );
                        }
                        eprintln!(
                            "note: track {} ({}) is not natively decodable ({why}); \
                             falling back to ffmpeg",
                            track.track_id,
                            track.codec.as_deref().unwrap_or("?")
                        );
                        ffmpeg::decode(&self.path, Some(track.ordinal), start_ms, end_ms)
                    }
                    Err(DecodeError::Other(e)) => Err(e),
                }
            }
        }
    }
}

/// Pick the track to transcribe: the single requested `--track`, else the
/// default-flagged one, else the only one. Mirrors [`crate::extract`]'s
/// subtitle selection.
pub fn select_audio_track<'a>(
    tracks: &'a [AudioTrackInfo],
    requested: Option<&[u32]>,
) -> Result<&'a AudioTrackInfo> {
    if tracks.is_empty() {
        bail!("no audio tracks found in the file");
    }
    if let Some(ids) = requested {
        if ids.len() != 1 {
            bail!(
                "--speech transcribes one audio track at a time, but {} tracks were \
                 requested; pass a single --track",
                ids.len()
            );
        }
        let id = ids[0];
        return tracks.iter().find(|t| t.track_id == id).ok_or_else(|| {
            let available: Vec<u32> = tracks.iter().map(|t| t.track_id).collect();
            anyhow::anyhow!("unknown audio track {id}; available: {available:?}")
        });
    }
    if let Some(d) = tracks.iter().find(|t| t.flag_default) {
        return Ok(d);
    }
    if tracks.len() == 1 {
        return Ok(&tracks[0]);
    }
    let list: Vec<String> = tracks
        .iter()
        .map(|t| format!("{} ({})", t.track_id, t.codec.as_deref().unwrap_or("?")))
        .collect();
    bail!(
        "multiple audio tracks found [{}]; pick one with --track",
        list.join(", ")
    );
}

/// MPEG-TS sync check: 0x47 every 188 bytes (plain TS), or — for M2TS as
/// written by Blu-ray/AVCHD recorders — at 4 + 192*n, because every
/// 188-byte TS packet is preceded by a 4-byte TP_Extra_Header.
fn is_mpegts(path: &Path) -> Result<bool> {
    let mut f = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut buf = [0u8; 192 * 4];
    if f.read_exact(&mut buf).is_err() {
        return Ok(false);
    }
    let sync = |off: usize| buf[off] == 0x47;
    let ts188 = [sync(0), sync(188), sync(376), sync(564)]
        .iter()
        .filter(|b| **b)
        .count();
    let ts192 = [sync(4), sync(196), sync(388)]
        .iter()
        .filter(|b| **b)
        .count();
    Ok(ts188 >= 3 || ts192 >= 3)
}

/// MKV codec IDs symphonia (with the features rustitles enables: default +
/// aac + mpa + isomp4) decodes natively. Everything else — AC-3, E-AC-3,
/// DTS, TrueHD, Opus, ALAC, ... — goes to ffmpeg.
fn mkv_codec_natively_supported(codec: &str) -> bool {
    matches!(
        codec,
        "A_AAC"
            | "A_FLAC"
            | "A_VORBIS"
            | "A_MPEG/L1"
            | "A_MPEG/L2"
            | "A_MPEG/L3"
            | "A_PCM/INT/LIT"
            | "A_PCM/INT/BIG"
            | "A_PCM/FLOAT/IEEE"
    )
}

/// Enumerate a plain audio file's audio tracks via symphonia's probe.
fn probe_audio_file(path: &Path) -> Result<Vec<AudioTrackInfo>> {
    let format = open_format(path)?;
    let mut ordinal = 0;
    let mut tracks = Vec::new();
    for t in format.tracks() {
        let Some(CodecParameters::Audio(p)) = t.codec_params.as_ref() else {
            continue;
        };
        tracks.push(AudioTrackInfo {
            track_id: ordinal as u32,
            ordinal,
            codec: Some(
                codec_name(&p.codec)
                    .map(str::to_string)
                    .unwrap_or_else(|| p.codec.to_string()),
            ),
            language: t.language.clone(),
            name: None,
            channels: p.channels.as_ref().map(|c| c.count() as u16),
            sample_rate: p.sample_rate,
            flag_default: false,
        });
        ordinal += 1;
    }
    Ok(tracks)
}

/// Open `path` with symphonia's probe (extension-hinted).
fn open_format(path: &Path) -> Result<Box<dyn symphonia::core::formats::FormatReader>> {
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());
    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }
    get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .with_context(|| format!("symphonia could not probe {}", path.display()))
}

/// Display name for a well-known audio codec ID.
fn codec_name(id: &AudioCodecId) -> Option<&'static str> {
    use symphonia::core::codecs::audio::well_known as wk;
    let name = match *id {
        wk::CODEC_ID_AAC => "AAC",
        wk::CODEC_ID_FLAC => "FLAC",
        wk::CODEC_ID_VORBIS => "Vorbis",
        wk::CODEC_ID_MP1 => "MP1",
        wk::CODEC_ID_MP2 => "MP2",
        wk::CODEC_ID_MP3 => "MP3",
        wk::CODEC_ID_ALAC => "ALAC",
        wk::CODEC_ID_AC3 => "AC-3",
        wk::CODEC_ID_EAC3 => "E-AC-3",
        wk::CODEC_ID_OPUS => "Opus",
        wk::CODEC_ID_TRUEHD => "TrueHD",
        _ if matches!(
            *id,
            wk::CODEC_ID_PCM_S8
                | wk::CODEC_ID_PCM_U8
                | wk::CODEC_ID_PCM_S16LE
                | wk::CODEC_ID_PCM_S16BE
                | wk::CODEC_ID_PCM_S24LE
                | wk::CODEC_ID_PCM_S24BE
                | wk::CODEC_ID_PCM_S32LE
                | wk::CODEC_ID_PCM_S32BE
                | wk::CODEC_ID_PCM_F32LE
                | wk::CODEC_ID_PCM_F32BE
        ) =>
        {
            "PCM"
        }
        _ => return None,
    };
    Some(name)
}

/// Decode one track with symphonia: demux, decode, mix to mono, resample
/// to 16 kHz, and trim to the requested time range.
fn symphonia_decode(
    path: &Path,
    kind: InputKind,
    track: &AudioTrackInfo,
    start_ms: Option<f64>,
    end_ms: Option<f64>,
) -> std::result::Result<DecodedAudio, DecodeError> {
    // MKV: cheap pre-check on the codec string avoids a doomed symphonia
    // attempt (and a confusing error) for AC-3 & co.
    if kind == InputKind::Mkv {
        if let Some(codec) = track.codec.as_deref() {
            if !mkv_codec_natively_supported(codec) {
                return Err(DecodeError::Unsupported(format!(
                    "codec {codec} is not covered by symphonia"
                )));
            }
        }
    }

    let mut format = open_format(path).map_err(DecodeError::Other)?;

    // Select the track and build its decoder; all borrows of `format` end
    // with this block so the packet loop can take it mutably.
    let (track_id, src_rate, channels, time_base, mut decoder) = {
        let audio_tracks: Vec<&Track> = format
            .tracks()
            .iter()
            .filter(|t| matches!(t.codec_params, Some(CodecParameters::Audio(_))))
            .collect();
        let selected = match kind {
            InputKind::Mkv => audio_tracks
                .iter()
                .find(|t| t.id == track.track_id)
                .copied(),
            _ => audio_tracks.get(track.ordinal).copied(),
        }
        .ok_or_else(|| {
            DecodeError::Other(anyhow::anyhow!(
                "audio track {} not found by symphonia in {}",
                track.track_id,
                path.display()
            ))
        })?;

        let params = match selected.codec_params.as_ref() {
            Some(CodecParameters::Audio(p)) => p,
            _ => {
                return Err(DecodeError::Other(anyhow::anyhow!(
                    "track {} has no audio codec parameters",
                    track.track_id
                )))
            }
        };
        let src_rate = params.sample_rate.unwrap_or(0);
        if src_rate == 0 {
            return Err(DecodeError::Other(anyhow::anyhow!(
                "track {} has no sample rate",
                track.track_id
            )));
        }
        let channels = params
            .channels
            .as_ref()
            .map(|c| c.count())
            .unwrap_or(1)
            .max(1);
        let decoder = get_codecs()
            .make_audio_decoder(params, &AudioDecoderOptions::default())
            .map_err(|e| DecodeError::Unsupported(format!("symphonia has no decoder: {e}")))?;
        let time_base = selected
            .time_base
            .unwrap_or_else(|| TimeBase::try_from_recip(src_rate).unwrap());
        (selected.id, src_rate, channels, time_base, decoder)
    };

    let mut resampler = Resampler::new(src_rate);
    let mut samples: Vec<f32> = Vec::new();
    let mut mono: Vec<f32> = Vec::new();
    let mut first_sample_ms: Option<f64> = None;
    let mut skipped = 0usize;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(p)) => p,
            Ok(None) => break,
            Err(e) => {
                let at_ms = first_sample_ms.unwrap_or(0.0)
                    + samples.len() as f64 / TARGET_RATE as f64 * 1000.0;
                return Err(DecodeError::Other(anyhow::anyhow!(
                    "demux error on track {track_id} at ~{at_ms:.0} ms: {e}"
                )));
            }
        };
        if packet.track_id != track_id {
            continue;
        }
        if first_sample_ms.is_none() {
            let t = time_base.calc_time_saturating(packet.pts);
            first_sample_ms = Some((t.as_millis() as f64).max(0.0));
        }
        let buf = match decoder.decode(&packet) {
            Ok(b) => b,
            // Corrupt packets are common at stream seams; skip and continue.
            Err(symphonia::core::errors::Error::DecodeError(_)) => {
                skipped += 1;
                continue;
            }
            Err(e) => {
                return Err(DecodeError::Other(anyhow::anyhow!(
                    "decode error on track {track_id}: {e}"
                )))
            }
        };
        if buf.is_empty() {
            continue;
        }
        mono.clear();
        append_mono(&buf, channels, &mut mono);
        resampler.process(&mono, &mut samples);
    }
    resampler.finish(&mut samples);
    let _ = decoder.finalize();

    if skipped > 0 {
        eprintln!("warning: skipped {skipped} undecodable audio packet(s)");
    }
    if samples.is_empty() {
        return Err(DecodeError::Other(anyhow::anyhow!(
            "decoded no audio samples from track {track_id}"
        )));
    }

    // Trim to [start, end) in the resampled buffer.
    let mut offset_ms = first_sample_ms.unwrap_or(0.0);
    if let Some(s) = start_ms {
        let idx = ((s - offset_ms) * TARGET_RATE as f64 / 1000.0)
            .round()
            .max(0.0) as usize;
        if idx >= samples.len() {
            return Err(DecodeError::Other(anyhow::anyhow!(
                "--start ({s} ms) is past the end of the audio"
            )));
        }
        samples.drain(..idx);
        offset_ms += idx as f64 * 1000.0 / TARGET_RATE as f64;
    }
    if let Some(e) = end_ms {
        let keep = ((e - offset_ms) * TARGET_RATE as f64 / 1000.0)
            .round()
            .max(0.0) as usize;
        samples.truncate(keep.min(samples.len()));
    }

    Ok(DecodedAudio {
        samples,
        first_sample_ms: offset_ms,
    })
}

/// Mix one decoded buffer down to mono float, appending to `out`.
///
/// Planar buffers (FLAC/ALAC/Vorbis/...) average their planes; interleaved
/// buffers (AAC/MP3/PCM) average channel groups. A mono planar buffer has
/// one plane and takes the interleaved path, which is equivalent.
fn append_mono(buf: &GenericAudioBufferRef<'_>, channels: usize, out: &mut Vec<f32>) {
    if buf.num_planes() > 1 {
        let mut planes: Vec<Vec<f32>> = Vec::new();
        buf.copy_to_vecs_planar(&mut planes);
        let n = planes.iter().map(|p| p.len()).min().unwrap_or(0);
        let denom = planes.len().max(1) as f32;
        for i in 0..n {
            let mut acc = 0.0f32;
            for p in &planes {
                acc += p[i];
            }
            out.push(acc / denom);
        }
    } else {
        let mut il: Vec<f32> = Vec::new();
        buf.copy_to_vec_interleaved(&mut il);
        let ch = channels.max(1);
        let denom = ch as f32;
        for frame in il.chunks(ch) {
            let mut acc = 0.0f32;
            for &v in frame {
                acc += v;
            }
            out.push(acc / denom);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mkv_native_codec_list() {
        assert!(mkv_codec_natively_supported("A_AAC"));
        assert!(mkv_codec_natively_supported("A_FLAC"));
        assert!(mkv_codec_natively_supported("A_VORBIS"));
        assert!(mkv_codec_natively_supported("A_MPEG/L3"));
        assert!(mkv_codec_natively_supported("A_PCM/INT/LIT"));
        assert!(!mkv_codec_natively_supported("A_AC3"));
        assert!(!mkv_codec_natively_supported("A_EAC3"));
        assert!(!mkv_codec_natively_supported("A_DTS"));
        assert!(!mkv_codec_natively_supported("A_OPUS"));
        assert!(!mkv_codec_natively_supported("A_TRUEHD"));
        assert!(!mkv_codec_natively_supported("A_ALAC"));
    }

    fn info(track_id: u32, flag_default: bool) -> AudioTrackInfo {
        AudioTrackInfo {
            track_id,
            ordinal: (track_id - 1) as usize,
            codec: Some("A_AAC".into()),
            language: None,
            name: None,
            channels: None,
            sample_rate: None,
            flag_default,
        }
    }

    #[test]
    fn select_single_default_and_errors() {
        let tracks = vec![info(1, false), info(2, true)];
        // Default flag wins over "first".
        assert_eq!(select_audio_track(&tracks, None).unwrap().track_id, 2);
        assert_eq!(select_audio_track(&tracks, Some(&[1])).unwrap().track_id, 1);
        assert!(select_audio_track(&tracks, Some(&[9])).is_err());
        assert!(select_audio_track(&tracks, Some(&[1, 2])).is_err());

        let single = vec![info(1, false)];
        assert_eq!(select_audio_track(&single, None).unwrap().track_id, 1);
        assert!(select_audio_track(&[], None).is_err());
    }

    /// Write `packets` 188-byte TS packets to `path`, optionally each
    /// preceded by a 4-byte TP_Extra_Header (the M2TS layout).
    fn write_ts_packets(path: &Path, packets: usize, m2ts: bool) {
        let mut data = Vec::new();
        for i in 0..packets {
            let mut pkt = [0u8; 188];
            pkt[0] = 0x47;
            if m2ts {
                // TP_Extra_Header: two reserved '01' bits, then a 30-bit
                // arrival time stamp (27 MHz).
                let ats = 27_000 * i as u32;
                data.push(0x40 | ((ats >> 24) & 0x3F) as u8);
                data.extend_from_slice(&ats.to_be_bytes()[1..]);
            }
            data.extend_from_slice(&pkt);
        }
        std::fs::write(path, data).unwrap();
    }

    #[test]
    fn is_mpegts_detects_plain_ts_and_m2ts() {
        let dir = std::env::temp_dir().join("rustitles-is-mpegts-test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let ts = dir.join("plain.ts");
        write_ts_packets(&ts, 8, false);
        assert!(is_mpegts(&ts).unwrap(), "188-byte TS packets");

        // Real M2TS syncs at 4 + 192*n, not 192*n.
        let m2ts = dir.join("clip.m2ts");
        write_ts_packets(&m2ts, 8, true);
        assert!(is_mpegts(&m2ts).unwrap(), "M2TS with TP_Extra_Header");

        let bogus = dir.join("bogus.bin");
        std::fs::write(&bogus, [0xABu8; 2048]).unwrap();
        assert!(!is_mpegts(&bogus).unwrap(), "uniform garbage is not TS");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
