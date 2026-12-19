//! Fallback audio decoding via an `ffmpeg` subprocess.
//!
//! Symphonia covers AAC/MP1-3/FLAC/Vorbis/PCM/ADPCM in MKV plus the common
//! plain-audio containers, but movie audio is often AC-3/E-AC-3/DTS/TrueHD/
//! Opus, and MPEG-TS (M2TS) inputs are not demuxed by symphonia at all. For
//! those — and for any container symphonia cannot open — we pipe raw
//! 16 kHz mono float samples out of ffmpeg's stdout.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{bail, Context, Result};

use super::DecodedAudio;

const FFMPEG: &str = "ffmpeg";

/// Whether `ffmpeg` is runnable from PATH (probed once per process).
pub fn available() -> bool {
    static OK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *OK.get_or_init(|| {
        Command::new(FFMPEG)
            .arg("-version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
    })
}

/// One audio stream as reported by `ffmpeg -i`.
#[derive(Debug, Clone)]
pub struct ProbedTrack {
    /// 0-based index among the file's audio streams (for `-map 0:a:N`).
    pub audio_ordinal: usize,
    /// The stream's index within the container (`Stream #0:N`), for display.
    pub stream_index: Option<u32>,
    pub codec: String,
    pub language: Option<String>,
    pub channels: Option<u16>,
    pub sample_rate: Option<u32>,
}

/// Build the ffmpeg argument list for decoding `path` to 16 kHz mono f32le
/// on stdout. Pure function so the mapping/seek logic is unit-testable.
pub fn build_args(
    path: &Path,
    stream: Option<usize>,
    start_ms: Option<f64>,
    end_ms: Option<f64>,
) -> Vec<String> {
    let mut args: Vec<String> = vec![
        "-nostdin".into(),
        "-hide_banner".into(),
        "-loglevel".into(),
        "error".into(),
    ];
    // Input seek: fast for containers, and frame-accurate for audio because
    // ffmpeg decodes and discards up to the target. Output timestamps reset
    // to zero, so the caller reports `start_ms` as the first-sample offset.
    if let Some(s) = start_ms {
        if s > 0.0 {
            args.push("-ss".into());
            args.push(format!("{:.3}", s / 1000.0));
        }
    }
    args.push("-i".into());
    args.push(path.display().to_string());
    if let Some(n) = stream {
        args.push("-map".into());
        args.push(format!("0:a:{n}"));
    }
    if let (Some(s), Some(e)) = (start_ms, end_ms) {
        if e > s {
            args.push("-t".into());
            args.push(format!("{:.3}", (e - s) / 1000.0));
        }
    }
    args.extend([
        "-ac".into(),
        "1".into(),
        "-ar".into(),
        "16000".into(),
        "-f".into(),
        "f32le".into(),
        "-".into(),
    ]);
    args
}

/// Decode one audio track to 16 kHz mono float samples via ffmpeg.
///
/// `stream` is the 0-based index among the file's audio streams (None =
/// ffmpeg's default audio stream selection).
pub fn decode(
    path: &Path,
    stream: Option<usize>,
    start_ms: Option<f64>,
    end_ms: Option<f64>,
) -> Result<DecodedAudio> {
    if !available() {
        bail!(
            "ffmpeg not found in PATH; it is required to decode this audio. \
             Install ffmpeg, or pick an audio track encoded in AAC/MP3/FLAC/\
             Vorbis/PCM inside an MKV."
        );
    }
    let args = build_args(path, stream, start_ms, end_ms);
    let mut child = Command::new(FFMPEG)
        .args(&args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to spawn ffmpeg")?;

    // Drain stderr on its own thread: a chatty ffmpeg filling the stderr
    // pipe buffer would otherwise deadlock us on the stdout read.
    let stderr_thread = std::thread::Builder::new()
        .name("ffmpeg-stderr".into())
        .spawn({
            let mut err = child.stderr.take().context("ffmpeg has no stderr")?;
            move || {
                let mut s = String::new();
                let _ = err.read_to_string(&mut s);
                s
            }
        })
        .context("failed to spawn ffmpeg stderr reader")?;

    let mut raw = Vec::new();
    child
        .stdout
        .take()
        .context("ffmpeg has no stdout")?
        .read_to_end(&mut raw)
        .context("failed reading ffmpeg's audio output")?;
    let stderr = stderr_thread.join().unwrap_or_default();
    let status = child.wait().context("failed waiting for ffmpeg")?;

    if !status.success() {
        bail!(
            "ffmpeg exited with {status} decoding {}:\n{}",
            path.display(),
            stderr.trim()
        );
    }
    if raw.is_empty() {
        bail!(
            "ffmpeg produced no audio for {} (wrong track number?).\n{}",
            path.display(),
            stderr.trim()
        );
    }
    // A truncated trailing sample (shouldn't happen with whole f32 frames)
    // is dropped rather than failed over.
    let (frames, _) = raw.as_chunks::<4>();
    let samples: Vec<f32> = frames.iter().map(|c| f32::from_le_bytes(*c)).collect();
    Ok(DecodedAudio {
        samples,
        first_sample_ms: start_ms.unwrap_or(0.0).max(0.0),
    })
}

/// List a file's audio streams by running `ffmpeg -i` and parsing its
/// (informative) stderr banner.
pub fn probe_audio_tracks(path: &Path) -> Result<Vec<ProbedTrack>> {
    if !available() {
        bail!(
            "ffmpeg not found in PATH; it is required to list/decode audio in \
             {} (M2TS/TS inputs and non-native codecs need ffmpeg)",
            path.display()
        );
    }
    let out = Command::new(FFMPEG)
        .args(["-hide_banner", "-i"])
        .arg(path.display().to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .context("failed to run ffmpeg -i")?;
    // ffmpeg exits non-zero ("At least one output file must be specified");
    // the stream banner on stderr is what we want.
    let text = String::from_utf8_lossy(&out.stderr).into_owned();
    Ok(parse_stream_lines(&text))
}

/// Extract the audio streams from an `ffmpeg -i` banner. Pure function.
pub fn parse_stream_lines(text: &str) -> Vec<ProbedTrack> {
    let mut ordinal = 0usize;
    let mut tracks = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        let Some(rest) = line.strip_prefix("Stream ") else {
            continue;
        };
        // "Stream #0:2[0x2](eng): Audio: aac (LC), 48000 Hz, stereo, fltp, ..."
        let Some((head, desc)) = rest.split_once(": Audio: ") else {
            continue;
        };
        let stream_index = head
            .find('#')
            .and_then(|h| head[h + 1..].split(':').nth(1))
            .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
            .and_then(|s| s.parse::<u32>().ok());
        let language = head
            .rsplit_once('(')
            .map(|(_, lang)| lang.trim_end_matches(')'))
            .filter(|l| !l.is_empty() && *l != "und")
            .map(str::to_string);

        let mut codec = String::new();
        let mut sample_rate = None;
        let mut channels = None;
        for (i, part) in desc.split(", ").enumerate() {
            let part = part.trim();
            if i == 0 {
                // "aac (LC) (mp4a / 0x6134706D)" -> "aac"
                codec = part
                    .split([' ', '('])
                    .next()
                    .unwrap_or(part)
                    .to_ascii_lowercase();
            } else if let Some(rate) = part.split_whitespace().next() {
                if let Ok(r) = rate.parse::<u32>() {
                    if part.contains("Hz") {
                        sample_rate = Some(r);
                        continue;
                    }
                }
            }
            if channels.is_none() {
                channels = channel_count(part);
            }
        }

        tracks.push(ProbedTrack {
            audio_ordinal: ordinal,
            stream_index,
            codec,
            language,
            channels,
            sample_rate,
        });
        ordinal += 1;
    }
    tracks
}

/// Map an ffmpeg channel-layout label ("stereo", "5.1(side)", ...) to a
/// channel count.
fn channel_count(label: &str) -> Option<u16> {
    let label = label.trim();
    let n = if label.starts_with("mono") {
        1
    } else if label.starts_with("stereo") {
        2
    } else if label.starts_with("2.1") || label.starts_with('3') {
        3
    } else if label.starts_with('4') {
        4
    } else if label.starts_with("5.0") {
        5
    } else if label.starts_with("5.1") {
        6
    } else if label.starts_with('6') {
        7
    } else if label.starts_with("7.1") || label.starts_with("octagonal") {
        8
    } else if label.starts_with("hexadecagonal") {
        16
    } else {
        return None;
    };
    Some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    const BANNER: &str = "\
Input #0, matroska,webm, from 'movie.mkv':
  Metadata:
    ENCODER         : Lavf61.7.100
  Duration: 00:02:00.00, start: 0.000000, bitrate: 3456 kb/s
  Stream #0:0(eng): Video: h264 (High), yuv420p(tv, bt709), 1920x1080, 24 fps, 24 tbr, 1k tbn (default)
  Stream #0:1(eng): Audio: eac3, 48000 Hz, 5.1(side), fltp, 640 kb/s (default)
  Stream #0:2(deu): Audio: ac3, 48000 Hz, stereo, fltp, 384 kb/s
  Stream #0:3(jpn): Audio: truehd, 48000 Hz, 7.1, pcmh, 4608 kb/s
  Stream #0:4(und): Subtitle: hdmv_pgs_subtitle, 1920x1080
";

    #[test]
    fn parses_audio_streams() {
        let tracks = parse_stream_lines(BANNER);
        assert_eq!(tracks.len(), 3);

        assert_eq!(tracks[0].audio_ordinal, 0);
        assert_eq!(tracks[0].stream_index, Some(1));
        assert_eq!(tracks[0].codec, "eac3");
        assert_eq!(tracks[0].language.as_deref(), Some("eng"));
        assert_eq!(tracks[0].channels, Some(6));
        assert_eq!(tracks[0].sample_rate, Some(48_000));

        assert_eq!(tracks[1].audio_ordinal, 1);
        assert_eq!(tracks[1].stream_index, Some(2));
        assert_eq!(tracks[1].codec, "ac3");
        assert_eq!(tracks[1].language.as_deref(), Some("deu"));
        assert_eq!(tracks[1].channels, Some(2));

        assert_eq!(tracks[2].codec, "truehd");
        assert_eq!(tracks[2].language.as_deref(), Some("jpn"));
        assert_eq!(tracks[2].channels, Some(8));
    }

    #[test]
    fn banner_without_audio_yields_none() {
        let text = "  Stream #0:0(eng): Video: hevc, 1920x1080\n\
                    Stream #0:1(eng): Subtitle: subrip\n";
        assert!(parse_stream_lines(text).is_empty());
    }

    #[test]
    fn args_contain_map_seek_and_output() {
        let args = build_args(
            Path::new("/in/movie.mkv"),
            Some(1),
            Some(60_000.0),
            Some(125_500.0),
        );
        let joined = args.join(" ");
        assert!(joined.contains("-ss 60.000"), "{joined}");
        assert!(joined.contains("-i /in/movie.mkv"), "{joined}");
        assert!(joined.contains("-map 0:a:1"), "{joined}");
        assert!(joined.contains("-t 65.500"), "{joined}");
        assert!(joined.ends_with("-ac 1 -ar 16000 -f f32le -"), "{joined}");
    }

    #[test]
    fn args_without_range_have_no_seek() {
        let args = build_args(Path::new("a.mkv"), None, None, None);
        let joined = args.join(" ");
        assert!(!joined.contains("-ss"));
        assert!(!joined.contains("-map"));
        assert!(!joined.contains("-t "));
    }
}
