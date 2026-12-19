//! Integration tests for the `--speech` audio path.
//!
//! Fixtures are synthesized with ffmpeg on the fly; tests skip (pass) when
//! ffmpeg is not installed. The end-to-end transcription test additionally
//! needs espeak-ng and downloads a whisper model, so it is `#[ignore]`d.

use std::path::{Path, PathBuf};
use std::process::Command;

use rustitles::audio::{ffmpeg, select_audio_track, AudioSource, TARGET_RATE};

fn have_ffmpeg() -> bool {
    ffmpeg::available()
}

fn tmp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("rustitles-test-{name}"));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// Run ffmpeg with the given args, failing the test with its stderr.
fn ffmpeg_make(args: &[&str]) {
    let out = Command::new("ffmpeg")
        .args(args)
        .stdin(std::process::Stdio::null())
        .output()
        .expect("failed to run ffmpeg");
    assert!(
        out.status.success(),
        "ffmpeg failed: {}\n{}",
        args.join(" "),
        String::from_utf8_lossy(&out.stderr)
    );
}

/// 2 s of 440 Hz tone re-encoded into the given container/codec.
fn make_tone_media(dir: &Path, name: &str, codec_args: &[&str], container: &str) -> PathBuf {
    let out = dir.join(format!("{name}.{container}"));
    let mut args: Vec<&str> = vec![
        "-y",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2:sample_rate=48000",
    ];
    args.extend(codec_args);
    args.push("-metadata:s:a:0");
    args.push("language=eng");
    args.push(out.to_str().unwrap());
    ffmpeg_make(&args);
    out
}

/// Samples-per-second sanity: 2 s of audio at 16 kHz.
fn assert_about_2s(samples: usize) {
    // Resampler edges and codec padding move this by well under 100 ms.
    assert!(
        (samples as i64 - 2 * TARGET_RATE as i64).abs() < TARGET_RATE as i64 / 10,
        "expected ~{expected} samples, got {samples}",
        expected = 2 * TARGET_RATE as i64
    );
}

#[test]
fn mkv_aac_native_decode() {
    if !have_ffmpeg() {
        eprintln!("skipping: ffmpeg not available");
        return;
    }
    let dir = tmp_dir("mkv-aac");
    let mkv = make_tone_media(&dir, "tone", &["-c:a", "aac"], "mkv");

    // Audio-only MKV: MkvPuller must open it despite having no subtitle
    // tracks, and expose the audio track.
    let source = AudioSource::open(&mkv).expect("audio-only MKV should open");
    assert_eq!(source.kind(), rustitles::audio::InputKind::Mkv);
    let tracks = source.tracks();
    assert_eq!(tracks.len(), 1, "expected 1 audio track, got {tracks:?}");
    let track = &tracks[0];
    assert_eq!(track.codec.as_deref(), Some("A_AAC"));
    assert_eq!(track.language.as_deref(), Some("eng"));

    let selected = select_audio_track(tracks, None).expect("single track selects");
    assert_eq!(selected.track_id, track.track_id);

    let audio = source
        .decode(selected, None, None)
        .expect("AAC decodes natively");
    assert_about_2s(audio.samples.len());
    assert!(
        audio.first_sample_ms < 100.0,
        "audio should start near 0, got {}",
        audio.first_sample_ms
    );

    // Time-range trim.
    let trimmed = source
        .decode(selected, Some(500.0), Some(1500.0))
        .expect("trim decode");
    assert!(
        (trimmed.samples.len() as i64 - TARGET_RATE as i64).abs() < TARGET_RATE as i64 / 20,
        "1 s window should hold ~16000 samples, got {}",
        trimmed.samples.len()
    );
    assert!(trimmed.first_sample_ms >= 500.0 && trimmed.first_sample_ms < 600.0);
}

#[test]
fn mkv_ac3_falls_back_to_ffmpeg() {
    if !have_ffmpeg() {
        eprintln!("skipping: ffmpeg not available");
        return;
    }
    let dir = tmp_dir("mkv-ac3");
    let mkv = make_tone_media(&dir, "tone", &["-c:a", "ac3"], "mkv");

    let source = AudioSource::open(&mkv).expect("AC-3 MKV should open");
    let track = select_audio_track(source.tracks(), None).expect("single track selects");
    assert_eq!(track.codec.as_deref(), Some("A_AC3"));

    // symphonia has no AC-3 decoder, so this exercises the ffmpeg fallback.
    let audio = source.decode(track, None, None).expect("AC-3 via ffmpeg");
    assert_about_2s(audio.samples.len());
}

#[test]
fn wav_file_direct_decode() {
    if !have_ffmpeg() {
        eprintln!("skipping: ffmpeg not available");
        return;
    }
    let dir = tmp_dir("wav");
    let wav = dir.join("tone.wav");
    ffmpeg_make(&[
        "-y",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=2:sample_rate=44100",
        // lavfi sine is quiet by default in recent ffmpeg builds; boost to
        // full scale so the peak assertion is meaningful.
        "-af",
        "volume=8.0",
        "-c:a",
        "pcm_s16le",
        wav.to_str().unwrap(),
    ]);

    let source = AudioSource::open(&wav).expect("WAV should open");
    assert_eq!(source.kind(), rustitles::audio::InputKind::AudioFile);
    let track = source.tracks()[0].clone();
    assert_eq!(track.sample_rate, Some(44_100));

    let audio = source
        .decode(&track, None, None)
        .expect("PCM decodes natively");
    assert_about_2s(audio.samples.len());
    // 44.1k -> 16k resampling keeps the signal in-band; only a rough
    // amplitude check here (the resampler has its own unit tests). The small
    // overshoot above 1.0 is normal sinc ringing.
    let peak = audio.samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    assert!(peak > 0.5 && peak < 1.25, "peak was {peak}");
}

#[test]
fn ts_detected_and_decoded_via_ffmpeg() {
    if !have_ffmpeg() {
        eprintln!("skipping: ffmpeg not available");
        return;
    }
    let dir = tmp_dir("m2ts");
    let ts = make_tone_media(&dir, "tone", &["-c:a", "aac"], "ts");

    let source = AudioSource::open(&ts).expect("TS should open");
    assert_eq!(source.kind(), rustitles::audio::InputKind::Ts);
    let tracks = source.tracks();
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].codec.as_deref(), Some("aac"));
    assert_eq!(tracks[0].language.as_deref(), Some("eng"));

    let track = select_audio_track(tracks, None).expect("single track selects");
    let audio = source
        .decode(track, None, None)
        .expect("TS decodes via ffmpeg");
    assert_about_2s(audio.samples.len());
}

/// M2TS as written by Blu-ray/AVCHD recorders: every 188-byte TS packet
/// is preceded by a 4-byte TP_Extra_Header, so the 0x47 sync byte sits at
/// 4 + 192*n — not at multiples of 192.
#[test]
fn m2ts_tp_extra_header_detected_and_decoded() {
    if !have_ffmpeg() {
        eprintln!("skipping: ffmpeg not available");
        return;
    }
    let dir = tmp_dir("m2ts-ats");
    let ts = make_tone_media(&dir, "tone", &["-c:a", "aac"], "ts");

    let raw = std::fs::read(&ts).unwrap();
    assert_eq!(raw.len() % 188, 0, "ffmpeg TS output is packet aligned");
    let mut m2ts = Vec::with_capacity(raw.len() / 188 * 192);
    let mut ats = 0u32;
    for chunk in raw.chunks(188) {
        // TP_Extra_Header: reserved '01' bits + 30-bit ATS at 27 MHz,
        // advanced by 1 ms per packet.
        ats = ats.wrapping_add(27_000);
        m2ts.push(0x40 | ((ats >> 24) & 0x3F) as u8);
        m2ts.extend_from_slice(&ats.to_be_bytes()[1..]);
        m2ts.extend_from_slice(chunk);
    }
    let path = dir.join("tone.m2ts");
    std::fs::write(&path, m2ts).unwrap();

    let source = AudioSource::open(&path).expect("M2TS should open");
    assert_eq!(source.kind(), rustitles::audio::InputKind::Ts);
    let tracks = source.tracks();
    assert_eq!(tracks.len(), 1);
    assert_eq!(tracks[0].codec.as_deref(), Some("aac"));
    assert_eq!(tracks[0].language.as_deref(), Some("eng"));

    let track = select_audio_track(tracks, None).expect("single track selects");
    let audio = source
        .decode(track, None, None)
        .expect("M2TS decodes via ffmpeg");
    assert_about_2s(audio.samples.len());
}

#[test]
fn unsupported_input_errors_clearly() {
    // A text file is not audio in any shape.
    let dir = tmp_dir("bogus");
    let bogus = dir.join("notaudio.xyz");
    std::fs::write(&bogus, b"this is definitely not audio").unwrap();
    let err = match AudioSource::open(&bogus) {
        Ok(_) => panic!("bogus file should not open as audio"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("not a supported --speech input"), "{err}");
}

/// End-to-end: espeak-ng speech -> WAV -> MKV -> `rustitles --speech` -> SRT.
///
/// Run with: `cargo test --test audio -- --ignored --nocapture`
/// Needs espeak-ng; downloads the whisper base model on first run.
#[test]
#[ignore]
fn e2e_speech_to_srt() {
    if !have_ffmpeg() {
        eprintln!("skipping: ffmpeg not available");
        return;
    }
    if Command::new("espeak-ng").arg("--version").output().is_err() {
        eprintln!("skipping: espeak-ng not available");
        return;
    }
    let dir = tmp_dir("e2e");
    let wav = dir.join("speech.wav");
    // Speak two short sentences with a pause between them.
    let status = Command::new("espeak-ng")
        .args(["-w", wav.to_str().unwrap(), "-s", "130"])
        .arg("The quick brown fox jumps over the lazy dog. Hello world, this is a test.")
        .status()
        .expect("failed to run espeak-ng");
    assert!(status.success(), "espeak-ng failed");
    assert!(wav.is_file(), "espeak-ng did not write {}", wav.display());
    // espeak writes 22050 Hz; wrap in a MKV with AAC like a movie file.
    let mkv = dir.join("speech.mkv");
    ffmpeg_make(&[
        "-y",
        "-i",
        wav.to_str().unwrap(),
        "-c:a",
        "aac",
        "-metadata:s:a:0",
        "language=eng",
        mkv.to_str().unwrap(),
    ]);

    let srt_path = dir.join("speech.srt");
    let out = Command::new(env!("CARGO_BIN_EXE_rustitles"))
        .args([
            "--speech",
            "--lang",
            "en",
            "-f",
            "srt",
            "-o",
            srt_path.to_str().unwrap(),
            "-v",
            mkv.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run rustitles");
    assert!(
        out.status.success(),
        "rustitles --speech failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let srt = std::fs::read_to_string(&srt_path).expect("SRT written");
    eprintln!("SRT:\n{srt}");
    let lower = srt.to_ascii_lowercase();
    assert!(
        lower.contains("fox") || lower.contains("hello"),
        "expected recognized words in SRT, got:\n{srt}"
    );

    // Same input through the VAD windowing path: must recognize the same
    // words and place the first cue near the start of the audio.
    let srt_vad = dir.join("speech_vad.srt");
    let out = Command::new(env!("CARGO_BIN_EXE_rustitles"))
        .args([
            "--speech",
            "--lang",
            "en",
            "--vad",
            "-o",
            srt_vad.to_str().unwrap(),
            mkv.to_str().unwrap(),
        ])
        .output()
        .expect("failed to run rustitles");
    assert!(
        out.status.success(),
        "rustitles --speech --vad failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let srt = std::fs::read_to_string(&srt_vad).expect("VAD SRT written");
    eprintln!("VAD SRT:\n{srt}");
    let lower = srt.to_ascii_lowercase();
    assert!(
        lower.contains("fox") || lower.contains("hello"),
        "expected recognized words in VAD SRT, got:\n{srt}"
    );
    assert!(
        srt.contains("00:00:00,") || srt.contains("00:00:01,"),
        "expected the first cue near the start, got:\n{srt}"
    );
}
