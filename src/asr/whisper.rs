//! whisper.cpp-backed speech recognition: model resolution/download and
//! the inference engine.

use std::io::{Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{anyhow, bail, Context, Result};

use super::AsrSegment;

/// Base URL of the official whisper.cpp GGML models.
pub const MODEL_BASE_URL: &str = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/";
/// Default (multilingual) model, ~145 MiB.
pub const DEFAULT_MODEL: &str = "ggml-base.bin";
/// English-only base model, slightly better on English audio, ~142 MiB.
pub const ENGLISH_MODEL: &str = "ggml-base.en.bin";
/// Silero VAD model used by whisper's `--vad` mode, ~0.9 MiB.
pub const VAD_MODEL: &str = "ggml-silero-v6.2.0.bin";
/// Download URL of the VAD model.
pub const VAD_MODEL_URL: &str =
    "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v6.2.0.bin";

/// Default model for a resolved whisper language code: English audio gets
/// the English-only checkpoint, everything else the multilingual one.
pub fn default_model_for(lang: Option<&str>) -> &'static str {
    if lang == Some("en") {
        ENGLISH_MODEL
    } else {
        DEFAULT_MODEL
    }
}

/// GGML checkpoint for a `--model-size` preset and resolved language code.
/// English-only variants exist for tiny..medium; large/turbo are
/// multilingual-only. `None` for an unknown size name.
pub fn model_for_size(size: &str, lang: Option<&str>) -> Option<&'static str> {
    let en = lang == Some("en");
    Some(match size.to_ascii_lowercase().as_str() {
        "tiny" => {
            if en {
                "ggml-tiny.en.bin"
            } else {
                "ggml-tiny.bin"
            }
        }
        "base" => {
            if en {
                ENGLISH_MODEL
            } else {
                DEFAULT_MODEL
            }
        }
        "small" => {
            if en {
                "ggml-small.en.bin"
            } else {
                "ggml-small.bin"
            }
        }
        "medium" => {
            if en {
                "ggml-medium.en.bin"
            } else {
                "ggml-medium.bin"
            }
        }
        "large" => "ggml-large-v3.bin",
        "turbo" => "ggml-large-v3-turbo.bin",
        _ => return None,
    })
}

/// Model cache directory: `$XDG_CACHE_HOME/rustitles/models`, falling back
/// to `~/.cache/rustitles/models`.
pub fn model_dir() -> Result<PathBuf> {
    if let Ok(dir) = std::env::var("XDG_CACHE_HOME") {
        if !dir.is_empty() {
            return Ok(PathBuf::from(dir).join("rustitles").join("models"));
        }
    }
    let home = std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .context(
            "neither XDG_CACHE_HOME nor HOME is set; pass --model with an explicit \
             model path",
        )?;
    Ok(PathBuf::from(home)
        .join(".cache")
        .join("rustitles")
        .join("models"))
}

/// Resolve the whisper model path: the explicit `--model` if given, else
/// the `--model-size` preset (or the default for `lang`), cached or
/// downloaded into the cache dir.
pub fn resolve_model(
    explicit: Option<&Path>,
    size: Option<&str>,
    lang: Option<&str>,
) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if !p.is_file() {
            bail!("model file not found: {}", p.display());
        }
        return Ok(p.to_path_buf());
    }
    let name = match size {
        Some(s) => model_for_size(s, lang).ok_or_else(|| {
            anyhow!("unknown model size '{s}' (expected tiny, base, small, medium, large or turbo)")
        })?,
        None => default_model_for(lang),
    };
    let cached = model_dir()?.join(name);
    if cached.is_file() {
        return Ok(cached);
    }
    let url = format!("{MODEL_BASE_URL}{name}");
    eprintln!("no cached model '{name}'; downloading from {url}");
    download(&url, &cached).with_context(|| format!("failed to download {url}"))?;
    eprintln!("saved to {}", cached.display());
    Ok(cached)
}

/// Resolve the VAD (silero) model path for `--vad`, downloading it into
/// the cache on first use.
pub fn resolve_vad_model() -> Result<PathBuf> {
    let cached = model_dir()?.join(VAD_MODEL);
    if cached.is_file() {
        return Ok(cached);
    }
    eprintln!("no cached VAD model; downloading from {VAD_MODEL_URL}");
    download(VAD_MODEL_URL, &cached)
        .with_context(|| format!("failed to download {VAD_MODEL_URL}"))?;
    eprintln!("saved to {}", cached.display());
    Ok(cached)
}

/// Download `url` to `dest` atomically (temp file + rename), reporting
/// progress every 8 MiB.
fn download(url: &str, dest: &Path) -> Result<()> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let tmp = PathBuf::from(format!("{}.tmp", dest.display()));
    // Clean up a stale temp file from an interrupted earlier run.
    let _ = std::fs::remove_file(&tmp);

    let mut resp = ureq::get(url)
        .call()
        .with_context(|| format!("GET {url}"))?;
    if !resp.status().is_success() {
        bail!("HTTP {} from {url}", resp.status());
    }
    let mut reader = resp.body_mut().as_reader();
    let mut file = std::fs::File::create(&tmp)
        .with_context(|| format!("failed to create {}", tmp.display()))?;

    let mut buf = [0u8; 64 * 1024];
    let mut written = 0u64;
    let mut next_report = 8u64 * 1024 * 1024;
    let mut reported = false;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        written += n as u64;
        if written >= next_report {
            reported = true;
            eprint!("\r  {:.1} MiB", written as f64 / (1024.0 * 1024.0));
            let _ = std::io::stderr().flush();
            next_report += 8 * 1024 * 1024;
        }
    }
    file.flush()?;
    drop(file);
    if reported {
        eprintln!();
    }
    std::fs::rename(&tmp, dest)
        .with_context(|| format!("failed to move {} to {}", tmp.display(), dest.display()))?;
    Ok(())
}

/// Longest single decode window (ms) in VAD mode. Whisper's native
/// processing window is 30 s; keeping each `full()` call to roughly one
/// window bounds timestamp drift (see [`Engine::transcribe`]).
const VAD_WINDOW_MS: f64 = 30_000.0;
/// Speech gaps longer than this start a new window instead of pulling
/// dead silence into the current one.
const VAD_MAX_GAP_MS: f64 = 3_000.0;
/// Cap handed to whisper.cpp's VAD so one long utterance gets split at
/// internal pauses (seconds) rather than mid-word by the window cutter.
const VAD_MAX_SPEECH_S: f32 = 28.0;

/// Group VAD speech spans (milliseconds, ascending, non-overlapping) into
/// decode windows of at most `max_window_ms`:
/// - spans longer than the window are split at hard boundaries,
/// - consecutive spans merge into one window while the gap between them
///   is at most `max_gap_ms` and the window would stay within its cap.
///
/// Returned windows never overlap, so each decoded span maps back to the
/// input timeline by a constant offset.
fn vad_windows(spans_ms: &[(f64, f64)], max_window_ms: f64, max_gap_ms: f64) -> Vec<(f64, f64)> {
    // Split over-long spans into hard-bounded pieces first.
    let mut parts: Vec<(f64, f64)> = Vec::new();
    for &(s, e) in spans_ms {
        let (s, e) = (s.max(0.0), e.max(s));
        let mut cur = s;
        while e - cur > max_window_ms {
            parts.push((cur, cur + max_window_ms));
            cur += max_window_ms;
        }
        if e > cur {
            parts.push((cur, e));
        }
    }
    // Merge consecutive pieces into windows, breaking at large gaps or
    // when the next piece would overflow the window.
    let mut windows: Vec<(f64, f64)> = Vec::new();
    for (s, e) in parts {
        match windows.last_mut() {
            Some(last) if s - last.1 <= max_gap_ms && e - last.0 <= max_window_ms => {
                last.1 = last.1.max(e);
            }
            _ => windows.push((s, e)),
        }
    }
    windows
}

/// Build the decoder parameters shared by the plain and VAD paths.
fn full_params<'a>(
    language: Option<&'a str>,
    threads: usize,
    beam: Option<usize>,
) -> whisper_rs::FullParams<'a, 'static> {
    let strategy = match beam {
        Some(n) if n >= 2 => whisper_rs::SamplingStrategy::BeamSearch {
            beam_size: n as i32,
            // Not implemented by whisper.cpp; its default disables it.
            patience: -1.0,
        },
        _ => whisper_rs::SamplingStrategy::Greedy { best_of: 1 },
    };
    let mut params = whisper_rs::FullParams::new(strategy);
    params.set_n_threads(threads.max(1) as i32);
    params.set_language(language);
    params
}

/// A loaded whisper model plus its inference state.
pub struct Engine {
    #[allow(dead_code)] // kept alive: the state references the context
    ctx: whisper_rs::WhisperContext,
    state: whisper_rs::WhisperState,
}

impl Engine {
    /// Load the model and create the inference state.
    pub fn load(model_path: &Path) -> Result<Self> {
        // Route whisper.cpp's internal chatter (decoder scores, seek
        // messages, ...) into the (empty) log facade instead of stderr.
        whisper_rs::install_logging_hooks();
        let ctx = whisper_rs::WhisperContext::new_with_params(
            model_path,
            whisper_rs::WhisperContextParameters::default(),
        )
        .with_context(|| {
            format!(
                "failed to load whisper model {} (is it a GGML model file?)",
                model_path.display()
            )
        })?;
        let state = ctx
            .create_state()
            .context("failed to create whisper state")?;
        Ok(Self { ctx, state })
    }

    /// Transcribe 16 kHz mono float audio.
    ///
    /// `language` is a whisper code ("en", "de", ...) or `None` for
    /// auto-detection. `beam` switches from greedy to beam search
    /// (`Some(n)`, n >= 2) at a roughly linear speed cost. `threads` is
    /// the total thread budget for decoding. With a VAD model, decoding
    /// is windowed at speech boundaries (see [`Engine::transcribe_vad`]);
    /// `parallel` optionally overrides the number of concurrent window
    /// workers (default: auto — split the budget so every worker keeps
    /// at least 4 threads). Segment timestamps are centisecond-precision
    /// milliseconds relative to the start of `samples`.
    #[allow(clippy::too_many_arguments)]
    pub fn transcribe(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        threads: usize,
        beam: Option<usize>,
        parallel: Option<usize>,
        vad_model: Option<&Path>,
    ) -> Result<Vec<AsrSegment>> {
        if samples.is_empty() {
            bail!("no audio samples to transcribe");
        }
        // ggml worker threads spin-wait on barriers; oversubscribing the
        // logical CPUs degrades throughput by orders of magnitude
        // (measured: 16 threads on 12 CPUs ran >20x slower than 8).
        // Clamp the budget to what the machine can actually run.
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(threads.max(1));
        if threads > cores {
            eprintln!(
                "note: clamping ASR threads {threads} -> {cores} (ggml threads \
                 spin-wait; oversubscribing the CPU thrashes)"
            );
        }
        let threads = threads.min(cores);
        if let Some(vad) = vad_model {
            return self.transcribe_vad(samples, language, threads, beam, parallel, vad);
        }
        let params = full_params(language, threads, beam);
        self.state
            .full(params, samples)
            .context("whisper transcription failed")?;
        Self::drain_segments(&self.state, 0.0)
    }

    /// VAD-windowed long-form transcription.
    ///
    /// Detects speech spans, groups them into <= 30 s decode windows at
    /// silence, and runs one `full()` call per window. This works around
    /// two long-form `full()` problems: whisper-rs's `enable_vad` flag is
    /// a no-op (whisper.cpp's VAD filtering lives in the `whisper_full`
    /// wrapper, which whisper-rs never calls), and single-pass decoding
    /// of multi-minute audio accumulates timestamp drift (measured at
    /// ~160 ms per 30 s window, up to +10 s on a 25-minute episode) and
    /// quantizes timestamps to whole seconds.
    ///
    /// Windows are independent, so they can be decoded concurrently: up
    /// to `parallel` (or an auto-computed count) worker threads pull
    /// windows from a shared counter, each with its own whisper state.
    /// States are scratch buffers only — model weights live in the
    /// shared, read-only (mmap'd) context, exactly the arrangement
    /// whisper.cpp's own `whisper_full_parallel` uses internally.
    fn transcribe_vad(
        &mut self,
        samples: &[f32],
        language: Option<&str>,
        threads: usize,
        beam: Option<usize>,
        parallel: Option<usize>,
        vad_model: &Path,
    ) -> Result<Vec<AsrSegment>> {
        let vad_path = vad_model
            .to_str()
            .context("VAD model path is not valid UTF-8")?;
        let mut vparams = whisper_rs::WhisperVadContextParams::new();
        vparams.set_n_threads(threads.max(1) as i32);
        let mut vctx = whisper_rs::WhisperVadContext::new(vad_path, vparams)
            .context("failed to load VAD model")?;
        let mut seg_params = whisper_rs::WhisperVadParams::new();
        seg_params.set_max_speech_duration(VAD_MAX_SPEECH_S);
        let vad_segs = vctx
            .segments_from_samples(seg_params, samples)
            .context("VAD speech detection failed")?;
        let spans_ms: Vec<(f64, f64)> = vad_segs
            .map(|s| (s.start as f64 * 10.0, s.end as f64 * 10.0))
            .collect();

        let rate = crate::audio::TARGET_RATE as f64;
        let ranges: Vec<(usize, usize)> = vad_windows(&spans_ms, VAD_WINDOW_MS, VAD_MAX_GAP_MS)
            .iter()
            .map(|&(a_ms, b_ms)| {
                let a = (a_ms / 1000.0 * rate).floor().max(0.0) as usize;
                let b = ((b_ms / 1000.0 * rate).ceil() as usize).min(samples.len());
                (a, b)
            })
            .filter(|&(a, b)| b > a)
            .collect();

        // Worker count: keep >= 4 threads per worker (intra-op scaling
        // collapses below that) and only split when there are enough
        // windows to keep everyone busy. Never exceed the (already
        // core-clamped) thread budget — see [`Engine::transcribe`].
        let auto = if ranges.len() >= 4 && threads >= 8 {
            (threads / 4).clamp(1, 4)
        } else {
            1
        };
        let workers = parallel
            .unwrap_or(auto)
            .clamp(1, ranges.len().max(1))
            .min(threads.max(1));
        let per_worker = threads / workers;
        eprintln!(
            "VAD: {} speech span(s) in {} window(s); decoding with {} worker(s) x {} thread(s)",
            spans_ms.len(),
            ranges.len(),
            workers,
            per_worker
        );

        let ctx = &self.ctx;
        // Create the per-worker states sequentially, before spawning —
        // the arrangement whisper.cpp's own whisper_full_parallel uses
        // (concurrent whisper_init_state on the shared context is not
        // part of the sanctioned pattern).
        let mut states = Vec::with_capacity(workers);
        for _ in 0..workers {
            states.push(
                ctx.create_state()
                    .context("failed to create whisper state")?,
            );
        }
        let next = AtomicUsize::new(0);
        // Rebind as references so the inner `move` closures capture the
        // references (Copy), not the originals.
        let next = &next;
        let ranges = &ranges;
        let mut parts: Vec<Result<Vec<AsrSegment>>> = Vec::new();
        std::thread::scope(|scope| {
            let mut state_iter = states.into_iter();
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    let mut state = state_iter.next().expect("state count matches worker count");
                    scope.spawn(move || {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed);
                            let Some(&(a, b)) = ranges.get(i) else { break };
                            let params = full_params(language, per_worker, beam);
                            state.full(params, &samples[a..b]).with_context(|| {
                                format!("whisper transcription failed (window {i})")
                            })?;
                            out.extend(Self::drain_segments(&state, a as f64 * 1000.0 / rate)?);
                        }
                        Ok(out)
                    })
                })
                .collect();
            for h in handles {
                match h.join() {
                    Ok(part) => parts.push(part),
                    Err(e) => parts.push(Err(anyhow!("whisper worker panicked: {e:?}"))),
                }
            }
        });

        let mut out = Vec::new();
        for part in parts {
            out.extend(part?);
        }
        // Workers finish windows out of order; restore timeline order.
        out.sort_by(|a, b| {
            a.start_ms
                .partial_cmp(&b.start_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Ok(out)
    }

    /// Collect the segments produced by the last `full()` call on
    /// `state`, shifted by `offset_ms` onto the caller's timeline.
    fn drain_segments(state: &whisper_rs::WhisperState, offset_ms: f64) -> Result<Vec<AsrSegment>> {
        let mut segments = Vec::new();
        for seg in state.as_iter() {
            // whisper.cpp guarantees valid UTF-8 here, but be lenient.
            let text = seg
                .to_str_lossy()
                .context("whisper produced an invalid segment")?
                .trim()
                .to_string();
            if text.is_empty() {
                continue;
            }
            if std::env::var_os("RUSTITLES_DEBUG_TS").is_some() {
                eprintln!(
                    "DBG_TS start_cs={} end_cs={}",
                    seg.start_timestamp(),
                    seg.end_timestamp()
                );
            }
            segments.push(AsrSegment {
                // Timestamps are in centiseconds.
                start_ms: seg.start_timestamp() as f64 * 10.0 + offset_ms,
                end_ms: seg.end_timestamp() as f64 * 10.0 + offset_ms,
                text,
            });
        }
        Ok(segments)
    }
}

/// Map a Matroska/BCP-47 language code to a whisper.cpp language code.
/// `None` means whisper does not know the code (the caller should then
/// auto-detect). Mirrors the OCR side's `tess_language_for` coverage.
pub fn whisper_language_for(code: &str) -> Option<&'static str> {
    match code.to_ascii_lowercase().as_str() {
        "en" | "eng" | "english" => Some("en"),
        "de" | "deu" | "ger" | "deutsch" => Some("de"),
        "fr" | "fra" | "fre" | "francais" => Some("fr"),
        "it" | "ita" => Some("it"),
        "es" | "spa" | "esp" => Some("es"),
        "pt" | "por" => Some("pt"),
        "nl" | "nld" | "dut" => Some("nl"),
        "ru" | "rus" => Some("ru"),
        "ja" | "jpn" => Some("ja"),
        "ko" | "kor" => Some("ko"),
        "zh" | "chi" => Some("zh"),
        "sv" | "swe" => Some("sv"),
        "pl" | "pol" => Some("pl"),
        "tr" | "tur" => Some("tr"),
        "el" | "ell" | "gre" => Some("el"),
        "cs" | "ces" | "cze" => Some("cs"),
        "hu" | "hun" => Some("hu"),
        "ro" | "ron" => Some("ro"),
        "uk" | "ukr" => Some("uk"),
        "he" | "heb" => Some("he"),
        "ar" | "ara" => Some("ar"),
        "th" | "tha" => Some("th"),
        "vi" | "vie" => Some("vi"),
        "id" | "ind" => Some("id"),
        "fi" | "fin" => Some("fi"),
        "da" | "dan" => Some("da"),
        "no" | "nor" => Some("no"),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_model_depends_on_language() {
        assert_eq!(default_model_for(Some("en")), ENGLISH_MODEL);
        assert_eq!(default_model_for(Some("de")), DEFAULT_MODEL);
        assert_eq!(default_model_for(None), DEFAULT_MODEL);
    }

    #[test]
    fn language_mapping() {
        assert_eq!(whisper_language_for("eng"), Some("en"));
        assert_eq!(whisper_language_for("DEU"), Some("de"));
        assert_eq!(whisper_language_for("fre"), Some("fr"));
        assert_eq!(whisper_language_for("zh"), Some("zh"));
        assert_eq!(whisper_language_for("xx-unknown"), None);
    }

    #[test]
    fn model_size_presets() {
        assert_eq!(model_for_size("base", Some("en")), Some("ggml-base.en.bin"));
        assert_eq!(model_for_size("base", None), Some("ggml-base.bin"));
        assert_eq!(model_for_size("Base", Some("de")), Some("ggml-base.bin"));
        assert_eq!(
            model_for_size("small", Some("en")),
            Some("ggml-small.en.bin")
        );
        assert_eq!(model_for_size("medium", None), Some("ggml-medium.bin"));
        // large/turbo have no English-only variant.
        assert_eq!(
            model_for_size("large", Some("en")),
            Some("ggml-large-v3.bin")
        );
        assert_eq!(
            model_for_size("turbo", None),
            Some("ggml-large-v3-turbo.bin")
        );
        assert_eq!(model_for_size("huge", None), None);
    }

    #[test]
    fn vad_windows_merges_nearby_spans() {
        let w = vad_windows(
            &[(0.0, 2_000.0), (2_300.0, 5_000.0), (5_100.0, 8_000.0)],
            30_000.0,
            3_000.0,
        );
        assert_eq!(w, vec![(0.0, 8_000.0)]);
    }

    #[test]
    fn vad_windows_breaks_at_long_gap() {
        let w = vad_windows(&[(0.0, 2_000.0), (60_000.0, 63_000.0)], 30_000.0, 3_000.0);
        assert_eq!(w, vec![(0.0, 2_000.0), (60_000.0, 63_000.0)]);
    }

    #[test]
    fn vad_windows_caps_window_length() {
        // The third span still fits the second window (29.9 s) and merges.
        let w = vad_windows(
            &[(0.0, 20_000.0), (20_100.0, 40_000.0), (40_200.0, 50_000.0)],
            30_000.0,
            3_000.0,
        );
        assert_eq!(w, vec![(0.0, 20_000.0), (20_100.0, 50_000.0)]);
    }

    #[test]
    fn vad_windows_splits_overlong_span() {
        let w = vad_windows(&[(0.0, 70_000.0)], 30_000.0, 3_000.0);
        assert_eq!(
            w,
            vec![(0.0, 30_000.0), (30_000.0, 60_000.0), (60_000.0, 70_000.0)]
        );
    }

    #[test]
    fn vad_windows_empty_and_degenerate() {
        assert!(vad_windows(&[], 30_000.0, 3_000.0).is_empty());
        // Zero-length spans carry no audio and are dropped; inverted
        // spans normalize to a point and are dropped too.
        let w = vad_windows(&[(500.0, 500.0), (900.0, 800.0)], 30_000.0, 3_000.0);
        assert!(w.is_empty());
        // A real span still survives alongside the degenerate ones.
        let w = vad_windows(&[(500.0, 500.0), (0.0, 2_000.0)], 30_000.0, 3_000.0);
        assert_eq!(w, vec![(0.0, 2_000.0)]);
    }
}
