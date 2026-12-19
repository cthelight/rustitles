use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};

use rustitles::asr::{segments_to_events, whisper};
use rustitles::audio::{select_audio_track, AudioSource, AudioTrackInfo};
use rustitles::events::{build_events, Frame};
use rustitles::extract::{select_track, Source, TrackInfo};
use rustitles::ocr::{Engine, EngineConfig};
use rustitles::out::{ass, srt};
use rustitles::pipeline::{process_sets, OcrCache, PipelineOptions, DEFAULT_BATCH};

#[derive(Parser, Debug)]
#[command(
    name = "rustitles",
    version,
    about = "Convert Blu-ray PGS and DVD VobSub bitmap subtitles in MKV/M2TS/SUP files to \
             text-based SRT/ASS; with --speech, transcribe an audio track instead"
)]
struct Cli {
    /// Input file (MKV, M2TS/TS, SUP, or an audio file with --speech).
    /// Not required for --list-gpus.
    input: Option<PathBuf>,

    /// List subtitle tracks (audio tracks with --speech) and exit
    #[arg(long)]
    list: bool,

    /// List the GPUs visible to the Vulkan backend and exit
    /// (needs a build with --features vulkan; see README)
    #[arg(long)]
    list_gpus: bool,

    /// Force CPU inference for --speech. Default: use a GPU when one
    /// is visible (vulkan builds only); falls back to CPU automatically
    /// when no GPU is usable.
    #[arg(long)]
    no_gpu: bool,

    /// GPU device index for --speech (default: 0; see --list-gpus)
    #[arg(long, value_name = "N")]
    gpu_device: Option<u32>,

    /// Track number(s) to convert (comma-separated; default: auto).
    /// With --speech: the audio track to transcribe (single track).
    #[arg(short, long, value_delimiter = ',')]
    track: Option<Vec<u32>>,

    /// Output file (default: <input>.srt or <input>.ass)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Output format
    #[arg(short, long, value_enum, default_value_t = Format::Srt)]
    format: Format,

    /// Tesseract language code (e.g. eng, deu, fra).
    /// Default: auto-detect from the subtitle track's language.
    /// With --speech: a whisper language code (e.g. en, de, ja); the track's
    /// language is used when omitted.
    #[arg(short, long)]
    lang: Option<String>,

    /// Tesseract traineddata directory (default: auto)
    #[arg(long)]
    tessdata: Option<String>,

    /// Start time in milliseconds
    #[arg(long)]
    start: Option<f64>,

    /// End time in milliseconds (exclusive)
    #[arg(long)]
    end: Option<f64>,

    /// Number of OCR worker threads (default: min(CPU count, 8)).
    /// With --speech: whisper inference threads, clamped to the logical
    /// CPU count (ggml's spin-waiting threads thrash when oversubscribed).
    #[arg(long)]
    workers: Option<usize>,

    /// Parallel file handles for reading subtitle blocks (default: min(CPU count, 8)).
    /// Only meaningful for MKV files with a cue table.
    #[arg(long)]
    read_workers: Option<usize>,

    /// Directory to dump rendered object PNGs for debugging
    #[arg(long)]
    debug_dir: Option<PathBuf>,

    /// Minimum OCR confidence (0-100) for an object to be kept
    #[arg(long, default_value_t = 0.0)]
    min_confidence: f32,

    /// Print I/O and OCR statistics as JSON at the end
    #[arg(long)]
    json: bool,

    /// Verbose progress output
    #[arg(short, long)]
    verbose: bool,

    /// Transcribe the input's audio track to subtitles (speech-to-text)
    /// instead of OCR'ing bitmap subtitles.
    #[arg(long)]
    speech: bool,

    /// Whisper model file (GGML). Default: the standard base model,
    /// downloaded to the cache dir on first use.
    #[arg(long)]
    model: Option<PathBuf>,

    /// Whisper model size preset for --speech (default: base; the
    /// .en variant is used when the language resolves to English).
    /// Downloaded to the cache dir on first use. Ignored with --model.
    #[arg(long, value_enum, value_name = "SIZE")]
    model_size: Option<ModelSize>,

    /// Beam search width for --speech (default: greedy decoding).
    /// Slower (roughly linear in N), slightly more accurate.
    #[arg(long, value_name = "N")]
    beam: Option<usize>,

    /// Decode VAD windows with K concurrent worker threads (each holds
    /// its own whisper state; model weights stay shared). Default: auto
    /// — split the --workers budget so every worker keeps >= 4 threads.
    /// On the GPU backend the default is 1 (windows serialize on the
    /// device). Only meaningful with --vad.
    #[arg(long, value_name = "K")]
    asr_parallel: Option<usize>,

    /// Use voice activity detection for --speech: decode only speech
    /// spans in <= 30 s windows. Strongly recommended for audio longer
    /// than ~10 minutes, where plain decoding accumulates timestamp
    /// drift (downloads a small VAD model on first use).
    #[arg(long)]
    vad: bool,
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum ModelSize {
    Tiny,
    Base,
    Small,
    Medium,
    /// large-v3 (~3 GB, slow on CPU).
    Large,
    /// large-v3-turbo (~1.6 GB, near-large quality, faster).
    Turbo,
}

impl ModelSize {
    fn as_str(self) -> &'static str {
        match self {
            ModelSize::Tiny => "tiny",
            ModelSize::Base => "base",
            ModelSize::Small => "small",
            ModelSize::Medium => "medium",
            ModelSize::Large => "large",
            ModelSize::Turbo => "turbo",
        }
    }
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum Format {
    Srt,
    Ass,
}

impl Format {
    fn as_str(self) -> &'static str {
        match self {
            Format::Srt => "srt",
            Format::Ass => "ass",
        }
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();

    if cli.list_gpus {
        return run_list_gpus();
    }

    let input = cli
        .input
        .as_deref()
        .context("an input file is required (or pass --list-gpus)")?;

    if cli.speech {
        return run_speech(&cli, input);
    }

    let t0 = Instant::now();
    let t_open = Instant::now();
    let source =
        Source::open(input).with_context(|| format!("failed to open {}", input.display()))?;
    let open_secs = t_open.elapsed().as_secs_f64();
    let tracks = source.tracks();

    if cli.list {
        print_tracks(input, tracks);
        return Ok(());
    }

    let track_ids: Vec<u32> = match &cli.track {
        Some(ids) => {
            if ids
                .iter()
                .any(|id| !tracks.iter().any(|t| t.track_id == *id))
            {
                let available: Vec<u32> = tracks.iter().map(|t| t.track_id).collect();
                bail!("unknown track(s) in {:?}; available: {:?}", ids, available);
            }
            ids.clone()
        }
        None => {
            let t = select_track(tracks)?;
            vec![t.track_id]
        }
    };

    // Tesseract init is heavy; past ~8 workers the pool no longer keeps up
    // with the single rendering thread and just wastes memory.
    let workers = cli.workers.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4)
    });
    // NFS random reads are latency-bound (each block read costs a round trip),
    // so the read pool benefits from more parallel file handles than the CPU
    // count would suggest. 16 is modest enough not to overwhelm a typical NAS.
    let read_workers = cli.read_workers.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get().min(16))
            .unwrap_or(4)
    });
    // One engine per resolved language (tracks may differ).
    let mut engines: HashMap<String, Engine> = HashMap::new();
    let mut ocr_cache = OcrCache::default();

    let multi = track_ids.len() > 1;
    let suffix_for = |tid: u32| -> String {
        let lang = tracks
            .iter()
            .find(|t| t.track_id == tid)
            .and_then(|t| t.language.clone())
            .filter(|l| !l.is_empty());
        if let Some(l) = &lang {
            let sharing = track_ids
                .iter()
                .filter(|&&id| {
                    tracks
                        .iter()
                        .find(|t| t.track_id == id)
                        .and_then(|t| t.language.clone())
                        .as_deref()
                        == Some(l.as_str())
                })
                .count();
            if sharing == 1 {
                return l.clone();
            }
        }
        format!("t{tid}")
    };

    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "subtitles".into());

    let t_ocr = Instant::now();
    let mut outputs: Vec<PathBuf> = Vec::new();
    let mut total_sets = 0usize;
    let mut total_skipped = 0usize;
    let mut total_cues = 0usize;
    let mut sum_ocr_runs = 0usize;
    let mut sum_cache_hits = 0usize;
    let mut sum_objects = 0usize;
    let mut sum_preproc = 0usize;
    let mut sum_menus_skipped = 0usize;
    let mut bytes_read = 0u64;
    let mut physical_bytes = 0u64;
    let mut read_calls = 0u64;
    let mut read_wall_secs = 0f64;
    let mut feed_wait_secs = 0f64;
    let mut render_secs = 0f64;
    let mut ocr_wait_secs = 0f64;
    let mut engine_init_secs = 0f64;
    let mut play_res: (u16, u16) = (1920, 1080);
    let mut track_langs: Vec<String> = Vec::new();

    for tid in &track_ids {
        // Skip tracks with zero cues in range before paying for OCR init.
        let estimated = source.estimate_sets(*tid, cli.start, cli.end);
        if estimated == Some(0) {
            eprintln!("Track {tid}: no cues in range, skipping");
            continue;
        }
        if multi {
            eprintln!(
                "Track {tid} ({}): {} display sets expected",
                suffix_for(*tid),
                estimated.map_or("count unknown".to_string(), |n| n.to_string())
            );
        }

        let suffix = suffix_for(*tid);
        let out_path = if multi {
            match &cli.output {
                Some(p) => suffixed_path(p, &suffix, cli.format.as_str()),
                None => PathBuf::from(format!("{stem}_{suffix}.{}", cli.format.as_str())),
            }
        } else {
            match &cli.output {
                Some(p) => p.clone(),
                None => PathBuf::from(format!("{stem}.{}", cli.format.as_str())),
            }
        };
        // Per-track debug subdirectory so frame indices don't collide.
        let debug_dir = match &cli.debug_dir {
            Some(d) if multi => Some(d.join(format!("t{tid}"))),
            other => other.clone(),
        };

        // Resolve this track's OCR language: explicit --lang wins, else
        // the track's Matroska language mapped to a tesseract code.
        let lang = match &cli.lang {
            Some(l) => l.clone(),
            None => {
                let track_lang = tracks
                    .iter()
                    .find(|t| t.track_id == *tid)
                    .and_then(|t| t.language.clone());
                match track_lang.as_deref().and_then(tess_language_for) {
                    Some(l) => l.to_string(),
                    None => {
                        eprintln!(
                            "warning: track {tid} language {:?} not supported by tesseract, using 'eng'",
                            track_lang.as_deref().unwrap_or("(unknown)")
                        );
                        "eng".to_string()
                    }
                }
            }
        };
        let engine = if engines.contains_key(&lang) {
            engines.get(&lang).unwrap()
        } else {
            let init_t0 = Instant::now();
            let e = Engine::new(EngineConfig {
                language: lang.clone(),
                workers,
                tessdata: cli.tessdata.clone(),
            })
            .with_context(|| format!("failed to initialize OCR engine for language '{lang}'"))?;
            engine_init_secs += init_t0.elapsed().as_secs_f64();
            engines.insert(lang.clone(), e);
            engines.get(&lang).unwrap()
        };
        track_langs.push(lang.clone());

        let mut stream = source.pull(*tid, cli.start, cli.end, read_workers);
        let hits_before = ocr_cache.hits();
        let processed = process_sets(
            engine,
            &mut stream,
            &mut ocr_cache,
            &PipelineOptions {
                debug_dir,
                batch_size: DEFAULT_BATCH,
                verbose: cli.verbose,
            },
        )
        .with_context(|| format!("rendering/OCR pipeline failed for track {tid}"))?;
        let sstats = stream.stats();
        bytes_read += sstats.bytes_read;
        physical_bytes += sstats.physical_bytes;
        read_calls += sstats.read_calls;
        read_wall_secs += sstats.read_wall_secs;
        feed_wait_secs += processed.feed_wait_secs;
        render_secs += processed.render_secs;
        ocr_wait_secs += processed.ocr_wait_secs;
        total_skipped += processed.skipped_sets;
        if cli.verbose {
            eprintln!(
                "  track {tid} timing: read_wall={:.2}s ({:.1} MB in {} reads / logical {:.1} MB) \
                 feed_wait={:.2}s render={:.2}s ocr_collect={:.2}s",
                sstats.read_wall_secs,
                sstats.physical_bytes as f64 / 1e6,
                sstats.read_calls,
                sstats.bytes_read as f64 / 1e6,
                processed.feed_wait_secs,
                processed.render_secs,
                processed.ocr_wait_secs
            );
        }
        if processed.skipped_sets > 0 {
            eprintln!(
                "warning: track {tid} skipped {} unreadable set(s), last error: {}",
                processed.skipped_sets,
                processed.last_error.unwrap_or_else(|| "?".into())
            );
        }
        if processed.sets_consumed == 0 {
            eprintln!("Track {tid}: no display sets produced, skipping output");
            continue;
        }
        total_sets += processed.sets_consumed;
        let mut stats = processed.stats;
        stats.cache_hits = ocr_cache.hits() - hits_before;
        eprintln!(
            "Track {tid}: {} display sets (read {:.1} MB of {:.1} MB, {:.2}%)",
            processed.sets_consumed,
            sstats.bytes_read as f64 / 1e6,
            source.file_size() as f64 / 1e6,
            if source.file_size() > 0 {
                sstats.bytes_read as f64 * 100.0 / source.file_size() as f64
            } else {
                0.0
            }
        );

        let mut frames = processed.frames;
        // Drop objects below the confidence threshold, then frames without text.
        for f in frames.iter_mut() {
            f.objects
                .retain(|o| o.text.trim().is_empty() || o.confidence >= cli.min_confidence);
        }
        let mut non_empty: Vec<Frame> = frames
            .into_iter()
            .filter(|f| f.objects.iter().any(|o| !o.text.trim().is_empty()))
            .collect();
        non_empty.sort_by(|a, b| {
            a.start_ms
                .partial_cmp(&b.start_ms)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let events = build_events(non_empty);

        play_res = processed.video_size.unwrap_or(play_res);
        let cues_written = match cli.format {
            Format::Srt => srt::write_srt(&events, &out_path)?,
            Format::Ass => ass::write_ass(&events, play_res, ass::Layout::Positioned, &out_path)?,
        };
        eprintln!("Wrote {cues_written} cues to {}", out_path.display());
        total_cues += cues_written;
        sum_ocr_runs += stats.ocr_runs;
        sum_cache_hits += stats.cache_hits;
        sum_objects += stats.objects_total;
        sum_preproc += stats.preprocess_failures;
        sum_menus_skipped += stats.menus_skipped;
        outputs.push(out_path);
    }
    let ocr_secs = t_ocr.elapsed().as_secs_f64();
    let total_secs = t0.elapsed().as_secs_f64();

    if total_sets == 0 {
        bail!("no display sets found (empty track or time range outside content)");
    }

    let read_pct = if source.file_size() > 0 {
        bytes_read as f64 * 100.0 / source.file_size() as f64
    } else {
        0.0
    };
    eprintln!(
        "Done: {total_sets} display sets -> {total_cues} cues in {total_secs:.1}s \
         (OCR: {ocr_secs:.1}s on {sum_ocr_runs} objects; \
         read {:.1} MB of {:.1} MB, {:.2}%)",
        bytes_read as f64 / 1e6,
        source.file_size() as f64 / 1e6,
        read_pct
    );
    if cli.verbose {
        eprintln!(
            "timing: open={open_secs:.2}s engine_init={engine_init_secs:.2}s \
             read_wall={read_wall_secs:.2}s (physical {:.1} MB in {read_calls} reads / logical {:.1} MB) \
             feed_wait={feed_wait_secs:.2}s render={render_secs:.2}s ocr_collect={ocr_wait_secs:.2}s",
            physical_bytes as f64 / 1e6,
            bytes_read as f64 / 1e6
        );
    }
    if cli.json {
        let stats = serde_json::json!({
            "input": input.display().to_string(),
            "tracks": track_ids,
            "display_sets": total_sets,
            "skipped_sets": total_skipped,
            "cues": total_cues,
            "ocr_objects": sum_ocr_runs,
            "ocr_cache_hits": sum_cache_hits,
            "objects_rendered": sum_objects,
            "preprocess_failures": sum_preproc,
            "menus_skipped": sum_menus_skipped,
            "ocr_secs": ocr_secs,
            "total_secs": total_secs,
            "file_size_bytes": source.file_size(),
            "bytes_read": bytes_read,
            "bytes_read_pct": read_pct,
            "physical_bytes_read": physical_bytes,
            "read_calls": read_calls,
            "open_secs": open_secs,
            "engine_init_secs": engine_init_secs,
            "read_wall_secs": read_wall_secs,
            "feed_wait_secs": feed_wait_secs,
            "render_secs": render_secs,
            "ocr_collect_secs": ocr_wait_secs,
            "read_workers": read_workers,
            "ocr_workers": workers,
            "output": outputs.first().map(|p| p.display().to_string()),
            "outputs": outputs
                .iter()
                .map(|p| p.display().to_string())
                .collect::<Vec<_>>(),
            "track_languages": track_langs,
            "format": cli.format.as_str(),
        });
        println!("{}", serde_json::to_string_pretty(&stats)?);
    }
    Ok(())
}

/// `--speech`: decode one audio track and transcribe it with whisper.cpp.
/// Bypasses the bitmap-subtitle pipeline entirely (Source/libpgs), since
/// audio-only inputs have no PGS/VobSub tracks to extract.
fn run_speech(cli: &Cli, input: &Path) -> Result<()> {
    let t0 = Instant::now();
    let t_open = Instant::now();
    let source =
        AudioSource::open(input).with_context(|| format!("failed to open {}", input.display()))?;
    let open_secs = t_open.elapsed().as_secs_f64();
    let tracks = source.tracks();

    if cli.list {
        print_audio_tracks(input, tracks);
        return Ok(());
    }

    let track = select_audio_track(tracks, cli.track.as_deref())?;
    eprintln!(
        "Audio track {}: {} {} {}",
        track.track_id,
        track.codec.as_deref().unwrap_or("?"),
        track.language.as_deref().unwrap_or("und"),
        track.name.as_deref().unwrap_or("")
    );

    // Whisper language: explicit --lang wins, else the track's Matroska
    // language; anything whisper does not know maps to auto-detect.
    let lang = match &cli.lang {
        Some(l) => match whisper::whisper_language_for(l) {
            Some(w) => Some(w),
            None => {
                eprintln!("warning: --lang '{l}' is not a language whisper knows; auto-detecting");
                None
            }
        },
        None => track
            .language
            .as_deref()
            .and_then(whisper::whisper_language_for),
    };

    let t_decode = Instant::now();
    let audio = source.decode(track, cli.start, cli.end)?;
    let decode_secs = t_decode.elapsed().as_secs_f64();
    let audio_secs = audio.samples.len() as f64 / rustitles::audio::TARGET_RATE as f64;
    eprintln!(
        "Decoded {:.1}s of 16 kHz mono audio in {decode_secs:.2}s",
        audio_secs
    );

    let model_path = whisper::resolve_model(
        cli.model.as_deref(),
        cli.model_size.map(|m| m.as_str()),
        lang,
    )?;
    let vad_path = if cli.vad {
        Some(whisper::resolve_vad_model()?)
    } else {
        None
    };
    if vad_path.is_none() && audio_secs > 600.0 {
        eprintln!(
            "note: {} min of audio without --vad; long-form decoding can drift \
             timestamps by several seconds. Consider --vad for accurate timing.",
            (audio_secs / 60.0).round() as u64
        );
    }

    let gpu_opts = whisper::GpuOptions {
        enabled: !cli.no_gpu,
        device: cli.gpu_device.unwrap_or(0) as i32,
    };
    let t_load = Instant::now();
    let mut engine = whisper::Engine::load(&model_path, &gpu_opts)
        .with_context(|| format!("failed to load model {}", model_path.display()))?;
    let load_secs = t_load.elapsed().as_secs_f64();
    eprintln!("Loaded model {} in {load_secs:.2}s", model_path.display());

    // Measured sweet spot: whisper decoding is memory-bandwidth-bound, so
    // spreading threads over VAD windows beat using every core on a
    // 12-thread laptop (21 s vs 23 s on a 5-min slice). Larger budgets
    // are hard-clamped inside `transcribe` to the logical core count —
    // ggml's spin-waiting threads make oversubscription thrash badly
    // (measured: 16 threads on 12 CPUs ran >20x slower).
    let threads = cli.workers.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get().min(8))
            .unwrap_or(4)
    });
    let t_asr = Instant::now();
    let segments = engine.transcribe(
        &audio.samples,
        lang,
        threads,
        cli.beam,
        cli.asr_parallel,
        vad_path.as_deref(),
    )?;
    let asr_secs = t_asr.elapsed().as_secs_f64();
    let n_segments = segments.len();
    eprintln!("Recognized {n_segments} segment(s) in {asr_secs:.1}s");

    let events = segments_to_events(segments, audio.first_sample_ms);
    if events.is_empty() {
        bail!("speech recognition produced no text (no speech in the selected range?)");
    }

    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "speech".into());
    let out_path = cli
        .output
        .clone()
        .unwrap_or_else(|| PathBuf::from(format!("{stem}.{}", cli.format.as_str())));
    let cues_written = match cli.format {
        Format::Srt => srt::write_srt(&events, &out_path)?,
        // ASR cues have no screen positions; centre them at the bottom.
        Format::Ass => ass::write_ass(&events, (1920, 1080), ass::Layout::Centred, &out_path)?,
    };
    eprintln!("Wrote {cues_written} cues to {}", out_path.display());

    if cli.json {
        let stats = serde_json::json!({
            "input": input.display().to_string(),
            "mode": "speech",
            "audio_track": track.track_id,
            "audio_codec": track.codec,
            "language": lang,
            "audio_secs": audio_secs,
            "segments": n_segments,
            "cues": cues_written,
            "model": model_path.display().to_string(),
            "gpu": engine.gpu.as_ref().map(|g| g.name.clone()),
            "vad": vad_path.is_some(),
            "beam": cli.beam.unwrap_or(0),
            "asr_parallel": cli.asr_parallel.unwrap_or(0),
            "asr_workers": threads,
            "open_secs": open_secs,
            "decode_secs": decode_secs,
            "model_load_secs": load_secs,
            "asr_secs": asr_secs,
            "total_secs": t0.elapsed().as_secs_f64(),
            "output": out_path.display().to_string(),
            "format": cli.format.as_str(),
        });
        println!("{}", serde_json::to_string_pretty(&stats)?);
    }
    Ok(())
}

/// `--list-gpus`: show the GPUs the Vulkan backend can see, in the
/// numbering `--gpu-device` uses, and exit.
fn run_list_gpus() -> Result<()> {
    if !cfg!(feature = "vulkan") {
        println!(
            "this build has no Vulkan support; \
             rebuild with --features vulkan to enable GPU inference"
        );
        return Ok(());
    }
    let gpus = whisper::list_gpus();
    if gpus.is_empty() {
        println!("no Vulkan GPU devices visible (missing or broken Vulkan driver?)");
        return Ok(());
    }
    println!("GPU devices visible to the Vulkan backend:");
    for g in &gpus {
        println!(
            "  gpu {}: {} — {} MiB free of {} MiB",
            g.index,
            g.name,
            g.free_bytes >> 20,
            g.total_bytes >> 20
        );
    }
    Ok(())
}

/// Map a Matroska/BCP-47 language code to a Tesseract language code.
fn tess_language_for(code: &str) -> Option<&'static str> {
    match code.to_ascii_lowercase().as_str() {
        "en" | "eng" | "english" => Some("eng"),
        "de" | "deu" | "ger" | "deutsch" => Some("deu"),
        "fr" | "fra" | "fre" | "francais" => Some("fra"),
        "it" | "ita" => Some("ita"),
        "es" | "spa" | "esp" => Some("spa"),
        "pt" | "por" => Some("por"),
        "nl" | "nld" | "dut" => Some("nld"),
        "ru" | "rus" => Some("rus"),
        "ja" | "jpn" => Some("jpn"),
        "ko" | "kor" => Some("kor"),
        "zh" | "chi" => Some("chi_sim"),
        "sv" | "swe" => Some("swe"),
        "pl" | "pol" => Some("pol"),
        "tr" | "tur" => Some("tur"),
        "el" | "ell" | "gre" => Some("ell"),
        "cs" | "ces" | "cze" => Some("ces"),
        "hu" | "hun" => Some("hun"),
        "ro" | "ron" => Some("ron"),
        "uk" | "ukr" => Some("ukr"),
        "he" | "heb" => Some("heb"),
        "ar" | "ara" => Some("ara"),
        "th" | "tha" => Some("tha"),
        "vi" | "vie" => Some("vie"),
        "id" | "ind" => Some("ind"),
        "fi" | "fin" => Some("fin"),
        "da" | "dan" => Some("dan"),
        "no" | "nor" => Some("nor"),
        _ => None,
    }
}

/// `dir/name.ext` with `_suffix` inserted before the extension
/// (`dir/name_suffix.ext`); falls back to `fallback_ext` when `path`
/// has no extension.
fn suffixed_path(path: &Path, suffix: &str, fallback_ext: &str) -> PathBuf {
    let file_name = path
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "subtitles".into());
    let (stem, ext) = match file_name.rsplit_once('.') {
        Some((s, e)) if !e.is_empty() && !s.is_empty() => (s.to_string(), e.to_string()),
        _ => (file_name, fallback_ext.to_string()),
    };
    let parent = path
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("."));
    parent.join(format!("{stem}_{suffix}.{ext}"))
}

fn print_tracks(input: &std::path::Path, tracks: &[TrackInfo]) {
    println!("Subtitle tracks in {}:", input.display());
    if tracks.is_empty() {
        println!("  (none found)");
        return;
    }
    for t in tracks {
        let lang = t.language.as_deref().unwrap_or("-");
        let name = t.name.as_deref().unwrap_or("");
        let count = t
            .display_set_count
            .map(|c| format!("{c} frames"))
            .unwrap_or_else(|| "count unknown".to_string());
        let flags: Vec<&str> = [(t.flag_default, "default"), (t.flag_forced, "forced")]
            .into_iter()
            .filter(|(on, _)| *on)
            .map(|(_, f)| f)
            .collect();
        println!(
            "  track {:<4} {:<7} {:<6} {:<16} {:<24} {}",
            t.track_id,
            t.format.as_str(),
            lang,
            count,
            if name.is_empty() { "-" } else { name },
            if flags.is_empty() {
                String::new()
            } else {
                format!("[{}]", flags.join(","))
            }
        );
    }
    let _ = std::io::stdout().flush();
}

fn print_audio_tracks(input: &std::path::Path, tracks: &[AudioTrackInfo]) {
    println!("Audio tracks in {}:", input.display());
    if tracks.is_empty() {
        println!("  (none found)");
        return;
    }
    for t in tracks {
        let lang = t.language.as_deref().unwrap_or("-");
        let codec = t.codec.as_deref().unwrap_or("?");
        let channels = t
            .channels
            .map(|c| format!("{c}ch"))
            .unwrap_or_else(|| "?".to_string());
        let rate = t
            .sample_rate
            .map(|r| format!("{r} Hz"))
            .unwrap_or_else(|| "?".to_string());
        let name = t.name.as_deref().unwrap_or("");
        println!(
            "  track {:<4} {:<12} {:<6} {:<5} {:<10} {:<24} {}",
            t.track_id,
            codec,
            lang,
            channels,
            rate,
            if name.is_empty() { "-" } else { name },
            if t.flag_default { "[default]" } else { "" }
        );
    }
    let _ = std::io::stdout().flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tess_language_mapping() {
        assert_eq!(tess_language_for("eng"), Some("eng"));
        assert_eq!(tess_language_for("DEU"), Some("deu"));
        assert_eq!(tess_language_for("fre"), Some("fra"));
        assert_eq!(tess_language_for("zh"), Some("chi_sim"));
        assert_eq!(tess_language_for("xx-unknown"), None);
    }

    #[test]
    fn suffixed_path_inserts_before_extension() {
        let p = suffixed_path(Path::new("/tmp/sub.srt"), "eng", "srt");
        assert_eq!(p, PathBuf::from("/tmp/sub_eng.srt"));
        let p = suffixed_path(Path::new("out"), "t5", "srt");
        assert_eq!(p, PathBuf::from("out_t5.srt"));
    }
}
