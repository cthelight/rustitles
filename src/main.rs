use std::io::Write as _;
use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use clap::{Parser, ValueEnum};

use rustitles::events::{build_events, Frame};
use rustitles::extract::{extract_display_sets, list_tracks, select_track, TrackInfo};
use rustitles::ocr::{Engine, EngineConfig};
use rustitles::out::{ass, srt};
use rustitles::pipeline::{process_sets, OcrCache, PipelineOptions, DEFAULT_BATCH};

#[derive(Parser, Debug)]
#[command(
    name = "rustitles",
    version,
    about = "Convert Blu-ray PGS bitmap subtitles in MKV/M2TS/SUP files to text-based SRT/ASS"
)]
struct Cli {
    /// Input file (MKV, M2TS/TS, or SUP)
    input: PathBuf,

    /// List PGS subtitle tracks and exit
    #[arg(long)]
    list: bool,

    /// Track number(s) to convert (comma-separated; default: auto)
    #[arg(short, long, value_delimiter = ',')]
    track: Option<Vec<u32>>,

    /// Output file (default: <input>.srt or <input>.ass)
    #[arg(short, long)]
    output: Option<PathBuf>,

    /// Output format
    #[arg(short, long, value_enum, default_value_t = Format::Srt)]
    format: Format,

    /// Tesseract language code (e.g. eng, deu, fra)
    #[arg(short, long, default_value = "eng")]
    lang: String,

    /// Tesseract traineddata directory (default: auto)
    #[arg(long)]
    tessdata: Option<String>,

    /// Start time in milliseconds
    #[arg(long)]
    start: Option<f64>,

    /// End time in milliseconds (exclusive)
    #[arg(long)]
    end: Option<f64>,

    /// Number of OCR worker threads (default: CPU count)
    #[arg(long)]
    workers: Option<usize>,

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

    let tracks = list_tracks(&cli.input)?;
    if cli.list {
        print_tracks(&cli.input, &tracks);
        return Ok(());
    }

    let track_ids: Vec<u32> = match &cli.track {
        Some(ids) => ids.clone(),
        None => {
            let t = select_track(&tracks)?;
            vec![t.track_id]
        }
    };

    let t0 = Instant::now();
    eprintln!("Extracting PGS data (track(s) {:?})...", track_ids);
    let ex = extract_display_sets(&cli.input, &track_ids, cli.start, cli.end)
        .with_context(|| format!("failed to extract from {}", cli.input.display()))?;
    let extract_secs = t0.elapsed().as_secs_f64();
    if ex.sets.is_empty() {
        bail!("no display sets found (empty track or time range outside content)");
    }
    let total_frames = ex.sets.len();
    let read_pct = if ex.file_size > 0 {
        ex.bytes_read as f64 * 100.0 / ex.file_size as f64
    } else {
        0.0
    };
    eprintln!(
        "Extracted {total_frames} display sets in {extract_secs:.2}s \
         (read {:.1} MB of {:.1} MB, {:.2}%)",
        ex.bytes_read as f64 / 1e6,
        ex.file_size as f64 / 1e6,
        read_pct
    );

    let workers = cli.workers.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
    });
    let engine = Engine::new(EngineConfig {
        language: cli.lang.clone(),
        workers,
        tessdata: cli.tessdata.clone(),
    })
    .context("failed to initialize OCR engine")?;

    let mut ocr_cache = OcrCache::default();
    let t_ocr = Instant::now();
    let processed = process_sets(
        &engine,
        ex.sets.iter().map(|(_, s)| s),
        &mut ocr_cache,
        &PipelineOptions {
            debug_dir: cli.debug_dir.clone(),
            batch_size: DEFAULT_BATCH,
            verbose: cli.verbose,
        },
    )
    .context("rendering/OCR pipeline failed")?;
    let ocr_secs = t_ocr.elapsed().as_secs_f64();

    let stats = processed.stats;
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

    let out_path = match &cli.output {
        Some(p) => p.clone(),
        None => {
            let stem = cli
                .input
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "subtitles".into());
            PathBuf::from(format!("{stem}.{}", cli.format.as_str()))
        }
    };
    let play_res = processed.video_size.unwrap_or((1920, 1080));
    match cli.format {
        Format::Srt => {
            let n = srt::write_srt(&events, &out_path)?;
            eprintln!("Wrote {n} lines to {}", out_path.display());
        }
        Format::Ass => {
            let n = ass::write_ass(&events, play_res, &out_path)?;
            eprintln!("Wrote {n} lines to {}", out_path.display());
        }
    }

    let total_secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "Done: {total_frames} display sets -> {} cues in {total_secs:.1}s (OCR: {ocr_secs:.1}s on {} objects)",
        events.len(),
        stats.ocr_runs
    );
    if cli.json {
        let stats = serde_json::json!({
            "input": cli.input.display().to_string(),
            "tracks": track_ids,
            "display_sets": total_frames,
            "cues": events.len(),
            "ocr_objects": stats.ocr_runs,
            "ocr_cache_hits": stats.cache_hits,
            "objects_rendered": stats.objects_total,
            "preprocess_failures": stats.preprocess_failures,
            "extract_secs": extract_secs,
            "ocr_secs": ocr_secs,
            "total_secs": total_secs,
            "file_size_bytes": ex.file_size,
            "bytes_read": ex.bytes_read,
            "bytes_read_pct": read_pct,
            "output": out_path.display().to_string(),
            "format": cli.format.as_str(),
        });
        println!("{}", serde_json::to_string_pretty(&stats)?);
    }
    Ok(())
}

fn print_tracks(input: &std::path::Path, tracks: &[TrackInfo]) {
    println!("PGS subtitle tracks in {}:", input.display());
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
            "  track {:<4} {:<6} {:<16} {:<24} {}",
            t.track_id,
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
