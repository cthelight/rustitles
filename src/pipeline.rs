use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;

use crate::events::{Frame, ObjectText};
use crate::extract::SubtitleFrame;
use crate::ocr::{Batch, Engine, OcrOutcome, OcrRequest};
use crate::render::{preprocess_for_ocr, save_debug_png, Renderer};

pub const DEBUG_FRAME_CAP: usize = 500;
pub const DEFAULT_BATCH: usize = 256;

pub struct PipelineOptions {
    pub debug_dir: Option<PathBuf>,
    pub batch_size: usize,
    pub verbose: bool,
}

impl Default for PipelineOptions {
    fn default() -> Self {
        Self {
            debug_dir: None,
            batch_size: DEFAULT_BATCH,
            verbose: false,
        }
    }
}

#[derive(Default, Clone, Copy)]
pub struct PipelineStats {
    /// Objects handed to the renderer (before any filtering).
    pub objects_total: usize,
    /// OCR jobs actually run (cache misses).
    pub ocr_runs: usize,
    /// Objects answered from the OCR cache.
    pub cache_hits: usize,
    /// Objects with no visible ink (dropped before OCR).
    pub preprocess_failures: usize,
    /// DVD menu subpictures skipped (not subtitle text).
    pub menus_skipped: usize,
}

pub struct Processed {
    pub frames: Vec<Frame>,
    pub video_size: Option<(u16, u16)>,
    pub stats: PipelineStats,
    /// Display sets taken from the stream and rendered.
    pub sets_consumed: usize,
    /// Stream items that were errors (read/decode failures) and skipped.
    pub skipped_sets: usize,
    /// The last stream error, if any.
    pub last_error: Option<String>,
    /// Time spent blocked waiting for the reader to deliver sets.
    pub feed_wait_secs: f64,
    /// Time spent rendering + preprocessing (main thread).
    pub render_secs: f64,
    /// Time spent in engine.collect waiting for OCR results.
    pub ocr_wait_secs: f64,
}

/// Results for already-OCR'd bitmaps.
///
/// A PGS subtitle is usually shown for several seconds, so the same prepared
/// bitmap is re-submitted on every frame; caching the tesseract output keyed
/// by the bitmap avoids re-running OCR for it.
#[derive(Default)]
pub struct OcrCache {
    entries: HashMap<(u64, u32, u32), (String, f32)>,
    hits: usize,
}

impl OcrCache {
    pub fn get(&mut self, data: &[u8], w: u32, h: u32) -> Option<(String, f32)> {
        let key = key_for(data, w, h);
        let found = self.entries.get(&key).cloned();
        if found.is_some() {
            self.hits += 1;
        }
        found
    }

    pub fn insert(&mut self, data: &[u8], w: u32, h: u32, text: String, confidence: f32) {
        self.entries.insert(key_for(data, w, h), (text, confidence));
    }

    pub fn hits(&self) -> usize {
        self.hits
    }
}

fn key_for(data: &[u8], w: u32, h: u32) -> (u64, u32, u32) {
    let mut hasher = DefaultHasher::new();
    w.hash(&mut hasher);
    h.hash(&mut hasher);
    data.hash(&mut hasher);
    (hasher.finish(), w, h)
}

/// One rendered object queued for OCR.
struct Pending {
    frame_idx: usize,
    x: u16,
    y: u16,
    width: u16,
    height: u16,
    gray: Arc<Vec<u8>>,
    gw: u32,
    gh: u32,
}

/// Render + preprocess + OCR a stream of subtitle frames.
///
/// The main thread keeps rendering while workers OCR the previous batch:
/// a batch is submitted as soon as it is full, and only collected once the
/// next batch has been rendered (or the stream ends). Stream errors are
/// counted and skipped; a fatal error ends iteration on the next item.
pub fn process_sets(
    engine: &Engine,
    sets: &mut dyn Iterator<Item = Result<SubtitleFrame, String>>,
    cache: &mut OcrCache,
    opts: &PipelineOptions,
) -> Result<Processed> {
    let mut renderer = Renderer::new();
    let mut frames: Vec<Frame> = Vec::new();
    let mut stats = PipelineStats::default();
    let mut pending: Vec<Pending> = Vec::new();
    let mut inflight: Option<(Batch, Vec<Pending>)> = None;
    let mut debug_saved = 0usize;
    let mut last_report = Instant::now();
    let mut sets_consumed = 0usize;
    let mut skipped_sets = 0usize;
    let mut last_error: Option<String> = None;
    let mut feed_wait = 0f64;
    let mut render_secs = 0f64;
    let mut ocr_wait = 0f64;
    let mut video_size: Option<(u16, u16)> = None;
    let total = sets.size_hint().0.max(1);

    loop {
        let next_t0 = Instant::now();
        let Some(item) = sets.next() else {
            feed_wait += next_t0.elapsed().as_secs_f64();
            break;
        };
        feed_wait += next_t0.elapsed().as_secs_f64();
        let frame = match item {
            Ok(frame) => frame,
            Err(e) => {
                skipped_sets += 1;
                last_error = Some(e);
                continue;
            }
        };
        sets_consumed += 1;
        let i = sets_consumed;
        let render_t0 = Instant::now();
        // PGS display sets go through the stateful renderer (palettes,
        // multi-object assembly); DVD subpictures are already a single
        // rendered region.
        let (pts_ms, rendered) = match frame {
            SubtitleFrame::Pgs(set) => {
                let Some(rendered) = renderer.render(&set, opts.debug_dir.is_some()) else {
                    render_secs += render_t0.elapsed().as_secs_f64();
                    continue;
                };
                (set.pts_ms, rendered)
            }
            SubtitleFrame::Dvd(spu) => {
                if spu.is_menu {
                    stats.menus_skipped += 1;
                    continue;
                }
                (spu.pts_ms, spu.rendered_set())
            }
        };
        if rendered.objects.is_empty() {
            render_secs += render_t0.elapsed().as_secs_f64();
            continue;
        }
        if rendered.video_width > 0 && rendered.video_height > 0 {
            video_size = Some((rendered.video_width, rendered.video_height));
        }
        stats.objects_total += rendered.objects.len();
        let frame_idx = frames.len();
        frames.push(Frame {
            start_ms: pts_ms,
            objects: Vec::new(),
        });

        for obj in &rendered.objects {
            let Some(prepared) = preprocess_for_ocr(&obj.ink, obj.width, obj.height) else {
                stats.preprocess_failures += 1;
                frames[frame_idx].objects.push(ObjectText {
                    text: String::new(),
                    x: obj.x,
                    y: obj.y,
                    width: obj.width,
                    height: obj.height,
                    confidence: 0.0,
                });
                continue;
            };
            // Canvas position of the ink itself: the object is placed at
            // (x, y), the crop window starts at (crop_x, crop_y) inside it,
            // and the ink bounding box starts at (ink_x, ink_y) inside the
            // crop. OCR text belongs at the ink's position.
            let ix = obj
                .x
                .saturating_add(obj.crop_x)
                .saturating_add(prepared.ink_x);
            let iy = obj
                .y
                .saturating_add(obj.crop_y)
                .saturating_add(prepared.ink_y);
            if let Some(dir) = &opts.debug_dir {
                if debug_saved < DEBUG_FRAME_CAP {
                    let _ = std::fs::create_dir_all(dir);
                    if let Some(rgba) = &obj.rgba {
                        save_debug_png(
                            dir.join(format!("{frame_idx:06}_{:02}.png", obj.object_id)),
                            rgba,
                            obj.width,
                            obj.height,
                        );
                    }
                    save_prepared_png(
                        dir.join(format!("{frame_idx:06}_{:02}_ocr.png", obj.object_id)),
                        &prepared.data,
                        prepared.width,
                        prepared.height,
                    );
                    debug_saved += 1;
                }
            }
            if let Some((text, confidence)) =
                cache.get(&prepared.data, prepared.width, prepared.height)
            {
                frames[frame_idx].objects.push(ObjectText {
                    text,
                    x: ix,
                    y: iy,
                    width: prepared.ink_width,
                    height: prepared.ink_height,
                    confidence,
                });
                continue;
            }
            pending.push(Pending {
                frame_idx,
                x: ix,
                y: iy,
                width: prepared.ink_width,
                height: prepared.ink_height,
                gray: Arc::new(prepared.data),
                gw: prepared.width,
                gh: prepared.height,
            });
        }
        render_secs += render_t0.elapsed().as_secs_f64();

        if pending.len() >= opts.batch_size.max(1) {
            if let Some((batch, prev)) = inflight.take() {
                let collect_t0 = Instant::now();
                let outcomes = engine.collect(batch)?;
                ocr_wait += collect_t0.elapsed().as_secs_f64();
                apply(&mut frames, &prev, outcomes, cache)?;
                stats.ocr_runs += prev.len();
            }
            inflight = Some(submit(engine, &mut pending)?);
        }

        if opts.verbose && last_report.elapsed() > Duration::from_secs(2) {
            let t = pts_ms;
            eprintln!(
                "  [{:.1}%] {}/{} frames, {} cues, t={:02}:{:02}:{:02}...",
                (i as f64 / total.max(1) as f64) * 100.0,
                i + 1,
                total,
                frames.len(),
                t / 3_600_000.0,
                (t / 60_000.0) % 60.0,
                (t / 1000.0) % 60.0
            );
            last_report = Instant::now();
        }
    }

    // At the end of the stream there can be a submitted-but-uncollected
    // batch AND a trailing partial batch; both must be collected.
    if let Some((batch, prev)) = inflight.take() {
        let collect_t0 = Instant::now();
        let outcomes = engine.collect(batch)?;
        ocr_wait += collect_t0.elapsed().as_secs_f64();
        apply(&mut frames, &prev, outcomes, cache)?;
        stats.ocr_runs += prev.len();
    }
    if !pending.is_empty() {
        let (batch, drained) = submit(engine, &mut pending)?;
        let collect_t0 = Instant::now();
        let outcomes = engine.collect(batch)?;
        ocr_wait += collect_t0.elapsed().as_secs_f64();
        apply(&mut frames, &drained, outcomes, cache)?;
        stats.ocr_runs += drained.len();
    }
    stats.cache_hits = cache.hits();

    Ok(Processed {
        frames,
        video_size: video_size.or_else(|| renderer.video_size()),
        stats,
        sets_consumed,
        skipped_sets,
        last_error,
        feed_wait_secs: feed_wait,
        render_secs,
        ocr_wait_secs: ocr_wait,
    })
}

fn submit(engine: &Engine, pending: &mut Vec<Pending>) -> Result<(Batch, Vec<Pending>)> {
    let drained = std::mem::take(pending);
    let requests: Vec<OcrRequest> = drained
        .iter()
        .map(|p| OcrRequest {
            data: p.gray.clone(),
            width: p.gw,
            height: p.gh,
        })
        .collect();
    let batch = engine.submit(&requests)?;
    Ok((batch, drained))
}

fn apply(
    frames: &mut [Frame],
    pending: &[Pending],
    outcomes: Vec<OcrOutcome>,
    cache: &mut OcrCache,
) -> Result<()> {
    for (p, oc) in pending.iter().zip(outcomes) {
        cache.insert(&p.gray, p.gw, p.gh, oc.text.clone(), oc.confidence);
        frames[p.frame_idx].objects.push(ObjectText {
            text: oc.text,
            x: p.x,
            y: p.y,
            width: p.width,
            height: p.height,
            confidence: oc.confidence,
        });
    }
    Ok(())
}

fn save_prepared_png(path: impl AsRef<std::path::Path>, gray: &[u8], w: u32, h: u32) {
    let Some(img) = image::GrayImage::from_raw(w, h, gray.to_vec()) else {
        return;
    };
    let _ = image::DynamicImage::ImageLuma8(img).save(path);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ocr_cache_miss_then_hit() {
        let mut cache = OcrCache::default();
        assert_eq!(cache.hits(), 0);
        assert!(cache.get(&[1, 2, 3], 2, 1).is_none());
        cache.insert(&[1, 2, 3], 2, 1, "abc".into(), 90.0);
        let (text, confidence) = cache.get(&[1, 2, 3], 2, 1).expect("hit");
        assert_eq!((text.as_str(), confidence), ("abc", 90.0));
        assert_eq!(cache.hits(), 1);
        // Same bytes, different size: a different key.
        assert!(cache.get(&[1, 2, 3], 3, 1).is_none());
    }
}
