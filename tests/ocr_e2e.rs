//! End-to-end OCR: rasterize real text with ab_glyph, run it through the
//! full render -> preprocess -> OCR pipeline, and check the recognized text.
//! Skipped when the Liberation Sans font or tesseract is unavailable.

use ab_glyph::{point, Font, FontRef};
use libpgs::pgs::{
    CompositionObject, CompositionState, DisplaySet, DisplaySetBuilder, ObjectBitmap, PaletteEntry,
    PcsData, PdsData,
};
use rustitles::extract::SubtitleFrame;
use rustitles::ocr::{Engine, EngineConfig};
use rustitles::pipeline::{process_sets, OcrCache, PipelineOptions};

const FONT_CANDIDATES: &[&str] = &[
    "/usr/share/fonts/liberation-sans-fonts/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/TTF/LiberationSans-Regular.ttf",
];

fn font_bytes() -> Option<Vec<u8>> {
    FONT_CANDIDATES
        .iter()
        .find(|p| std::path::Path::new(p).exists())
        .map(|p| std::fs::read(p).expect("readable font file"))
}

/// Rasterize each line of text at `size` px on a shared canvas. Returns the
/// bitmap (1 = ink, 0 = transparent) plus its dimensions.
fn render_text_bitmap(lines: &[&str], size: f32) -> (Vec<u8>, u32, u32) {
    let bytes = font_bytes().expect("font found");
    let font = FontRef::try_from_slice(&bytes).expect("valid font file");
    let units = font.units_per_em().expect("units per em");
    let line_h = size * 1.4;
    let margin = 8.0f32;
    let w = 360u32;
    let h = (margin * 2.0 + line_h * lines.len() as f32).ceil() as u32;
    let mut bmp = vec![0u8; (w * h) as usize];

    for (line_idx, line) in lines.iter().enumerate() {
        let baseline = margin + line_idx as f32 * line_h + size;
        let mut pen_x = margin;
        for ch in line.chars() {
            let gid = font.glyph_id(ch);
            if gid.0 == 0 {
                continue;
            }
            let glyph = gid.with_scale_and_position(size, point(pen_x, baseline));
            let Some(outlined) = font.outline_glyph(glyph) else {
                continue;
            };
            let bb = outlined.px_bounds();
            outlined.draw(|x, y, cover| {
                if cover <= 0.5 {
                    return;
                }
                let ax = (bb.min.x + x as f32).round() as i32;
                let ay = (bb.min.y + y as f32).round() as i32;
                if ax >= 0 && (ax as u32) < w && ay >= 0 && (ay as u32) < h {
                    bmp[(ay as u32 * w + ax as u32) as usize] = 1;
                }
            });
            pen_x += font.h_advance_unscaled(gid) * size / units;
        }
    }
    (bmp, w, h)
}

fn text_palette() -> PdsData {
    PdsData {
        id: 1,
        version: 0,
        entries: vec![
            PaletteEntry {
                id: 0,
                luminance: 16,
                cr: 128,
                cb: 128,
                alpha: 0,
            },
            PaletteEntry {
                id: 1,
                luminance: 235,
                cr: 128,
                cb: 128,
                alpha: 255,
            },
        ],
    }
}

fn make_set(pts_ms: f64, pixels: &[u8], w: u32, h: u32) -> DisplaySet {
    let obj = ObjectBitmap {
        id: 7,
        version: 0,
        width: w as u16,
        height: h as u16,
        pixels: pixels.to_vec(),
    };
    let pcs = PcsData {
        video_width: 1920,
        video_height: 1080,
        composition_number: 1,
        composition_state: CompositionState::Normal,
        palette_only: false,
        palette_id: 1,
        objects: vec![CompositionObject {
            object_id: 7,
            window_id: 0,
            x: 300,
            y: 800,
            crop: None,
        }],
    };
    DisplaySetBuilder::new((pts_ms * 90.0) as u64)
        .pcs(pcs)
        .palette(text_palette())
        .object(obj)
        .build()
        .expect("valid display set")
}

#[test]
fn ocr_roundtrip_recognizes_rendered_text() {
    if font_bytes().is_none() {
        eprintln!("SKIP ocr_roundtrip: no Liberation Sans font found");
        return;
    }
    let engine = match Engine::new(EngineConfig {
        language: "eng".into(),
        workers: 2,
        tessdata: None,
    }) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("SKIP ocr_roundtrip: tesseract unavailable ({e})");
            return;
        }
    };

    let (pixels, w, h) = render_text_bitmap(&["HELLO", "WORLD"], 40.0);
    // Three identical sets with a batch size of 1: the first two are OCR'd
    // (results land in the cache one batch later), the third is a cache hit.
    let sets = [
        make_set(1000.0, &pixels, w, h),
        make_set(2000.0, &pixels, w, h),
        make_set(3000.0, &pixels, w, h),
    ];
    let mut cache = OcrCache::default();
    let mut it = sets.iter().cloned().map(|s| Ok(SubtitleFrame::Pgs(s)));
    let processed = process_sets(
        &engine,
        &mut it,
        &mut cache,
        &PipelineOptions {
            batch_size: 1,
            ..Default::default()
        },
    )
    .expect("pipeline runs");

    let text: String = processed
        .frames
        .iter()
        .flat_map(|f| f.objects.iter())
        .map(|o| o.text.to_uppercase())
        .collect();
    assert!(text.contains("HELLO"), "missing HELLO in: {text}");
    assert!(text.contains("WORLD"), "missing WORLD in: {text}");

    assert_eq!(processed.stats.ocr_runs, 2);
    assert_eq!(processed.stats.cache_hits, 1);
}
