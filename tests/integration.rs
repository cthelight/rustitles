use libpgs::pgs::{
    CompositionObject, CompositionState, DisplaySetBuilder, ObjectBitmap, PaletteEntry, PcsData,
    PdsData,
};
use rustitles::events::{build_events, Frame, ObjectText};
use rustitles::out::srt;
use rustitles::render::{preprocess_for_ocr, Renderer};

fn white_palette(id: u8) -> PdsData {
    PdsData {
        id,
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

fn sample_set(pts_ms: f64) -> libpgs::pgs::DisplaySet {
    let w: u16 = 32;
    let h: u16 = 8;
    let mut pixels = vec![0u8; (w * h) as usize];
    for y in 2..6 {
        for x in 8..24 {
            pixels[(y * w + x) as usize] = 1;
        }
    }
    let obj = ObjectBitmap {
        id: 10,
        version: 0,
        width: w,
        height: h,
        pixels,
    };
    let pcs = PcsData {
        video_width: 1920,
        video_height: 1080,
        composition_number: 1,
        composition_state: CompositionState::Normal,
        palette_only: false,
        palette_id: 1,
        objects: vec![CompositionObject {
            object_id: 10,
            window_id: 0,
            x: 100,
            y: 900,
            crop: None,
        }],
    };
    DisplaySetBuilder::new((pts_ms * 90.0) as u64)
        .pcs(pcs)
        .palette(white_palette(1))
        .object(obj)
        .build()
        .expect("valid display set")
}

#[test]
fn render_synthetic_set() {
    let set = sample_set(1000.0);
    let mut renderer = Renderer::new();
    let rendered = renderer.render(&set, true).expect("renders");
    assert_eq!((rendered.video_width, rendered.video_height), (1920, 1080));
    assert_eq!(rendered.objects.len(), 1);
    let o = &rendered.objects[0];
    assert_eq!((o.x, o.y, o.crop_x, o.crop_y), (100, 900, 0, 0));
    assert_eq!((o.width, o.height), (32, 8));
    // Opaque white glyph region has full ink; corners are transparent.
    assert_eq!(o.ink[(3 * 32 + 16) as usize], 255);
    assert_eq!(o.ink[0], 0);
    assert_eq!(o.ink.len(), 32 * 8);
    assert_eq!(o.rgba.as_ref().expect("rgba requested").len(), 32 * 8 * 4);
    // RGBA of a white pixel: luma 235 -> full-range 255, alpha 255.
    let rgba = o.rgba.as_ref().expect("rgba requested");
    let p = (3 * 32 + 16) as usize * 4;
    assert_eq!(rgba[p], 255);
    assert_eq!(rgba[p + 3], 255);
}

#[test]
fn render_palette_reused_across_sets() {
    // Set 1 defines palette 1. Set 2 carries no PDS segment of its own —
    // the common PGS case — and must render using the retained palette.
    let set1 = sample_set(1000.0);
    let mut renderer = Renderer::new();
    assert!(renderer.render(&set1, false).is_some());

    let w: u16 = 16;
    let h: u16 = 4;
    let mut pixels = vec![0u8; (w * h) as usize];
    for x in 2..14 {
        pixels[x as usize] = 1; // top row
    }
    let obj = ObjectBitmap {
        id: 11,
        version: 0,
        width: w,
        height: h,
        pixels,
    };
    let pcs = PcsData {
        video_width: 1920,
        video_height: 1080,
        composition_number: 2,
        composition_state: CompositionState::Normal,
        palette_only: false,
        palette_id: 1,
        objects: vec![CompositionObject {
            object_id: 11,
            window_id: 0,
            x: 50,
            y: 700,
            crop: None,
        }],
    };
    let set2 = DisplaySetBuilder::new((2000.0 * 90.0) as u64)
        .pcs(pcs)
        .object(obj)
        .build()
        .expect("valid display set");
    let rendered = renderer.render(&set2, false).expect("renders");
    assert_eq!(rendered.objects.len(), 1);
    let o = &rendered.objects[0];
    assert_eq!((o.x, o.y), (50, 700));
    // Palette reused from set1: index 1 maps to fully opaque, index 0 to
    // transparent.
    assert_eq!(o.ink[8], 255);
    assert_eq!(o.ink[0], 0);
}

#[test]
fn pipeline_to_srt() {
    let set = sample_set(1000.0);
    let mut renderer = Renderer::new();
    let rendered = renderer.render(&set, false).unwrap();
    let obj = &rendered.objects[0];
    let prepared = preprocess_for_ocr(&obj.ink, obj.width, obj.height).unwrap();
    assert_eq!(
        prepared.data.len(),
        (prepared.width * prepared.height) as usize
    );

    let frames = vec![Frame {
        start_ms: set.pts_ms,
        objects: vec![ObjectText {
            text: "Hello world".into(),
            x: obj.x,
            y: obj.y,
            width: obj.width,
            height: obj.height,
            confidence: 99.0,
        }],
    }];
    let events = build_events(frames);
    assert_eq!(events.len(), 1);
    let (srt_text, _) = srt::render_srt(&events);
    assert!(srt_text.contains("1\n00:00:01,000 --> 00:00:04,000\nHello world"));
}

#[test]
fn render_missing_object_yields_empty() {
    let pcs = PcsData {
        video_width: 1920,
        video_height: 1080,
        composition_number: 1,
        composition_state: CompositionState::Normal,
        palette_only: false,
        palette_id: 1,
        objects: vec![CompositionObject {
            object_id: 99,
            window_id: 0,
            x: 0,
            y: 0,
            crop: None,
        }],
    };
    let set = DisplaySetBuilder::new(90_000)
        .pcs(pcs)
        .palette(white_palette(1))
        .build()
        .unwrap();
    let mut renderer = Renderer::new();
    let rendered = renderer.render(&set, false).unwrap();
    assert!(rendered.objects.is_empty());
}
