use std::collections::HashMap;

use image::{GrayImage, RgbaImage};
use libpgs::pgs::{decode_rle, DisplaySet, OdsData, PcsData, PdsData, SegmentType, SequenceFlag};

pub struct RenderedObject {
    pub object_id: u16,
    /// Placement of the object's top-left corner on the video canvas.
    pub x: u16,
    pub y: u16,
    /// Crop offset of the visible region inside the object bitmap.
    pub crop_x: u16,
    pub crop_y: u16,
    /// Size of the visible (cropped) region.
    pub width: u16,
    pub height: u16,
    /// Grayscale ink image (w * h): the alpha byte of the pixel's palette
    /// entry (0 = transparent background, 255 = fully opaque glyph). Color
    /// is intentionally dropped: OCR only needs glyph shape, and subtitle
    /// text is most often white, so luminance alone would erase it.
    /// Everything downstream (preprocess_for_ocr's inversion, the line-band
    /// scan in the OCR backend) assumes this is opacity, not luminance.
    pub ink: Vec<u8>,
    /// Straight RGBA pixels (w * h * 4), for debug output. Only built when
    /// requested (see `Renderer::render`).
    pub rgba: Option<Vec<u8>>,
}

pub struct RenderedSet {
    pub video_width: u16,
    pub video_height: u16,
    pub objects: Vec<RenderedObject>,
}

/// Stateful renderer: keeps the most recent palette definitions across
/// display sets (PGS often defines a palette once and reuses it later).
#[derive(Default)]
pub struct Renderer {
    palettes: HashMap<u8, PdsData>,
    video: Option<(u16, u16)>,
}

impl Renderer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn video_size(&self) -> Option<(u16, u16)> {
        self.video
    }

    /// Render one display set. `want_rgba` controls whether the (costly)
    /// RGBA debug image is built for each object.
    pub fn render(&mut self, set: &DisplaySet, want_rgba: bool) -> Option<RenderedSet> {
        let pcs = set
            .segments
            .iter()
            .find(|s| s.segment_type == SegmentType::PresentationComposition)
            .and_then(|s| PcsData::parse(&s.payload))?;

        self.video = Some((pcs.video_width, pcs.video_height));

        for s in &set.segments {
            if s.segment_type == SegmentType::PaletteDefinition {
                if let Some(pds) = PdsData::parse(&s.payload) {
                    self.palettes.insert(pds.id, pds);
                }
            }
        }

        let Some(palette) = self.palettes.get(&pcs.palette_id).or_else(|| {
            self.palettes
                .iter()
                .max_by_key(|(id, p)| (*id, p.version))
                .map(|(_, p)| p)
        }) else {
            return Some(RenderedSet {
                video_width: pcs.video_width,
                video_height: pcs.video_height,
                objects: Vec::new(),
            });
        };
        let lut = build_lut(palette);

        let mut objects: HashMap<u16, (u16, u16, Vec<u8>)> = HashMap::new();
        for s in &set.segments {
            if s.segment_type != SegmentType::ObjectDefinition {
                continue;
            }
            let Some(ods) = OdsData::parse(&s.payload) else {
                continue;
            };
            match ods.sequence {
                SequenceFlag::Complete | SequenceFlag::First => {
                    let (Some(w), Some(h)) = (ods.width, ods.height) else {
                        continue;
                    };
                    objects.insert(ods.id, (w, h, ods.rle_data.clone()));
                }
                SequenceFlag::Continuation | SequenceFlag::Last => {
                    if let Some(entry) = objects.get_mut(&ods.id) {
                        entry.2.extend_from_slice(&ods.rle_data);
                    }
                }
            }
        }

        let mut rendered = RenderedSet {
            video_width: pcs.video_width,
            video_height: pcs.video_height,
            objects: Vec::new(),
        };

        for co in &pcs.objects {
            let Some((w, h, rle)) = objects.get(&co.object_id) else {
                continue;
            };
            let Some(pixels) = decode_rle(rle, *w, *h) else {
                continue;
            };
            if pixels.len() < (w * h) as usize {
                continue;
            }

            let (cx, cy, cw, ch) = match &co.crop {
                Some(c) => {
                    let w = *w;
                    let h = *h;
                    let cw = (c.width as u32).min(w as u32) as u16;
                    let ch = (c.height as u32).min(h as u32) as u16;
                    let cx = (c.x as u32).min(w as u32 - cw as u32) as u16;
                    let cy = (c.y as u32).min(h as u32 - ch as u32) as u16;
                    (cx, cy, cw, ch)
                }
                None => (0, 0, *w, *h),
            };
            if cw == 0 || ch == 0 {
                continue;
            }

            let mut ink = Vec::with_capacity((cw * ch) as usize);
            let mut rgba = want_rgba.then(|| Vec::with_capacity((cw * ch) as usize * 4));
            let ow = *w as usize;
            for row in 0..ch {
                let src = (cy + row) as usize * ow + cx as usize;
                for col in 0..cw {
                    let packed = lut[pixels[src + col as usize] as usize];
                    ink.push(packed as u8);
                    if let Some(rgba) = rgba.as_mut() {
                        rgba.push((packed >> 8) as u8);
                        rgba.push((packed >> 16) as u8);
                        rgba.push((packed >> 24) as u8);
                        rgba.push(packed as u8);
                    }
                }
            }

            rendered.objects.push(RenderedObject {
                object_id: co.object_id,
                x: co.x,
                y: co.y,
                crop_x: cx,
                crop_y: cy,
                width: cw,
                height: ch,
                ink,
                rgba,
            });
        }

        Some(rendered)
    }
}

/// One entry of the per-pixel lookup table, packed as
/// `alpha | r << 8 | g << 16 | b << 24`. Undefined slots stay 0
/// (fully transparent, black).
///
/// The expensive YCbCr->RGB conversion is done once per palette entry
/// instead of once per pixel.
fn build_lut(palette: &PdsData) -> [u32; 256] {
    // A PGS palette can hold up to 256 entries (the object bitmap stores one
    // palette index per pixel, i.e. a full byte). Map every defined slot.
    let mut lut = [0u32; 256];
    for e in &palette.entries {
        // BT.601 limited range YCbCr -> RGB
        let y = (e.luminance as f32 - 16.0) * (255.0 / 219.0);
        let cr = e.cr as f32 - 128.0;
        let cb = e.cb as f32 - 128.0;
        let r = (y + 1.402 * cr).clamp(0.0, 255.0) as u8;
        let g = (y - 0.344136 * cb - 0.714136 * cr).clamp(0.0, 255.0) as u8;
        let b = (y + 1.772 * cb).clamp(0.0, 255.0) as u8;
        lut[e.id as usize] = e.alpha as u32
            | (r as u32) << 8
            | (g as u32) << 16
            | (b as u32) << 24;
    }
    lut
}

/// A tesseract-ready bitmap: dark text on white, cropped to the ink
/// bounding box, upscaled when small, padded.
pub struct PreparedImage {
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    /// Ink bounding box, in pixels, relative to the visible (cropped)
    /// object's top-left corner.
    pub ink_x: u16,
    pub ink_y: u16,
    pub ink_width: u16,
    pub ink_height: u16,
}

/// Turn an ink image into a tesseract-friendly bitmap.
pub fn preprocess_for_ocr(ink: &[u8], width: u16, height: u16) -> Option<PreparedImage> {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || ink.len() < w * h {
        return None;
    }

    // Bounding box of visible ink (threshold to ignore faint halos).
    const THRESHOLD: u8 = 16;
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for (y, row) in ink.chunks_exact(w).enumerate() {
        for (x, &v) in row.iter().enumerate() {
            if v > THRESHOLD {
                if x < min_x {
                    min_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if x > max_x {
                    max_x = x;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
    }
    if min_x > max_x || min_y > max_y {
        return None;
    }

    let bw = (max_x - min_x + 1) as u32;
    let bh = (max_y - min_y + 1) as u32;

    // Crop and invert (dark text on white) in a single pass.
    let mut cropped: Vec<u8> = Vec::with_capacity((bw * bh) as usize);
    for y in 0..bh as usize {
        let src = (min_y + y) * w + min_x;
        for x in 0..bw as usize {
            cropped.push(255u8.saturating_sub(ink[src + x]));
        }
    }
    let img = GrayImage::from_raw(bw, bh, cropped)?;

    // Upscale small bitmaps: Tesseract prefers ~48px+ tall text.
    // Triangle (bilinear) is a few times faster than Lanczos3 and makes no
    // practical difference for OCR of already-antialiased glyphs.
    let prepared = if (bh as f32) < 48.0 {
        let scale = (48.0 / bh as f32).min(3.0);
        let nw = ((bw as f32) * scale).round().max(1.0) as u32;
        let nh = ((bh as f32) * scale).round().max(1.0) as u32;
        image::imageops::resize(&img, nw, nh, image::imageops::FilterType::Triangle)
    } else {
        img
    };

    const PAD: u32 = 16;
    let (nw, nh) = (prepared.width(), prepared.height());
    let (ow, oh) = (nw + 2 * PAD, nh + 2 * PAD);
    let mut out = vec![255u8; (ow * oh) as usize];
    for (y, row) in prepared.as_raw().chunks_exact(nw as usize).enumerate() {
        let start = ((y + PAD as usize) * ow as usize) + PAD as usize;
        out[start..start + nw as usize].copy_from_slice(row);
    }
    Some(PreparedImage {
        data: out,
        width: ow,
        height: oh,
        ink_x: min_x as u16,
        ink_y: min_y as u16,
        ink_width: bw as u16,
        ink_height: bh as u16,
    })
}

pub fn save_debug_png(path: impl AsRef<std::path::Path>, rgba: &[u8], w: u16, h: u16) {
    let img = RgbaImage::from_raw(w as u32, h as u32, rgba.to_vec());
    let Some(img) = img else { return };
    let _ = image::DynamicImage::ImageRgba8(img).save(path);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_empty_ink() {
        assert!(preprocess_for_ocr(&[0u8; 100], 10, 10).is_none());
    }

    #[test]
    fn preprocess_finds_bbox_and_pads() {
        let mut ink = vec![0u8; 10 * 10];
        ink[12] = 200;
        ink[13] = 255;
        ink[23] = 255;
        ink[24] = 255;
        let p = preprocess_for_ocr(&ink, 10, 10).unwrap();
        let (data, w, h) = (&p.data, p.width, p.height);
        assert_eq!(data.len(), (w * h) as usize);
        // 3x2 ink box at (2,1), upscaled 3x (cap) + 2*16 padding.
        assert_eq!((p.ink_x, p.ink_y, p.ink_width, p.ink_height), (2, 1, 3, 2));
        assert_eq!(w, 3 * 3 + 32);
        assert_eq!(h, 2 * 3 + 32);
        // Center pixel should be dark ink (255 ink -> 0 gray).
        let center = data[(h / 2) as usize * w as usize + (w / 2) as usize];
        assert!(center < 100, "center pixel should be dark, got {center}");
        // Corners of canvas are white padding.
        assert_eq!(data[0], 255);
    }

    #[test]
    fn preprocess_large_image_not_upscaled() {
        let mut ink = vec![0u8; 100 * 60];
        ink.fill(255);
        let p = preprocess_for_ocr(&ink, 100, 60).unwrap();
        assert_eq!((p.ink_x, p.ink_y, p.ink_width, p.ink_height), (0, 0, 100, 60));
        assert_eq!(p.width, 100 + 32);
        assert_eq!(p.height, 60 + 32);
        assert_eq!(p.data.len(), (p.width * p.height) as usize);
    }
}
