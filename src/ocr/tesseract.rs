use std::path::PathBuf;

use anyhow::{Context, Result};
use tesseract_rs::{TessPageSegMode, TesseractAPI};

pub struct TesseractBackend {
    api: TesseractAPI,
}

impl TesseractBackend {
    pub fn new(language: &str, tessdata: Option<&str>) -> Result<Self> {
        let datapath = resolve_tessdata_dir(tessdata, language);
        let api = TesseractAPI::new();
        api.init(datapath.as_path(), language).with_context(|| {
            format!(
                "tesseract init failed for language '{language}' in {}. \
                     Install the traineddata file or pick another --lang.",
                datapath.display()
            )
        })?;
        // Subtitle-sized text, no OSD.
        if api.set_variable("user_defined_dpi", "300").is_err() {
            // non-fatal
        }
        Ok(Self { api })
    }

    pub fn try_clone(&self) -> Result<Self> {
        Ok(Self {
            api: self
                .api
                .try_clone()
                .context("failed to clone tesseract handle")?,
        })
    }

    /// Recognize a grayscale (bpp=1) image. Returns (text, mean confidence
    /// 0-100). The page-segmentation mode is chosen from the bitmap's line
    /// structure: multi-line objects use block mode (single-line mode would
    /// truncate them), single-line objects try line mode first.
    pub fn recognize(&mut self, data: &[u8], width: u32, height: u32) -> (String, f32) {
        let psms: &[TessPageSegMode] = if count_line_bands(data, width) >= 2 {
            &[TessPageSegMode::PSM_SINGLE_BLOCK]
        } else {
            &[
                TessPageSegMode::PSM_SINGLE_LINE,
                TessPageSegMode::PSM_SINGLE_BLOCK,
            ]
        };
        let mut best: (String, f32) = (String::new(), f32::MIN);
        for &psm in psms {
            if self.api.set_page_seg_mode(psm).is_err() {
                break;
            }
            if self
                .api
                .set_image(data, width as i32, height as i32, 1, width as i32)
                .is_err()
            {
                break;
            }
            if self.api.recognize().is_err() {
                continue;
            }
            let conf = self.api.mean_text_conf().unwrap_or(0) as f32;
            let text = self.api.get_utf8_text().unwrap_or_default();
            let text = normalize(&text);
            if text.is_empty() {
                continue;
            }
            if conf >= best.1 {
                best = (text, conf);
            }
            if conf >= 60.0 {
                break;
            }
        }
        let _ = self.api.clear();
        best
    }
}

fn resolve_tessdata_dir(override_dir: Option<&str>, language: &str) -> PathBuf {
    if let Some(dir) = override_dir {
        return PathBuf::from(dir);
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Ok(dir) = std::env::var("TESSDATA_PREFIX") {
        candidates.push(PathBuf::from(dir));
    }
    if let Ok(home) = std::env::var("HOME") {
        candidates.push(PathBuf::from(home).join(".tesseract-rs").join("tessdata"));
    }
    candidates.push(PathBuf::from("/usr/share/tesseract/tessdata"));
    // Prefer the first directory that actually has the requested language,
    // so e.g. --lang fra works when the system tessdata has it but the
    // home one only has eng.
    for c in &candidates {
        if c.join(format!("{language}.traineddata")).exists() {
            return c.clone();
        }
    }
    // No candidate has the language; use the first existing directory so
    // the init error names a sensible location.
    candidates
        .into_iter()
        .find(|c| c.exists())
        .unwrap_or_else(|| PathBuf::from("tessdata"))
}

/// Count text line bands in a prepared bitmap (dark text on white):
/// maximal runs of rows containing dark pixels, split by gaps of at least
/// two fully white rows (tight leading stays one band).
fn count_line_bands(data: &[u8], width: u32) -> usize {
    let w = width as usize;
    if w == 0 {
        return 0;
    }
    const INK: u8 = 240;
    let mut bands = 0usize;
    let mut gap = 0usize;
    let mut seen_ink = false;
    for row in data.chunks_exact(w) {
        if row.iter().any(|&p| p < INK) {
            if seen_ink && gap >= 2 {
                bands += 1;
            }
            seen_ink = true;
            gap = 0;
        } else if seen_ink {
            gap += 1;
        }
    }
    if seen_ink {
        bands += 1;
    }
    bands
}

/// Clean up OCR text: collapse inner whitespace per line, keep line breaks,
/// drop empty lines.
fn normalize(s: &str) -> String {
    s.lines()
        .map(|l| l.split_whitespace().collect::<Vec<_>>().join(" "))
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_collapses_whitespace_per_line() {
        assert_eq!(normalize("  Hello,\n  world!  \n"), "Hello,\nworld!");
        assert_eq!(normalize("a  b\n\nc   d\n"), "a b\nc d");
        assert_eq!(normalize("   "), "");
    }

    #[test]
    fn line_bands_counts_separated_lines() {
        // width 4: rows of ink/white, 2-row gap splits, 1-row gap doesn't
        let one_line = vec![
            0u8, 0, 0, 0, // ink
            0, 0, 0, 0, // ink
            255, 255, 255, 255, // white
            0, 0, 0, 0, // ink
        ];
        assert_eq!(count_line_bands(&one_line, 4), 1);

        let two_lines = vec![
            0u8, 0, 0, 0, // ink
            0, 0, 0, 0, // ink
            255, 255, 255, 255, // white
            255, 255, 255, 255, // white
            0, 0, 0, 0, // ink
            0, 0, 0, 0, // ink
        ];
        assert_eq!(count_line_bands(&two_lines, 4), 2);

        assert_eq!(count_line_bands(&[255u8, 255], 2), 0);
        assert_eq!(count_line_bands(&[], 0), 0);
        assert_eq!(count_line_bands(&[0u8; 4], 4), 1);
    }

    #[test]
    fn resolve_tessdata_respects_override() {
        let p = resolve_tessdata_dir(Some("/tmp/somewhere"), "eng");
        assert_eq!(p, PathBuf::from("/tmp/somewhere"));
    }

    #[test]
    fn resolve_tessdata_falls_back_sensibly() {
        let p = resolve_tessdata_dir(None, "eng");
        assert!(
            p.to_str().unwrap().contains("tessdata") || p.to_str().unwrap().contains("tesseract"),
            "unexpected tessdata dir: {p:?}"
        );
    }

    #[test]
    fn resolve_tessdata_prefers_directory_containing_language() {
        // Serialize env-mutating tests; the dir name contains "tessdata" so
        // the fallback test's assertion stays valid even if it observes it.
        static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _g = LOCK.lock().unwrap_or_else(|p| p.into_inner());
        let dir =
            std::env::temp_dir().join(format!("rustitles-tessdata-test-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        std::fs::write(dir.join("fra.traineddata"), []).unwrap();
        std::env::set_var("TESSDATA_PREFIX", &dir);
        let p = resolve_tessdata_dir(None, "fra");
        std::env::remove_var("TESSDATA_PREFIX");
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(p, dir);
    }
}
