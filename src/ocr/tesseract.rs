use std::path::PathBuf;

use anyhow::{Context, Result};
use tesseract_rs::{TessPageSegMode, TesseractAPI};

pub struct TesseractBackend {
    api: TesseractAPI,
}

impl TesseractBackend {
    pub fn new(language: &str, tessdata: Option<&str>) -> Result<Self> {
        let datapath = resolve_tessdata_dir(tessdata);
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

    /// Recognize a grayscale (bpp=1) image. Returns (text, mean confidence 0-100).
    /// Tries single-line PSM first, falls back to single-block.
    pub fn recognize(&mut self, data: &[u8], width: u32, height: u32) -> (String, f32) {
        let mut best: (String, f32) = (String::new(), f32::MIN);
        for psm in [
            TessPageSegMode::PSM_SINGLE_LINE,
            TessPageSegMode::PSM_SINGLE_BLOCK,
        ] {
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

fn resolve_tessdata_dir(override_dir: Option<&str>) -> PathBuf {
    if let Some(dir) = override_dir {
        return PathBuf::from(dir);
    }
    if let Ok(dir) = std::env::var("TESSDATA_PREFIX") {
        return PathBuf::from(dir);
    }
    let home = std::env::var("HOME").ok().map(PathBuf::from);
    if let Some(home) = &home {
        let candidate = home.join(".tesseract-rs").join("tessdata");
        if candidate.join("eng.traineddata").exists() || candidate.exists() {
            return candidate;
        }
    }
    let system = PathBuf::from("/usr/share/tesseract/tessdata");
    if system.exists() {
        return system;
    }
    home.map(|h| h.join(".tesseract-rs").join("tessdata"))
        .unwrap_or_else(|| PathBuf::from("tessdata"))
}

/// Collapse whitespace so each object yields a single clean line.
fn normalize(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalize_collapses_whitespace() {
        assert_eq!(normalize("  Hello,\n  world!  \n"), "Hello, world!");
        assert_eq!(normalize("   "), "");
    }

    #[test]
    fn resolve_tessdata_respects_override() {
        let p = resolve_tessdata_dir(Some("/tmp/somewhere"));
        assert_eq!(p, PathBuf::from("/tmp/somewhere"));
    }

    #[test]
    fn resolve_tessdata_falls_back_sensibly() {
        let p = resolve_tessdata_dir(None);
        assert!(
            p.to_str().unwrap().contains("tessdata") || p.to_str().unwrap().contains("tesseract"),
            "unexpected tessdata dir: {p:?}"
        );
    }
}
