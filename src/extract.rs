use std::path::Path;

use anyhow::{bail, Context, Result};
use libpgs::pgs::DisplaySet;
use libpgs::{Extractor, PgsTrackInfo, TrackDisplaySet};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct TrackInfo {
    pub track_id: u32,
    pub language: Option<String>,
    pub name: Option<String>,
    pub flag_default: bool,
    pub flag_forced: bool,
    pub display_set_count: Option<u64>,
    pub container: String,
}

impl From<&PgsTrackInfo> for TrackInfo {
    fn from(t: &PgsTrackInfo) -> Self {
        Self {
            track_id: t.track_id,
            language: t.language.clone(),
            name: t.name.clone(),
            flag_default: t.flag_default.unwrap_or(false),
            flag_forced: t.flag_forced.unwrap_or(false),
            display_set_count: t.display_set_count,
            container: format!("{:?}", t.container),
        }
    }
}

pub fn list_tracks(path: &Path) -> Result<Vec<TrackInfo>> {
    let ex = Extractor::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    Ok(ex.tracks().iter().map(TrackInfo::from).collect())
}

pub fn select_track(tracks: &[TrackInfo]) -> Result<TrackInfo> {
    if tracks.is_empty() {
        bail!("no PGS subtitle tracks found in the file");
    }
    if tracks.len() == 1 {
        return Ok(tracks[0].clone());
    }
    if let Some(d) = tracks.iter().find(|t| t.flag_default) {
        return Ok(d.clone());
    }
    let list: Vec<String> = tracks
        .iter()
        .map(|t| format!("{} ({:?})", t.track_id, t.language))
        .collect();
    bail!(
        "multiple PGS tracks found [{}]; pick one with --track",
        list.join(", ")
    );
}

pub struct Extraction {
    pub sets: Vec<(u32, DisplaySet)>,
    pub language: Option<String>,
    pub file_size: u64,
    pub bytes_read: u64,
    /// Read failures encountered and skipped (one entry per corrupt set).
    pub errors: Vec<String>,
}

pub fn extract_display_sets(
    path: &Path,
    track_ids: &[u32],
    start_ms: Option<f64>,
    end_ms: Option<f64>,
) -> Result<Extraction> {
    let mut ex = Extractor::open(path)
        .with_context(|| format!("failed to open {}", path.display()))?
        .with_track_filter(track_ids)
        .with_time_range(start_ms, end_ms);

    let mut sets: Vec<(u32, DisplaySet)> = Vec::new();
    let mut language: Option<String> = None;
    let mut errors: Vec<String> = Vec::new();
    for item in &mut ex {
        let tds: TrackDisplaySet = match item {
            Ok(tds) => tds,
            Err(e) => {
                // Skip corrupt sets instead of aborting the whole run.
                errors.push(e.to_string());
                continue;
            }
        };
        if language.is_none() {
            language = tds.language.clone();
        }
        sets.push((tds.track_id, tds.display_set));
    }
    let stats = ex.stats().clone();
    Ok(Extraction {
        sets,
        language,
        file_size: stats.file_size,
        bytes_read: stats.bytes_read,
        errors,
    })
}
