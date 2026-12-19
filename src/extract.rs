use std::collections::VecDeque;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;

use anyhow::{bail, Context, Result};
use libpgs::pgs::DisplaySet;
use libpgs::{Extractor, PgsTrackInfo};

use crate::dvdsub::DvdSubPicture;
use crate::mkvpull::{MkvPuller, BATCH_SIZE};

/// Bitmap subtitle format of a track.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubtitleFormat {
    /// Blu-ray Presentation Graphics (`S_HDMV/PGS`).
    Pgs,
    /// DVD-Video subpictures (`S_VOBSUB`, as written by MakeMKV).
    VobSub,
}

impl SubtitleFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            SubtitleFormat::Pgs => "PGS",
            SubtitleFormat::VobSub => "VobSub",
        }
    }
}

/// One subtitle frame from a stream: a PGS display set or a decoded DVD
/// subpicture. Both end up as a single [`crate::render::RenderedSet`] in
/// the pipeline.
pub enum SubtitleFrame {
    /// Blu-ray PGS display set (possibly multi-object).
    Pgs(DisplaySet),
    /// DVD-Video subpicture (one rectangular region).
    Dvd(DvdSubPicture),
}

#[derive(Debug, Clone)]
pub struct TrackInfo {
    pub track_id: u32,
    pub format: SubtitleFormat,
    pub language: Option<String>,
    pub name: Option<String>,
    pub flag_default: bool,
    pub flag_forced: bool,
    pub display_set_count: Option<u64>,
}

impl From<&PgsTrackInfo> for TrackInfo {
    fn from(t: &PgsTrackInfo) -> Self {
        Self {
            track_id: t.track_id,
            format: SubtitleFormat::Pgs,
            language: t.language.clone(),
            name: t.name.clone(),
            flag_default: t.flag_default.unwrap_or(false),
            flag_forced: t.flag_forced.unwrap_or(false),
            display_set_count: t.display_set_count,
        }
    }
}

pub fn select_track(tracks: &[TrackInfo]) -> Result<TrackInfo> {
    if tracks.is_empty() {
        bail!("no subtitle tracks found in the file");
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
        "multiple subtitle tracks found [{}]; pick one with --track",
        list.join(", ")
    );
}

/// One-way message from a reader thread to the consuming pipeline.
pub enum BatchMsg {
    /// A batch of subtitle frames in presentation order. `bytes_read` is the
    /// cumulative absolute number of bytes read from the file so far by
    /// this reader (metadata + data). `physical_bytes` is the cumulative
    /// bytes actually pulled from the file (includes buffer overfetch),
    /// and `read_wall_secs` the cumulative wall time spent reading.
    Batch {
        frames: Vec<SubtitleFrame>,
        bytes_read: u64,
        physical_bytes: u64,
        read_calls: u64,
        read_wall_secs: f64,
        errors: Vec<String>,
    },
    /// Unrecoverable reader failure; no further batches will arrive.
    Fatal(String),
}

/// I/O counters maintained by [`ChannelStream`] as batches arrive.
#[derive(Default)]
pub struct StreamStats {
    pub file_size: u64,
    pub bytes_read: u64,
    /// Bytes actually pulled from the file (>= bytes_read: buffer overfetch).
    pub physical_bytes: u64,
    /// Read syscalls issued (metadata + data).
    pub read_calls: u64,
    /// Wall time the reader threads spent in file I/O batches.
    pub read_wall_secs: f64,
    /// Subtitle frames delivered (Ok items).
    pub frames: usize,
    /// Read/decode failures encountered and skipped.
    pub errors: Vec<String>,
}

/// Iterator over subtitle frames produced by a background reader thread.
///
/// Batches arrive one or two ahead of consumption, so NFS reads of the next
/// batch overlap with OCR of the current one. Dropping the stream signals
/// the producer to stop reading.
pub struct ChannelStream {
    rx: Option<mpsc::Receiver<BatchMsg>>,
    pending: VecDeque<Result<SubtitleFrame, String>>,
    stats: StreamStats,
    total_upper: usize,
    served: usize,
    fatal: Option<String>,
}

impl ChannelStream {
    pub fn new(rx: mpsc::Receiver<BatchMsg>, file_size: u64, total_upper: usize) -> Self {
        Self {
            rx: Some(rx),
            pending: VecDeque::new(),
            stats: StreamStats {
                file_size,
                ..Default::default()
            },
            total_upper,
            served: 0,
            fatal: None,
        }
    }

    pub fn fatal(file_size: u64, msg: String) -> Self {
        Self {
            rx: None,
            pending: VecDeque::new(),
            stats: StreamStats {
                file_size,
                ..Default::default()
            },
            total_upper: 0,
            served: 0,
            fatal: Some(msg),
        }
    }

    pub fn stats(&self) -> &StreamStats {
        &self.stats
    }
}

impl Iterator for ChannelStream {
    type Item = Result<SubtitleFrame, String>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(item) = self.pending.pop_front() {
                self.served += 1;
                if item.is_ok() {
                    self.stats.frames += 1;
                }
                return Some(item);
            }
            let Some(rx) = &self.rx else {
                // No channel left: deliver a fatal error recorded when the
                // producer reported one before reporting end of stream.
                // Buffered frames are served first (popped above), so the
                // error never swallows data — and data never swallows the
                // error.
                return self.fatal.take().map(Err);
            };
            match rx.recv() {
                Ok(BatchMsg::Batch {
                    frames,
                    bytes_read,
                    physical_bytes,
                    read_calls,
                    read_wall_secs,
                    errors,
                }) => {
                    self.stats.bytes_read = bytes_read.max(self.stats.bytes_read);
                    self.stats.physical_bytes = physical_bytes.max(self.stats.physical_bytes);
                    self.stats.read_calls = read_calls.max(self.stats.read_calls);
                    self.stats.read_wall_secs = read_wall_secs.max(self.stats.read_wall_secs);
                    self.stats.errors.extend(errors.iter().cloned());
                    self.pending.extend(frames.into_iter().map(Ok));
                    // Surface read failures as Err items too, so consumers
                    // count them as skipped sets (position is approximate).
                    self.pending.extend(errors.into_iter().map(Err));
                }
                Ok(BatchMsg::Fatal(msg)) => {
                    self.rx = None;
                    self.fatal = Some(msg);
                }
                Err(_) => {
                    // Channel closed: the producer finished (or died).
                    self.rx = None;
                    return None;
                }
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.total_upper == 0 {
            (0, None)
        } else {
            (
                self.total_upper.saturating_sub(self.served),
                Some(self.total_upper),
            )
        }
    }
}

/// An opened subtitle source: either an MKV with a parsed cue table (fast
/// parallel random reads) or a generic container (sequential extraction via
/// libpgs).
pub struct Source {
    path: PathBuf,
    tracks: Vec<TrackInfo>,
    file_size: u64,
    mkv: Option<MkvPuller>,
}

impl Source {
    /// Open the file, detect the format, and parse track metadata.
    ///
    /// Matroska files get their cue table parsed once up front; if that
    /// fails (or the file is not Matroska) extraction falls back to libpgs'
    /// sequential extractor.
    pub fn open(path: &Path) -> Result<Self> {
        let mut file =
            File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let mut magic = [0u8; 4];
        let is_ebml = file.read_exact(&mut magic).is_ok() && magic == [0x1A, 0x45, 0xDF, 0xA3];

        if is_ebml {
            if let Ok(puller) = MkvPuller::open(path) {
                return Ok(Self {
                    path: path.to_path_buf(),
                    tracks: puller.tracks().to_vec(),
                    file_size: puller.file_size(),
                    mkv: Some(puller),
                });
            }
            // Matroska without usable cue metadata — fall back below.
        }

        let ex =
            Extractor::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let tracks = ex.tracks().iter().map(TrackInfo::from).collect();
        Ok(Self {
            path: path.to_path_buf(),
            tracks,
            file_size: ex.stats().file_size,
            mkv: None,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn tracks(&self) -> &[TrackInfo] {
        &self.tracks
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    /// Upper bound on the number of display sets `track_id` will yield,
    /// when known (cue count for MKV). `None` when the count is unknown:
    /// sequential sources, or MKV tracks the cue table does not cover at
    /// all (see [`Source::pull`]).
    pub fn estimate_sets(
        &self,
        track_id: u32,
        start_ms: Option<f64>,
        end_ms: Option<f64>,
    ) -> Option<usize> {
        // The MKV cue count is authoritative: a 0 in range means the track
        // is truly empty there, so the caller can skip it instead of
        // falling back to a full sequential scan of the file. Exception:
        // muxers that do not index a track at all (MakeMKV leaves VobSub
        // tracks unindexed on DVD rips) leave the count at zero although
        // frames are present in the clusters — for those the sequential
        // fallback may still find something, so the count is unknown
        // rather than zero.
        let puller = self.mkv.as_ref()?;
        let n = puller.cue_count(track_id, start_ms, end_ms);
        if n == 0 && puller.cue_count_total(track_id) == 0 {
            None
        } else {
            Some(n)
        }
    }

    fn is_vobsub(&self, track_id: u32) -> bool {
        self.tracks
            .iter()
            .any(|t| t.track_id == track_id && t.format == SubtitleFormat::VobSub)
    }

    /// Stream `track_id`'s subtitle frames in presentation order, read by a
    /// background thread with up to `read_workers` parallel file handles.
    ///
    /// Tracks the cue table does not cover at all (some muxers index only
    /// the video track) fall back to a sequential scan: libpgs' extractor
    /// for PGS, our own cluster walk for VobSub.
    pub fn pull(
        &self,
        track_id: u32,
        start_ms: Option<f64>,
        end_ms: Option<f64>,
        read_workers: usize,
    ) -> ChannelStream {
        match &self.mkv {
            Some(p) if p.cue_count(track_id, start_ms, end_ms) > 0 => {
                p.pull(track_id, start_ms, end_ms, read_workers)
            }
            _ => {
                if self.is_vobsub(track_id) {
                    // No cue point references this track: either the muxer
                    // only indexes video (MakeMKV) or the file has no cue
                    // table at all. Walk the clusters sequentially instead
                    // of giving up — the frames are still in there.
                    return match &self.mkv {
                        Some(p) => p.pull_sequential_vobsub(track_id, start_ms, end_ms),
                        None => ChannelStream::fatal(
                            self.file_size,
                            format!("VobSub track {track_id}: only MKV containers are supported"),
                        ),
                    };
                }
                // Sequential source, or this PGS track has no cues: one
                // background thread driving libpgs' extractor, still one
                // batch ahead of OCR.
                legacy_stream(self.path.clone(), track_id, start_ms, end_ms)
            }
        }
    }
}

pub fn list_tracks(path: &Path) -> Result<Vec<TrackInfo>> {
    Ok(Source::open(path)?.tracks().to_vec())
}

/// Background producer for non-cue sources (M2TS/SUP, or MKV without cues).
fn legacy_stream(
    path: PathBuf,
    track_id: u32,
    start_ms: Option<f64>,
    end_ms: Option<f64>,
) -> ChannelStream {
    let ex = match Extractor::open(&path) {
        Ok(ex) => ex,
        Err(e) => {
            return ChannelStream::fatal(0, format!("failed to open {}: {e}", path.display()))
        }
    };
    let file_size = ex.stats().file_size;
    let (tx, rx) = mpsc::sync_channel(2);

    let spawned = thread::Builder::new()
        .name(format!("rustitles-read-t{track_id}"))
        .spawn(move || {
            let mut ex = ex
                .with_history(false)
                .with_track_filter(&[track_id])
                .with_time_range(start_ms, end_ms);
            let mut pending: Vec<SubtitleFrame> = Vec::new();
            let mut errors: Vec<String> = Vec::new();

            while let Some(item) = ex.next() {
                match item {
                    Ok(tds) => pending.push(SubtitleFrame::Pgs(tds.display_set)),
                    Err(e) => errors.push(e.to_string()),
                }
                if (pending.len() >= BATCH_SIZE || errors.len() >= 8)
                    && !flush_batch(&tx, &ex, &mut pending, &mut errors)
                {
                    return;
                }
            }
            let _ = flush_batch(&tx, &ex, &mut pending, &mut errors);
        });

    match spawned {
        Ok(_) => ChannelStream::new(rx, file_size, 0),
        Err(e) => ChannelStream::fatal(file_size, format!("failed to spawn reader thread: {e}")),
    }
}

fn flush_batch(
    tx: &mpsc::SyncSender<BatchMsg>,
    ex: &Extractor,
    pending: &mut Vec<SubtitleFrame>,
    errors: &mut Vec<String>,
) -> bool {
    if pending.is_empty() && errors.is_empty() {
        return true;
    }
    tx.send(BatchMsg::Batch {
        frames: std::mem::take(pending),
        bytes_read: ex.stats().bytes_read,
        physical_bytes: ex.stats().bytes_read,
        read_calls: 0,
        read_wall_secs: 0.0,
        errors: std::mem::take(errors),
    })
    .is_ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(pts_ms: f64) -> SubtitleFrame {
        SubtitleFrame::Dvd(DvdSubPicture {
            pts_ms,
            video_width: 720,
            video_height: 480,
            x: 0,
            y: 0,
            width: 4,
            height: 4,
            ink: vec![0; 16],
            is_menu: false,
        })
    }

    fn batch(frames: Vec<SubtitleFrame>) -> BatchMsg {
        BatchMsg::Batch {
            frames,
            bytes_read: 0,
            physical_bytes: 0,
            read_calls: 0,
            read_wall_secs: 0.0,
            errors: Vec::new(),
        }
    }

    #[test]
    fn fatal_without_pending_surfaces_as_error() {
        // A fatal error arriving while the buffer is empty must surface as
        // an Err item, not be swallowed as a clean end of stream.
        let (tx, rx) = mpsc::channel();
        tx.send(BatchMsg::Fatal("boom".to_string())).unwrap();
        drop(tx);
        let items: Vec<_> = ChannelStream::new(rx, 0, 0).collect();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].as_ref().err(), Some(&"boom".to_string()));
    }

    #[test]
    fn buffered_frames_are_served_before_fatal() {
        let (tx, rx) = mpsc::channel();
        tx.send(batch(vec![frame(0.0), frame(100.0)])).unwrap();
        tx.send(BatchMsg::Fatal("boom".to_string())).unwrap();
        drop(tx);
        let items: Vec<_> = ChannelStream::new(rx, 0, 0).collect();
        assert_eq!(items.len(), 3, "two buffered frames, then the error");
        assert!(items[0].is_ok() && items[1].is_ok());
        assert_eq!(items[2].as_ref().err(), Some(&"boom".to_string()));
    }

    #[test]
    fn fatal_constructor_path_still_errors() {
        let stream = ChannelStream::fatal(0, "early".to_string());
        let items: Vec<_> = stream.collect();
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].as_ref().err(), Some(&"early".to_string()));
    }

    #[test]
    fn clean_eof_yields_no_error_item() {
        let (tx, rx) = mpsc::channel();
        tx.send(batch(vec![frame(0.0)])).unwrap();
        drop(tx);
        let items: Vec<_> = ChannelStream::new(rx, 0, 0).collect();
        assert_eq!(items.len(), 1);
        assert!(items[0].is_ok());
    }
}
