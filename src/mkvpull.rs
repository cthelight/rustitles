//! NFS-optimized MKV extraction.
//!
//! The cue table (Cues element) is parsed once at open time and kept in
//! memory. Extraction then reads only the small subtitle blocks referenced by
//! the cues — never the whole file — and fans the reads of each time batch
//! out across several file handles so that NFS random-read latency overlaps
//! with the OCR of the previous batch.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::Instant;

use anyhow::{Context, Result};
use flate2::read::ZlibDecoder;
use libpgs::ebml::{ids, read_element_id, read_element_size};
use libpgs::error::PgsError;
use libpgs::io::SeekBufReader;
use libpgs::mkv::cluster::{self, PgsBlock};
use libpgs::mkv::cues::{self, PgsCuePoint};
use libpgs::mkv::header;
use libpgs::mkv::tracks::{ContentCompAlgo, TRACK_TYPE_SUBTITLE};
use libpgs::pgs::segment::PGS_MAGIC;
use libpgs::pgs::{DisplaySetAssembler, PgsSegment};

use crate::dvdsub::{codec_private_video_size, DvdSubDecoder};
use crate::extract::{BatchMsg, ChannelStream, SubtitleFormat, SubtitleFrame, TrackInfo};

/// CodecID for VobSub (DVD-Video subpicture) tracks in MKV. This is the ID
/// MakeMKV writes when ripping DVD subtitle tracks; the Matroska codec
/// registry also knows `S_DVBSUB` for DVB teletext-style subtitles, which
/// is a different (unsupported) format.
const VOBSUB_CODEC_ID: &str = "S_VOBSUB";

/// CodecID for Blu-ray PGS tracks (same value libpgs uses).
const PGS_CODEC_ID: &str = "S_HDMV/PGS";

/// EBML element ID of TrackEntry/CodecPrivate (not exposed by libpgs).
/// For VobSub tracks MakeMKV copies the .idx header (`size: WxH`,
/// `palette: ...`) in here.
const CODEC_PRIVATE: u64 = 0x63A0;

/// TrackType value of audio tracks (libpgs only exports the subtitle one).
const TRACK_TYPE_AUDIO: u64 = 0x2;

/// EBML element ID of TrackEntry/Audio (not exposed by libpgs).
const AUDIO_ELEMENT: u64 = 0xE1;
/// EBML element ID of Audio/SamplingFrequency (IEEE-754 double, 8 bytes).
const SAMPLING_FREQUENCY: u64 = 0xB5;
/// EBML element ID of Audio/Channels.
const CHANNELS: u64 = 0x9F;

/// An audio track from the Tracks element.
#[derive(Debug, Clone)]
pub struct MkvAudioTrack {
    pub track_number: u64,
    /// CodecID string, e.g. `A_AAC`, `A_AC3`, `A_DTS`.
    pub codec_id: Option<String>,
    pub language: Option<String>,
    pub name: Option<String>,
    pub sample_rate: Option<u32>,
    pub channels: Option<u16>,
    pub flag_default: Option<bool>,
    pub flag_forced: Option<bool>,
}

/// A subtitle track from the Tracks element (PGS or VobSub).
struct MkvSubtitleTrack {
    track_number: u64,
    format: SubtitleFormat,
    language: Option<String>,
    name: Option<String>,
    flag_default: Option<bool>,
    flag_forced: Option<bool>,
    compression: Option<ContentCompAlgo>,
    /// Canvas size from CodecPrivate (VobSub only).
    video_size: Option<(u16, u16)>,
}

/// Parse the Tracks element and return all PGS and VobSub subtitle tracks.
///
/// libpgs' own parser is PGS-only, so this walks the same elements but
/// also accepts `S_VOBSUB` and captures its CodecPrivate.
fn parse_subtitle_tracks<R: Read + Seek>(
    reader: &mut SeekBufReader<R>,
    tracks_position: u64,
) -> Result<Vec<MkvSubtitleTrack>, PgsError> {
    reader.seek_to(tracks_position)?;

    let id = read_element_id(reader)?;
    if id.value != ids::TRACKS {
        return Err(PgsError::InvalidMkv("expected Tracks element".into()));
    }
    let size = read_element_size(reader)?;
    let end = reader.position() + size.value;

    let mut tracks = Vec::new();
    while reader.position() < end {
        let child_id = read_element_id(reader)?;
        let child_size = read_element_size(reader)?;
        if child_id.value == ids::TRACK_ENTRY {
            if let Some(track) =
                parse_subtitle_track_entry(reader, reader.position(), child_size.value)?
            {
                tracks.push(track);
            }
        } else {
            reader.skip(child_size.value)?;
        }
    }
    Ok(tracks)
}

fn parse_subtitle_track_entry<R: Read + Seek>(
    reader: &mut SeekBufReader<R>,
    data_start: u64,
    data_size: u64,
) -> Result<Option<MkvSubtitleTrack>, PgsError> {
    let end = data_start + data_size;

    let mut track_number: Option<u64> = None;
    let mut track_type: Option<u64> = None;
    let mut codec_id: Option<String> = None;
    let mut language: Option<String> = None;
    let mut name: Option<String> = None;
    let mut flag_default: Option<bool> = None;
    let mut flag_forced: Option<bool> = None;
    let mut compression: Option<ContentCompAlgo> = None;
    let mut codec_private: Option<Vec<u8>> = None;

    while reader.position() < end {
        let child_id = read_element_id(reader)?;
        let child_size = read_element_size(reader)?;
        match child_id.value {
            ids::TRACK_NUMBER => {
                track_number = Some(reader.read_uint_be(child_size.value as usize)?);
            }
            ids::TRACK_TYPE => {
                track_type = Some(reader.read_uint_be(child_size.value as usize)?);
            }
            ids::CODEC_ID => {
                codec_id = Some(reader.read_string(child_size.value as usize)?);
            }
            ids::TRACK_NAME => {
                name = Some(reader.read_string(child_size.value as usize)?);
            }
            ids::FLAG_DEFAULT => {
                flag_default = Some(reader.read_uint_be(child_size.value as usize)? == 1);
            }
            ids::FLAG_FORCED => {
                flag_forced = Some(reader.read_uint_be(child_size.value as usize)? == 1);
            }
            ids::LANGUAGE | ids::LANGUAGE_BCP47 => {
                // BCP-47 (0x22B59D) wins over the legacy Language field,
                // matching libpgs' behavior.
                language = Some(reader.read_string(child_size.value as usize)?);
            }
            ids::CONTENT_ENCODINGS => {
                compression = parse_content_encodings(reader, reader.position(), child_size.value)?;
            }
            CODEC_PRIVATE => {
                codec_private = Some(reader.read_bytes(child_size.value as usize)?);
            }
            _ => {
                reader.skip(child_size.value)?;
            }
        }
    }

    let format = if track_type != Some(TRACK_TYPE_SUBTITLE) {
        None
    } else {
        match codec_id.as_deref() {
            Some(PGS_CODEC_ID) => Some(SubtitleFormat::Pgs),
            Some(VOBSUB_CODEC_ID) => Some(SubtitleFormat::VobSub),
            _ => None,
        }
    };
    let Some(format) = format else {
        return Ok(None);
    };
    let track_number = track_number
        .ok_or_else(|| PgsError::InvalidMkv("subtitle track missing TrackNumber".into()))?;

    // Minimal BCP-47 handling: keep the primary subtag, lowercased
    // ("en-US" -> "en"). libpgs' full normalizer is crate-private; the CLI
    // maps both 2- and 3-letter codes to Tesseract languages anyway.
    let language = language
        .filter(|l| l != "und")
        .map(|l| {
            l.to_ascii_lowercase()
                .split('-')
                .next()
                .unwrap_or("")
                .to_string()
        })
        .filter(|l| !l.is_empty());

    let video_size = match format {
        SubtitleFormat::VobSub => codec_private
            .as_deref()
            .map(codec_private_video_size)
            .filter(|&(w, h)| w > 0 && h > 0),
        SubtitleFormat::Pgs => None,
    };

    Ok(Some(MkvSubtitleTrack {
        track_number,
        format,
        language,
        name,
        flag_default,
        flag_forced,
        compression,
        video_size,
    }))
}

/// Parse the Tracks element and return all audio tracks.
fn parse_audio_tracks<R: Read + Seek>(
    reader: &mut SeekBufReader<R>,
    tracks_position: u64,
) -> Result<Vec<MkvAudioTrack>, PgsError> {
    reader.seek_to(tracks_position)?;

    let id = read_element_id(reader)?;
    if id.value != ids::TRACKS {
        return Err(PgsError::InvalidMkv("expected Tracks element".into()));
    }
    let size = read_element_size(reader)?;
    let end = reader.position() + size.value;

    let mut tracks = Vec::new();
    while reader.position() < end {
        let child_id = read_element_id(reader)?;
        let child_size = read_element_size(reader)?;
        if child_id.value == ids::TRACK_ENTRY {
            if let Some(track) =
                parse_audio_track_entry(reader, reader.position(), child_size.value)?
            {
                tracks.push(track);
            }
        } else {
            reader.skip(child_size.value)?;
        }
    }
    Ok(tracks)
}

fn parse_audio_track_entry<R: Read + Seek>(
    reader: &mut SeekBufReader<R>,
    data_start: u64,
    data_size: u64,
) -> Result<Option<MkvAudioTrack>, PgsError> {
    let end = data_start + data_size;

    let mut track_number: Option<u64> = None;
    let mut track_type: Option<u64> = None;
    let mut codec_id: Option<String> = None;
    let mut language: Option<String> = None;
    let mut name: Option<String> = None;
    let mut flag_default: Option<bool> = None;
    let mut flag_forced: Option<bool> = None;
    let mut sample_rate: Option<u32> = None;
    let mut channels: Option<u16> = None;

    while reader.position() < end {
        let child_id = read_element_id(reader)?;
        let child_size = read_element_size(reader)?;
        match child_id.value {
            ids::TRACK_NUMBER => {
                track_number = Some(reader.read_uint_be(child_size.value as usize)?);
            }
            ids::TRACK_TYPE => {
                track_type = Some(reader.read_uint_be(child_size.value as usize)?);
            }
            ids::CODEC_ID => {
                codec_id = Some(reader.read_string(child_size.value as usize)?);
            }
            ids::TRACK_NAME => {
                name = Some(reader.read_string(child_size.value as usize)?);
            }
            ids::FLAG_DEFAULT => {
                flag_default = Some(reader.read_uint_be(child_size.value as usize)? == 1);
            }
            ids::FLAG_FORCED => {
                flag_forced = Some(reader.read_uint_be(child_size.value as usize)? == 1);
            }
            ids::LANGUAGE | ids::LANGUAGE_BCP47 => {
                language = Some(reader.read_string(child_size.value as usize)?);
            }
            AUDIO_ELEMENT => {
                let (sr, ch) = parse_audio_element(reader, reader.position(), child_size.value)?;
                sample_rate = sr;
                channels = ch;
            }
            _ => {
                reader.skip(child_size.value)?;
            }
        }
    }

    if track_type != Some(TRACK_TYPE_AUDIO) {
        return Ok(None);
    }
    let track_number = track_number
        .ok_or_else(|| PgsError::InvalidMkv("audio track missing TrackNumber".into()))?;

    // Same minimal BCP-47 handling as for subtitle tracks.
    let language = language
        .filter(|l| l != "und")
        .map(|l| {
            l.to_ascii_lowercase()
                .split('-')
                .next()
                .unwrap_or("")
                .to_string()
        })
        .filter(|l| !l.is_empty());

    Ok(Some(MkvAudioTrack {
        track_number,
        codec_id,
        language,
        name,
        sample_rate,
        channels,
        flag_default,
        flag_forced,
    }))
}

/// Parse TrackEntry/Audio: sampling frequency (float) and channel count.
fn parse_audio_element<R: Read + Seek>(
    reader: &mut SeekBufReader<R>,
    data_start: u64,
    data_size: u64,
) -> Result<(Option<u32>, Option<u16>), PgsError> {
    let end = data_start + data_size;

    let mut sample_rate: Option<u32> = None;
    let mut channels: Option<u16> = None;
    while reader.position() < end {
        let child_id = read_element_id(reader)?;
        let child_size = read_element_size(reader)?;
        match child_id.value {
            // SamplingFrequency is an IEEE-754 double (8 bytes, big-endian);
            // mkvtoolnix, ffmpeg and symphonia all agree on this encoding.
            SAMPLING_FREQUENCY if child_size.value == 8 => {
                let bytes = reader.read_bytes(8)?;
                let mut bits = 0u64;
                for &b in &bytes {
                    bits = (bits << 8) | b as u64;
                }
                let f = f64::from_bits(bits);
                if f > 0.0 && f < 1_000_000.0 {
                    sample_rate = Some(f.round() as u32);
                }
            }
            CHANNELS if child_size.value > 0 && child_size.value <= 4 => {
                let v = reader.read_uint_be(child_size.value as usize)?;
                if v > 0 && v <= u64::from(u16::MAX) {
                    channels = Some(v as u16);
                }
            }
            _ => {
                reader.skip(child_size.value)?;
            }
        }
    }
    Ok((sample_rate, channels))
}

/// Parse ContentEncodings → ContentEncoding → ContentCompression (same
/// layout as libpgs, which does not export this helper).
fn parse_content_encodings<R: Read + Seek>(
    reader: &mut SeekBufReader<R>,
    data_start: u64,
    data_size: u64,
) -> Result<Option<ContentCompAlgo>, PgsError> {
    let end = data_start + data_size;
    while reader.position() < end {
        let child_id = read_element_id(reader)?;
        let child_size = read_element_size(reader)?;
        if child_id.value == ids::CONTENT_ENCODING {
            if let Some(algo) = parse_content_encoding(reader, reader.position(), child_size.value)?
            {
                return Ok(Some(algo));
            }
        } else {
            reader.skip(child_size.value)?;
        }
    }
    Ok(None)
}

fn parse_content_encoding<R: Read + Seek>(
    reader: &mut SeekBufReader<R>,
    data_start: u64,
    data_size: u64,
) -> Result<Option<ContentCompAlgo>, PgsError> {
    let end = data_start + data_size;
    while reader.position() < end {
        let child_id = read_element_id(reader)?;
        let child_size = read_element_size(reader)?;
        if child_id.value == ids::CONTENT_COMPRESSION {
            return parse_content_compression(reader, reader.position(), child_size.value);
        } else {
            reader.skip(child_size.value)?;
        }
    }
    Ok(None)
}

fn parse_content_compression<R: Read + Seek>(
    reader: &mut SeekBufReader<R>,
    data_start: u64,
    data_size: u64,
) -> Result<Option<ContentCompAlgo>, PgsError> {
    let end = data_start + data_size;

    let mut algo: u64 = 0; // Default: zlib
    let mut settings: Vec<u8> = Vec::new();

    while reader.position() < end {
        let child_id = read_element_id(reader)?;
        let child_size = read_element_size(reader)?;
        match child_id.value {
            ids::CONTENT_COMP_ALGO => {
                algo = reader.read_uint_be(child_size.value as usize)?;
            }
            ids::CONTENT_COMP_SETTINGS => {
                settings = reader.read_bytes(child_size.value as usize)?;
            }
            _ => {
                reader.skip(child_size.value)?;
            }
        }
    }

    match algo {
        0 => Ok(Some(ContentCompAlgo::Zlib)),
        3 => Ok(Some(ContentCompAlgo::HeaderStripping(settings))),
        _ => Ok(None), // Unsupported algo (bzlib, lzo) — treat as uncompressed.
    }
}

/// Buffer per worker.
///
/// Kept small (libpgs' 64 KiB default) on purpose: the first read after each
/// seek refills the whole buffer from the file, so a 1 MiB buffer pulled 1 MiB
/// over the network for every ~few-KB subtitle block (a 100×+ physical I/O
/// amplification on NFS, where a READ RPC transfers exactly the requested
/// range). 64 KiB covers a typical compressed PGS block in one read while
/// cutting the per-block transfer ~16×. Subtitle blocks are scattered across
/// the file (one per cluster), so a large buffer's only benefit — coalescing
/// neighboring blocks — rarely fires here.
const WORKER_BUF_SIZE: usize = 64 * 1024;
const METADATA_BUF_SIZE: usize = 1024 * 1024;

/// Cues per batch. A batch is the unit of work handed to the read pool and
/// of the channel; keeping it bounded limits producer-ahead latency and
/// memory on NFS.
pub const BATCH_SIZE: usize = 256;

/// Counters shared with a [`CountingReader`] so the owner can read the
/// totals after the reader has been moved into a `SeekBufReader`.
#[derive(Default)]
struct IoCounters {
    physical: std::sync::atomic::AtomicU64,
    reads: std::sync::atomic::AtomicU64,
}

impl IoCounters {
    fn physical(&self) -> u64 {
        self.physical.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn reads(&self) -> u64 {
        self.reads.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Per-IO trace, enabled by `RUSTITLES_IO_TRACE=<path>`. Every read/seek
/// from every [`CountingReader`] appends one line:
/// `t=<mono_ns> tid=<tid> op=<read|seek> off=<off> len=<len> got=<got> dur_ns=<dur>`
/// This bypasses strace (which drops syscalls and adds stop overhead under
/// multi-threaded load) to give accurate per-worker read timing.
fn io_trace_line(line: std::fmt::Arguments) {
    use std::io::Write;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::OnceLock;
    static ENABLED: AtomicBool = AtomicBool::new(false);
    static TRACER: OnceLock<std::sync::Mutex<Option<File>>> = OnceLock::new();
    let guard = TRACER.get_or_init(|| {
        let f = std::env::var("RUSTITLES_IO_TRACE").ok().and_then(|p| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .ok()
        });
        if f.is_some() {
            ENABLED.store(true, Ordering::Relaxed);
        }
        std::sync::Mutex::new(f)
    });
    if !ENABLED.load(Ordering::Relaxed) {
        return; // fast path: tracing disabled
    }
    let mut g = guard.lock().unwrap();
    if let Some(f) = g.as_mut() {
        let _ = writeln!(f, "{line}");
    }
}

/// File wrapper that counts the bytes actually pulled from disk (i.e. the
/// `BufReader` refills, not just the logically consumed bytes) plus the
/// number of read calls.
struct CountingReader {
    inner: File,
    counters: std::sync::Arc<IoCounters>,
    pos: u64,
}

impl CountingReader {
    fn new(file: File) -> (Self, std::sync::Arc<IoCounters>) {
        let counters = std::sync::Arc::new(IoCounters::default());
        (
            Self {
                inner: file,
                counters: counters.clone(),
                pos: 0,
            },
            counters,
        )
    }
}

impl Read for CountingReader {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let t0 = std::time::Instant::now();
        let n = self.inner.read(buf)?;
        let dur = t0.elapsed().as_nanos() as u64;
        self.counters
            .physical
            .fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
        self.counters
            .reads
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.pos += n as u64;
        io_trace_line(format_args!(
            "t={} tid={:?} op=read off={} len={} got={} dur_ns={}",
            now_mono_ns(),
            thread::current().id(),
            self.pos - n as u64,
            buf.len(),
            n,
            dur
        ));
        Ok(n)
    }
}

impl Seek for CountingReader {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        let t0 = std::time::Instant::now();
        let p = self.inner.seek(pos)?;
        let dur = t0.elapsed().as_nanos() as u64;
        self.pos = p;
        io_trace_line(format_args!(
            "t={} tid={:?} op=seek off={} dur_ns={}",
            now_mono_ns(),
            thread::current().id(),
            p,
            dur
        ));
        Ok(p)
    }
}

/// Monotonic nanoseconds since process start, for correlating trace lines.
fn now_mono_ns() -> u128 {
    static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    start.elapsed().as_nanos()
}

/// MKV file with a parsed cue table, ready for parallel block pulls.
///
/// Metadata (EBML header, SeekHead, Tracks, Info, Cues) is parsed exactly
/// once in [`MkvPuller::open`].
pub struct MkvPuller {
    path: PathBuf,
    file_size: u64,
    metadata_bytes_read: u64,
    metadata_physical: u64,
    metadata_read_calls: u64,
    tracks: Vec<TrackInfo>,
    audio_tracks: Vec<MkvAudioTrack>,
    compression: HashMap<u64, ContentCompAlgo>,
    /// VobSub tracks: canvas size from CodecPrivate (default 720x480).
    dvd_sizes: HashMap<u64, (u16, u16)>,
    timestamp_scale: u64,
    cues: Vec<PgsCuePoint>,
    /// Absolute position of the first Cluster, for the sequential
    /// no-cue fallback scan.
    first_cluster_position: Option<u64>,
    segment_data_start: u64,
}

impl MkvPuller {
    /// Open the file and parse all metadata + the cue table in one pass.
    pub fn open(path: &Path) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
        let file_size = file.metadata().map(|m| m.len()).unwrap_or(0);
        let (counting, meta_io) = CountingReader::new(file);
        let mut reader = SeekBufReader::with_capacity(METADATA_BUF_SIZE, counting);
        reader.seek_to(0)?;

        header::parse_ebml_header(&mut reader)
            .with_context(|| format!("invalid EBML header in {}", path.display()))?;
        let layout = header::parse_segment(&mut reader)?;
        let tracks_pos = layout
            .tracks_position
            .ok_or_else(|| anyhow::anyhow!("Tracks element not found in {}", path.display()))?;
        let sub_tracks = parse_subtitle_tracks(&mut reader, tracks_pos)?;
        // Audio-only files (no subtitle tracks) are valid for --speech; the
        // subtitle flow errors out later in `extract::select_track`.
        let audio_tracks = parse_audio_tracks(&mut reader, tracks_pos)?;
        let sub_track_numbers: Vec<u64> = sub_tracks.iter().map(|t| t.track_number).collect();

        let mut compression = HashMap::new();
        let mut dvd_sizes = HashMap::new();
        for t in &sub_tracks {
            if let Some(comp) = &t.compression {
                compression.insert(t.track_number, comp.clone());
            }
            if let Some(size) = t.video_size {
                dvd_sizes.insert(t.track_number, size);
            }
        }

        let info = match layout.info_position {
            Some(pos) => header::parse_info(&mut reader, pos)?,
            None => header::SegmentInfo {
                timestamp_scale: 1_000_000,
                duration: None,
            },
        };

        let cues = match layout.cues_position {
            Some(pos) => cues::parse_cues_for_tracks(
                &mut reader,
                pos,
                layout.segment_data_start,
                &sub_track_numbers,
            )?,
            None => Vec::new(),
        };

        let mut cue_counts: HashMap<u64, usize> = HashMap::new();
        for c in &cues {
            *cue_counts.entry(c.track_number).or_default() += 1;
        }
        let tracks: Vec<TrackInfo> = sub_tracks
            .iter()
            .map(|t| TrackInfo {
                track_id: t.track_number as u32,
                format: t.format,
                language: t.language.clone(),
                name: t.name.clone(),
                flag_default: t.flag_default.unwrap_or(false),
                flag_forced: t.flag_forced.unwrap_or(false),
                display_set_count: cue_counts.get(&t.track_number).map(|n| *n as u64),
            })
            .collect();

        let metadata_bytes_read = reader.bytes_read();
        let metadata_physical = meta_io.physical();
        let metadata_read_calls = meta_io.reads();
        Ok(Self {
            path: path.to_path_buf(),
            file_size,
            metadata_bytes_read,
            metadata_physical,
            metadata_read_calls,
            tracks,
            audio_tracks,
            compression,
            dvd_sizes,
            timestamp_scale: info.timestamp_scale,
            cues,
            first_cluster_position: layout.first_cluster_position,
            segment_data_start: layout.segment_data_start,
        })
    }

    pub fn tracks(&self) -> &[TrackInfo] {
        &self.tracks
    }

    /// Audio tracks parsed from the Tracks element (for `--speech`).
    pub fn audio_tracks(&self) -> &[MkvAudioTrack] {
        &self.audio_tracks
    }

    pub fn file_size(&self) -> u64 {
        self.file_size
    }

    /// Number of cue points for `track_id` within the time range.
    /// An upper bound on the number of display sets that will be pulled.
    pub fn cue_count(&self, track_id: u32, start_ms: Option<f64>, end_ms: Option<f64>) -> usize {
        let (start_tick, end_tick) = self.range_ticks(start_ms, end_ms);
        self.cues
            .iter()
            .filter(|c| {
                c.track_number == u64::from(track_id)
                    && start_tick.is_none_or(|s| c.time >= s)
                    && end_tick.is_none_or(|e| c.time <= e)
            })
            .count()
    }

    /// Total cue points referencing `track_id`, ignoring any time range.
    /// Zero means the muxer's index does not cover this track at all
    /// (MakeMKV indexes only the video track), even though its frames
    /// may well be present in the clusters.
    pub fn cue_count_total(&self, track_id: u32) -> usize {
        self.cues
            .iter()
            .filter(|c| c.track_number == u64::from(track_id))
            .count()
    }

    fn range_ticks(
        &self,
        start_ms: Option<f64>,
        end_ms: Option<f64>,
    ) -> (Option<u64>, Option<u64>) {
        (
            start_ms.map(|ms| (ms * 1e6 / self.timestamp_scale as f64) as u64),
            end_ms.map(|ms| (ms * 1e6 / self.timestamp_scale as f64) as u64),
        )
    }

    /// Stream the subtitle frames of one track in presentation order.
    ///
    /// A producer thread batches the track's cues in groups of
    /// [`BATCH_SIZE`] and reads each batch with up to `workers` parallel
    /// file handles; the resulting frames are sent over a channel bounded
    /// to two batches, so NFS reads of batch k+1 overlap with the OCR of
    /// batch k while the producer cannot run further ahead of consumption
    /// (same bound as [`crate::extract`]'s legacy stream).
    pub fn pull(
        &self,
        track_id: u32,
        start_ms: Option<f64>,
        end_ms: Option<f64>,
        workers: usize,
    ) -> ChannelStream {
        let track_num = u64::from(track_id);
        let format = self
            .tracks
            .iter()
            .find(|t| t.track_id == track_id)
            .map(|t| t.format)
            .unwrap_or(SubtitleFormat::Pgs);
        let dvd_video = self
            .dvd_sizes
            .get(&track_num)
            .copied()
            .unwrap_or((720, 480));
        let (start_tick, end_tick) = self.range_ticks(start_ms, end_ms);
        let cues: Vec<PgsCuePoint> = self
            .cues
            .iter()
            .filter(|c| {
                c.track_number == track_num
                    && start_tick.is_none_or(|s| c.time >= s)
                    && end_tick.is_none_or(|e| c.time <= e)
            })
            .cloned()
            .collect();
        let total_upper = cues.len();

        let (tx, rx) = mpsc::sync_channel(2);
        let path = self.path.clone();
        let compression = self.compression.clone();
        let scale = self.timestamp_scale;
        let meta_read = self.metadata_bytes_read;
        let meta_physical = self.metadata_physical;
        let meta_calls = self.metadata_read_calls;
        let file_size = self.file_size;
        let workers = workers.max(1);

        let spawned = thread::Builder::new()
            .name(format!("rustitles-read-t{track_id}"))
            .spawn(move || {
                let cfg = BatchConfig {
                    path: &path,
                    track_num,
                    format,
                    compression: &compression,
                    timestamp_scale: scale,
                    workers,
                };
                let mut assembler = DisplaySetAssembler::new();
                // One SPU decoder per track stream: alpha tables persist
                // across packets (FFmpeg semantics).
                let mut dvd_decoder = DvdSubDecoder::new(dvd_video);
                let mut cum_physical = meta_physical;
                let mut cum_calls = meta_calls;
                let mut cum_wall = 0f64;
                for chunk in cues.chunks(BATCH_SIZE) {
                    let batch: Vec<PgsCuePoint> = chunk.to_vec();
                    match run_batch(&cfg, &batch, &mut assembler, &mut dvd_decoder) {
                        Ok(r) => {
                            cum_physical += r.physical;
                            cum_calls += r.read_calls;
                            cum_wall += r.wall;
                            if tx
                                .send(BatchMsg::Batch {
                                    frames: r.frames,
                                    bytes_read: meta_read + r.bytes,
                                    physical_bytes: cum_physical,
                                    read_calls: cum_calls,
                                    read_wall_secs: cum_wall,
                                    errors: r.errors,
                                })
                                .is_err()
                            {
                                break; // consumer dropped — stop reading
                            }
                        }
                        Err(msg) => {
                            let _ = tx.send(BatchMsg::Fatal(msg.to_string()));
                            break;
                        }
                    }
                }
            });

        match spawned {
            Ok(_) => ChannelStream::new(rx, file_size, total_upper),
            Err(e) => {
                ChannelStream::fatal(file_size, format!("failed to spawn reader thread: {e}"))
            }
        }
    }

    /// Sequential fallback for VobSub tracks the cue table does not cover.
    ///
    /// Some muxers index only the video track (MakeMKV among them), so the
    /// subtitle frames are present in the clusters but invisible to the
    /// cue-driven reader. This walks every Cluster in file order — one seek
    /// per cluster, fully sequential reads within it — pulling this track's
    /// blocks and decoding the SPU packets on the fly. A single reader
    /// thread feeds a channel bounded to two batches, like the cue-based
    /// path and [`crate::extract`]'s legacy stream.
    pub fn pull_sequential_vobsub(
        &self,
        track_id: u32,
        start_ms: Option<f64>,
        end_ms: Option<f64>,
    ) -> ChannelStream {
        let track_num = u64::from(track_id);
        let dvd_video = self
            .dvd_sizes
            .get(&track_num)
            .copied()
            .unwrap_or((720, 480));
        let compression = self.compression.get(&track_num).cloned();
        let (start_tick, end_tick) = self.range_ticks(start_ms, end_ms);
        // Without a first-cluster position (no Cluster seen while parsing
        // the header), start at the Segment data and skip non-Cluster
        // elements on the way.
        let scan_start = self
            .first_cluster_position
            .unwrap_or(self.segment_data_start);
        let (tx, rx) = mpsc::sync_channel(2);
        let path = self.path.clone();
        let scale = self.timestamp_scale;
        let file_size = self.file_size;
        let meta_read = self.metadata_bytes_read;
        let meta_physical = self.metadata_physical;
        let meta_calls = self.metadata_read_calls;
        let mut cum_physical = meta_physical;
        let mut cum_calls = meta_calls;
        let mut cum_wall = 0f64;

        let spawned = thread::Builder::new()
            .name(format!("rustitles-scan-t{track_id}"))
            .spawn(move || {
                let file = match File::open(&path) {
                    Ok(f) => f,
                    Err(e) => {
                        let _ = tx.send(BatchMsg::Fatal(format!("open {}: {e}", path.display())));
                        return;
                    }
                };
                let (counting, io) = CountingReader::new(file);
                let mut reader = SeekBufReader::with_capacity(WORKER_BUF_SIZE, counting);
                // One SPU decoder for the whole stream: alpha tables
                // persist across packets (FFmpeg semantics).
                let mut dvd_decoder = DvdSubDecoder::new(dvd_video);
                let track_nums = [track_num];
                let mut frames: Vec<SubtitleFrame> = Vec::new();
                let mut errors: Vec<String> = Vec::new();
                let mut pos = scan_start;

                'clusters: while pos < file_size {
                    if reader.seek_to(pos).is_err() {
                        break;
                    }
                    let id = match read_element_id(&mut reader) {
                        Ok(id) => id,
                        Err(_) => break,
                    };
                    let size = match read_element_size(&mut reader) {
                        Ok(s) => s,
                        Err(_) => break,
                    };
                    if id.value != ids::CLUSTER {
                        // Past the last cluster: Cues, Tags, ... nothing
                        // more to find. Unknown size means we cannot tell
                        // where the element ends, so stop as well.
                        if size.value == u64::MAX {
                            break;
                        }
                        pos = reader.position() + size.value;
                        continue;
                    }
                    if size.value == u64::MAX {
                        errors.push(format!("unknown-size Cluster at byte {pos}"));
                        break;
                    }
                    let data_start = reader.position();
                    let data_end = data_start + size.value;

                    // Prune by cluster timestamp when a time range is
                    // given. Clusters are written in time order, so one
                    // fully past the end means we are done; one fully
                    // before the start can be skipped without reading.
                    if let Some(ts) = peek_cluster_timestamp(&mut reader, data_start) {
                        let ts = ts as i128;
                        if start_tick.is_some_and(|s| ts < s as i128) {
                            pos = data_end;
                            continue;
                        }
                        if end_tick.is_some_and(|e| ts > e as i128) {
                            break 'clusters;
                        }
                    }

                    let t0 = Instant::now();
                    match cluster::scan_cluster_for_pgs_sequential(
                        &mut reader,
                        data_start,
                        size.value,
                        &track_nums,
                    ) {
                        Ok(blocks) => {
                            for b in blocks {
                                let ts = b.timestamp as i128;
                                if start_tick.is_some_and(|s| ts < s as i128)
                                    || end_tick.is_some_and(|e| ts > e as i128)
                                {
                                    continue;
                                }
                                let decoded = match decode_block_data(&b.data, compression.as_ref())
                                {
                                    Some(d) => d,
                                    None => {
                                        errors.push(format!(
                                            "content decompression failed for block at {:.0} ms",
                                            ts_to_ms(b.timestamp, scale)
                                        ));
                                        continue;
                                    }
                                };
                                let pts_ms = ts_to_ms(b.timestamp, scale);
                                match dvd_decoder.decode(&decoded, pts_ms) {
                                    Ok(Some(spu)) => frames.push(SubtitleFrame::Dvd(spu)),
                                    Ok(None) => {}
                                    Err(e) => errors
                                        .push(format!("SPU decode failed at {pts_ms:.0} ms: {e}")),
                                }
                            }
                        }
                        Err(e) => errors.push(format!("cluster scan at byte {data_start}: {e}")),
                    }
                    // The counters are cumulative for this reader, so
                    // re-base instead of accumulating deltas.
                    cum_physical = meta_physical + io.physical();
                    cum_calls = meta_calls + io.reads();
                    cum_wall += t0.elapsed().as_secs_f64();

                    if frames.len() >= BATCH_SIZE
                        && tx
                            .send(BatchMsg::Batch {
                                frames: std::mem::take(&mut frames),
                                bytes_read: meta_read + reader.bytes_read(),
                                physical_bytes: cum_physical,
                                read_calls: cum_calls,
                                read_wall_secs: cum_wall,
                                errors: std::mem::take(&mut errors),
                            })
                            .is_err()
                    {
                        break; // consumer dropped — stop scanning
                    }
                    pos = data_end;
                }

                if !frames.is_empty() || !errors.is_empty() {
                    let _ = tx.send(BatchMsg::Batch {
                        frames,
                        bytes_read: meta_read + reader.bytes_read(),
                        physical_bytes: cum_physical,
                        read_calls: cum_calls,
                        read_wall_secs: cum_wall,
                        errors,
                    });
                }
            });

        match spawned {
            Ok(_) => {
                // The frame count is unknown until the scan finishes.
                ChannelStream::new(rx, file_size, 0)
            }
            Err(e) => {
                ChannelStream::fatal(file_size, format!("failed to spawn reader thread: {e}"))
            }
        }
    }
}

/// Result of reading one batch of cues.
struct BatchRead {
    frames: Vec<SubtitleFrame>,
    /// Logically consumed bytes.
    bytes: u64,
    /// Bytes actually pulled from the file (buffer overfetch included).
    physical: u64,
    /// Number of read syscalls issued by the workers.
    read_calls: u64,
    /// Wall time spent reading this batch.
    wall: f64,
    errors: Vec<String>,
}

/// Per-track read configuration, shared by all batches of one stream.
struct BatchConfig<'a> {
    path: &'a Path,
    track_num: u64,
    format: SubtitleFormat,
    compression: &'a HashMap<u64, ContentCompAlgo>,
    timestamp_scale: u64,
    workers: usize,
}

/// Read one batch of cues with a pool of workers, merge the blocks in
/// presentation order, and decode them (PGS display sets or DVD
/// subpictures, per the track's format).
fn run_batch(
    cfg: &BatchConfig,
    cues: &[PgsCuePoint],
    assembler: &mut DisplaySetAssembler,
    dvd_decoder: &mut DvdSubDecoder,
) -> Result<BatchRead> {
    let workers = cfg.workers;
    let mut sorted: Vec<&PgsCuePoint> = cues.iter().collect();
    sorted.sort_by_key(|c| (c.cluster_position, c.relative_position.unwrap_or(0)));

    // Group consecutive cues by cluster: a cluster is never split across
    // workers, so its scan (if needed) happens exactly once.
    let mut groups: Vec<Vec<&PgsCuePoint>> = Vec::new();
    let mut current = u64::MAX;
    for c in &sorted {
        if c.cluster_position != current {
            groups.push(Vec::new());
            current = c.cluster_position;
        }
        groups.last_mut().unwrap().push(c);
    }

    // Greedy longest-processing-time: whole cluster groups go to the
    // currently least-loaded worker. Cluster scans dominate the cost, so
    // estimate them from the span up to the next cluster's position.
    let mut bins: Vec<Vec<&PgsCuePoint>> = vec![Vec::new(); workers];
    let mut load: Vec<u64> = vec![0; workers];
    for (i, group) in groups.iter().enumerate() {
        let cost = if group.iter().all(|c| c.relative_position.is_some()) {
            (group.len() * 64 * 1024) as u64
        } else {
            let next = groups
                .get(i + 1)
                .map(|n| n[0].cluster_position)
                .unwrap_or_else(|| group[0].cluster_position + 4 * 1024 * 1024);
            next.saturating_sub(group[0].cluster_position)
                .max(256 * 1024)
        };
        let w = (0..workers).min_by_key(|&k| load[k]).unwrap();
        load[w] += cost;
        bins[w].extend_from_slice(group);
    }
    bins.retain(|b| !b.is_empty());

    let (wtx, wrx) = mpsc::channel();
    let batch_t0 = Instant::now();
    let mut handles = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    for bin in bins {
        let owned: Vec<PgsCuePoint> = bin.iter().map(|c| (*c).clone()).collect();
        let tx = wtx.clone();
        let scale = cfg.timestamp_scale;
        let track_num = cfg.track_num;
        let worker_path = cfg.path.to_path_buf();
        match thread::Builder::new()
            .name("rustitles-worker".into())
            .spawn(move || {
                let (blocks, bytes, physical, calls, errors) =
                    run_worker(&worker_path, track_num, scale, owned);
                let _ = tx.send((blocks, bytes, physical, calls, errors));
            }) {
            Ok(h) => handles.push(h),
            // A failed spawn must not panic the reader thread: that would
            // surface as a clean channel close and silently truncate the
            // subtitles. Report it like a panicking worker and carry on
            // with the bins that did spawn.
            Err(e) => errors.push(format!("failed to spawn read worker: {e}")),
        }
    }
    drop(wtx);

    // Workers report over the channel; a panicking worker drops its sender
    // without sending, which surfaces as a closed channel below.
    let mut blocks: Vec<PgsBlock> = Vec::new();
    let mut bytes = 0u64;
    let mut physical = 0u64;
    let mut read_calls = 0u64;
    for _ in 0..handles.len() {
        match wrx.recv() {
            Ok((b, by, phys, calls, e)) => {
                blocks.extend(b);
                bytes += by;
                physical += phys;
                read_calls += calls;
                errors.extend(e);
            }
            Err(_) => errors.push("read worker panicked".into()),
        }
    }
    drop(wrx);
    for h in handles {
        let _ = h.join();
    }
    let batch_wall = batch_t0.elapsed().as_secs_f64();

    blocks.sort_by_key(|b| (b.timestamp, b.track_number));
    // A cue with a relative position and a cluster-scan cue in the same
    // batch can surface the same block twice — dedupe by (track, timestamp).
    let mut seen = HashSet::new();
    let mut frames: Vec<SubtitleFrame> = Vec::new();
    for b in blocks {
        if !seen.insert((b.track_number, b.timestamp)) {
            continue;
        }
        let decoded = match decode_block_data(&b.data, cfg.compression.get(&b.track_number)) {
            Some(d) => d,
            None => {
                errors.push(format!(
                    "zlib decode failed for block at {:.0} ms",
                    ts_to_ms(b.timestamp, cfg.timestamp_scale)
                ));
                continue;
            }
        };
        match cfg.format {
            SubtitleFormat::Pgs => {
                let pts = mkv_timestamp_to_pts(b.timestamp, cfg.timestamp_scale);
                feed_segments(&decoded, pts, assembler, &mut frames);
            }
            SubtitleFormat::VobSub => {
                let pts_ms = ts_to_ms(b.timestamp, cfg.timestamp_scale);
                // One SPU packet per block; packets without a renderable
                // subpicture (pure timing/menu-off commands) are normal.
                match dvd_decoder.decode(&decoded, pts_ms) {
                    Ok(Some(spu)) => frames.push(SubtitleFrame::Dvd(spu)),
                    Ok(None) => {}
                    Err(e) => errors.push(format!("SPU decode failed at {pts_ms:.0} ms: {e}")),
                }
            }
        }
    }

    Ok(BatchRead {
        frames,
        bytes,
        physical,
        read_calls,
        wall: batch_wall,
        errors,
    })
}

/// One worker: its own file handle, reading its cluster groups in file order.
fn run_worker(
    path: &Path,
    track_num: u64,
    timestamp_scale: u64,
    cues: Vec<PgsCuePoint>,
) -> (Vec<PgsBlock>, u64, u64, u64, Vec<String>) {
    let mut blocks: Vec<PgsBlock> = Vec::new();
    let mut errors: Vec<String> = Vec::new();
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) => {
            return (
                Vec::new(),
                0,
                0,
                0,
                vec![format!("open {}: {e}", path.display())],
            );
        }
    };
    let (counting, io) = CountingReader::new(file);
    let mut reader = SeekBufReader::with_capacity(WORKER_BUF_SIZE, counting);
    let mut cluster_data: HashMap<u64, u64> = HashMap::new();
    let mut visited: HashSet<u64> = HashSet::new();
    let track_nums = [track_num];

    for cp in &cues {
        match cue_blocks(
            &mut reader,
            cp,
            &track_nums,
            &mut cluster_data,
            &mut visited,
        ) {
            Ok(bs) => blocks.extend(bs),
            Err(e) => {
                errors.push(format!(
                    "cue at {:.0} ms (cluster @{}): {e}",
                    ts_to_ms(cp.time as i64, timestamp_scale),
                    cp.cluster_position
                ));
            }
        }
    }
    (
        blocks,
        reader.bytes_read(),
        io.physical(),
        io.reads(),
        errors,
    )
}

/// Extract the PGS block(s) for one cue point: direct seek when the cue
/// carries a relative position, otherwise a scan of the whole cluster
/// (at most once per cluster, per worker).
fn cue_blocks<R: Read + Seek>(
    reader: &mut SeekBufReader<R>,
    cp: &PgsCuePoint,
    track_nums: &[u64],
    cluster_data: &mut HashMap<u64, u64>,
    visited: &mut HashSet<u64>,
) -> Result<Vec<PgsBlock>, PgsError> {
    if let Some(rel) = cp.relative_position {
        let data_start = match cluster_data.get(&cp.cluster_position) {
            Some(&ds) => ds,
            None => {
                reader.seek_to(cp.cluster_position).map_err(PgsError::Io)?;
                let id = read_element_id(reader)?;
                if id.value != ids::CLUSTER {
                    return Ok(Vec::new());
                }
                let _size = read_element_size(reader)?;
                let ds = reader.position();
                cluster_data.insert(cp.cluster_position, ds);
                ds
            }
        };
        match cluster::read_block_at_position(reader, data_start + rel, cp.time, track_nums)? {
            Some(b) => Ok(vec![b]),
            None => Ok(Vec::new()),
        }
    } else {
        if !visited.insert(cp.cluster_position) {
            return Ok(Vec::new());
        }
        reader.seek_to(cp.cluster_position).map_err(PgsError::Io)?;
        let id = read_element_id(reader)?;
        if id.value != ids::CLUSTER {
            return Ok(Vec::new());
        }
        let size = read_element_size(reader)?;
        let data_start = reader.position();
        if size.value == u64::MAX {
            return Ok(Vec::new());
        }
        Ok(cluster::scan_cluster_for_pgs(
            reader, data_start, size.value, track_nums,
        )?)
    }
}

/// Read a Cluster's Timestamp child without consuming the cluster.
///
/// The reader is repositioned back to `data_start` afterwards so
/// [`cluster::scan_cluster_for_pgs_sequential`] can read the Timestamp
/// itself; the seek back lands inside the BufReader buffer, so it costs
/// no extra I/O. Returns `None` when the first child is not a Timestamp
/// (then no cluster-level range pruning is possible).
fn peek_cluster_timestamp<R: Read + Seek>(
    reader: &mut SeekBufReader<R>,
    data_start: u64,
) -> Option<u64> {
    reader.seek_to(data_start).ok()?;
    let id = read_element_id(reader).ok()?;
    if id.value != ids::TIMESTAMP {
        return None;
    }
    let size = read_element_size(reader).ok()?;
    if size.value == 0 || size.value > 8 {
        return None;
    }
    let ts = reader.read_uint_be(size.value as usize).ok()?;
    let _ = reader.seek_to(data_start);
    Some(ts)
}

/// Decode a block payload according to the track's content encoding.
fn decode_block_data<'a>(
    data: &'a [u8],
    compression: Option<&ContentCompAlgo>,
) -> Option<std::borrow::Cow<'a, [u8]>> {
    match compression {
        Some(ContentCompAlgo::Zlib) => {
            let mut decoder = ZlibDecoder::new(data);
            let mut out = Vec::new();
            decoder.read_to_end(&mut out).ok()?;
            Some(std::borrow::Cow::Owned(out))
        }
        Some(ContentCompAlgo::HeaderStripping(prefix)) => {
            let mut out = Vec::with_capacity(prefix.len() + data.len());
            out.extend_from_slice(prefix);
            out.extend_from_slice(data);
            Some(std::borrow::Cow::Owned(out))
        }
        None => Some(std::borrow::Cow::Borrowed(data)),
    }
}

/// MKV clock ticks (at `timestamp_scale` ns/tick) to PGS 90 kHz PTS.
fn mkv_timestamp_to_pts(mkv_ts: i64, timestamp_scale: u64) -> u64 {
    let ns = mkv_ts as i128 * timestamp_scale as i128;
    (ns * 9 / 100_000).max(0) as u64
}

fn ts_to_ms(mkv_ts: i64, timestamp_scale: u64) -> f64 {
    mkv_timestamp_to_pts(mkv_ts, timestamp_scale) as f64 / 90.0
}

/// Parse decoded PGS data into segments and feed them to the assembler;
/// completed display sets are pushed as [`SubtitleFrame::Pgs`].
///
/// Two payload formats exist: `.sup` style (13-byte "PG" headers, each
/// segment carrying its own PTS) and raw `type(1)+length(2)+payload`
/// (PTS comes from the MKV block timestamp).
fn feed_segments(
    data: &[u8],
    pts: u64,
    assembler: &mut DisplaySetAssembler,
    frames: &mut Vec<SubtitleFrame>,
) {
    if data.len() >= 2 && data[0..2] == PGS_MAGIC {
        let mut offset = 0;
        while offset < data.len() {
            match PgsSegment::parse(&data[offset..]) {
                Ok((seg, consumed)) => {
                    offset += consumed;
                    if let Some(ds) = assembler.push(seg) {
                        frames.push(SubtitleFrame::Pgs(ds));
                    }
                }
                Err(_) => break,
            }
        }
    } else {
        for seg in PgsSegment::parse_raw_segments(pts, 0, data) {
            if let Some(ds) = assembler.push(seg) {
                frames.push(SubtitleFrame::Pgs(ds));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Workers that cannot open the file must report the failure as batch
    /// errors — never panic the reader thread, which would surface as a
    /// clean end of stream and silently truncate the subtitles. Also pins
    /// the spawn/recv bookkeeping: one result received per spawned worker.
    #[test]
    fn run_batch_collects_worker_errors_without_panicking() {
        let missing = std::env::temp_dir().join("rustitles-definitely-missing.mkv");
        let _ = std::fs::remove_file(&missing);
        let compression: HashMap<u64, ContentCompAlgo> = HashMap::new();
        // Two distinct cluster positions -> two groups -> two workers.
        let cues = vec![
            PgsCuePoint {
                time: 0,
                track_number: 1,
                cluster_position: 100,
                relative_position: None,
            },
            PgsCuePoint {
                time: 1_000,
                track_number: 1,
                cluster_position: 200,
                relative_position: None,
            },
        ];
        let cfg = BatchConfig {
            path: &missing,
            track_num: 1,
            format: SubtitleFormat::VobSub,
            compression: &compression,
            timestamp_scale: 1,
            workers: 2,
        };
        let mut assembler = DisplaySetAssembler::new();
        let mut decoder = DvdSubDecoder::new((720, 480));
        let read = run_batch(&cfg, &cues, &mut assembler, &mut decoder)
            .expect("unreadable file is a batch error, not a batch failure");
        assert!(read.frames.is_empty());
        assert_eq!(
            read.errors.len(),
            2,
            "one error per worker, none lost: {:?}",
            read.errors
        );
        for e in &read.errors {
            assert!(e.contains("open"), "expected an open failure: {e}");
        }
    }
}
