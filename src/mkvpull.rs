//! NFS-optimized MKV extraction.
//!
//! The cue table (Cues element) is parsed once at open time and kept in
//! memory. Extraction then reads only the small PGS blocks referenced by
//! the cues — never the whole file — and fans the reads of each time batch
//! out across several file handles so that NFS random-read latency overlaps
//! with the OCR of the previous batch.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::time::Instant;
use std::thread;

use anyhow::{bail, Context, Result};
use flate2::read::ZlibDecoder;
use libpgs::ebml::{ids, read_element_id, read_element_size};
use libpgs::error::PgsError;
use libpgs::io::SeekBufReader;
use libpgs::mkv::cluster::{self, PgsBlock};
use libpgs::mkv::cues::{self, PgsCuePoint};
use libpgs::mkv::header;
use libpgs::mkv::tracks::{self, ContentCompAlgo};
use libpgs::pgs::segment::PGS_MAGIC;
use libpgs::pgs::{DisplaySet, DisplaySetAssembler, PgsSegment};

use crate::extract::{BatchMsg, ChannelStream, TrackInfo};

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
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::OnceLock;
    use std::io::Write;
    static ENABLED: AtomicBool = AtomicBool::new(false);
    static TRACER: OnceLock<std::sync::Mutex<Option<File>>> = OnceLock::new();
    let guard = TRACER.get_or_init(|| {
        let f = std::env::var("RUSTITLES_IO_TRACE")
            .ok()
            .and_then(|p| {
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
        io_trace_line(
            format_args!(
                "t={} tid={:?} op=read off={} len={} got={} dur_ns={}",
                now_mono_ns(),
                thread::current().id(),
                self.pos - n as u64,
                buf.len(),
                n,
                dur
            ),
        );
        Ok(n)
    }
}

impl Seek for CountingReader {
    fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
        let t0 = std::time::Instant::now();
        let p = self.inner.seek(pos)?;
        let dur = t0.elapsed().as_nanos() as u64;
        self.pos = p;
        io_trace_line(
            format_args!(
                "t={} tid={:?} op=seek off={} dur_ns={}",
                now_mono_ns(),
                thread::current().id(),
                p,
                dur
            ),
        );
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
    compression: HashMap<u64, ContentCompAlgo>,
    timestamp_scale: u64,
    cues: Vec<PgsCuePoint>,
}

impl MkvPuller {
    /// Open the file and parse all metadata + the cue table in one pass.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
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
        let pgs_tracks = tracks::parse_tracks(&mut reader, tracks_pos)?;
        if pgs_tracks.is_empty() {
            bail!("no PGS subtitle tracks found in {}", path.display());
        }
        let pgs_track_numbers: Vec<u64> = pgs_tracks.iter().map(|t| t.track_number).collect();

        let mut compression = HashMap::new();
        for t in &pgs_tracks {
            if let Some(comp) = &t.compression {
                compression.insert(t.track_number, comp.clone());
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
                &pgs_track_numbers,
            )?,
            None => Vec::new(),
        };

        let mut cue_counts: HashMap<u64, usize> = HashMap::new();
        for c in &cues {
            *cue_counts.entry(c.track_number).or_default() += 1;
        }
        let tracks: Vec<TrackInfo> = pgs_tracks
            .iter()
            .map(|t| TrackInfo {
                track_id: t.track_number as u32,
                language: t.language.clone(),
                name: t.name.clone(),
                flag_default: t.flag_default.unwrap_or(false),
                flag_forced: t.flag_forced.unwrap_or(false),
                display_set_count: cue_counts
                    .get(&t.track_number)
                    .map(|n| *n as u64),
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
            compression,
            timestamp_scale: info.timestamp_scale,
            cues,
        })
    }

    pub fn tracks(&self) -> &[TrackInfo] {
        &self.tracks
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

    fn range_ticks(&self, start_ms: Option<f64>, end_ms: Option<f64>) -> (Option<u64>, Option<u64>) {
        (
            start_ms.map(|ms| (ms * 1e6 / self.timestamp_scale as f64) as u64),
            end_ms.map(|ms| (ms * 1e6 / self.timestamp_scale as f64) as u64),
        )
    }

    /// Stream the display sets of one track in presentation order.
    ///
    /// A producer thread batches the track's cues in groups of
    /// [`BATCH_SIZE`] and reads each batch with up to `workers` parallel
    /// file handles; the resulting sets are sent over a channel one batch
    /// ahead of consumption, so NFS reads of batch k+1 overlap with the
    /// OCR of batch k.
    pub fn pull(
        &self,
        track_id: u32,
        start_ms: Option<f64>,
        end_ms: Option<f64>,
        workers: usize,
    ) -> ChannelStream {
        let track_num = u64::from(track_id);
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

        let (tx, rx) = mpsc::channel();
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
                let mut assembler = DisplaySetAssembler::new();
                let mut cum_physical = meta_physical;
                let mut cum_calls = meta_calls;
                let mut cum_wall = 0f64;
                for chunk in cues.chunks(BATCH_SIZE) {
                    let batch: Vec<PgsCuePoint> = chunk.to_vec();
                    match run_batch(
                        &path,
                        track_num,
                        &compression,
                        scale,
                        workers,
                        &batch,
                        &mut assembler,
                    ) {
                        Ok(r) => {
                            cum_physical += r.physical;
                            cum_calls += r.read_calls;
                            cum_wall += r.wall;
                            if tx
                                .send(BatchMsg::Batch {
                                    sets: r.sets,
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
            Err(e) => ChannelStream::fatal(file_size, format!("failed to spawn reader thread: {e}")),
        }
    }
}

/// Result of reading one batch of cues.
struct BatchRead {
    sets: Vec<DisplaySet>,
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

/// Read one batch of cues with a pool of workers, merge the blocks in
/// presentation order, and assemble display sets.
fn run_batch(
    path: &Path,
    track_num: u64,
    compression: &HashMap<u64, ContentCompAlgo>,
    timestamp_scale: u64,
    workers: usize,
    cues: &[PgsCuePoint],
    assembler: &mut DisplaySetAssembler,
) -> Result<BatchRead> {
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
            next.saturating_sub(group[0].cluster_position).max(256 * 1024)
        };
        let w = (0..workers).min_by_key(|&k| load[k]).unwrap();
        load[w] += cost;
        bins[w].extend_from_slice(group);
    }
    bins.retain(|b| !b.is_empty());

    let (wtx, wrx) = mpsc::channel();
    let worker_count = bins.len();
    let batch_t0 = Instant::now();
    let mut handles = Vec::new();
    for bin in bins {
        let owned: Vec<PgsCuePoint> = bin.iter().map(|c| (*c).clone()).collect();
        let tx = wtx.clone();
        let scale = timestamp_scale;
        let worker_path = path.to_path_buf();
        handles.push(
            thread::Builder::new()
                .name("rustitles-worker".into())
                .spawn(move || {
                    let (blocks, bytes, physical, calls, errors) =
                        run_worker(&worker_path, track_num, scale, owned);
                    let _ = tx.send((blocks, bytes, physical, calls, errors));
                })
                .expect("worker thread spawn"),
        );
    }
    drop(wtx);

    // Workers report over the channel; a panicking worker drops its sender
    // without sending, which surfaces as a closed channel below.
    let mut blocks: Vec<PgsBlock> = Vec::new();
    let mut bytes = 0u64;
    let mut physical = 0u64;
    let mut read_calls = 0u64;
    let mut errors: Vec<String> = Vec::new();
    for _ in 0..worker_count {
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
    let mut sets: Vec<DisplaySet> = Vec::new();
    for b in blocks {
        if !seen.insert((b.track_number, b.timestamp)) {
            continue;
        }
        let decoded = match decode_block_data(&b.data, compression.get(&b.track_number)) {
            Some(d) => d,
            None => {
                errors.push(format!(
                    "zlib decode failed for block at {:.0} ms",
                    ts_to_ms(b.timestamp, timestamp_scale)
                ));
                continue;
            }
        };
        let pts = mkv_timestamp_to_pts(b.timestamp, timestamp_scale);
        feed_segments(&decoded, pts, assembler, &mut sets);
    }

    Ok(BatchRead {
        sets,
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
        match cue_blocks(&mut reader, cp, &track_nums, &mut cluster_data, &mut visited) {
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
    (blocks, reader.bytes_read(), io.physical(), io.reads(), errors)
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
                reader
                    .seek_to(cp.cluster_position)
                    .map_err(PgsError::Io)?;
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
        reader
            .seek_to(cp.cluster_position)
            .map_err(PgsError::Io)?;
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
            reader,
            data_start,
            size.value,
            track_nums,
        )?)
    }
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

/// Parse decoded PGS data into segments and feed them to the assembler.
///
/// Two payload formats exist: `.sup` style (13-byte "PG" headers, each
/// segment carrying its own PTS) and raw `type(1)+length(2)+payload`
/// (PTS comes from the MKV block timestamp).
fn feed_segments(
    data: &[u8],
    pts: u64,
    assembler: &mut DisplaySetAssembler,
    sets: &mut Vec<DisplaySet>,
) {
    if data.len() >= 2 && data[0..2] == PGS_MAGIC {
        let mut offset = 0;
        while offset < data.len() {
            match PgsSegment::parse(&data[offset..]) {
                Ok((seg, consumed)) => {
                    offset += consumed;
                    if let Some(ds) = assembler.push(seg) {
                        sets.push(ds);
                    }
                }
                Err(_) => break,
            }
        }
    } else {
        for seg in PgsSegment::parse_raw_segments(pts, 0, data) {
            if let Some(ds) = assembler.push(seg) {
                sets.push(ds);
            }
        }
    }
}
