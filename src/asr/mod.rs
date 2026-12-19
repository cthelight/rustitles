//! Speech-to-text output shaping: turn ASR segments into subtitle events.

pub mod whisper;

use std::cmp::Ordering;

use crate::events::{ObjectText, SubtitleEvent};

/// One recognized utterance from the ASR engine. Times are milliseconds
/// relative to the start of the decoded audio (the engine's own timeline;
/// the file-timeline offset is applied by [`segments_to_events`]).
#[derive(Debug, Clone)]
pub struct AsrSegment {
    pub start_ms: f64,
    pub end_ms: f64,
    pub text: String,
}

/// Identical texts this close together are treated as a whisper repetition
/// (hallucination loop on silence/noise) and folded into the previous cue.
const DEDUPE_GAP_MS: f64 = 1_500.0;
/// Floor for a cue's duration (defensive; whisper timestamps are sane).
const MIN_CUE_MS: f64 = 200.0;

/// Convert ASR segments into subtitle cues.
///
/// Whisper segments are already subtitle-sized (a few seconds each), so each
/// one becomes exactly one cue — the same granularity whisper.cpp's own SRT
/// export and professional closed captions use. Consecutive segments are
/// *not* merged: in continuous dialogue they follow each other within a
/// fraction of a second, and merging would chain the whole episode into a
/// few unreadable minute-long cues (learned the hard way on a real file).
///
/// - drop empty/whitespace-only text,
/// - fold an exact text repeat of the previous cue into it when the gap is
///   within [`DEDUPE_GAP_MS`] (keeps the cue on screen, skips the duplicate),
/// - clamp each cue's end to the next cue's start so cues never overlap,
/// - shift everything by `offset_ms` onto the file's timeline.
pub fn segments_to_events(segments: Vec<AsrSegment>, offset_ms: f64) -> Vec<SubtitleEvent> {
    let mut sorted: Vec<&AsrSegment> = segments.iter().collect();
    sorted.sort_by(|a, b| {
        a.start_ms
            .partial_cmp(&b.start_ms)
            .unwrap_or(Ordering::Equal)
    });

    let mut events: Vec<SubtitleEvent> = Vec::new();
    for seg in sorted {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        let start = seg.start_ms + offset_ms;
        let end = seg.end_ms.max(seg.start_ms) + offset_ms;

        // Repetition right after the previous cue: extend it, don't re-show.
        if let Some(prev) = events.last_mut() {
            if prev.text() == text && start - prev.end_ms <= DEDUPE_GAP_MS {
                prev.end_ms = prev.end_ms.max(end);
                continue;
            }
        }
        events.push(make_event(start, end, text));
    }

    // No overlaps: a cue never outlives the next one's start.
    for i in 0..events.len() {
        if i + 1 < events.len() && events[i].end_ms > events[i + 1].start_ms {
            events[i].end_ms = events[i + 1].start_ms;
        }
        if events[i].end_ms <= events[i].start_ms {
            events[i].end_ms = events[i].start_ms + MIN_CUE_MS;
        }
    }
    events
}

fn make_event(start_ms: f64, end_ms: f64, text: &str) -> SubtitleEvent {
    SubtitleEvent {
        start_ms,
        end_ms,
        objects: vec![ObjectText {
            text: text.to_string(),
            x: 0,
            y: 0,
            width: 0,
            height: 0,
            confidence: 100.0,
        }],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(start_ms: f64, end_ms: f64, text: &str) -> AsrSegment {
        AsrSegment {
            start_ms,
            end_ms,
            text: text.to_string(),
        }
    }

    #[test]
    fn close_segments_stay_separate() {
        // Continuous dialogue: whisper segments follow each other within a
        // fraction of a second and must NOT chain into one cue.
        let evs = segments_to_events(
            vec![seg(0.0, 1000.0, "Hello"), seg(1300.0, 2000.0, "world")],
            0.0,
        );
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].text(), "Hello");
        assert_eq!(evs[0].end_ms, 1000.0);
        assert_eq!(evs[1].text(), "world");
    }

    #[test]
    fn dense_back_to_back_segments_stay_separate() {
        // The pathological case that broke the merge heuristic: a long run
        // of segments with < 700 ms gaps must still yield one cue each.
        let segs: Vec<AsrSegment> = (0..50)
            .map(|i| {
                seg(
                    i as f64 * 2_000.0,
                    i as f64 * 2_000.0 + 1_800.0,
                    &format!("w{i}"),
                )
            })
            .collect();
        let evs = segments_to_events(segs, 0.0);
        assert_eq!(evs.len(), 50);
    }

    #[test]
    fn immediate_duplicate_collapses() {
        let evs = segments_to_events(vec![seg(0.0, 1000.0, "Hi"), seg(600.0, 1200.0, "Hi")], 0.0);
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].text(), "Hi");
        assert_eq!(evs[0].end_ms, 1200.0);
    }

    #[test]
    fn distant_duplicate_stays_separate() {
        // Same words 5 s later are a real repeat, not a hallucination loop.
        let evs = segments_to_events(vec![seg(0.0, 1000.0, "Hi"), seg(5000.0, 6000.0, "Hi")], 0.0);
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].text(), "Hi");
        assert_eq!(evs[1].text(), "Hi");
    }

    #[test]
    fn offset_is_applied() {
        let evs = segments_to_events(vec![seg(1000.0, 2000.0, "late")], 60_000.0);
        assert_eq!(evs[0].start_ms, 61_000.0);
        assert_eq!(evs[0].end_ms, 62_000.0);
    }

    #[test]
    fn overlapping_segments_clamp_not_merge() {
        // Whisper timestamps can overlap across window boundaries; the
        // earlier cue is clamped to the later one's start, both stay.
        let evs = segments_to_events(
            vec![
                seg(0.0, 5_000.0, "a"),
                seg(100.0, 300.0, "b"),
                seg(4_900.0, 5_100.0, "c"),
            ],
            0.0,
        );
        assert_eq!(evs.len(), 3);
        assert_eq!(evs[0].text(), "a");
        assert_eq!(evs[0].end_ms, 100.0); // clamped to "b"'s start
        assert_eq!(evs[1].end_ms, 300.0); // "b" ends before "c" starts
        assert_eq!(evs[2].end_ms, 5_100.0);
    }

    #[test]
    fn empty_text_dropped() {
        let evs = segments_to_events(
            vec![
                seg(0.0, 500.0, "  "),
                seg(1000.0, 2000.0, "ok"),
                seg(9000.0, 9500.0, ""),
            ],
            0.0,
        );
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].text(), "ok");
    }

    #[test]
    fn degenerate_end_gets_minimum_duration() {
        let evs = segments_to_events(vec![seg(1000.0, 1000.0, "blip")], 0.0);
        assert_eq!(evs.len(), 1);
        assert_eq!(evs[0].end_ms, 1000.0 + MIN_CUE_MS);
    }

    #[test]
    fn unsorted_input_is_sorted() {
        let evs = segments_to_events(vec![seg(5000.0, 6000.0, "b"), seg(0.0, 1000.0, "a")], 0.0);
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].text(), "a");
        assert_eq!(evs[1].text(), "b");
    }

    #[test]
    fn empty_input_yields_no_events() {
        assert!(segments_to_events(Vec::new(), 0.0).is_empty());
    }
}
