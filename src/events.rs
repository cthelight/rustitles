/// One OCR'd placement inside a display set.
#[derive(Debug, Clone)]
pub struct ObjectText {
    pub text: String,
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
    pub confidence: f32,
}

/// A subtitle cue with a resolved time range.
#[derive(Debug, Clone)]
pub struct SubtitleEvent {
    pub start_ms: f64,
    pub end_ms: f64,
    pub objects: Vec<ObjectText>,
}

impl SubtitleEvent {
    /// Combined cue text: one line per object, top-to-bottom, left-to-right.
    pub fn text(&self) -> String {
        let mut objs: Vec<&ObjectText> = self
            .objects
            .iter()
            .filter(|o| !o.text.trim().is_empty())
            .collect();
        objs.sort_by_key(|o| (o.y, o.x));
        objs.iter()
            .map(|o| o.text.trim().to_string())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Minimal per-frame result produced before duration/merge pass.
pub struct Frame {
    pub start_ms: f64,
    pub objects: Vec<ObjectText>,
}

const MAX_GAP_FOR_NEXT_MS: f64 = 10_000.0;
const DEFAULT_DURATION_MS: f64 = 3_000.0;
const MERGE_GAP_MS: f64 = 1_500.0;

/// Derive durations from PTS gaps and merge consecutive duplicate cues.
/// `frames` must be sorted by start_ms and contain only non-empty frames.
/// A cue ends exactly when the next cue starts, so cues never overlap.
pub fn build_events(frames: Vec<Frame>) -> Vec<SubtitleEvent> {
    if frames.is_empty() {
        return Vec::new();
    }
    let mut events: Vec<SubtitleEvent> = Vec::with_capacity(frames.len());
    for (i, f) in frames.iter().enumerate() {
        let end = if i + 1 < frames.len() {
            let gap = frames[i + 1].start_ms - f.start_ms;
            if gap > MAX_GAP_FOR_NEXT_MS {
                f.start_ms + DEFAULT_DURATION_MS
            } else {
                frames[i + 1].start_ms
            }
        } else {
            f.start_ms + DEFAULT_DURATION_MS
        };
        events.push(SubtitleEvent {
            start_ms: f.start_ms,
            end_ms: end,
            objects: f.objects.clone(),
        });
    }

    let mut merged: Vec<SubtitleEvent> = Vec::with_capacity(events.len());
    for ev in events {
        if let Some(last) = merged.last_mut() {
            let a = last.text();
            let b = ev.text();
            if !a.is_empty() && a == b {
                let gap = ev.start_ms - last.end_ms;
                if gap < MERGE_GAP_MS {
                    last.end_ms = ev.end_ms.max(last.end_ms);
                    continue;
                }
            }
        }
        merged.push(ev);
    }
    merged
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(start_ms: f64, text: &str) -> Frame {
        Frame {
            start_ms,
            objects: vec![ObjectText {
                text: text.to_string(),
                x: 0,
                y: 0,
                width: 100,
                height: 20,
                confidence: 100.0,
            }],
        }
    }

    #[test]
    fn duration_from_next_pts() {
        let evs = build_events(vec![frame(0.0, "a"), frame(3000.0, "b")]);
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].start_ms, 0.0);
        assert_eq!(evs[0].end_ms, 3000.0);
        assert_eq!(evs[1].end_ms, 6000.0);
    }

    #[test]
    fn cue_end_clamped_to_next_start() {
        let evs = build_events(vec![frame(0.0, "a"), frame(300.0, "b")]);
        assert_eq!(evs[0].end_ms, 300.0);
        assert!(evs[0].end_ms <= evs[1].start_ms);
    }

    #[test]
    fn last_event_gets_default_duration() {
        let evs = build_events(vec![frame(1000.0, "only")]);
        assert_eq!(evs[0].end_ms, 4000.0);
    }

    #[test]
    fn consecutive_duplicates_merge() {
        let evs = build_events(vec![
            frame(0.0, "same"),
            frame(100.0, "same"),
            frame(200.0, "same"),
            frame(5000.0, "different"),
        ]);
        assert_eq!(evs.len(), 2);
        assert_eq!(evs[0].text(), "same");
        assert!(evs[0].end_ms >= 200.0);
        assert_eq!(evs[1].text(), "different");
    }

    #[test]
    fn duplicates_with_long_gap_stay_separate() {
        let evs = build_events(vec![frame(0.0, "same"), frame(30_000.0, "same")]);
        assert_eq!(evs.len(), 2);
    }

    #[test]
    fn multi_object_text_sorted_by_position() {
        let f = Frame {
            start_ms: 0.0,
            objects: vec![
                ObjectText {
                    text: "bottom".into(),
                    x: 0,
                    y: 900,
                    width: 100,
                    height: 20,
                    confidence: 100.0,
                },
                ObjectText {
                    text: "top".into(),
                    x: 50,
                    y: 100,
                    width: 100,
                    height: 20,
                    confidence: 100.0,
                },
            ],
        };
        let evs = build_events(vec![f]);
        assert_eq!(evs[0].text(), "top\nbottom");
    }

    #[test]
    fn empty_frames_yield_no_events() {
        assert!(build_events(Vec::new()).is_empty());
    }
}
