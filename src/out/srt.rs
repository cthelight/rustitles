use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;

use crate::events::SubtitleEvent;

pub fn format_srt_time(ms: f64) -> String {
    let ms = ms.max(0.0).round() as u64;
    let h = ms / 3_600_000;
    let m = (ms % 3_600_000) / 60_000;
    let s = (ms % 60_000) / 1000;
    let millis = ms % 1000;
    format!("{:02}:{:02}:{:02},{:03}", h, m, s, millis)
}

pub fn render_srt(events: &[SubtitleEvent]) -> (String, usize) {
    let mut out = String::new();
    let mut idx = 0usize;
    for ev in events {
        let text = ev.text();
        if text.is_empty() {
            continue;
        }
        idx += 1;
        let _ = writeln!(out, "{idx}");
        let _ = writeln!(
            out,
            "{} --> {}",
            format_srt_time(ev.start_ms),
            format_srt_time(ev.end_ms)
        );
        let _ = writeln!(out, "{text}");
        let _ = writeln!(out);
    }
    (out, idx)
}

pub fn write_srt(events: &[SubtitleEvent], path: &Path) -> Result<usize> {
    let (content, cues) = render_srt(events);
    std::fs::write(path, &content)?;
    Ok(cues)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::ObjectText;

    fn ev(start: f64, end: f64, text: &str) -> SubtitleEvent {
        SubtitleEvent {
            start_ms: start,
            end_ms: end,
            objects: vec![ObjectText {
                text: text.into(),
                x: 10,
                y: 20,
                width: 100,
                height: 30,
                confidence: 100.0,
            }],
        }
    }

    #[test]
    fn time_format() {
        assert_eq!(format_srt_time(0.0), "00:00:00,000");
        assert_eq!(format_srt_time(3_661_500.0), "01:01:01,500");
        assert_eq!(format_srt_time(59_999.4), "00:00:59,999");
        assert_eq!(format_srt_time(59_999.6), "00:01:00,000");
    }

    #[test]
    fn srt_golden() {
        let (srt, cues) = render_srt(&[
            ev(1000.0, 4000.0, "Hello"),
            ev(4500.0, 8000.0, "Line one\nLine two"),
        ]);
        assert_eq!(cues, 2);
        assert_eq!(
            srt,
            "1\n00:00:01,000 --> 00:00:04,000\nHello\n\n\
             2\n00:00:04,500 --> 00:00:08,000\nLine one\nLine two\n\n"
        );
    }

    #[test]
    fn srt_skips_empty() {
        let mut e = ev(1000.0, 4000.0, "");
        e.objects[0].text = "   ".into();
        let (srt, cues) = render_srt(&[e, ev(5000.0, 8000.0, "Only")]);
        assert_eq!(cues, 1);
        assert!(srt.starts_with("1\n00:00:05,000"));
    }
}
