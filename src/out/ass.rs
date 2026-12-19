use std::fmt::Write as _;
use std::path::Path;

use anyhow::Result;

use crate::events::SubtitleEvent;

pub fn format_ass_time(ms: f64) -> String {
    let ms = ms.max(0.0).round() as u64;
    let h = ms / 3_600_000;
    let m = (ms % 3_600_000) / 60_000;
    let s = (ms % 60_000) / 1000;
    let cs = (ms % 1000) / 10;
    format!("{h}:{m:02}:{s:02}.{cs:02}")
}

fn escape_ass(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '{' => out.push_str("\\{"),
            '}' => out.push_str("\\}"),
            '\n' => out.push_str("\\N"),
            _ => out.push(c),
        }
    }
    out
}

/// Dialogue placement strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Layout {
    /// Bitmap subtitles: place every OCR'd object at its original screen
    /// position (`\pos` + top-left alignment).
    #[default]
    Positioned,
    /// Speech-to-text: one cue per event, centred at the bottom of the
    /// screen with a PlayResY-relative font size (no `\pos`).
    Centred,
}

/// A readable font size for a PlayResY of 1080, scaled to `rh`.
fn centred_font_size(rh: u16) -> u32 {
    ((rh as u32) * 48 / 1080).max(12)
}

pub fn render_ass(
    events: &[SubtitleEvent],
    play_res: (u16, u16),
    layout: Layout,
) -> (String, usize) {
    let (rw, rh) = if play_res.0 == 0 || play_res.1 == 0 {
        (1920, 1080)
    } else {
        play_res
    };
    let style_fs = match layout {
        Layout::Positioned => 48,
        Layout::Centred => centred_font_size(rh),
    };
    // Alignment 7 = top-left (matches \pos semantics), 2 = bottom-centre.
    let alignment = match layout {
        Layout::Positioned => 7,
        Layout::Centred => 2,
    };
    let mut out = String::new();
    let mut cues = 0usize;
    let _ = write!(
        out,
        "[Script Info]\nTitle: Rustitles\nScriptType: v4.00+\nPlayResX: {rw}\nPlayResY: {rh}\nWrapStyle: 0\nScaledBorderAndShadow: yes\n\n"
    );
    let _ = write!(
        out,
        "[V4+ Styles]\nFormat: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\nStyle: Default,Arial,{style_fs},&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,{alignment},10,10,10,1\n\n"
    );
    let _ = write!(
        out,
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    );
    for ev in events {
        let mut wrote = false;
        for o in ev.objects.iter().filter(|o| !o.text.trim().is_empty()) {
            let text = o.text.trim();
            // Positioned objects carry their own font size and screen
            // position; centred cues use plain style defaults.
            let tags = match layout {
                // The object's height spans all its lines; ASS font size is
                // per-line, so divide (floor, min 12 to stay readable).
                Layout::Positioned => {
                    let lines = text.lines().filter(|l| !l.trim().is_empty()).count().max(1);
                    let fs = (o.height as u32 / lines as u32).max(12);
                    format!("{{\\fs{fs}\\pos({},{})}}", o.x, o.y)
                }
                Layout::Centred => String::new(),
            };
            let _ = writeln!(
                out,
                "Dialogue: 0,{},{},Default,,0,0,0,,{tags}{}",
                format_ass_time(ev.start_ms),
                format_ass_time(ev.end_ms),
                escape_ass(text)
            );
            wrote = true;
        }
        if wrote {
            cues += 1;
        }
    }
    (out, cues)
}

pub fn write_ass(
    events: &[SubtitleEvent],
    play_res: (u16, u16),
    layout: Layout,
    path: &Path,
) -> Result<usize> {
    let (content, cues) = render_ass(events, play_res, layout);
    std::fs::write(path, &content)?;
    Ok(cues)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::events::ObjectText;

    fn ev(start: f64, end: f64, text: &str, x: u16, y: u16, h: u16) -> SubtitleEvent {
        SubtitleEvent {
            start_ms: start,
            end_ms: end,
            objects: vec![ObjectText {
                text: text.into(),
                x,
                y,
                width: 200,
                height: h,
                confidence: 100.0,
            }],
        }
    }

    #[test]
    fn ass_time_format() {
        assert_eq!(format_ass_time(0.0), "0:00:00.00");
        assert_eq!(format_ass_time(3_661_500.0), "1:01:01.50");
    }

    #[test]
    fn ass_golden() {
        let (ass, cues) = render_ass(
            &[ev(1000.0, 4000.0, "Hello", 100, 900, 40)],
            (1920, 1080),
            Layout::Positioned,
        );
        assert_eq!(cues, 1);
        assert!(ass.contains("PlayResX: 1920"));
        assert!(ass.contains("PlayResY: 1080"));
        // Top-left alignment so \pos(x,y) matches the PGS object's top-left corner.
        assert!(ass.contains("Style: Default,Arial,48,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,7,10,10,10,1"));
        assert!(ass.contains(
            "Dialogue: 0,0:00:01.00,0:00:04.00,Default,,0,0,0,,{\\fs40\\pos(100,900)}Hello"
        ));
    }

    #[test]
    fn ass_centred_layout() {
        let (ass, cues) = render_ass(
            &[ev(0.0, 1000.0, "spoken words", 0, 0, 0)],
            (1920, 1080),
            Layout::Centred,
        );
        assert_eq!(cues, 1);
        // Bottom-centre alignment, no \pos/\fs overrides.
        assert!(ass.contains(",1,2,0,2,10,10,10,1"));
        // Font size scales with PlayResY: 1080*48/1080 = 48.
        assert!(ass.contains("Style: Default,Arial,48,"));
        assert!(
            ass.contains("Dialogue: 0,0:00:00.00,0:00:01.00,Default,,0,0,0,,spoken words"),
            "{ass}"
        );
        // A 720p output shrinks the font proportionally.
        let (ass720, _) = render_ass(
            &[ev(0.0, 1000.0, "x", 0, 0, 0)],
            (1280, 720),
            Layout::Centred,
        );
        assert!(ass720.contains("Style: Default,Arial,32,"));
    }

    #[test]
    fn ass_escapes_braces() {
        let (ass, _) = render_ass(
            &[ev(0.0, 1000.0, "a{b}c\\d", 0, 0, 20)],
            (1920, 1080),
            Layout::Positioned,
        );
        assert!(ass.contains("a\\{b\\}c\\\\d"));
    }

    #[test]
    fn ass_multiline_becomes_hard_break() {
        let (ass, cues) = render_ass(
            &[ev(0.0, 1000.0, "line one\nline two", 0, 0, 20)],
            (1920, 1080),
            Layout::Positioned,
        );
        // 20px object over 2 lines -> 10px per line, floored at 12.
        assert!(ass.contains("{\\fs12\\pos(0,0)}line one\\Nline two"));
        assert_eq!(cues, 1);
        assert_eq!(
            ass.lines().filter(|l| l.starts_with("Dialogue:")).count(),
            1
        );
    }

    #[test]
    fn ass_font_size_is_per_line() {
        let (ass, _) = render_ass(
            &[ev(0.0, 1000.0, "line one\nline two", 0, 0, 80)],
            (1920, 1080),
            Layout::Positioned,
        );
        assert!(ass.contains("{\\fs40\\pos(0,0)}line one\\Nline two"));

        let (ass, _) = render_ass(
            &[ev(0.0, 1000.0, "one line", 0, 0, 80)],
            (1920, 1080),
            Layout::Positioned,
        );
        assert!(ass.contains("{\\fs80\\pos(0,0)}one line"));
    }

    #[test]
    fn ass_empty_event_yields_no_cue() {
        let mut e = ev(0.0, 1000.0, "   ", 0, 0, 20);
        e.objects[0].text = "   ".into();
        let (ass, cues) = render_ass(&[e], (1920, 1080), Layout::Positioned);
        assert_eq!(cues, 0);
        assert!(!ass.contains("Dialogue:"));
    }
}
