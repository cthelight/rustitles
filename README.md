# rustitles

Convert **Blu-ray PGS (bitmap) subtitles** in MKV / M2TS / SUP files into
text-based **SRT** or **ASS** subtitles.

PGS subtitles are pre-rendered images (palette-indexed bitmaps with RLE
compression). `rustitles` decodes them, runs OCR on each glyph object in
parallel, and emits properly-timed text subtitles.

## Why

- **Reads almost nothing from disk.** Extraction is cue-based (it jumps to
  subtitle cues, never decoding video). Converting a 73 GB 4K `Interstellar.mkv`
  reads **~0.06%** of the file (~42 MB) and produces the full 2-hour subtitle
  track in under a minute.
- **Fast OCR.** Objects are preprocessed (bounding-box crop, upscale, pad) and
  recognized in parallel across CPU cores with Tesseract. Results are cached,
  so re-runs are near-instant.

## Quick start

```sh
cargo build --release
./target/release/rustitles "movie.mkv" --list          # show PGS tracks
./target/release/rustitles "movie.mkv" -o subs.srt     # convert (auto track)
./target/release/rustitles "movie.mkv" -t 6 -f ass     # track 6 -> ASS
```

A full 73 GB MKV (track 5, 3946 subtitle frames) converts in ~77 s on 12 cores,
reading only 42.4 MB of the 73,246 MB file.

## Command-line reference

| Flag | Meaning |
| --- | --- |
| `INPUT` | Input file (MKV, M2TS/TS, or SUP) |
| `--list` | List PGS subtitle tracks and exit |
| `-t, --track N[,N...]` | Track number(s) to convert (default: auto-pick) |
| `-o, --output PATH` | Output file (default: `<input>.srt` / `<input>.ass`) |
| `-f, --format srt\|ass` | Output format (default: `srt`) |
| `-l, --lang CODE` | Tesseract language code, e.g. `eng`, `deu` (default: `eng`) |
| `--tessdata DIR` | Traineddata directory (default: auto, see below) |
| `--start MS` | Start time in milliseconds |
| `--end MS` | End time in milliseconds (exclusive) |
| `--workers N` | OCR worker threads (default: CPU count) |
| `--no-cache` | Disable the OCR result cache |
| `--min-confidence N` | Drop objects with confidence below N (0-100, default 0) |
| `--debug-dir DIR` | Dump rendered object PNGs (+ `_ocr.png`) for debugging |
| `--json` | Print I/O and OCR statistics as JSON |
| `-v, --verbose` | Verbose progress |

### Examples

```sh
# Only the first 10 minutes, English, with stats:
rustitles movie.mkv -t 5 --start 0 --end 600000 --json

# German subtitles to ASS, 8 workers, no cache:
rustitles movie.mkv -t 3 -l deu -f ass --workers 8 --no-cache
```

## How it works

```
 MKV/M2TS/SUP
      │  cue-based extraction (libpgs)  — reads <1% of the file
      ▼
 DisplaySet stream  (PTS + PCS/WDS/PDS/ODS segments)
      │
      ▼  decode: palette (PDS) + RLE object bitmaps (ODS)
 Rendered objects   (per-object ink mask + RGBA, on the video canvas)
      │
      ▼  preprocess: bbox crop → upscale (Lanczos) → pad
 Grayscale bitmaps  (dark glyphs on white)
      │
      ▼  parallel Tesseract OCR (thread pool, per-thread engine clone)
 Text per object    (PSM 7 single-line, fallback PSM 6 single-block)
      │
      ▼  event model: duration inference + de-duplication/merge
 SRT / ASS
```

Key design points:

- **Stateful renderer** keeps the latest palette definitions across display
  sets, because PGS defines a palette once and reuses it. A palette has up to
  **256** entries — one byte per pixel — so every palette index is resolved
  (a common bug is truncating the palette to 16 entries, which turns all the
  actual glyph pixels transparent).
- **Ink = palette opacity.** Subtitle glyphs are carried by the alpha channel,
  not luminance (white text has high luminance *and* is what we want). Using
  opacity as the ink mask works for any subtitle color.
- **Object-level OCR** (not whole-frame) — each glyph object is OCR'd
  independently, which is more robust than OCR'ing the whole subtitle window.
- **Cache** keyed by a CRC-32 of `(language, size, bitmap)` under
  `$XDG_CACHE_HOME/rustitles` (or `~/.cache/rustitles`).

### Tesseract data (tessdata)

The build compiles Tesseract (via `tesseract-rs`). At runtime the traineddata
directory is resolved in this order:

1. `--tessdata DIR`
2. `$TESSDATA_PREFIX`
3. `~/.tesseract-rs/tessdata` (populated at build time)
4. `/usr/share/tesseract/tessdata` (system package)

For languages other than English, ensure the matching `xxx.traineddata` is
present in the resolved directory.

## Building

```sh
cargo build --release
```

The release profile uses `lto = "thin"` and `codegen-units = 1`. The first
build compiles Tesseract and Leptonica (C/C++ toolchain required); subsequent
builds are fast.

```sh
cargo test          # unit + integration tests (synthetic PGS display sets)
cargo clippy --all-targets
```

## Project layout

```
src/
  main.rs        CLI + pipeline orchestration
  extract.rs     track listing + cue-based extraction wrapper
  render.rs      PGS decode -> rendered objects + OCR preprocessing
  ocr/
    mod.rs       OCR engine (cache + parallel thread pool)
    tesseract.rs Tesseract backend + tessdata resolution
  cache.rs       on-disk OCR result cache
  events.rs      event model: duration inference + merge/de-dup
  out/
    srt.rs       SRT writer
    ass.rs       ASS writer
tests/
  integration.rs synthetic display-set render + pipeline tests
```

## Roadmap

- **PaddleOCR backend.** Replace/augment Tesseract with a PaddleOCR/ONNX
  runtime backend for higher accuracy (especially on stylized or small
  glyphs). The `ocr` module is isolated behind a small interface, so a second
  backend can be added without touching the pipeline.
- Better handling of multi-line / overlapping objects and per-object ASS
  styling (outline, shadow, primary color) instead of position-only placement.
- Progress bar (replace the `-v` percentage output).
