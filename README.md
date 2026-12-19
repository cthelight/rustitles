# rustitles

Convert **Blu-ray PGS (bitmap) subtitles** in MKV / M2TS / SUP files into
text-based **SRT** or **ASS** subtitles — or, with `--speech`, transcribe an
input file's **audio track** into subtitles with Whisper.

PGS subtitles are pre-rendered images (palette-indexed bitmaps with RLE
compression). `rustitles` decodes them, runs OCR on each glyph object in
parallel, and emits properly-timed text subtitles.

## Why

- **Reads almost nothing from disk.** Extraction is cue-based (it jumps to
  subtitle cues, never decoding video). Converting a 73 GB 4K `Interstellar.mkv`
  reads **~0.06%** of the file (~42 MB) and produces the full 2-hour subtitle
  track in under a minute.
- **Fast OCR.** Objects are preprocessed (bounding-box crop, upscale, pad) and
  recognized in parallel across CPU cores with Tesseract.
- **Speech-to-text built in.** `--speech` decodes the audio track in-binary
  (symphonia) and transcribes it with whisper.cpp — no Python, no external
  services. ffmpeg is only used as a fallback for codecs symphonia lacks
  (AC-3/DTS/Opus/...) or for M2TS inputs.

## Quick start

```sh
cargo build --release
./target/release/rustitles "movie.mkv" --list          # show PGS tracks
./target/release/rustitles "movie.mkv" -o subs.srt     # convert (auto track)
./target/release/rustitles "movie.mkv" -t 6 -f ass     # track 6 -> ASS

# Speech-to-text instead of bitmap OCR:
./target/release/rustitles "movie.mkv" --speech --list # show audio tracks
./target/release/rustitles "movie.mkv" --speech -o speech.srt
```

A full 73 GB MKV (track 5, 3946 subtitle frames) converts in ~77 s on 12 cores,
reading only 42.4 MB of the 73,246 MB file.

## Command-line reference

| Flag | Meaning |
| --- | --- |
| `INPUT` | Input file (MKV, M2TS/TS, SUP, or an audio file with `--speech`) |
| `--list` | List subtitle tracks (audio tracks with `--speech`) and exit |
| `-t, --track N[,N...]` | Track number(s) to convert (default: auto-pick). With `--speech`: one audio track |
| `-o, --output PATH` | Output file (default: `<input>.srt` / `<input>.ass`) |
| `-f, --format srt\|ass` | Output format (default: `srt`) |
| `-l, --lang CODE` | Tesseract language code, e.g. `eng`, `deu` (default: from track). With `--speech`: whisper code, e.g. `en`, `de` |
| `--tessdata DIR` | Traineddata directory (default: auto, see below) |
| `--start MS` | Start time in milliseconds |
| `--end MS` | End time in milliseconds (exclusive) |
| `--workers N` | OCR worker threads (default: CPU count). With `--speech`: whisper inference threads |
| `--min-confidence N` | Drop objects with confidence below N (0-100, default 0) |
| `--debug-dir DIR` | Dump rendered object PNGs (+ `_ocr.png`) for debugging |
| `--json` | Print I/O and OCR statistics as JSON |
| `-v, --verbose` | Verbose progress |
| `--speech` | Transcribe the input's audio track (Whisper) instead of OCR'ing bitmap subtitles |
| `--model PATH` | Whisper GGML model file (default: auto-downloaded to the cache dir, see below) |
| `--model-size SIZE` | Model preset: `tiny`, `base`, `small`, `medium`, `large`, `turbo` (default: `base`) |
| `--beam N` | Beam search width (default: greedy); slower, slightly more accurate |
| `--asr-parallel K` | Decode VAD windows with K concurrent workers (default: auto). Each worker holds its own whisper state; model weights stay shared. Only with `--vad` |
| `--vad` | Voice-activity windowing: decode only speech spans. **Use for audio > ~10 min** — plain long-form decoding drifts (downloads a 0.9 MB model once) |
| `--list-gpus` | List the GPUs visible to the Vulkan backend and exit (`--features vulkan` builds) |
| `--no-gpu` | Force CPU inference with `--speech` (default: GPU when one is usable) |
| `--gpu-device N` | GPU device index for `--speech` (default: 0, see `--list-gpus`) |

### Examples

```sh
# Only the first 10 minutes, English, with stats:
rustitles movie.mkv -t 5 --start 0 --end 600000 --json

# German subtitles to ASS with 8 workers:
rustitles movie.mkv -t 3 -l deu -f ass --workers 8

# Transcribe the default audio track (downloads the base model once):
rustitles movie.mkv --speech -o speech.srt

# German audio, VAD on, centred ASS, second audio track:
rustitles movie.mkv --speech -t 2 -l deu --vad -f ass

# Movie-length audio: VAD keeps timestamps accurate, turbo model for quality:
rustitles movie.mkv --speech --vad --model-size turbo -o speech.srt

# A standalone audio file:
rustitles interview.m4a --speech -l en
```

## Speech-to-text (`--speech`)

`--speech` bypasses the bitmap pipeline entirely: it decodes one audio track
to 16 kHz mono and runs it through [whisper.cpp](https://github.com/ggml-org/whisper.cpp),
emitting SRT or centred ASS cues.

```
 MKV / M2TS / WAV / FLAC / MP3 / M4A / OGG ...
       │
       ▼  audio demux + decode
       │   MKV & plain audio files: symphonia (in-binary, pure Rust)
       │   AC-3/E-AC-3/DTS/TrueHD/Opus or M2TS: ffmpeg subprocess fallback
       ▼  downmix to mono + windowed-sinc resample to 16 kHz
 f32 samples  (trimmed in memory to --start/--end)
       │
       ▼  whisper.cpp inference (bundled, static build)
        │   --vad: speech spans decoded in <= 30 s windows (no drift)
 Utterance segments (start/end ms + text)
       │
       ▼  one cue per segment, dedupe repeats, clamp overlaps
 SRT / ASS
```

- **Track selection** mirrors the subtitle flow: the default-flagged track,
  or the only one; pass `--track` when a file has several (one track per run).
- **Language**: `--lang` (whisper codes: `en`, `de`, `ja`, ...) or the track's
  own language when omitted; anything Whisper doesn't know is auto-detected.
- **Models** are resolved as: `--model PATH` → `--model-size` preset
  (`tiny`/`base`/`small`/`medium`/`large`/`turbo`; `turbo` = large-v3-turbo,
  near-large quality at ~half the size) → cache dir
  (`$XDG_CACHE_HOME/rustitles/models`, else `~/.cache/rustitles/models`) →
  auto-download from the official whisper.cpp repo. The default is
  `ggml-base.en.bin` for English and `ggml-base.bin` otherwise (~145 MB).
- **Timing on long audio**: whisper drifts when decoding many minutes in one
  pass (measured: up to +10 s by the end of a 25-minute episode). `--vad`
  detects speech spans and decodes them in ≤30 s windows, which keeps
  timestamps accurate and skips silence; use it for anything over ~10
  minutes. It fetches the 0.9 MB Silero VAD model once.
- **Decoding** defaults to greedy; `--beam N` switches to beam search
  (more accurate, roughly linear in N).
- **Throughput**: VAD windows decode independently, so `--asr-parallel K`
  spreads them over K worker threads (auto by default: the `--workers`
  budget split so each worker keeps ≥ 4 threads). Whisper decoding is
  memory-bandwidth-bound, so scaling saturates well below core count —
  measured on a 12-thread laptop, 5 min of audio: 92 s (1 thread) →
  28 s (8 threads) → 27 s (12), and VAD windowing at 2 workers × 4
  threads was the fastest config (21 s). **Never set `--workers` above
  the logical core count**: ggml's threads spin-wait, and oversubscription
  thrashes catastrophically (measured: 16 threads on 12 CPUs ran >20x
  slower than 8). Budgets above the core count are clamped automatically.
  Quantized model variants (`--model` with a `q5_0`/`q8_0` checkpoint)
  cut bandwidth per token and help further. Note: ggml's parallel
  reductions aren't bit-reproducible, so borderline words can differ
  between runs with different `--workers`/`--asr-parallel` values
  (measured on a 25-min episode: 3 of 478 cues, quality unchanged).
- **GPU (Vulkan)**: builds with `--features vulkan` run the whisper model on
  any Vulkan-capable GPU (NVIDIA/AMD/Intel — no CUDA toolkit needed). Device
  choice is automatic with graceful degradation: when no GPU is visible, the
  driver is unusable, or free VRAM is below roughly the model size plus
  working memory (compute graph, KV cache), it logs why and runs on CPU.
  `--no-gpu` forces CPU, `--gpu-device N` picks among several GPUs, and
  `--list-gpus` shows what is visible with free/total memory. On discrete
  GPUs, `medium` and larger are typically several times faster than CPU
  (CPU decoding is memory-bandwidth-bound); on integrated GPUs sharing
  system RAM the win is more modest (measured on a Ryzen iGPU with the
  base model: ~2.2x). The VAD model always runs on CPU (it
  is 0.9 MB), and VAD windows decode with a single worker by default on the
  GPU — concurrent windows serialize on the one device anyway, so extra
  workers would only duplicate buffers. Like the thread-count effect
  above, GPU and CPU decoding are not bit-identical (different reduction
  orders): borderline words, timestamps and segment splits can differ
  slightly between backends. Note: a `--features vulkan` binary
  links the Vulkan loader and will not start on systems without
  `libvulkan.so.1` — hence the opt-in build.
- **ffmpeg** is optional: only needed for codecs symphonia doesn't decode
  (typical movie tracks like AC-3/E-AC-3/DTS) and for M2TS/TS inputs. When
  used, it is piped raw 16 kHz mono float audio over stdout — never
  re-encoding to intermediate files.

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
build compiles Tesseract, Leptonica, and whisper.cpp (C/C++ toolchain and
CMake required); subsequent builds are fast. whisper-rs-sys generates the
whisper.cpp FFI bindings with bindgen at build time, which needs
**libclang**: Fedora `clang-libs`, Debian/Ubuntu `libclang-dev`, Arch
`clang`. The first build also downloads the Tesseract/Leptonica sources
and the English/Turkish tessdata files, so it needs network access.

On a bare Fedora install:

```sh
sudo dnf install rust cargo gcc gcc-c++ cmake clang-libs
# plus these for the Vulkan build (--features vulkan):
sudo dnf install glslc vulkan-headers vulkan-loader-devel
```

```sh
cargo test          # unit + integration tests (synthetic PGS display sets)
cargo clippy --all-targets
```

### GPU (Vulkan) build

```sh
cargo build --release --features vulkan   # or: make vulkan
```

The default build is CPU-only and fully portable. The `vulkan` feature
statically links ggml's Vulkan backend into the bundled whisper.cpp and
compiles its compute shaders to SPIR-V at build time, so the build machine
additionally needs:

- **Vulkan headers + loader (dev)**: Fedora `vulkan-headers vulkan-loader-devel`,
  Debian/Ubuntu `libvulkan-dev`, Arch `vulkan-icd-loader` (+ headers via
  `vulkan-headers`), Windows: a [Vulkan SDK](https://vulkan.lunarg.com/) with
  `VULKAN_SDK` set.
- **`glslc`** (shader compiler): packaged on Fedora/Debian/Ubuntu/Arch as
  `glslc`. ggml's cmake requires exactly those two up front
  (`find_package(Vulkan COMPONENTS glslc REQUIRED)`) and the build links the
  loader. Nothing else is needed: `spirv-tools` is not referenced by ggml at
  all, and `clang-devel` is overkill — `clang-libs` alone suffices for
  bindgen (verified on Fedora 44).

The resulting binary needs the Vulkan **loader** (`libvulkan.so.1`) at
runtime but no GPU-specific libraries; machines without it should use the
default build. On macOS, Vulkan runs through MoltenVK — the `metal` feature
of `whisper-rs` is the more native option there.

`make vulkan` builds into its own target directory (`target/vulkan/`) so
the CPU and GPU flavours stay cached side by side (flipping cargo features
in a shared target dir recompiles whisper.cpp every time), and
`make install-vulkan` installs the GPU binary to `$(PREFIX)/bin/rustitles`
— same name and path as the CPU install, so it replaces it; pick the
flavour you want on `$PATH`.

**Troubleshooting**: if the vulkan build fails with `E0432: unresolved
imports whisper_rs_sys::ggml_backend_vk_*`, the FFI bindings were
generated *without* Vulkan support: whisper-rs-sys silently falls back to
its bundled CPU-only bindings whenever bindgen cannot run (e.g.
`clang-libs` missing) and caches the result — and since its build script
only watches `wrapper.h`, installing the missing packages afterwards does
not invalidate that cache. Install the dependencies, force the bindings to
regenerate, and rebuild:

```sh
# quick: regenerate just the two whisper crates (mind the target dir!)
CARGO_TARGET_DIR=target/vulkan cargo clean -p whisper-rs-sys -p whisper-rs
make vulkan

# definitive: wipe every cached artefact and rebuild from scratch
rm -rf target   # covers target/ and target/vulkan/
make vulkan
```

Partial deletions are not enough: cargo keeps the fingerprints and rlibs in
`.fingerprint/` and `deps/` separately from `build/`, so removing just the
build directory leaves whisper-rs-sys "fresh" and the stale CPU-only
bindings in place. The full wipe is what actually resolved this on a real
machine.

If it still fails, the real bindgen error is printed during the build as
a `cargo:warning` ("Unable to generate bindings: ...") — capture it with
`make vulkan 2>&1 | tee build.log` and grep for it.

## Project layout

```
src/
  main.rs        CLI + pipeline orchestration
  extract.rs     track listing + cue-based extraction wrapper
  render.rs      PGS decode -> rendered objects + OCR preprocessing
  ocr/
    mod.rs       OCR engine (parallel thread pool)
    tesseract.rs Tesseract backend + tessdata resolution
  audio/
    mod.rs       audio track discovery/selection + symphonia decode loop
    resample.rs  stateful windowed-sinc resampler to 16 kHz mono
    ffmpeg.rs    ffmpeg subprocess fallback (decode + track probing)
  asr/
    mod.rs       ASR segments -> subtitle events (1:1 cues, dedupe/clamp)
    whisper.rs   whisper.cpp engine, model/VAD resolution + download
  mkvpull.rs     MKV metadata (subtitle + audio tracks) and block pulling
  events.rs      event model: duration inference + merge/de-dup
  out/
    srt.rs       SRT writer
    ass.rs       ASS writer (positioned PGS layout / centred ASR layout)
tests/
  integration.rs synthetic display-set render + pipeline tests
  audio.rs       ffmpeg-made MKV/M2TS/WAV decode tests + e2e transcription
```

## Roadmap

- **PaddleOCR backend.** Replace/augment Tesseract with a PaddleOCR/ONNX
  runtime backend for higher accuracy (especially on stylized or small
  glyphs). The `ocr` module is isolated behind a small interface, so a second
  backend can be added without touching the pipeline.
- Better handling of multi-line / overlapping objects and per-object ASS
  styling (outline, shadow, primary color) instead of position-only placement.
- Progress bar (replace the `-v` percentage output).
