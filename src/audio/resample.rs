//! Sample-rate conversion for ASR input.
//!
//! Whisper expects 16 kHz mono float samples, while container audio is
//! typically 44.1/48 kHz (sometimes 8 kHz) with 1–8 channels. This module
//! provides a streaming windowed-sinc resampler: every output sample is the
//! dot product of a short FIR kernel evaluated at a fractional input
//! position, with the kernels precomputed into a phase lookup table.
//!
//! The kernel cutoff scales with `min(1, dst/src)`, so decimation (48k→16k)
//! gets proper anti-alias filtering while interpolation (8k→16k) passes the
//! full source band. Each table row is normalized to unit DC gain.

/// The sample rate whisper.cpp expects.
pub const TARGET_RATE: u32 = 16_000;

/// FIR taps per side of the kernel center.
const TAPS_PER_SIDE: usize = 8;
const TAPS: usize = 2 * TAPS_PER_SIDE + 1;
/// Fractional-position resolution of the kernel table.
const PHASES: usize = 512;

/// Streaming resampler to [`TARGET_RATE`] (or any other rate).
///
/// Feed decoded audio with [`Resampler::process`] (any chunk sizes, any
/// number of calls — the fractional filter position carries over), then
/// call [`Resampler::finish`] once at end of stream to flush the tail.
pub struct Resampler {
    /// Input samples per output sample.
    step: f64,
    /// `PHASES * TAPS` kernel table, row `p` for fractional position
    /// `p / PHASES`.
    lut: Vec<f64>,
    /// Input position (relative to `buf[0]`) of the next output sample.
    pos: f64,
    /// Not-yet-consumed input tail (the filter window straddles chunks).
    buf: Vec<f32>,
}

impl Resampler {
    /// Resampler from `src_rate` to [`TARGET_RATE`].
    pub fn new(src_rate: u32) -> Self {
        Self::with_rates(src_rate, TARGET_RATE)
    }

    /// Resampler between arbitrary rates (test/edge cases).
    pub fn with_rates(src_rate: u32, dst_rate: u32) -> Self {
        assert!(src_rate > 0 && dst_rate > 0);
        let step = src_rate as f64 / dst_rate as f64;
        // Cutoff relative to the source Nyquist: decimation band-limits to
        // dst/2, interpolation keeps the whole source band.
        let cutoff = (dst_rate as f64 / src_rate as f64).min(1.0);

        let mut lut = vec![0.0; PHASES * TAPS];
        for p in 0..PHASES {
            let frac = p as f64 / PHASES as f64;
            let mut row = [0.0f64; TAPS];
            let mut sum = 0.0;
            for (j, slot) in row.iter_mut().enumerate() {
                // Offset of tap j from the (fractional) sample position,
                // in input samples.
                let u = j as f64 - TAPS_PER_SIDE as f64 - frac;
                let x = cutoff * u;
                let sinc = if x == 0.0 {
                    1.0
                } else {
                    let pix = std::f64::consts::PI * x;
                    pix.sin() / pix
                };
                // Hann window over the full tap span.
                let win = 0.5
                    * (1.0
                        - (2.0 * std::f64::consts::PI * (u + TAPS_PER_SIDE as f64)
                            / (TAPS as f64 - 1.0))
                            .cos());
                let v = sinc * win;
                *slot = v;
                sum += v;
            }
            // Unit DC gain per phase (also fixes window edge effects).
            let scale = if sum.abs() > 1e-9 { 1.0 / sum } else { 0.0 };
            for (j, slot) in row.iter().enumerate() {
                lut[p * TAPS + j] = slot * scale;
            }
            if sum.abs() <= 1e-9 {
                lut[p * TAPS + TAPS_PER_SIDE] = 1.0;
            }
        }

        Self {
            step,
            lut,
            pos: 0.0,
            buf: Vec::new(),
        }
    }

    /// Feed one chunk of input samples, appending resampled output.
    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        self.buf.extend_from_slice(input);
        loop {
            let i0 = self.pos.floor() as i64;
            // Need the full right half of the window inside `buf`.
            if i0 + TAPS_PER_SIDE as i64 > self.buf.len() as i64 - 1 {
                break;
            }
            let frac = self.pos - i0 as f64;
            let pi = ((frac * PHASES as f64) as usize).min(PHASES - 1);
            let row = &self.lut[pi * TAPS..pi * TAPS + TAPS];
            // At the very start of the stream the window reaches left of
            // the buffer; zero-pad those taps.
            let first = (TAPS_PER_SIDE as i64 - i0).max(0) as usize;
            let base = (i0 - TAPS_PER_SIDE as i64 + first as i64) as usize;
            let acc = row[first..]
                .iter()
                .enumerate()
                .map(|(k, &w)| self.buf[base + k] as f64 * w)
                .sum::<f64>();
            out.push(acc as f32);
            self.pos += self.step;
        }
        // Drop input no future output window can reference anymore.
        let consumed = (self.pos.floor() as i64 - TAPS_PER_SIDE as i64)
            .max(0)
            .min(self.buf.len() as i64) as usize;
        if consumed > 0 {
            self.buf.drain(..consumed);
            self.pos -= consumed as f64;
        }
    }

    /// Flush: emit the outputs whose centers still lie inside the input,
    /// replicating edge samples for out-of-range taps. Call once at EOF.
    pub fn finish(&mut self, out: &mut Vec<f32>) {
        let last = self.buf.len() as i64 - 1;
        while (self.pos.floor() as i64) <= last {
            let i0 = self.pos.floor() as i64;
            let frac = self.pos - i0 as f64;
            let pi = ((frac * PHASES as f64) as usize).min(PHASES - 1);
            let mut acc = 0.0;
            for j in 0..TAPS {
                let idx = (i0 - TAPS_PER_SIDE as i64 + j as i64).clamp(0, last);
                acc += self.buf[idx as usize] as f64 * self.lut[pi * TAPS + j];
            }
            out.push(acc as f32);
            self.pos += self.step;
        }
        self.buf.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(rate: u32, freq: f64, secs: f64) -> Vec<f32> {
        let n = (rate as f64 * secs) as usize;
        (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin() as f32)
            .collect()
    }

    /// Approximate amplitude of `freq` in `samples` via a direct DFT at that
    /// frequency (Goertzel with non-integer k).
    fn amplitude(samples: &[f32], rate: u32, freq: f64) -> f64 {
        let n = samples.len() as f64;
        let k = freq * n / rate as f64;
        let w = 2.0 * std::f64::consts::PI * k / n;
        let coeff = 2.0 * w.cos();
        let (mut s1, mut s2) = (0.0, 0.0);
        for &x in samples {
            let s0 = x as f64 + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        ((s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0).sqrt()) * 2.0 / n
    }

    fn resample_all(input: &[f32], src: u32, dst: u32) -> Vec<f32> {
        let mut r = Resampler::with_rates(src, dst);
        let mut out = Vec::new();
        r.process(input, &mut out);
        r.finish(&mut out);
        out
    }

    #[test]
    fn downsample_keeps_frequency_and_length() {
        let input = sine(48_000, 440.0, 1.0);
        let out = resample_all(&input, 48_000, 16_000);
        // 1 s at 16 kHz, ±0.5% (kernel tail at both ends).
        assert!(
            (out.len() as i64 - 16_000).abs() < 80,
            "len {} not ~16000",
            out.len()
        );
        let mid = &out[out.len() / 4..out.len() * 3 / 4];
        let a440 = amplitude(mid, 16_000, 440.0);
        let a_alias = amplitude(mid, 16_000, 1_500.0);
        assert!(a440 > 0.7 && a440 < 1.3, "440 Hz amplitude {a440}");
        assert!(
            a440 > a_alias * 20.0,
            "440 Hz ({a440}) should dominate 1500 Hz ({a_alias})"
        );
    }

    #[test]
    fn dc_gain_is_unit() {
        let input = vec![0.25f32; 48_000];
        let out = resample_all(&input, 48_000, 16_000);
        let mid = &out[out.len() / 4..out.len() * 3 / 4];
        let mean = mid.iter().sum::<f32>() / mid.len() as f32;
        assert!((mean - 0.25).abs() < 0.01, "DC mean {mean}");
    }

    #[test]
    fn upsample_length_and_frequency() {
        let input = sine(8_000, 1_000.0, 0.5);
        let out = resample_all(&input, 8_000, 16_000);
        assert!((out.len() as i64 - 8_000).abs() < 60, "len {}", out.len());
        let mid = &out[out.len() / 4..out.len() * 3 / 4];
        let a1000 = amplitude(mid, 16_000, 1_000.0);
        assert!(a1000 > 0.7 && a1000 < 1.3, "1 kHz amplitude {a1000}");
    }

    #[test]
    fn same_rate_is_transparent() {
        let input = sine(16_000, 997.0, 0.25);
        let out = resample_all(&input, 16_000, 16_000);
        assert!((out.len() as i64 - input.len() as i64).abs() <= 2);
        let n = out.len().min(input.len());
        // Skip the zero-padded first few samples.
        let diff = out[16..n]
            .iter()
            .zip(&input[16..n])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 0.02, "max diff {diff}");
    }

    #[test]
    fn chunked_equals_whole_stream() {
        let input = sine(48_000, 440.0, 0.3);
        let whole = resample_all(&input, 48_000, 16_000);

        let mut r = Resampler::new(48_000);
        let mut chunked = Vec::new();
        let mut off = 0;
        let sizes = [1_013, 7, 4_096, 33, 20_001];
        let mut i = 0;
        while off < input.len() {
            let n = sizes[i % sizes.len()].min(input.len() - off);
            r.process(&input[off..off + n], &mut chunked);
            off += n;
            i += 1;
        }
        r.finish(&mut chunked);

        assert_eq!(chunked.len(), whole.len());
        let diff = chunked
            .iter()
            .zip(&whole)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff < 1e-3, "chunked vs whole max diff {diff}");
    }
}
