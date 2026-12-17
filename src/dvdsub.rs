//! DVD-Video subpicture (SPU) decoder — the payload of `S_VOBSUB` MKV
//! tracks (the codec ID MakeMKV writes when ripping DVD subtitles).
//!
//! Each Matroska block holds one SPU packet: a small command list
//! (alpha, region, RLE data offsets, …) followed by run-length-encoded
//! bitmap fields. The packet layout and RLE codes follow the DVD-Video
//! subpicture stream as decoded by FFmpeg's `dvdsub` decoder
//! (libavcodec/dvdsubdec.c) and the Matroska codec specification
//! (draft-ietf-cellar-codec, S_VOBSUB).
//!
//! Unlike PGS there are no glyph objects: a subpicture is one rectangular
//! region of the video canvas, so OCR runs on the whole region (the OCR
//! backend's line-band detection picks the page-segmentation mode).

use crate::render::{RenderedObject, RenderedSet};

/// "Fill rest of line" run code (FFmpeg's `INT_MAX`).
const FILL: i32 = i32::MAX;

/// A decoded DVD subpicture, ready for OCR.
#[derive(Debug, Clone)]
pub struct DvdSubPicture {
    /// Presentation time in milliseconds (from the MKV block timestamp).
    pub pts_ms: f64,
    /// Canvas the subpicture is placed on (from the track's CodecPrivate,
    /// default 720x480).
    pub video_width: u16,
    pub video_height: u16,
    /// Placement of the subpicture region on the canvas.
    pub x: u16,
    pub y: u16,
    pub width: u16,
    pub height: u16,
    /// Opacity mask (`width * height` bytes): 0 = transparent background,
    /// 255 = opaque glyph. Same convention as PGS ink — the alpha channel
    /// carries the text, not the color.
    pub ink: Vec<u8>,
    /// DVD menu subpicture (command 0x00): menu graphics rather than a
    /// subtitle. The pipeline skips these.
    pub is_menu: bool,
}

impl DvdSubPicture {
    /// Wrap as a single-object [`RenderedSet`] so the shared render/OCR
    /// pipeline can process it like a PGS display set.
    pub fn rendered_set(&self) -> RenderedSet {
        RenderedSet {
            video_width: self.video_width,
            video_height: self.video_height,
            objects: vec![RenderedObject {
                object_id: 0,
                x: self.x,
                y: self.y,
                crop_x: 0,
                crop_y: 0,
                width: self.width,
                height: self.height,
                ink: self.ink.clone(),
                rgba: None,
            }],
        }
    }
}

/// Extract the canvas size from an `S_VOBSUB` CodecPrivate.
///
/// MakeMKV copies the .idx `size: WxH` line (plus the palette) into the
/// track's CodecPrivate. Defaults to 720x480 (NTSC) when absent or
/// unparseable.
pub fn codec_private_video_size(data: &[u8]) -> (u16, u16) {
    let text = String::from_utf8_lossy(data);
    for line in text.lines() {
        let Some(rest) = line.trim().strip_prefix("size:") else {
            continue;
        };
        let mut parts = rest.trim().split(['x', 'X']);
        if let (Some(w), Some(h)) = (parts.next(), parts.next()) {
            if let (Ok(w), Ok(h)) = (w.trim().parse::<u16>(), h.trim().parse::<u16>()) {
                if w > 0 && h > 0 {
                    return (w, h);
                }
            }
        }
    }
    (720, 480)
}

/// Decodes the SPU packets of one VobSub track, in presentation order.
///
/// FFmpeg's `dvdsub` decoder keeps the alpha tables as decoder state that
/// persists across packets (a stream may set the opacity once and reuse it
/// for later subpictures), so this type does the same: create one decoder
/// per track and feed it blocks in order. Everything else (region, RLE
/// offsets, menu flag, HD mode) is per-packet.
pub struct DvdSubDecoder {
    video: (u16, u16),
    /// Per-color-index opacity, 4-bit values (command 0x04).
    alpha4: [u8; 4],
    /// Per-palette-entry opacity for HD packets (command 0x84).
    alpha256: [u8; 256],
}

impl DvdSubDecoder {
    pub fn new(video: (u16, u16)) -> Self {
        Self {
            video,
            alpha4: [0; 4],
            alpha256: [0; 256],
        }
    }

    /// Decode one SPU packet (the payload of an `S_VOBSUB` MKV block).
    ///
    /// `video` is the canvas size given at construction. Returns `Ok(None)`
    /// for packets that carry no renderable subpicture (normal — e.g. pure
    /// timing commands); `Err` for malformed packets. When a packet holds
    /// several command entries the last one with a bitmap wins (FFmpeg
    /// semantics).
    pub fn decode(&mut self, data: &[u8], pts_ms: f64) -> Result<Option<DvdSubPicture>, String> {
        if data.len() < 10 {
            return Err(format!("SPU packet too small ({} bytes)", data.len()));
        }

        // Header. SD packets: 16-bit packet size + 16-bit command position.
        // HD packets (first two bytes zero): 32-bit size + 32-bit position.
        let (big, mut cmd_pos) = if data[0] == 0 && data[1] == 0 {
            let cmd = u32::from_be_bytes(data[6..10].try_into().unwrap()) as usize;
            (true, cmd)
        } else {
            let cmd = u16::from_be_bytes(data[2..4].try_into().unwrap()) as usize;
            (false, cmd)
        };
        let offset_size = if big { 4 } else { 2 };

        // Per-packet decoder state.
        let mut is_8bit = false; // HD run-length mode (command 0x85)
        let mut is_menu = false; // command 0x00
        let mut have_palette = false; // HD color palette seen (command 0x83)
        let mut best: Option<DvdSubPicture> = None;

        // Command entries: each starts with a 16-bit display date (ignored —
        // timing comes from the MKV block timestamp) and the offset of the
        // next entry, followed by a stream of commands.
        while cmd_pos > 0 && cmd_pos < data.len().saturating_sub(2 + offset_size) {
            let next_cmd_pos = read_offset(data, cmd_pos + 2, big)?;
            let mut pos = cmd_pos + 2 + offset_size;

            // Region and offsets reset per entry.
            let mut region: Option<(u16, u16, u16, u16)> = None; // x1, y1, x2, y2
            let mut offsets: Option<(usize, usize)> = None;
            let mut failed = false;

            while pos < data.len() {
                let cmd = data[pos];
                pos += 1;
                match cmd {
                    0x00 => is_menu = true,
                    0x01 | 0x02 => {} // start/end display time — ignored
                    0x03 => {
                        // Colormap: remaps color indices to RGB colors only.
                        // Ink comes from alpha, so the bytes are skipped.
                        if data.len() < pos + 2 {
                            failed = true;
                            break;
                        }
                        pos += 2;
                    }
                    0x04 => {
                        if data.len() < pos + 2 {
                            failed = true;
                            break;
                        }
                        self.alpha4[3] = data[pos] >> 4;
                        self.alpha4[2] = data[pos] & 0x0f;
                        self.alpha4[1] = data[pos + 1] >> 4;
                        self.alpha4[0] = data[pos + 1] & 0x0f;
                        pos += 2;
                    }
                    0x05 | 0x85 => {
                        if data.len() < pos + 6 {
                            failed = true;
                            break;
                        }
                        let x1 = ((data[pos] as u16) << 4) | (data[pos + 1] as u16 >> 4);
                        let x2 = ((data[pos + 1] as u16 & 0x0f) << 8) | data[pos + 2] as u16;
                        let y1 = ((data[pos + 3] as u16) << 4) | (data[pos + 4] as u16 >> 4);
                        let y2 = ((data[pos + 4] as u16 & 0x0f) << 8) | data[pos + 5] as u16;
                        if cmd == 0x85 {
                            is_8bit = true;
                        }
                        region = Some((x1, y1, x2, y2));
                        pos += 6;
                    }
                    0x06 => {
                        if data.len() < pos + 4 {
                            failed = true;
                            break;
                        }
                        offsets = Some((
                            u16::from_be_bytes(data[pos..pos + 2].try_into().unwrap()) as usize,
                            u16::from_be_bytes(data[pos + 2..pos + 4].try_into().unwrap()) as usize,
                        ));
                        pos += 4;
                    }
                    0x86 => {
                        if data.len() < pos + 8 {
                            failed = true;
                            break;
                        }
                        offsets = Some((
                            u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize,
                            u32::from_be_bytes(data[pos + 4..pos + 8].try_into().unwrap()) as usize,
                        ));
                        pos += 8;
                    }
                    0x83 => {
                        // HD palette: 256 x (Y, Cb, Cr). Colors are not needed
                        // for ink; only record that one was supplied.
                        if data.len() < pos + 768 {
                            failed = true;
                            break;
                        }
                        have_palette = true;
                        pos += 768;
                    }
                    0x84 => {
                        if data.len() < pos + 256 {
                            failed = true;
                            break;
                        }
                        for (i, a) in self.alpha256.iter_mut().enumerate() {
                            *a = 0xff - data[pos + i];
                        }
                        pos += 256;
                    }
                    // 0xFF or an unknown command ends the command stream.
                    _ => break,
                }
            }
            if failed {
                return Err("malformed SPU command stream".into());
            }

            // Offsets beyond the packet discard it entirely (FFmpeg).
            if let Some((o1, o2)) = offsets {
                if o1 >= data.len() || o2 >= data.len() {
                    return Err("SPU data offsets out of range".into());
                }
            }

            if let (Some((x1, y1, x2, y2)), Some((o1, o2))) = (region, offsets) {
                let w = x2 as i32 - x1 as i32 + 1;
                let h = y2 as i32 - y1 as i32 + 1;
                if w > 0 && h > 0 {
                    // Clamp to the canvas so a corrupt region cannot trigger
                    // a huge allocation.
                    let w = (w as u32).min(u32::from(self.video.0)) as usize;
                    let h = (h as u32).min(u32::from(self.video.1)) as usize;
                    let ink = self.decode_bitmap(data, (o1, o2), w, h, is_8bit, have_palette)?;
                    best = Some(DvdSubPicture {
                        pts_ms,
                        video_width: self.video.0,
                        video_height: self.video.1,
                        x: x1,
                        y: y1,
                        width: w as u16,
                        height: h as u16,
                        ink,
                        is_menu,
                    });
                }
            }

            // Next entry; a repeated or backward offset ends the packet.
            if next_cmd_pos <= cmd_pos {
                break;
            }
            cmd_pos = next_cmd_pos;
        }

        Ok(best)
    }
}

impl DvdSubDecoder {
    /// Decode the two RLE fields of one subpicture and build the ink mask.
    ///
    /// The bitmap is stored as two interleaved fields: field 1 holds the even
    /// rows (0, 2, 4, ...) and field 2 the odd rows (1, 3, 5, ...). Both are
    /// decoded into one `w * h` buffer with stride `2 * w`, which lands them
    /// in the right rows.
    fn decode_bitmap(
        &self,
        data: &[u8],
        offsets: (usize, usize),
        w: usize,
        h: usize,
        is_8bit: bool,
        have_palette: bool,
    ) -> Result<Vec<u8>, String> {
        if is_8bit && !have_palette {
            return Err("8-bit SPU without palette (command 0x83)".into());
        }

        let mut bitmap = vec![0u8; w * h];
        let mut br1 = BitReader::new(&data[offsets.0..]);
        decode_rle(&mut br1, w, h.div_ceil(2), &mut bitmap, 0, w * 2, is_8bit)
            .map_err(|()| "SPU RLE field 1 decode failed".to_string())?;
        let mut br2 = BitReader::new(&data[offsets.1..]);
        decode_rle(&mut br2, w, h / 2, &mut bitmap, w, w * 2, is_8bit)
            .map_err(|()| "SPU RLE field 2 decode failed".to_string())?;

        // Ink = opacity of each pixel's color index. In 4-color mode the
        // alpha table holds 4-bit values (scaled by 17, as FFmpeg does); in
        // 8-bit HD mode it is already 0-255.
        Ok(match is_8bit {
            true => bitmap
                .iter()
                .map(|&p| self.alpha256.get(p as usize).copied().unwrap_or(0))
                .collect(),
            false => bitmap
                .iter()
                .map(|&p| self.alpha4.get(p as usize).copied().unwrap_or(0))
                .map(|a| a.saturating_mul(17))
                .collect(),
        })
    }
}

fn read_offset(data: &[u8], pos: usize, big: bool) -> Result<usize, String> {
    let n = if big { 4 } else { 2 };
    if data.len() < pos + n {
        return Err("SPU command entry truncated".into());
    }
    Ok(if big {
        u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize
    } else {
        u16::from_be_bytes(data[pos..pos + 2].try_into().unwrap()) as usize
    })
}

/// MSB-first bit reader over a byte slice.
struct BitReader<'a> {
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, bit_pos: 0 }
    }

    fn total_bits(&self) -> usize {
        self.data.len() * 8
    }

    fn get_bits1(&mut self) -> Option<u32> {
        self.get_bits(1)
    }

    fn get_bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if self.bit_pos + n as usize > self.total_bits() {
            return None;
        }
        let mut v = 0u32;
        for i in 0..n as usize {
            let bit_pos = self.bit_pos + i;
            let byte = self.data[bit_pos / 8];
            let bit = (byte >> (7 - (bit_pos % 8))) & 1;
            v = (v << 1) | bit as u32;
        }
        self.bit_pos += n as usize;
        Some(v)
    }

    /// Advance to the next byte boundary (RLE rows are byte-aligned).
    fn align(&mut self) {
        self.bit_pos = self.bit_pos.div_ceil(8) * 8;
    }
}

/// One RLE run: `(length, color index)`; `FILL` fills the rest of the line.
fn decode_run(br: &mut BitReader, is_8bit: bool) -> Option<(i32, u8)> {
    if is_8bit {
        let has_run = br.get_bits1()?;
        let wide = br.get_bits1()?;
        let color = br.get_bits(2 + 6 * wide)?;
        let len = if has_run == 1 {
            if br.get_bits1()? == 1 {
                let l = br.get_bits(7)?;
                if l == 0 {
                    FILL
                } else {
                    l as i32 + 9
                }
            } else {
                br.get_bits(3)? as i32 + 2
            }
        } else {
            1
        };
        Some((len, color as u8))
    } else {
        // Variable-length nibble code: keep reading 4-bit groups while the
        // accumulated value is below the group's threshold (1, 4, 16, 64).
        let mut v: u32 = 0;
        let mut t: u32 = 1;
        while v < t && t <= 0x40 {
            v = (v << 4) | br.get_bits(4)?;
            t <<= 2;
        }
        let color = (v & 3) as u8;
        if v < 4 {
            Some((FILL, color))
        } else {
            Some(((v >> 2) as i32, color))
        }
    }
}

/// Decode one RLE field: `h` rows of `w` pixels into `buf`, starting at
/// `row_offset` and advancing `stride` bytes per row (the two fields
/// interleave into one buffer — see [`decode_bitmap`]).
fn decode_rle(
    br: &mut BitReader,
    w: usize,
    h: usize,
    buf: &mut [u8],
    row_offset: usize,
    stride: usize,
    is_8bit: bool,
) -> Result<(), ()> {
    let mut x = 0usize;
    let mut y = 0usize;
    let mut row = row_offset;
    loop {
        if br.bit_pos > br.total_bits() {
            return Err(());
        }
        let (len, color) = decode_run(br, is_8bit).ok_or(())?;
        if len != FILL && len as usize > w - x {
            // Run crosses the line: malformed stream.
            return Err(());
        }
        let n = (len as usize).min(w - x);
        for p in &mut buf[row + x..row + x + n] {
            *p = color;
        }
        x += n;
        if x >= w {
            y += 1;
            if y >= h {
                return Ok(());
            }
            row += stride;
            x = 0;
            br.align();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sentinel "length" for the FILL code in the test encoders.
    const FILL_LEN: usize = usize::MAX;

    /// Pack bits (MSB-first within each byte) into bytes.
    fn pack_bits(bits: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(bits.len().div_ceil(8));
        for chunk in bits.chunks(8) {
            let mut byte = 0u8;
            for (i, &b) in chunk.iter().enumerate() {
                byte |= b << (7 - i);
            }
            out.push(byte);
        }
        out
    }

    /// Pack nibbles (MSB-first) into bytes; odd count is zero-padded.
    fn pack_nibbles(nibbles: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(nibbles.len().div_ceil(2));
        for pair in nibbles.chunks(2) {
            let hi = pair[0];
            let lo = pair.get(1).copied().unwrap_or(0);
            out.push((hi << 4) | (lo & 0x0f));
        }
        out
    }

    /// Encode one 2-bit RLE run `(len, color)` as nibbles.
    ///
    /// Mirrors the decoder's variable-length code: 1 nibble for len 1-3,
    /// 2 for 4-15, 3 for 16-63, 4 for 64-255; `(0,0,0,color)` is FILL.
    fn enc_run_2bit(len: usize, color: u8) -> Vec<u8> {
        if len == FILL_LEN {
            return vec![0, 0, 0, color & 3];
        }
        let v = (len * 4 + color as usize) as u32;
        match len {
            1..=3 => vec![v as u8],
            4..=15 => vec![(v >> 4) as u8, (v & 15) as u8],
            16..=63 => vec![0, (v >> 4) as u8, (v & 15) as u8],
            _ => vec![0, (v >> 8) as u8, ((v >> 4) & 15) as u8, (v & 15) as u8],
        }
    }

    /// Encode one 8-bit RLE run's bits: has_run, color-width selector,
    /// color (2 or 8 bits), then the run bits. Bit order per FFmpeg.
    fn push_run_8bit(bits: &mut Vec<u8>, len: usize, color: u8) {
        fn push(bits: &mut Vec<u8>, v: u8, n: u8) {
            for i in (0..n).rev() {
                bits.push((v >> i) & 1);
            }
        }
        if len == 1 {
            // No-run code: a single pixel.
            push(bits, 0, 1);
            push(bits, 1, 1);
            push(bits, color, 8);
            return;
        }
        push(bits, 1, 1); // has_run
        push(bits, 1, 1); // 8-bit color selector
        push(bits, color, 8);
        if len <= 9 {
            push(bits, 0, 1); // short run: 3-bit length + 2
            push(bits, (len - 2) as u8, 3);
        } else {
            push(bits, 1, 1); // long run: 7-bit length + 9, 0 = FILL
            let l = if len == FILL_LEN { 0 } else { (len - 9) as u8 };
            push(bits, l, 7);
        }
    }

    /// Encode one 8-bit RLE run as bytes.
    fn enc_run_8bit(len: usize, color: u8) -> Vec<u8> {
        let mut bits = Vec::new();
        push_run_8bit(&mut bits, len, color);
        pack_bits(&bits)
    }

    /// Encode one row as 2-bit RLE runs.
    fn enc_row_2bit(row: &[u8]) -> Vec<u8> {
        let mut nibbles = Vec::new();
        let mut x = 0;
        while x < row.len() {
            let color = row[x];
            let mut len = 1;
            while x + len < row.len() && row[x + len] == color && len < 255 {
                len += 1;
            }
            nibbles.extend(enc_run_2bit(len, color));
            x += len;
        }
        pack_nibbles(&nibbles)
    }

    /// Encode one row as 8-bit RLE runs. All runs share one bit stream —
    /// run lengths are not byte-aligned.
    fn enc_row_8bit(row: &[u8]) -> Vec<u8> {
        let mut bits = Vec::new();
        let mut x = 0;
        while x < row.len() {
            let color = row[x];
            let mut len = 1;
            while x + len < row.len() && row[x + len] == color && len < 136 {
                len += 1;
            }
            push_run_8bit(&mut bits, len, color);
            x += len;
        }
        pack_bits(&bits)
    }

    /// Pack a region (x1, y1, x2, y2) into the 6-byte command-0x05 payload.
    fn pack_region((x1, y1, x2, y2): (u16, u16, u16, u16)) -> [u8; 6] {
        [
            (x1 >> 4) as u8,
            (((x1 & 0x0f) << 4) | ((x2 >> 8) & 0x0f)) as u8,
            (x2 & 0xff) as u8,
            (y1 >> 4) as u8,
            (((y1 & 0x0f) << 4) | ((y2 >> 8) & 0x0f)) as u8,
            (y2 & 0xff) as u8,
        ]
    }

    /// Build an SD SPU packet: header, one command entry, RLE fields.
    ///
    /// `alpha`: 4-bit opacity per color index (emitted as command 0x04).
    /// `extra`: additional commands inserted before 0x06 (e.g. 0x00 menu,
    /// 0x83/0x84 HD palette/alpha).
    fn build_spu(
        region: (u16, u16, u16, u16),
        alpha: [u8; 4],
        field1: &[u8],
        field2: &[u8],
        is_8bit: bool,
        extra: &[u8],
    ) -> Vec<u8> {
        let region_cmd = if is_8bit { 0x85 } else { 0x05 };
        // Layout: header(4) | date(2) + next(2) | commands | field1 | field2
        let cmds_len = 3 /*0x04 + alpha*/ + 7 /*region cmd + 6*/
            + extra.len()
            + 5 /*0x06 + 4*/
            + 1 /*0xFF*/;
        let entry_start = 4usize;
        let o1 = entry_start + 4 + cmds_len;
        let o2 = o1 + field1.len();

        let mut out = Vec::new();
        out.extend_from_slice(&0u16.to_be_bytes()); // size placeholder
        out.extend_from_slice(&(entry_start as u16).to_be_bytes()); // cmd_pos
        out.extend_from_slice(&0u16.to_be_bytes()); // date
        out.extend_from_slice(&0u16.to_be_bytes()); // next entry = self -> stop
        out.push(0x04);
        out.push((alpha[3] << 4) | alpha[2]);
        out.push((alpha[1] << 4) | alpha[0]);
        out.push(region_cmd);
        out.extend_from_slice(&pack_region(region));
        out.extend_from_slice(extra);
        out.push(0x06);
        out.extend_from_slice(&(o1 as u16).to_be_bytes());
        out.extend_from_slice(&(o2 as u16).to_be_bytes());
        out.push(0xff);
        out.extend_from_slice(field1);
        out.extend_from_slice(field2);
        // Real size in the header: a zero first field would make the
        // decoder read the packet as HD (FFmpeg's SD/HD heuristic).
        let len = out.len() as u16;
        out[0..2].copy_from_slice(&len.to_be_bytes());
        out
    }

    /// Decode one packet with a fresh decoder on a 720x480 canvas.
    fn decode_one(packet: &[u8], pts_ms: f64) -> Result<Option<DvdSubPicture>, String> {
        DvdSubDecoder::new((720, 480)).decode(packet, pts_ms)
    }

    #[test]
    fn codec_private_video_size_parses_size_line() {
        assert_eq!(
            codec_private_video_size(b"size: 720x480\npalette: 000000, 7e7e7e"),
            (720, 480)
        );
        assert_eq!(codec_private_video_size(b"  size: 720X576  "), (720, 576));
        assert_eq!(codec_private_video_size(b"garbage"), (720, 480));
        assert_eq!(codec_private_video_size(b""), (720, 480));
        assert_eq!(codec_private_video_size(b"size: 0x0"), (720, 480));
    }

    #[test]
    fn decode_rejects_tiny_packet() {
        assert!(decode_one(&[0u8; 9], 0.0).is_err());
    }

    #[test]
    fn decode_empty_packet_yields_none() {
        // Valid header + one empty command entry (just 0xFF).
        let mut data = vec![0u8; 10];
        data[2..4].copy_from_slice(&4u16.to_be_bytes()); // cmd_pos = 4
        data[4..6].copy_from_slice(&0u16.to_be_bytes()); // date
        data[6..8].copy_from_slice(&0u16.to_be_bytes()); // next = self
        data[8] = 0xff;
        let out = decode_one(&data, 1234.0).unwrap();
        assert!(out.is_none());
    }

    /// 4-color round trip: a 4x2 region, alpha (0, 15, 0, 0), rows built
    /// from known runs. Verifies region, interleave, alpha scaling.
    #[test]
    fn decode_4bit_roundtrip() {
        // Region x1=10, y1=20, x2=13, y2=21 -> 4x2.
        // Row 0 (even -> field 1): color1 x2, color2 x1, color1 x1
        // Row 1 (odd  -> field 2): color0 x4 (background)
        let f1 = enc_row_2bit(&[1, 1, 2, 1]);
        let f2 = enc_row_2bit(&[0, 0, 0, 0]);
        let packet = build_spu((10, 20, 13, 21), [0, 15, 0, 0], &f1, &f2, false, &[]);
        let spu = decode_one(&packet, 5000.0).unwrap().expect("subpicture");
        assert_eq!((spu.x, spu.y, spu.width, spu.height), (10, 20, 4, 2));
        assert_eq!(spu.pts_ms, 5000.0);
        assert!(!spu.is_menu);
        // alpha: color0 -> 0*17 = 0, color1 -> 15*17 = 255, color2 -> 0.
        assert_eq!(
            spu.ink,
            vec![
                255, 255, 0, 255, // row 0: c1 c1 c2 c1
                0, 0, 0, 0
            ] // row 1: background
        );
    }

    #[test]
    fn decode_4bit_fill_and_long_runs() {
        // 20-wide region. Row 0 (field 1): 2 pixels of color 2, then FILL
        // with color 1. Row 1 (field 2): a 20-pixel run of color 1, which
        // exercises the 3-nibble length code.
        let mut nib1 = enc_run_2bit(2, 2);
        nib1.extend(enc_run_2bit(FILL_LEN, 1));
        let f1 = pack_nibbles(&nib1);
        let f2 = pack_nibbles(&enc_run_2bit(20, 1));
        let packet = build_spu((0, 0, 19, 1), [0, 15, 0, 0], &f1, &f2, false, &[]);
        let spu = decode_one(&packet, 0.0).unwrap().expect("subpicture");
        assert_eq!(spu.width, 20);
        // Row 0: c2 c2 (ink 0) then FILL c1 (ink 255).
        assert_eq!(
            &spu.ink[0..20],
            &[
                0, 0, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255, 255,
                255, 255, 255
            ]
        );
        // Row 1: the full-width run of c1 (ink 255).
        assert_eq!(&spu.ink[20..40], &[255; 20]);
    }

    #[test]
    fn decode_4bit_run_crossing_line_is_error() {
        // FFmpeg rejects runs longer than the remaining line width.
        let f1 = pack_nibbles(&enc_run_2bit(20, 1));
        let f2 = pack_nibbles(&enc_run_2bit(FILL_LEN, 0));
        let packet = build_spu((0, 0, 9, 1), [0, 0, 15, 0], &f1, &f2, false, &[]);
        assert!(decode_one(&packet, 0.0).is_err());
    }

    #[test]
    fn decode_8bit_roundtrip_with_palette_and_alpha() {
        // 4x2 region, 8-bit mode: colors index alpha256 directly.
        // Row 0 (field 1): color 200 x2, color 7 x2.
        // Row 1 (field 2): FILL with color 7.
        let mut extra = vec![0x83];
        extra.extend(vec![128u8; 768]); // HD palette (colors unused for ink)
        extra.push(0x84);
        // alpha256[i] = 0xFF - byte: entry 200 -> 16, entry 7 -> 240.
        let mut alpha_table = vec![0xffu8; 256];
        alpha_table[200] = 0xff - 16;
        alpha_table[7] = 0xff - 240;
        extra.extend_from_slice(&alpha_table);

        let f1 = enc_row_8bit(&[200, 200, 7, 7]);
        let f2 = enc_run_8bit(FILL_LEN, 7); // fills the single field-2 row
        let packet = build_spu((0, 0, 3, 1), [0, 0, 0, 0], &f1, &f2, true, &extra);
        let spu = decode_one(&packet, 0.0).unwrap().expect("subpicture");
        assert_eq!((spu.width, spu.height), (4, 2));
        // Row 0: ink from alpha256[200] = 16, alpha256[7] = 240.
        assert_eq!(&spu.ink[0..4], &[16, 16, 240, 240]);
        // Row 1: FILL color 7 -> 240.
        assert_eq!(&spu.ink[4..8], &[240, 240, 240, 240]);
    }

    #[test]
    fn decode_8bit_without_palette_is_error() {
        let f1 = enc_row_8bit(&[1, 1]);
        let f2 = enc_row_8bit(&[0, 0]);
        let packet = build_spu((0, 0, 1, 1), [0, 0, 0, 0], &f1, &f2, true, &[]);
        let err = decode_one(&packet, 0.0).unwrap_err();
        assert!(err.contains("palette"), "unexpected error: {err}");
    }

    #[test]
    fn menu_flag_is_reported() {
        let f1 = enc_row_2bit(&[1, 1, 1, 1]);
        let f2 = enc_row_2bit(&[0, 0, 0, 0]);
        let packet = build_spu((0, 0, 3, 1), [0, 15, 0, 0], &f1, &f2, false, &[0x00]);
        let spu = decode_one(&packet, 0.0).unwrap().expect("subpicture");
        assert!(spu.is_menu);
    }

    #[test]
    fn offsets_out_of_range_are_error() {
        // Hand-crafted packet whose 0x06 offsets point past the packet.
        let mut packet = Vec::new();
        packet.extend_from_slice(&0u16.to_be_bytes()); // size
        packet.extend_from_slice(&4u16.to_be_bytes()); // cmd_pos
        packet.extend_from_slice(&0u16.to_be_bytes()); // date
        packet.extend_from_slice(&0u16.to_be_bytes()); // next = self
        packet.push(0x04);
        packet.extend_from_slice(&[0x0f, 0x00]); // alpha
        packet.push(0x05);
        packet.extend_from_slice(&pack_region((0, 0, 3, 1)));
        packet.push(0x06);
        packet.extend_from_slice(&0x7fffu16.to_be_bytes()); // o1 far beyond
        packet.extend_from_slice(&0x7fffu16.to_be_bytes()); // o2
        packet.push(0xff);
        let len = packet.len() as u16;
        packet[0..2].copy_from_slice(&len.to_be_bytes());
        let err = decode_one(&packet, 0.0).unwrap_err();
        assert!(err.contains("offsets"), "unexpected error: {err}");
    }

    #[test]
    fn even_odd_row_interleave() {
        // 2x4 region: field 1 gets rows 0 and 2, field 2 rows 1 and 3.
        // alpha = (0, 0, 15, 0): color1 -> 255, color2 -> 0.
        let mut f1 = enc_row_2bit(&[1, 1]); // row 0
        f1.extend(enc_row_2bit(&[1, 1])); // row 2
        let mut f2 = enc_row_2bit(&[2, 2]); // row 1
        f2.extend(enc_row_2bit(&[2, 2])); // row 3
        let packet = build_spu((0, 0, 1, 3), [0, 15, 0, 0], &f1, &f2, false, &[]);
        let spu = decode_one(&packet, 0.0).unwrap().expect("subpicture");
        assert_eq!(spu.height, 4);
        // Rows: 0 -> 255 (c1), 1 -> 0 (c2), 2 -> 255, 3 -> 0.
        assert_eq!(spu.ink, vec![255, 255, 0, 0, 255, 255, 0, 0]);
    }

    #[test]
    fn alpha_persists_across_packets() {
        // FFmpeg keeps the alpha table across packets: a stream may set the
        // opacity once and reuse it. Packet 1 carries only the alpha
        // command; packet 2 has the bitmap but no alpha command.
        let mut p1 = Vec::new();
        p1.extend_from_slice(&0u16.to_be_bytes()); // size
        p1.extend_from_slice(&4u16.to_be_bytes()); // cmd_pos
        p1.extend_from_slice(&0u16.to_be_bytes()); // date
        p1.extend_from_slice(&0u16.to_be_bytes()); // next = self
        p1.push(0x04);
        // alpha = (a0=0, a1=15, a2=0, a3=0): byte0 = (a3<<4)|a2, byte1 = (a1<<4)|a0
        p1.extend_from_slice(&[0x00, 0xf0]);
        p1.push(0xff);
        let len = p1.len() as u16;
        p1[0..2].copy_from_slice(&len.to_be_bytes());

        let mut dec = DvdSubDecoder::new((720, 480));
        assert!(dec.decode(&p1, 0.0).unwrap().is_none());

        let f1 = enc_row_2bit(&[1, 1, 1, 1]);
        let f2 = enc_row_2bit(&[0, 0, 0, 0]);
        // build_spu would emit its own alpha command; drop it by using an
        // all-zero alpha and relying on... no — simpler: strip the 0x04
        // command (3 bytes) from the generated packet and fix offsets.
        let mut p2 = build_spu((0, 0, 3, 1), [0, 0, 0, 0], &f1, &f2, false, &[]);
        // Commands: 0x04 aa aa | 0x05 xxxxxx | 0x06 o1 o2 | 0xff
        // Remove bytes 8..11 (the 0x04 entry) and shift the 0x06 offsets.
        p2.drain(8..11);
        let o1_pos = 8 + 1 /*region cmd*/ + 6 /*region*/ + 1 /*0x06*/;
        let o1 = u16::from_be_bytes(p2[o1_pos..o1_pos + 2].try_into().unwrap()) - 3;
        p2[o1_pos..o1_pos + 2].copy_from_slice(&o1.to_be_bytes());
        let o2 = u16::from_be_bytes(p2[o1_pos + 2..o1_pos + 4].try_into().unwrap()) - 3;
        p2[o1_pos + 2..o1_pos + 4].copy_from_slice(&o2.to_be_bytes());

        let spu = dec.decode(&p2, 1000.0).unwrap().expect("subpicture");
        // alpha color1 = 15 -> ink 255, from the *previous* packet.
        assert_eq!(&spu.ink[0..4], &[255, 255, 255, 255]);
        assert_eq!(&spu.ink[4..8], &[0, 0, 0, 0]);
    }

    #[test]
    fn rendered_set_wraps_single_object() {
        let spu = DvdSubPicture {
            pts_ms: 1.0,
            video_width: 720,
            video_height: 480,
            x: 5,
            y: 6,
            width: 7,
            height: 8,
            ink: vec![9; 56],
            is_menu: false,
        };
        let rs = spu.rendered_set();
        assert_eq!((rs.video_width, rs.video_height), (720, 480));
        assert_eq!(rs.objects.len(), 1);
        let o = &rs.objects[0];
        assert_eq!((o.x, o.y, o.width, o.height), (5, 6, 7, 8));
        assert_eq!(o.ink, vec![9; 56]);
        assert!(o.rgba.is_none());
    }
}
