//! The `.iris` weight file.
//!
//! Layout: `IRIS`, version (u32), header length (u64), JSON header, then tensor data. Every tensor
//! starts on a 4096-byte boundary and is already in the layout the GPU reads, so loading is a copy.
//!
//! Matrices are quantized in groups of 32 values, each with one f16 scale. Rows are stored in
//! panels of 16: within a panel, group 0 of all 16 rows comes first, then group 1, and so on. Rows
//! are padded with zeros to a multiple of 64. All integers come first, then all scales.
//!
//! Lookup tables come last. They are read row by row from disk and never loaded.
//!
//! A file can also carry small named attachments such as the tokenizer, so it is all a server needs.
mod gguf_formats;
mod table;
mod tensor_files;

pub use table::TableReader;
pub use tensor_files::TensorFiles;

use anyhow::{Context, Result, ensure};
use half::f16;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{collections::HashMap, fs::File, io::Write, os::unix::fs::FileExt, path::Path};

const MAGIC: &[u8; 4] = b"IRIS";
const VERSION: u32 = 1;
const ALIGN: u64 = 4096;
/// Matrix rows are padded to this many.
pub const ROW_ALIGN: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    F32,
    Q8,
    Q4,
    /// Lookup table: 8-bit, with each row's bytes and scales together so it can be read on its own.
    Rows,
}

impl Format {
    /// Bytes of quantized integers for a matrix, before its scales.
    pub fn int_bytes(self, rows: usize, cols: usize) -> usize {
        let n = rows.next_multiple_of(ROW_ALIGN) * cols;
        match self {
            Format::F32 => n * 4,
            Format::Q8 => n,
            Format::Q4 => n / 2,
            Format::Rows => rows * self.row_bytes(cols),
        }
    }

    /// Bytes of one lookup table row.
    pub fn row_bytes(self, cols: usize) -> usize {
        (cols + cols / 32 * 2).next_multiple_of(4)
    }

    pub fn total_bytes(self, rows: usize, cols: usize) -> usize {
        match self {
            Format::F32 => rows * cols * 4,
            Format::Rows => rows * self.row_bytes(cols),
            _ => self.int_bytes(rows, cols) + rows.next_multiple_of(ROW_ALIGN) * cols / 32 * 2,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Entry {
    pub name: String,
    pub format: Format,
    pub rows: usize,
    pub cols: usize,
    pub offset: u64,
    pub bytes: u64,
}

#[derive(Serialize, Deserialize)]
struct Header {
    /// The model's original config, so a file describes itself.
    config: serde_json::Value,
    tensors: Vec<Entry>,
    #[serde(default)]
    attachments: Vec<Attachment>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Attachment {
    name: String,
    offset: u64,
    bytes: u64,
}

/// Position of a matrix element in panel order.
pub fn packed(row: usize, col: usize, cols: usize) -> usize {
    ((row / 16 * (cols / 32) + col / 32) * 16 + row % 16) * 32 + col % 32
}

/// Quantizes a row-major matrix and arranges it in panels.
pub fn quantize(data: &[f32], rows: usize, cols: usize, format: Format) -> Result<Vec<u8>> {
    ensure!(data.len() == rows * cols, "matrix has {} values, expected {rows}x{cols}", data.len());
    if format == Format::F32 {
        return Ok(data.iter().flat_map(|v| v.to_le_bytes()).collect());
    }
    ensure!(cols % 32 == 0, "matrix width {cols} is not a multiple of 32");
    if format == Format::Rows {
        return Ok(quantize_rows(data, cols));
    }
    ensure!(data.iter().all(|v| v.is_finite()), "matrix contains a non-finite value");
    ensure!(data.iter().all(|v| v.abs() < 8e6), "matrix contains a value that is too large");
    let mut out = vec![0u8; format.total_bytes(rows, cols)];
    let (qs, ss) = out.split_at_mut(format.int_bytes(rows, cols));
    // A panel of 16 rows is one contiguous piece of both parts.
    let int_panel = format.int_bytes(ROW_ALIGN, cols) / 4;
    qs.par_chunks_mut(int_panel).zip(ss.par_chunks_mut(cols)).zip(data.par_chunks(16 * cols)).for_each(
        |((qs, ss), data)| {
            for (i, group) in data.chunks_exact(32).enumerate() {
                let p = packed(i * 32 / cols, i * 32 % cols, cols);
                let step = if format == Format::Q8 { step8(group) } else { step4(group) };
                ss[p / 32 * 2..][..2].copy_from_slice(&step.to_le_bytes());
                for (j, &v) in group.iter().enumerate() {
                    if format == Format::Q8 {
                        qs[p + j] = nearest(v, step.to_f32(), -127.0, 127.0) as i8 as u8;
                    } else {
                        // Each u32 holds weights 0-3 in its low nibbles and 4-7 in its high nibbles.
                        let n = nearest(v, step.to_f32(), -8.0, 7.0) as i8 as u8 & 0xF;
                        qs[p / 2 + j / 8 * 4 + j % 4] |= n << (4 * (j / 4 % 2));
                    }
                }
            }
        },
    );
    Ok(out)
}

/// The multiple of `step` closest to `v`, as a whole number within the limits.
fn nearest(v: f32, step: f32, low: f32, high: f32) -> f32 {
    if step == 0.0 { 0.0 } else { (v / step).round().clamp(low, high) }
}

fn step8(group: &[f32]) -> f16 {
    f16::from_f32(group.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0)
}

/// With only 16 levels, fitting the largest value exactly is rarely best. Tries smaller steps, in both
/// directions because the range -8..=7 is lopsided, and keeps the one with the least squared error.
fn step4(group: &[f32]) -> f16 {
    let peak = group.iter().fold(0f32, |m, v| m.max(v.abs()));
    let error = |step: f16| -> f32 {
        let s = step.to_f32();
        group.iter().map(|&v| (v - nearest(v, s, -8.0, 7.0) * s).powi(2)).sum()
    };
    let mut best = (f32::INFINITY, f16::ZERO);
    for levels in (28..=64).map(|i| i as f32 / 4.0) {
        for step in [f16::from_f32(peak / levels), f16::from_f32(-peak / levels)] {
            let e = error(step);
            if e < best.0 {
                best = (e, step);
            }
        }
    }
    best.1
}

fn quantize_rows(data: &[f32], cols: usize) -> Vec<u8> {
    let bytes = Format::Rows.row_bytes(cols);
    let mut out = vec![0; data.len() / cols * bytes];
    for (row, to) in data.chunks_exact(cols).zip(out.chunks_exact_mut(bytes)) {
        let (qs, ss) = to.split_at_mut(cols);
        for (g, group) in row.chunks_exact(32).enumerate() {
            let step = f16::from_f32(group.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0);
            ss[g * 2..][..2].copy_from_slice(&step.to_le_bytes());
            let inv = if step.to_f32() == 0.0 { 0.0 } else { 1.0 / step.to_f32() };
            for (q, v) in qs[g * 32..].iter_mut().zip(group) {
                *q = (v * inv).round().clamp(-127.0, 127.0) as i8 as u8;
            }
        }
    }
    out
}

/// Expands stored bytes back to a row-major matrix.
pub fn dequantize(bytes: &[u8], rows: usize, cols: usize, format: Format) -> Vec<f32> {
    if format == Format::F32 {
        return bytes.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
    }
    if format == Format::Rows {
        let value = |row: &[u8], c: usize| {
            let s = cols + c / 32 * 2;
            row[c] as i8 as f32 * f16::from_le_bytes([row[s], row[s + 1]]).to_f32()
        };
        let rows = bytes.chunks_exact(format.row_bytes(cols));
        return rows.flat_map(|row| (0..cols).map(move |c| value(row, c))).collect();
    }
    let (qs, ss) = bytes.split_at(format.int_bytes(rows, cols));
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        for c in 0..cols {
            let p = packed(r, c, cols);
            let step = f16::from_le_bytes([ss[p / 32 * 2], ss[p / 32 * 2 + 1]]).to_f32();
            let q = if format == Format::Q8 {
                qs[p] as i8
            } else {
                ((qs[p / 8 * 4 + p % 4] >> (4 * (p / 4 % 2))) << 4) as i8 >> 4
            };
            out.push(q as f32 * step);
        }
    }
    out
}

/// Writes a `.iris` file one tensor at a time, so a model never has to fit in memory.
pub struct Writer {
    file: File,
    header: Header,
    data_start: u64,
    next: usize,
    /// Bytes of the current tensor written so far.
    part: u64,
}

impl Writer {
    /// `tensors` lists (name, format, rows, cols) in the order they will be written.
    pub fn create(
        path: &Path,
        config: serde_json::Value,
        tensors: &[(String, Format, usize, usize)],
        attachments: &[(&str, &[u8])],
    ) -> Result<Writer> {
        let mut entries = vec![];
        let mut offset = 0u64;
        for (name, format, rows, cols) in tensors {
            let bytes = format.total_bytes(*rows, *cols) as u64;
            entries.push(Entry { name: name.clone(), format: *format, rows: *rows, cols: *cols, offset, bytes });
            if *format != Format::Rows {
                offset = (offset + bytes).next_multiple_of(ALIGN);
            }
        }
        let mut listed = vec![];
        for (name, data) in attachments {
            listed.push(Attachment { name: name.to_string(), offset, bytes: data.len() as u64 });
            offset = (offset + data.len() as u64).next_multiple_of(ALIGN);
        }
        for e in entries.iter_mut().filter(|e| e.format == Format::Rows) {
            e.offset = offset;
            offset = (offset + e.bytes).next_multiple_of(ALIGN);
        }
        let header = Header { config, tensors: entries, attachments: listed };
        let json = serde_json::to_vec(&header)?;
        let mut file = File::create(path).with_context(|| format!("creating {}", path.display()))?;
        file.write_all(MAGIC)?;
        file.write_all(&VERSION.to_le_bytes())?;
        file.write_all(&(json.len() as u64).to_le_bytes())?;
        file.write_all(&json)?;
        let data_start = (16 + json.len() as u64).next_multiple_of(ALIGN);
        file.set_len(data_start + offset)?;
        for (a, (_, data)) in header.attachments.iter().zip(attachments) {
            file.write_all_at(data, data_start + a.offset)?;
        }
        Ok(Writer { file, header, data_start, next: 0, part: 0 })
    }

    /// Writes the next tensor's already-converted bytes.
    pub fn write(&mut self, bytes: &[u8]) -> Result<()> {
        let e = self.header.tensors.get(self.next).context("more tensors written than declared")?;
        ensure!(bytes.len() as u64 == e.bytes, "{}: got {} bytes, expected {}", e.name, bytes.len(), e.bytes);
        self.write_part(bytes)
    }

    /// Writes some of the next tensor. The one after it follows once this one is complete.
    pub fn write_part(&mut self, bytes: &[u8]) -> Result<()> {
        let e = self.header.tensors.get(self.next).context("more tensors written than declared")?;
        ensure!(self.part + bytes.len() as u64 <= e.bytes, "{}: too many bytes", e.name);
        self.file.write_all_at(bytes, self.data_start + e.offset + self.part)?;
        self.part += bytes.len() as u64;
        if self.part == e.bytes {
            (self.next, self.part) = (self.next + 1, 0);
        }
        Ok(())
    }

    pub fn finish(self) -> Result<()> {
        ensure!(
            self.next == self.header.tensors.len(),
            "only {} of {} tensors written",
            self.next,
            self.header.tensors.len()
        );
        self.file.sync_all()?;
        Ok(())
    }
}

/// An open `.iris` file. Tensor data is read on demand.
pub struct Store {
    file: File,
    header: Header,
    index: HashMap<String, usize>,
    data_start: u64,
    /// The whole data section, once [`Store::warm`] has read it.
    memory: Option<Vec<u8>>,
    fingerprint: String,
}

impl Store {
    pub fn open(path: &Path) -> Result<Store> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let size = file.metadata()?.len();
        let mut head = [0u8; 16];
        file.read_exact_at(&mut head, 0).context("file is too short to be a .iris file")?;
        ensure!(&head[..4] == MAGIC, "{} is not a .iris file", path.display());
        let version = u32::from_le_bytes(head[4..8].try_into()?);
        ensure!(version == VERSION, "unsupported .iris version {version}, expected {VERSION}");
        let len = u64::from_le_bytes(head[8..].try_into()?);
        ensure!(len <= size - 16, "damaged .iris header");
        let mut json = vec![0; len as usize];
        file.read_exact_at(&mut json, 16)?;
        let header: Header = serde_json::from_slice(&json).context("damaged .iris header")?;
        let data_start = (16 + len).next_multiple_of(ALIGN);
        for e in &header.tensors {
            // The file may come from anywhere, so nothing in it is trusted.
            let fits = |limit: u64| e.offset.checked_add(e.bytes).is_some_and(|end| end <= limit);
            let sane = e.rows < 1 << 31
                && e.cols < 1 << 31
                && (e.format == Format::F32 || e.cols % 32 == 0)
                && (e.rows as u128 * e.cols as u128) < 1 << 40
                && e.format.total_bytes(e.rows, e.cols) as u64 == e.bytes;
            ensure!(sane && fits(size.saturating_sub(data_start)), "tensor {} is damaged or truncated", e.name);
        }
        for a in &header.attachments {
            let end = a.offset.checked_add(a.bytes);
            ensure!(end.is_some_and(|e| e <= size.saturating_sub(data_start)), "attachment {} is damaged", a.name);
        }
        // Identifies this file well enough to notice when it has been replaced.
        let modified = file.metadata()?.modified()?.duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
        let fingerprint = format!("{size}-{}", modified.as_nanos());
        let index = header.tensors.iter().enumerate().map(|(i, e)| (e.name.clone(), i)).collect();
        Ok(Store { file, header, index, data_start, memory: None, fingerprint })
    }

    pub fn config(&self) -> &serde_json::Value {
        &self.header.config
    }

    /// Changes whenever the file does.
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    /// Bytes of weights and attachments, without lookup tables.
    pub fn size(&self) -> u64 {
        let end = |o: u64, b: u64| o + b;
        let t = self.header.tensors.iter().filter(|e| e.format != Format::Rows).map(|e| end(e.offset, e.bytes));
        t.chain(self.header.attachments.iter().map(|a| end(a.offset, a.bytes))).max().unwrap_or(0)
    }

    /// Reads everything into memory, so later reads don't touch the disk.
    pub fn warm(&mut self) -> Result<()> {
        if self.memory.is_none() {
            let mut data = vec![0; self.size() as usize];
            self.file.read_exact_at(&mut data, self.data_start)?;
            self.memory = Some(data);
        }
        Ok(())
    }

    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<()> {
        match &self.memory {
            Some(m) if offset as usize + out.len() <= m.len() => {
                out.copy_from_slice(&m[offset as usize..][..out.len()])
            }
            _ => self.file.read_exact_at(out, self.data_start + offset)?,
        }
        Ok(())
    }

    pub fn attachment(&self, name: &str) -> Result<Option<Vec<u8>>> {
        let Some(a) = self.header.attachments.iter().find(|a| a.name == name) else { return Ok(None) };
        let mut v = vec![0; a.bytes as usize];
        self.read_at(a.offset, &mut v)?;
        Ok(Some(v))
    }

    pub fn entries(&self) -> &[Entry] {
        &self.header.tensors
    }

    pub fn get(&self, name: &str) -> Result<&Entry> {
        let i = self.index.get(name).with_context(|| format!("tensor {name} is missing from the file"))?;
        Ok(&self.header.tensors[*i])
    }

    /// Reads part of a tensor's bytes into `out`.
    pub fn read_into(&self, e: &Entry, at: u64, out: &mut [u8]) -> Result<()> {
        ensure!(at + out.len() as u64 <= e.bytes, "read past the end of {}", e.name);
        self.read_at(e.offset + at, out)
    }

    pub fn read(&self, e: &Entry) -> Result<Vec<u8>> {
        let mut v = vec![0; e.bytes as usize];
        self.read_into(e, 0, &mut v)?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantization_error_is_within_half_a_step() {
        let (rows, cols) = (37, 96);
        let data: Vec<f32> = (0..rows * cols).map(|i| ((i * 7919) % 2003) as f32 / 1000.0 - 1.0).collect();
        for (format, limit) in [(Format::Q8, 0.0041), (Format::Q4, 0.126)] {
            let back = dequantize(&quantize(&data, rows, cols, format).unwrap(), rows, cols, format);
            // The value opposite in sign to the 4-bit peak can lose a full step.
            let worst = data.iter().zip(&back).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(worst <= limit, "{format:?}: {worst}");
        }
    }

    #[test]
    fn damaged_files_are_rejected() {
        let path = std::env::temp_dir().join(format!("iris-damaged-{}.iris", std::process::id()));
        let mut w =
            Writer::create(&path, serde_json::json!({}), &[("a".into(), Format::F32, 1, 64)], &[("note", b"hello")])
                .unwrap();
        w.write(&[0; 256]).unwrap();
        w.finish().unwrap();
        let mut s = Store::open(&path).unwrap();
        for _ in 0..2 {
            assert_eq!(s.attachment("note").unwrap().unwrap(), b"hello");
            assert!(s.attachment("other").unwrap().is_none());
            assert_eq!(s.read(s.get("a").unwrap()).unwrap(), [0; 256]);
            s.warm().unwrap();
        }
        let full = std::fs::read(&path).unwrap();
        for cut in [0, 10, 20, 4096 + 100, 8192 + 2] {
            std::fs::write(&path, &full[..cut]).unwrap();
            assert!(Store::open(&path).is_err(), "accepted a file cut to {cut} bytes");
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn table_rows_come_back_from_disk() {
        let path = std::env::temp_dir().join(format!("iris-table-{}.iris", std::process::id()));
        let (rows, cols) = (5000, 96);
        let data: Vec<f32> = (0..rows * cols).map(|i| ((i * 7919) % 2003) as f32 / 1000.0 - 1.0).collect();
        let list = [("t".into(), Format::Rows, rows, cols), ("a".into(), Format::F32, 1, 64)];
        let mut w = Writer::create(&path, serde_json::json!({}), &list, &[]).unwrap();
        let bytes = quantize(&data, rows, cols, Format::Rows).unwrap();
        bytes.chunks(100_001).for_each(|c| w.write_part(c).unwrap());
        w.write(&[1; 256]).unwrap();
        w.finish().unwrap();
        let mut s = Store::open(&path).unwrap();
        s.warm().unwrap();
        assert!(s.size() <= 4096, "tables must stay out of memory");
        let b = Format::Rows.row_bytes(cols);
        for cache in [0, 50 * b, 1 << 20] {
            let mut t = s.table("t", cache).unwrap();
            for _ in 0..6 {
                // Repeats within a request, both ends of the table, and rows that cross pages.
                let want: Vec<u64> = (0..300).map(|i| [0, 4999, i * 37 % 5000, 7][i as usize % 4]).collect();
                let mut out = vec![0; want.len() * b];
                t.read(&want, &mut out).unwrap();
                for (r, got) in want.iter().zip(out.chunks_exact(b)) {
                    assert_eq!(got, &bytes[*r as usize * b..][..b], "row {r}");
                }
            }
            assert!(t.cached_bytes() <= cache);
            assert!(t.read(&[5000], &mut vec![0; b]).is_err());
        }
        std::fs::remove_file(&path).unwrap();
    }
}
