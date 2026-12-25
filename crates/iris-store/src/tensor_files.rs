use crate::gguf_formats;
use anyhow::{Context, Result, bail, ensure};
use half::{bf16, f16};
use std::{collections::HashMap, fs::File, os::unix::fs::FileExt, path::Path};

struct Info {
    file: usize,
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

/// Reads a model's original tensors, from safetensors files or a GGUF file.
pub struct TensorFiles {
    files: Vec<File>,
    tensors: HashMap<String, Info>,
}

impl TensorFiles {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<TensorFiles> {
        let mut out = TensorFiles { files: vec![], tensors: HashMap::new() };
        for (i, path) in paths.iter().enumerate() {
            let path = path.as_ref();
            let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
            let size = file.metadata()?.len();
            let mut n = [0; 8];
            file.read_exact_at(&mut n, 0)?;
            let n = u64::from_le_bytes(n);
            ensure!(n <= size.saturating_sub(8), "{} is damaged", path.display());
            let mut json = vec![0; n as usize];
            file.read_exact_at(&mut json, 8)?;
            let header: HashMap<String, serde_json::Value> = serde_json::from_slice(&json)?;
            for (name, v) in header.into_iter().filter(|(n, _)| n != "__metadata__") {
                let (dtype, shape, [start, end]): (String, Vec<usize>, [u64; 2]) = (
                    serde_json::from_value(v["dtype"].clone())?,
                    serde_json::from_value(v["shape"].clone())?,
                    serde_json::from_value(v["data_offsets"].clone())?,
                );
                ensure!(start <= end && end <= size - 8 - n, "tensor {name} is damaged");
                out.tensors.insert(name, Info { file: i, dtype, shape, start: start + 8 + n, end: end + 8 + n });
            }
            out.files.push(file);
        }
        Ok(out)
    }

    /// Opens a GGUF file. Tensors keep the names they have there. Reads 32 and 16-bit floats, Q8_0, Q6_K, Q5_K, Q4_K,
    /// Q4_0, IQ4_XS and IQ3_XXS.
    pub fn open_gguf(path: &Path) -> Result<TensorFiles> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let size = file.metadata()?.len();
        let mut r = Reader { file: &file, at: 0, size };
        ensure!(r.bytes(4)? == b"GGUF", "{} is not a GGUF file", path.display());
        let version = r.u32()?;
        ensure!(version == 2 || version == 3, "unsupported GGUF version {version}");
        let (tensors, values) = (r.u64()?, r.u64()?);
        let mut align = 32;
        for _ in 0..values {
            let key = r.string()?;
            let kind = r.u32()?;
            if key == "general.alignment" && kind == 4 {
                align = r.u32()? as u64;
            } else {
                r.skip(kind, 0)?;
            }
        }
        ensure!(align > 0, "damaged GGUF header");
        let mut found = vec![];
        for _ in 0..tensors {
            let name = r.string()?;
            let dims = r.u32()?;
            ensure!(dims <= 4, "tensor {name} is damaged");
            let mut shape = (0..dims).map(|_| Ok(r.u64()? as usize)).collect::<Result<Vec<_>>>()?;
            shape.reverse(); // GGUF lists the fastest-changing dimension first
            while shape.len() > 2 && shape[0] == 1 {
                shape.remove(0); // some files fill up to four dimensions with ones
            }
            found.push((name, shape, r.u32()?, r.u64()?));
        }
        let data = r.at.next_multiple_of(align);
        let mut out = TensorFiles { files: vec![], tensors: HashMap::new() };
        for (name, shape, kind, offset) in found {
            let count = shape.iter().try_fold(1u64, |n, &d| n.checked_mul(d as u64)).context("damaged GGUF header")?;
            // Unknown formats are reported only if the tensor is needed.
            let other = format!("GGUF number {kind}");
            let dtype = match kind {
                0 => "F32",
                1 => "F16",
                30 => "BF16",
                2 => "Q4_0",
                8 => "Q8_0",
                12 => "Q4_K",
                13 => "Q5_K",
                14 => "Q6_K",
                18 => "IQ3_XXS",
                23 => "IQ4_XS",
                _ => &other,
            };
            let bytes = match (dtype, gguf_formats::size(dtype)) {
                ("F32", _) => count.checked_mul(4),
                ("F16" | "BF16", _) => count.checked_mul(2),
                (_, Some((bytes, weights))) => (count / weights).checked_mul(bytes),
                _ => Some(0),
            };
            let start = data.checked_add(offset).context("damaged GGUF header")?;
            let end = bytes.and_then(|b| start.checked_add(b)).context("damaged GGUF header")?;
            ensure!(end <= size, "tensor {name} is damaged");
            out.tensors.insert(name, Info { file: 0, dtype: dtype.into(), shape, start, end });
        }
        out.files.push(file);
        Ok(out)
    }

    /// Renames tensors: `names` pairs the name to use with the name in the file.
    pub fn rename(&mut self, names: impl Iterator<Item = (String, String)>) {
        let names: Vec<_> = names.collect();
        let mut renamed = HashMap::new();
        for (new, old) in names {
            if let Some(t) = self.tensors.remove(&old) {
                renamed.insert(new, t);
            }
        }
        self.tensors.extend(renamed);
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|t| t.shape.as_slice())
    }

    /// Reads `count` equal matrices as one, padding each to a multiple of 64 rows. They are stored
    /// either separately, with `{}` in `name` standing for their number, or as one 3-D tensor.
    pub fn read_stack(&self, name: &str, count: usize, rows: usize, cols: usize) -> Result<Vec<f32>> {
        let step = rows.next_multiple_of(crate::ROW_ALIGN) * cols;
        let mut out = vec![0.0; count * step];
        if name.contains("{}") {
            for (i, to) in out.chunks_exact_mut(step).enumerate() {
                let name = name.replace("{}", &i.to_string());
                let shape = self.shape(&name).with_context(|| format!("the model has no tensor {name}"))?;
                ensure!(shape == [rows, cols], "{name} has shape {shape:?}, the adapter expects {:?}", [rows, cols]);
                to[..rows * cols].copy_from_slice(&self.read_f32(&name)?);
            }
        } else {
            let shape = self.shape(name).with_context(|| format!("the model has no tensor {name}"))?;
            ensure!(shape == [count, rows, cols], "{name} has shape {shape:?}, expected {:?}", [count, rows, cols]);
            let all = self.read_f32(name)?;
            for (to, from) in out.chunks_exact_mut(step).zip(all.chunks_exact(rows * cols)) {
                to[..rows * cols].copy_from_slice(from);
            }
        }
        Ok(out)
    }

    /// The tensors a lookup table is stored in: `name` itself, or its parts if it contains `{}`.
    pub fn table_parts(&self, name: &str) -> Vec<String> {
        if !name.contains("{}") {
            return vec![name.into()];
        }
        (0..).map(|i| name.replace("{}", &i.to_string())).take_while(|n| self.tensors.contains_key(n)).collect()
    }

    /// Reads some rows of a matrix that may be too large to read at once.
    pub fn read_rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>> {
        let t = self.tensors.get(name).with_context(|| format!("tensor {name} is missing"))?;
        ensure!(t.shape.len() == 2 && first + count <= t.shape[0], "{name}: rows out of range");
        let row = (t.end - t.start) / t.shape[0].max(1) as u64;
        let part = Info {
            file: t.file,
            dtype: t.dtype.clone(),
            shape: vec![count, t.shape[1]],
            start: t.start + first as u64 * row,
            end: t.start + (first + count) as u64 * row,
        };
        self.read_info(name, &part)
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensors.get(name).with_context(|| format!("tensor {name} is missing"))?;
        self.read_info(name, t)
    }

    fn read_info(&self, name: &str, t: &Info) -> Result<Vec<f32>> {
        let mut raw = vec![0; (t.end - t.start) as usize];
        self.files[t.file].read_exact_at(&mut raw, t.start)?;
        let two = |f: fn([u8; 2]) -> f32| raw.chunks_exact(2).map(|b| f([b[0], b[1]])).collect();
        let v: Vec<f32> = match t.dtype.as_str() {
            "F32" => raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect(),
            "F16" => two(|b| f16::from_le_bytes(b).to_f32()),
            "BF16" => two(|b| bf16::from_le_bytes(b).to_f32()),
            other => match gguf_formats::unpack(other, &raw) {
                Some(v) => v,
                None => bail!("tensor {name} has unsupported type {other}"),
            },
        };
        ensure!(v.len() == t.shape.iter().product::<usize>(), "tensor {name} is damaged");
        Ok(v)
    }
}

/// Walks through a GGUF header. Nothing in it is trusted.
struct Reader<'a> {
    file: &'a File,
    at: u64,
    size: u64,
}

impl Reader<'_> {
    fn bytes(&mut self, n: u64) -> Result<Vec<u8>> {
        ensure!(n <= self.size.saturating_sub(self.at), "the GGUF header is damaged");
        let mut v = vec![0; n as usize];
        self.file.read_exact_at(&mut v, self.at)?;
        self.at += n;
        Ok(v)
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        String::from_utf8(self.bytes(n)?).context("the GGUF header is damaged")
    }

    /// Passes over a value of the given type.
    fn skip(&mut self, kind: u32, depth: u32) -> Result<()> {
        let size = match kind {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => self.u64()?,
            9 => {
                ensure!(depth < 4, "the GGUF header is damaged");
                let (kind, n) = (self.u32()?, self.u64()?);
                for _ in 0..n {
                    self.skip(kind, depth + 1)?;
                }
                return Ok(());
            }
            _ => bail!("the GGUF header has a value of unknown type {kind}"),
        };
        ensure!(size <= self.size.saturating_sub(self.at), "the GGUF header is damaged");
        self.at += size;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    /// A small GGUF file: 16-bit floats, one group of 8-bit weights, and a format Iris refuses.
    fn example() -> Vec<u8> {
        let mut f = b"GGUF".to_vec();
        f.extend(3u32.to_le_bytes());
        f.extend(3u64.to_le_bytes());
        f.extend(2u64.to_le_bytes());
        text(&mut f, "general.alignment");
        f.extend(4u32.to_le_bytes());
        f.extend(64u32.to_le_bytes());
        text(&mut f, "words");
        f.extend(9u32.to_le_bytes()); // a list
        f.extend(8u32.to_le_bytes()); // of strings
        f.extend(2u64.to_le_bytes());
        text(&mut f, "one");
        text(&mut f, "three");
        for (name, dims, kind, offset) in
            [("half", &[2u64, 3][..], 1u32, 0u64), ("eight", &[32, 1], 8, 64), ("other", &[32, 1], 99, 128)]
        {
            text(&mut f, name);
            f.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| f.extend(d.to_le_bytes()));
            f.extend(kind.to_le_bytes());
            f.extend(offset.to_le_bytes());
        }
        f.resize(f.len().next_multiple_of(64), 0);
        (0..6).for_each(|i| f.extend(f16::from_f32(i as f32).to_le_bytes()));
        f.resize(f.len().next_multiple_of(64), 0);
        f.extend(f16::from_f32(0.5).to_le_bytes());
        f.extend((0..32).map(|i| (i as i8 - 16) as u8));
        f.resize(f.len().next_multiple_of(64), 0);
        f
    }

    #[test]
    fn gguf_files_are_read() {
        let path = std::env::temp_dir().join(format!("iris-example-{}.gguf", std::process::id()));
        let full = example();
        std::fs::write(&path, &full).unwrap();
        let mut t = TensorFiles::open_gguf(&path).unwrap();
        t.rename([("new".to_string(), "half".to_string())].into_iter());
        assert_eq!(t.shape("new").unwrap(), [3, 2]);
        assert_eq!(t.read_f32("new").unwrap(), [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
        let want: Vec<f32> = (0..32).map(|i| (i - 16) as f32 * 0.5).collect();
        assert_eq!(t.read_f32("eight").unwrap(), want);
        assert!(t.read_f32("other").unwrap_err().to_string().contains("99"));
        // Cut short anywhere up to the end of the last tensor that is checked, the file must be refused.
        let end = full.len() - 64 + 34;
        for cut in (0..end).filter(|c| c % 7 == 0) {
            std::fs::write(&path, &full[..cut]).unwrap();
            assert!(TensorFiles::open_gguf(&path).is_err(), "accepted a file cut to {cut} bytes");
        }
        std::fs::remove_file(&path).unwrap();
    }
}
