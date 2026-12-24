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

/// Reads tensors from one or more safetensors files.
pub struct SafeTensors {
    files: Vec<File>,
    tensors: HashMap<String, Info>,
}

impl SafeTensors {
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<SafeTensors> {
        let mut out = SafeTensors { files: vec![], tensors: HashMap::new() };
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
            other => bail!("tensor {name} has unsupported type {other}"),
        };
        ensure!(v.len() == t.shape.iter().product::<usize>(), "tensor {name} is damaged");
        Ok(v)
    }
}
