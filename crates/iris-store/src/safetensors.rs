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

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.tensors.get(name).with_context(|| format!("tensor {name} is missing"))?;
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
