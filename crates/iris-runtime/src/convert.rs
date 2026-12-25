//! Turns a Hugging Face model folder into a `.iris` file.
use crate::{Registry, text};
use anyhow::{Context, Result, bail, ensure};
use iris_model::{Files, Op, TensorKind};
use iris_store::{Format, TensorFiles, Writer, quantize};
use std::{collections::HashMap, fs, path::Path};

/// Reads `config.json`, the tokenizer files, and either every `.safetensors` file or one `.gguf` file in `src`.
pub fn convert(
    registry: &Registry,
    src: &Path,
    dst: &Path,
    format: Format,
    mut progress: impl FnMut(usize, usize),
) -> Result<()> {
    let config = fs::read(src.join("config.json")).with_context(|| format!("{} has no config.json", src.display()))?;
    let config: serde_json::Value = serde_json::from_slice(&config).context("reading config.json")?;
    let plan = registry.plan(&config)?;
    let files: Vec<_> = fs::read_dir(src)?.collect::<Result<Vec<_>, _>>()?.into_iter().map(|e| e.path()).collect();
    let of = |kind: &str| -> Vec<_> { files.iter().filter(|p| p.extension().is_some_and(|e| e == kind)).collect() };
    let adapter = registry.adapter(&config)?;
    let gguf = of("safetensors").is_empty();
    // Tensors that the adapter puts together itself, from tensors under their original names.
    let mut derived = HashMap::new();
    let mut derive = |weights: &TensorFiles| -> Result<()> {
        let read = |name: &str| match adapter.gguf_name(name) {
            Some(other) if gguf => weights.read_f32(&other),
            _ => weights.read_f32(name),
        };
        for (i, t) in plan.tensors.iter().enumerate() {
            if t.kind == TensorKind::Table || t.stack.is_some() {
                continue;
            }
            let other = if gguf { adapter.gguf_name(&t.name) } else { None };
            if weights.shape(other.as_ref().unwrap_or(&t.name)).is_none() {
                let v = match adapter.derive(&config, &t.name, &Files { gguf, read: &read }) {
                    Ok(Some(v)) => v,
                    Ok(None) => continue,
                    // Its parts are missing too: see below.
                    Err(_) if plan.only_for_head(i) => continue,
                    Err(e) => return Err(e.context(t.name.clone())),
                };
                let (got, want) = (v.len(), t.rows * t.cols);
                ensure!(got == want, "the adapter made {got} values for {}, which has {want}", t.name);
                derived.insert(t.name.clone(), v);
            }
        }
        Ok(())
    };
    let weights = match (&of("safetensors")[..], &of("gguf")[..]) {
        ([], []) => bail!("{} has no .safetensors or .gguf file", src.display()),
        ([], [file]) => {
            let mut w = TensorFiles::open_gguf(file)?;
            derive(&w)?;
            let named = plan.tensors.iter().filter_map(|t| Some((t.name.clone(), adapter.gguf_name(&t.name)?)));
            w.rename(named);
            w
        }
        ([], _) => bail!("{} has several .gguf files; leave only the one to convert", src.display()),
        (files, _) => {
            let w = TensorFiles::open(files)?;
            derive(&w)?;
            w
        }
    };

    let mut extra = vec![];
    for name in [text::TOKENIZER, text::TOKENIZER_CONFIG, text::CHAT_TEMPLATE, text::GENERATION_CONFIG] {
        match fs::read(src.join(name)) {
            Ok(data) => extra.push((name, data)),
            Err(e) => ensure!(name != text::TOKENIZER, "reading {name}: {e}"),
        }
    }
    // Some files leave out the layers that only serve to guess ahead. The model works without.
    let plan = plan.with_tensors(|name| weights.shape(name).is_some() || derived.contains_key(name));
    let extra: Vec<_> = extra.iter().map(|(n, d)| (*n, d.as_slice())).collect();

    // Shapes are checked before anything is written.
    let mut list = vec![];
    for t in &plan.tensors {
        if t.kind == TensorKind::Table {
            let parts = weights.table_parts(&t.name);
            let rows: usize = parts.iter().filter_map(|p| weights.shape(p)).map(|s| s[0]).sum();
            let fits = rows == t.rows && parts.iter().all(|p| weights.shape(p).is_some_and(|s| s[1..] == [t.cols]));
            ensure!(fits, "{} has {rows} rows, the adapter expects {}x{}", t.name, t.rows, t.cols);
            list.push((t.name.clone(), Format::Rows, t.rows, t.cols));
            continue;
        }
        if t.stack.is_some() {
            // Checked as each part is read.
            list.push((t.name.clone(), format, t.rows, t.cols));
            continue;
        }
        let made = [t.rows, t.cols];
        let shape = match derived.contains_key(&t.name) {
            true => &made[if t.kind == TensorKind::Vector && t.rows == 1 { 1.. } else { 0.. }],
            false => weights.shape(&t.name).with_context(|| format!("the model has no tensor {}", t.name))?,
        };
        // Vectors may be stored with extra dimensions of 1.
        let want = if t.kind == TensorKind::Vector && t.rows == 1 { vec![t.cols] } else { vec![t.rows, t.cols] };
        let shape: Vec<_> = shape.iter().copied().filter(|&d| t.kind != TensorKind::Vector || d != 1).collect();
        ensure!(shape == want, "{} has shape {shape:?}, the adapter expects {want:?}", t.name);
        let ends = plan.ops.iter().any(|op| match op {
            Op::Embed { table, .. } => plan.tensors[table.0].name == t.name,
            Op::Linear { w, out, .. } => *out == plan.logits && plan.tensors[w.0].name == t.name,
            _ => false,
        });
        // The first and last matrix matter most, so they keep 8 bits.
        let format = match t.kind {
            TensorKind::Vector => Format::F32,
            _ if ends => Format::Q8,
            _ => format,
        };
        list.push((t.name.clone(), format, t.rows, t.cols));
    }
    // Written under another name first, so a failed conversion never looks finished.
    let part = dst.with_extension("iris.part");
    let mut w = Writer::create(&part, config, &list, &extra)?;
    for (i, (name, format, rows, cols)) in list.iter().enumerate() {
        if *format == Format::Rows {
            // Tables can be far larger than memory.
            const CHUNK: usize = 1 << 18;
            for part in weights.table_parts(name) {
                let n = weights.shape(&part).map_or(0, |s| s[0]);
                for first in (0..n).step_by(CHUNK) {
                    let count = CHUNK.min(n - first);
                    w.write_part(&quantize(&weights.read_rows(&part, first, count)?, count, *cols, *format)?)?;
                }
            }
            progress(i + 1, list.len());
            continue;
        }
        let mut values = match (derived.remove(name), plan.tensors[i].stack) {
            (Some(v), _) => v,
            (_, Some((count, each))) => weights.read_stack(name, count, each, *cols)?,
            _ => weights.read_f32(name)?,
        };
        if !gguf {
            plan.tensors[i].adjust.apply(&mut values);
        }
        let data = quantize(&values, *rows, *cols, *format).with_context(|| name.clone())?;
        w.write(&data)?;
        progress(i + 1, list.len());
    }
    w.finish()?;
    fs::rename(&part, dst)?;
    Ok(())
}
