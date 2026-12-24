//! Turns a Hugging Face model folder into a `.iris` file.
use crate::{Registry, text};
use anyhow::{Context, Result, ensure};
use iris_model::TensorKind;
use iris_store::{Format, SafeTensors, Writer, quantize};
use std::{fs, path::Path};

/// Reads `config.json`, the tokenizer files and every `.safetensors` file in `src`.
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
    let mut files: Vec<_> = fs::read_dir(src)?.collect::<Result<Vec<_>, _>>()?.into_iter().map(|e| e.path()).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "safetensors"));
    files.sort();
    ensure!(!files.is_empty(), "{} has no .safetensors files", src.display());
    let weights = SafeTensors::open(&files)?;

    let mut extra = vec![];
    for name in [text::TOKENIZER, text::TOKENIZER_CONFIG, text::CHAT_TEMPLATE, text::GENERATION_CONFIG] {
        match fs::read(src.join(name)) {
            Ok(data) => extra.push((name, data)),
            Err(e) => ensure!(name != text::TOKENIZER, "reading {name}: {e}"),
        }
    }
    let extra: Vec<_> = extra.iter().map(|(n, d)| (*n, d.as_slice())).collect();

    // Shapes are checked before anything is written.
    let mut list = vec![];
    for t in &plan.tensors {
        if t.stack.is_some() {
            // Checked as each part is read.
            list.push((t.name.clone(), format, t.rows, t.cols));
            continue;
        }
        let shape = weights.shape(&t.name).with_context(|| format!("the model has no tensor {}", t.name))?;
        let want = if t.kind == TensorKind::Vector { vec![t.cols] } else { vec![t.rows, t.cols] };
        ensure!(shape == want, "{} has shape {shape:?}, the adapter expects {want:?}", t.name);
        list.push((t.name.clone(), if t.kind == TensorKind::Vector { Format::F32 } else { format }, t.rows, t.cols));
    }
    // Written under another name first, so a failed conversion never looks finished.
    let part = dst.with_extension("iris.part");
    let mut w = Writer::create(&part, config, &list, &extra)?;
    for (i, (name, format, rows, cols)) in list.iter().enumerate() {
        let values = match plan.tensors[i].stack {
            Some((count, each)) => weights.read_stack(name, count, each, *cols)?,
            None => weights.read_f32(name)?,
        };
        let data = quantize(&values, *rows, *cols, *format).with_context(|| name.clone())?;
        w.write(&data)?;
        progress(i + 1, list.len());
    }
    w.finish()?;
    fs::rename(&part, dst)?;
    Ok(())
}
