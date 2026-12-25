//! Settings of single models, kept next to the model file so they move along with it.
use crate::{Config, Registry};
use anyhow::{Context as _, Result, ensure};
use iris_store::Store;
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// `<model>.settings.json`
#[derive(Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Settings {
    #[serde(skip_serializing_if = "Option::is_none")]
    ctx: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seqs: Option<usize>,
}

fn path(model: &Path) -> PathBuf {
    model.with_extension("settings.json")
}

fn read(model: &Path) -> Result<Settings> {
    let path = path(model);
    match fs::read(&path) {
        Ok(d) => serde_json::from_slice(&d).with_context(|| format!("reading {}", path.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Settings::default()),
        Err(e) => Err(e).with_context(|| format!("reading {}", path.display())),
    }
}

/// What a model is loaded with, if the GPU has room for that many conversations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Limits {
    pub ctx: usize,
    pub seqs: usize,
}

impl Limits {
    pub fn of(registry: &Registry, c: &Config, model: &Path, config: &serde_json::Value) -> Result<Limits> {
        let own = read(model)?;
        let max = registry.adapter(config)?.max_ctx(config).unwrap_or(usize::MAX);
        Ok(Limits { ctx: own.ctx.unwrap_or(c.ctx).min(max).max(2), seqs: own.seqs.unwrap_or(c.seqs).max(1) })
    }
}

/// A model's context size.
#[derive(Clone, Debug)]
pub struct Context {
    /// Longest conversation in tokens.
    pub ctx: usize,
    /// The most conversations at once.
    pub seqs: usize,
    /// Set for this model, rather than the default.
    pub own: bool,
    /// The longest context the model was made for, if its config says.
    pub max: Option<usize>,
    /// Bytes of VRAM each conversation takes.
    pub bytes: u64,
}

fn open(config: &Config, model: &str) -> Result<(PathBuf, Store)> {
    let path = config.models.join(format!("{model}.iris"));
    ensure!(path.exists(), "there is no model {model:?} in {}", config.models.display());
    let store = Store::open(&path)?;
    Ok((path, store))
}

pub fn context(registry: &Registry, config: &Config, model: &str) -> Result<Context> {
    let (path, store) = open(config, model)?;
    let l = Limits::of(registry, config, &path, store.config())?;
    let plan = registry.plan(store.config())?.with_tensors(|name| store.get(name).is_ok());
    let bytes = iris_gpu::conversation_bytes(&plan, &config.options(&plan, l));
    let max = registry.adapter(store.config())?.max_ctx(store.config());
    Ok(Context { ctx: l.ctx, seqs: l.seqs, own: read(&path)?.ctx.is_some(), max, bytes })
}

/// Sets a model's context size, or returns it to the default with `None`. Sizes above the model's maximum are lowered
/// to it. `seqs` stays as it is if `None`, unless `ctx` returns to the default too. A running server follows as soon as the model has nothing to do.
pub fn set_context(
    registry: &Registry,
    config: &Config,
    model: &str,
    ctx: Option<usize>,
    seqs: Option<usize>,
) -> Result<Context> {
    ensure!(
        ctx.is_none_or(|n| n > 1) && seqs != Some(0),
        "the context size and number of conversations must be positive"
    );
    let (file, store) = open(config, model)?;
    let max = registry.adapter(store.config())?.max_ctx(store.config()).unwrap_or(usize::MAX);
    let kept = if ctx.is_some() { read(&file)?.seqs } else { None };
    let settings = Settings { ctx: ctx.map(|n| n.min(max)), seqs: seqs.or(kept) };
    let path = path(&file);
    let part = path.with_extension("part");
    fs::write(&part, serde_json::to_vec_pretty(&settings)?).with_context(|| format!("writing {}", part.display()))?;
    fs::rename(&part, &path).with_context(|| format!("writing {}", path.display()))?;
    context(registry, config, model)
}
