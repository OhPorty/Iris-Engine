//! Runs models for a game: loads them on demand, shares each GPU step between requests, reuses
//! prompts that have already been processed, and unloads what nobody is using.
mod convert;
mod draft;
mod engine;
mod sample;
mod settings;
mod text;

pub use convert::convert;
pub use engine::{
    Config, Done, Engine, Error, ErrorCode, Event, Lease, Level, ModelStatus, Precision, Prompt, Reason, Request,
    Running, State,
};
pub use sample::Sampling;
pub use settings::{Context as ModelContext, context, set_context};
pub use text::{Format, Message};

use anyhow::{Context, Result};
use iris_model::{Adapter, Plan};
use std::{collections::HashMap, sync::Arc};

/// The model architectures this build supports. Iris itself ships with none.
#[derive(Clone, Default)]
pub struct Registry(HashMap<String, Arc<dyn Adapter>>);

impl Registry {
    pub fn new() -> Registry {
        Registry::default()
    }

    /// `architecture` is the name under `architectures` in the model's `config.json`.
    pub fn with(mut self, architecture: &str, adapter: impl Adapter + 'static) -> Registry {
        self.0.insert(architecture.into(), Arc::new(adapter));
        self
    }

    pub fn plan(&self, config: &serde_json::Value) -> Result<Plan> {
        self.adapter(config)?.plan(config)
    }

    fn adapter(&self, config: &serde_json::Value) -> Result<&Arc<dyn Adapter>> {
        let name = config["architectures"][0].as_str().context("config.json doesn't name an architecture")?;
        self.0.get(name).with_context(|| {
            let mut known: Vec<_> = self.0.keys().map(String::as_str).collect();
            known.sort();
            let known = if known.is_empty() { "none".into() } else { known.join(", ") };
            format!("no adapter for {name}; this build supports: {known}")
        })
    }
}
