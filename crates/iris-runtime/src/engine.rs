//! The engine thread: owns every model on one GPU and decides what each step works on.
use crate::{
    Registry,
    draft::{self, Pace, Source},
    sample::{Sampler, Sampling},
    settings::Limits,
    text::{Format, Message, Text},
};
use anyhow::{Context, Result, anyhow, ensure};
use iris_gpu::{Gpu, GpuModel, Options};
use iris_model::{Plan, Token};
use iris_store::Store;
use llguidance::Matcher;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fmt, fs,
    io::Read,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Precision {
    Auto,
    Fast,
    Precise,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Config {
    /// Folder of `.iris` files. A model's name is its file name without the extension.
    pub models: PathBuf,
    /// Folder for baked prompts.
    pub cache: PathBuf,
    /// The most conversations kept in VRAM per model, and so the most requests that run at once. Fewer if the GPU
    /// has no room for that many of this length. Can be set per model.
    pub seqs: usize,
    /// Longest conversation in tokens, for models without a size of their own; see `set_context`. Never more than the
    /// model's maximum.
    pub ctx: usize,
    /// Most tokens processed per step.
    pub batch: usize,
    /// Most prompt tokens per step while others are waiting for their next token.
    pub shared_batch: usize,
    /// Requests that may wait per model.
    pub queue: usize,
    /// Seconds without use before a model leaves VRAM.
    pub hot_idle: f32,
    /// Further seconds before it leaves system memory.
    pub warm_idle: f32,
    /// Keep a copy in system memory for fast reloading. Doesn't apply to models that are partly there anyway
    /// because they don't fit in VRAM.
    pub keep_warm: bool,
    /// Most VRAM a model may take, in megabytes. By default, what is free. Weights beyond it stay in system
    /// memory, which suits mixture-of-experts models and slows others down a lot.
    pub vram_mb: Option<f32>,
    /// Megabytes of VRAM that are always left free for the driver, the desktop and other programs.
    pub vram_headroom_mb: usize,
    /// Megabytes of system memory for recently used rows of each on-disk lookup table.
    pub table_cache_mb: usize,
    /// "fast" (8-bit layer inputs) or "precise" (16-bit; prompts are read more slowly). "auto" means fast, which has cost
    /// next to nothing with every real model measured so far.
    pub precision: Precision,
    /// Write faster by guessing a few tokens and checking them all in one step: with a model's own extra layers for that
    /// (MTP), or with fewer loops for looped models. Results stay the same. Only used while it helps.
    pub draft: bool,
    /// Guess as far as possible even where it isn't faster. For testing.
    pub draft_always: bool,
    /// Bits per value for attention's cache of keys and values: 8 or 16. 8 takes about half the memory.
    pub kv_bits: u8,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            models: "models".into(),
            cache: "cache".into(),
            seqs: 8,
            ctx: 32 << 10,
            batch: 256,
            shared_batch: 64,
            queue: 256,
            hot_idle: 60.0,
            warm_idle: 600.0,
            keep_warm: true,
            vram_mb: None,
            vram_headroom_mb: 500,
            table_cache_mb: 64,
            precision: Precision::Auto,
            draft: true,
            draft_always: false,
            kv_bits: 8,
        }
    }
}

impl Config {
    /// How to load a model with these limits.
    pub(crate) fn options(&self, plan: &Plan, limits: Limits) -> Options {
        Options {
            seqs: limits.seqs,
            ctx: limits.ctx,
            batch: self.batch,
            precision: match self.precision {
                Precision::Auto => iris_gpu::Precision::Auto,
                Precision::Fast => iris_gpu::Precision::Fast,
                Precision::Precise => iris_gpu::Precision::Precise,
            },
            guesses: self.draft && draft::source(plan).is_some(),
            kv8: self.kv_bits == 8,
            table_cache: self.table_cache_mb << 20,
            vram: self.vram_mb.map(|m| (m.max(0.0) * 1048576.0) as u64),
            ..Default::default()
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// On disk only.
    Cold,
    /// In system memory.
    Warm,
    Loading,
    /// In VRAM.
    Ready,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Level {
    Warm,
    Ready,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    /// The request itself is wrong.
    Invalid,
    NotFound,
    /// Too many requests are waiting.
    Busy,
    /// The prompt doesn't fit the context.
    TooLong,
    /// The model was unloaded on request.
    Unloaded,
    Internal,
}

#[derive(Clone, Debug, Serialize)]
pub struct Error {
    pub code: ErrorCode,
    pub message: String,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str(&self.message)
    }
}
impl std::error::Error for Error {}

fn fail<T>(code: ErrorCode, message: impl fmt::Display) -> Result<T, Error> {
    Err(Error { code, message: message.to_string() })
}

fn too_long(tokens: usize, ctx: usize) -> Error {
    let message = format!("the prompt has {tokens} tokens; this model's context is set to {ctx}");
    Error { code: ErrorCode::TooLong, message }
}

fn invalid(e: anyhow::Error) -> Error {
    Error { code: ErrorCode::Invalid, message: format!("{e:#}") }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Reason {
    /// The model finished, hit a stop string, or completed the required format.
    Stop,
    /// `max_tokens` or the context limit was reached.
    Length,
    Cancelled,
    Deadline,
}

#[derive(Clone, Debug, Serialize)]
pub struct Done {
    pub reason: Reason,
    pub prompt_tokens: usize,
    /// Prompt tokens that didn't need processing because they were already cached.
    pub cached_tokens: usize,
    pub output_tokens: usize,
    /// Output tokens dictated by the format, which cost almost nothing.
    pub forced_tokens: usize,
    /// Output tokens that were guessed correctly, which saved a step each.
    pub guessed_tokens: usize,
    /// Milliseconds from the request to the first new text, including any model loading.
    pub first_token_ms: Option<f32>,
    pub total_ms: f32,
}

#[derive(Clone, Debug)]
pub enum Event {
    Text(String),
    Done(Done),
    Error(Error),
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Prompt {
    /// Raw text, special tokens included. Don't put player text here unchecked.
    Prompt(String),
    /// A conversation, formatted by the model's chat template.
    Messages(Vec<Message>),
}

#[derive(Clone, Debug, Deserialize)]
pub struct Request {
    pub model: String,
    #[serde(flatten)]
    pub prompt: Prompt,
    /// Name of a baked prompt to put in front of `prompt`.
    #[serde(default)]
    pub prefix: Option<String>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(flatten)]
    pub sampling: Sampling,
    #[serde(default)]
    pub stop: Vec<String>,
    #[serde(default)]
    pub format: Option<Format>,
    /// Higher goes first.
    #[serde(default)]
    pub priority: i32,
    /// Stop after this long and keep what has been written.
    #[serde(default)]
    pub deadline_ms: Option<u64>,
    /// Passes for looped models.
    #[serde(default)]
    pub loops: Option<usize>,
    /// Options for the model's chat template, such as `enable_thinking`. That one is turned off by itself if
    /// there is a `format`, which leaves no room for thinking first.
    #[serde(default)]
    pub template: serde_json::Map<String, serde_json::Value>,
}

fn default_max_tokens() -> usize {
    256
}

#[derive(Clone, Debug, Serialize)]
pub struct ModelStatus {
    pub name: String,
    pub state: State,
    pub bytes: u64,
    /// Bytes of weights that didn't fit in VRAM and are read from system memory.
    pub spilled: u64,
    /// Longest conversation in tokens and most conversations at once, while loaded.
    pub ctx: Option<usize>,
    pub seqs: Option<usize>,
    pub leases: usize,
    pub running: usize,
    pub waiting: usize,
    pub prefixes: Vec<String>,
    /// Why the last load failed.
    pub error: Option<String>,
}

type Sink = Box<dyn Fn(Event) + Send>;
type StateSink = Box<dyn Fn(State, Option<&str>) + Send>;

enum Work {
    Generate {
        matcher: Option<Matcher>,
        sampler: Sampler,
        max_tokens: usize,
        stop: Vec<String>,
    },
    /// Process the prompt and save the result under this name.
    Bake(String),
}

struct Job {
    /// The model file this was prepared for.
    fingerprint: String,
    limits: Limits,
    text: Arc<Text>,
    tokens: Vec<u32>,
    /// Passes, already checked against the model's limits.
    loops: Option<usize>,
    work: Work,
    sink: Sink,
    cancel: Arc<AtomicBool>,
    priority: i32,
    start: Instant,
    deadline: Option<Instant>,
}

enum Cmd {
    Job(String, Box<Job>),
    Lease(String, u64, StateSink),
    Release(String, u64),
    Prewarm(String, Level),
    Unload(String, mpsc::Sender<()>),
    Status(mpsc::Sender<Vec<ModelStatus>>),
    Forget(String, String, mpsc::Sender<bool>),
    Loaded(String, u64, Loaded),
    /// Only wakes the engine thread, so it notices a cancelled request.
    Wake,
    Stop,
}

struct Loaded {
    fingerprint: String,
    limits: Limits,
    store: Option<Arc<Store>>,
    hot: Result<Option<Box<GpuModel>>>,
}

/// What callers need to prepare a request without waiting for the engine thread.
struct Info {
    path: PathBuf,
    ready: Mutex<Option<Prepared>>,
    prefixes: Mutex<HashMap<String, Arc<Prefix>>>,
}

#[derive(Clone)]
struct Prepared {
    fingerprint: String,
    text: Arc<Text>,
    plan: Arc<Plan>,
    limits: Limits,
}

struct Prefix {
    tokens: Vec<u32>,
    loops: Option<usize>,
    path: PathBuf,
    /// Where the state starts in the file.
    at: u64,
    data: Mutex<Option<Arc<Vec<u8>>>>,
}

#[derive(Serialize, Deserialize)]
struct PrefixHeader {
    version: u32,
    fingerprint: String,
    kv_bits: u8,
    loops: Option<usize>,
    tokens: Vec<u32>,
    bytes: u64,
}

/// Bump when the layout of saved state changes.
const PREFIX_VERSION: u32 = 4;

struct Shared {
    registry: Registry,
    config: Config,
    models: Mutex<HashMap<String, Arc<Info>>>,
}

/// Handle to the engine. Cheap to clone; safe to use from any thread.
#[derive(Clone)]
pub struct Engine {
    tx: mpsc::Sender<Cmd>,
    shared: Arc<Shared>,
    gpu_name: Arc<str>,
    _stop: Arc<StopOnDrop>,
}

struct StopOnDrop(mpsc::Sender<Cmd>, Mutex<Option<thread::JoinHandle<()>>>);
impl Drop for StopOnDrop {
    fn drop(&mut self) {
        let _ = self.0.send(Cmd::Stop);
        if let Some(t) = self.1.lock().unwrap().take() {
            let _ = t.join();
        }
    }
}

/// Keeps a model from being unloaded for as long as it exists.
pub struct Lease {
    tx: mpsc::Sender<Cmd>,
    model: String,
    id: u64,
}
impl Drop for Lease {
    fn drop(&mut self) {
        let _ = self.tx.send(Cmd::Release(std::mem::take(&mut self.model), self.id));
    }
}

/// A request in progress. Dropping it cancels the request.
pub struct Running {
    tx: mpsc::Sender<Cmd>,
    cancel: Arc<AtomicBool>,
}
impl Running {
    pub fn cancel(&self) {
        if !self.cancel.swap(true, Ordering::Relaxed) {
            let _ = self.tx.send(Cmd::Wake);
        }
    }
}
impl Drop for Running {
    fn drop(&mut self) {
        self.cancel();
    }
}

fn valid_name(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.bytes().all(|b| b.is_ascii_alphanumeric() || b"-_.".contains(&b))
        && !s.starts_with('.')
}

impl Engine {
    /// Opens a GPU (the first discrete one if `gpu` is `None`) and starts the engine thread.
    pub fn start(gpu: Option<usize>, registry: Registry, config: Config) -> Result<Engine> {
        ensure!(config.seqs > 0 && config.ctx > 1 && config.batch > 0, "seqs, ctx and batch must be positive");
        ensure!([8, 16].contains(&config.kv_bits), "kv_bits must be 8 or 16");
        ensure!(config.shared_batch > 0, "shared_batch must be positive");
        ensure!(config.hot_idle >= 0.0 && config.warm_idle >= 0.0, "idle times can't be negative");
        fs::read_dir(&config.models).with_context(|| format!("reading models folder {}", config.models.display()))?;
        let (tx, rx) = mpsc::channel();
        let shared = Arc::new(Shared { registry, config, models: Mutex::default() });
        let (opened, result) = mpsc::channel();
        let (worker_shared, worker_tx) = (shared.clone(), tx.clone());
        let t = thread::Builder::new().name("iris-engine".into()).spawn(move || {
            let gpu = match Gpu::open(gpu) {
                Ok(g) => g,
                Err(e) => return drop(opened.send(Err(e))),
            };
            gpu.set_headroom((worker_shared.config.vram_headroom_mb as u64) << 20);
            let _ = opened.send(Ok(gpu.caps.name.clone()));
            let (shared, tx) = (worker_shared, worker_tx);
            let (work, jobs) = mpsc::channel::<Box<dyn FnOnce() + Send>>();
            let run = move || jobs.into_iter().for_each(|job| job());
            let loader = thread::Builder::new().name("iris-loader".into()).spawn(run).expect("starting a thread");
            let loader = Some((work, loader));
            Worker { gpu, shared, tx, models: HashMap::new(), next_load: 0, loader }.run(rx)
        })?;
        let gpu_name = result.recv().context("the engine thread died")??;
        let stop = StopOnDrop(tx.clone(), Mutex::new(Some(t)));
        Ok(Engine { _stop: Arc::new(stop), tx, shared, gpu_name: gpu_name.into() })
    }

    pub fn gpu_name(&self) -> &str {
        &self.gpu_name
    }

    /// Finds a model, noticing files added since the last call.
    fn info(&self, name: &str) -> Result<Arc<Info>, Error> {
        self.shared.scan();
        match self.shared.models.lock().unwrap().get(name) {
            Some(m) => Ok(m.clone()),
            None => fail(ErrorCode::NotFound, format!("there is no model named {name:?}")),
        }
    }

    fn send(&self, cmd: Cmd) -> Result<(), Error> {
        self.tx.send(cmd).or_else(|_| fail(ErrorCode::Internal, "the engine has stopped"))
    }

    /// Loads a model and keeps it loaded until the lease is dropped. `on_state` hears every change,
    /// starting with the current state, along with the reason if a load failed.
    pub fn lease(&self, model: &str, on_state: impl Fn(State, Option<&str>) + Send + 'static) -> Result<Lease, Error> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        self.info(model)?;
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        self.send(Cmd::Lease(model.into(), id, Box::new(on_state)))?;
        Ok(Lease { tx: self.tx.clone(), model: model.into(), id })
    }

    /// Starts loading without waiting. The idle timer applies as usual.
    pub fn prewarm(&self, model: &str, level: Level) -> Result<(), Error> {
        self.info(model)?;
        self.send(Cmd::Prewarm(model.into(), level))
    }

    /// Frees a model now, ending its requests.
    pub fn unload(&self, model: &str) -> Result<(), Error> {
        self.info(model)?;
        let (tx, rx) = mpsc::channel();
        self.send(Cmd::Unload(model.into(), tx))?;
        rx.recv().or_else(|_| fail(ErrorCode::Internal, "the engine has stopped"))
    }

    pub fn status(&self) -> Result<Vec<ModelStatus>, Error> {
        self.shared.scan();
        let (tx, rx) = mpsc::channel();
        self.send(Cmd::Status(tx))?;
        rx.recv().or_else(|_| fail(ErrorCode::Internal, "the engine has stopped"))
    }

    /// Starts writing. `sink` runs on the engine thread, so it must return quickly. It receives any
    /// number of `Text` events, then exactly one `Done` or `Error`. Loads the model if needed.
    pub fn generate(&self, r: Request, sink: impl Fn(Event) + Send + 'static) -> Result<Running, Error> {
        let start = Instant::now();
        let info = self.info(&r.model)?;
        let p =
            self.shared.prepare(&info).map_err(|e| Error { code: ErrorCode::Internal, message: format!("{e:#}") })?;
        let mut loops = r.loops;
        let mut tokens = vec![];
        if let Some(name) = &r.prefix {
            let Some(prefix) = self.shared.prefixes(&info, &p).get(name).cloned() else {
                return fail(ErrorCode::NotFound, format!("there is no prefix named {name:?}"));
            };
            loops = loops.or(prefix.loops);
            tokens = prefix.tokens.clone();
        }
        let encoded = match &r.prompt {
            Prompt::Prompt(t) => p.text.encode(t, tokens.is_empty()),
            Prompt::Messages(_) if r.prefix.is_some() => {
                Err(anyhow!("`prefix` works with `prompt`; `messages` reuse baked prompts by themselves"))
            }
            Prompt::Messages(m) => {
                let mut options = r.template.clone();
                if r.format.is_some() {
                    options.entry("enable_thinking").or_insert(false.into());
                }
                p.text.chat(m, true, &options)
            }
        };
        tokens.extend(encoded.map_err(invalid)?);
        if r.max_tokens == 0 {
            return fail(ErrorCode::Invalid, "max_tokens must be at least 1");
        }
        if r.stop.iter().any(String::is_empty) {
            return fail(ErrorCode::Invalid, "stop strings can't be empty");
        }
        let matcher = r.format.as_ref().map(|f| p.text.matcher(f)).transpose().map_err(invalid)?;
        let work =
            Work::Generate { matcher, sampler: Sampler::new(r.sampling), max_tokens: r.max_tokens, stop: r.stop };
        let deadline = r.deadline_ms.map(|ms| start + Duration::from_millis(ms.min(86_400_000)));
        self.submit(
            r.model,
            &p,
            Job {
                fingerprint: p.fingerprint.clone(),
                limits: p.limits,
                text: p.text.clone(),
                tokens,
                loops,
                work,
                sink: Box::new(sink),
                cancel: Arc::default(),
                priority: r.priority,
                start,
                deadline,
            },
        )
    }

    /// Processes a prompt once and stores the result, so requests starting with it skip that work,
    /// even after a restart. Finishes with `Done` or `Error`.
    pub fn bake(
        &self,
        model: &str,
        name: &str,
        prompt: &Prompt,
        loops: Option<usize>,
        sink: impl Fn(Event) + Send + 'static,
    ) -> Result<Running, Error> {
        if !valid_name(name) {
            return fail(ErrorCode::Invalid, "prefix names use up to 64 letters, digits, '-', '_' and '.'");
        }
        let info = self.info(model)?;
        let p =
            self.shared.prepare(&info).map_err(|e| Error { code: ErrorCode::Internal, message: format!("{e:#}") })?;
        let tokens = match prompt {
            Prompt::Prompt(t) => p.text.encode(t, true),
            Prompt::Messages(m) => p.text.chat(m, false, &Default::default()),
        }
        .map_err(invalid)?;
        let work = Work::Bake(name.into());
        self.submit(
            model.into(),
            &p,
            Job {
                fingerprint: p.fingerprint.clone(),
                limits: p.limits,
                text: p.text.clone(),
                tokens,
                loops,
                work,
                sink: Box::new(sink),
                cancel: Arc::default(),
                priority: 0,
                start: Instant::now(),
                deadline: None,
            },
        )
    }

    /// Deletes a baked prompt. Returns whether it existed.
    pub fn forget(&self, model: &str, name: &str) -> Result<bool, Error> {
        let info = self.info(model)?;
        let p = self.shared.prepare(&info).map_err(invalid)?;
        self.shared.prefixes(&info, &p);
        let (tx, rx) = mpsc::channel();
        self.send(Cmd::Forget(model.into(), name.into(), tx))?;
        rx.recv().or_else(|_| fail(ErrorCode::Internal, "the engine has stopped"))
    }

    fn submit(&self, model: String, p: &Prepared, mut job: Job) -> Result<Running, Error> {
        if job.tokens.is_empty() {
            return fail(ErrorCode::Invalid, "the prompt is empty");
        }
        if job.tokens.len() >= p.limits.ctx {
            return Err(too_long(job.tokens.len(), p.limits.ctx));
        }
        // Different spellings of the same setting must share cached work.
        let mut resolved = None;
        for s in p.plan.sections.iter().filter(|s| s.loops.max > 1) {
            resolved = Some(s.loops.resolve(job.loops).map_err(invalid)?);
        }
        job.loops = resolved;
        let running = Running { tx: self.tx.clone(), cancel: job.cancel.clone() };
        self.send(Cmd::Job(model, Box::new(job)))?;
        Ok(running)
    }
}

impl Shared {
    fn scan(&self) {
        let Ok(dir) = fs::read_dir(&self.config.models) else { return };
        let mut models = self.models.lock().unwrap();
        for path in dir.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "iris")) {
            let Some(name) = path.file_stem().and_then(|s| s.to_str()).filter(|n| valid_name(n)) else { continue };
            models
                .entry(name.into())
                .or_insert_with(|| Arc::new(Info { path, ready: Mutex::default(), prefixes: Mutex::default() }));
        }
        models.retain(|_, m| m.path.exists());
    }

    /// The tokenizer and plan, loaded on first use and again if the file is replaced.
    fn prepare(&self, info: &Info) -> Result<Prepared> {
        let store = Store::open(&info.path)?;
        let limits = Limits::of(&self.registry, &self.config, &info.path, store.config())?;
        let mut ready = info.ready.lock().unwrap();
        if let Some(p) = ready.as_mut().filter(|p| p.fingerprint == store.fingerprint()) {
            if p.limits != limits {
                p.limits = limits;
                info.prefixes.lock().unwrap().clear(); // others may fit now; they are read from disk again
            }
            return Ok(p.clone());
        }
        let plan = self.registry.plan(store.config())?.with_tensors(|name| store.get(name).is_ok());
        let text = Text::load(&store, plan.vocab)?;
        info.prefixes.lock().unwrap().clear();
        let fingerprint = store.fingerprint().into();
        let p = Prepared { fingerprint, text: Arc::new(text), plan: Arc::new(plan), limits };
        *ready = Some(p.clone());
        Ok(p)
    }

    fn prefix_dir(&self, info: &Info) -> PathBuf {
        self.config.cache.join(info.path.file_stem().unwrap_or_default())
    }

    /// Baked prompts for this exact model file, picking up any saved by an earlier run.
    fn prefixes(&self, info: &Info, p: &Prepared) -> HashMap<String, Arc<Prefix>> {
        let mut known = info.prefixes.lock().unwrap();
        if known.is_empty() {
            for path in fs::read_dir(self.prefix_dir(info)).into_iter().flatten().flatten().map(|e| e.path()) {
                let name = path.file_stem().and_then(|s| s.to_str()).unwrap_or_default().to_string();
                if path.extension().is_some_and(|e| e == "prefix") && valid_name(&name) {
                    // Files from another model version, or damaged ones, are simply not used.
                    if let Ok(prefix) =
                        read_prefix(&path, &p.fingerprint, self.config.kv_bits, p.limits.ctx, p.plan.vocab)
                    {
                        known.insert(name, Arc::new(prefix));
                    }
                }
            }
        }
        known.clone()
    }
}

fn read_prefix(path: &Path, fingerprint: &str, kv_bits: u8, ctx: usize, vocab: usize) -> Result<Prefix> {
    let mut f = fs::File::open(path)?;
    let mut n = [0; 8];
    f.read_exact(&mut n)?;
    let (n, size) = (u64::from_le_bytes(n), f.metadata()?.len());
    ensure!(n <= size - 8, "damaged");
    let mut json = vec![0; n as usize];
    f.read_exact(&mut json)?;
    let h: PrefixHeader = serde_json::from_slice(&json)?;
    ensure!(
        h.version == PREFIX_VERSION && h.fingerprint == fingerprint && h.kv_bits == kv_bits,
        "made for another model"
    );
    ensure!(h.bytes == size - 8 - n && h.tokens.len() < ctx, "doesn't fit");
    ensure!(h.tokens.iter().all(|&t| (t as usize) < vocab), "damaged");
    Ok(Prefix { tokens: h.tokens, loops: h.loops, path: path.into(), at: 8 + n, data: Mutex::default() })
}

impl Prefix {
    fn data(&self) -> Result<Arc<Vec<u8>>> {
        let mut d = self.data.lock().unwrap();
        if let Some(d) = d.as_ref() {
            return Ok(d.clone());
        }
        let all = fs::read(&self.path).with_context(|| format!("reading {}", self.path.display()))?;
        ensure!(all.len() as u64 >= self.at, "{} is damaged", self.path.display());
        let v = Arc::new(all[self.at as usize..].to_vec());
        *d = Some(v.clone());
        Ok(v)
    }
}

/// A conversation held in VRAM.
#[derive(Default)]
struct Slot {
    /// Tokens whose state is cached.
    tokens: Vec<u32>,
    loops: Option<usize>,
    busy: bool,
    used: u64,
}

struct Active {
    job: Box<Job>,
    slot: usize,
    /// How many of `job.tokens` have been processed.
    done: usize,
    prompt: usize,
    cached: usize,
    forced: usize,
    guessed: usize,
    /// How often a guess for this request has been right lately.
    luck: f32,
    first: Option<Instant>,
    writer: Writer,
}

/// Turns token bytes into text, holding back incomplete characters and possible stop strings.
#[derive(Default)]
struct Writer {
    pending: Vec<u8>,
}

impl Writer {
    /// Returns text that is safe to send and whether a stop string was completed.
    fn push(&mut self, bytes: &[u8], stop: &[String]) -> (String, bool) {
        self.pending.extend_from_slice(bytes);
        let find = |hay: &[u8], s: &str| hay.windows(s.len()).position(|w| w == s.as_bytes());
        if let Some(at) = stop.iter().filter_map(|s| find(&self.pending, s)).min() {
            let text = String::from_utf8_lossy(&self.pending[..at]).into_owned();
            self.pending.clear();
            return (text, true);
        }
        let held = |s: &String| (1..s.len()).rev().find(|&n| self.pending.ends_with(&s.as_bytes()[..n])).unwrap_or(0);
        let mut keep = self.pending.len() - stop.iter().map(held).max().unwrap_or(0);
        if let Err(e) = std::str::from_utf8(&self.pending[..keep])
            && e.error_len().is_none()
        {
            keep = e.valid_up_to(); // the rest is the start of a character
        }
        (String::from_utf8_lossy(&self.pending.drain(..keep).collect::<Vec<_>>()).into_owned(), false)
    }

    fn flush(&mut self) -> String {
        String::from_utf8_lossy(&std::mem::take(&mut self.pending)).into_owned()
    }
}

struct Model {
    info: Arc<Info>,
    fingerprint: String,
    /// The limits asked for when it was loaded.
    limits: Limits,
    store: Option<Arc<Store>>,
    hot: Option<Box<GpuModel>>,
    /// The load in progress, if any, and what it's for.
    loading: Option<(u64, Level)>,
    leases: HashMap<u64, StateSink>,
    queue: Vec<Box<Job>>,
    active: Vec<Active>,
    slots: Vec<Slot>,
    /// Results of the last step, kept to reuse their memory.
    rows: Vec<Vec<f32>>,
    pace: Pace,
    clock: u64,
    /// When the model was last needed.
    used: Instant,
    error: Option<String>,
    told: Option<State>,
    /// Set after making room for this model once, so a load that can't fit doesn't retry forever.
    retried: bool,
}

impl Model {
    fn state(&self) -> State {
        match (&self.hot, &self.loading, &self.store) {
            (Some(_), ..) => State::Ready,
            (_, Some(_), _) => State::Loading,
            (_, _, Some(_)) => State::Warm,
            _ => State::Cold,
        }
    }

    fn idle(&self) -> bool {
        self.leases.is_empty() && self.queue.is_empty() && self.active.is_empty()
    }

    /// Tells lease holders about a change.
    fn announce(&mut self) {
        let s = self.state();
        if self.told != Some(s) || self.error.is_some() {
            self.told = Some(s);
            for sink in self.leases.values() {
                sink(s, self.error.as_deref());
            }
        }
    }

    fn end(&mut self, i: usize, reason: Reason) {
        let mut a = self.active.swap_remove(i);
        if reason != Reason::Stop {
            let rest = a.writer.flush();
            if !rest.is_empty() {
                (a.job.sink)(Event::Text(rest));
            }
        }
        self.release(&a);
        let done = done(&a.job, reason, a.prompt, a.cached, a.first);
        (a.job.sink)(Event::Done(Done { forced_tokens: a.forced, guessed_tokens: a.guessed, ..done }));
    }

    /// Frees a conversation's slot, keeping its state for a follow-up.
    fn release(&mut self, a: &Active) {
        self.clock += 1;
        let s = &mut self.slots[a.slot];
        s.tokens = a.job.tokens[..a.done].to_vec();
        s.busy = false;
        s.used = self.clock;
        self.used = Instant::now();
    }

    fn fail_all(&mut self, code: ErrorCode, message: &str) {
        let e = Error { code, message: message.into() };
        for j in self.queue.drain(..).chain(self.active.drain(..).map(|a| a.job)) {
            (j.sink)(Event::Error(e.clone()));
        }
        self.slots.iter_mut().for_each(|s| *s = Slot::default());
        self.used = Instant::now();
    }
}

fn done(job: &Job, reason: Reason, prompt: usize, cached: usize, first: Option<Instant>) -> Done {
    let ms = |t: Instant| (t - job.start).as_secs_f32() * 1e3;
    Done {
        reason,
        prompt_tokens: prompt,
        cached_tokens: cached,
        output_tokens: job.tokens.len() - prompt,
        forced_tokens: 0,
        guessed_tokens: 0,
        first_token_ms: first.map(ms),
        total_ms: ms(Instant::now()),
    }
}

struct Worker {
    gpu: Arc<Gpu>,
    shared: Arc<Shared>,
    tx: mpsc::Sender<Cmd>,
    models: HashMap<String, Model>,
    next_load: u64,
    /// Loads models one at a time. A single long-lived thread, for the reason given in `run`.
    loader: Option<(mpsc::Sender<Box<dyn FnOnce() + Send>>, thread::JoinHandle<()>)>,
}

impl Worker {
    fn run(mut self, rx: mpsc::Receiver<Cmd>) {
        self.serve(&rx);
        for m in self.models.values_mut() {
            m.fail_all(ErrorCode::Internal, "the server is shutting down");
        }
        // NVIDIA's driver can deadlock when a thread that used the device exits while another opens or
        // closes one. So this thread opened it, outlives the only other thread, and closes it here.
        let (work, thread) = self.loader.take().unwrap();
        drop(work);
        let _ = thread.join();
    }

    fn serve(&mut self, rx: &mpsc::Receiver<Cmd>) {
        loop {
            let busy = self.models.values().any(|m| m.hot.is_some() && !(m.active.is_empty() && m.queue.is_empty()));
            let wait = if busy { Duration::ZERO } else { self.next_timer() };
            let mut next = match rx.recv_timeout(wait) {
                Ok(c) => Some(c),
                Err(mpsc::RecvTimeoutError::Timeout) => None,
                Err(mpsc::RecvTimeoutError::Disconnected) => return,
            };
            while let Some(c) = next {
                if matches!(c, Cmd::Stop) {
                    return;
                }
                self.handle(c);
                next = rx.try_recv().ok();
            }
            self.expire();
            let names: Vec<_> = self.models.keys().cloned().collect();
            for name in names {
                self.sweep(&name);
                if let Err(e) = self.step(&name) {
                    // The GPU state can't be trusted after a failed step.
                    let m = self.models.get_mut(&name).unwrap();
                    m.error = Some(format!("{e:#}"));
                    m.hot = None;
                    m.fail_all(ErrorCode::Internal, &format!("{e:#}"));
                    m.announce();
                }
            }
        }
    }

    fn model(&mut self, name: &str) -> Option<&mut Model> {
        if !self.models.contains_key(name) {
            let info = self.shared.models.lock().unwrap().get(name)?.clone();
            let m = Model {
                info,
                fingerprint: String::new(),
                limits: Limits::default(),
                store: None,
                hot: None,
                loading: None,
                leases: HashMap::new(),
                queue: vec![],
                active: vec![],
                slots: vec![],
                rows: vec![],
                pace: Pace::default(),
                clock: 0,
                used: Instant::now(),
                error: None,
                told: None,
                retried: false,
            };
            self.models.insert(name.into(), m);
        }
        self.models.get_mut(name)
    }

    fn handle(&mut self, cmd: Cmd) {
        match cmd {
            Cmd::Job(name, job) => {
                let limit = self.shared.config.queue;
                let Some(m) = self.model(&name) else {
                    return (job.sink)(Event::Error(Error {
                        code: ErrorCode::NotFound,
                        message: "the model was removed".into(),
                    }));
                };
                if m.queue.len() >= limit {
                    return (job.sink)(Event::Error(Error {
                        code: ErrorCode::Busy,
                        message: format!("{limit} requests are already waiting"),
                    }));
                }
                if m.hot.is_some() && m.fingerprint != job.fingerprint {
                    m.fail_all(ErrorCode::Unloaded, "the model file was replaced");
                    (m.hot, m.store) = (None, None);
                }
                // A changed context size applies as soon as nothing is running.
                if m.limits != job.limits && m.active.is_empty() && m.queue.is_empty() {
                    m.hot = None;
                }
                m.queue.push(job);
                self.load(&name, Level::Ready);
            }
            Cmd::Lease(name, id, sink) => {
                let Some(m) = self.model(&name) else { return };
                m.leases.insert(id, sink);
                m.told = None;
                self.load(&name, Level::Ready);
                let m = self.models.get_mut(&name).unwrap();
                m.announce();
            }
            Cmd::Release(name, id) => {
                if let Some(m) = self.models.get_mut(&name) {
                    m.leases.remove(&id);
                    m.used = Instant::now();
                }
            }
            Cmd::Prewarm(name, level) => {
                if let Some(m) = self.model(&name) {
                    m.used = Instant::now();
                    self.load(&name, level);
                }
            }
            Cmd::Unload(name, reply) => {
                if let Some(m) = self.models.get_mut(&name) {
                    m.fail_all(ErrorCode::Unloaded, "the model was unloaded");
                    (m.hot, m.store, m.loading) = (None, None, None);
                    // Skipped if someone is using it right now; it is only a cache.
                    m.info.ready.try_lock().map(|mut r| *r = None).ok();
                    m.announce();
                }
                let _ = reply.send(());
            }
            Cmd::Status(reply) => {
                let infos = self.shared.models.lock().unwrap().clone();
                let mut out: Vec<_> = infos
                    .into_iter()
                    .map(|(name, info)| {
                        let m = self.models.get(&name);
                        let mut prefixes: Vec<_> = info.prefixes.lock().unwrap().keys().cloned().collect();
                        prefixes.sort();
                        ModelStatus {
                            state: m.map_or(State::Cold, Model::state),
                            bytes: fs::metadata(&info.path).map_or(0, |d| d.len()),
                            spilled: m.and_then(|m| m.hot.as_ref()).map_or(0, |h| h.spilled()),
                            ctx: m.and_then(|m| m.hot.as_ref()).map(|h| h.options().ctx),
                            seqs: m.and_then(|m| m.hot.as_ref()).map(|h| h.options().seqs),
                            leases: m.map_or(0, |m| m.leases.len()),
                            running: m.map_or(0, |m| m.active.len()),
                            waiting: m.map_or(0, |m| m.queue.len()),
                            error: m.and_then(|m| m.error.clone()),
                            prefixes,
                            name,
                        }
                    })
                    .collect();
                out.sort_by(|a, b| a.name.cmp(&b.name));
                let _ = reply.send(out);
            }
            Cmd::Forget(name, prefix, reply) => {
                let info = self.shared.models.lock().unwrap().get(&name).cloned();
                let gone = info.and_then(|i| i.prefixes.lock().unwrap().remove(&prefix));
                let _ = reply.send(gone.is_some_and(|p| fs::remove_file(&p.path).is_ok()));
            }
            Cmd::Loaded(name, id, l) => self.loaded(&name, id, l),
            Cmd::Wake | Cmd::Stop => {}
        }
    }

    /// Starts loading in the background unless the model is already there or on its way.
    fn load(&mut self, name: &str, level: Level) {
        let m = self.models.get_mut(name).unwrap();
        let there = m.hot.is_some() || (level == Level::Warm && m.store.is_some());
        if there || m.loading.is_some_and(|(_, l)| l >= level) {
            return;
        }
        if level == Level::Ready {
            // Better to unload a model nobody is using than to leave part of this one outside VRAM.
            let size = Store::open(&m.info.path).map_or(0, |s| s.size());
            let limits = m.info.ready.try_lock().ok().and_then(|p| p.as_ref().map(|p| (p.plan.clone(), p.limits)));
            let size = size
                + limits.map_or(0, |(p, l)| {
                    l.seqs as u64 * iris_gpu::conversation_bytes(&p, &self.shared.config.options(&p, l))
                });
            if self.gpu.available_vram() < size + size / 4 + (200 << 20) {
                for (_, o) in self.models.iter_mut().filter(|(n, o)| *n != name && o.hot.is_some() && o.idle()) {
                    o.hot = None;
                    o.announce();
                }
            }
        }
        let m = self.models.get_mut(name).unwrap();
        self.next_load += 1;
        let id = self.next_load;
        m.loading = Some((id, level));
        m.error = None;
        m.announce();
        let (gpu, shared, info, tx, store) =
            (self.gpu.clone(), self.shared.clone(), m.info.clone(), self.tx.clone(), m.store.clone());
        let name = name.to_string();
        let work = Box::new(move || {
            let mut out = Loaded { fingerprint: String::new(), limits: Limits::default(), store, hot: Ok(None) };
            out.hot = (|| {
                let c = &shared.config;
                let prepared = shared.prepare(&info)?;
                shared.prefixes(&info, &prepared);
                out.limits = prepared.limits;
                // A copy in memory is only good while the file is the same.
                let mut fresh = Store::open(&info.path)?;
                out.fingerprint = fresh.fingerprint().into();
                if out.store.as_ref().is_none_or(|s| s.fingerprint() != fresh.fingerprint()) {
                    let fits = fresh.size() < gpu.available_vram();
                    if (c.keep_warm && fits) || level == Level::Warm {
                        fresh.warm()?;
                    }
                    out.store = Some(Arc::new(fresh));
                }
                if level == Level::Warm {
                    return Ok(None);
                }
                let mut opt = c.options(&prepared.plan, prepared.limits);
                let store = out.store.as_ref().unwrap();
                // Guessing helps less than having the weights in VRAM.
                opt.guesses &= GpuModel::fits(&gpu, &prepared.plan, store.size(), &opt);
                opt.seqs = GpuModel::fitting_seqs(&gpu, &prepared.plan, store.size(), &opt)?;
                Ok(Some(Box::new(GpuModel::load(&gpu, (*prepared.plan).clone(), store, opt)?)))
            })();
            // Weights already in system memory don't need a second copy there.
            let spilled = matches!(&out.hot, Ok(Some(m)) if m.spilled() > 0);
            if (spilled || !shared.config.keep_warm) && level == Level::Ready {
                out.store = None;
            }
            drop(gpu);
            let _ = tx.send(Cmd::Loaded(name, id, out));
        });
        self.loader.as_ref().unwrap().0.send(work).expect("the loader thread never stops early");
    }

    fn loaded(&mut self, name: &str, id: u64, l: Loaded) {
        let Some(m) = self.models.get_mut(name) else { return };
        if m.loading.is_none_or(|(i, _)| i != id) {
            return; // unloaded, or replaced by a later load, in the meantime
        }
        m.loading = None;
        m.store = l.store;
        m.fingerprint = l.fingerprint;
        m.limits = l.limits;
        match l.hot {
            Ok(hot) => {
                if let Some(h) = &hot {
                    m.slots = (0..h.options().seqs).map(|_| Slot::default()).collect();
                    m.hot = hot;
                    m.pace = Pace::default();
                    m.retried = false;
                }
                m.used = Instant::now();
                m.announce();
            }
            Err(e) => {
                // Another idle model may be in the way.
                let retry = !m.retried;
                let mut freed = false;
                if retry {
                    for (_, o) in self.models.iter_mut().filter(|(n, o)| *n != name && o.hot.is_some() && o.idle()) {
                        o.hot = None;
                        o.announce();
                        freed = true;
                    }
                }
                let m = self.models.get_mut(name).unwrap();
                if freed {
                    m.retried = true;
                    return self.load(name, Level::Ready);
                }
                m.retried = false;
                let e = format!("loading {name}: {e:#}");
                m.error = Some(e.clone());
                m.fail_all(ErrorCode::Internal, &e);
                m.announce();
            }
        }
    }

    /// Time until something needs attention without a command arriving.
    fn next_timer(&self) -> Duration {
        let c = &self.shared.config;
        let now = Instant::now();
        let mut wait = Duration::from_secs(3600);
        for m in self.models.values() {
            if m.idle() && m.loading.is_none() && (m.hot.is_some() || m.store.is_some()) {
                let limit = if m.hot.is_some() { c.hot_idle } else { c.hot_idle + c.warm_idle };
                wait = wait.min((m.used + Duration::from_secs_f32(limit)).saturating_duration_since(now));
            }
            for j in &m.queue {
                wait = wait.min(j.deadline.map_or(wait, |d| d.saturating_duration_since(now)));
            }
        }
        wait
    }

    /// Unloads models nobody has used for a while.
    fn expire(&mut self) {
        let c = &self.shared.config;
        for m in self.models.values_mut().filter(|m| m.idle() && m.loading.is_none()) {
            let idle = m.used.elapsed().as_secs_f32();
            if m.hot.is_some() && idle >= c.hot_idle {
                m.hot = None;
                m.announce();
            }
            if m.hot.is_none() && m.store.is_some() && idle >= c.hot_idle + c.warm_idle {
                m.store = None;
                m.info.ready.try_lock().map(|mut r| *r = None).ok();
                m.info.prefixes.lock().unwrap().values().for_each(|p| *p.data.lock().unwrap() = None);
                m.announce();
            }
        }
    }

    /// Ends requests that were cancelled or ran out of time.
    fn sweep(&mut self, name: &str) {
        let m = self.models.get_mut(name).unwrap();
        let now = Instant::now();
        let over = |j: &Job| {
            if j.cancel.load(Ordering::Relaxed) {
                Some(Reason::Cancelled)
            } else {
                j.deadline.filter(|d| now >= *d).map(|_| Reason::Deadline)
            }
        };
        for i in (0..m.queue.len()).rev() {
            if let Some(r) = over(&m.queue[i]) {
                let j = m.queue.remove(i);
                (j.sink)(Event::Done(done(&j, r, j.tokens.len(), 0, None)));
                m.used = now;
            }
        }
        for i in (0..m.active.len()).rev() {
            if let Some(r) = over(&m.active[i].job) {
                m.end(i, r);
            }
        }
    }

    /// Gives waiting requests a slot, reusing the longest cached start of each prompt.
    fn admit(m: &mut Model) -> Result<()> {
        m.queue.sort_by_key(|j| std::cmp::Reverse(j.priority)); // stable, so equals stay in order
        while !m.queue.is_empty() && m.slots.iter().any(|s| !s.busy) {
            let job = m.queue.remove(0);
            let hot = m.hot.as_mut().unwrap();
            if job.tokens.len() >= hot.options().ctx {
                // The context size was changed while this model was busy or loading.
                (job.sink)(Event::Error(too_long(job.tokens.len(), hot.options().ctx)));
                continue;
            }
            // At least one token must be processed to get logits.
            let most = job.tokens.len() - matches!(job.work, Work::Generate { .. }) as usize;
            // How much of a cached sequence this prompt can use. State that can't be rewound is only good
            // if the prompt continues from its very end.
            let rewindable = hot.plan().rewindable();
            let common = |t: &[u32]| {
                let n = t.iter().zip(&job.tokens[..most]).take_while(|(a, b)| a == b).count();
                if rewindable || n == t.len() { n } else { 0 }
            };
            let mut best = (0, None); // (length, slot)
            for (i, s) in m.slots.iter().enumerate().filter(|(_, s)| s.loops == job.loops) {
                let n = match m.active.iter().find(|a| a.slot == i) {
                    Some(a) => common(&a.job.tokens[..a.done]),
                    None => common(&s.tokens),
                };
                if n > best.0 && hot.can_cut(i, n) {
                    best = (n, Some(i));
                }
            }
            let baked = m
                .info
                .prefixes
                .lock()
                .unwrap()
                .values()
                .filter(|p| p.loops == job.loops)
                .map(|p| (common(&p.tokens), p.clone()))
                .max_by_key(|p| p.0);
            let oldest = (0..m.slots.len())
                .filter(|&i| !m.slots[i].busy)
                .min_by_key(|&i| (!m.slots[i].tokens.is_empty(), m.slots[i].used))
                .unwrap();
            let (slot, cached) = match (best, baked) {
                // Restoring costs a copy from system memory, so it has to save something.
                (b, Some((n, p))) if n > b.0 => match p.data().and_then(|d| {
                    // Saved state covers the whole prefix; the unused tail is overwritten later.
                    hot.load_state(oldest, p.tokens.len(), p.loops, &d)
                }) {
                    Ok(()) if hot.can_cut(oldest, n) => (oldest, n),
                    Ok(()) => (oldest, 0),
                    Err(_) => (oldest, 0), // a damaged file only costs time
                },
                // Continuing a conversation: take over its slot. If only its beginning matches, copy
                // that instead so the conversation itself stays cached.
                ((n, Some(i)), _) if !m.slots[i].busy && n * 2 >= m.slots[i].tokens.len() => (i, n),
                ((n, Some(i)), _) => {
                    hot.copy_state(i, oldest, n, job.loops)?;
                    (oldest, n)
                }
                _ => (oldest, 0),
            };
            m.slots[slot] = Slot { tokens: vec![], loops: job.loops, busy: true, used: 0 };
            let formatted = matches!(job.work, Work::Generate { matcher: Some(_), .. });
            let prompt = job.tokens.len();
            m.active.push(Active {
                job,
                slot,
                done: cached,
                prompt,
                cached,
                forced: 0,
                guessed: 0,
                luck: m.pace.luck(formatted),
                first: None,
                writer: Writer::default(),
            });
        }
        Ok(())
    }

    /// Processes one batch for a model and hands out the results.
    fn step(&mut self, name: &str) -> Result<()> {
        let config = &self.shared.config;
        let m = self.models.get_mut(name).unwrap();
        if m.hot.is_none() {
            return Ok(());
        }
        Self::admit(m)?;
        if m.active.is_empty() {
            return Ok(());
        }
        // A fully cached prompt being baked has nothing left to process.
        for i in (0..m.active.len()).rev() {
            if m.active[i].done == m.active[i].job.tokens.len() {
                Self::finish_bake(&self.shared, m, i)?;
            }
        }
        if m.active.is_empty() {
            return Ok(());
        }
        // One step uses one loop count. Taking turns by age keeps mixed settings fair.
        m.active.sort_by_key(|a| std::cmp::Reverse(a.job.priority));
        m.clock += 1;
        let mut kinds: Vec<_> = m.active.iter().map(|a| a.job.loops).collect();
        kinds.sort();
        kinds.dedup();
        let loops = kinds[m.clock as usize % kinds.len()];

        // Requests that are writing go first: one token each, or a few when the format forces them.
        let writing = |a: &Active| a.done >= a.prompt;
        let mut share: Vec<(usize, usize)> = vec![];
        let mut room = config.batch;
        for (i, a) in m.active.iter().enumerate().filter(|(_, a)| a.job.loops == loops && writing(a)) {
            let n = (a.job.tokens.len() - a.done).min(room);
            share.push((i, n));
            room -= n;
        }
        if !share.is_empty() {
            room = room.min(config.shared_batch);
        }
        for (i, a) in m.active.iter().enumerate().filter(|(_, a)| a.job.loops == loops && !writing(a)) {
            let n = (a.job.tokens.len() - a.done).min(room);
            share.push((i, n));
            room -= n;
        }
        share.retain(|s| s.1 > 0);
        if Self::draft(m, &share, loops, config)? {
            return Ok(());
        }
        let mut batch = vec![];
        for &(i, n) in &share {
            let a = &m.active[i];
            let last = a.job.tokens.len() - 1;
            let logits = matches!(a.job.work, Work::Generate { .. });
            batch.extend((a.done..a.done + n).map(|p| Token {
                id: a.job.tokens[p],
                seq: a.slot as u32,
                pos: p as u32,
                logits: logits && p == last,
            }));
        }
        // Prompts that need more steps after this one.
        let mut next = vec![];
        for &(i, n) in &share {
            let a = &m.active[i];
            let from = a.done + n;
            let upto = a.job.tokens.len().min(from + config.batch - next.len().min(config.batch));
            next.extend((from..upto).map(|p| Token {
                id: a.job.tokens[p],
                seq: a.slot as u32,
                pos: p as u32,
                logits: false,
            }));
        }
        let hot = m.hot.as_mut().unwrap();
        hot.expect(&next);
        let start = Instant::now();
        hot.forward_into(&batch, loops, &mut m.rows)?;
        m.pace.step(batch.len(), start.elapsed());

        let mut rows = m.rows.iter_mut();

        let mut ended = vec![];
        let mut picking: Vec<_> = (0..m.active.len()).map(|_| None).collect();
        for (i, n) in share {
            let a = &mut m.active[i];
            a.done += n;
            if a.done == a.job.tokens.len() {
                match a.job.work {
                    Work::Bake(_) => ended.push((i, None)),
                    Work::Generate { .. } => picking[i] = rows.next(),
                }
            }
        }
        // Choosing tokens is CPU work that would otherwise grow with every player.
        let ctx = hot.options().ctx;
        let picked: Vec<_> = m
            .active
            .par_iter_mut()
            .zip(picking)
            .enumerate()
            .filter_map(|(i, (a, logits))| logits.map(|l| advance(a, l, ctx).map(|r| (i, r))))
            .collect::<Result<_>>()?;
        ended.extend(picked.into_iter().filter(|(_, r)| r.is_some()));
        ended.sort_by_key(|e| std::cmp::Reverse(e.0));
        for (i, reason) in ended {
            match reason {
                Some(r) => m.end(i, r),
                None => Self::finish_bake(&self.shared, m, i)?,
            }
        }
        Ok(())
    }

    /// Guesses the next few tokens of requests that are writing and checks all of them in one step.
    /// Returns false, having done nothing, if that isn't possible now or wouldn't be faster.
    fn draft(m: &mut Model, share: &[(usize, usize)], loops: Option<usize>, config: &Config) -> Result<bool> {
        let room = config.shared_batch.min(config.batch);
        let hot = m.hot.as_mut().unwrap();
        let ctx = hot.options().ctx;
        let source = draft::source(hot.plan()).filter(|s| match s {
            Source::Head => true,
            Source::Loops(n) => loops.is_some_and(|l| l > *n),
        });
        let Some(source) = source.filter(|_| hot.options().guesses) else { return Ok(false) };
        let ready = |&(i, n): &(usize, usize)| {
            let a = &m.active[i];
            matches!(a.job.work, Work::Generate { .. }) && a.done >= a.prompt && a.done + n == a.job.tokens.len()
        };
        let pending: usize = share.iter().map(|s| s.1).sum();
        if share.is_empty() || pending >= iris_gpu::FEW.min(room) || !share.iter().all(ready) {
            return Ok(false);
        }
        let most = (iris_gpu::FEW.min(room) - pending) / share.len();
        let luck = share.iter().map(|s| m.active[s.0].luck).sum::<f32>() / share.len() as f32;
        let count = if config.draft_always { most } else { m.pace.best(share.len(), pending, most, luck) };
        if count == 0 {
            return Ok(false);
        }

        // Guess, keeping to the format, whose state is taken back afterwards.
        let mut guesses: Vec<Vec<u32>> = vec![vec![]; share.len()];
        let mut fed: Vec<usize> = vec![0; share.len()];
        let mut live = vec![true; share.len()];
        let start = Instant::now();
        let mut rounds = 0;
        while live.iter().any(|l| *l) {
            let mut batch = vec![];
            for (j, &(i, n)) in share.iter().enumerate().filter(|(j, _)| live[*j]) {
                let a = &m.active[i];
                let known: Vec<u32> = a.job.tokens[a.done..].iter().chain(&guesses[j]).copied().collect();
                debug_assert_eq!(known.len(), n + guesses[j].len());
                // Extra layers build on their own last answer, so they take one token at a time.
                let upto = if source == Source::Head { fed[j] + 1 } else { known.len() };
                batch.extend((fed[j]..upto).map(|k| Token {
                    id: known[k],
                    seq: a.slot as u32,
                    pos: (a.done + k) as u32,
                    logits: k + 1 == known.len(),
                }));
                fed[j] = upto;
            }
            match source {
                Source::Head => hot.guess_with_head(&batch, rounds > 0, &mut m.rows)?,
                Source::Loops(n) => hot.guess(&batch, Some(n), rounds > 0, &mut m.rows)?,
            }
            rounds += 1;
            let mut rows = m.rows.iter_mut();
            for (j, &(i, _)) in share.iter().enumerate().filter(|(j, _)| live[*j]).collect::<Vec<_>>() {
                let a = &mut m.active[i];
                if fed[j] < a.job.tokens.len() - a.done + guesses[j].len() {
                    continue; // the format gave it more than one token to catch up on
                }
                let row = rows.next().context("a guess is missing")?;
                let room = count.min(ctx - 1 - a.job.tokens.len());
                let Work::Generate { matcher, sampler, .. } = &mut a.job.work else { unreachable!() };
                let recent = [&a.job.tokens[a.prompt..], &guesses[j]].concat();
                let token = match matcher {
                    Some(f) => match f.compute_mask() {
                        Ok(mask) => sampler.likeliest(row, &recent, Some(mask.as_slice())),
                        Err(_) => None,
                    },
                    None => sampler.likeliest(row, &recent, None),
                };
                live[j] = false;
                let Some(token) = token.filter(|t| guesses[j].len() < room && !a.job.text.ends.contains(t)) else {
                    continue;
                };
                guesses[j].push(token);
                if let Some(f) = matcher {
                    if f.consume_token(token).is_err() {
                        guesses[j].pop();
                        continue;
                    }
                    let mut fixed = f.compute_ff_tokens();
                    fixed.truncate(room - guesses[j].len());
                    if f.consume_tokens(&fixed).is_ok() {
                        guesses[j].extend(fixed);
                    }
                    if f.is_stopped() {
                        continue;
                    }
                }
                live[j] = guesses[j].len() < room;
            }
        }
        for (&(i, _), g) in share.iter().zip(&guesses) {
            if let Work::Generate { matcher: Some(f), .. } = &mut m.active[i].job.work {
                f.rollback(g.len()).map_err(|e| anyhow!("taking back guesses: {e}"))?;
            }
        }
        m.pace.guessing(share.len(), rounds, start.elapsed());

        // Check: every guess is followed by what all loops would have written there.
        let mut batch = vec![];
        for (&(i, n), g) in share.iter().zip(&guesses) {
            let a = &m.active[i];
            let all = a.job.tokens[a.done..].iter().chain(g);
            batch.extend(all.enumerate().map(|(k, &id)| Token {
                id,
                seq: a.slot as u32,
                pos: (a.done + k) as u32,
                logits: k + 1 >= n,
            }));
        }
        let start = Instant::now();
        hot.check(&batch, loops, &mut m.rows)?;
        m.pace.step(batch.len(), start.elapsed());
        let mut rows = m.rows.iter_mut();
        let mut ended = vec![];
        for (&(i, _), g) in share.iter().zip(&guesses) {
            let a = &mut m.active[i];
            let rows: Vec<_> = rows.by_ref().take(g.len() + 1).collect();
            let start = a.job.tokens.len();
            // Row k says what comes after k right guesses. The format may add several tokens at once.
            let (mut k, mut known, mut reason) = (0, 0, None);
            let mut rows: Vec<_> = rows.into_iter().map(Some).collect();
            while let Some(row) = rows.get_mut(k).and_then(Option::take) {
                reason = advance(a, row, ctx)?;
                let new = &a.job.tokens[start..];
                known = new.iter().zip(g).take_while(|(a, b)| a == b).count();
                if reason.is_some() || known < new.len() {
                    break;
                }
                k = known;
            }
            let formatted = matches!(a.job.work, Work::Generate { matcher: Some(_), .. });
            // Everything up to the last right guess has been processed.
            hot.settle(a.slot, start + known)?;
            a.done = start + known;
            a.guessed += known;
            for k in 0..g.len().min(known + 1) {
                m.pace.learn(formatted, &mut a.luck, k < known);
            }
            if let Some(r) = reason {
                ended.push((i, r));
            }
        }
        ended.sort_by_key(|e| std::cmp::Reverse(e.0));
        ended.into_iter().for_each(|(i, r)| m.end(i, r));
        Ok(true)
    }

    fn finish_bake(shared: &Shared, m: &mut Model, i: usize) -> Result<()> {
        let a = &m.active[i];
        let Work::Bake(name) = &a.job.work else { return Ok(()) };
        let (tokens, loops) = (&a.job.tokens, a.job.loops);
        let data = m.hot.as_ref().unwrap().save_state(a.slot, tokens.len(), loops)?;
        let saved = (|| {
            let fingerprint = m.fingerprint.clone();
            let h = PrefixHeader {
                version: PREFIX_VERSION,
                fingerprint,
                kv_bits: shared.config.kv_bits,
                loops,
                tokens: tokens.clone(),
                bytes: data.len() as u64,
            };
            let json = serde_json::to_vec(&h)?;
            let dir = shared.prefix_dir(&m.info);
            fs::create_dir_all(&dir)?;
            let (path, part) = (dir.join(format!("{name}.prefix")), dir.join(format!("{name}.part")));
            fs::write(&part, [&(json.len() as u64).to_le_bytes()[..], &json, &data].concat())?;
            fs::rename(&part, &path)?;
            anyhow::Ok(Prefix {
                tokens: tokens.clone(),
                loops,
                path,
                at: 8 + json.len() as u64,
                data: Mutex::new(Some(Arc::new(data))),
            })
        })();
        match saved {
            Ok(p) => {
                m.info.prefixes.lock().unwrap().insert(name.clone(), Arc::new(p));
                m.end(i, Reason::Stop);
            }
            // A full disk is no reason to stop serving.
            Err(e) => {
                let a = m.active.swap_remove(i);
                m.release(&a);
                (a.job.sink)(Event::Error(Error {
                    code: ErrorCode::Internal,
                    message: format!("saving the prefix: {e:#}"),
                }));
            }
        }
        Ok(())
    }
}

/// Picks the next token and sends any new text. Returns why the request ended, if it did.
fn advance(a: &mut Active, logits: &mut [f32], ctx: usize) -> Result<Option<Reason>> {
    let Work::Generate { matcher, sampler, max_tokens, stop } = &mut a.job.work else { unreachable!() };
    let text = &a.job.text;
    let written = &a.job.tokens[a.prompt..];
    let picked = match matcher {
        Some(m) => {
            let mask = m.compute_mask().map_err(|e| anyhow!("applying the output format: {e}"))?;
            sampler.pick(logits, written, Some(mask.as_slice()))
        }
        None => sampler.pick(logits, written, None),
    };
    let token = picked.context("the model produced no usable output")?;
    if text.ends.contains(&token) {
        return Ok(finish(a, Reason::Stop));
    }
    let mut new = vec![token];
    let mut complete = false;
    if let Some(m) = matcher {
        m.consume_token(token).map_err(|e| anyhow!("applying the output format: {e}"))?;
        if !m.is_stopped() {
            new.extend(m.consume_ff_tokens());
        }
        complete = m.is_stopped();
    }
    let mut out = String::new();
    let mut reason = None;
    for (i, &t) in new.iter().enumerate() {
        if text.ends.contains(&t) {
            reason = Some(Reason::Stop);
            break;
        }
        a.job.tokens.push(t);
        a.forced += (i > 0) as usize;
        let (s, stopped) = a.writer.push(text.bytes(t), stop);
        out += &s;
        if stopped {
            reason = Some(Reason::Stop);
            break;
        }
        if a.job.tokens.len() - a.prompt >= *max_tokens || a.job.tokens.len() >= ctx {
            // Reaching the limit on the very last token still counts as complete.
            reason = Some(if complete && i + 1 == new.len() { Reason::Stop } else { Reason::Length });
            break;
        }
    }
    if reason.is_none() && complete {
        reason = Some(Reason::Stop);
    }
    if !out.is_empty() {
        a.first.get_or_insert_with(Instant::now);
        (a.job.sink)(Event::Text(out));
    }
    Ok(reason.and_then(|r| finish(a, r)))
}

/// Sends text held back in case it began a stop string.
fn finish(a: &mut Active, reason: Reason) -> Option<Reason> {
    let rest = a.writer.flush();
    if !rest.is_empty() {
        a.first.get_or_insert_with(Instant::now);
        (a.job.sink)(Event::Text(rest));
    }
    Some(reason)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_held_back_only_when_needed() {
        let stop = vec!["END".to_string()];
        let mut w = Writer::default();
        assert_eq!(w.push("caf\u{e9}".as_bytes().split_at(4).0, &stop), ("caf".into(), false));
        assert_eq!(w.push(&[0xA9], &stop), ("\u{e9}".into(), false));
        assert_eq!(w.push(b" E", &stop), (" ".into(), false));
        assert_eq!(w.push(b"Nx", &stop), ("ENx".into(), false));
        assert_eq!(w.push(b"okEN", &stop), ("ok".into(), false));
        assert_eq!(w.push(b"D!", &stop), ("".into(), true));
        assert_eq!(w.push(&[0xFF, b'a'], &[]), ("\u{FFFD}a".into(), false));
    }

    #[test]
    fn names_cannot_leave_their_folder() {
        for bad in ["", "..", "a/b", ".hidden", "a\\b", "é"] {
            assert!(!valid_name(bad), "{bad}");
        }
        assert!(valid_name("shop-keeper_2.v1"));
    }
}
