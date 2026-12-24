//! Checks that a model plan runs correctly on every backend. Uses small random weights, so no
//! model has to be downloaded.
use anyhow::{Context, Result, ensure};
use iris_cpu::CpuModel;
use iris_gpu::{Gpu, GpuModel, Options, Precision};
use iris_model::{Adapter, Moe, Plan, PlanBuilder, Score, TensorKind, Token, Unary, Value, blocks};
use iris_store::{Format, Store, Writer, quantize};
use serde_json::{Value as Json, json};
use std::{path::Path, sync::Arc};

/// Small, repeatable random number generator.
pub struct Rng(pub u64);

impl Rng {
    pub fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Uniform in -1..1.
    pub fn uniform(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    pub fn below(&mut self, n: usize) -> usize {
        (self.bits() >> 16) as usize % n
    }
}

/// Writes a `.iris` file with random weights for `plan`.
pub fn random_weights(plan: &Plan, path: &Path, format: Format, seed: u64) -> Result<()> {
    random_model(plan, serde_json::Value::Null, &[], path, format, seed)
}

fn random_model(
    plan: &Plan,
    config: Json,
    attachments: &[(&str, &[u8])],
    path: &Path,
    format: Format,
    seed: u64,
) -> Result<()> {
    let mut rng = Rng(seed | 1);
    let kind = |k| if k == TensorKind::Vector { Format::F32 } else { format };
    let list: Vec<_> = plan.tensors.iter().map(|t| (t.name.clone(), kind(t.kind), t.rows, t.cols)).collect();
    let mut w = Writer::create(path, config, &list, attachments)?;
    for (_, format, rows, cols) in &list {
        // Keeps activations near 1 through many layers; vectors are scales, so they sit around 1.
        let (size, center) = if *format == Format::F32 { (0.2, 1.0) } else { (1.7 / (*cols as f32).sqrt(), 0.0) };
        let data: Vec<f32> = (0..rows * cols).map(|_| center + rng.uniform() * size).collect();
        w.write(&quantize(&data, *rows, *cols, *format)?)?;
    }
    w.finish()
}

/// Largest difference between two sets of logits, relative to their typical size.
pub fn difference(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    assert_eq!(a.len(), b.len(), "different number of logit rows");
    let n: usize = a.iter().map(Vec::len).sum();
    let size = (a.iter().flatten().map(|v| v * v).sum::<f32>() / n as f32).sqrt();
    let pairs = a.iter().zip(b).flat_map(|(a, b)| a.iter().zip(b));
    let worst =
        pairs.map(|(a, b)| (a - b).abs()).fold(0.0, |m: f32, d| if d.is_nan() { f32::INFINITY } else { m.max(d) });
    worst / size
}

/// A prompt for one sequence, asking for logits at every token.
pub fn prompt(rng: &mut Rng, vocab: usize, seq: u32, len: usize) -> Vec<Token> {
    (0..len).map(|p| Token { id: rng.below(vocab) as u32, seq, pos: p as u32, logits: true }).collect()
}

/// Largest acceptable [`difference`] from the CPU reference with floating-point inputs.
pub const EXACT_LIMIT: f32 = 0.01;
/// The same with inputs rounded to 8 bits. Small random models are more sensitive than real ones.
pub const FAST_LIMIT: f32 = 0.15;

#[derive(Debug)]
pub struct Report {
    pub exact: f32,
    pub fast: f32,
    /// Fast mode without matrix hardware, as on older AMD and Intel GPUs.
    pub fallback: f32,
    /// Token-by-token decoding against processing the prompt at once.
    pub cached: f32,
    /// Three sequences mixed in one batch against each on its own.
    pub batched: f32,
    /// Continuing from a saved and copied state.
    pub restored: f32,
}

/// Runs every check on one plan. `loops` applies to looped models only.
pub fn conformance(gpu: &Arc<Gpu>, plan: &Plan, store: &Store, loops: Option<usize>) -> Result<Report> {
    let (seqs, ctx) = (3, 96);
    let mut rng = Rng(77);
    let prompts: Vec<_> =
        [70, 1, 33].iter().enumerate().map(|(s, &n)| prompt(&mut rng, plan.vocab, s as u32, n)).collect();
    let mut cpu = CpuModel::load(plan.clone(), store, seqs, ctx)?;
    let want = prompts.iter().map(|p| cpu.forward(p, loops)).collect::<Result<Vec<_>>>()?;
    let options = Options { seqs, ctx, batch: 64, ..Default::default() };
    let load = |precision| GpuModel::load(gpu, plan.clone(), store, Options { precision, ..options });
    let worst = |m: &mut GpuModel| -> Result<f32> {
        let mut w = 0f32;
        for (p, want) in prompts.iter().zip(&want) {
            w = w.max(difference(want, &m.forward(p, loops)?));
        }
        Ok(w)
    };
    let mut exact = load(Precision::Exact)?;
    let mut fast = load(Precision::Fast)?;
    let mut fallback = GpuModel::load(gpu, plan.clone(), store, Options { matrix_hardware: false, ..options })?;
    fallback.start_profile()?;
    let (e, f, b) = (worst(&mut exact)?, worst(&mut fast)?, worst(&mut fallback)?);

    let matrix = fallback.profile().contains_key("MatmulInt8");
    let ran = !gpu.caps.int8_dot || fallback.profile().contains_key("MatmulDot");
    ensure!(ran && !matrix, "the fallback test did not use the fallback kernel");

    let mut fresh = load(Precision::Exact)?;
    let mut one_by_one = vec![];
    for t in &prompts[0] {
        one_by_one.extend(fresh.forward(&[*t], loops)?);
    }
    let cached = difference(&want[0], &one_by_one);

    // Interleave the sequences, remembering where each token's logits belong.
    let mut fresh = load(Precision::Exact)?;
    let (mut mixed, mut expect) = (vec![], vec![]);
    for i in 0..70 {
        for (p, w) in prompts.iter().zip(&want) {
            if let Some(t) = p.get(i) {
                mixed.push(*t);
                expect.push(w[i].clone());
            }
        }
    }
    let batched = difference(&expect, &fresh.forward(&mixed, loops)?);
    // Move the first sequence elsewhere part-way through, by way of system memory and on the GPU.
    let mut moved = load(Precision::Exact)?;
    let (head, tail) = prompts[0].split_at(40);
    moved.forward(head, loops)?;
    let saved = moved.save_state(0, 40, loops)?;
    moved.load_state(2, 40, loops, &saved)?;
    moved.copy_state(2, 1, 40, loops)?;
    let mut restored = 0f32;
    for seq in [2, 1] {
        let tail: Vec<_> = tail.iter().map(|t| Token { seq, ..*t }).collect();
        restored = restored.max(difference(&want[0][40..], &moved.forward(&tail, loops)?));
    }

    let r = Report { restored, exact: e, fast: f, fallback: b, cached, batched };
    ensure!(
        e < EXACT_LIMIT && cached < EXACT_LIMIT && batched.max(restored) < EXACT_LIMIT && f.max(b) < FAST_LIMIT,
        "backends disagree: {r:?}"
    );
    Ok(r)
}

/// The example architecture: a plain pre-norm decoder. Also a template for real adapters.
pub struct ExampleDecoder;
impl Adapter for ExampleDecoder {
    fn plan(&self, config: &Json) -> Result<Plan> {
        decoder(config, None, |b, x, prefix| {
            Ok(blocks::gated_ffn(b, x, prefix, size(config, "intermediate_size")?, Unary::Silu))
        })
    }
}

/// The same with experts in place of the feed-forward layers, and normalized queries and keys.
pub struct ExampleMoe;
impl Adapter for ExampleMoe {
    fn plan(&self, config: &Json) -> Result<Plan> {
        let spec = Moe {
            experts: size(config, "num_experts")?,
            top_k: size(config, "num_experts_per_tok")?,
            hidden: size(config, "moe_intermediate_size")?,
            f: Unary::Silu,
            score: Score::Softmax,
            normalize: config["norm_topk_prob"].as_bool().context("config has no norm_topk_prob")?,
        };
        decoder(config, Some(number(config, "rms_norm_eps")? as f32), |b, x, prefix| {
            Ok(blocks::moe(b, x, prefix, spec))
        })
    }
}

fn size(config: &Json, key: &str) -> Result<usize> {
    Ok(config[key].as_u64().with_context(|| format!("config has no {key}"))? as usize)
}

fn number(config: &Json, key: &str) -> Result<f64> {
    config[key].as_f64().with_context(|| format!("config has no {key}"))
}

fn decoder(
    config: &Json,
    qk_norm: Option<f32>,
    mut ffn: impl FnMut(&mut PlanBuilder, Value, &str) -> Result<Value>,
) -> Result<Plan> {
    let (width, eps) = (size(config, "hidden_size")?, number(config, "rms_norm_eps")? as f32);
    let attention = blocks::RotaryAttention {
        heads: size(config, "num_attention_heads")?,
        kv_heads: size(config, "num_key_value_heads")?,
        head_dim: width / size(config, "num_attention_heads")?,
        theta: number(config, "rope_theta")? as f32,
        qkv_bias: false,
        qk_norm,
    };
    let mut b = PlanBuilder::new(size(config, "vocab_size")?);
    let mut x = b.embed("model.embed_tokens.weight", width);
    for i in 0..size(config, "num_hidden_layers")? {
        let p = format!("model.layers.{i}");
        let h = b.rms_norm(x, &format!("{p}.input_layernorm.weight"), eps);
        let h = blocks::rotary_attention(&mut b, h, &format!("{p}.self_attn"), &attention);
        x = b.add(x, h);
        let h = b.rms_norm(x, &format!("{p}.post_attention_layernorm.weight"), eps);
        let h = ffn(&mut b, h, &format!("{p}.mlp"))?;
        x = b.add(x, h);
    }
    let x = b.outputs(x);
    let x = b.rms_norm(x, "model.norm.weight", eps);
    let logits = b.linear(x, "lm_head.weight", size(config, "vocab_size")?);
    b.finish(logits)
}

pub const EXAMPLE_ARCHITECTURE: &str = "ExampleDecoder";

pub const CHAT_TEMPLATE: &str = "{%- for m in messages %}<|start|>{{ m.role }}\n{{ m.content.strip() }}<|end|>\n{% endfor %}\
{%- if add_generation_prompt %}<|start|>assistant\n{% endif %}";

/// A tokenizer with one token per byte, plus `<|start|>` (256) and `<|end|>` (257).
pub fn byte_tokenizer() -> Json {
    // GPT-2's mapping from bytes to printable characters.
    let plain = |b: u32| (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
    let mut spare = 256;
    let vocab: serde_json::Map<String, Json> = (0..256u32)
        .map(|b| {
            let c = if plain(b) {
                b
            } else {
                spare += 1;
                spare - 1
            };
            (char::from_u32(c).unwrap().to_string(), b.into())
        })
        .collect();
    let special = |id: u32, content: &str| {
        json!({ "id": id, "content": content, "single_word": false, "lstrip": false, "rstrip": false,
                "normalized": false, "special": true })
    };
    let bytes = json!({ "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false });
    json!({
        "version": "1.0", "truncation": null, "padding": null, "normalizer": null, "post_processor": null,
        "added_tokens": [special(256, "<|start|>"), special(257, "<|end|>")],
        "pre_tokenizer": bytes, "decoder": bytes,
        "model": { "type": "BPE", "dropout": null, "unk_token": null, "continuing_subword_prefix": null,
                   "end_of_word_suffix": null, "fuse_unk": false, "vocab": vocab, "merges": [] },
    })
}

/// Writes a complete tiny model: random weights, tokenizer and chat template. It writes nonsense,
/// but everything around it behaves as with a real one.
pub fn tiny_model(path: &Path, seed: u64) -> Result<()> {
    example_model(path, seed, Format::Q8, [260, 64, 128, 2, 4, 2])
}

/// Like [`tiny_model`], but with 1.63 billion parameters, for measuring speed.
pub fn large_model(path: &Path, format: Format) -> Result<()> {
    example_model(path, 1, format, [65536, 2048, 5888, 32, 32, 8])
}

fn example_model(path: &Path, seed: u64, format: Format, sizes: [usize; 6]) -> Result<()> {
    let [vocab, width, ffn, layers, heads, kv_heads] = sizes;
    let config = json!({
        "architectures": [EXAMPLE_ARCHITECTURE], "vocab_size": vocab, "hidden_size": width, "intermediate_size": ffn,
        "num_hidden_layers": layers, "num_attention_heads": heads, "num_key_value_heads": kv_heads,
        "rms_norm_eps": 1e-5, "rope_theta": 10000.0, "eos_token_id": 257,
    });
    let plan = ExampleDecoder.plan(&config)?;
    let tokenizer = byte_tokenizer().to_string();
    let files: [(&str, &[u8]); 2] =
        [("tokenizer.json", tokenizer.as_bytes()), ("chat_template.jinja", CHAT_TEMPLATE.as_bytes())];
    random_model(&plan, config, &files, path, format, seed)
}

/// A temporary folder, removed on drop.
pub struct TempDir(pub std::path::PathBuf);
impl TempDir {
    pub fn new() -> Result<TempDir> {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("iris-test-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&p)?;
        Ok(TempDir(p))
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Runs `f` on a thread that never exits. NVIDIA's driver can deadlock when a thread that used the GPU
/// exits while another one opens or closes it, which is exactly what a test runner does.
pub fn on_gpu<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    use std::{panic, sync::*, thread};
    type Job = Box<dyn FnOnce() + Send>;
    static QUEUE: OnceLock<Mutex<mpsc::Sender<Job>>> = OnceLock::new();
    let queue = QUEUE.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<Job>();
        thread::spawn(move || rx.into_iter().for_each(|job| job()));
        Mutex::new(tx)
    });
    let (tx, rx) = mpsc::channel();
    let job = move || _ = tx.send(panic::catch_unwind(panic::AssertUnwindSafe(f)));
    queue.lock().unwrap().send(Box::new(job)).unwrap();
    rx.recv().unwrap().unwrap_or_else(|e| panic::resume_unwind(e))
}
