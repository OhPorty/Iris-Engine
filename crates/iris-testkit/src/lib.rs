//! Checks that a model plan runs correctly on every backend. Uses small random weights, so no
//! model has to be downloaded.
use anyhow::{Context, Result, ensure};
use iris_cpu::{CpuModel, Round};
use iris_gpu::{Gpu, GpuModel, Options, Precision};
use iris_model::{
    Adapter, Adjust, DeltaNet, Loops, Moe, Plan, PlanBuilder, RowPicker, Score, TensorKind, Token, Unary, Value, blocks,
};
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
    let kind = |k| match k {
        TensorKind::Vector => Format::F32,
        TensorKind::Table => Format::Rows,
        TensorKind::Matrix => format,
    };
    let list: Vec<_> = plan.tensors.iter().map(|t| (t.name.clone(), kind(t.kind), t.rows, t.cols)).collect();
    let mut w = Writer::create(path, config, &list, attachments)?;
    for ((_, format, rows, cols), t) in list.iter().zip(&plan.tensors) {
        // Keeps activations near 1 through many layers; vectors are scales, so they sit around 1.
        let (size, center) = if *format == Format::F32 { (0.2, 1.0) } else { (1.7 / (*cols as f32).sqrt(), 0.0) };
        let parts = if *format == Format::Rows { rows.div_ceil(1 << 18) } else { 1 };
        for i in 0..parts {
            let rows = if parts == 1 { *rows } else { (rows - (i << 18)).min(1 << 18) };
            if parts > 1 {
                // Too large to generate properly: random integers under one fixed scale.
                let bytes = format.row_bytes(*cols);
                let mut data: Vec<u8> =
                    (0..(rows * bytes).div_ceil(8)).flat_map(|_| rng.bits().to_le_bytes()).collect();
                data.truncate(rows * bytes);
                data.chunks_exact_mut(bytes).for_each(|r| r[*cols..].fill(0x14)); // about 0.001
                w.write_part(&data)?;
                continue;
            }
            let mut data: Vec<f32> = (0..rows * cols).map(|_| center + rng.uniform() * size).collect();
            t.adjust.apply(&mut data);
            w.write_part(&quantize(&data, rows, *cols, *format)?)?;
        }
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
/// The same with inputs rounded to 8 bits, against the CPU doing the same rounding. Looser, because a tiny
/// difference can land a value on another integer.
pub const FAST_LIMIT: f32 = 0.03;

#[derive(Debug)]
pub struct Report {
    /// Precise, with an 8-bit cache, against the CPU rounding the same way. The last three too.
    pub kv8: f32,
    /// The same without matrix hardware, where the cache is all that is rounded.
    pub plain8: f32,
    pub exact: f32,
    pub fast: f32,
    /// Fast mode without matrix hardware, as on older AMD and Intel GPUs.
    pub fallback: f32,
    /// Exact mode without matrix hardware.
    pub plain: f32,
    /// Precise mode with weights in system memory.
    pub spilled: f32,
    /// How much was in system memory for that.
    pub spilled_bytes: u64,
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
    let options = Options { seqs, ctx, batch: 64, kv8: false, ..Default::default() };
    let load = |precision| GpuModel::load(gpu, plan.clone(), store, Options { precision, ..options });
    // Each mode is compared with the CPU rounding the same way. How much that rounding changes this model's
    // output says how far a harmless difference in the last digit can spread.
    let rounded = |round, kv8| -> Result<(Vec<_>, f32)> {
        let mut cpu = CpuModel::load(plan.clone(), store, seqs, ctx)?;
        (cpu.round, cpu.kv8) = (round, kv8);
        let out = prompts.iter().map(|p| cpu.forward(p, loops)).collect::<Result<Vec<_>>>()?;
        let effect = want.iter().zip(&out).map(|(a, b)| difference(a, b)).fold(0.0, f32::max);
        Ok((out, effect))
    };
    let (want_fast, fast_effect) = rounded(Round::Fast, false)?;
    let (_, half_effect) = rounded(Round::Half, false)?;
    let worst = |m: &mut GpuModel, want: &[Vec<Vec<f32>>]| -> Result<f32> {
        let mut w = 0f32;
        for (p, want) in prompts.iter().zip(want) {
            w = w.max(difference(want, &m.forward(p, loops)?));
        }
        Ok(w)
    };
    let rounds = gpu.caps.int8_depth.is_some() || gpu.caps.int8_dot;
    let want_fast = if rounds { &want_fast } else { &want };
    let (exact_limit, fast_limit) = (EXACT_LIMIT.max(3.0 * half_effect), FAST_LIMIT.max(3.0 * fast_effect));
    let mut exact = load(Precision::Precise)?;
    let mut fast = load(Precision::Fast)?;
    let mut fallback = GpuModel::load(
        gpu,
        plan.clone(),
        store,
        Options { matrix_hardware: false, precision: Precision::Fast, ..options },
    )?;
    fallback.start_profile()?;
    let off = Options { matrix_hardware: false, precision: Precision::Precise, ..options };
    let plain = worst(&mut GpuModel::load(gpu, plan.clone(), store, off)?, &want)?;
    let (e, f, b) = (worst(&mut exact, &want)?, worst(&mut fast, want_fast)?, worst(&mut fallback, want_fast)?);

    let matrix = fallback.profile().contains_key("MatmulInt8");
    let ran = !gpu.caps.int8_dot || fallback.profile().contains_key("MatmulDot");
    ensure!(ran && !matrix, "the fallback test did not use the fallback kernel");

    // With as little VRAM as the model can run in, so that as much as possible stays in system memory.
    let before = gpu.used_vram();
    let whole = load(Precision::Precise)?;
    let (all, weights) = (gpu.used_vram() - before, store.size());
    drop(whole);
    let mut spilled = 0f32;
    let small = (0..=20).find_map(|i| {
        let vram = Some((all + weights * i / 10).saturating_sub(weights));
        Some((vram, GpuModel::load(gpu, plan.clone(), store, Options { vram, ..options }).ok()?))
    });
    // Tiny models may have nothing worth moving: copying it back would take more room than it frees.
    let (vram, m) = small.context("the model doesn't load with limited VRAM")?;
    let spilled_bytes = m.spilled();
    drop(m);
    for precision in [Precision::Precise, Precision::Fast] {
        let want = if precision == Precision::Fast { want_fast } else { &want };
        let mut m = GpuModel::load(gpu, plan.clone(), store, Options { vram, precision, ..options })?;
        // Twice, because the second time experts are already cached.
        for _ in 0..2 {
            let d = worst(&mut m, want)?;
            let limit = if precision == Precision::Fast { fast_limit } else { exact_limit };
            ensure!(d < limit, "with weights in system memory, {precision:?} is off by {d}");
            spilled = if precision == Precision::Precise { spilled.max(d) } else { spilled };
        }
        for t in &prompts[0] {
            m.forward(&[*t], loops)?;
        }
    }

    // From here on with an 8-bit cache, against the CPU rounding keys and values the same way.
    let want = &rounded(Round::None, true)?.0;
    let half = rounded(Round::Half, true)?.0;
    let effect = want.iter().zip(&half).map(|(a, b)| difference(a, b)).fold(0.0, f32::max);
    let limit8 = EXACT_LIMIT.max(3.0 * effect);
    let off = Options { kv8: true, ..off };
    let plain8 = worst(&mut GpuModel::load(gpu, plan.clone(), store, off)?, want)?;
    let load = |precision| GpuModel::load(gpu, plan.clone(), store, Options { precision, kv8: true, ..options });
    let kv8 = worst(&mut load(Precision::Precise)?, want)?;
    let mut fresh = load(Precision::Precise)?;
    let mut one_by_one = vec![];
    for t in &prompts[0] {
        one_by_one.extend(fresh.forward(&[*t], loops)?);
    }
    let cached = difference(&want[0], &one_by_one);

    // Interleave the sequences, remembering where each token's logits belong.
    let mut fresh = load(Precision::Precise)?;
    let (mut mixed, mut expect) = (vec![], vec![]);
    for i in 0..70 {
        for (p, w) in prompts.iter().zip(want) {
            if let Some(t) = p.get(i) {
                mixed.push(*t);
                expect.push(w[i].clone());
            }
        }
    }
    let batched = difference(&expect, &fresh.forward(&mixed, loops)?);
    // Move the first sequence elsewhere part-way through, by way of system memory and on the GPU.
    let mut moved = load(Precision::Precise)?;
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

    let r = Report {
        kv8,
        plain8,
        restored,
        exact: e,
        fast: f,
        fallback: b,
        plain,
        spilled,
        spilled_bytes,
        cached,
        batched,
    };
    let ok = [e, plain, plain8].iter().all(|d| *d < exact_limit)
        && [kv8, cached, batched, restored].iter().all(|d| *d < limit8)
        && f.max(b) < fast_limit;
    ensure!(ok, "backends disagree (limits {exact_limit}, {limit8}, {fast_limit}): {r:?}");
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

/// Hashes the last tokens into rows of an n-gram table: each head of each n-gram length has its own share
/// of the table. The numbers come from the config, as every model family derives them differently.
#[derive(Debug, serde::Deserialize)]
pub struct NgramPicker {
    pub multipliers: Vec<i64>,
    /// Rows per head, in order, `heads` for each length starting with pairs.
    pub sizes: Vec<i64>,
    pub heads: usize,
    /// N-grams don't reach back past this token.
    pub boundary: u32,
}

impl RowPicker for NgramPicker {
    fn pick(&self, recent: &[u32], rows: &mut Vec<u64>) {
        let last = recent.len() - 1;
        let mut mixed = (recent[last] as i64).wrapping_mul(self.multipliers[0]);
        let (mut offset, mut ended) = (0, false);
        for (n, sizes) in self.sizes.chunks_exact(self.heads).enumerate() {
            let back = n + 1;
            ended = ended || back > last || recent[last - back] == self.boundary;
            let token = if ended { self.boundary } else { recent[last - back] };
            mixed ^= (token as i64).wrapping_mul(self.multipliers[back]);
            for &size in sizes {
                rows.push((offset + mixed.rem_euclid(size)) as u64);
                offset += size;
            }
        }
    }
}

/// An n-gram memory layer on its own: looked-up values, gated by the hidden state, then a short
/// convolution.
pub struct ExampleEngram;
impl Adapter for ExampleEngram {
    fn plan(&self, config: &Json) -> Result<Plan> {
        let (width, eps) = (size(config, "hidden_size")?, number(config, "rms_norm_eps")? as f32);
        let picker: NgramPicker = serde_json::from_value(config["ngram"].clone())?;
        let mut b = PlanBuilder::new(size(config, "vocab_size")?);
        let x = b.embed("embed", width);
        let y = engram(&mut b, x, 1, size(config, "table_rows")?, size(config, "table_cols")?, picker, eps);
        let x = b.add(x, y);
        let x = b.outputs(x);
        let logits = b.linear(x, "head", size(config, "vocab_size")?);
        b.finish(logits)
    }
}

/// `streams` is how many equal parts of `x` get a gate of their own.
pub fn engram(
    b: &mut PlanBuilder,
    x: Value,
    streams: usize,
    rows: usize,
    cols: usize,
    picker: NgramPicker,
    eps: f32,
) -> Value {
    engram_at(b, x, "ple", streams, rows, cols, picker, eps)
}

#[allow(clippy::too_many_arguments)]
fn engram_at(
    b: &mut PlanBuilder,
    x: Value,
    prefix: &str,
    streams: usize,
    rows: usize,
    cols: usize,
    picker: NgramPicker,
    eps: f32,
) -> Value {
    let (width, lengths) = (b.width(x), picker.sizes.len() / picker.heads);
    let group = width / streams;
    let e = b.lookup(&format!("{prefix}.table"), rows, cols, picker.sizes.len(), lengths + 1, Arc::new(picker));
    let key = b.linear(e, &format!("{prefix}.key_proj.weight"), width);
    let key = b.grouped_rms_norm(key, &format!("{prefix}.norm_key.weight"), group, false, eps);
    let value = b.linear(e, &format!("{prefix}.value_proj.weight"), group);
    let query = b.grouped_rms_norm(x, &format!("{prefix}.norm_query.weight"), group, false, eps);
    let gate = b.group_dot(key, query, streams);
    let gate = b.scale(gate, 1.0 / (group as f32).sqrt());
    let gate = b.unary(Unary::SignedSqrt, gate);
    let gate = b.unary(Unary::Sigmoid, gate);
    let gated = b.spread(gate, value);
    let y = b.grouped_rms_norm(gated, &format!("{prefix}.norm_conv.weight"), group, false, eps);
    let y = b.conv(y, &format!("{prefix}.conv1d.weight"), 4, lengths + 1);
    let y = b.unary(Unary::Silu, y);
    b.add(gated, y)
}

/// Hybrid decoder: mostly linear attention, with ordinary attention every few layers.
pub struct ExampleHybrid;
impl Adapter for ExampleHybrid {
    fn plan(&self, config: &Json) -> Result<Plan> {
        let (width, eps) = (size(config, "hidden_size")?, number(config, "rms_norm_eps")? as f32);
        let head_dim = size(config, "head_dim")?;
        let attention = blocks::RotaryAttention {
            heads: size(config, "num_attention_heads")?,
            kv_heads: size(config, "num_key_value_heads")?,
            head_dim,
            theta: number(config, "rope_theta")? as f32,
            qk_norm: Some(eps),
            rotary_dims: Some((head_dim as f64 * number(config, "partial_rotary_factor")?) as usize),
            gated: true,
            ..Default::default()
        };
        let linear = DeltaNet {
            updates: 1,
            key_heads: size(config, "linear_num_key_heads")?,
            value_heads: size(config, "linear_num_value_heads")?,
            key_dim: size(config, "linear_key_head_dim")?,
            value_dim: size(config, "linear_value_head_dim")?,
        };
        let types = config["layer_types"].as_array().context("config has no layer_types")?;
        let mut b = PlanBuilder::new(size(config, "vocab_size")?);
        // This family stores norm scales minus one.
        let norm = |b: &mut PlanBuilder, x, name: &str| {
            let y = b.rms_norm(x, name, eps);
            b.adjust(name, Adjust::Add(1.0));
            y
        };
        let mut x = b.embed("model.embed_tokens.weight", width);
        for (i, kind) in types.iter().enumerate() {
            let p = format!("model.layers.{i}");
            let h = norm(&mut b, x, &format!("{p}.input_layernorm.weight"));
            let h = match kind.as_str() {
                Some("linear_attention") => {
                    let kernel = size(config, "linear_conv_kernel_dim")?;
                    blocks::gated_delta_net(&mut b, h, &format!("{p}.linear_attn"), linear, kernel, eps)
                }
                Some("full_attention") => {
                    let h = blocks::rotary_attention(&mut b, h, &format!("{p}.self_attn"), &attention);
                    b.adjust(&format!("{p}.self_attn.q_norm.weight"), Adjust::Add(1.0));
                    b.adjust(&format!("{p}.self_attn.k_norm.weight"), Adjust::Add(1.0));
                    h
                }
                other => anyhow::bail!("unknown layer type {other:?}"),
            };
            x = b.add(x, h);
            let h = norm(&mut b, x, &format!("{p}.post_attention_layernorm.weight"));
            let h = blocks::gated_ffn(&mut b, h, &format!("{p}.mlp"), size(config, "intermediate_size")?, Unary::Silu);
            x = b.add(x, h);
        }
        let x = b.outputs(x);
        let x = norm(&mut b, x, "model.norm.weight");
        let logits = b.linear(x, "lm_head.weight", size(config, "vocab_size")?);
        b.finish(logits)
    }
}

/// Everything at once, wired like the largest published hybrids: parallel residual streams, linear and
/// sparse attention, experts with a shared one beside them, and an n-gram table on disk.
pub struct ExampleCombined;
impl Adapter for ExampleCombined {
    fn plan(&self, config: &Json) -> Result<Plan> {
        let c = |key: &str| size(config, key);
        let (width, eps) = (c("hidden_size")?, number(config, "rms_norm_eps")? as f32);
        let (streams, rank, head_dim) = (c("hc_count")?, c("hc_lowrank")?, c("head_dim")?);
        let attention = blocks::RotaryAttention {
            heads: c("num_attention_heads")?,
            kv_heads: c("num_key_value_heads")?,
            head_dim,
            theta: number(config, "rope_theta")? as f32,
            qk_norm: Some(eps),
            rotary_dims: Some((head_dim as f64 * number(config, "partial_rotary_factor")?) as usize),
            gated: true,
            sparse: Some(blocks::Sparse {
                heads: c("indexer_n_heads")?,
                dim: c("indexer_head_dim")?,
                block: c("indexer_compress_ratio")?,
                budget: c("indexer_budget")?,
                eps,
            }),
            ..Default::default()
        };
        let linear = DeltaNet {
            updates: 1,
            key_heads: c("linear_num_key_heads")?,
            value_heads: c("linear_num_value_heads")?,
            key_dim: c("linear_key_head_dim")?,
            value_dim: c("linear_value_head_dim")?,
        };
        let experts = Moe {
            experts: c("num_experts")?,
            top_k: c("num_experts_per_tok")?,
            hidden: c("moe_intermediate_size")?,
            f: Unary::Silu,
            score: Score::Softmax,
            normalize: config["norm_topk_prob"].as_bool().context("config has no norm_topk_prob")?,
        };
        let types = config["layer_types"].as_array().context("config has no layer_types")?;
        let table_layer = c("ple_layer")?;

        // Mixes the streams into one input. Also returns how strongly each stream takes up the result.
        let mix = |b: &mut PlanBuilder, x, prefix: &str, inject: bool| {
            let name = |n: &str| format!("{prefix}.{n}.weight");
            let normed = b.grouped_rms_norm(x, &name("hc_norm"), width, false, eps);
            b.adjust(&name("hc_norm"), Adjust::Add(1.0));
            let w = b.linear(normed, &name("input_mix_weight_down"), rank);
            let w = b.scale(w, 1.0 / streams as f32);
            let w = b.unary(Unary::Silu, w);
            let w = b.linear(w, &name("input_mix_weight_up"), streams * width);
            let w = b.unary(Unary::Sigmoid, w);
            let mixed = b.mul(w, normed);
            let mixed = b.merge(mixed, streams);
            let mixed = b.scale(mixed, 1.0 / streams as f32);
            let strength = inject.then(|| {
                let s = b.linear(normed, &name("block_inject_weight"), streams);
                let s = b.scale(s, 1.0 / streams as f32);
                let s = b.unary(Unary::Sigmoid, s);
                b.scale(s, 2.0)
            });
            (mixed, strength)
        };

        let mut b = PlanBuilder::new(c("vocab_size")?);
        let x = b.embed("model.embed_tokens.weight", width);
        let mut x = b.repeat_values(x, streams);
        for (i, kind) in types.iter().enumerate() {
            let p = format!("model.layers.{i}");
            if i == table_layer {
                let picker: NgramPicker = serde_json::from_value(config["ngram"].clone())?;
                let (rows, cols) = (c("table_rows")?, c("table_cols")?);
                let y = engram_at(&mut b, x, &format!("{p}.ple"), streams, rows, cols, picker, eps);
                for n in ["norm_key", "norm_query", "norm_conv"] {
                    b.adjust(&format!("{p}.ple.{n}.weight"), Adjust::Add(1.0));
                }
                x = b.add(x, y);
            }
            let (h, strength) = mix(&mut b, x, &format!("{p}.attn_hyper_connection"), true);
            let h = if kind == "linear_attention" {
                let kernel = c("linear_conv_kernel_dim")?;
                blocks::gated_delta_net(&mut b, h, &format!("{p}.linear_attn"), linear, kernel, eps)
            } else {
                let h = blocks::rotary_attention(&mut b, h, &format!("{p}.self_attn"), &attention);
                for n in ["q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"] {
                    b.adjust(&format!("{p}.self_attn.{n}.weight"), Adjust::Add(1.0));
                }
                h
            };
            let h = b.spread(strength.unwrap(), h);
            x = b.add(x, h);
            let (h, strength) = mix(&mut b, x, &format!("{p}.mlp_hyper_connection"), true);
            let y = blocks::moe(&mut b, h, &format!("{p}.mlp"), experts);
            let hidden = c("shared_expert_intermediate_size")?;
            let shared = blocks::gated_ffn(&mut b, h, &format!("{p}.mlp.shared_expert"), hidden, Unary::Silu);
            let gate = b.linear(h, &format!("{p}.mlp.shared_expert_gate.weight"), 1);
            let gate = b.unary(Unary::Sigmoid, gate);
            let shared = b.spread(gate, shared);
            let y = b.add(y, shared);
            let y = b.spread(strength.unwrap(), y);
            x = b.add(x, y);
        }
        let x = b.outputs(x);
        let (x, _) = mix(&mut b, x, "model.hyper_connection_mixer", false);
        let logits = b.linear(x, "lm_head.weight", c("vocab_size")?);
        b.finish(logits)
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
        qk_norm,
        ..Default::default()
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
        "max_position_embeddings": 8192,
    });
    let plan = ExampleDecoder.plan(&config)?;
    let tokenizer = byte_tokenizer().to_string();
    let files: [(&str, &[u8]); 2] =
        [("tokenizer.json", tokenizer.as_bytes()), ("chat_template.jinja", CHAT_TEMPLATE.as_bytes())];
    random_model(&plan, config, &files, path, format, seed)
}

/// A small model that can guess ahead: `EXAMPLE_LOOPED`, or `EXAMPLE_HEAD` with or without a memory that can't be rewound.
pub fn tiny_guessing_model(path: &Path, architecture: &str, recurrent: bool, seed: u64) -> Result<()> {
    let config =
        json!({ "architectures": [architecture], "vocab_size": 260, "eos_token_id": 257, "recurrent": recurrent });
    let plan = if architecture == EXAMPLE_HEAD { ExampleHead.plan(&config)? } else { ExampleLooped.plan(&config)? };
    let tokenizer = byte_tokenizer().to_string();
    let files: [(&str, &[u8]); 2] =
        [("tokenizer.json", tokenizer.as_bytes()), ("chat_template.jinja", CHAT_TEMPLATE.as_bytes())];
    random_model(&plan, config, &files, path, Format::Q8, seed)
}

pub const EXAMPLE_HEAD: &str = "ExampleHead";

/// Two layers and a guessing head (multi-token prediction): it joins the model's state after the token before with the
/// current token, runs a layer of its own, and shares the output matrix.
pub struct ExampleHead;
impl Adapter for ExampleHead {
    fn plan(&self, config: &Json) -> Result<Plan> {
        let spec = DeltaNet { key_heads: 2, value_heads: 4, key_dim: 16, value_dim: 24, updates: 1 };
        let vocab = size(config, "vocab_size")?;
        let layer = |b: &mut PlanBuilder, x, name: &str, recurrent: bool| {
            let h = b.rms_norm(x, &format!("{name}.n1"), 1e-6);
            let h = if recurrent {
                blocks::gated_delta_net(b, h, &format!("{name}.linear"), spec, 4, 1e-6)
            } else {
                let a =
                    blocks::RotaryAttention { heads: 4, kv_heads: 2, head_dim: 16, theta: 1e4, ..Default::default() };
                blocks::rotary_attention(b, h, &format!("{name}.attn"), &a)
            };
            let x = b.add(x, h);
            let h = b.rms_norm(x, &format!("{name}.n2"), 1e-6);
            let h = blocks::gated_ffn(b, h, &format!("{name}.ffn"), 160, Unary::Silu);
            b.add(x, h)
        };
        let mut b = PlanBuilder::new(vocab);
        let x = b.embed("embed", 64);
        let x = layer(&mut b, x, "0", config["recurrent"] == true);
        let hidden = layer(&mut b, x, "1", false);
        let x = b.outputs(hidden);
        let x = b.rms_norm(x, "norm", 1e-6);
        let logits = b.linear(x, "lm_head", vocab);
        b.finish_with_head(logits, hidden, |b, previous| {
            let e = b.embed("embed", 64);
            let e = b.rms_norm(e, "head.embed_norm", 1e-6);
            let e = b.linear(e, "head.from_embed", 64);
            let h = b.rms_norm(previous, "head.state_norm", 1e-6);
            let h = b.linear(h, "head.from_state", 64);
            let x = b.add(e, h);
            let x = layer(b, x, "head", false);
            let y = b.outputs(x);
            let y = b.rms_norm(y, "head.norm", 1e-6);
            (x, b.linear(y, "lm_head", vocab))
        })
    }
}

pub const EXAMPLE_LOOPED: &str = "ExampleLooped";

/// One layer with a memory that can't be rewound, run up to three times.
pub struct ExampleLooped;
impl Adapter for ExampleLooped {
    fn plan(&self, config: &Json) -> Result<Plan> {
        let spec = DeltaNet { key_heads: 2, value_heads: 4, key_dim: 16, value_dim: 24, updates: 1 };
        let mut b = PlanBuilder::new(size(config, "vocab_size")?);
        let x = b.embed("embed", 64);
        let x = b.repeat(Loops { min: 1, max: 3 }, x, |b, x| {
            let h = b.rms_norm(x, "n1", 1e-6);
            let a = blocks::RotaryAttention { heads: 4, kv_heads: 2, head_dim: 16, theta: 1e4, ..Default::default() };
            let h = blocks::rotary_attention(b, h, "attn", &a);
            let x = b.add(x, h);
            let h = b.rms_norm(x, "n2", 1e-6);
            let h = blocks::gated_delta_net(b, h, "linear", spec, 4, 1e-6);
            let x = b.add(x, h);
            b.rms_norm(x, "out", 1e-6)
        });
        let x = b.outputs(x);
        let logits = b.linear(x, "embed", size(config, "vocab_size")?);
        b.finish(logits)
    }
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
