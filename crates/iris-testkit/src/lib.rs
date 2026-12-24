//! Checks that a model plan runs correctly on every backend. Uses small random weights, so no
//! model has to be downloaded.
use anyhow::{Result, ensure};
use iris_cpu::CpuModel;
use iris_gpu::{Gpu, GpuModel, Options, Precision};
use iris_model::{Plan, TensorKind, Token};
use iris_store::{Format, Store, Writer, quantize};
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
    let mut rng = Rng(seed | 1);
    let kind = |k| if k == TensorKind::Vector { Format::F32 } else { format };
    let list: Vec<_> = plan.tensors.iter().map(|t| (t.name.clone(), kind(t.kind), t.rows, t.cols)).collect();
    let mut w = Writer::create(path, serde_json::Value::Null, &list)?;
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
    let r = Report { exact: e, fast: f, fallback: b, cached, batched };
    ensure!(
        e < EXACT_LIMIT && cached < EXACT_LIMIT && batched < EXACT_LIMIT && f.max(b) < FAST_LIMIT,
        "backends disagree: {r:?}"
    );
    Ok(r)
}
