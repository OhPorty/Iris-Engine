//! Measures whole-model speed with random weights: `cargo run --release --example bench [q4|q8]`.
//! The model is a plain 32-layer decoder with about 1.65 billion parameters, or with `moe`, 16 layers
//! of 32 experts, 4 per token, with about 3.6 billion.
use anyhow::Result;
use iris_gpu::{Gpu, GpuModel, Options, Precision};
use iris_model::{Moe, PlanBuilder, Score, Token, Unary, blocks};
use iris_store::{Format, Store};
use std::time::Instant;

fn main() -> Result<()> {
    let q4 = std::env::args().any(|a| a == "q4");
    let mut b = PlanBuilder::new(65536);
    let mut x = b.embed("embed", 2048);
    let a =
        blocks::RotaryAttention { heads: 32, kv_heads: 8, head_dim: 64, theta: 1e6, qkv_bias: false, qk_norm: None };
    let moe = std::env::args().any(|a| a == "moe");
    for i in 0..if moe { 16 } else { 32 } {
        let h = b.rms_norm(x, &format!("{i}.n1"), 1e-5);
        let h = blocks::rotary_attention(&mut b, h, &format!("{i}.attn"), &a);
        x = b.add(x, h);
        let h = b.rms_norm(x, &format!("{i}.n2"), 1e-5);
        let h = if moe {
            let spec =
                Moe { experts: 32, top_k: 4, hidden: 1024, f: Unary::Silu, score: Score::Softmax, normalize: true };
            blocks::moe(&mut b, h, &format!("{i}.moe"), spec)
        } else {
            blocks::gated_ffn(&mut b, h, &format!("{i}.ffn"), 5888, Unary::Silu)
        };
        x = b.add(x, h);
    }
    let x = b.outputs(x);
    let x = b.rms_norm(x, "norm", 1e-5);
    let logits = b.linear(x, "embed", 65536);
    let plan = b.finish(logits)?;
    let params: usize = plan.tensors.iter().map(|t| t.rows * t.cols).sum();

    let format = if q4 { Format::Q4 } else { Format::Q8 };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("../../target/bench-{}{format:?}.iris", if moe { "moe-" } else { "" }));
    if Store::open(&path).is_err() {
        println!("writing random weights...");
        iris_testkit::random_weights(&plan, &path, format, 1)?;
    }
    let size = std::fs::metadata(&path)?.len() as f64;
    let gpu = Gpu::open(None)?;
    println!("{}: {:.2}B parameters, {format:?}, {:.2} GB", gpu.caps.name, params as f64 / 1e9, size / 1e9);
    let store = Store::open(&path)?;
    let start = Instant::now();
    let opt = Options { seqs: 16, ctx: 2816, batch: 256, precision: Precision::Fast, ..Default::default() };
    let mut m = GpuModel::load(&gpu, plan, &store, opt)?;
    println!("load: {:.2} s", start.elapsed().as_secs_f32());

    let prompt: Vec<_> = (0..2560).map(|p| Token { id: p * 7 % 65536, seq: 0, pos: p, logits: p == 2559 }).collect();
    for _ in 0..3 {
        let t = Instant::now();
        m.forward(&prompt, None)?;
        println!("prefill 2560 tokens: {:.0} tokens/s", 2560.0 / t.elapsed().as_secs_f32());
    }
    for (seqs, at) in [(1u32, 32u32), (1, 2560), (4, 32), (16, 32)] {
        let mut lap = |steps: u32| -> Result<f32> {
            let t = Instant::now();
            for i in 0..steps {
                let batch: Vec<_> =
                    (0..seqs).map(|seq| Token { id: i + seq, seq, pos: at + i, logits: true }).collect();
                m.forward(&batch, None)?;
            }
            Ok((steps * seqs) as f32 / t.elapsed().as_secs_f32())
        };
        lap(50)?;
        println!("decode, {seqs} sequence(s) from position {at}: {:.1} tokens/s in total", lap(200)?);
    }
    if std::env::args().any(|a| a == "profile") {
        let one = [Token { id: 5, seq: 0, pos: 2560, logits: true }];
        for (name, batch) in [("prefill", &prompt[..]), ("decode", &one[..])] {
            m.start_profile()?;
            m.forward(batch, None)?;
            println!("{name}:");
            for (k, (n, s)) in m.profile() {
                println!("  {k:<12}{n:>6} runs {:>9.2} ms", s * 1e3);
            }
        }
    }
    let start = Instant::now();
    drop(m);
    println!("unload: {:.3} s", start.elapsed().as_secs_f32());
    Ok(())
}
