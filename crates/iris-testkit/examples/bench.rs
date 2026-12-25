//! Measures whole-model speed with random weights: `cargo run --release --example bench [q4|q8]`.
//! The model is a plain 32-layer decoder with about 1.65 billion parameters, or with `moe`, 16 layers
//! of 32 experts, 4 per token, with about 3.6 billion. `hybrid`
//! has 16 layers, three in four with linear attention; `engram` adds an 8.7 GB table on disk.
//! `large` has 128 experts per layer, 13 billion parameters in all.
use anyhow::Result;
use iris_gpu::{Gpu, GpuModel, Options, Precision};
use iris_model::{DeltaNet, Moe, PlanBuilder, Score, Token, Unary, blocks};
use iris_store::{Format, Store};
use iris_testkit::NgramPicker;
use std::time::Instant;

/// An 8.7 GB table.
const TABLE_ROWS: usize = 64_000_000;

fn flag(name: &str) -> bool {
    std::env::args().any(|a| a == name)
}

fn main() -> Result<()> {
    let q4 = flag("q4");
    let mut b = PlanBuilder::new(65536);
    let mut x = b.embed("embed", 2048);
    // `sparse`: attend to at most 512 tokens from earlier blocks. `long`: more context, fewer sequences.
    let (sparse, long) = (flag("sparse"), flag("long"));
    let sparse = sparse.then_some(blocks::Sparse { heads: 4, dim: 128, block: 16, budget: 512, eps: 1e-5 });
    let a = blocks::RotaryAttention { heads: 32, kv_heads: 8, head_dim: 64, theta: 1e6, sparse, ..Default::default() };
    let engram = flag("engram");
    let hybrid = flag("hybrid");
    let large = flag("large");
    let moe = flag("moe") || large;
    for i in 0..if moe || hybrid { 16 } else { 32 } {
        if engram && i == 2 {
            // Sized like published models: 16 rows of 128 values per token, read by the third layer.
            let sizes = vec![TABLE_ROWS as i64 / 16 - 1; 16];
            let multipliers = vec![0x5DEECE66D | 1, 0x27BB2EE687B0B0FD, 0x369DEA0F31A53F85];
            let picker = NgramPicker { multipliers, sizes, heads: 8, boundary: 0 };
            let y = iris_testkit::engram(&mut b, x, 1, TABLE_ROWS, 128, picker, 1e-5);
            x = b.add(x, y);
        }
        let h = b.rms_norm(x, &format!("{i}.n1"), 1e-5);
        let h = if hybrid && i % 4 != 3 {
            let spec = DeltaNet { key_heads: 16, value_heads: 32, key_dim: 128, value_dim: 128, updates: 1 };
            blocks::gated_delta_net(&mut b, h, &format!("{i}.linear"), spec, 4, 1e-5)
        } else {
            blocks::rotary_attention(&mut b, h, &format!("{i}.attn"), &a)
        };
        x = b.add(x, h);
        let h = b.rms_norm(x, &format!("{i}.n2"), 1e-5);
        let h = if moe {
            let spec = Moe {
                experts: if large { 128 } else { 32 },
                top_k: 4,
                hidden: 1024,
                f: Unary::Silu,
                score: Score::Softmax,
                normalize: true,
            };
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
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(format!(
        "../../target/bench-{}{format:?}.iris",
        if moe {
            "moe-"
        } else if engram {
            "engram-"
        } else if hybrid {
            "hybrid-"
        } else if sparse.is_some() {
            "sparse-"
        } else {
            ""
        }
    ));
    if Store::open(&path).is_err() {
        println!("writing random weights...");
        iris_testkit::random_weights(&plan, &path, format, 1)?;
    }
    let size = std::fs::metadata(&path)?.len() as f64;
    let gpu = Gpu::open(None)?;
    println!("{}: {:.2}B parameters, {format:?}, {:.2} GB", gpu.caps.name, params as f64 / 1e9, size / 1e9);
    let store = Store::open(&path)?;
    let start = Instant::now();
    // `vram=3000` limits it to that many megabytes.
    let vram = std::env::args().find_map(|a| a.strip_prefix("vram=")?.parse::<u64>().ok()).map(|m| m << 20);
    let opt = Options {
        vram,
        seqs: if long { 2 } else { 16 },
        ctx: if long { 16640 } else { 2816 },
        batch: 256,
        precision: if flag("precise") { Precision::Precise } else { Precision::Auto },
        ..Default::default()
    };
    let mut m = GpuModel::load(&gpu, plan, &store, opt)?;
    println!("load: {:.2} s, {:.2} GB in system memory", start.elapsed().as_secs_f32(), m.spilled() as f32 / 1e9);

    let length = if long { 16000u32 } else { 2560 };
    let prompt: Vec<_> =
        (0..length).map(|p| Token { id: p * 7 % 65536, seq: 0, pos: p, logits: p == length - 1 }).collect();
    for _ in 0..3 {
        let t = Instant::now();
        m.forward(&prompt, None)?;
        println!("prefill {length} tokens: {:.0} tokens/s", length as f32 / t.elapsed().as_secs_f32());
    }
    let more = if long { [(1u32, 32u32), (1, length)].to_vec() } else { vec![(1, 32), (1, length), (4, 32), (16, 32)] };
    for (seqs, at) in more {
        // Linear attention can only continue from where a sequence is, so those get their tokens first.
        if hybrid {
            for seq in 0..seqs {
                let start: Vec<_> = prompt[..at as usize].iter().map(|t| Token { seq, logits: false, ..*t }).collect();
                m.forward(&start, None)?;
            }
        }
        let mut lap = |from: u32, steps: u32| -> Result<f32> {
            let t = Instant::now();
            for i in from..from + steps {
                let token = |seq| Token { id: i + seq, seq, pos: at + i, logits: true };
                m.forward(&(0..seqs).map(token).collect::<Vec<_>>(), None)?;
            }
            Ok((steps * seqs) as f32 / t.elapsed().as_secs_f32())
        };
        lap(0, 50)?;
        println!("decode, {seqs} sequence(s) from position {at}: {:.1} tokens/s in total", lap(50, 200)?);
    }
    if flag("profile") {
        m.forward(&prompt, None)?;
        let one = [Token { id: 5, seq: 0, pos: length, logits: true }];
        for (name, batch) in [("prefill", &prompt[..]), ("decode", &one[..])] {
            m.start_profile()?;
            m.forward(batch, None)?;
            println!("{name}:");
            for (k, (n, s)) in m.profile() {
                println!("  {k:<12}{n:>6} runs {:>9.2} ms", s * 1e3);
            }
        }
    }
    let (hits, misses) = m.expert_stats()?;
    if hits + misses > 0 {
        println!("experts needed: {:.0}% already in VRAM", 100.0 * hits as f32 / (hits + misses) as f32);
    }
    for (hits, misses) in m.table_stats() {
        println!("table rows: {hits} from memory, {misses} from disk");
    }
    if engram {
        // How long the reads take by themselves.
        let mut t = store.table("ple.table", 0)?;
        let mut rng = iris_testkit::Rng(9);
        for tokens in [1, 16, 256] {
            let mut out = vec![0; tokens * 16 * t.row_bytes()];
            let mut times: Vec<_> = (0..200)
                .map(|_| {
                    let rows: Vec<_> = (0..tokens * 16).map(|_| rng.below(TABLE_ROWS) as u64).collect();
                    let start = Instant::now();
                    t.read(&rows, &mut out).unwrap();
                    start.elapsed().as_secs_f32() * 1e3
                })
                .collect();
            times.sort_by(f32::total_cmp);
            println!(
                "reading {tokens} tokens' rows: median {:.2} ms, 99th percentile {:.2} ms",
                times[100], times[198]
            );
        }
    }
    let start = Instant::now();
    drop(m);
    println!("unload: {:.3} s", start.elapsed().as_secs_f32());
    Ok(())
}
