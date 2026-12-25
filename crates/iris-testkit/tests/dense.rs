use iris_cpu::{CpuModel, Round};
use iris_gpu::{Gpu, GpuModel, Options, Precision};
use iris_model::{
    Adapter, Attention, DeltaNet, Loops, Moe, Pick, Plan, PlanBuilder, Score, TensorKind, Token, Unary, blocks,
};
use iris_store::{Format, Store, TensorFiles, Writer, quantize};
use iris_testkit::{
    EXACT_LIMIT, ExampleCombined, ExampleDecoder, ExampleEngram, ExampleHead, ExampleHybrid, ExampleLooped, ExampleMoe,
    FAST_LIMIT, NgramPicker, Report, conformance, difference, on_gpu, random_weights,
};
use serde_json::Value as Json;
use std::{path::PathBuf, sync::Arc};

/// Every GPU in the machine, or only `IRIS_GPU=<index>`.
fn gpus() -> Vec<Arc<Gpu>> {
    let only = std::env::var("IRIS_GPU").ok().map(|v| v.parse::<usize>().unwrap());
    let n = Gpu::list().unwrap().len();
    let v: Vec<_> = (0..n).filter(|i| only.is_none_or(|o| o == *i)).map(|i| Gpu::open(Some(i)).unwrap()).collect();
    assert!(!v.is_empty(), "no GPU to test on");
    v
}

/// A temporary file removed on drop.
struct Temp(PathBuf);
impl Temp {
    fn new(name: &str) -> Temp {
        Temp(std::env::temp_dir().join(format!("iris-{}-{name}.iris", std::process::id())))
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Compares every backend with logits saved from Hugging Face transformers.
fn check_reference(name: &str, adapter: &dyn Adapter) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let want: Json = serde_json::from_slice(&std::fs::read(dir.join(format!("{name}.json"))).unwrap()).unwrap();
    let plan = adapter.plan(&want["config"]).unwrap();
    let src = TensorFiles::open(&[dir.join(format!("{name}.safetensors"))]).unwrap();
    let file = Temp::new(name);
    let format = |k| match k {
        TensorKind::Vector => Format::F32,
        TensorKind::Table => Format::Rows,
        TensorKind::Matrix => Format::Q8,
    };
    let list: Vec<_> = plan.tensors.iter().map(|t| (t.name.clone(), format(t.kind), t.rows, t.cols)).collect();
    let mut w = Writer::create(&file.0, want["config"].clone(), &list, &[]).unwrap();
    for t in &plan.tensors {
        let mut values = match t.stack {
            Some((count, rows)) => src.read_stack(&t.name, count, rows, t.cols),
            None => src.read_f32(&t.name),
        }
        .unwrap();
        t.adjust.apply(&mut values);
        w.write(&quantize(&values, t.rows, t.cols, format(t.kind)).unwrap()).unwrap();
    }
    w.finish().unwrap();
    let store = Store::open(&file.0).unwrap();
    let ids: Vec<u32> = serde_json::from_value(want["tokens"].clone()).unwrap();
    let logits: Vec<Vec<f32>> = serde_json::from_value(want["logits"].clone()).unwrap();
    let batch: Vec<_> =
        ids.iter().enumerate().map(|(i, &id)| Token { id, seq: 0, pos: i as u32, logits: true }).collect();

    let mut cpu = CpuModel::load(plan.clone(), &store, 1, 64).unwrap();
    let d = difference(&logits, &cpu.forward(&batch, None).unwrap());
    println!("{name} CPU: {d:.1e}");
    assert!(d < 1e-4, "CPU differs from the reference by {d}");
    // Fast mode has to match the same rounding done on the CPU.
    let effect = |round, kv8| {
        let mut cpu = CpuModel::load(plan.clone(), &store, 1, 64).unwrap();
        (cpu.round, cpu.kv8) = (round, kv8);
        let out = cpu.forward(&batch, None).unwrap();
        let d = difference(&logits, &out);
        (out, d)
    };
    let ((_, half), (rounded, fast_effect)) = (effect(Round::Half, false), effect(Round::Fast, false));
    let (small_cache, cache_effect) = effect(Round::None, true);
    let (both, _) = effect(Round::Half, true);
    // Keys that land between two of 8 bits' steps may go either way if their inputs differ in the last digit.
    let half8 = difference(&small_cache, &both);
    println!(
        "{name}: rounding alone changes the worst logit by {half:.1e} (precise), {fast_effect:.1e} (fast), {cache_effect:.1e} (cache)"
    );
    for gpu in gpus() {
        let rounds = gpu.caps.int8_depth.is_some() || gpu.caps.int8_dot;
        let fast = if rounds { &rounded } else { &logits };
        // Without matrix hardware nothing else is rounded.
        for (kv8, want) in [(false, &logits), (true, &small_cache)] {
            let precision = Precision::Precise;
            let o =
                Options { seqs: 1, ctx: 64, batch: 64, precision, kv8, matrix_hardware: false, ..Default::default() };
            let mut m = GpuModel::load(&gpu, plan.clone(), &store, o).unwrap();
            let d = difference(want, &m.forward(&batch, None).unwrap());
            assert!(d < 0.005, "{} without matrices, 8-bit cache {kv8}, is off by {d}", gpu.caps.name);
        }
        for (precision, kv8, want, limit) in [
            (Precision::Precise, false, &logits, EXACT_LIMIT.max(3.0 * half)),
            (Precision::Precise, true, &small_cache, EXACT_LIMIT.max(3.0 * half8)),
            (Precision::Fast, false, fast, FAST_LIMIT.max(fast_effect)),
        ] {
            let o = Options { seqs: 1, ctx: 64, batch: 64, precision, kv8, ..Default::default() };
            let mut m = GpuModel::load(&gpu, plan.clone(), &store, o).unwrap();
            let d = difference(want, &m.forward(&batch, None).unwrap());
            println!("{name} {} {precision:?}, 8-bit cache {kv8}: {d:.1e}", gpu.caps.name);
            assert!(d < limit, "{} {precision:?} with 8-bit cache {kv8} is off by {d}", gpu.caps.name);
        }
    }
}

#[test]
fn dense_matches_hugging_face() {
    on_gpu(|| {
        check_reference("dense", &ExampleDecoder);
    })
}

#[test]
fn moe_matches_hugging_face() {
    on_gpu(|| {
        check_reference("moe", &ExampleMoe);
    })
}

#[test]
fn hybrid_matches_hugging_face() {
    on_gpu(|| check_reference("hybrid", &ExampleHybrid))
}

#[test]
fn combined_matches_hugging_face() {
    on_gpu(|| check_reference("combined", &ExampleCombined))
}

/// Few enough blocks that most of the sequence is left out, blocks of odd sizes, and in a loop.
#[test]
fn sparse_attention_agrees() {
    on_gpu(|| {
        for (block, budget, loops) in [(4, 8, None), (5, 15, Some(2)), (16, 16, None)] {
            let mut b = PlanBuilder::new(200);
            let x = b.embed("embed", 96);
            let a = blocks::RotaryAttention {
                heads: 4,
                kv_heads: 2,
                head_dim: 32,
                theta: 1e4,
                rotary_dims: Some(16),
                sparse: Some(blocks::Sparse { heads: 3, dim: 32, block, budget, eps: 1e-6 }),
                ..Default::default()
            };
            let body = |b: &mut PlanBuilder, x| {
                let h = b.rms_norm(x, "norm", 1e-6);
                let h = blocks::rotary_attention(b, h, "attn", &a);
                let x = b.add(x, h);
                b.rms_norm(x, "out_norm", 1e-6)
            };
            let x = match loops {
                Some(_) => b.repeat(Loops { min: 1, max: 3 }, x, body),
                None => body(&mut b, x),
            };
            let x = b.outputs(x);
            let logits = b.linear(x, "embed", 200);
            check(&format!("sparse-{block}"), &b.finish(logits).unwrap(), loops);
        }
    })
}

/// Head sizes as in published models and ones that don't fill a workgroup, also inside a loop.
#[test]
fn linear_attention_agrees() {
    on_gpu(|| {
        for (key_dim, value_dim, loops) in [(128, 128, None), (20, 88, Some(2))] {
            let mut b = PlanBuilder::new(200);
            let x = b.embed("embed", 96);
            let spec = DeltaNet { key_heads: 2, value_heads: 4, key_dim, value_dim, updates: 1 };
            let body = |b: &mut PlanBuilder, x| {
                let h = b.rms_norm(x, "norm", 1e-6);
                let h = blocks::gated_delta_net(b, h, "mixer", spec, 4, 1e-6);
                let x = b.add(x, h);
                b.rms_norm(x, "out_norm", 1e-6)
            };
            let x = match loops {
                Some(_) => b.repeat(Loops { min: 1, max: 3 }, x, body),
                None => body(&mut b, x),
            };
            let x = b.outputs(x);
            let logits = b.linear(x, "embed", 200);
            check("linear", &b.finish(logits).unwrap(), loops);
        }
    })
}

#[test]
fn engram_matches_hugging_face() {
    on_gpu(|| check_reference("engram", &ExampleEngram))
}

/// Several streams, a table read inside a loop, rows that cross pages, and no row cache.
#[test]
fn engram_agrees() {
    on_gpu(|| {
        let picker = || NgramPicker {
            multipliers: vec![0x5DEECE66D | 1, 0x27BB2EE687B0B0FD, 0x369DEA0F31A53F85],
            sizes: vec![1009, 1013, 1019, 1021, 1031, 1033],
            heads: 3,
            boundary: 7,
        };
        for loops in [None, Some(2)] {
            let mut b = PlanBuilder::new(200);
            let x = b.embed("embed", 128);
            let body = |b: &mut PlanBuilder, x| {
                let y = iris_testkit::engram(b, x, 2, 6144, 96, picker(), 1e-6);
                let x = b.add(x, y);
                b.rms_norm(x, "norm", 1e-6)
            };
            let x = match loops {
                Some(_) => b.repeat(Loops { min: 1, max: 3 }, x, body),
                None => body(&mut b, x),
            };
            let x = b.outputs(x);
            let logits = b.linear(x, "embed", 200);
            check("engram", &b.finish(logits).unwrap(), loops);
        }
    })
}

/// Routing details the reference model doesn't cover.
#[test]
fn experts_agree() {
    on_gpu(|| {
        for (experts, top_k, score, normalize) in
            [(100, 3, Score::Softmax, false), (5, 5, Score::Sigmoid, false), (24, 1, Score::Sigmoid, true)]
        {
            let mut b = PlanBuilder::new(200);
            let x = b.embed("embed", 96);
            let h = b.rms_norm(x, "norm", 1e-6);
            let spec = Moe { experts, top_k, hidden: 160, f: Unary::Gelu, score, normalize };
            // One layer only: random routers are full of near ties, so rounding in one layer would send
            // tokens to different experts in the next, which says nothing about the kernels.
            let h = blocks::moe(&mut b, h, "moe", spec);
            let x = b.add(x, h);
            let x = b.outputs(x);
            let logits = b.linear(x, "embed", 200);
            check(&format!("moe-{experts}"), &b.finish(logits).unwrap(), None);
        }
    })
}

/// One rounded layer at a time leaves nothing to amplify a difference, so the GPU has to do exactly what
/// the CPU does.
#[test]
fn fast_kernels_are_exact() {
    on_gpu(|| {
        for format in [Format::Q8, Format::Q4] {
            for experts in [0, 10] {
                let mut b = PlanBuilder::new(200);
                let x = b.embed("embed", 96);
                let x = b.rms_norm(x, "norm", 1e-6);
                let x = if experts > 0 {
                    let score = Score::Softmax;
                    let spec = Moe { experts, top_k: 2, hidden: 160, f: Unary::Gelu, score, normalize: true };
                    blocks::moe(&mut b, x, "moe", spec)
                } else {
                    blocks::gated_ffn(&mut b, x, "ffn", 160, Unary::Gelu)
                };
                let logits = b.outputs(x);
                let logits = b.linear(logits, "head", 200);
                let plan = b.finish(logits).unwrap();
                let file = Temp::new("fast");
                random_weights(&plan, &file.0, format, 5).unwrap();
                let store = Store::open(&file.0).unwrap();
                for gpu in gpus().into_iter().filter(|g| g.caps.int8_depth.is_some() || g.caps.int8_dot) {
                    // Up to 4 tokens, matrices take inputs as they are; experts always round.
                    for len in if experts > 0 { [5, 16, 17, 33, 64] } else { [2, 4, 16, 33, 64] } {
                        let batch = iris_testkit::prompt(&mut iris_testkit::Rng(77), 200, 0, len);
                        let mut cpu = CpuModel::load(plan.clone(), &store, 1, 64).unwrap();
                        cpu.round = if len > 4 { Round::Fast } else { Round::None };
                        let want = cpu.forward(&batch, None).unwrap();
                        for matrix_hardware in [true, false] {
                            let o = Options { ctx: 64, batch: 64, matrix_hardware, ..Default::default() };
                            let got =
                                GpuModel::load(&gpu, plan.clone(), &store, o).unwrap().forward(&batch, None).unwrap();
                            // A value halfway between two integers may still go either way, in a rare row.
                            let mut rows: Vec<_> =
                                want.iter().zip(&got).map(|(a, b)| difference(&[a.clone()], &[b.clone()])).collect();
                            rows.sort_by(f32::total_cmp);
                            let (typical, worst) = (rows[len * 3 / 4], rows[len - 1]);
                            println!(
                                "fast {format:?} experts {experts} len {len} matrix {matrix_hardware}: {typical:.1e} {worst:.1e}"
                            );
                            // Without matrix hardware the router is computed more precisely than the CPU imitates.
                            let limit = if experts > 0 && !matrix_hardware { 0.01 } else { 1e-4 };
                            assert!(typical < limit && worst < 0.02, "{typical} {worst}");
                        }
                    }
                }
            }
        }
    })
}

fn check(name: &str, plan: &Plan, loops: Option<usize>) {
    for format in [Format::Q8, Format::Q4] {
        let file = Temp::new(&format!("{name}-{format:?}-{loops:?}"));
        random_weights(plan, &file.0, format, 5).unwrap();
        let store = Store::open(&file.0).unwrap();
        for gpu in gpus() {
            let r: Report =
                conformance(&gpu, plan, &store, loops).unwrap_or_else(|e| panic!("{} {format:?}: {e}", gpu.caps.name));
            let can_spill = ["everything", "looped", "moe-100", "moe-24", "linear"].contains(&name);
            assert!(r.spilled_bytes > 0 || !can_spill, "nothing was moved to system memory");
            println!("{name} {format:?} loops {loops:?} on {}: {r:?}", gpu.caps.name);
        }
    }
}

/// Uses every operation, sizes that don't line up with tiles, and shared weights.
fn everything(loops: Option<Loops>) -> Plan {
    let mut b = PlanBuilder::new(301);
    let x = b.embed("embed", 96);
    let x = b.scale(x, 1.5);
    let body = |b: &mut PlanBuilder, x| {
        let mut x = x;
        for (i, f) in [Unary::Silu, Unary::Gelu, Unary::GeluTanh, Unary::Relu].into_iter().enumerate() {
            let h = b.rms_norm(x, &format!("{i}.n1"), 1e-6);
            // Head sizes that do and don't suit matrix hardware, and one wider than 64.
            let (heads, head_dim) = [(6, 16), (4, 24), (2, 80), (4, 72)][i];
            let a = blocks::RotaryAttention {
                heads,
                kv_heads: 2,
                head_dim,
                theta: 1e4,
                qkv_bias: i % 2 == 1,
                qk_norm: (i > 1).then_some(1e-6),
                rotary_dims: (i == 2).then_some(12),
                gated: i == 0,
                window: (i % 2 == 1).then_some(9 + 30 * i),
                ..Default::default()
            };
            let h = blocks::rotary_attention(b, h, &format!("{i}.attn"), &a);
            let h = b.truncated_rope(h, 32, 5 + i, 1e4);
            let gates = b.linear(x, &format!("{i}.gates"), 3);
            let gates = b.unary(Unary::Sigmoid, gates);
            let h = b.gate(gates, h);
            let h = b.mul_vector(h, &format!("{i}.scale"));
            x = b.add(x, h);
            let h = b.rms_norm(x, &format!("{i}.n2"), 1e-6);
            let h = blocks::gated_ffn(b, h, &format!("{i}.ffn"), 160 + 32 * i, f);
            x = b.add(x, h);
        }
        b.rms_norm(x, "body_norm", 1e-6)
    };
    let x = match loops {
        Some(l) => b.repeat(l, x, body),
        None => body(&mut b, x),
    };
    let x = b.outputs(x);
    let logits = b.linear(x, "embed", 301);
    b.finish(logits).unwrap()
}

#[test]
fn every_operation_agrees() {
    on_gpu(|| {
        check("everything", &everything(None), None);
    })
}

#[test]
fn looped_models_agree() {
    on_gpu(|| {
        let plan = everything(Some(Loops { min: 1, max: 3 }));
        check("looped", &plan, Some(1));
        check("looped", &plan, Some(3));
    })
}

/// Looping twice must equal writing the layers out twice with the same weights.
#[test]
fn looping_equals_unrolling() {
    on_gpu(|| {
        let layer = |b: &mut PlanBuilder, x| {
            let a = blocks::RotaryAttention { heads: 2, kv_heads: 1, head_dim: 16, theta: 1e4, ..Default::default() };
            let h = blocks::rotary_attention(b, x, "attn", &a);
            let y = b.add(x, h);
            b.rms_norm(y, "norm", 1e-6)
        };
        let build = |looped: bool| {
            let mut b = PlanBuilder::new(64);
            let x = b.embed("embed", 32);
            let x = if looped {
                b.repeat(Loops { min: 1, max: 4 }, x, layer)
            } else {
                let x = layer(&mut b, x);
                layer(&mut b, x)
            };
            let x = b.outputs(x);
            let logits = b.linear(x, "embed", 64);
            b.finish(logits).unwrap()
        };
        let (a, b) = (build(true), build(false));
        let file = Temp::new("unroll");
        random_weights(&a, &file.0, Format::Q8, 9).unwrap();
        let store = Store::open(&file.0).unwrap();
        let batch = iris_testkit::prompt(&mut iris_testkit::Rng(3), 64, 0, 20);
        let run = |p: &Plan, loops| CpuModel::load(p.clone(), &store, 1, 32).unwrap().forward(&batch, loops).unwrap();
        assert!(difference(&run(&a, Some(2)), &run(&b, None)) < 1e-6);
        // Without a setting, a looped model runs as often as it can.
        assert_eq!(run(&a, None), run(&a, Some(4)));
        assert_ne!(run(&a, None), run(&a, Some(2)));
    })
}

#[test]
fn mistakes_are_reported() {
    on_gpu(|| {
        let mut b = PlanBuilder::new(64);
        let x = b.embed("embed", 32);
        let bad = Attention { heads: 3, kv_heads: 1, head_dim: 16, scale: 1.0, window: None };
        b.attention(x, x, x, bad);
        assert!(b.finish(x).unwrap_err().to_string().contains("attention"));

        let plan = everything(Some(Loops { min: 1, max: 3 }));
        let file = Temp::new("mistakes");
        random_weights(&plan, &file.0, Format::Q8, 5).unwrap();
        let store = Store::open(&file.0).unwrap();
        let gpu = Gpu::open(None).unwrap();
        let mut m = GpuModel::load(&gpu, plan, &store, Options { ctx: 8, ..Default::default() }).unwrap();
        let ok = Token { id: 1, seq: 0, pos: 0, logits: true };
        assert!(m.forward(&[Token { id: 9999, ..ok }], None).is_err());
        assert!(m.forward(&[Token { seq: 1, ..ok }], None).is_err());
        assert!(m.forward(&[Token { pos: 8, ..ok }], None).is_err());
        assert!(m.forward(&[ok], Some(4)).is_err());
        // An error must not break later requests.
        assert_eq!(m.forward(&[ok], None).unwrap().len(), 1);
    })
}

/// Models with convolutions only keep their recent history. Cutting a long sequence back must either give what
/// starting over would, or be refused.
#[test]
fn long_sequences_can_be_cut_back() {
    on_gpu(|| {
        let mut b = PlanBuilder::new(301);
        let x = b.embed("embed", 64);
        let h = b.conv(x, "conv", 7, 3);
        let x = b.add(x, h);
        let a = blocks::RotaryAttention {
            heads: 2,
            kv_heads: 1,
            head_dim: 32,
            theta: 1e4,
            window: Some(50),
            ..Default::default()
        };
        let h = blocks::rotary_attention(&mut b, x, "attn", &a);
        let x = b.add(x, h);
        let x = b.outputs(x);
        let logits = b.linear(x, "embed", 301);
        let conv = b.finish(logits).unwrap();
        assert!(conv.rewindable());
        let file = Temp::new("cut");
        random_weights(&conv, &file.0, Format::Q8, 5).unwrap();
        let store = Store::open(&file.0).unwrap();
        for gpu in gpus() {
            let opt = Options { seqs: 4, ctx: 16384, precision: Precision::Precise, ..Default::default() };
            let mut m = GpuModel::load(&gpu, conv.clone(), &store, opt).unwrap();
            let tokens = |seq, range: std::ops::Range<usize>, salt: usize| -> Vec<Token> {
                let end = range.end;
                range
                    .map(|p| Token { id: ((p * 31 + salt) % 301) as u32, seq, pos: p as u32, logits: p + 40 >= end })
                    .collect()
            };
            m.forward(&tokens(0, 0..9000, 0), None).unwrap();
            assert!(m.can_cut(0, 5000) && !m.can_cut(0, 4800));
            assert!(m.forward(&tokens(0, 4800..4900, 9), None).is_err(), "history that is gone was used");
            assert!(m.copy_state(0, 1, 4800, None).is_err() && m.save_state(0, 4800, None).is_err());
            // The same by copying, by saving, and in place.
            m.copy_state(0, 1, 5000, None).unwrap();
            let saved = m.save_state(0, 5000, None).unwrap();
            m.load_state(2, 5000, None, &saved).unwrap();
            m.forward(&tokens(3, 0..5000, 0), None).unwrap();
            let want = m.forward(&tokens(3, 5000..5100, 9), None).unwrap();
            for seq in [1usize, 2, 0] {
                assert!(!m.can_cut(seq, 4800), "copies must remember what they lost");
                let got = m.forward(&tokens(seq as u32, 5000..5100, 9), None).unwrap();
                assert!(difference(&want, &got) < EXACT_LIMIT, "sequence {seq}: {}", difference(&want, &got));
            }
            // Starting over is always possible.
            m.forward(&tokens(0, 0..100, 0), None).unwrap();
            assert!(m.can_cut(0, 1));
        }
    })
}

/// Long histories take other paths than the short ones used elsewhere: single tokens' attention is split into parts.
#[test]
fn long_histories_agree() {
    on_gpu(|| {
        let mut b = PlanBuilder::new(301);
        let mut x = b.embed("embed", 96);
        // Heads that share keys in twos, in threes and not at all, sizes with and without matrix hardware, a window that
        // is long enough to be split, and sparse attention.
        let sparse = blocks::Sparse { heads: 2, dim: 32, block: 16, budget: 64, eps: 1e-6 };
        let kinds = [(4, 2, 16, None), (6, 2, 80, None), (4, 4, 24, None), (8, 2, 64, Some(1100)), (4, 1, 32, None)];
        for (i, (heads, kv_heads, head_dim, window)) in kinds.into_iter().enumerate() {
            let a = blocks::RotaryAttention {
                heads,
                kv_heads,
                head_dim,
                theta: 1e4,
                window,
                sparse: (i == 4).then_some(sparse),
                ..Default::default()
            };
            let h = b.rms_norm(x, &format!("{i}.n"), 1e-6);
            let h = blocks::rotary_attention(&mut b, h, &format!("{i}.attn"), &a);
            x = b.add(x, h);
        }
        let x = b.outputs(x);
        let logits = b.linear(x, "embed", 301);
        let plan = b.finish(logits).unwrap();
        let file = Temp::new("long");
        random_weights(&plan, &file.0, Format::Q8, 5).unwrap();
        let store = Store::open(&file.0).unwrap();
        let (ctx, n) = (1600, 1500);
        let tokens: Vec<_> = (0..n)
            .map(|p| Token { id: (p * 31 + p * p) % 301, seq: 1, pos: p, logits: p + 20 >= n || p % 100 == 0 })
            .collect();
        let cpu = |round, kv8| {
            let mut cpu = CpuModel::load(plan.clone(), &store, 2, ctx).unwrap();
            (cpu.round, cpu.kv8) = (round, kv8);
            cpu.forward(&tokens, None).unwrap()
        };
        let (exact, small) = (cpu(Round::None, false), cpu(Round::None, true));
        let effect = difference(&small, &cpu(Round::Half, true));
        for gpu in gpus() {
            for (matrix_hardware, kv8) in [(true, false), (false, false), (true, true), (false, true)] {
                let want = if kv8 { &small } else { &exact };
                let limit = if kv8 && matrix_hardware { EXACT_LIMIT.max(3.0 * effect) } else { EXACT_LIMIT };
                let precision = Precision::Precise;
                let opt = Options { seqs: 2, ctx, precision, matrix_hardware, kv8, ..Default::default() };
                let mut m = GpuModel::load(&gpu, plan.clone(), &store, opt).unwrap();
                let got = m.forward(&tokens, None).unwrap();
                let d = difference(want, &got);
                assert!(d < limit, "{}, matrices {matrix_hardware}, 8-bit cache {kv8}: {d}", gpu.caps.name);
                // One at a time, where parts are joined.
                let last = tokens.len() - 20;
                let one: Vec<_> = tokens[last..].iter().flat_map(|t| m.forward(&[*t], None).unwrap()).collect();
                let d = difference(&want[want.len() - 20..], &one);
                assert!(
                    d < limit,
                    "{}, matrices {matrix_hardware}, 8-bit cache {kv8}, single tokens: {d}",
                    gpu.caps.name
                );
            }
        }
    })
}

/// Linear attention with several updates per token, in a loop whose vectors depend on the pass and the loop count.
#[test]
fn loop_dependent_parts_agree() {
    on_gpu(|| {
        let loops = Loops { min: 1, max: 3 };
        let (pass, count) = (Pick::Pass(loops), Pick::Loops(loops));
        let rows = |n| (0..n).map(|p| pass.row(Some(n), p).unwrap()).collect::<Vec<_>>();
        assert_eq!((rows(1), rows(2), rows(3)), (vec![0], vec![1, 2], vec![3, 4, 5]));
        assert_eq!((pass.rows(), count.rows()), (6, 3));
        assert_eq!((pass.row(None, 2).unwrap(), count.row(None, 0).unwrap()), (5, 2));
        let spec = DeltaNet { key_heads: 2, value_heads: 4, key_dim: 16, value_dim: 24, updates: 3 };
        let mut b = PlanBuilder::new(200);
        let start = b.embed("embed", 64);
        let x = b.repeat(loops, start, |b, x| {
            let x = b.mul_picked(x, "by_pass", pass);
            let x = b.add(x, start);
            let h = b.rms_norm(x, "norm", 1e-6);
            let q = b.linear(h, "q", 32);
            let q = b.l2_norm(q, 16, 1e-6);
            let k = b.linear(h, "k", 96);
            let k = b.l2_norm(k, 16, 1e-6);
            let v = b.linear(h, "v", 288);
            let beta = b.linear(h, "beta", 12);
            let beta = b.unary(Unary::Sigmoid, beta);
            let decay = b.linear(h, "decay", 4);
            let decay = b.unary(Unary::Softplus, decay);
            let decay = b.scale(decay, -0.5);
            let h = b.delta_net([q, k, v, beta, decay], spec);
            let h = b.linear(h, "out", 64);
            let x = b.add(x, h);
            b.rms_norm(x, "out_norm", 1e-6)
        });
        let x = b.add_picked(x, "by_count", count);
        let x = b.outputs(x);
        let logits = b.linear(x, "embed", 200);
        let plan = b.finish(logits).unwrap();
        for n in [1, 2, 3] {
            check("updates", &plan, Some(n));
        }
    })
}

/// Guessing and checking must leave no trace: whatever was guessed, the rest is as if it had never happened.
#[test]
fn wrong_guesses_leave_no_trace() {
    on_gpu(|| {
        let loops = Loops { min: 1, max: 3 };
        let build = |recurrent: bool| {
            let spec = DeltaNet { key_heads: 2, value_heads: 4, key_dim: 16, value_dim: 24, updates: 1 };
            let mut b = PlanBuilder::new(200);
            let layer = |b: &mut PlanBuilder, x, name: &str| {
                let h = b.rms_norm(x, &format!("{name}.n1"), 1e-6);
                let a =
                    blocks::RotaryAttention { heads: 4, kv_heads: 2, head_dim: 16, theta: 1e4, ..Default::default() };
                let h = blocks::rotary_attention(b, h, &format!("{name}.attn"), &a);
                let x = b.add(x, h);
                let h = b.rms_norm(x, &format!("{name}.n2"), 1e-6);
                let h = if recurrent {
                    blocks::gated_delta_net(b, h, &format!("{name}.linear"), spec, 4, 1e-6)
                } else {
                    b.conv(h, &format!("{name}.conv"), 4, 1)
                };
                b.add(x, h)
            };
            let x = b.embed("embed", 64);
            let x = layer(&mut b, x, "in");
            let x = b.repeat(loops, x, |b, x| {
                let x = layer(b, x, "loop");
                b.rms_norm(x, "loop.out", 1e-6)
            });
            let x = layer(&mut b, x, "out");
            let x = b.outputs(x);
            let logits = b.linear(x, "embed", 200);
            b.finish(logits).unwrap()
        };
        let with_head = |recurrent| {
            let config = serde_json::json!({ "vocab_size": 200, "recurrent": recurrent });
            ExampleHead.plan(&config).unwrap()
        };
        for (recurrent, head) in [(true, false), (false, false), (true, true), (false, true)] {
            let plan = if head { with_head(recurrent) } else { build(recurrent) };
            let file = Temp::new(&format!("guess-{recurrent}-{head}"));
            random_weights(&plan, &file.0, Format::Q8, 5).unwrap();
            let store = Store::open(&file.0).unwrap();
            let token = |seq, pos: u32, salt| Token { id: (pos * 31 + salt) % 200, seq, pos, logits: true };
            for gpu in gpus() {
                let opt =
                    Options { seqs: 2, ctx: 128, precision: Precision::Precise, guesses: true, ..Default::default() };
                let load = |guesses| GpuModel::load(&gpu, plan.clone(), &store, Options { guesses, ..opt }).unwrap();
                let (mut plain, mut m) = (load(false), load(true));
                let prompt: Vec<_> = (0..2).flat_map(|s| (0..20).map(move |p| token(s, p, 0))).collect();
                plain.forward(&prompt, None).unwrap();
                m.forward(&prompt, None).unwrap();
                let (mut at, mut out) = ([20u32, 20], vec![]);
                let same = |a: &[Vec<f32>], b: &[Vec<f32>], what: &str| {
                    let d = difference(a, b);
                    assert!(d < EXACT_LIMIT, "{}, recurrent {recurrent}, head {head}, {what}: {d}", gpu.caps.name);
                };
                for round in 0..24u32 {
                    // Alone with up to 3 guesses, or both with 1 each. `right` of them turn out right.
                    let (seqs, guesses) =
                        if round % 3 == 2 { (vec![0, 1], 1) } else { (vec![round % 2], 1 + round % 3) };
                    let right = round / 3 % (guesses + 1);
                    let salt = |i: u32| if i <= right { 0 } else { 77 };
                    // Guesses go one token at a time from the last known one, with a single loop.
                    for g in 0..guesses {
                        let batch: Vec<_> =
                            seqs.iter().map(|&s| token(s, at[s as usize] + g, if g < right { 0 } else { 5 })).collect();
                        match head {
                            true => m.guess_with_head(&batch, g > 0, &mut out).unwrap(),
                            false => m.guess(&batch, Some(1), g > 0, &mut out).unwrap(),
                        }
                    }
                    let batch: Vec<_> = seqs
                        .iter()
                        .flat_map(|&s| (0..=guesses).map(move |i| (s, i)))
                        .map(|(s, i)| token(s, at[s as usize] + i, salt(i)))
                        .collect();
                    m.check(&batch, None, &mut out).unwrap();
                    for (n, &s) in seqs.iter().enumerate() {
                        let new: Vec<_> = (0..=right).map(|i| token(s, at[s as usize] + i, 0)).collect();
                        let want: Vec<_> = new.iter().flat_map(|t| plain.forward(&[*t], None).unwrap()).collect();
                        let from = n * (guesses as usize + 1);
                        same(&want, &out[from..=from + right as usize], &format!("round {round}"));
                        at[s as usize] += right + 1;
                        m.settle(s as usize, at[s as usize] as usize).unwrap();
                    }
                    if round % 7 == 6 {
                        // Ordinary steps, and moving a sequence, work as before.
                        let t = [token(0, at[0], 0)];
                        same(&plain.forward(&t, None).unwrap(), &m.forward(&t, None).unwrap(), "a plain step");
                        at[0] += 1;
                        let saved = m.save_state(0, at[0] as usize, None).unwrap();
                        m.load_state(0, at[0] as usize, None, &saved).unwrap();
                    }
                }
                assert!(
                    m.settle(0, at[0] as usize + 9).is_err()
                        && plain.guess(&prompt[..1], None, false, &mut out).is_err()
                );
            }
        }
    })
}

/// The guessing head sees the model's state after one token and the next token, and nothing for the first.
#[test]
fn guessing_heads_agree() {
    on_gpu(|| {
        for recurrent in [true, false] {
            let config = serde_json::json!({ "vocab_size": 200, "recurrent": recurrent });
            let plan = ExampleHead.plan(&config).unwrap();
            let file = Temp::new(&format!("head-{recurrent}"));
            random_weights(&plan, &file.0, Format::Q8, 5).unwrap();
            let store = Store::open(&file.0).unwrap();
            let batch = iris_testkit::prompt(&mut iris_testkit::Rng(4), 200, 1, 60);
            let (want, guesses) =
                CpuModel::load(plan.clone(), &store, 2, 64).unwrap().forward_both(&batch, None).unwrap();
            let mut cpu = CpuModel::load(plan.clone(), &store, 2, 64).unwrap();
            cpu.round = Round::Half;
            let (half, half_guesses) = cpu.forward_both(&batch, None).unwrap();
            // What rounding inputs to 16 bits does to this model by itself.
            let limit = |a: &[Vec<f32>], b: &[Vec<f32>]| EXACT_LIMIT.max(3.0 * difference(a, b));
            let (limit, guess_limit) = (limit(&want, &half), limit(&guesses[1..], &half_guesses[1..]));
            for gpu in gpus() {
                let opt = Options {
                    seqs: 2,
                    ctx: 64,
                    precision: Precision::Precise,
                    kv8: false,
                    guesses: true,
                    ..Default::default()
                };
                let mut m = GpuModel::load(&gpu, plan.clone(), &store, opt).unwrap();
                let (mut got, mut out, mut at) = (vec![], vec![], 0);
                // In pieces of many sizes. Before each, the head guesses from what is known so far.
                for size in [1, 2, 17, 5, 1, 34] {
                    if at > 0 {
                        m.guess_with_head(&batch[at..=at], false, &mut out).unwrap();
                        let d = difference(&guesses[at..=at], &out);
                        assert!(d < guess_limit, "{}, recurrent {recurrent}, guess at {at}: {d}", gpu.caps.name);
                    }
                    got.extend(m.forward(&batch[at..at + size], None).unwrap());
                    at += size;
                }
                let d = difference(&want, &got);
                assert!(d < limit, "{}, recurrent {recurrent}: {d}", gpu.caps.name);
            }
            // Files without the head's tensors work, only without guessing.
            let short = Temp::new(&format!("headless-{recurrent}"));
            random_weights(&plan.clone().without_head(), &short.0, Format::Q8, 5).unwrap();
            let store = Store::open(&short.0).unwrap();
            assert!(
                CpuModel::load(plan.clone(), &store, 2, 64).unwrap().forward_both(&batch, None).unwrap().1.is_empty()
            );
            let opt = Options { ctx: 64, guesses: true, ..Default::default() };
            let mut m = GpuModel::load(&gpus()[0], plan.clone(), &store, opt).unwrap();
            m.forward(&[Token { seq: 0, ..batch[0] }], None).unwrap();
            assert!(m.guess_with_head(&[Token { seq: 0, ..batch[1] }], false, &mut vec![]).is_err());
        }
    })
}

/// Everything a model returns over a fixed, irregular series of steps, as hashes.
fn irregular_steps(m: &mut GpuModel, head: bool, guess: bool, seed: u64, vocab: usize) -> Vec<u64> {
    use std::hash::{Hash, Hasher};
    let mut rng = iris_testkit::Rng(seed);
    let mut at = [0u32; 3];
    let (mut out, mut hashes) = (vec![], vec![]);
    let mut note = |o: &Vec<Vec<f32>>| {
        let mut h = std::hash::DefaultHasher::new();
        o.iter().flatten().for_each(|v| v.to_bits().hash(&mut h));
        hashes.push(h.finish());
    };
    for _ in 0..60 {
        let seqs: Vec<usize> = (0..3).filter(|_| rng.below(2) == 0).collect();
        let mut batch = vec![];
        for &s in &seqs {
            let n = [1, 1, 1, 2, 5, 17, 33][rng.below(7)].min(250 - at[s] as usize);
            batch.extend((0..n as u32).map(|i| Token {
                id: rng.below(vocab) as u32,
                seq: s as u32,
                pos: at[s] + i,
                logits: true,
            }));
            at[s] += n as u32;
        }
        if !batch.is_empty() {
            m.forward_into(&batch, None, &mut out).unwrap();
            note(&out);
        }
        if guess && at[0] > 0 && at[0] < 240 {
            let t: Vec<_> =
                (0..3).map(|i| Token { id: rng.below(vocab) as u32, seq: 0, pos: at[0] + i, logits: true }).collect();
            for (i, t) in t.iter().enumerate().take(2) {
                if head { m.guess_with_head(&[*t], i > 0, &mut out) } else { m.guess(&[*t], Some(1), i > 0, &mut out) }
                    .unwrap();
                note(&out);
            }
            m.check(&t, None, &mut out).unwrap();
            note(&out);
            at[0] += 1 + rng.below(3) as u32;
            m.settle(0, at[0] as usize).unwrap();
        }
    }
    hashes
}

/// Between kernels the GPU waits only as much as they need. A wait that is missing somewhere would show as results that
/// differ, now and then, from those with full waits.
#[test]
fn short_waits_are_enough() {
    on_gpu(|| {
        let config = |name: &str| -> Json {
            let file = format!("{}/tests/fixtures/{name}.json", env!("CARGO_MANIFEST_DIR"));
            serde_json::from_slice::<Json>(&std::fs::read(file).unwrap()).unwrap()["config"].clone()
        };
        let small = |recurrent: bool| serde_json::json!({ "vocab_size": 260, "recurrent": recurrent });
        // With whether they have a guessing head, and whether they can guess at all.
        let plans = [
            (ExampleHead.plan(&small(true)), true, true),
            (ExampleHead.plan(&small(false)), true, true),
            (ExampleLooped.plan(&small(true)), false, true),
            (ExampleHybrid.plan(&config("hybrid")), false, false),
            (ExampleMoe.plan(&config("moe")), false, false),
            (ExampleCombined.plan(&config("combined")), false, false),
        ];
        for (i, (plan, head, guesses)) in plans.into_iter().enumerate() {
            let plan = plan.unwrap();
            let file = Temp::new(&format!("waits-{i}"));
            random_weights(&plan, &file.0, Format::Q8, 5).unwrap();
            let store = Store::open(&file.0).unwrap();
            for gpu in gpus() {
                for (seed, precision) in [(1, Precision::Precise), (2, Precision::Fast), (3, Precision::Precise)] {
                    let run = |full_waits| {
                        let opt = Options {
                            seqs: 3,
                            ctx: 256,
                            batch: 64,
                            precision,
                            guesses,
                            full_waits,
                            ..Default::default()
                        };
                        let mut m = GpuModel::load(&gpu, plan.clone(), &store, opt).unwrap();
                        irregular_steps(&mut m, head, guesses, seed, plan.vocab)
                    };
                    assert!(run(true) == run(false), "{}, model {i}, {precision:?}", gpu.caps.name);
                }
            }
        }
    })
}
