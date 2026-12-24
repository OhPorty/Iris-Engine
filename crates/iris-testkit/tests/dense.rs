use anyhow::Result;
use iris_cpu::CpuModel;
use iris_gpu::{Gpu, GpuModel, Options, Precision};
use iris_model::{Adapter, Attention, Loops, Plan, PlanBuilder, TensorKind, Token, Unary, blocks};
use iris_store::{Format, SafeTensors, Store, Writer, quantize};
use iris_testkit::{Report, conformance, difference, random_weights};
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

/// The example architecture: a plain pre-norm decoder. Also a template for real adapters.
struct Decoder;
impl Adapter for Decoder {
    fn plan(&self, c: &Json) -> Result<Plan> {
        let n = |k: &str| c[k].as_u64().unwrap_or_else(|| panic!("config has no {k}")) as usize;
        let (width, eps) = (n("hidden_size"), c["rms_norm_eps"].as_f64().unwrap() as f32);
        let attention = blocks::RotaryAttention {
            heads: n("num_attention_heads"),
            kv_heads: n("num_key_value_heads"),
            head_dim: width / n("num_attention_heads"),
            theta: c["rope_theta"].as_f64().unwrap() as f32,
            qkv_bias: false,
        };
        let mut b = PlanBuilder::new(n("vocab_size"));
        let mut x = b.embed("model.embed_tokens.weight", width);
        for i in 0..n("num_hidden_layers") {
            let p = format!("model.layers.{i}");
            let h = b.rms_norm(x, &format!("{p}.input_layernorm.weight"), eps);
            let h = blocks::rotary_attention(&mut b, h, &format!("{p}.self_attn"), &attention);
            x = b.add(x, h);
            let h = b.rms_norm(x, &format!("{p}.post_attention_layernorm.weight"), eps);
            let h = blocks::gated_ffn(&mut b, h, &format!("{p}.mlp"), n("intermediate_size"), Unary::Silu);
            x = b.add(x, h);
        }
        let x = b.outputs(x);
        let x = b.rms_norm(x, "model.norm.weight", eps);
        let logits = b.linear(x, "lm_head.weight", n("vocab_size"));
        b.finish(logits)
    }
}

#[test]
fn matches_hugging_face() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    let want: Json = serde_json::from_slice(&std::fs::read(dir.join("dense.json")).unwrap()).unwrap();
    let plan = Decoder.plan(&want["config"]).unwrap();
    let src = SafeTensors::open(&[dir.join("dense.safetensors")]).unwrap();
    let file = Temp::new("reference");
    let list: Vec<_> = plan
        .tensors
        .iter()
        .map(|t| (t.name.clone(), if t.kind == TensorKind::Vector { Format::F32 } else { Format::Q8 }, t.rows, t.cols))
        .collect();
    let mut w = Writer::create(&file.0, want["config"].clone(), &list).unwrap();
    for (name, format, rows, cols) in &list {
        w.write(&quantize(&src.read_f32(name).unwrap(), *rows, *cols, *format).unwrap()).unwrap();
    }
    w.finish().unwrap();
    let store = Store::open(&file.0).unwrap();
    let ids: Vec<u32> = serde_json::from_value(want["tokens"].clone()).unwrap();
    let logits: Vec<Vec<f32>> = serde_json::from_value(want["logits"].clone()).unwrap();
    let batch: Vec<_> =
        ids.iter().enumerate().map(|(i, &id)| Token { id, seq: 0, pos: i as u32, logits: true }).collect();

    let cpu = difference(&logits, &CpuModel::load(plan.clone(), &store, 1, 64).unwrap().forward(&batch, None).unwrap());
    println!("CPU: {cpu:.1e}");
    assert!(cpu < 1e-4, "CPU differs from the reference by {cpu}");
    for gpu in gpus() {
        for (precision, limit) in [(Precision::Exact, 0.005), (Precision::Fast, 0.1)] {
            let o = Options { seqs: 1, ctx: 64, batch: 64, precision, ..Default::default() };
            let d = difference(
                &logits,
                &GpuModel::load(&gpu, plan.clone(), &store, o).unwrap().forward(&batch, None).unwrap(),
            );
            println!("{} {precision:?}: {d:.1e}", gpu.caps.name);
            assert!(d < limit, "{} {precision:?} differs from the reference by {d}", gpu.caps.name);
        }
    }
}

fn check(name: &str, plan: &Plan, loops: Option<usize>) {
    for format in [Format::Q8, Format::Q4] {
        let file = Temp::new(&format!("{name}-{format:?}-{loops:?}"));
        random_weights(plan, &file.0, format, 5).unwrap();
        let store = Store::open(&file.0).unwrap();
        for gpu in gpus() {
            let r: Report =
                conformance(&gpu, plan, &store, loops).unwrap_or_else(|e| panic!("{} {format:?}: {e}", gpu.caps.name));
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
            let a = blocks::RotaryAttention { heads, kv_heads: 2, head_dim, theta: 1e4, qkv_bias: i % 2 == 1 };
            let h = blocks::rotary_attention(b, h, &format!("{i}.attn"), &a);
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
    check("everything", &everything(None), None);
}

#[test]
fn looped_models_agree() {
    let plan = everything(Some(Loops { min: 1, max: 3, default: 2 }));
    check("looped", &plan, Some(1));
    check("looped", &plan, Some(3));
}

/// Looping twice must equal writing the layers out twice with the same weights.
#[test]
fn looping_equals_unrolling() {
    let layer = |b: &mut PlanBuilder, x| {
        let a = blocks::RotaryAttention { heads: 2, kv_heads: 1, head_dim: 16, theta: 1e4, qkv_bias: false };
        let h = blocks::rotary_attention(b, x, "attn", &a);
        let y = b.add(x, h);
        b.rms_norm(y, "norm", 1e-6)
    };
    let build = |looped: bool| {
        let mut b = PlanBuilder::new(64);
        let x = b.embed("embed", 32);
        let x = if looped {
            b.repeat(Loops { min: 1, max: 4, default: 2 }, x, layer)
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
    let run = |p: &Plan| CpuModel::load(p.clone(), &store, 1, 32).unwrap().forward(&batch, None).unwrap();
    assert!(difference(&run(&a), &run(&b)) < 1e-6);
}

#[test]
fn mistakes_are_reported() {
    let mut b = PlanBuilder::new(64);
    let x = b.embed("embed", 32);
    let bad = Attention { heads: 3, kv_heads: 1, head_dim: 16, scale: 1.0 };
    b.attention(x, x, x, bad);
    assert!(b.finish(x).unwrap_err().to_string().contains("attention"));

    let plan = everything(Some(Loops { min: 1, max: 3, default: 2 }));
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
}
