//! Common blocks built from the basic operations. Adapters can use these or write their own.
use crate::{Adjust, Attention, BlockIndex, DeltaNet, Moe, PlanBuilder, Tensor, Unary, Value};

/// Multi-head attention with rotary positions and shared key/value heads.
#[derive(Clone, Copy, Debug, Default)]
pub struct RotaryAttention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f32,
    pub qkv_bias: bool,
    /// Normalize queries and keys per head (`.q_norm`, `.k_norm`), with this epsilon.
    pub qk_norm: Option<f32>,
    /// Rotate only this many values of each head.
    pub rotary_dims: Option<usize>,
    /// `q_proj` also produces a gate for each head's result: `[query, gate]` head by head.
    pub gated: bool,
    /// Attend only to the best blocks of a long sequence.
    pub sparse: Option<Sparse>,
    /// Attend only to this many of the latest tokens.
    pub window: Option<usize>,
}

/// Settings of [`BlockIndex`]. Uses tensors `indexer.index_qk_proj`, `indexer.q_layernorm` and
/// `indexer.k_layernorm`.
#[derive(Clone, Copy, Debug)]
pub struct Sparse {
    pub heads: usize,
    pub dim: usize,
    /// Tokens per block, and most tokens taken from complete blocks.
    pub block: usize,
    pub budget: usize,
    pub eps: f32,
}

/// Uses tensors `{prefix}.q_proj`, `.k_proj`, `.v_proj` and `.o_proj`.
pub fn rotary_attention(b: &mut PlanBuilder, x: Value, prefix: &str, a: &RotaryAttention) -> Value {
    let width = b.width(x);
    let project = |b: &mut PlanBuilder, name: &str, heads: usize| {
        let y = b.linear(x, &format!("{prefix}.{name}.weight"), heads * a.head_dim);
        if a.qkv_bias { b.add_vector(y, &format!("{prefix}.{name}.bias")) } else { y }
    };
    let q = project(b, "q_proj", if a.gated { a.heads * 2 } else { a.heads });
    let gate = a.gated.then(|| b.slice(q, 2 * a.head_dim, a.head_dim, a.head_dim));
    let q = if a.gated { b.slice(q, 2 * a.head_dim, 0, a.head_dim) } else { q };
    let k = project(b, "k_proj", a.kv_heads);
    let v = project(b, "v_proj", a.kv_heads);
    let norm = |b: &mut PlanBuilder, x, name: &str| match a.qk_norm {
        Some(eps) => b.grouped_rms_norm(x, &format!("{prefix}.{name}.weight"), a.head_dim, true, eps),
        None => x,
    };
    let q = norm(b, q, "q_norm");
    let k = norm(b, k, "k_norm");
    let dims = a.rotary_dims.unwrap_or(a.head_dim);
    let q = b.partial_rope(q, a.head_dim, dims, a.theta);
    let k = b.partial_rope(k, a.head_dim, dims, a.theta);
    let spec = Attention {
        heads: a.heads,
        kv_heads: a.kv_heads,
        head_dim: a.head_dim,
        scale: 1.0 / (a.head_dim as f32).sqrt(),
        window: a.window,
    };
    let mut y = match a.sparse {
        None => b.attention(q, k, v, spec),
        Some(s) => {
            let name = |n: &str| format!("{prefix}.indexer.{n}.weight");
            let all = (s.heads + 1) * s.dim;
            let qk = b.linear(x, &name("index_qk_proj"), all);
            let iq = b.slice(qk, all, 0, s.heads * s.dim);
            let iq = b.grouped_rms_norm(iq, &name("q_layernorm"), s.dim, true, s.eps);
            let iq = b.partial_rope(iq, s.dim, dims, a.theta);
            let ik = b.slice(qk, all, s.heads * s.dim, s.dim);
            let index = BlockIndex {
                q: iq,
                k: ik,
                scale: Tensor(0),
                eps: s.eps,
                heads: s.heads,
                dim: s.dim,
                block: s.block,
                top: s.budget / s.block.max(1),
                rotary_dims: dims,
                theta: a.theta,
                state: 0,
            };
            b.sparse_attention([q, k, v], spec, &name("k_layernorm"), index)
        }
    };
    if let Some(gate) = gate {
        let gate = b.unary(Unary::Sigmoid, gate);
        y = b.mul(y, gate);
    }
    b.linear(y, &format!("{prefix}.o_proj.weight"), width)
}

/// Gated feed-forward layer: `down(f(gate(x)) * up(x))`.
pub fn gated_ffn(b: &mut PlanBuilder, x: Value, prefix: &str, hidden: usize, f: Unary) -> Value {
    let width = b.width(x);
    let gate = b.linear(x, &format!("{prefix}.gate_proj.weight"), hidden);
    let gate = b.unary(f, gate);
    let up = b.linear(x, &format!("{prefix}.up_proj.weight"), hidden);
    let y = b.mul(gate, up);
    b.linear(y, &format!("{prefix}.down_proj.weight"), width)
}

/// Mixture of experts. Uses `{prefix}.gate` for the router and `{prefix}.experts.{}` for the experts.
pub fn moe(b: &mut PlanBuilder, x: Value, prefix: &str, spec: Moe) -> Value {
    let scores = b.linear(x, &format!("{prefix}.gate.weight"), spec.experts);
    let name = |part: &str| format!("{prefix}.experts.{{}}.{part}_proj.weight");
    b.moe(x, scores, [&name("gate"), &name("up"), &name("down")], spec)
}

/// Gated DeltaNet, the linear attention of several hybrid models. Queries, keys and values first go through
/// a short convolution of `kernel` tokens. Uses tensors `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`,
/// `conv1d`, `dt_bias`, `A_log`, `norm` and `out_proj` under `prefix`.
pub fn gated_delta_net(b: &mut PlanBuilder, x: Value, prefix: &str, spec: DeltaNet, kernel: usize, eps: f32) -> Value {
    let (kw, vw) = (spec.key_heads * spec.key_dim, spec.value_heads * spec.value_dim);
    let (width, all) = (b.width(x), 2 * kw + vw);
    let name = |s: &str| format!("{prefix}.{s}");
    let qkv = b.linear(x, &name("in_proj_qkv.weight"), all);
    let qkv = b.conv(qkv, &name("conv1d.weight"), kernel, 1);
    let qkv = b.unary(Unary::Silu, qkv);
    let (q, k, v) = (b.slice(qkv, all, 0, kw), b.slice(qkv, all, kw, kw), b.slice(qkv, all, 2 * kw, vw));
    let q = b.l2_norm(q, spec.key_dim, 1e-6);
    let q = b.scale(q, 1.0 / (spec.key_dim as f32).sqrt());
    let k = b.l2_norm(k, spec.key_dim, 1e-6);
    let beta = b.linear(x, &name("in_proj_b.weight"), spec.value_heads);
    let beta = b.unary(Unary::Sigmoid, beta);
    let decay = b.linear(x, &name("in_proj_a.weight"), spec.value_heads);
    let decay = b.add_vector(decay, &name("dt_bias"));
    let decay = b.unary(Unary::Softplus, decay);
    let decay = b.mul_vector(decay, &name("A_log"));
    b.adjust(&name("A_log"), Adjust::NegExp);
    let y = b.delta_net([q, k, v, beta, decay], spec);
    let y = b.grouped_rms_norm(y, &name("norm.weight"), spec.value_dim, true, eps);
    let gate = b.linear(x, &name("in_proj_z.weight"), vw);
    let gate = b.unary(Unary::Silu, gate);
    let y = b.mul(y, gate);
    b.linear(y, &name("out_proj.weight"), width)
}
