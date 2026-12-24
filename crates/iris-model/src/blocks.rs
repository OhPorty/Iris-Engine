//! Common blocks built from the basic operations. Adapters can use these or write their own.
use crate::{Attention, PlanBuilder, Unary, Value};

/// Multi-head attention with rotary positions and shared key/value heads.
#[derive(Clone, Copy, Debug)]
pub struct RotaryAttention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub theta: f32,
    pub qkv_bias: bool,
}

/// Uses tensors `{prefix}.q_proj`, `.k_proj`, `.v_proj` and `.o_proj`.
pub fn rotary_attention(b: &mut PlanBuilder, x: Value, prefix: &str, a: &RotaryAttention) -> Value {
    let width = b.width(x);
    let project = |b: &mut PlanBuilder, name: &str, heads: usize| {
        let y = b.linear(x, &format!("{prefix}.{name}.weight"), heads * a.head_dim);
        if a.qkv_bias { b.add_vector(y, &format!("{prefix}.{name}.bias")) } else { y }
    };
    let q = project(b, "q_proj", a.heads);
    let k = project(b, "k_proj", a.kv_heads);
    let v = project(b, "v_proj", a.kv_heads);
    let q = b.rope(q, a.head_dim, a.theta);
    let k = b.rope(k, a.head_dim, a.theta);
    let spec = Attention {
        heads: a.heads,
        kv_heads: a.kv_heads,
        head_dim: a.head_dim,
        scale: 1.0 / (a.head_dim as f32).sqrt(),
    };
    let y = b.attention(q, k, v, spec);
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
