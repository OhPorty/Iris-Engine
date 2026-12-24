//! Describes a model as a plan: a flat list of simple operations that every backend can run.
//!
//! An [`Adapter`] reads a model's config and builds its plan with [`PlanBuilder`]. The engine
//! itself never knows which model it is running.
pub mod blocks;

use anyhow::{Result, bail, ensure};
use std::{ops::Range, sync::Arc};

/// Teaches Iris one model architecture.
pub trait Adapter: Send + Sync {
    /// Builds the plan from the model's parsed `config.json`. Tensor names must be the names used
    /// in the model's safetensors files.
    fn plan(&self, config: &serde_json::Value) -> Result<Plan>;
}

/// A tensor computed at run time, with one row per token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value(pub usize);
/// Index into [`Plan::tensors`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor(pub usize);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorKind {
    /// Quantized matrix, stored as rows x cols.
    Matrix,
    /// 32-bit floats: a vector, or a few numbers per channel (rows x cols).
    Vector,
    /// Lookup table that stays on disk.
    Table,
}

#[derive(Clone, Debug)]
pub struct TensorSpec {
    pub name: String,
    pub kind: TensorKind,
    pub rows: usize,
    pub cols: usize,
    /// For experts: how many equal matrices are stacked in here, and the rows of each. Each one is
    /// padded to a multiple of 64 rows. The name contains `{}` where the expert's number goes, unless
    /// the model stores them as one three-dimensional tensor.
    pub stack: Option<(usize, usize)>,
}

impl TensorSpec {
    /// Rows from the start of one stacked matrix to the next.
    pub fn stack_step(&self) -> usize {
        self.stack.map_or(self.rows, |(n, _)| self.rows / n)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unary {
    Copy,
    Silu,
    /// Exact (erf) GELU.
    Gelu,
    /// Tanh approximation of GELU.
    GeluTanh,
    Relu,
    Sigmoid,
    Tanh,
    /// Square root of the size, keeping the sign. Sizes below 1e-6 count as 1e-6; zero stays zero.
    SignedSqrt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Mul,
}

/// Attention over everything the sequence has seen so far. The backend appends `k` and `v` to the
/// sequence's cache first.
#[derive(Clone, Copy, Debug)]
pub struct Attention {
    pub heads: usize,
    /// Fewer than `heads` means keys and values are shared between groups of heads.
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Multiplies the query-key products; normally `1 / sqrt(head_dim)`.
    pub scale: f32,
}

/// How router scores become the weights of the chosen experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    /// Softmax over all experts.
    Softmax,
    Sigmoid,
}

/// A mixture of experts: gated feed-forward layers of which each token uses only the best few.
#[derive(Clone, Copy, Debug)]
pub struct Moe {
    pub experts: usize,
    /// Experts per token.
    pub top_k: usize,
    /// Width inside each expert.
    pub hidden: usize,
    pub f: Unary,
    pub score: Score,
    /// Rescale the chosen experts' weights to add up to 1.
    pub normalize: bool,
}

/// Chooses which rows of a lookup table a token needs. It depends only on token ids, which is what lets
/// the rows be fetched ahead of time.
pub trait RowPicker: Send + Sync + std::fmt::Debug {
    /// `recent` holds the last [`Lookup::context`] tokens, or fewer near the start, ending with the
    /// current one. Pushes [`Lookup::per_token`] row numbers.
    fn pick(&self, recent: &[u32], rows: &mut Vec<u64>);
}

#[derive(Clone, Debug)]
pub struct Lookup {
    pub table: Tensor,
    pub per_token: usize,
    /// How many recent tokens the choice depends on, including the current one.
    pub context: usize,
    pub picker: Arc<dyn RowPicker>,
}

impl Lookup {
    /// Rows for the token at `pos`, given its sequence so far.
    pub fn rows(&self, history: &[u32], pos: usize, out: &mut Vec<u64>) {
        self.picker.pick(&history[(pos + 1).saturating_sub(self.context)..=pos], out);
    }
}

#[derive(Clone, Debug)]
pub enum Op {
    /// The token's rows of a lookup table, joined end to end. Indexes [`Plan::lookups`].
    Lookup {
        lookup: usize,
        out: Value,
    },
    /// Splits both inputs into equal groups; gives one dot product per group.
    GroupDot {
        a: Value,
        b: Value,
        out: Value,
    },
    /// Repeats `x` once per gate, multiplied by that gate.
    Spread {
        gates: Value,
        x: Value,
        out: Value,
    },
    /// Each channel mixes its own current and earlier values, `dilation` tokens apart. The kernel has a
    /// row per channel, oldest token first.
    Conv {
        x: Value,
        kernel: Tensor,
        dilation: usize,
        state: usize,
        out: Value,
    },
    /// `scores` holds one router score per expert.
    Moe {
        x: Value,
        scores: Value,
        gate: Tensor,
        up: Tensor,
        down: Tensor,
        spec: Moe,
        out: Value,
    },
    Embed {
        table: Tensor,
        out: Value,
    },
    Linear {
        x: Value,
        w: Tensor,
        out: Value,
    },
    /// Normalizes each `group` of values on its own. `scale` covers the whole width or one group.
    RmsNorm {
        x: Value,
        scale: Tensor,
        group: usize,
        eps: f32,
        out: Value,
    },
    /// Rotary position embedding, pairing each value with the one half a head away.
    Rope {
        x: Value,
        head_dim: usize,
        theta: f32,
        out: Value,
    },
    Attention {
        q: Value,
        k: Value,
        v: Value,
        out: Value,
        state: usize,
        spec: Attention,
    },
    Unary {
        f: Unary,
        x: Value,
        out: Value,
    },
    Binary {
        f: Binary,
        a: Value,
        b: Value,
        out: Value,
    },
    /// Adds or multiplies the same vector into every token.
    VectorOp {
        f: Binary,
        x: Value,
        t: Tensor,
        out: Value,
    },
    Scale {
        x: Value,
        by: f32,
        out: Value,
    },
    /// Keeps only the tokens whose logits were requested.
    Outputs {
        x: Value,
        out: Value,
    },
}

impl Op {
    pub fn out(&self) -> Value {
        match *self {
            Op::Embed { out, .. }
            | Op::Lookup { out, .. }
            | Op::GroupDot { out, .. }
            | Op::Spread { out, .. }
            | Op::Conv { out, .. }
            | Op::Moe { out, .. }
            | Op::Linear { out, .. }
            | Op::RmsNorm { out, .. }
            | Op::Rope { out, .. }
            | Op::Attention { out, .. }
            | Op::Unary { out, .. }
            | Op::Binary { out, .. }
            | Op::VectorOp { out, .. }
            | Op::Scale { out, .. }
            | Op::Outputs { out, .. } => out,
        }
    }

    pub fn inputs(&self) -> Vec<Value> {
        match *self {
            Op::Embed { .. } | Op::Lookup { .. } => vec![],
            Op::GroupDot { a, b, .. } => vec![a, b],
            Op::Spread { gates, x, .. } => vec![gates, x],
            Op::Conv { x, .. }
            | Op::Linear { x, .. }
            | Op::RmsNorm { x, .. }
            | Op::Rope { x, .. }
            | Op::Unary { x, .. }
            | Op::VectorOp { x, .. }
            | Op::Scale { x, .. }
            | Op::Outputs { x, .. } => vec![x],
            Op::Moe { x, scores, .. } => vec![x, scores],
            Op::Attention { q, k, v, .. } => vec![q, k, v],
            Op::Binary { a, b, .. } => vec![a, b],
        }
    }
}

/// How many times a looped section may run. Not looped is `1..=1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loops {
    pub min: usize,
    pub max: usize,
    pub default: usize,
}

impl Loops {
    pub const ONCE: Loops = Loops { min: 1, max: 1, default: 1 };

    /// The loop count to use for a request.
    pub fn resolve(&self, requested: Option<usize>) -> Result<usize> {
        // Sections that don't loop ignore the setting.
        if self.max == 1 {
            return Ok(1);
        }
        let n = requested.unwrap_or(self.default);
        ensure!((self.min..=self.max).contains(&n), "loop count {n} is outside {}..={}", self.min, self.max);
        Ok(n)
    }
}

/// A run of operations, repeated `loops` times.
#[derive(Clone, Debug)]
pub struct Section {
    pub ops: Range<usize>,
    pub loops: Loops,
}

/// One attention cache. Looped sections keep a separate copy for each pass.
#[derive(Clone, Copy, Debug)]
pub struct StateSpec {
    pub kv_heads: usize,
    pub head_dim: usize,
    pub copies: usize,
    /// Attention keeps keys and values; convolutions keep one set of values.
    pub pair: bool,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub vocab: usize,
    pub tensors: Vec<TensorSpec>,
    pub ops: Vec<Op>,
    pub sections: Vec<Section>,
    pub states: Vec<StateSpec>,
    pub lookups: Vec<Lookup>,
    /// Width of each value.
    pub widths: Vec<usize>,
    /// Which shared buffer each value lives in.
    pub slots: Vec<usize>,
    /// Width of each shared buffer.
    pub slot_widths: Vec<usize>,
    pub logits: Value,
}

pub struct PlanBuilder {
    vocab: usize,
    tensors: Vec<TensorSpec>,
    ops: Vec<Op>,
    sections: Vec<Section>,
    states: Vec<StateSpec>,
    lookups: Vec<Lookup>,
    widths: Vec<usize>,
    start: usize,
    copies: usize,
    outputs: bool,
    error: Option<String>,
}

impl PlanBuilder {
    pub fn new(vocab: usize) -> Self {
        PlanBuilder {
            vocab,
            tensors: vec![],
            ops: vec![],
            sections: vec![],
            states: vec![],
            lookups: vec![],
            widths: vec![],
            start: 0,
            copies: 1,
            outputs: false,
            error: None,
        }
    }

    /// Records the first mistake; `finish` reports it. Keeps adapter code free of `?` on every line.
    fn check(&mut self, ok: bool, message: impl FnOnce() -> String) {
        if !ok && self.error.is_none() {
            self.error = Some(message());
        }
    }

    fn value(&mut self, width: usize) -> Value {
        self.widths.push(width);
        Value(self.widths.len() - 1)
    }

    pub fn width(&self, v: Value) -> usize {
        self.widths[v.0]
    }

    /// Declares a tensor. Using the same name twice shares the weights (for example tied embeddings).
    fn tensor(&mut self, name: &str, kind: TensorKind, rows: usize, cols: usize) -> Tensor {
        if let Some(i) = self.tensors.iter().position(|t| t.name == name) {
            let t = &self.tensors[i];
            let same = (t.kind, t.rows, t.cols) == (kind, rows, cols);
            self.check(same, || format!("tensor {name} is used with two different shapes"));
            return Tensor(i);
        }
        self.tensors.push(TensorSpec { name: name.into(), kind, rows, cols, stack: None });
        Tensor(self.tensors.len() - 1)
    }

    pub fn embed(&mut self, name: &str, width: usize) -> Value {
        self.check(width.is_multiple_of(32), || format!("{name}: width {width} is not a multiple of 32"));
        let table = self.tensor(name, TensorKind::Matrix, self.vocab, width);
        let out = self.value(width);
        self.ops.push(Op::Embed { table, out });
        out
    }

    pub fn linear(&mut self, x: Value, name: &str, out_width: usize) -> Value {
        let cols = self.width(x);
        self.check(cols.is_multiple_of(32), || format!("{name}: input width {cols} is not a multiple of 32"));
        let w = self.tensor(name, TensorKind::Matrix, out_width, cols);
        let out = self.value(out_width);
        self.ops.push(Op::Linear { x, w, out });
        out
    }

    pub fn rms_norm(&mut self, x: Value, name: &str, eps: f32) -> Value {
        self.grouped_rms_norm(x, name, self.width(x), false, eps)
    }

    /// Normalizes every `group` values separately, such as each attention head. With `shared`, one
    /// group's worth of scales is used for all of them.
    pub fn grouped_rms_norm(&mut self, x: Value, name: &str, group: usize, shared: bool, eps: f32) -> Value {
        let w = self.width(x);
        let ok = group > 0 && group.is_multiple_of(4) && w.is_multiple_of(group);
        self.check(ok, || format!("{name}: groups of {group} don't fit width {w}"));
        let scale = self.tensor(name, TensorKind::Vector, 1, if shared { group } else { w });
        let out = self.value(w);
        self.ops.push(Op::RmsNorm { x, scale, group, eps, out });
        out
    }

    /// Runs each token through its best experts. `names` are the gate, up and down projections, with
    /// `{}` in place of the expert's number.
    pub fn moe(&mut self, x: Value, scores: Value, names: [&str; 3], spec: Moe) -> Value {
        let (w, h, s) = (self.width(x), spec.hidden, self.width(scores));
        let ok = spec.top_k > 0 && spec.top_k <= spec.experts.min(64) && s == spec.experts && spec.experts <= 4096;
        self.check(ok, || format!("moe: {s} router scores don't fit {spec:?}"));
        self.check(w % 32 == 0 && h % 32 == 0, || format!("moe: widths {w} and {h} must be multiples of 32"));
        let mut stacked = |name: &str, rows: usize, cols: usize| {
            let t = self.tensor(name, TensorKind::Matrix, spec.experts * rows.next_multiple_of(64), cols);
            self.tensors[t.0].stack = Some((spec.experts, rows));
            t
        };
        let (gate, up, down) = (stacked(names[0], h, w), stacked(names[1], h, w), stacked(names[2], w, h));
        let out = self.value(w);
        self.ops.push(Op::Moe { x, scores, gate, up, down, spec, out });
        out
    }

    pub fn rope(&mut self, x: Value, head_dim: usize, theta: f32) -> Value {
        let w = self.width(x);
        self.check(head_dim.is_multiple_of(2) && w.is_multiple_of(head_dim), || {
            format!("rope: bad head size {head_dim} for width {w}")
        });
        let out = self.value(w);
        self.ops.push(Op::Rope { x, head_dim, theta, out });
        out
    }

    pub fn attention(&mut self, q: Value, k: Value, v: Value, spec: Attention) -> Value {
        let (qw, kw) = (spec.heads * spec.head_dim, spec.kv_heads * spec.head_dim);
        let ok = self.width(q) == qw
            && self.width(k) == kw
            && self.width(v) == kw
            && spec.kv_heads > 0
            && spec.heads.is_multiple_of(spec.kv_heads)
            && spec.head_dim.is_multiple_of(8);
        self.check(ok, || format!("attention: inputs don't fit {spec:?}"));
        let state = self.states.len();
        self.states.push(StateSpec {
            kv_heads: spec.kv_heads,
            head_dim: spec.head_dim,
            copies: self.copies,
            pair: true,
        });
        let out = self.value(qw);
        self.ops.push(Op::Attention { q, k, v, out, state, spec });
        out
    }

    /// Reads `per_token` rows of an on-disk table for every token. `name` may contain `{}` if the model
    /// stores the table in numbered parts.
    pub fn lookup(
        &mut self,
        name: &str,
        rows: usize,
        cols: usize,
        per_token: usize,
        context: usize,
        picker: Arc<dyn RowPicker>,
    ) -> Value {
        let ok = cols.is_multiple_of(32) && cols > 0 && per_token > 0 && context > 0;
        self.check(ok, || format!("{name}: rows of {cols} values must be a multiple of 32"));
        let table = self.tensor(name, TensorKind::Table, rows, cols);
        self.lookups.push(Lookup { table, per_token, context, picker });
        let out = self.value(per_token * cols);
        self.ops.push(Op::Lookup { lookup: self.lookups.len() - 1, out });
        out
    }

    pub fn group_dot(&mut self, a: Value, b: Value, groups: usize) -> Value {
        let (wa, wb) = (self.width(a), self.width(b));
        let ok = wa == wb && groups > 0 && wa % (groups * 4) == 0;
        self.check(ok, || format!("group_dot: {groups} groups don't fit widths {wa} and {wb}"));
        let out = self.value(groups);
        self.ops.push(Op::GroupDot { a, b, out });
        out
    }

    pub fn spread(&mut self, gates: Value, x: Value) -> Value {
        let w = self.width(x);
        self.check(w.is_multiple_of(4), || format!("spread: width {w} is not a multiple of 4"));
        let out = self.value(self.width(gates) * w);
        self.ops.push(Op::Spread { gates, x, out });
        out
    }

    /// Causal depthwise convolution over the last `kernel` tokens, taken `dilation` apart.
    pub fn conv(&mut self, x: Value, name: &str, kernel: usize, dilation: usize) -> Value {
        let w = self.width(x);
        self.check(w.is_multiple_of(4) && kernel > 0 && dilation > 0, || format!("{name}: bad convolution"));
        let kernel = self.tensor(name, TensorKind::Vector, w, kernel);
        let state = self.states.len();
        self.states.push(StateSpec { kv_heads: 1, head_dim: w, copies: self.copies, pair: false });
        let out = self.value(w);
        self.ops.push(Op::Conv { x, kernel, dilation, state, out });
        out
    }

    pub fn unary(&mut self, f: Unary, x: Value) -> Value {
        let out = self.value(self.width(x));
        self.ops.push(Op::Unary { f, x, out });
        out
    }

    fn binary(&mut self, f: Binary, a: Value, b: Value) -> Value {
        let (wa, wb) = (self.width(a), self.width(b));
        self.check(wa == wb, || format!("{f:?}: widths {wa} and {wb} differ"));
        let out = self.value(wa);
        self.ops.push(Op::Binary { f, a, b, out });
        out
    }

    pub fn add(&mut self, a: Value, b: Value) -> Value {
        self.binary(Binary::Add, a, b)
    }

    pub fn mul(&mut self, a: Value, b: Value) -> Value {
        self.binary(Binary::Mul, a, b)
    }

    /// Adds a learned vector to every token, such as a linear layer's bias.
    pub fn add_vector(&mut self, x: Value, name: &str) -> Value {
        self.vector_op(Binary::Add, x, name)
    }

    pub fn mul_vector(&mut self, x: Value, name: &str) -> Value {
        self.vector_op(Binary::Mul, x, name)
    }

    fn vector_op(&mut self, f: Binary, x: Value, name: &str) -> Value {
        let t = self.tensor(name, TensorKind::Vector, 1, self.width(x));
        let out = self.value(self.width(x));
        self.ops.push(Op::VectorOp { f, x, t, out });
        out
    }

    pub fn scale(&mut self, x: Value, by: f32) -> Value {
        let out = self.value(self.width(x));
        self.ops.push(Op::Scale { x, by, out });
        out
    }

    fn close_section(&mut self, loops: Loops) {
        if self.ops.len() > self.start {
            self.sections.push(Section { ops: self.start..self.ops.len(), loops });
            self.start = self.ops.len();
        }
    }

    /// Runs `body` several times with the same weights, feeding its result back in as its input.
    pub fn repeat(&mut self, loops: Loops, x: Value, body: impl FnOnce(&mut Self, Value) -> Value) -> Value {
        let valid = loops.min >= 1 && loops.min <= loops.default && loops.default <= loops.max;
        self.check(valid, || format!("invalid loop range {loops:?}"));
        self.check(self.copies == 1, || "repeat cannot be nested".into());
        // `carried` holds the value handed from one pass to the next.
        let carried = self.unary(Unary::Copy, x);
        self.close_section(Loops::ONCE);
        self.copies = loops.max;
        let y = body(self, carried);
        let (wa, wb) = (self.width(x), self.width(y));
        self.check(wa == wb, || format!("repeat: body changes width from {wa} to {wb}"));
        self.ops.push(Op::Unary { f: Unary::Copy, x: y, out: carried });
        self.close_section(loops);
        self.copies = 1;
        carried
    }

    /// Drops tokens that don't need logits. Call once, before the final layers.
    pub fn outputs(&mut self, x: Value) -> Value {
        let ok = !self.outputs && self.copies == 1;
        self.check(ok, || "outputs must be called once, outside repeat".into());
        self.outputs = true;
        let out = self.value(self.width(x));
        self.ops.push(Op::Outputs { x, out });
        out
    }

    pub fn finish(mut self, logits: Value) -> Result<Plan> {
        self.close_section(Loops::ONCE);
        let (outputs, w, vocab) = (self.outputs, self.width(logits), self.vocab);
        self.check(outputs, || "outputs was never called".into());
        self.check(w == vocab, || format!("logits have width {w}, vocabulary is {vocab}"));
        if let Some(e) = self.error {
            bail!("invalid plan: {e}");
        }
        let (slots, slot_widths) = assign_slots(&self.ops, &self.sections, &self.widths, logits);
        Ok(Plan {
            vocab: self.vocab,
            tensors: self.tensors,
            ops: self.ops,
            sections: self.sections,
            states: self.states,
            lookups: self.lookups,
            widths: self.widths,
            slots,
            slot_widths,
            logits,
        })
    }
}

/// Lets values that are never needed at the same time share a buffer.
fn assign_slots(ops: &[Op], sections: &[Section], widths: &[usize], logits: Value) -> (Vec<usize>, Vec<usize>) {
    let mut first = vec![usize::MAX; widths.len()];
    let mut last = vec![0; widths.len()];
    for (i, op) in ops.iter().enumerate() {
        let o = op.out().0;
        first[o] = first[o].min(i);
        last[o] = last[o].max(i);
        for v in op.inputs() {
            last[v.0] = last[v.0].max(i);
        }
    }
    // A value from outside a loop that is used inside must survive every pass.
    for s in sections.iter().filter(|s| s.loops.max > 1) {
        for op in &ops[s.ops.clone()] {
            for v in op.inputs().into_iter().chain([op.out()]) {
                if first[v.0] < s.ops.start {
                    last[v.0] = last[v.0].max(s.ops.end - 1);
                }
            }
        }
    }
    last[logits.0] = ops.len();
    let mut slots = vec![usize::MAX; widths.len()];
    let mut slot_widths: Vec<usize> = vec![];
    let mut free: Vec<usize> = vec![];
    for (i, op) in ops.iter().enumerate() {
        let o = op.out().0;
        if slots[o] == usize::MAX {
            let s = free.pop().unwrap_or_else(|| {
                slot_widths.push(0);
                slot_widths.len() - 1
            });
            slots[o] = s;
            slot_widths[s] = slot_widths[s].max(widths[o]);
        }
        // Released only after the output is placed, so an op never writes over its own input.
        for v in 0..widths.len() {
            if slots[v] != usize::MAX && last[v] == i {
                free.push(slots[v]);
            }
        }
    }
    (slots, slot_widths)
}

/// One token to process.
#[derive(Clone, Copy, Debug)]
pub struct Token {
    pub id: u32,
    /// Which cached sequence it belongs to.
    pub seq: u32,
    pub pos: u32,
    /// Whether to return logits for it.
    pub logits: bool,
}
