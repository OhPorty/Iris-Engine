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

    /// The name a tensor has in GGUF files of this architecture. Only needed to convert those.
    fn gguf_name(&self, name: &str) -> Option<String> {
        let _ = name;
        None
    }

    /// Computes a tensor of the plan that the model's files don't contain in that form, such as one combined from
    /// several. Called when a model is converted, for every tensor missing from the files.
    fn derive(&self, config: &serde_json::Value, name: &str, files: &Files) -> Result<Option<Vec<f32>>> {
        let _ = (config, name, files);
        Ok(None)
    }

    /// The longest context the model was made for, in tokens, if its config says.
    fn max_ctx(&self, config: &serde_json::Value) -> Option<usize> {
        let of = |c: &serde_json::Value| c["max_position_embeddings"].as_u64().map(|n| n as usize);
        of(config).or_else(|| of(&config["text_config"]))
    }
}

/// The files a model is converted from.
pub struct Files<'a> {
    /// Whether they are in the GGUF format, where some values are stored differently.
    pub gguf: bool,
    pub read: &'a dyn Fn(&str) -> Result<Vec<f32>>,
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
    pub adjust: Adjust,
}

/// A change made to a vector's values when a model is converted from its original files. GGUF files already hold the
/// changed values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Adjust {
    Keep,
    /// Add a constant. Some models store norm scales minus one.
    Add(f32),
    /// Replace x by -exp(x).
    NegExp,
}

impl Adjust {
    pub fn apply(self, values: &mut [f32]) {
        match self {
            Adjust::Keep => {}
            Adjust::Add(a) => values.iter_mut().for_each(|v| *v += a),
            Adjust::NegExp => values.iter_mut().for_each(|v| *v = -v.exp()),
        }
    }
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
    /// ln(1 + exp(x))
    Softplus,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Mul,
}

/// Attention over everything the sequence has seen so far. The backend appends `k` and `v` to the
/// sequence's cache first.
#[derive(Clone, Copy, Debug, Default)]
pub struct Attention {
    pub heads: usize,
    /// Fewer than `heads` means keys and values are shared between groups of heads.
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Multiplies the query-key products; normally `1 / sqrt(head_dim)`.
    pub scale: f32,
    /// Sliding window: how many of the latest tokens can be attended to, including the current one.
    pub window: Option<usize>,
}

/// Restricts attention to the most relevant parts of a long sequence. Tokens are grouped into blocks, each with
/// one averaged key. A token attends to the blocks that match its index queries best, and to everything after
/// the last complete block.
#[derive(Clone, Copy, Debug)]
pub struct BlockIndex {
    /// Queries, ready to use, and keys as projected; one key head of `dim` values.
    pub q: Value,
    pub k: Value,
    /// Scales the averaged keys after they are normalized with `eps`.
    pub scale: Tensor,
    pub eps: f32,
    pub heads: usize,
    pub dim: usize,
    /// Tokens per block.
    pub block: usize,
    /// Most blocks a token attends to.
    pub top: usize,
    /// Rotary embedding of the averaged keys, at the position of their first token.
    pub rotary_dims: usize,
    pub theta: f32,
    pub state: usize,
}

/// Linear attention with the gated delta rule: each head keeps one key_dim x value_dim matrix.
#[derive(Clone, Copy, Debug)]
pub struct DeltaNet {
    /// Fewer than `value_heads` means queries and keys are shared between neighbouring heads.
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    /// Updates per token, normally 1. Each has its own keys, values and `beta`, all of one update before the next.
    /// The state decays once, before the first, and is read once, after the last.
    pub updates: usize,
}

/// Which row of a table of vectors to use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    /// There is only one.
    Only,
    /// One row for each number of loops a request may ask for, fewest first.
    Loops(Loops),
    /// One row for each pass of each number of loops: 1 of 1, 1 of 2, 2 of 2, 1 of 3...
    Pass(Loops),
}

impl Pick {
    pub fn rows(&self) -> usize {
        match self {
            Pick::Only => 1,
            Pick::Loops(l) => l.max - l.min + 1,
            Pick::Pass(l) => (l.min..=l.max).sum(),
        }
    }

    /// `requested` is the request's setting; `pass` counts from 0.
    pub fn row(&self, requested: Option<usize>, pass: usize) -> Result<usize> {
        Ok(match self {
            Pick::Only => 0,
            Pick::Loops(l) => l.resolve(requested)? - l.min,
            Pick::Pass(l) => (l.min..l.resolve(requested)?).sum::<usize>() + pass,
        })
    }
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
    /// Repeats `x` once per gate, multiplied by that gate. Without gates, just repeats it.
    Spread {
        gates: Option<Value>,
        x: Value,
        out: Value,
    },
    /// Splits `x` into one part per gate and multiplies each by its gate.
    Gate {
        gates: Value,
        x: Value,
        out: Value,
    },
    /// The value `x` had for the token before, or zeros for the first.
    Previous {
        x: Value,
        out: Value,
        state: usize,
    },
    /// Splits `x` into parts as wide as the result and adds them up.
    Merge {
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
    /// Takes `len` values starting at `start` from every `group` values.
    Slice {
        x: Value,
        group: usize,
        start: usize,
        len: usize,
        out: Value,
    },
    /// For each token in order: the state is multiplied by exp(`decay`), moved towards `v` for key `k` by a
    /// fraction `beta`, and read with `q`. `beta` and `decay` have one value per value head.
    DeltaNet {
        q: Value,
        k: Value,
        v: Value,
        beta: Value,
        decay: Value,
        out: Value,
        state: usize,
        spec: DeltaNet,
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
        scale: Option<Tensor>,
        group: usize,
        eps: f32,
        out: Value,
    },
    /// Rotary position embedding of the first `dims` values of each head, pairing each with the one
    /// `dims / 2` further on. Only the first `pairs` of them are rotated.
    Rope {
        x: Value,
        head_dim: usize,
        dims: usize,
        pairs: usize,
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
        index: Option<BlockIndex>,
        /// Never attend to the first position: guessing heads have nothing to go on there.
        skip_first: bool,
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
        pick: Pick,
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
            | Op::Gate { out, .. }
            | Op::Merge { out, .. }
            | Op::Previous { out, .. }
            | Op::Conv { out, .. }
            | Op::Slice { out, .. }
            | Op::DeltaNet { out, .. }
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

    pub fn tensors(&self) -> Vec<Tensor> {
        match *self {
            Op::Embed { table, .. } => vec![table],
            Op::Linear { w, .. } => vec![w],
            Op::RmsNorm { scale, .. } => scale.into_iter().collect(),
            Op::VectorOp { t, .. } => vec![t],
            Op::Conv { kernel, .. } => vec![kernel],
            Op::Moe { gate, up, down, .. } => vec![gate, up, down],
            Op::Attention { index: Some(i), .. } => vec![i.scale],
            _ => vec![],
        }
    }

    pub fn inputs(&self) -> Vec<Value> {
        match *self {
            Op::Embed { .. } | Op::Lookup { .. } => vec![],
            Op::GroupDot { a, b, .. } => vec![a, b],
            Op::Spread { gates, x, .. } => gates.into_iter().chain([x]).collect(),
            Op::Merge { x, .. } | Op::Previous { x, .. } => vec![x],
            Op::Gate { gates, x, .. } => vec![gates, x],
            Op::DeltaNet { q, k, v, beta, decay, .. } => vec![q, k, v, beta, decay],
            Op::Conv { x, .. }
            | Op::Slice { x, .. }
            | Op::Linear { x, .. }
            | Op::RmsNorm { x, .. }
            | Op::Rope { x, .. }
            | Op::Unary { x, .. }
            | Op::VectorOp { x, .. }
            | Op::Scale { x, .. }
            | Op::Outputs { x, .. } => vec![x],
            Op::Moe { x, scores, .. } => vec![x, scores],
            Op::Attention { q, k, v, index, .. } => {
                [q, k, v].into_iter().chain(index.iter().flat_map(|i| [i.q, i.k])).collect()
            }
            Op::Binary { a, b, .. } => vec![a, b],
        }
    }
}

/// How many times a looped section may run. Not looped is `1..=1`. Requests that don't say get the maximum, which is
/// where a looped model is at its best.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Loops {
    pub min: usize,
    pub max: usize,
}

impl Loops {
    pub const ONCE: Loops = Loops { min: 1, max: 1 };

    /// The loop count to use for a request.
    pub fn resolve(&self, requested: Option<usize>) -> Result<usize> {
        // Sections that don't loop ignore the setting.
        if self.max == 1 {
            return Ok(1);
        }
        let n = requested.unwrap_or(self.max);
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

/// What a sequence carries from one step to the next.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateKind {
    /// Keys and values of every token so far.
    Attention { kv_heads: usize, head_dim: usize },
    /// Index keys of every token and of every complete block.
    Index { dim: usize, block: usize },
    /// Recent inputs of a convolution that looks back `reach` tokens.
    Conv { width: usize, reach: usize },
    /// A fixed amount of numbers rewritten at every token.
    Recurrent { size: usize },
    /// A value of the last few tokens, for [`Op::Previous`].
    Previous { width: usize },
}

/// Looped sections keep a separate copy for each pass.
#[derive(Clone, Copy, Debug)]
pub struct StateSpec {
    pub kind: StateKind,
    pub copies: usize,
    /// Only needed for guessing.
    pub head: bool,
}

/// Extra layers trained to guess the token after next, called multi-token prediction (MTP). For each token they get the
/// model's state after the token before. They are used to write faster, and never change what is written.
#[derive(Clone, Debug)]
pub struct Head {
    /// In [`Plan::ops`], after all sections.
    pub ops: Range<usize>,
    pub logits: Value,
    /// What the next guess gets in place of the model's own state.
    pub carry: Value,
    /// Of its [`Op::Previous`].
    pub state: usize,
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
    pub head: Option<Head>,
}

impl Plan {
    /// What has to run of the guessing head after ordinary steps, so that its own state keeps up. For attention, only
    /// keys and values are needed.
    pub fn head_upkeep(&self) -> Vec<usize> {
        let Some(head) = &self.head else { return vec![] };
        let mut wanted = vec![false; self.widths.len()];
        let mut out = vec![];
        for i in head.ops.clone().rev() {
            let op = &self.ops[i];
            let inputs = match op {
                Op::Attention { k, v, .. } if !wanted[op.out().0] => vec![*k, *v],
                Op::Attention { .. } | Op::Previous { .. } | Op::Conv { .. } | Op::DeltaNet { .. } => op.inputs(),
                _ if wanted[op.out().0] => op.inputs(),
                _ => continue,
            };
            inputs.iter().for_each(|v| wanted[v.0] = true);
            out.push(i);
        }
        out.reverse();
        out
    }

    /// Drops the guessing head if any of its tensors is missing, which is common in files made by quantizing tools.
    pub fn with_tensors(self, has: impl Fn(&str) -> bool) -> Plan {
        let missing = |i: usize| self.only_for_head(i) && !has(&self.tensors[i].name);
        if self.head.is_some() && (0..self.tensors.len()).any(missing) { self.without_head() } else { self }
    }

    /// The model itself. What belongs to the head was added last.
    pub fn without_head(mut self) -> Plan {
        let own = (0..self.tensors.len()).filter(|&i| !self.only_for_head(i)).max().map_or(0, |i| i + 1);
        if let Some(head) = self.head.take() {
            self.ops.truncate(head.ops.start);
            self.states.retain(|s| !s.head);
            self.tensors.truncate(own);
        }
        self
    }

    /// Whether only the guessing head uses a tensor.
    pub fn only_for_head(&self, tensor: usize) -> bool {
        let end = self.head.as_ref().map_or(self.ops.len(), |h| h.ops.start);
        !self.ops[..end].iter().any(|op| op.tensors().iter().any(|t| t.0 == tensor))
    }

    /// Whether a sequence can be cut back to an earlier token. With recurrent state it can only be
    /// continued from where it is.
    pub fn rewindable(&self) -> bool {
        !self.states.iter().any(|s| matches!(s.kind, StateKind::Recurrent { .. }))
    }

    /// Linear layers whose input is never rounded: they are tiny, and small errors in what they produce have
    /// large effects. Router scores decide which experts run, index keys which blocks are attended to, linear attention's rates decide how much of its
    /// state survives.
    pub fn exact_outputs(&self) -> Vec<Value> {
        let mut out = vec![];
        for op in self.ops.iter().rev() {
            match *op {
                Op::Moe { scores, .. } => out.push(scores),
                Op::Attention { index: Some(i), .. } => out.extend([i.q, i.k]),
                Op::DeltaNet { q, k, v, beta, decay, .. } => out.extend([q, k, v, beta, decay]),
                // Follow them back through element-wise steps.
                Op::Unary { x, out: y, .. }
                | Op::VectorOp { x, out: y, .. }
                | Op::Scale { x, out: y, .. }
                | Op::Slice { x, out: y, .. }
                | Op::Conv { x, out: y, .. }
                | Op::RmsNorm { x, out: y, .. }
                | Op::Rope { x, out: y, .. }
                    if out.contains(&y) =>
                {
                    out.push(x)
                }
                _ => {}
            }
        }
        out
    }

    /// Whether each sequence's tokens must arrive without gaps.
    pub fn consecutive(&self) -> bool {
        self.states.iter().any(|s| !matches!(s.kind, StateKind::Attention { .. } | StateKind::Index { .. }))
    }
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
    head: Option<Head>,
    /// The guessing head is being built.
    in_head: bool,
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
            head: None,
            in_head: false,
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
        self.tensors.push(TensorSpec { name: name.into(), kind, rows, cols, stack: None, adjust: Adjust::Keep });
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
        self.ops.push(Op::RmsNorm { x, scale: Some(scale), group, eps, out });
        out
    }

    /// Scales every `group` values to length 1: `x / sqrt(sum(x^2) + eps)`.
    pub fn l2_norm(&mut self, x: Value, group: usize, eps: f32) -> Value {
        let w = self.width(x);
        self.check(group > 0 && group % 4 == 0 && w % group == 0, || format!("groups of {group} don't fit width {w}"));
        let out = self.value(w);
        self.ops.push(Op::RmsNorm { x, scale: None, group, eps: eps / group as f32, out });
        self.scale(out, 1.0 / (group as f32).sqrt())
    }

    /// Changes how a vector already used in the plan is converted.
    pub fn adjust(&mut self, name: &str, how: Adjust) {
        match self.tensors.iter_mut().find(|t| t.name == name && t.kind == TensorKind::Vector) {
            Some(t) => t.adjust = how,
            None => self.check(false, || format!("adjust: there is no vector {name}")),
        }
    }

    /// Takes `len` values starting at `start` from every `group` values.
    pub fn slice(&mut self, x: Value, group: usize, start: usize, len: usize) -> Value {
        let w = self.width(x);
        let ok = [group, start, len].iter().all(|v| v % 4 == 0) && len > 0 && start + len <= group && w % group == 0;
        self.check(ok, || format!("slice: {start}+{len} of every {group} doesn't fit width {w}"));
        let out = self.value(if group == 0 { len } else { w / group * len });
        self.ops.push(Op::Slice { x, group, start, len, out });
        out
    }

    pub fn delta_net(&mut self, [q, k, v, beta, decay]: [Value; 5], spec: DeltaNet) -> Value {
        let (kw, vw) = (spec.key_heads * spec.key_dim, spec.value_heads * spec.value_dim);
        let ok = self.width(q) == kw
            && spec.updates > 0
            && self.width(k) == kw * spec.updates
            && self.width(v) == vw * spec.updates
            && self.width(beta) == spec.value_heads * spec.updates
            && self.width(decay) == spec.value_heads
            && spec.key_heads > 0
            && spec.value_heads % spec.key_heads == 0
            && spec.key_dim % 4 == 0;
        self.check(ok, || format!("delta_net: inputs don't fit {spec:?}"));
        let state = self.states.len();
        let size = spec.value_heads * spec.key_dim * spec.value_dim;
        self.state(StateKind::Recurrent { size });
        let out = self.value(vw);
        self.ops.push(Op::DeltaNet { q, k, v, beta, decay, out, state, spec });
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
        self.partial_rope(x, head_dim, head_dim, theta)
    }

    /// Rotates only the first `dims` values of each head.
    pub fn partial_rope(&mut self, x: Value, head_dim: usize, dims: usize, theta: f32) -> Value {
        self.any_rope(x, head_dim, dims, dims / 2, theta)
    }

    /// Rotates only the first `pairs` pairs, but pairs and spaces them as if the whole head were rotated.
    /// Not the same as [`PlanBuilder::partial_rope`]; check which one a model uses.
    pub fn truncated_rope(&mut self, x: Value, head_dim: usize, pairs: usize, theta: f32) -> Value {
        self.any_rope(x, head_dim, head_dim, pairs, theta)
    }

    fn any_rope(&mut self, x: Value, head_dim: usize, dims: usize, pairs: usize, theta: f32) -> Value {
        let w = self.width(x);
        let ok = dims > 0 && dims % 2 == 0 && dims <= head_dim && w % head_dim == 0;
        self.check(ok, || format!("rope: {dims} of head size {head_dim} doesn't fit width {w}"));
        let out = self.value(w);
        self.ops.push(Op::Rope { x, head_dim, dims, pairs, theta, out });
        out
    }

    pub fn attention(&mut self, q: Value, k: Value, v: Value, spec: Attention) -> Value {
        self.any_attention(q, k, v, spec, None)
    }

    /// Attention to selected blocks only. `index.scale` is the vector named `scale`, `index.state` is filled in.
    pub fn sparse_attention(
        &mut self,
        [q, k, v]: [Value; 3],
        spec: Attention,
        scale: &str,
        mut index: BlockIndex,
    ) -> Value {
        let (d, i) = (index.dim, &index);
        let ok = self.width(i.q) == i.heads * d
            && self.width(i.k) == d
            && i.block > 0
            && i.top > 0
            && d % 4 == 0
            && d <= 1024
            && i.rotary_dims % 2 == 0
            && i.rotary_dims > 0
            && i.rotary_dims <= d;
        self.check(ok, || format!("sparse attention: inputs don't fit {index:?}"));
        index.scale = self.tensor(scale, TensorKind::Vector, 1, d);
        index.state = self.states.len();
        self.state(StateKind::Index { dim: d, block: index.block });
        self.any_attention(q, k, v, spec, Some(index))
    }

    fn any_attention(&mut self, q: Value, k: Value, v: Value, spec: Attention, index: Option<BlockIndex>) -> Value {
        let (qw, kw) = (spec.heads * spec.head_dim, spec.kv_heads * spec.head_dim);
        let ok = self.width(q) == qw
            && self.width(k) == kw
            && self.width(v) == kw
            && spec.kv_heads > 0
            && spec.window != Some(0)
            && (spec.window.is_none() || index.is_none())
            && spec.heads.is_multiple_of(spec.kv_heads)
            && spec.head_dim.is_multiple_of(8);
        self.check(ok, || format!("attention: inputs don't fit {spec:?}"));
        let state = self.states.len();
        self.state(StateKind::Attention { kv_heads: spec.kv_heads, head_dim: spec.head_dim });
        let out = self.value(qw);
        self.ops.push(Op::Attention { q, k, v, out, state, spec, index, skip_first: self.in_head });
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
        self.ops.push(Op::Spread { gates: Some(gates), x, out });
        out
    }

    /// Splits `x` into one equal part per gate, such as attention heads, and multiplies each by its gate.
    pub fn gate(&mut self, gates: Value, x: Value) -> Value {
        let (g, w) = (self.width(gates), self.width(x));
        self.check(w % (g * 4) == 0, || format!("gate: {g} gates don't fit width {w}"));
        let out = self.value(w);
        self.ops.push(Op::Gate { gates, x, out });
        out
    }

    /// `x` several times over, for models with parallel residual streams.
    pub fn repeat_values(&mut self, x: Value, times: usize) -> Value {
        let w = self.width(x);
        self.check(w % 4 == 0 && times > 0, || format!("can't repeat width {w} {times} times"));
        let out = self.value(w * times);
        self.ops.push(Op::Spread { gates: None, x, out });
        out
    }

    /// Splits `x` into equal parts and adds them up.
    pub fn merge(&mut self, x: Value, parts: usize) -> Value {
        let w = self.width(x);
        let ok = parts > 0 && w % (parts * 4) == 0;
        self.check(ok, || format!("merge: width {w} doesn't split into {parts}"));
        let out = self.value(if ok { w / parts } else { w });
        self.ops.push(Op::Merge { x, out });
        out
    }

    /// Causal depthwise convolution over the last `kernel` tokens, taken `dilation` apart.
    pub fn conv(&mut self, x: Value, name: &str, kernel: usize, dilation: usize) -> Value {
        let w = self.width(x);
        self.check(w.is_multiple_of(4) && kernel > 1 && dilation > 0, || format!("{name}: bad convolution"));
        let state = self.states.len();
        let kind = StateKind::Conv { width: w, reach: (kernel - 1) * dilation };
        self.state(kind);
        let kernel = self.tensor(name, TensorKind::Vector, w, kernel);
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
        self.vector_op(Binary::Add, x, name, Pick::Only)
    }

    pub fn mul_vector(&mut self, x: Value, name: &str) -> Value {
        self.vector_op(Binary::Mul, x, name, Pick::Only)
    }

    /// Like `add_vector`, with a vector that depends on the loop. The tensor holds one row for each choice.
    pub fn add_picked(&mut self, x: Value, name: &str, pick: Pick) -> Value {
        self.vector_op(Binary::Add, x, name, pick)
    }

    /// Like `mul_vector`, with a vector that depends on the loop.
    pub fn mul_picked(&mut self, x: Value, name: &str, pick: Pick) -> Value {
        self.vector_op(Binary::Mul, x, name, pick)
    }

    fn vector_op(&mut self, f: Binary, x: Value, name: &str, pick: Pick) -> Value {
        let w = self.width(x);
        // Rows are bound one at a time, and GPUs want them to start at multiples of 256 bytes.
        self.check(pick == Pick::Only || w % 64 == 0, || format!("{name}: width {w} is not a multiple of 64"));
        let t = self.tensor(name, TensorKind::Vector, pick.rows(), w);
        let out = self.value(w);
        self.ops.push(Op::VectorOp { f, x, t, pick, out });
        out
    }

    pub fn scale(&mut self, x: Value, by: f32) -> Value {
        let out = self.value(self.width(x));
        self.ops.push(Op::Scale { x, by, out });
        out
    }

    fn state(&mut self, kind: StateKind) {
        self.states.push(StateSpec { kind, copies: self.copies, head: self.in_head });
    }

    fn close_section(&mut self, loops: Loops) {
        if self.ops.len() > self.start {
            self.sections.push(Section { ops: self.start..self.ops.len(), loops });
            self.start = self.ops.len();
        }
    }

    /// Runs `body` several times with the same weights, feeding its result back in as its input.
    pub fn repeat(&mut self, loops: Loops, x: Value, body: impl FnOnce(&mut Self, Value) -> Value) -> Value {
        let valid = loops.min >= 1 && loops.min <= loops.max;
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

    /// Finishes a model that has a guessing head. `hidden` is the state of the model the head starts from. `head` gets
    /// that state from after the token before, and embeds the current token itself. It returns its own state, for a
    /// further guess, and its logits, for which it calls `outputs` too.
    pub fn finish_with_head(
        mut self,
        logits: Value,
        hidden: Value,
        head: impl FnOnce(&mut Self, Value) -> (Value, Value),
    ) -> Result<Plan> {
        self.close_section(Loops::ONCE);
        self.check(self.outputs, || "outputs was never called".into());
        (self.outputs, self.in_head) = (false, true);
        let state = self.states.len();
        let width = self.width(hidden);
        self.state(StateKind::Previous { width });
        let previous = self.value(width);
        self.ops.push(Op::Previous { x: hidden, out: previous, state });
        let (carry, guess) = head(&mut self, previous);
        let (w, wc, vocab) = (self.width(guess), self.width(carry), self.vocab);
        self.check(w == vocab && wc == width, || {
            format!("the head returns widths {wc} and {w}, not {width} and {vocab}")
        });
        // Kept to the end, where it is stored for the next guess.
        let carry = self.unary(Unary::Copy, carry);
        self.head = Some(Head { ops: self.start..self.ops.len(), logits: guess, carry, state });
        self.start = self.ops.len();
        self.finish(logits)
    }

    pub fn finish(mut self, logits: Value) -> Result<Plan> {
        self.close_section(Loops::ONCE);
        let (outputs, w, vocab) = (self.outputs, self.width(logits), self.vocab);
        self.check(outputs, || "outputs was never called".into());
        self.check(w == vocab, || format!("logits have width {w}, vocabulary is {vocab}"));
        if let Some(e) = self.error {
            bail!("invalid plan: {e}");
        }
        for ops in self.sections.iter().map(|s| s.ops.clone()).chain(self.head.iter().map(|h| h.ops.clone())) {
            side_by_side(&mut self.ops[ops]);
        }
        let kept: Vec<_> = [logits].into_iter().chain(self.head.iter().flat_map(|h| [h.logits, h.carry])).collect();
        let (slots, slot_widths) = assign_slots(&self.ops, &self.sections, &self.widths, &kept);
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
            head: self.head,
        })
    }
}

/// Orders operations by how many others they have to wait for, so that independent ones come together. GPUs can run
/// those at the same time instead of waiting after each.
fn side_by_side(ops: &mut [Op]) {
    // Tokens are dropped at `Outputs`, so nothing may move across it.
    let mut parts = ops.split_inclusive_mut(|op| matches!(op, Op::Outputs { .. }));
    parts.by_ref().for_each(|part| {
        let mut depth = vec![0usize; part.len()];
        for i in 0..part.len() {
            let (inputs, out) = (part[i].inputs(), part[i].out());
            // Values are written once, except the one a loop hands from pass to pass.
            let before = (0..i).filter(|&j| {
                let made = part[j].out();
                inputs.contains(&made) || made == out || part[j].inputs().contains(&out)
            });
            depth[i] = before.map(|j| depth[j] + 1).max().unwrap_or(0);
        }
        // Layers with the same input stay together, because they share its conversion.
        let mut order: Vec<usize> = (0..part.len()).collect();
        order.sort_by_key(|&i| (depth[i], part[i].inputs().first().map(|v| v.0), i));
        let sorted: Vec<Op> = order.iter().map(|&i| part[i].clone()).collect();
        part.clone_from_slice(&sorted);
    });
}

/// Lets values that are never needed at the same time share a buffer.
fn assign_slots(ops: &[Op], sections: &[Section], widths: &[usize], kept: &[Value]) -> (Vec<usize>, Vec<usize>) {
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
    kept.iter().for_each(|v| last[v.0] = ops.len());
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
