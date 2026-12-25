//! Loads a model into VRAM and runs batches of tokens through its plan.
use crate::device::{BINDINGS, Buffer, Gpu, Place};
use anyhow::{Context, Result, ensure};
use ash::vk;
use iris_model::{
    Binary, Loops, Moe, Op, Plan, Score, Section, StateKind, StateSpec, Tensor, TensorKind, Token, Unary, Value,
};
use iris_store::{Format, Store, TableReader};
use std::{
    collections::{BTreeMap, HashMap},
    sync::{Arc, atomic::Ordering},
};

/// How layer inputs are represented when several tokens are processed at once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Precision {
    /// `Precise` for models with running state such as linear attention, where errors pile up from token
    /// to token, and `Fast` for the rest.
    #[default]
    Auto,
    /// 8 bits, except where that is known to do harm.
    Fast,
    /// 16 bits, or 32 without matrix hardware, which is much slower.
    Precise,
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Sequences that can be cached at once.
    pub seqs: usize,
    /// Longest sequence, in tokens.
    pub ctx: usize,
    /// Most tokens processed in one step. Larger batches are split.
    pub batch: usize,
    pub precision: Precision,
    /// Always wait for everything between dependent kernels. Slower; for testing that shorter waits are enough.
    pub full_waits: bool,
    /// Make room to try tokens and take them back: see [`GpuModel::check`].
    pub guesses: bool,
    /// Keep attention's keys and values in 8 bits instead of 16, with a scale for every 32.
    pub kv8: bool,
    /// Use cooperative matrices where the GPU has them. Turned off to test the fallback.
    pub matrix_hardware: bool,
    /// Memory for recently used rows of each on-disk lookup table, in bytes.
    pub table_cache: usize,
    /// Most VRAM this model may take, in bytes. By default, what is free. Weights beyond it stay in
    /// system memory.
    pub vram: Option<u64>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            seqs: 1,
            ctx: 4096,
            batch: 256,
            precision: Precision::Auto,
            kv8: true,
            guesses: false,
            full_waits: false,
            matrix_hardware: true,
            table_cache: 64 << 20,
            vram: None,
        }
    }
}

/// Most logit rows returned by one step.
const MAX_OUTPUTS: usize = 64;
const STAGING: u64 = 64 << 20;
/// VRAM left for the driver and for whatever else the machine draws.
const RESERVE: u64 = 300 << 20;
const NONE: u32 = u32::MAX;

macro_rules! spv {
    ($n:expr) => {
        include_bytes!(concat!(env!("OUT_DIR"), "/", $n, ".spv")).as_slice()
    };
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Shader {
    Embed,
    Matvec,
    MatmulInt8,
    MatmulHalf,
    MatmulDot,
    MatmulPlain,
    Map,
    RmsNorm,
    Rope,
    CacheWrite,
    Attention,
    AttentionCoop,
    AttentionJoin,
    Gather,
    Quantize,
    ToHalf,
    MoeInt8,
    MoeHalf,
    MoeDot,
    MoePlain,
    Lookup,
    GroupDot,
    Spread,
    Conv,
    ConvKeep,
    Previous,
    Slice,
    Merge,
    IndexBlock,
    IndexScore,
    IndexSelect,
    DeltaNet,
    SpillInt8,
    SpillHalf,
    SpillDot,
    SpillPlain,
    MoeRoute,
    MoeGroup,
    MoeCache,
    MoeFetch,
    MoeAssign,
    MoeGather,
    MoeScatter,
}

impl Shader {
    fn uses_matrices(self) -> bool {
        use Shader::*;
        matches!(self, MatmulInt8 | MatmulHalf | MoeInt8 | MoeHalf | SpillInt8 | SpillHalf | AttentionCoop)
    }

    /// Bindings this shader writes; it only reads the rest.
    fn writes(self) -> &'static [usize] {
        match self {
            Shader::Embed
            | Shader::Matvec
            | Shader::MatmulInt8
            | Shader::MatmulHalf
            | Shader::MatmulDot
            | Shader::MatmulPlain
            | Shader::Previous
            | Shader::Rope => &[3],
            Shader::Map | Shader::RmsNorm | Shader::Gather => &[2],
            Shader::CacheWrite => &[2, 3],
            Shader::Attention | Shader::AttentionCoop => &[4],
            Shader::AttentionJoin => &[2],
            Shader::Quantize | Shader::MoeRoute => &[1, 2],
            Shader::MoeInt8 | Shader::MoeHalf | Shader::MoeDot | Shader::MoePlain => &[3],
            Shader::SpillInt8 | Shader::SpillHalf | Shader::SpillDot | Shader::SpillPlain => &[3],
            Shader::MoeGroup => &[0, 1],
            Shader::MoeCache => &[0, 1, 2, 3],
            Shader::MoeFetch => &[2],
            Shader::MoeAssign => &[0, 1, 2],
            Shader::MoeGather | Shader::MoeScatter | Shader::GroupDot | Shader::Spread => &[2],
            Shader::Lookup | Shader::Slice | Shader::Merge | Shader::ToHalf => &[1],
            Shader::IndexBlock => &[4],
            Shader::IndexScore => &[3],
            Shader::IndexSelect => &[2],
            Shader::Conv => &[4],
            Shader::ConvKeep => &[2],
            Shader::DeltaNet => &[6, 7],
        }
    }

    fn code(self, q4: bool) -> &'static [u8] {
        match (self, q4) {
            (Shader::Embed, false) => spv!("embed8"),
            (Shader::Embed, true) => spv!("embed4"),
            (Shader::Matvec, false) => spv!("matvec8"),
            (Shader::Matvec, true) => spv!("matvec4"),
            (Shader::MatmulInt8, false) => spv!("matmul_int88"),
            (Shader::MatmulInt8, true) => spv!("matmul_int84"),
            (Shader::MatmulHalf, false) => spv!("matmul_half8"),
            (Shader::MatmulHalf, true) => spv!("matmul_half4"),
            (Shader::ToHalf, _) => spv!("to_half"),
            (Shader::MoeHalf, false) => spv!("matmul_half8x"),
            (Shader::MoeHalf, true) => spv!("matmul_half4x"),
            (Shader::MatmulDot, false) => spv!("matmul_dot8"),
            (Shader::MatmulDot, true) => spv!("matmul_dot4"),
            (Shader::MatmulPlain, false) => spv!("matmul_plain8"),
            (Shader::MatmulPlain, true) => spv!("matmul_plain4"),
            (Shader::Map, _) => spv!("map"),
            (Shader::RmsNorm, _) => spv!("rms_norm"),
            (Shader::Rope, _) => spv!("rope"),
            (Shader::CacheWrite, false) => spv!("cache_write"),
            (Shader::CacheWrite, true) => spv!("cache_write8"),
            (Shader::Attention, false) => spv!("attention"),
            (Shader::Attention, true) => spv!("attentionc"),
            (Shader::AttentionCoop, false) => spv!("attention_coop"),
            (Shader::AttentionCoop, true) => spv!("attention_coopc"),
            (Shader::AttentionJoin, _) => spv!("attention_join"),
            (Shader::Gather, _) => spv!("gather"),
            (Shader::Quantize, _) => spv!("quantize"),
            (Shader::MoeInt8, false) => spv!("matmul_int88x"),
            (Shader::MoeInt8, true) => spv!("matmul_int84x"),
            (Shader::MoeDot, false) => spv!("matmul_dot8x"),
            (Shader::MoeDot, true) => spv!("matmul_dot4x"),
            (Shader::MoePlain, false) => spv!("matmul_plain8x"),
            (Shader::MoePlain, true) => spv!("matmul_plain4x"),
            (Shader::Lookup, _) => spv!("lookup"),
            (Shader::GroupDot, _) => spv!("group_dot"),
            (Shader::Spread, _) => spv!("spread"),
            (Shader::Conv, false) => spv!("conv"),
            (Shader::Conv, true) => spv!("convw"),
            (Shader::ConvKeep, false) => spv!("conv_keep"),
            (Shader::ConvKeep, true) => spv!("conv_keepw"),
            (Shader::Previous, false) => spv!("previous"),
            (Shader::Previous, true) => spv!("previousw"),
            (Shader::Slice, _) => spv!("slice"),
            (Shader::Merge, _) => spv!("merge"),
            (Shader::IndexBlock, _) => spv!("index_block"),
            (Shader::IndexScore, _) => spv!("index_score"),
            (Shader::IndexSelect, _) => spv!("index_select"),
            (Shader::DeltaNet, _) => spv!("delta_net"),
            (Shader::SpillInt8, false) => spv!("matmul_int88y"),
            (Shader::SpillInt8, true) => spv!("matmul_int84y"),
            (Shader::SpillHalf, false) => spv!("matmul_half8y"),
            (Shader::SpillHalf, true) => spv!("matmul_half4y"),
            (Shader::SpillDot, false) => spv!("matmul_dot8y"),
            (Shader::SpillDot, true) => spv!("matmul_dot4y"),
            (Shader::SpillPlain, false) => spv!("matmul_plain8y"),
            (Shader::SpillPlain, true) => spv!("matmul_plain4y"),
            (Shader::MoeRoute, _) => spv!("moe_route"),
            (Shader::MoeCache, _) => spv!("moe_cache"),
            (Shader::MoeFetch, _) => spv!("moe_fetch"),
            (Shader::MoeGroup, _) => spv!("moe_group"),
            (Shader::MoeAssign, _) => spv!("moe_assign"),
            (Shader::MoeGather, _) => spv!("moe_gather"),
            (Shader::MoeScatter, _) => spv!("moe_scatter"),
        }
    }
}

/// Buffer and byte offset to bind.
type Bind = (vk::Buffer, u64);
type PipelineKey = (Shader, bool, Vec<u32>);

struct Weights {
    /// All of the matrix, or for experts in system memory, the VRAM cache.
    buffer: Buffer,
    /// `buffer` is in system memory.
    spilled: bool,
    /// Experts in system memory, and where their scales start.
    experts: Option<(Buffer, u64)>,
    format: Format,
    scales: u64,
}

pub struct GpuModel {
    gpu: Arc<Gpu>,
    plan: Plan,
    opt: Options,
    weights: Vec<Weights>,
    slots: Vec<Buffer>,
    /// Keys and values for each state.
    kv: Vec<(Buffer, Buffer)>,
    ropes: HashMap<(usize, u32), Buffer>,
    quant: (Buffer, Buffer),
    moe: Option<MoeBuffers>,
    /// What is in the VRAM cache of each mixture-of-experts layer, by its gate tensor.
    expert_caches: HashMap<usize, Buffer>,
    /// Spilled matrices are copied here in turn to process several tokens.
    scratch: Vec<Buffer>,
    /// Attention computed in parts.
    parts: Buffer,
    /// Blocks picked by sparse attention and their scores, for the layer being computed.
    chosen: Option<(Buffer, Buffer)>,
    spilled: u64,
    tables: Vec<Table>,
    /// Token ids by sequence, kept if the model has lookup tables.
    history: Vec<Vec<u32>>,
    /// Tokens processed so far in each sequence.
    lengths: Vec<usize>,
    /// The most tokens each sequence has held since it last started from nothing.
    peaks: Vec<usize>,
    /// How far each sequence's latest guesses or tokens being checked went.
    tried: Vec<usize>,
    /// Which copy of each sequence's recurrent state is current.
    current: Vec<usize>,
    /// Tokens expected after the current step; see `expect`.
    upcoming: Vec<Token>,
    /// Tells the GPU that table rows have arrived, and the last value used.
    arrived: (vk::Semaphore, u64),
    tokens: Buffer,
    readback: Buffer,
    pipelines: HashMap<PipelineKey, vk::Pipeline>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Commands from earlier steps, replayed when a batch has the same shape.
    recorded: HashMap<Shape, Recorded>,
    /// Timestamp pool and its size; set while profiling.
    timer: Option<(vk::QueryPool, u32)>,
    profile: BTreeMap<String, (u32, f64)>,
}

/// A lookup table on disk and the buffer its rows are delivered in.
struct Table {
    reader: TableReader,
    rows: Buffer,
}

/// Everything a step's commands depend on. Token ids, sequences and positions are read from a
/// buffer instead, so they can change without recording again.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    tokens: usize,
    runs: usize,
    singles: usize,
    /// Sequences in the batch; only counted for models that process them one by one.
    seqs: usize,
    outputs: usize,
    /// Whether a token processed singly has a long history.
    long: bool,
    /// Run only the guessing head.
    head: bool,
    loops: Option<usize>,
    profiling: bool,
}

struct Recorded {
    /// The first part, then one per lookup table, which must wait for that table's rows.
    cmds: Vec<vk::CommandBuffer>,
    /// Lookup tables in the order those parts need them.
    tables: Vec<usize>,
    descriptors: vk::DescriptorPool,
    /// Shaders in the order they run.
    log: Vec<Shader>,
}

/// Whether tokens are there to stay.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Try {
    No,
    Guess { more: bool, head: bool },
    Check,
}

/// Shapes kept before starting over. Decoding repeats a handful; odd prompt lengths add the rest.
const MAX_RECORDED: usize = 64;

/// Values per row in memory. Kernels write whole 64-row tiles.
fn stride(width: usize) -> usize {
    width.next_multiple_of(64)
}

/// Positions allocated per sequence. Matrix attention reads whole 32-position tiles.
fn cache_len(ctx: usize) -> usize {
    ctx.next_multiple_of(32)
}

/// How many tokens can be cut off a sequence of a model with convolutions. Keeping their whole history would
/// take more memory than attention does.
const REWIND: usize = 4096;

/// Up to this many tokens, weights are streamed once for all of them instead of being multiplied in large tiles.
pub const FEW: usize = 4;

/// Tokens whose state is kept for a guessing head. After cutting back further, one guess has less to go on.
const LATEST: usize = 64;

/// History from which single tokens' attention is worth splitting, and how many workgroups to split it into.
const LONG: usize = 1024;
const SPLIT_GROUPS: usize = 128;

/// Positions a convolution's cache holds: what it can reach, plus what may be cut off if sequences can be rewound.
fn conv_keep(plan: &Plan, reach: usize, opt: &Options) -> usize {
    let spare = if plan.rewindable() { REWIND } else { FEW * opt.guesses as usize };
    cache_len(opt.ctx).min(reach + spare).max(reach)
}

/// Copies of recurrent state per sequence: one for each token being checked. The last may replace the one they start from,
/// because at least the first token always stays.
fn state_copies(opt: &Options) -> usize {
    if opt.guesses { FEW } else { 1 }
}

/// Bytes of VRAM one conversation of up to `opt.ctx` tokens takes.
pub fn conversation_bytes(plan: &Plan, opt: &Options) -> u64 {
    let of = |s: &StateSpec| {
        let (k, v) = state_bytes(plan, s, opt);
        (s.copies * (k + v)) as u64
    };
    plan.states.iter().map(of).sum()
}

/// Positions kept for sparse attention's index: whole blocks.
fn index_len(ctx: usize, block: usize) -> usize {
    ctx.next_multiple_of(block)
}

/// Bytes per value in a convolution's cache. Running state is sensitive to errors in what it is fed, and
/// in models that have it these caches are tiny.
fn conv_bytes(plan: &Plan) -> usize {
    if plan.rewindable() { 2 } else { 4 }
}

/// Bytes per sequence and pass in the first and second buffer of a state.
/// Values and scales are 8 bits only for head sizes that fit into tiles.
fn in_8_bits(kv8: bool, head_dim: usize) -> bool {
    kv8 && head_dim.is_multiple_of(16)
}

/// Where the scales of an 8-bit cache start. The values of every pass, sequence and head come first.
fn scales_at(heads: usize, ctx: usize, head_dim: usize) -> u64 {
    (heads * cache_len(ctx) * head_dim) as u64
}

fn state_bytes(plan: &Plan, state: &StateSpec, opt: &Options) -> (usize, usize) {
    if state.head && !opt.guesses {
        return (0, 0);
    }
    let (ctx, kv8) = (opt.ctx, opt.kv8);
    match state.kind {
        StateKind::Attention { kv_heads, head_dim } => {
            let per_head = if in_8_bits(kv8, head_dim) { head_dim + head_dim.div_ceil(32) * 2 } else { head_dim * 2 };
            let n = cache_len(ctx) * kv_heads * per_head;
            (n, n)
        }
        StateKind::Conv { width, reach } => (conv_keep(plan, reach, opt) * width * conv_bytes(plan), 0),
        StateKind::Recurrent { size } => (size * 4 * state_copies(opt), 0),
        StateKind::Previous { width } => (LATEST * width * conv_bytes(plan), 0),
        StateKind::Index { dim, block } => {
            let blocks = index_len(ctx, block) / block;
            (blocks * block * dim * 4, blocks * dim * 4)
        }
    }
}

/// Workgroup size for single-token attention: larger spreads long caches over more of the GPU.
fn attention_group(gpu: &Gpu, head_dim: u32) -> u32 {
    let shared = |l: u32| l * (8 + 1 + 2) * 4 + l * 2 * head_dim.div_ceil(64) * 16;
    [256, 128].into_iter().find(|&l| l <= gpu.caps.max_group && shared(l) <= gpu.caps.max_shared).unwrap_or(64)
}

/// How many of the heads that share keys and values one workgroup computes: two if they fit. Reading the cache once
/// for more heads saves little and leaves parts of the GPU idle.
fn heads_together(gpu: &Gpu, sharing: usize, head_dim: u32) -> usize {
    let shared = 2 * (256 * 2 + 512 * 4 + 512 * 2 + 256 * 4 + 32 * 4) + 2 * 16 * head_dim * 2;
    let fits = head_dim % 16 != 0 || (64 <= gpu.caps.max_group && shared <= gpu.caps.max_shared);
    if sharing.is_multiple_of(2) && fits { 2 } else { 1 }
}

fn f(v: f32) -> u32 {
    v.to_bits()
}

/// Makes everything written so far visible to everything that follows.
fn full_barrier(dev: &ash::Device, cmd: vk::CommandBuffer) {
    use vk::{AccessFlags as A, PipelineStageFlags as S};
    let b = [vk::MemoryBarrier::default()
        .src_access_mask(A::SHADER_WRITE | A::TRANSFER_WRITE | A::HOST_WRITE)
        .dst_access_mask(
            A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::HOST_READ | A::INDIRECT_COMMAND_READ,
        )];
    let (from, to) =
        (S::COMPUTE_SHADER | S::TRANSFER | S::HOST, S::COMPUTE_SHADER | S::TRANSFER | S::HOST | S::DRAW_INDIRECT);
    unsafe { dev.cmd_pipeline_barrier(cmd, from, to, vk::DependencyFlags::empty(), &b, &[], &[]) }
}

/// Working space for mixture-of-experts layers, shared by all of them. See shaders/moe.glsl.
struct MoeBuffers {
    pairs: Buffer,
    meta: Buffer,
    tiles: Buffer,
    source: Buffer,
    /// Values by slot: inputs, results of the gate, and results of the up and down projections.
    a: Buffer,
    b: Buffer,
    c: Buffer,
    /// Experts to copy into VRAM.
    fetch: Buffer,
}

/// Most slots a layer can need: every active expert may leave up to 15 empty.
fn moe_slots(batch: usize, m: &Moe) -> usize {
    let pairs = batch * m.top_k;
    (pairs + 15 * m.experts.min(pairs)).next_multiple_of(16)
}

/// Upper limit on how many dispatches an op records.
fn dispatches(op: &Op) -> usize {
    if matches!(op, Op::Moe { .. }) { 24 } else { 8 }
}

/// How several tokens at once are multiplied by a matrix, fastest first.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Multiply {
    /// Inputs rounded to 8 bits, on matrix hardware with this tile depth.
    Int8(u32),
    /// The same without matrix hardware.
    Dot,
    /// Inputs in 16-bit floating point, on matrix hardware.
    Half,
    /// Inputs as they are. Runs anywhere, slowly.
    Plain,
}

impl Multiply {
    fn choose(gpu: &Gpu, opt: &Options, may_round: bool) -> Multiply {
        let c = &gpu.caps;
        match c.int8_depth.filter(|_| opt.matrix_hardware) {
            Some(depth) if may_round => Multiply::Int8(depth),
            _ if may_round && c.int8_dot => Multiply::Dot,
            _ if c.fp16_matrix && opt.matrix_hardware => Multiply::Half,
            _ => Multiply::Plain,
        }
    }

    /// Rows computed by one workgroup.
    fn rows(self) -> usize {
        if matches!(self, Multiply::Int8(_) | Multiply::Half) { 64 } else { 16 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Placement {
    Vram,
    /// `slots` is how many of a stack's experts are also cached in VRAM.
    Ram {
        slots: usize,
    },
    Disk,
}

/// Whether a matrix is only used to look up tokens, which reads very little of it.
fn only_embeds(plan: &Plan, tensor: usize) -> bool {
    plan.ops.iter().all(|op| !matches!(op, Op::Linear { w, .. } if w.0 == tensor))
        && plan.ops.iter().any(|op| matches!(op, Op::Embed { table, .. } if table.0 == tensor))
}

/// Decides which weights go to VRAM when `free` bytes are left for them. What costs least to have
/// further away goes to system memory first: embeddings, then experts, then ordinary matrices.
fn place_weights(plan: &Plan, store: &Store, free: u64) -> Result<Vec<Placement>> {
    let sizes = plan.tensors.iter().map(|t| Ok(store.get(&t.name)?.bytes)).collect::<Result<Vec<_>>>()?;
    let mut places: Vec<_> = plan
        .tensors
        .iter()
        .map(|t| if t.kind == TensorKind::Table { Placement::Disk } else { Placement::Vram })
        .collect();
    let in_vram =
        |p: &[Placement]| -> u64 { p.iter().zip(&sizes).filter(|x| *x.0 == Placement::Vram).map(|x| x.1).sum() };
    if in_vram(&places) <= free {
        return Ok(places);
    }
    for i in (0..places.len()).filter(|&i| only_embeds(plan, i)) {
        places[i] = Placement::Ram { slots: 0 };
    }
    if in_vram(&places) <= free {
        return Ok(places);
    }
    // Every layer gives up the same share of its experts, but keeps room for one token's.
    let stacks: Vec<(usize, usize, usize)> = plan
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::Moe { gate, up, down, spec, .. } => Some([gate, up, down].map(|t| (t.0, spec.experts, spec.top_k))),
            _ => None,
        })
        .flatten()
        .collect();
    let all: u64 = stacks.iter().map(|s| sizes[s.0]).sum();
    let others = in_vram(&places) - all;
    let share = free.saturating_sub(others) as f64 / all.max(1) as f64;
    let mut cached = 0;
    for &(i, experts, top_k) in &stacks {
        let slots = ((experts as f64 * share) as usize).clamp(top_k, experts);
        places[i] = Placement::Ram { slots };
        cached += sizes[i] / experts as u64 * slots as u64;
    }
    // Then ordinary matrices, last layers first, along with the space needed to copy them back in.
    let mut largest = 0;
    for i in (0..places.len()).rev() {
        if in_vram(&places) + cached + 2 * largest <= free {
            return Ok(places);
        }
        if places[i] == Placement::Vram && plan.tensors[i].kind == TensorKind::Matrix {
            places[i] = Placement::Ram { slots: 0 };
            largest = largest.max(sizes[i]);
        }
    }
    let need = in_vram(&places) + cached + 2 * largest;
    ensure!(need <= free, "this model needs at least {} MiB of free VRAM; {} MiB is available", need >> 20, free >> 20);
    Ok(places)
}

/// How many workgroups to run.
#[derive(Clone, Copy)]
enum Groups {
    Fixed(usize, usize),
    /// Decided by the GPU: read from this buffer at this offset.
    Indirect(vk::Buffer, u64),
}

/// Records one step's commands.
struct Recorder<'a> {
    gpu: &'a Gpu,
    pipelines: &'a mut HashMap<PipelineKey, vk::Pipeline>,
    cmd: vk::CommandBuffer,
    descriptors: vk::DescriptorPool,
    timer: Option<(vk::QueryPool, u32)>,
    /// Shaders run so far in this step, kept while profiling.
    log: Vec<Shader>,
    /// Command buffers for later parts, and the lookup tables they start with.
    later: std::vec::IntoIter<vk::CommandBuffer>,
    tables: Vec<usize>,
    /// Buffers read and written since the last wait of any kind.
    reads: Vec<vk::Buffer>,
    writes: Vec<vk::Buffer>,
    /// Buffers kernels have used since the last full wait, and whether they wrote to them. Light waits don't make those
    /// safe for copies and indirect dispatches.
    used: HashMap<vk::Buffer, bool>,
    /// Whether anything was copied since the last full wait. Light waits don't cover that either.
    copied: bool,
    /// Never wait lightly. Better where copies run alongside kernels, as with weights in system memory.
    always_full: bool,
}

impl Recorder<'_> {
    fn run(
        &mut self,
        s: Shader,
        q4: bool,
        spec: &[u32],
        binds: &[Bind],
        push: &[u32],
        x: usize,
        y: usize,
    ) -> Result<()> {
        self.run_groups(s, q4, spec, binds, push, Groups::Fixed(x, y))
    }

    fn run_groups(
        &mut self,
        s: Shader,
        q4: bool,
        spec: &[u32],
        binds: &[Bind],
        push: &[u32],
        groups: Groups,
    ) -> Result<()> {
        assert!(binds.len() <= BINDINGS && push.len() <= 16);
        let key = (s, q4, spec.to_vec());
        let pipe = match self.pipelines.get(&key) {
            Some(&p) => p,
            None => {
                let p = self.gpu.pipeline(s.code(q4), spec, s.uses_matrices())?;
                self.pipelines.insert(key, p);
                p
            }
        };
        // Wait only if this kernel touches something an earlier one is still working on.
        let writes = s.writes();
        let clash = binds
            .iter()
            .enumerate()
            .any(|(i, (b, _))| self.writes.contains(b) || (writes.contains(&i) && self.reads.contains(b)));
        let indirect =
            matches!(groups, Groups::Indirect(b, _) if self.writes.contains(&b) || self.used.get(&b) == Some(&true));
        // While profiling, kernels run one at a time so each can be timed.
        if indirect {
            self.barrier();
        } else if clash || self.timer.is_some() {
            self.light_barrier();
        }
        for (i, (b, _)) in binds.iter().enumerate() {
            let wrote = writes.contains(&i);
            if wrote {
                self.writes.push(*b)
            } else {
                self.reads.push(*b)
            }
            *self.used.entry(*b).or_default() |= wrote;
        }
        let dev = &self.gpu.dev;
        unsafe {
            let layouts = [self.gpu.set_layout];
            let info = vk::DescriptorSetAllocateInfo::default().descriptor_pool(self.descriptors).set_layouts(&layouts);
            let set = dev.allocate_descriptor_sets(&info)?;
            let infos: Vec<_> = binds
                .iter()
                .map(|&(buffer, offset)| [vk::DescriptorBufferInfo { buffer, offset, range: vk::WHOLE_SIZE }])
                .collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set[0])
                        .dst_binding(i as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            dev.update_descriptor_sets(&writes, &[]);
            let (bind, stage) = (vk::PipelineBindPoint::COMPUTE, vk::ShaderStageFlags::COMPUTE);
            dev.cmd_bind_pipeline(self.cmd, bind, pipe);
            dev.cmd_bind_descriptor_sets(self.cmd, bind, self.gpu.layout, 0, &set, &[]);
            dev.cmd_push_constants(self.cmd, self.gpu.layout, stage, 0, bytemuck::cast_slice(push));
            match groups {
                Groups::Fixed(x, y) => dev.cmd_dispatch(self.cmd, x as u32, y as u32, 1),
                Groups::Indirect(b, at) => {
                    self.reads.push(b);
                    dev.cmd_dispatch_indirect(self.cmd, b, at)
                }
            }
        }
        if let Some((pool, size)) = self.timer {
            self.light_barrier();
            self.log.push(s);
            assert!((self.log.len() as u32) < size);
            let at = vk::PipelineStageFlags::COMPUTE_SHADER;
            unsafe { dev.cmd_write_timestamp(self.cmd, at, pool, self.log.len() as u32) };
        }
        Ok(())
    }

    /// Ends the current command buffer and starts the next, which will wait for a table's rows.
    fn next_part(&mut self, table: usize) -> Result<()> {
        let dev = &self.gpu.dev;
        let next = self.later.next().expect("one part per table");
        unsafe {
            dev.end_command_buffer(self.cmd)?;
            dev.begin_command_buffer(next, &vk::CommandBufferBeginInfo::default())?;
        }
        self.cmd = next;
        self.tables.push(table);
        self.barrier();
        Ok(())
    }

    fn copy(&mut self, from: &Buffer, to: &Buffer, size: u64) {
        self.before_copy(Some(from.raw), to.raw);
        let region = [vk::BufferCopy::default().size(size)];
        unsafe { self.gpu.dev.cmd_copy_buffer(self.cmd, from.raw, to.raw, &region) };
    }

    fn fill(&mut self, b: &Buffer, value: u32) {
        self.before_copy(None, b.raw);
        unsafe { self.gpu.dev.cmd_fill_buffer(self.cmd, b.raw, 0, vk::WHOLE_SIZE, value) };
    }

    fn before_copy(&mut self, from: Option<vk::Buffer>, to: vk::Buffer) {
        let busy = self.reads.contains(&to) || self.writes.contains(&to) || self.used.contains_key(&to);
        let unfinished = from.is_some_and(|b| self.writes.contains(&b) || self.used.get(&b) == Some(&true));
        if busy || unfinished || self.timer.is_some() {
            self.barrier();
        }
        self.writes.push(to);
        self.copied = true;
    }

    /// Waits for everything so far, whatever comes next.
    fn barrier(&mut self) {
        self.reads.clear();
        self.writes.clear();
        self.used.clear();
        self.copied = false;
        full_barrier(&self.gpu.dev, self.cmd);
    }

    /// Lets the next kernels see what earlier kernels wrote. On NVIDIA this takes a fraction of the time of a full wait,
    /// and there are hundreds in a step.
    fn light_barrier(&mut self) {
        if self.copied || self.always_full {
            return self.barrier();
        }
        self.reads.clear();
        self.writes.clear();
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        let (from, to) = (A::SHADER_WRITE, A::SHADER_READ | A::SHADER_WRITE);
        let b = [vk::MemoryBarrier::default().src_access_mask(from).dst_access_mask(to)];
        let (stage, none) = (S::COMPUTE_SHADER, vk::DependencyFlags::empty());
        unsafe { self.gpu.dev.cmd_pipeline_barrier(self.cmd, stage, stage, none, &b, &[], &[]) }
    }
}

/// VRAM for everything but weights and conversations: values between layers, rotation tables, and some slack.
fn other_bytes(plan: &Plan, weights: u64, opt: &Options) -> u64 {
    let batch = opt.batch.next_multiple_of(64);
    let values: usize = plan.slot_widths.iter().map(|&w| batch * stride(w) * 4).sum();
    let rotation = plan.ops.iter().filter_map(|op| match op {
        Op::Rope { dims, theta, .. } => Some((*dims, theta.to_bits())),
        _ => None,
    });
    let rotation: usize = rotation.collect::<std::collections::HashSet<_>>().iter().map(|r| opt.ctx * r.0 * 4).sum();
    (values + rotation) as u64 + weights / 32
}

impl GpuModel {
    /// Whether the weights and one conversation fit in VRAM together.
    pub fn fits(gpu: &Gpu, plan: &Plan, weights: u64, opt: &Options) -> bool {
        let free = gpu.free_vram().saturating_sub(RESERVE).min(opt.vram.unwrap_or(u64::MAX));
        conversation_bytes(plan, opt) + weights + other_bytes(plan, weights, opt) <= free
    }

    /// How many conversations of `opt.ctx` tokens can be cached at once on this GPU, up to `opt.seqs`. Weights come
    /// first, unless they don't fit in VRAM anyway.
    pub fn fitting_seqs(gpu: &Gpu, plan: &Plan, weights: u64, opt: &Options) -> Result<usize> {
        let each = conversation_bytes(plan, opt).max(1);
        let largest = plan.states.iter().map(|s| {
            let (k, v) = state_bytes(plan, s, opt);
            (s.copies * k.max(v)) as u64
        });
        let free = gpu.free_vram().saturating_sub(RESERVE).min(opt.vram.unwrap_or(u64::MAX));
        let other = other_bytes(plan, weights, opt);
        let room = free.saturating_sub(weights + other);
        let fits = if room >= each { room / each } else { (free / 4 / each).max(1) };
        let bound = gpu.max_binding / largest.max().unwrap_or(1).max(1);
        let gb = |b: u64| b as f64 / 1e9;
        ensure!(
            bound > 0 && each <= free,
            "a context of {} tokens takes {:.1} GB of GPU memory per conversation, and this GPU has {:.1} GB available{}",
            opt.ctx,
            gb(each),
            gb(free),
            if bound > 0 { "" } else { " in pieces that are too small" }
        );
        Ok(opt.seqs.min(fits.min(bound) as usize))
    }

    pub fn load(gpu: &Arc<Gpu>, plan: Plan, store: &Store, opt: Options) -> Result<GpuModel> {
        ensure!(opt.seqs > 0 && opt.ctx > 0 && opt.batch > 0, "seqs, ctx and batch must be at least 1");
        let batch = opt.batch.next_multiple_of(64);
        let opt = Options { batch, ..opt };
        let plan = plan.with_tensors(|name| store.get(name).is_ok());
        let plan = if opt.guesses { plan } else { plan.without_head() };
        let before = gpu.used.load(Ordering::Relaxed);
        let dev = &gpu.dev;
        let buf = |size: usize| Buffer::new(gpu, size as u64, false);

        // Values after `Outputs` only ever hold the requested rows, which keeps logits small.
        let mut rows = vec![batch; plan.widths.len()];
        for op in &plan.ops {
            let few = matches!(op, Op::Outputs { .. }) || op.inputs().iter().any(|v| rows[v.0] < batch);
            if few {
                rows[op.out().0] = MAX_OUTPUTS.min(batch);
            }
        }
        let mut sizes = vec![0; plan.slot_widths.len()];
        for (v, &s) in plan.slots.iter().enumerate() {
            sizes[s] = sizes[s].max(rows[v] * stride(plan.widths[v]) * 4);
        }
        let slots = sizes.into_iter().map(buf).collect::<Result<Vec<_>>>()?;
        let kv = plan
            .states
            .iter()
            .map(|s| {
                let (k, v) = state_bytes(&plan, s, &opt);
                let n = s.copies * opt.seqs;
                Ok((buf(n * k)?, buf(n * v)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut moe: Option<[usize; 4]> = None; // most pairs, experts, slots, and the widest value
        let mut widest = 32;
        for op in &plan.ops {
            if let Op::Moe { out, spec, .. } = op {
                let need = [
                    batch * spec.top_k,
                    spec.experts,
                    moe_slots(batch, spec),
                    stride(plan.widths[out.0].max(spec.hidden)),
                ];
                let m = moe.get_or_insert([0; 4]);
                (0..4).for_each(|i| m[i] = m[i].max(need[i]));
            }
            if let Op::Linear { x, .. } = op {
                widest = widest.max(plan.widths[x.0]);
            }
        }
        let parts = plan.ops.iter().filter_map(|op| match op {
            Op::Attention { spec, .. } => Some(SPLIT_GROUPS * spec.heads / spec.kv_heads * (spec.head_dim + 4) * 4),
            _ => None,
        });
        let parts = parts.max().unwrap_or(0);
        let (mut chosen, mut most_blocks) = (0, 0);
        for op in &plan.ops {
            if let Op::Attention { index: Some(i), .. } = op {
                let blocks = (index_len(opt.ctx, i.block) / i.block).next_multiple_of(32);
                // Scores of all blocks have to fit in memory shared by a workgroup.
                let room = gpu.caps.max_shared as usize / 5;
                ensure!(blocks <= room, "this model supports contexts up to {} tokens on this GPU", room * i.block);
                chosen = chosen.max(1 + i.top.min(blocks) + blocks / 32);
                most_blocks = most_blocks.max(blocks);
            }
        }
        let logit_bytes = MAX_OUTPUTS.min(batch) * stride(plan.vocab) * 4;
        let (pool, cmd, fence) = unsafe {
            let pool = dev.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(gpu.family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let info = vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1);
            let cmd = dev.allocate_command_buffers(&info)?[0];
            let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
            (pool, cmd, fence)
        };
        let quantized = (batch * widest).max(moe.map_or(0, |[_, _, slots, width]| slots * width));
        let mut tables = vec![];
        for l in &plan.lookups {
            let reader = store.table(&plan.tensors[l.table.0].name, opt.table_cache)?;
            let rows = Buffer::new(gpu, (batch * l.per_token * reader.row_bytes()) as u64, true)?;
            tables.push(Table { reader, rows });
        }
        let arrived = unsafe {
            let mut kind = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            dev.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut kind), None)?
        };
        let history = if tables.is_empty() { vec![] } else { vec![vec![0; opt.ctx]; opt.seqs] };
        let mut m = GpuModel {
            expert_caches: HashMap::new(),
            scratch: vec![],
            parts: buf(parts)?,
            chosen: match chosen {
                0 => None,
                _ => Some((buf(batch * chosen * 4)?, buf(batch * most_blocks * 4)?)),
            },
            spilled: 0,
            tables,
            history,
            lengths: vec![0; opt.seqs],
            peaks: vec![0; opt.seqs],
            tried: vec![0; opt.seqs],
            current: vec![0; opt.seqs],
            upcoming: vec![],
            arrived: (arrived, 0),
            gpu: gpu.clone(),
            weights: vec![],
            slots,
            kv,
            ropes: HashMap::new(),
            quant: (buf(quantized * 2)?, buf(quantized / 32 * 2)?),
            moe: moe
                .map(|[pairs, experts, slots, width]| {
                    let values = || buf(slots * width * 4);
                    let (a, b, c) = (values()?, values()?, values()?);
                    let (pairs, meta) = (buf(pairs * 16)?, buf((64 + experts) * 4)?);
                    anyhow::Ok(MoeBuffers {
                        pairs,
                        meta,
                        tiles: buf(slots / 16 * 4)?,
                        source: buf(slots * 4)?,
                        a,
                        b,
                        c,
                        fetch: buf(experts * 8)?,
                    })
                })
                .transpose()?,
            tokens: Buffer::new(gpu, (batch * 4 * 32) as u64, true)?,
            readback: Buffer::new(gpu, logit_bytes as u64, true)?,
            pipelines: HashMap::new(),
            pool,
            cmd,
            fence,
            recorded: HashMap::new(),
            timer: None,
            profile: BTreeMap::new(),
            opt,
            plan,
        };
        let free = gpu.free_vram().saturating_sub(RESERVE);
        let free = match m.opt.vram {
            Some(limit) => free.min(limit.saturating_sub(gpu.used.load(Ordering::Relaxed) - before)),
            None => free,
        };
        m.load_weights(store, free)?;
        m.make_rope_tables()?;
        m.prepare_kernels()?;
        Ok(m)
    }

    /// Compiles every kernel now rather than during someone's first request. Recording commands is
    /// enough to trigger that; nothing runs.
    fn prepare_kernels(&mut self) -> Result<()> {
        let matrix = self.opt.matrix_hardware && self.gpu.caps.fp16_matrix;
        // One token, then each number of 16-token tiles the matrix kernels are built for.
        for (runs, singles) in [(0, 1), (0, 2), (1, 0), (2, 0), (3, 0), (4, 0)] {
            let tokens = runs * 16 + singles;
            let (runs, singles) = if matrix { (runs, singles) } else { (0, tokens) };
            // Asking for as many logits as tokens covers the output layer's batched kernels too.
            for (outputs, long, head) in
                [(1, false, false), (tokens, false, false), (1, true, false), (1, false, true), (1, true, true)]
            {
                if head && !(tokens == 1 && self.opt.guesses && self.plan.head.is_some()) {
                    continue;
                }
                let long = long && singles > 0 && self.opt.ctx > LONG;
                let seqs = !self.plan.rewindable() as usize;
                let shape = Shape { tokens, runs, singles, seqs, outputs, long, head, loops: None, profiling: false };
                if !self.recorded.contains_key(&shape) {
                    self.record(shape)?;
                }
            }
        }
        Ok(())
    }

    fn load_weights(&mut self, store: &Store, free: u64) -> Result<()> {
        for t in &self.plan.tensors {
            let e = store.get(&t.name)?;
            let shape = (e.rows, e.cols) == (t.rows, t.cols);
            ensure!(shape, "{} is {}x{}, the plan expects {}x{}", t.name, e.rows, e.cols, t.rows, t.cols);
            let fits = match t.kind {
                TensorKind::Vector => e.format == Format::F32,
                TensorKind::Table => e.format == Format::Rows,
                TensorKind::Matrix => matches!(e.format, Format::Q8 | Format::Q4),
            };
            ensure!(fits, "{} has the wrong format", t.name);
        }
        let places = place_weights(&self.plan, store, free)?;
        let mut staging = Buffer::new(&self.gpu, STAGING, true)?;
        let mut largest = 0;
        for (i, t) in self.plan.tensors.iter().enumerate() {
            let e = store.get(&t.name)?;
            let ints = e.format.int_bytes(e.rows, e.cols) as u64;
            let mut w = Weights {
                buffer: Buffer::new(&self.gpu, 0, false)?,
                spilled: false,
                experts: None,
                format: e.format,
                scales: ints,
            };
            match places[i] {
                Placement::Disk => {} // read row by row; this only keeps tensor numbers lined up
                Placement::Vram => {
                    w.buffer = Buffer::new(&self.gpu, e.bytes, false)?;
                    let mut at = 0;
                    while at < e.bytes {
                        let n = (e.bytes - at).min(STAGING);
                        store.read_into(e, at, &mut staging.bytes_mut()[..n as usize])?;
                        let region = [vk::BufferCopy { src_offset: 0, dst_offset: at, size: n }];
                        self.submit(|dev, cmd| unsafe {
                            dev.cmd_copy_buffer(cmd, staging.raw, w.buffer.raw, &region)
                        })?;
                        at += n;
                    }
                }
                Placement::Ram { slots } => {
                    let mut far = Buffer::place(&self.gpu, e.bytes, Place::Spill)?;
                    store.read_into(e, 0, &mut far.bytes_mut()[..e.bytes as usize])?;
                    self.spilled += e.bytes;
                    if let Some((count, _)) = t.stack {
                        let part = |all: u64| all / count as u64 * slots as u64;
                        w.buffer = Buffer::new(&self.gpu, part(e.bytes), false)?;
                        w.scales = part(ints);
                        w.experts = Some((far, ints));
                    } else {
                        (w.buffer, w.spilled) = (far, true);
                        if !only_embeds(&self.plan, i) {
                            largest = largest.max(e.bytes);
                        }
                    }
                }
            }
            self.weights.push(w);
        }
        if largest > 0 {
            // Two, so that one can be filled while the other is in use.
            self.scratch = vec![Buffer::new(&self.gpu, largest, false)?, Buffer::new(&self.gpu, largest, false)?];
        }
        for op in &self.plan.ops {
            if let Op::Moe { gate, spec, .. } = op
                && let Placement::Ram { slots } = places[gate.0]
            {
                let b = Buffer::new(&self.gpu, ((4 + spec.experts + 2 * slots) * 4) as u64, false)?;
                self.submit(|dev, cmd| unsafe { dev.cmd_fill_buffer(cmd, b.raw, 0, vk::WHOLE_SIZE, 0) })?;
                self.expert_caches.insert(gate.0, b);
            }
        }
        Ok(())
    }

    /// Bytes of weights kept in system memory because they didn't fit in VRAM.
    pub fn spilled(&self) -> u64 {
        self.spilled
    }

    /// How often an expert that was needed was already in VRAM, and how often it wasn't.
    pub fn expert_stats(&self) -> Result<(u64, u64)> {
        let out = Buffer::new(&self.gpu, 64, true)?;
        let mut sum = (0, 0);
        for b in self.expert_caches.values() {
            let region = [vk::BufferCopy::default().size(16)];
            self.submit(|dev, cmd| unsafe { dev.cmd_copy_buffer(cmd, b.raw, out.raw, &region) })?;
            let v: &[u32] = bytemuck::cast_slice(&out.bytes()[..16]);
            sum = (sum.0 + v[1] as u64, sum.1 + v[2] as u64);
        }
        Ok(sum)
    }

    fn make_rope_tables(&mut self) -> Result<()> {
        for op in &self.plan.ops {
            let (dims, theta) = match *op {
                Op::Rope { dims, theta, .. } => (dims, theta),
                Op::Attention { index: Some(i), .. } => (i.rotary_dims, i.theta),
                _ => continue,
            };
            let key = (dims, theta.to_bits());
            if self.ropes.contains_key(&key) {
                continue;
            }
            let half = dims / 2;
            let table: Vec<[f32; 2]> = (0..self.opt.ctx * half)
                .map(|i| {
                    let (pos, i) = ((i / half) as f64, (i % half) as f64);
                    let a = pos * (theta as f64).powf(-i / half as f64);
                    [a.cos() as f32, a.sin() as f32]
                })
                .collect();
            let bytes: &[u8] = bytemuck::cast_slice(&table);
            let mut staging = Buffer::new(&self.gpu, bytes.len() as u64, true)?;
            staging.bytes_mut()[..bytes.len()].copy_from_slice(bytes);
            let b = Buffer::new(&self.gpu, bytes.len() as u64, false)?;
            let region = [vk::BufferCopy::default().size(bytes.len() as u64)];
            self.submit(|dev, cmd| unsafe { dev.cmd_copy_buffer(cmd, staging.raw, b.raw, &region) })?;
            self.ropes.insert(key, b);
        }
        Ok(())
    }

    /// Records commands, runs them and waits for the GPU.
    fn submit(&self, record: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<()> {
        let dev = &self.gpu.dev;
        let once = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT;
        unsafe {
            dev.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(once))?;
            full_barrier(dev, self.cmd);
            record(dev, self.cmd);
            full_barrier(dev, self.cmd);
            dev.end_command_buffer(self.cmd)?;
        }
        self.run(self.cmd)
    }

    fn run(&self, cmd: vk::CommandBuffer) -> Result<()> {
        self.start(&[cmd], 0)?;
        self.wait()
    }

    /// Starts command buffers in order. All but the first wait for `arrived` to reach `base` plus their
    /// position, so everything that doesn't depend on table rows gets going right away.
    fn start(&self, cmds: &[vk::CommandBuffer], base: u64) -> Result<()> {
        let values: Vec<_> = (0..cmds.len() as u64).map(|i| [base + i]).collect();
        let mut waits: Vec<_> =
            values.iter().map(|v| vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(v)).collect();
        let (semaphore, stage) = ([self.arrived.0], [vk::PipelineStageFlags::ALL_COMMANDS]);
        let submits: Vec<_> = waits
            .iter_mut()
            .enumerate()
            .map(|(i, w)| {
                let s = vk::SubmitInfo::default().command_buffers(&cmds[i..=i]);
                if i == 0 { s } else { s.wait_semaphores(&semaphore).wait_dst_stage_mask(&stage).push_next(w) }
            })
            .collect();
        let queue = self.gpu.queue.lock().unwrap();
        unsafe { self.gpu.dev.queue_submit(*queue, &submits, self.fence)? };
        Ok(())
    }

    fn wait(&self) -> Result<()> {
        unsafe {
            self.gpu.dev.wait_for_fences(&[self.fence], true, u64::MAX)?;
            self.gpu.dev.reset_fences(&[self.fence])?;
        }
        Ok(())
    }

    /// Starts timing every kernel, clearing earlier results.
    pub fn start_profile(&mut self) -> Result<()> {
        self.profile.clear();
        if self.timer.is_none() {
            let cost = |s: &Section| self.plan.ops[s.ops.clone()].iter().map(dispatches).sum::<usize>();
            let runs: usize = self.plan.sections.iter().map(|s| cost(s) * s.loops.max).sum();
            let n = runs as u32 + 2;
            let info = vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(n);
            self.clear_recorded();
            self.timer = Some((unsafe { self.gpu.dev.create_query_pool(&info, None)? }, n));
        }
        Ok(())
    }

    /// Runs and total GPU seconds of each kernel since `start_profile`.
    pub fn profile(&self) -> &BTreeMap<String, (u32, f64)> {
        &self.profile
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    pub fn options(&self) -> &Options {
        &self.opt
    }

    /// Whether a sequence can go on from its first `len` tokens, dropping the rest.
    pub fn can_cut(&self, seq: usize, len: usize) -> bool {
        let limited = self.plan.states.iter().any(|s| matches!(s.kind, StateKind::Conv { .. }));
        len == self.lengths[seq]
            || (self.plan.rewindable() && (!limited || self.peaks[seq] <= len + REWIND || self.opt.ctx <= REWIND))
    }

    /// Where a sequence's first `len` positions live: (buffer, offset, size) of each piece.
    fn state_regions(&self, seq: usize, len: usize, loops: Option<usize>) -> Result<Vec<(vk::Buffer, u64, u64)>> {
        ensure!(seq < self.opt.seqs && len <= self.opt.ctx, "sequence {seq} with {len} tokens is out of range");
        let mut out = vec![];
        for (s, (k, v)) in self.plan.states.iter().zip(&self.kv).filter(|(s, _)| self.opt.guesses || !s.head) {
            let step = state_bytes(&self.plan, s, &self.opt).0 as u64;
            for pass in 0..loops.unwrap_or(s.copies).min(s.copies) {
                let at = (pass * self.opt.seqs + seq) as u64 * step;
                match s.kind {
                    StateKind::Attention { kv_heads, head_dim } if in_8_bits(self.opt.kv8, head_dim) => {
                        let (ctx, d, groups) =
                            (cache_len(self.opt.ctx) as u64, head_dim as u64, head_dim.div_ceil(32) as u64);
                        let scales = scales_at(s.copies * self.opt.seqs * kv_heads, self.opt.ctx, head_dim);
                        let first = ((pass * self.opt.seqs + seq) * kv_heads) as u64;
                        for h in first..first + kv_heads as u64 {
                            for b in [k.raw, v.raw] {
                                out.push((b, h * ctx * d, len.next_multiple_of(16) as u64 * d));
                                out.push((b, scales + h * ctx * groups * 2, len as u64 * groups * 2));
                            }
                        }
                    }
                    StateKind::Attention { kv_heads, head_dim } => {
                        // Positions are stored in blocks of 16; see cache_write.comp.
                        let used = (len.next_multiple_of(16) * head_dim * 2) as u64;
                        for h in 0..kv_heads as u64 {
                            let at = at + h * step / kv_heads as u64;
                            out.extend([(k.raw, at, used), (v.raw, at, used)]);
                        }
                    }
                    StateKind::Conv { width, reach } => {
                        let used = conv_keep(&self.plan, reach, &self.opt).min(len) * width * conv_bytes(&self.plan);
                        out.push((k.raw, at, used as u64));
                    }
                    StateKind::Recurrent { size } => {
                        out.push((k.raw, at + (self.current[seq] * size * 4) as u64, (size * 4) as u64))
                    }
                    StateKind::Previous { width } => {
                        out.push((k.raw, at, (LATEST.min(len) * width * conv_bytes(&self.plan)) as u64))
                    }
                    StateKind::Index { dim, block } => {
                        out.push((k.raw, at, (len * dim * 4) as u64));
                        let at = at / block as u64;
                        out.push((v.raw, at, (len / block * dim * 4) as u64));
                    }
                }
            }
        }
        Ok(out)
    }

    /// Copies a sequence's state to system memory. `loops` limits looped models to the passes used.
    pub fn save_state(&self, seq: usize, len: usize, loops: Option<usize>) -> Result<Vec<u8>> {
        ensure!(self.can_cut(seq, len), "sequence {seq} has {} tokens and can't be cut to {len}", self.lengths[seq]);
        let regions = self.state_regions(seq, len, loops)?;
        let total: u64 = regions.iter().map(|r| r.2).sum();
        let mut out = Vec::with_capacity(total as usize);
        let staging = Buffer::new(&self.gpu, STAGING.min(total), true)?;
        for (group, size) in chunks(&regions) {
            self.submit(|dev, cmd| unsafe {
                for &(buffer, offset, at, size) in &group {
                    let region = [vk::BufferCopy { src_offset: offset, dst_offset: at, size }];
                    dev.cmd_copy_buffer(cmd, buffer, staging.raw, &region);
                }
            })?;
            out.extend_from_slice(&staging.bytes()[..size as usize]);
        }
        if let Some(h) = self.history.get(seq) {
            out.extend(h[..len].iter().flat_map(|t| t.to_le_bytes()));
        }
        out.extend((self.peaks[seq] as u64).to_le_bytes());
        Ok(out)
    }

    /// Restores state saved by [`GpuModel::save_state`] into any sequence.
    pub fn load_state(&mut self, seq: usize, len: usize, loops: Option<usize>, data: &[u8]) -> Result<()> {
        let regions = self.state_regions(seq, len, loops)?;
        let total: u64 = regions.iter().map(|r| r.2).sum();
        let (data, peak) = data.split_last_chunk::<8>().context("saved state is too short")?;
        let tokens = if self.history.is_empty() { 0 } else { len * 4 };
        ensure!(data.len() >= tokens, "saved state is too short");
        let (data, tokens) = data.split_at(data.len() - tokens);
        ensure!(data.len() as u64 == total, "saved state has {} bytes, expected {total}", data.len());
        let mut staging = Buffer::new(&self.gpu, STAGING.min(total), true)?;
        let mut rest = data;
        for (group, size) in chunks(&regions) {
            let (now, later) = rest.split_at(size as usize);
            staging.bytes_mut()[..now.len()].copy_from_slice(now);
            rest = later;
            self.submit(|dev, cmd| unsafe {
                for &(buffer, offset, at, size) in &group {
                    let region = [vk::BufferCopy { src_offset: at, dst_offset: offset, size }];
                    dev.cmd_copy_buffer(cmd, staging.raw, buffer, &region);
                }
            })?;
        }
        for (i, t) in tokens.chunks_exact(4).enumerate() {
            self.history[seq][i] = u32::from_le_bytes(t.try_into()?);
        }
        (self.lengths[seq], self.peaks[seq]) = (len, u64::from_le_bytes(*peak) as usize);
        Ok(())
    }

    /// Copies the first `len` positions of one sequence to another without leaving the GPU.
    pub fn copy_state(&mut self, from: usize, to: usize, len: usize, loops: Option<usize>) -> Result<()> {
        if from == to || len == 0 {
            return Ok(());
        }
        if !self.history.is_empty() {
            let tokens = self.history[from][..len].to_vec();
            self.history[to][..len].copy_from_slice(&tokens);
        }
        ensure!(self.can_cut(from, len), "sequence {from} has {} tokens and can't be cut to {len}", self.lengths[from]);
        (self.lengths[to], self.peaks[to]) = (len, self.peaks[from]);
        let (src, dst) = (self.state_regions(from, len, loops)?, self.state_regions(to, len, loops)?);
        self.submit(|dev, cmd| unsafe {
            for (s, d) in src.iter().zip(&dst) {
                let region = [vk::BufferCopy { src_offset: s.1, dst_offset: d.1, size: s.2 }];
                dev.cmd_copy_buffer(cmd, s.0, d.0, &region);
            }
        })
    }

    /// Processes tokens from any mix of sequences and returns logits for each token that asked for
    /// them, in order. Within a sequence, tokens must be in position order. `loops` sets the number
    /// of passes for looped models.
    pub fn forward(&mut self, tokens: &[Token], loops: Option<usize>) -> Result<Vec<Vec<f32>>> {
        let mut out = vec![];
        self.forward_into(tokens, loops, &mut out)?;
        Ok(out)
    }

    /// The same, reusing the memory of earlier results: allocating them anew takes as long as a small step.
    pub fn forward_into(&mut self, tokens: &[Token], loops: Option<usize>, out: &mut Vec<Vec<f32>>) -> Result<()> {
        self.process(tokens, loops, Try::No, out)
    }

    /// Processes tokens without moving on: the sequences stay where they are. With `more`, continues from the
    /// previous guess instead. Needs `Options::guesses`.
    pub fn guess(&mut self, tokens: &[Token], loops: Option<usize>, more: bool, out: &mut Vec<Vec<f32>>) -> Result<()> {
        ensure!(self.opt.guesses, "this model was loaded without room for guesses");
        self.process(tokens, loops, Try::Guess { more, head: false }, out)
    }

    /// The same with only the guessing head, for models that have one. Takes one token per sequence at a time.
    pub fn guess_with_head(&mut self, tokens: &[Token], more: bool, out: &mut Vec<Vec<f32>>) -> Result<()> {
        ensure!(self.opt.guesses && self.plan.head.is_some(), "this model was loaded without a guessing head");
        ensure!(tokens.windows(2).all(|t| t[0].seq != t[1].seq), "the head guesses one token at a time");
        self.process(tokens, None, Try::Guess { more, head: true }, out)
    }

    /// Processes up to [`FEW`] tokens in all, of which the last of each sequence may turn out wrong. Call
    /// [`GpuModel::settle`] for each sequence before anything else.
    pub fn check(&mut self, tokens: &[Token], loops: Option<usize>, out: &mut Vec<Vec<f32>>) -> Result<()> {
        ensure!(self.opt.guesses && tokens.len() <= FEW, "{} tokens can't be checked at once", tokens.len());
        self.process(tokens, loops, Try::Check, out)
    }

    /// After [`GpuModel::check`]: keeps the first `len` tokens of a sequence, at least one of them new.
    pub fn settle(&mut self, seq: usize, len: usize) -> Result<()> {
        let old = self.lengths[seq];
        ensure!(len > old && len <= self.tried[seq].min(old + FEW), "sequence {seq} can't go from {old} to {len}");
        self.current[seq] = (self.current[seq] + len - old) % state_copies(&self.opt);
        self.lengths[seq] = len;
        Ok(())
    }

    fn process(&mut self, tokens: &[Token], loops: Option<usize>, how: Try, out: &mut Vec<Vec<f32>>) -> Result<()> {
        // Checked up front: the GPU would read or write out of bounds.
        for t in tokens {
            ensure!((t.id as usize) < self.plan.vocab, "token {} is outside the vocabulary", t.id);
            ensure!((t.seq as usize) < self.opt.seqs, "sequence {} is outside the {} available", t.seq, self.opt.seqs);
            ensure!((t.pos as usize) < self.opt.ctx, "position {} is past the context of {}", t.pos, self.opt.ctx);
        }
        out.resize_with(tokens.iter().filter(|t| t.logits).count(), Vec::new);
        let mut out = out.iter_mut();
        let mut rest = tokens;
        while !rest.is_empty() {
            let mut outputs = 0;
            let n = rest
                .iter()
                .take(self.opt.batch)
                .take_while(|t| {
                    outputs += t.logits as usize;
                    outputs <= MAX_OUTPUTS
                })
                .count();
            if rest.len() > n {
                self.expect(&rest[n..(n + self.opt.batch).min(rest.len())]);
            }
            self.step(&rest[..n], loops, how, &mut out)?;
            rest = &rest[n..];
        }
        Ok(())
    }

    fn step(
        &mut self,
        batch: &[Token],
        loops: Option<usize>,
        how: Try,
        out: &mut std::slice::IterMut<Vec<f32>>,
    ) -> Result<()> {
        let (gpu, opt) = (&self.gpu, &self.opt);
        // Each sequence's tokens are placed together. Output rows keep the caller's order.
        let mut outputs = 0;
        let mut rows: Vec<(Token, u32)> = batch
            .iter()
            .map(|t| {
                let row = if t.logits { outputs } else { NONE };
                outputs += t.logits as u32;
                (*t, row)
            })
            .collect();
        rows.sort_by_key(|(t, _)| t.seq);
        let batch: Vec<Token> = rows.iter().map(|r| r.0).collect();
        let batch = batch.as_slice();
        let (mut entries, mut groups): (Vec<[u32; 8]>, _) = (vec![], vec![]);
        for g in rows.chunk_by(|a, b| a.0.seq == b.0.seq) {
            let (first, count) = (entries.len() as u32, g.len() as u32);
            let (seq, pos) = (g[0].0.seq as usize, g[0].0.pos as usize);
            if self.plan.consecutive() {
                ensure!(g.iter().enumerate().all(|(i, r)| r.0.pos as usize == pos + i), "tokens must be consecutive");
                let known = match how {
                    Try::No => pos == 0 || (pos <= self.lengths[seq] && self.can_cut(seq, pos)),
                    Try::Guess { more: true, .. } => pos == self.tried[seq],
                    _ => pos == self.lengths[seq],
                };
                ensure!(known, "sequence {seq} is at {}, not {pos}", self.lengths[seq]);
            }
            let copies = state_copies(opt);
            let copy = |i: usize| ((self.current[seq] + i) % copies) as u32;
            let last = g.len() - 1;
            // Where each token's state goes: over the current one, or into the spare copies.
            let (from, to): (u32, Box<dyn Fn(usize) -> u32>) = match how {
                Try::No => (copy(0), Box::new(move |i| if i == last { copy(0) } else { NONE })),
                Try::Guess { more, .. } => {
                    (copy(more as usize), Box::new(move |i| if i == last { copy(1) } else { NONE }))
                }
                Try::Check => (copy(0), Box::new(move |i| copy(i + 1))),
            };
            let end = pos + g.len();
            self.peaks[seq] = if pos == 0 { end } else { self.peaks[seq].max(end) };
            self.tried[seq] = end;
            if how == Try::No {
                self.lengths[seq] = end;
            }
            groups.push(first);
            entries.extend(
                g.iter().enumerate().map(|(i, (t, row))| [t.id, t.seq, t.pos, *row, first, count, from, to(i)]),
            );
        }
        let plan_rewindable = self.plan.rewindable();
        // Runs of 16 consecutive tokens can use matrix attention. The start of each run, then every
        // remaining token, is listed after the tokens themselves.
        let (mut runs, mut singles) = (vec![], vec![]);
        let mut i = 0;
        while i < batch.len() {
            let t = batch[i];
            let next = |(j, u): (usize, &Token)| u.seq == t.seq && u.pos == t.pos + j as u32;
            if opt.matrix_hardware
                && gpu.caps.fp16_matrix
                && batch.len() - i >= 16
                && batch[i..i + 16].iter().enumerate().all(next)
            {
                runs.push(i as u32);
                i += 16;
            } else {
                singles.push(i as u32);
                i += 1;
            }
        }
        entries.extend(runs.iter().chain(&singles).map(|&i| [i, 0, 0, 0, 0, 0, 0, 0]));
        entries.extend((0..batch.len() as u32).chain(groups.iter().copied()).map(|i| [i, 0, 0, 0, 0, 0, 0, 0]));
        self.tokens.bytes_mut()[..entries.len() * 32].copy_from_slice(bytemuck::cast_slice(&entries));

        let shape = Shape {
            tokens: batch.len(),
            runs: runs.len(),
            singles: singles.len(),
            seqs: if plan_rewindable { 0 } else { groups.len() },
            outputs: outputs as usize,
            long: singles.iter().any(|&i| batch[i as usize].pos as usize >= LONG),
            head: how == Try::Guess { more: true, head: true } || how == Try::Guess { more: false, head: true },
            loops,
            profiling: self.timer.is_some(),
        };
        if !self.recorded.contains_key(&shape) {
            if self.recorded.len() >= MAX_RECORDED {
                self.clear_recorded();
            }
            self.record(shape)?;
        }
        self.execute(shape, batch)?;
        let rec = &self.recorded[&shape];
        if let Some((pool, _)) = self.timer {
            let mut t = vec![0u64; rec.log.len() + 1];
            let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT;
            unsafe { self.gpu.dev.get_query_pool_results(pool, 0, &mut t, flags)? };
            for (s, t) in rec.log.iter().zip(t.windows(2)) {
                let e = self.profile.entry(format!("{s:?}")).or_default();
                e.0 += 1;
                e.1 += t[1].saturating_sub(t[0]) as f64 * self.gpu.tick * 1e-9;
            }
        }
        let row = stride(self.plan.vocab) * 4;
        for i in 0..shape.outputs {
            let bytes = &self.readback.bytes()[i * row..][..self.plan.vocab * 4];
            let to = out.next().context("more results than were asked for")?;
            to.clear();
            to.extend_from_slice(bytemuck::cast_slice(bytes));
        }
        Ok(())
    }

    /// Runs recorded commands, fetching table rows from disk while the GPU works.
    fn execute(&mut self, shape: Shape, batch: &[Token]) -> Result<()> {
        if !self.tables.is_empty() {
            for t in batch {
                self.history[t.seq as usize][t.pos as usize] = t.id;
            }
        }
        let rec = &self.recorded[&shape];
        let base = self.arrived.1;
        self.start(&rec.cmds[..=rec.tables.len()], base)?;
        let mut result = Ok(());
        for &t in &rec.tables {
            let l = &self.plan.lookups[t];
            let mut rows = Vec::with_capacity(batch.len() * l.per_token);
            batch.iter().for_each(|t| l.rows(&self.history[t.seq as usize], t.pos as usize, &mut rows));
            let table = &mut self.tables[t];
            if result.is_ok() {
                result = if rows.len() == batch.len() * l.per_token {
                    table.reader.read(&rows, table.rows.bytes_mut())
                } else {
                    Err(anyhow::anyhow!("a row picker returned {} rows for {} tokens", rows.len(), batch.len()))
                };
            }
            // Signalled even after an error: the GPU is already waiting and must be let go.
            self.arrived.1 += 1;
            let info = vk::SemaphoreSignalInfo::default().semaphore(self.arrived.0).value(self.arrived.1);
            unsafe { self.gpu.dev.signal_semaphore(&info)? };
        }
        let upcoming = std::mem::take(&mut self.upcoming);
        if result.is_ok() && !upcoming.is_empty() {
            // The GPU is busy for a while yet. Failures don't matter: the rows are read again when needed.
            for t in &upcoming {
                self.history[t.seq as usize][t.pos as usize] = t.id;
            }
            for (l, table) in self.plan.lookups.iter().zip(&mut self.tables) {
                let mut rows = vec![];
                upcoming.iter().for_each(|t| l.rows(&self.history[t.seq as usize], t.pos as usize, &mut rows));
                let _ = table.reader.read(&rows, &mut vec![0; rows.len() * table.reader.row_bytes()]);
            }
        }
        self.wait()?;
        result
    }

    /// Announces tokens the step after next will process, such as the rest of a prompt, so that their
    /// table rows can be fetched during the next step. Does nothing for models without tables.
    pub fn expect(&mut self, tokens: &[Token]) {
        self.upcoming.clear();
        if !self.tables.is_empty() {
            let fits = |t: &&Token| (t.seq as usize) < self.opt.seqs && (t.pos as usize) < self.opt.ctx;
            self.upcoming.extend(tokens.iter().filter(fits));
        }
    }

    /// Rows found in memory and rows read from disk so far, for each lookup table.
    pub fn table_stats(&self) -> Vec<(u64, u64)> {
        self.tables.iter().map(|t| (t.reader.hits, t.reader.misses)).collect()
    }

    fn clear_recorded(&mut self) {
        for (_, r) in self.recorded.drain() {
            unsafe {
                self.gpu.dev.free_command_buffers(self.pool, &r.cmds);
                self.gpu.dev.destroy_descriptor_pool(r.descriptors, None);
            }
        }
    }

    /// Records the commands for one batch shape.
    fn record(&mut self, shape: Shape) -> Result<()> {
        // Resolved first so that a bad request leaves nothing half-recorded.
        let passes = self.plan.sections.iter().map(|s| s.loops.resolve(shape.loops)).collect::<Result<Vec<_>>>()?;
        let dev = self.gpu.dev.clone();
        let rec = unsafe {
            let cost = |s: &Section| self.plan.ops[s.ops.clone()].iter().map(dispatches).sum::<usize>();
            let runs: usize = self.plan.sections.iter().zip(&passes).map(|(s, n)| cost(s) * n).sum();
            let head = self.plan.head.iter().map(|h| cost(&Section { ops: h.ops.clone(), loops: Loops::ONCE }) + 1);
            let runs = runs + head.sum::<usize>();
            let sets = runs as u32;
            let ty = vk::DescriptorType::STORAGE_BUFFER;
            let size = [vk::DescriptorPoolSize { ty, descriptor_count: sets * BINDINGS as u32 }];
            let info = vk::DescriptorPoolCreateInfo::default().max_sets(sets).pool_sizes(&size);
            let descriptors = dev.create_descriptor_pool(&info, None)?;
            let parts = 1 + self.tables.len() as u32;
            let info = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(parts);
            Recorded { cmds: dev.allocate_command_buffers(&info)?, tables: vec![], descriptors, log: vec![] }
        };
        let (cmds, descriptors) = (rec.cmds.clone(), rec.descriptors);
        // Stored before recording, so an error part-way still frees it.
        self.recorded.insert(shape, rec);
        match self.record_ops(shape, &passes, &cmds, descriptors) {
            Ok((log, tables)) => {
                let r = self.recorded.get_mut(&shape).unwrap();
                (r.log, r.tables) = (log, tables);
                Ok(())
            }
            Err(e) => {
                self.clear_recorded();
                Err(e)
            }
        }
    }

    fn record_ops(
        &mut self,
        shape: Shape,
        passes: &[usize],
        cmds: &[vk::CommandBuffer],
        descriptors: vk::DescriptorPool,
    ) -> Result<(Vec<Shader>, Vec<usize>)> {
        let (cmd, later) = (cmds[0], &cmds[1..]);
        let GpuModel {
            gpu,
            plan,
            opt,
            weights,
            slots,
            kv,
            ropes,
            quant,
            moe,
            tables,
            pipelines,
            expert_caches,
            scratch,
            chosen,
            ..
        } = self;
        let dev = &gpu.dev;
        unsafe { dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())? };
        full_barrier(dev, cmd);
        // Offsets and lengths of the token lists written by `step`.
        let listed = shape.runs + shape.singles;
        let lists = [(shape.tokens, shape.runs), (shape.tokens + shape.runs, shape.singles)];
        let all = (shape.tokens + listed, shape.tokens);
        let sequences = (all.0 + all.1, shape.seqs);
        let mut r = Recorder {
            gpu,
            pipelines,
            cmd,
            descriptors,
            timer: self.timer,
            log: vec![],
            reads: vec![],
            writes: vec![],
            used: HashMap::new(),
            copied: false,
            always_full: opt.full_waits || !scratch.is_empty(),
            later: later.to_vec().into_iter(),
            tables: vec![],
        };
        if let Some((pool, size)) = self.timer {
            unsafe {
                dev.cmd_reset_query_pool(cmd, pool, 0, size);
                dev.cmd_write_timestamp(cmd, vk::PipelineStageFlags::COMPUTE_SHADER, pool, 0);
            }
        }
        let tokens: Bind = (self.tokens.raw, 0);
        let slot = |v: Value| -> Bind { (slots[plan.slots[v.0]].raw, 0) };
        let width = |v: Value| plan.widths[v.0];
        let whole = |t: Tensor| -> Bind { (weights[t.0].buffer.raw, 0) };
        let scales = |t: Tensor| -> Bind { (weights[t.0].buffer.raw, weights[t.0].scales) };
        let exact = plan.exact_outputs();
        let mut n = shape.tokens;
        // Which slot the converted input currently mirrors, and whether in 16 bits instead of 8.
        let mut mirrored: Option<(usize, bool)> = None;
        let mut next_scratch = 0;
        let may_round = match opt.precision {
            Precision::Auto => plan.rewindable(),
            p => p == Precision::Fast,
        };

        // Operations with their pass. After the model itself comes the upkeep of its guessing head, if that is in use.
        let head = plan.head.as_ref().filter(|_| opt.guesses);
        let mut todo: Vec<(usize, usize)> = vec![];
        if shape.head {
            todo.extend(head.context("there is no guessing head")?.ops.clone().map(|i| (i, 0)));
        } else {
            for (s, &passes) in plan.sections.iter().zip(passes) {
                (0..passes).for_each(|pass| todo.extend(s.ops.clone().map(|i| (i, pass))));
            }
        }
        let model_ops = todo.len();
        if head.is_some() && !shape.head {
            todo.extend(plan.head_upkeep().into_iter().map(|i| (i, 0)));
        }
        let results = |r: &mut Recorder, from: Value| {
            if shape.outputs > 0 {
                let region = [vk::BufferCopy::default().size((shape.outputs * stride(plan.vocab) * 4) as u64)];
                r.barrier();
                unsafe { dev.cmd_copy_buffer(r.cmd, slot(from).0, self.readback.raw, &region) };
                r.barrier();
            }
        };
        for (at, &(i, pass)) in todo.iter().enumerate() {
            {
                {
                    let op = &plan.ops[i];
                    let upkeep = at >= model_ops;
                    if at == model_ops {
                        results(&mut r, plan.logits);
                        (n, mirrored) = (shape.tokens, None);
                    }
                    if n == 0 {
                        continue; // nothing after `Outputs` to compute
                    }
                    let y = slot(op.out());
                    let (w, st) = (width(op.out()), stride(width(op.out())) as u32);
                    let per4 = w.div_ceil(4).div_ceil(64); // workgroups per row at 64 x vec4
                    let map = |r: &mut Recorder, func: u32, a: Value, b: Bind, bst: u32, by: f32| {
                        r.run(Shader::Map, false, &[func], &[slot(a), b, y], &[w as u32, st, bst, f(by)], per4, n)
                    };
                    match op {
                        Op::Lookup { lookup, .. } => {
                            let d = plan.tensors[plan.lookups[*lookup].table.0].cols;
                            // Later passes of a loop find the rows already there.
                            if !r.tables.contains(lookup) {
                                r.next_part(*lookup)?;
                            }
                            let words = tables[*lookup].reader.row_bytes() / 4;
                            let push = [w as u32, st, d as u32, words as u32];
                            r.run(Shader::Lookup, false, &[], &[(tables[*lookup].rows.raw, 0), y], &push, per4, n)?;
                        }
                        Op::GroupDot { a, b, .. } => {
                            let push = [(width(*a) / w) as u32, stride(width(*a)) as u32, st];
                            r.run(Shader::GroupDot, false, &[], &[slot(*a), slot(*b), y], &push, w, n)?;
                        }
                        Op::Gate { gates, x, .. } => {
                            let g = width(*gates);
                            let push = [w as u32, g as u32, st, stride(g) as u32, st, 2];
                            r.run(Shader::Spread, false, &[], &[slot(*gates), slot(*x), y], &push, per4, n)?;
                        }
                        Op::Merge { x, .. } => {
                            let parts = width(*x) / w;
                            let push = [w as u32, st, stride(width(*x)) as u32, parts as u32];
                            r.run(Shader::Merge, false, &[], &[slot(*x), y], &push, per4, n)?;
                        }
                        Op::Spread { gates, x, .. } => {
                            let (g, v) = (gates.map_or(4, width), width(*x));
                            let plain = gates.is_none() as u32;
                            let gates = gates.unwrap_or(*x);
                            let push = [w as u32, v as u32, stride(v) as u32, stride(g) as u32, st, plain];
                            r.run(Shader::Spread, false, &[], &[slot(gates), slot(*x), y], &push, per4, n)?;
                        }
                        Op::Conv { x, kernel, dilation, state, .. } => {
                            let (cache, base) = ((kv[*state].0.raw, 0), (pass * opt.seqs) as u32);
                            let (k, wide) = (plan.tensors[kernel.0].cols, conv_bytes(plan) == 4);
                            let keep = conv_keep(plan, (k - 1) * dilation, opt) as u32;
                            let push = [w as u32, st, k as u32, *dilation as u32, keep, base];
                            let binds = [cache, whole(*kernel), tokens, slot(*x), y];
                            r.run(Shader::Conv, wide, &[], &binds, &push, per4, n)?;
                            let push = [w as u32, st, keep, base];
                            r.run(Shader::ConvKeep, wide, &[], &[slot(*x), tokens, cache], &push, per4, n)?;
                        }
                        Op::Previous { x, state, .. } => {
                            let (cache, wide) = ((kv[*state].0.raw, 0), conv_bytes(plan) == 4);
                            let push = [w as u32, st, LATEST as u32, 0, shape.head as u32];
                            r.run(Shader::Previous, wide, &[], &[slot(*x), tokens, cache, y], &push, per4, n)?;
                            if !shape.head {
                                let binds = [slot(*x), tokens, cache];
                                r.run(Shader::ConvKeep, wide, &[], &binds, &push[..4], per4, n)?;
                            }
                        }
                        Op::Slice { x, group, start, len, .. } => {
                            let push = [w, stride(w), stride(width(*x)), *group, *start, *len].map(|v| v as u32);
                            r.run(Shader::Slice, false, &[], &[slot(*x), y], &push, per4, n)?;
                        }
                        Op::DeltaNet { q, k, v, beta, decay, state, spec, .. } => {
                            let (list, count) = sequences;
                            let push = [
                                stride(width(*q)),
                                stride(width(*k)),
                                stride(width(*v)),
                                stride(width(*beta)),
                                stride(width(*decay)),
                                stride(w),
                                spec.value_heads,
                                spec.value_heads / spec.key_heads,
                                spec.value_dim,
                                pass * opt.seqs,
                                list,
                                state_copies(opt),
                            ];
                            let [q, k, v, beta, decay] = [q, k, v, beta, decay].map(|x| slot(*x));
                            let binds = [q, k, v, beta, decay, tokens, (kv[*state].0.raw, 0), y];
                            let groups = spec.value_heads * spec.value_dim.div_ceil(64);
                            let dk = [spec.key_dim as u32, spec.updates as u32];
                            r.run(Shader::DeltaNet, false, &dk, &binds, &push.map(|v| v as u32), groups, count)?;
                        }
                        Op::Embed { table, .. } => {
                            let q4 = weights[table.0].format == Format::Q4;
                            let binds = [whole(*table), scales(*table), tokens, y];
                            r.run(Shader::Embed, q4, &[], &binds, &[w as u32, st], per4, n)?;
                        }
                        Op::Linear { x, w: t, .. } => {
                            let q4 = weights[t.0].format == Format::Q4;
                            let (k, rows) = (width(*x), w.next_multiple_of(64));
                            let xst = stride(k) as u32;
                            let tiles = n.div_ceil(16);
                            let how = Multiply::choose(gpu, opt, may_round && !exact.contains(&op.out()));
                            // For one token, reading over the bus as it goes is as fast as copying. For more, the
                            // weights would cross it several times.
                            let (wb, sb) = if weights[t.0].spilled && n > 1 {
                                let from = &weights[t.0];
                                let to = &scratch[next_scratch];
                                next_scratch ^= 1;
                                r.copy(&from.buffer, to, from.buffer.size);
                                ((to.raw, 0), (to.raw, from.scales))
                            } else {
                                (whole(*t), scales(*t))
                            };
                            let q = [(quant.0.raw, 0), (quant.1.raw, 0)];
                            if n <= FEW {
                                let binds = [wb, sb, slot(*x), y];
                                let spec = [8, 16, n as u32];
                                r.run(Shader::Matvec, q4, &spec, &binds, &[k as u32, st, xst], rows / 16, 1)?;
                                continue;
                            }
                            // q, k and v share one conversion of their input.
                            let half = how == Multiply::Half;
                            if how != Multiply::Plain && mirrored != Some((plan.slots[x.0], half)) {
                                let convert = if half { Shader::ToHalf } else { Shader::Quantize };
                                let binds = &[slot(*x), q[0], q[1]][..if half { 2 } else { 3 }];
                                r.run(convert, false, &[], binds, &[k as u32, xst], (k / 32).div_ceil(64), n)?;
                                mirrored = Some((plan.slots[x.0], half));
                            }
                            let tt = tiles.min(4);
                            // With few tokens, smaller workgroups, or there are too few to keep the GPU busy.
                            let rt = if tt < 4 { 2 } else { 4 };
                            let (shader, spec) = match how {
                                Multiply::Int8(depth) => (Shader::MatmulInt8, vec![tt as u32, rt as u32, depth]),
                                Multiply::Half => (Shader::MatmulHalf, vec![tt as u32, rt as u32]),
                                Multiply::Dot => (Shader::MatmulDot, vec![]),
                                Multiply::Plain => (Shader::MatmulPlain, vec![]),
                            };
                            let across = if how.rows() == 64 { tiles.div_ceil(tt) } else { tiles };
                            if how == Multiply::Plain {
                                let binds = [wb, sb, slot(*x), y];
                                r.run(shader, q4, &spec, &binds, &[k as u32, st, xst, 0], rows / 16, across)?;
                            } else {
                                let binds = [wb, sb, q[0], y, q[1]];
                                r.run(
                                    shader,
                                    q4,
                                    &spec,
                                    &binds,
                                    &[k as u32, st, 0],
                                    rows / if how.rows() == 64 { rt * 16 } else { 16 },
                                    across,
                                )?;
                            }
                        }
                        Op::RmsNorm { x, scale, group, eps, .. } => {
                            let push = [*group as u32, st, scale.map_or(0, |s| plan.tensors[s.0].cols) as u32, f(*eps)];
                            let binds = [slot(*x), scale.map_or(slot(*x), whole), y];
                            r.run(Shader::RmsNorm, false, &[], &binds, &push, w / group, n)?;
                        }
                        Op::Moe { x, scores, gate, up, down, spec, .. } => {
                            let m = moe.as_ref().unwrap();
                            let all = |b: &Buffer| -> Bind { (b.raw, 0) };
                            let (k, h, hst) = (spec.top_k as u32, spec.hidden, stride(spec.hidden) as u32);
                            let how = Multiply::choose(gpu, opt, may_round);
                            r.fill(&m.meta, 0);
                            r.fill(&m.source, NONE);
                            let flag = |b: bool| b as u32;
                            let push = [
                                spec.experts as u32,
                                stride(spec.experts) as u32,
                                k,
                                flag(spec.score == Score::Sigmoid),
                                flag(spec.normalize),
                            ];
                            r.run(
                                Shader::MoeRoute,
                                false,
                                &[],
                                &[slot(*scores), all(&m.pairs), all(&m.meta)],
                                &push,
                                n,
                                1,
                            )?;

                            // Sizes of the dispatches below, in the order they are numbered there.
                            let rows = |w: usize| (w.next_multiple_of(64) / how.rows()) as u32;
                            let (vec4s, quants) =
                                (|w: usize| w.div_ceil(256) as u32, |w: usize| w.div_ceil(2048) as u32);
                            let by_slot = 0b011011;
                            let push = [
                                spec.experts as u32,
                                by_slot,
                                vec4s(w),
                                quants(w),
                                rows(h),
                                vec4s(h),
                                quants(h),
                                rows(w),
                            ];
                            r.run(Shader::MoeGroup, false, &[], &[all(&m.meta), all(&m.tiles)], &push, 1, 1)?;
                            let size = |i: u64| Groups::Indirect(m.meta.raw, i * 16);

                            let pairs = n * spec.top_k;
                            let binds = [all(&m.pairs), all(&m.meta), all(&m.source)];
                            r.run(Shader::MoeAssign, false, &[], &binds, &[pairs as u32, k], pairs.div_ceil(64), 1)?;
                            let binds = [slot(*x), all(&m.source), all(&m.a)];
                            r.run_groups(Shader::MoeGather, false, &[], &binds, &[w as u32, st], size(0))?;

                            // Experts kept in system memory: find or make room for the ones needed.
                            let cache = expert_caches.get(&gate.0);
                            if let Some(cache) = cache {
                                let parts = |t: &Tensor| {
                                    let (far, ints) = weights[t.0].experts.as_ref().unwrap();
                                    let count = spec.experts as u64;
                                    // Not the buffer's size, which is rounded up.
                                    let bytes =
                                        weights[t.0].format.total_bytes(plan.tensors[t.0].rows, plan.tensors[t.0].cols);
                                    (far, *ints, [ints / count, (bytes as u64 - ints) / count])
                                };
                                let units = |b: u64| b.div_ceil(4096) as u32;
                                let ([gi, gs], [di, ds]) = (parts(gate).2, parts(down).2);
                                let own = weights[gate.0].scales / gi;
                                let push =
                                    [spec.experts as u32, own as u32, units(gi), units(gs), units(di), units(ds)];
                                let binds = [all(&m.meta), all(&m.tiles), all(cache), all(&m.fetch)];
                                r.run(Shader::MoeCache, false, &[], &binds, &push, 1, 1)?;
                                for (t, args) in [(gate, 6), (up, 6), (down, 8)] {
                                    let (far, ints, sizes) = parts(t);
                                    let near = &weights[t.0];
                                    let regions = [(0, 0), (ints, near.scales)];
                                    for (k, (from, to)) in regions.into_iter().enumerate() {
                                        let binds = [(far.raw, from), all(&m.fetch), (near.buffer.raw, to)];
                                        let push = [(sizes[k] / 16) as u32];
                                        r.run_groups(
                                            Shader::MoeFetch,
                                            false,
                                            &[],
                                            &binds,
                                            &push,
                                            size(args + k as u64),
                                        )?;
                                    }
                                }
                            }

                            let q = [all(&quant.0), all(&quant.1)];
                            // One projection of every slot by its own expert.
                            let project =
                                |r: &mut Recorder, t: Tensor, x: &Buffer, y: &Buffer, ks: usize, out: u32, i: u64| {
                                    let q4 = weights[t.0].format == Format::Q4;
                                    let step = plan.tensors[t.0].stack_step() as u32;
                                    let (kind, spec, input) = match how {
                                        Multiply::Int8(depth) => (Shader::MoeInt8, vec![1, 4, depth], q[0]),
                                        Multiply::Half => (Shader::MoeHalf, vec![1, 4], q[0]),
                                        Multiply::Dot => (Shader::MoeDot, vec![], q[0]),
                                        Multiply::Plain => (Shader::MoePlain, vec![], all(x)),
                                    };
                                    let mut binds = vec![whole(t), scales(t), input, all(y), q[1], all(&m.tiles)];
                                    let mut kind = kind;
                                    if let Some((far, scales)) = &weights[t.0].experts {
                                        binds.extend([(far.raw, 0), (far.raw, *scales)]);
                                        kind = match kind {
                                            Shader::MoeInt8 => Shader::SpillInt8,
                                            Shader::MoeHalf => Shader::SpillHalf,
                                            Shader::MoeDot => Shader::SpillDot,
                                            _ => Shader::SpillPlain,
                                        };
                                    }
                                    let push = if how != Multiply::Plain {
                                        vec![ks as u32, out, step]
                                    } else {
                                        vec![ks as u32, out, stride(ks) as u32, step]
                                    };
                                    r.run_groups(kind, q4, &spec, &binds, &push, size(i))
                                };
                            let convert = |r: &mut Recorder, x: &Buffer, k: usize, i: u64| {
                                let push = [k as u32, stride(k) as u32];
                                match how {
                                    Multiply::Plain => Ok(()),
                                    Multiply::Half => {
                                        r.run_groups(Shader::ToHalf, false, &[], &[all(x), q[0]], &push, size(i))
                                    }
                                    _ => r.run_groups(
                                        Shader::Quantize,
                                        false,
                                        &[],
                                        &[all(x), q[0], q[1]],
                                        &push,
                                        size(i),
                                    ),
                                }
                            };
                            convert(&mut r, &m.a, w, 1)?;
                            project(&mut r, *gate, &m.a, &m.b, w, hst, 2)?;
                            project(&mut r, *up, &m.a, &m.c, w, hst, 2)?;
                            let push = [h as u32, hst, hst, 0];
                            let (b, c) = (all(&m.b), all(&m.c));
                            r.run_groups(Shader::Map, false, &[unary(spec.f)], &[b, b, b], &push, size(3))?;
                            r.run_groups(Shader::Map, false, &[binary(Binary::Mul)], &[b, c, b], &push, size(3))?;
                            convert(&mut r, &m.b, h, 4)?;
                            project(&mut r, *down, &m.b, &m.c, h, st, 5)?;
                            mirrored = None;
                            r.run(Shader::MoeScatter, false, &[], &[c, all(&m.pairs), y], &[w as u32, st, k], per4, n)?;
                        }
                        Op::Rope { x, head_dim, dims, pairs, theta, .. } => {
                            let table = (ropes[&(*dims, theta.to_bits())].raw, 0);
                            let push = [w as u32, st, *head_dim as u32, *dims as u32, *pairs as u32];
                            r.run(Shader::Rope, false, &[], &[slot(*x), table, tokens, y], &push, w.div_ceil(64), n)?;
                        }
                        Op::Attention { q, k, v, state, spec, index, skip_first, .. } => {
                            let (ck, cv) = &kv[*state];
                            let kw = width(*k);
                            let (kh, d) = (spec.kv_heads as u32, spec.head_dim as u32);
                            let (ctx, base) = (cache_len(opt.ctx) as u32, (pass * opt.seqs) as u32);
                            let kv8 = in_8_bits(opt.kv8, spec.head_dim);
                            let heads = plan.states[*state].copies * opt.seqs * spec.kv_heads;
                            let scales = scales_at(heads, opt.ctx, spec.head_dim);
                            for (x, cache) in [(k, ck), (v, cv)] {
                                let push = [kw as u32, stride(kw) as u32, kh, d, ctx, base];
                                let mut binds = vec![slot(*x), tokens, (cache.raw, 0)];
                                let mut groups = kw / 4;
                                if kv8 {
                                    binds.push((cache.raw, scales));
                                    groups = spec.kv_heads * spec.head_dim.div_ceil(32);
                                }
                                r.run(Shader::CacheWrite, kv8, &[], &binds, &push, groups.div_ceil(64), n)?;
                            }
                            if upkeep && !wanted_later(plan, &todo[at + 1..], op.out()) {
                                continue;
                            }
                            let mut binds = vec![slot(*q), (ck.raw, 0), (cv.raw, 0), tokens, y];
                            let (mut each, mut top, mut block) = (0, 0, 0);
                            if let Some(i) = index {
                                let keep = index_len(opt.ctx, i.block);
                                let blocks = (keep / i.block).next_multiple_of(32);
                                (block, top) = (i.block as u32, i.top.min(blocks) as u32);
                                each = 1 + top + blocks as u32 / 32;
                                let (keys, means) = &kv[i.state];
                                let (keys, means) = ((keys.raw, 0), (means.raw, 0));
                                let (d, dst, keep) = (i.dim as u32, stride(i.dim) as u32, keep as u32);
                                let push = [d, dst, keep, base];
                                let groups = (i.dim / 4).div_ceil(64);
                                r.run(Shader::ConvKeep, true, &[], &[slot(i.k), tokens, keys], &push, groups, n)?;
                                let table = (ropes[&(i.rotary_dims, i.theta.to_bits())].raw, 0);
                                let push = [d, block, keep, base, i.rotary_dims as u32, f(i.eps)];
                                r.run(
                                    Shader::IndexBlock,
                                    false,
                                    &[],
                                    &[keys, whole(i.scale), table, tokens, means],
                                    &push,
                                    n,
                                    1,
                                )?;
                                let (chosen, scores) = chosen.as_ref().unwrap();
                                let (chosen, scores) = ((chosen.raw, 0), (scores.raw, 0));
                                let stride = stride(width(i.q)) as u32;
                                let push = [block, keep, base, i.heads as u32, stride, blocks as u32, n as u32];
                                let inputs = [slot(i.q), means, tokens, scores];
                                r.run(
                                    Shader::IndexScore,
                                    false,
                                    &[d / 4],
                                    &inputs,
                                    &push,
                                    blocks.div_ceil(64),
                                    n.div_ceil(16),
                                )?;
                                let most = [blocks as u32];
                                r.run(
                                    Shader::IndexSelect,
                                    false,
                                    &most,
                                    &[scores, tokens, chosen],
                                    &[block, top],
                                    n,
                                    1,
                                )?;
                                binds.push(chosen);
                            } else {
                                binds.push(tokens); // unused, but the shader names it
                            }
                            if kv8 {
                                binds.extend([(ck.raw, scales), (cv.raw, scales)]);
                            }
                            // Heads that don't divide into 16s can't use the matrix version.
                            let kinds = if d % 16 == 0 {
                                [(Shader::AttentionCoop, lists[0]), (Shader::Attention, lists[1])]
                            } else {
                                [(Shader::AttentionCoop, (0, 0)), (Shader::Attention, all)]
                            };
                            for (shader, (list, count)) in kinds {
                                if count > 0 {
                                    let mut push = [
                                        st,
                                        spec.heads as u32,
                                        kh,
                                        ctx,
                                        base,
                                        list as u32,
                                        f(spec.scale),
                                        each,
                                        top,
                                        spec.window.unwrap_or(0) as u32,
                                        1,
                                        *skip_first as u32,
                                    ];
                                    let group = attention_group(gpu, d);
                                    let pair = heads_together(gpu, spec.heads / spec.kv_heads, d);
                                    let far = shape.long && spec.window.is_none_or(|w| w >= LONG);
                                    let splits = match shader {
                                        Shader::Attention if far => {
                                            (SPLIT_GROUPS / (spec.heads / pair * count)).clamp(1, 16)
                                        }
                                        _ => 1,
                                    };
                                    let single = shader == Shader::Attention && splits == 1;
                                    let together = if single { 1 } else { pair };
                                    let groups = spec.heads / together;
                                    let spec_const = match shader {
                                        Shader::AttentionCoop => [d, group, block, 32 * together as u32],
                                        _ => [d, group, block, together as u32],
                                    };
                                    if splits > 1 {
                                        push[10] = splits as u32;
                                        let mut binds = binds.clone();
                                        binds[4] = (self.parts.raw, 0);
                                        r.run(shader, kv8, &spec_const, &binds, &push, groups * splits, count)?;
                                        let push = [st, spec.heads as u32, list as u32, splits as u32];
                                        let binds = [(self.parts.raw, 0), tokens, y];
                                        r.run(Shader::AttentionJoin, false, &[d], &binds, &push, spec.heads, count)?;
                                    } else {
                                        r.run(shader, kv8, &spec_const, &binds, &push, groups, count)?;
                                    }
                                }
                            }
                        }
                        Op::Unary { f, x, .. } => {
                            map(&mut r, unary(*f), *x, slot(*x), st, 0.0)?;
                        }
                        Op::Scale { x, by, .. } => map(&mut r, 5, *x, slot(*x), st, *by)?,
                        Op::Binary { f, a, b, .. } => map(&mut r, binary(*f), *a, slot(*b), st, 0.0)?,
                        Op::VectorOp { f, x, t, pick, .. } => {
                            let (buffer, start) = whole(*t);
                            let row = pick.row(shape.loops, pass)? * w * 4;
                            map(&mut r, binary(*f), *x, (buffer, start + row as u64), 0, 0.0)?
                        }
                        Op::Outputs { x, .. } => {
                            r.run(Shader::Gather, false, &[], &[slot(*x), tokens, y], &[w as u32, st], per4, n)?;
                            n = shape.outputs;
                        }
                    }
                    if mirrored.is_some_and(|m| m.0 == plan.slots[op.out().0]) {
                        mirrored = None;
                    }
                }
            }
        }
        if shape.head {
            let h = head.context("there is no guessing head")?;
            results(&mut r, h.logits);
            // The next guess goes on from the head's own state.
            let w = width(h.carry);
            let push = [w as u32, stride(w) as u32, LATEST as u32, 0];
            let binds = [slot(h.carry), tokens, (kv[h.state].0.raw, 0)];
            r.run(Shader::ConvKeep, conv_bytes(plan) == 4, &[], &binds, &push, (w / 4).div_ceil(64), shape.tokens)?;
        } else if model_ops == todo.len() {
            results(&mut r, plan.logits);
        }
        unsafe { dev.end_command_buffer(r.cmd)? };
        Ok((r.log, r.tables))
    }
}

/// Whether any of these operations uses a value.
fn wanted_later(plan: &Plan, todo: &[(usize, usize)], v: Value) -> bool {
    todo.iter().any(|&(i, _)| plan.ops[i].inputs().contains(&v))
}

/// Splits regions into groups that each fit in the staging buffer. Adds the position within it.
#[allow(clippy::type_complexity)]
fn chunks(regions: &[(vk::Buffer, u64, u64)]) -> Vec<(Vec<(vk::Buffer, u64, u64, u64)>, u64)> {
    let mut out = vec![];
    let (mut group, mut used) = (vec![], 0);
    for &(buffer, mut offset, mut size) in regions {
        while size > 0 {
            let n = size.min(STAGING - used);
            group.push((buffer, offset, used, n));
            (offset, size, used) = (offset + n, size - n, used + n);
            if used == STAGING {
                out.push((std::mem::take(&mut group), used));
                used = 0;
            }
        }
    }
    if used > 0 {
        out.push((group, used));
    }
    out
}

fn unary(f: Unary) -> u32 {
    match f {
        Unary::Copy => 0,
        Unary::Silu => 1,
        Unary::Gelu => 2,
        Unary::GeluTanh => 3,
        Unary::Relu => 4,
        Unary::Sigmoid => 8,
        Unary::Tanh => 9,
        Unary::SignedSqrt => 10,
        Unary::Softplus => 11,
    }
}

fn binary(f: Binary) -> u32 {
    match f {
        Binary::Add => 6,
        Binary::Mul => 7,
    }
}

impl Drop for GpuModel {
    fn drop(&mut self) {
        let dev = self.gpu.dev.clone();
        unsafe {
            // Every submission is waited for, so nothing is still running.
            self.clear_recorded();
            for &p in self.pipelines.values() {
                dev.destroy_pipeline(p, None);
            }
            if let Some((pool, _)) = self.timer {
                dev.destroy_query_pool(pool, None);
            }
            dev.destroy_semaphore(self.arrived.0, None);
            dev.destroy_fence(self.fence, None);
            dev.destroy_command_pool(self.pool, None);
        }
    }
}
