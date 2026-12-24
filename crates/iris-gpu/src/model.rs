//! Loads a model into VRAM and runs batches of tokens through its plan.
use crate::device::{BINDINGS, Buffer, Gpu};
use anyhow::{Result, ensure};
use ash::vk;
use iris_model::{Binary, Op, Plan, Tensor, TensorKind, Token, Unary, Value};
use iris_store::{Format, Store};
use std::{
    collections::{BTreeMap, HashMap},
    sync::Arc,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// Rounds layer inputs to 8 bits when processing several tokens at once.
    Fast,
    /// Keeps layer inputs in floating point. Much slower for prompts.
    Exact,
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
    /// Use cooperative matrices where the GPU has them. Turned off to test the fallback.
    pub matrix_hardware: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options { seqs: 1, ctx: 4096, batch: 256, precision: Precision::Fast, matrix_hardware: true }
    }
}

/// Most logit rows returned by one step.
const MAX_OUTPUTS: usize = 64;
const STAGING: u64 = 64 << 20;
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
    MatmulDot,
    MatmulPlain,
    Map,
    RmsNorm,
    Rope,
    CacheWrite,
    Attention,
    AttentionCoop,
    Gather,
    Quantize,
}

impl Shader {
    /// Bindings this shader writes; it only reads the rest.
    fn writes(self) -> &'static [usize] {
        match self {
            Shader::Embed
            | Shader::Matvec
            | Shader::MatmulInt8
            | Shader::MatmulDot
            | Shader::MatmulPlain
            | Shader::Rope => &[3],
            Shader::Map | Shader::RmsNorm | Shader::CacheWrite | Shader::Gather => &[2],
            Shader::Attention | Shader::AttentionCoop => &[4],
            Shader::Quantize => &[1, 2],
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
            (Shader::MatmulDot, false) => spv!("matmul_dot8"),
            (Shader::MatmulDot, true) => spv!("matmul_dot4"),
            (Shader::MatmulPlain, false) => spv!("matmul_plain8"),
            (Shader::MatmulPlain, true) => spv!("matmul_plain4"),
            (Shader::Map, _) => spv!("map"),
            (Shader::RmsNorm, _) => spv!("rms_norm"),
            (Shader::Rope, _) => spv!("rope"),
            (Shader::CacheWrite, _) => spv!("cache_write"),
            (Shader::Attention, _) => spv!("attention"),
            (Shader::AttentionCoop, _) => spv!("attention_coop"),
            (Shader::Gather, _) => spv!("gather"),
            (Shader::Quantize, _) => spv!("quantize"),
        }
    }
}

/// Buffer and byte offset to bind.
type Bind = (vk::Buffer, u64);
type PipelineKey = (Shader, bool, Vec<u32>);

struct Weights {
    buffer: Buffer,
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

/// Everything a step's commands depend on. Token ids, sequences and positions are read from a
/// buffer instead, so they can change without recording again.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Shape {
    tokens: usize,
    runs: usize,
    singles: usize,
    outputs: usize,
    loops: Option<usize>,
    profiling: bool,
}

struct Recorded {
    cmd: vk::CommandBuffer,
    descriptors: vk::DescriptorPool,
    /// Shaders in the order they run.
    log: Vec<Shader>,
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

/// Workgroup size for single-token attention: larger spreads long caches over more of the GPU.
fn attention_group(gpu: &Gpu, head_dim: u32) -> u32 {
    let shared = |l: u32| l * (8 + 1 + 2) * 4 + l * 2 * head_dim.div_ceil(64) * 16;
    [256, 128].into_iter().find(|&l| l <= gpu.caps.max_group && shared(l) <= gpu.caps.max_shared).unwrap_or(64)
}

fn f(v: f32) -> u32 {
    v.to_bits()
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
    /// Buffers read and written since the last barrier.
    reads: Vec<vk::Buffer>,
    writes: Vec<vk::Buffer>,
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
        assert!(binds.len() <= BINDINGS && push.len() <= 16);
        let key = (s, q4, spec.to_vec());
        let pipe = match self.pipelines.get(&key) {
            Some(&p) => p,
            None => {
                let p = self.gpu.pipeline(s.code(q4), spec, matches!(s, Shader::MatmulInt8 | Shader::AttentionCoop))?;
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
        // While profiling, kernels run one at a time so each can be timed.
        if clash || self.timer.is_some() {
            self.barrier();
        }
        for (i, (b, _)) in binds.iter().enumerate() {
            if writes.contains(&i) { self.writes.push(*b) } else { self.reads.push(*b) }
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
            dev.cmd_dispatch(self.cmd, x as u32, y as u32, 1);
        }
        if let Some((pool, size)) = self.timer {
            self.barrier();
            self.log.push(s);
            assert!((self.log.len() as u32) < size);
            let at = vk::PipelineStageFlags::COMPUTE_SHADER;
            unsafe { dev.cmd_write_timestamp(self.cmd, at, pool, self.log.len() as u32) };
        }
        Ok(())
    }

    fn barrier(&mut self) {
        self.reads.clear();
        self.writes.clear();
        use vk::{AccessFlags as A, PipelineStageFlags as S};
        let b = [vk::MemoryBarrier::default()
            .src_access_mask(A::SHADER_WRITE | A::TRANSFER_WRITE)
            .dst_access_mask(A::SHADER_READ | A::SHADER_WRITE | A::TRANSFER_READ | A::HOST_READ)];
        let (from, to) = (S::COMPUTE_SHADER | S::TRANSFER, S::COMPUTE_SHADER | S::TRANSFER | S::HOST);
        unsafe { self.gpu.dev.cmd_pipeline_barrier(self.cmd, from, to, vk::DependencyFlags::empty(), &b, &[], &[]) }
    }
}

impl GpuModel {
    pub fn load(gpu: &Arc<Gpu>, plan: Plan, store: &Store, opt: Options) -> Result<GpuModel> {
        ensure!(opt.seqs > 0 && opt.ctx > 0 && opt.batch > 0, "seqs, ctx and batch must be at least 1");
        let batch = opt.batch.next_multiple_of(64);
        let opt = Options { batch, ..opt };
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
                let n = s.copies * opt.seqs * cache_len(opt.ctx) * s.kv_heads * s.head_dim * 2;
                Ok((buf(n)?, buf(n)?))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut widest = 32;
        for op in &plan.ops {
            if let Op::Linear { x, .. } = op {
                widest = widest.max(plan.widths[x.0]);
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
        let mut m = GpuModel {
            gpu: gpu.clone(),
            weights: vec![],
            slots,
            kv,
            ropes: HashMap::new(),
            quant: (buf(batch * widest)?, buf(batch * widest / 32 * 2)?),
            tokens: Buffer::new(gpu, (batch * 48) as u64, true)?,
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
        m.load_weights(store)?;
        m.make_rope_tables()?;
        Ok(m)
    }

    fn load_weights(&mut self, store: &Store) -> Result<()> {
        let mut staging = Buffer::new(&self.gpu, STAGING, true)?;
        for t in &self.plan.tensors {
            let e = store.get(&t.name)?;
            let shape = (e.rows, e.cols) == (t.rows, t.cols);
            ensure!(shape, "{} is {}x{}, the plan expects {}x{}", t.name, e.rows, e.cols, t.rows, t.cols);
            ensure!((e.format == Format::F32) == (t.kind == TensorKind::Vector), "{} has the wrong format", t.name);
            let buffer = Buffer::new(&self.gpu, e.bytes, false)?;
            let mut at = 0;
            while at < e.bytes {
                let n = (e.bytes - at).min(STAGING);
                store.read_into(e, at, &mut staging.bytes_mut()[..n as usize])?;
                let region = [vk::BufferCopy { src_offset: 0, dst_offset: at, size: n }];
                self.submit(|dev, cmd| unsafe { dev.cmd_copy_buffer(cmd, staging.raw, buffer.raw, &region) })?;
                at += n;
            }
            self.weights.push(Weights { buffer, format: e.format, scales: e.format.int_bytes(e.rows, e.cols) as u64 });
        }
        Ok(())
    }

    fn make_rope_tables(&mut self) -> Result<()> {
        for op in &self.plan.ops {
            let Op::Rope { head_dim, theta, .. } = *op else { continue };
            let key = (head_dim, theta.to_bits());
            if self.ropes.contains_key(&key) {
                continue;
            }
            let half = head_dim / 2;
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
            record(dev, self.cmd);
            dev.end_command_buffer(self.cmd)?;
        }
        self.run(self.cmd)
    }

    fn run(&self, cmd: vk::CommandBuffer) -> Result<()> {
        let dev = &self.gpu.dev;
        let cmds = [cmd];
        unsafe {
            dev.queue_submit(self.gpu.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.fence)?;
            dev.wait_for_fences(&[self.fence], true, u64::MAX)?;
            dev.reset_fences(&[self.fence])?;
        }
        Ok(())
    }

    /// Starts timing every kernel, clearing earlier results.
    pub fn start_profile(&mut self) -> Result<()> {
        self.profile.clear();
        if self.timer.is_none() {
            let runs: usize = self.plan.sections.iter().map(|s| s.ops.len() * s.loops.max).sum();
            let n = runs as u32 * 4 + 2;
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

    /// Processes tokens from any mix of sequences and returns logits for each token that asked for
    /// them, in order. Within a sequence, tokens must be in position order. `loops` sets the number
    /// of passes for looped models.
    pub fn forward(&mut self, tokens: &[Token], loops: Option<usize>) -> Result<Vec<Vec<f32>>> {
        // Checked up front: the GPU would read or write out of bounds.
        for t in tokens {
            ensure!((t.id as usize) < self.plan.vocab, "token {} is outside the vocabulary", t.id);
            ensure!((t.seq as usize) < self.opt.seqs, "sequence {} is outside the {} available", t.seq, self.opt.seqs);
            ensure!((t.pos as usize) < self.opt.ctx, "position {} is past the context of {}", t.pos, self.opt.ctx);
        }
        let mut out = vec![];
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
            self.step(&rest[..n], loops, &mut out)?;
            rest = &rest[n..];
        }
        Ok(out)
    }

    fn step(&mut self, batch: &[Token], loops: Option<usize>, out: &mut Vec<Vec<f32>>) -> Result<()> {
        let (gpu, opt) = (&self.gpu, &self.opt);
        let mut outputs = 0;
        let mut entries: Vec<[u32; 4]> = batch
            .iter()
            .map(|t| {
                let row = if t.logits { outputs } else { NONE };
                outputs += t.logits as u32;
                [t.id, t.seq, t.pos, row]
            })
            .collect();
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
        entries.extend(runs.iter().chain(&singles).map(|&i| [i, 0, 0, 0]));
        entries.extend((0..batch.len() as u32).map(|i| [i, 0, 0, 0]));
        self.tokens.bytes_mut()[..entries.len() * 16].copy_from_slice(bytemuck::cast_slice(&entries));

        let shape = Shape {
            tokens: batch.len(),
            runs: runs.len(),
            singles: singles.len(),
            outputs: outputs as usize,
            loops,
            profiling: self.timer.is_some(),
        };
        if !self.recorded.contains_key(&shape) {
            if self.recorded.len() >= MAX_RECORDED {
                self.clear_recorded();
            }
            self.record(shape)?;
        }
        let rec = &self.recorded[&shape];
        self.run(rec.cmd)?;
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
            out.push(bytemuck::cast_slice(bytes).to_vec());
        }
        Ok(())
    }

    fn clear_recorded(&mut self) {
        for (_, r) in self.recorded.drain() {
            unsafe {
                self.gpu.dev.free_command_buffers(self.pool, &[r.cmd]);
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
            // An op records at most 4 dispatches.
            let runs: usize = self.plan.sections.iter().zip(&passes).map(|(s, n)| s.ops.len() * n).sum();
            let sets = (runs * 4) as u32;
            let ty = vk::DescriptorType::STORAGE_BUFFER;
            let size = [vk::DescriptorPoolSize { ty, descriptor_count: sets * BINDINGS as u32 }];
            let info = vk::DescriptorPoolCreateInfo::default().max_sets(sets).pool_sizes(&size);
            let descriptors = dev.create_descriptor_pool(&info, None)?;
            let info = vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1);
            Recorded { cmd: dev.allocate_command_buffers(&info)?[0], descriptors, log: vec![] }
        };
        let (cmd, descriptors) = (rec.cmd, rec.descriptors);
        // Stored before recording, so an error part-way still frees it.
        self.recorded.insert(shape, rec);
        match self.record_ops(shape, &passes, cmd, descriptors) {
            Ok(log) => {
                self.recorded.get_mut(&shape).unwrap().log = log;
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
        cmd: vk::CommandBuffer,
        descriptors: vk::DescriptorPool,
    ) -> Result<Vec<Shader>> {
        let GpuModel { gpu, plan, opt, weights, slots, kv, ropes, quant, pipelines, .. } = self;
        let dev = &gpu.dev;
        unsafe { dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())? };
        // Offsets and lengths of the token lists written by `step`.
        let listed = shape.runs + shape.singles;
        let lists = [(shape.tokens, shape.runs), (shape.tokens + shape.runs, shape.singles)];
        let all = (shape.tokens + listed, shape.tokens);
        let int8_depth = gpu.caps.int8_depth.filter(|_| opt.matrix_hardware);
        let mut r = Recorder {
            gpu,
            pipelines,
            cmd,
            descriptors,
            timer: self.timer,
            log: vec![],
            reads: vec![],
            writes: vec![],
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
        let mut n = shape.tokens;
        // Which slot the 8-bit input buffer currently mirrors, so q, k and v share one conversion.
        let mut mirrored = None;

        for (s, &passes) in plan.sections.iter().zip(passes) {
            for pass in 0..passes {
                for op in &plan.ops[s.ops.clone()] {
                    if n == 0 {
                        break; // nothing after `Outputs` to compute
                    }
                    let y = slot(op.out());
                    let (w, st) = (width(op.out()), stride(width(op.out())) as u32);
                    let per4 = w.div_ceil(4).div_ceil(64); // workgroups per row at 64 x vec4
                    let map = |r: &mut Recorder, func: u32, a: Value, b: Bind, bst: u32, by: f32| {
                        r.run(Shader::Map, false, &[func], &[slot(a), b, y], &[w as u32, st, bst, f(by)], per4, n)
                    };
                    match op {
                        Op::Embed { table, .. } => {
                            let q4 = weights[table.0].format == Format::Q4;
                            let binds = [whole(*table), scales(*table), tokens, y];
                            r.run(Shader::Embed, q4, &[], &binds, &[w as u32, st], per4, n)?;
                        }
                        Op::Linear { x, w: t, .. } => {
                            let q4 = weights[t.0].format == Format::Q4;
                            let (k, panels) = (width(*x), w.next_multiple_of(64) / 16);
                            let xst = stride(k) as u32;
                            let tiles = n.div_ceil(16);
                            let fast = opt.precision == Precision::Fast && (int8_depth.is_some() || gpu.caps.int8_dot);
                            if n == 1 {
                                let binds = [whole(*t), scales(*t), slot(*x), y];
                                r.run(Shader::Matvec, q4, &[8, 16], &binds, &[k as u32], panels, 1)?;
                            } else if fast {
                                let q = [(quant.0.raw, 0), (quant.1.raw, 0)];
                                if mirrored != Some(plan.slots[x.0]) {
                                    let groups = (k / 32).div_ceil(64);
                                    r.run(
                                        Shader::Quantize,
                                        false,
                                        &[],
                                        &[slot(*x), q[0], q[1]],
                                        &[k as u32, xst],
                                        groups,
                                        n,
                                    )?;
                                    mirrored = Some(plan.slots[x.0]);
                                }
                                let binds = [whole(*t), scales(*t), q[0], y, q[1]];
                                let push = [k as u32, st];
                                if let Some(depth) = int8_depth {
                                    let tt = tiles.min(4);
                                    let spec = [tt as u32, 4, depth];
                                    r.run(
                                        Shader::MatmulInt8,
                                        q4,
                                        &spec,
                                        &binds,
                                        &push,
                                        panels / 4,
                                        tiles.div_ceil(tt),
                                    )?;
                                } else {
                                    r.run(Shader::MatmulDot, q4, &[], &binds, &push, panels, tiles)?;
                                }
                            } else {
                                let binds = [whole(*t), scales(*t), slot(*x), y];
                                r.run(Shader::MatmulPlain, q4, &[], &binds, &[k as u32, st, xst], panels, tiles)?;
                            }
                        }
                        Op::RmsNorm { x, scale, eps, .. } => {
                            r.run(
                                Shader::RmsNorm,
                                false,
                                &[],
                                &[slot(*x), whole(*scale), y],
                                &[w as u32, st, f(*eps)],
                                n,
                                1,
                            )?;
                        }
                        Op::Rope { x, head_dim, theta, .. } => {
                            let table = (ropes[&(*head_dim, theta.to_bits())].raw, 0);
                            let push = [w as u32, st, *head_dim as u32];
                            r.run(
                                Shader::Rope,
                                false,
                                &[],
                                &[slot(*x), table, tokens, y],
                                &push,
                                (w / 2).div_ceil(64),
                                n,
                            )?;
                        }
                        Op::Attention { q, k, v, state, spec, .. } => {
                            let (ck, cv) = &kv[*state];
                            let kw = width(*k);
                            let (kh, d) = (spec.kv_heads as u32, spec.head_dim as u32);
                            let (ctx, base) = (cache_len(opt.ctx) as u32, (pass * opt.seqs) as u32);
                            for (x, cache) in [(k, ck), (v, cv)] {
                                let push = [kw as u32, stride(kw) as u32, kh, d, ctx, base];
                                let binds = [slot(*x), tokens, (cache.raw, 0)];
                                r.run(Shader::CacheWrite, false, &[], &binds, &push, (kw / 4).div_ceil(64), n)?;
                            }
                            let binds = [slot(*q), (ck.raw, 0), (cv.raw, 0), tokens, y];
                            // Heads that don't divide into 16s can't use the matrix version.
                            let kinds = if d % 16 == 0 {
                                [(Shader::AttentionCoop, lists[0]), (Shader::Attention, lists[1])]
                            } else {
                                [(Shader::AttentionCoop, (0, 0)), (Shader::Attention, all)]
                            };
                            for (shader, (list, count)) in kinds {
                                if count > 0 {
                                    let push = [st, spec.heads as u32, kh, ctx, base, list as u32, f(spec.scale)];
                                    let group = attention_group(gpu, d);
                                    r.run(shader, false, &[d, group], &binds, &push, spec.heads, count)?;
                                }
                            }
                        }
                        Op::Unary { f, x, .. } => {
                            let func = match f {
                                Unary::Copy => 0,
                                Unary::Silu => 1,
                                Unary::Gelu => 2,
                                Unary::GeluTanh => 3,
                                Unary::Relu => 4,
                            };
                            map(&mut r, func, *x, slot(*x), st, 0.0)?;
                        }
                        Op::Scale { x, by, .. } => map(&mut r, 5, *x, slot(*x), st, *by)?,
                        Op::Binary { f, a, b, .. } => map(&mut r, binary(*f), *a, slot(*b), st, 0.0)?,
                        Op::VectorOp { f, x, t, .. } => map(&mut r, binary(*f), *x, whole(*t), 0, 0.0)?,
                        Op::Outputs { x, .. } => {
                            r.run(Shader::Gather, false, &[], &[slot(*x), tokens, y], &[w as u32, st], per4, n)?;
                            n = shape.outputs;
                        }
                    }
                    if mirrored == Some(plan.slots[op.out().0]) {
                        mirrored = None;
                    }
                }
            }
        }
        if shape.outputs > 0 {
            let region = [vk::BufferCopy::default().size((shape.outputs * stride(plan.vocab) * 4) as u64)];
            r.barrier();
            unsafe { dev.cmd_copy_buffer(cmd, slot(plan.logits).0, self.readback.raw, &region) };
            r.barrier();
        }
        let log = r.log;
        unsafe { dev.end_command_buffer(cmd)? };
        Ok(log)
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
            let _ = dev.queue_wait_idle(self.gpu.queue);
            self.clear_recorded();
            for &p in self.pipelines.values() {
                dev.destroy_pipeline(p, None);
            }
            if let Some((pool, _)) = self.timer {
                dev.destroy_query_pool(pool, None);
            }
            dev.destroy_fence(self.fence, None);
            dev.destroy_command_pool(self.pool, None);
        }
    }
}
