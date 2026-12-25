//! Reference backend: plain loops, 32-bit floats, one buffer per value. Used to check the GPU.
use anyhow::{Result, ensure};
use half::f16;
use iris_model::{
    Attention, Binary, BlockIndex, DeltaNet, Loops, Moe, Op, Plan, Score, Section, StateKind, TensorKind, Token, Unary,
    Value,
};
use iris_store::{Format, Store, dequantize};

/// Imitates the GPU's rounding, to tell its effect apart from mistakes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Round {
    None,
    /// Precise mode: matrix inputs, keys and values in 16 bits.
    Half,
    /// Fast mode: matrix inputs in 8 bits, keys and values in 16.
    Fast,
}

pub struct CpuModel {
    plan: Plan,
    tensors: Vec<Vec<f32>>,
    ctx: usize,
    /// Keys and values by state copy: [sequence][position][kv width].
    kv: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    /// Token ids by sequence, for lookup tables.
    history: Vec<Vec<u32>>,
    pub round: Round,
    /// Round keys and values to 8 bits, as the GPU's cache does.
    pub kv8: bool,
}

impl CpuModel {
    pub fn load(plan: Plan, store: &Store, seqs: usize, ctx: usize) -> Result<CpuModel> {
        let mut tensors = vec![];
        let plan = plan.with_tensors(|name| store.get(name).is_ok());
        for t in &plan.tensors {
            let e = store.get(&t.name)?;
            ensure!((e.rows, e.cols) == (t.rows, t.cols), "{} has the wrong shape", t.name);
            let fits = match t.kind {
                TensorKind::Vector => e.format == Format::F32,
                TensorKind::Table => e.format == Format::Rows,
                TensorKind::Matrix => matches!(e.format, Format::Q8 | Format::Q4),
            };
            ensure!(fits, "{} has the wrong format", t.name);
            tensors.push(dequantize(&store.read(e)?, t.rows, t.cols, e.format));
        }
        let kv = plan
            .states
            .iter()
            .map(|s| {
                let (k, v) = match s.kind {
                    StateKind::Attention { kv_heads, head_dim } => {
                        let n = seqs * ctx * kv_heads * head_dim;
                        (n, n)
                    }
                    StateKind::Conv { width, .. } | StateKind::Previous { width } => (seqs * ctx * width, 0),
                    StateKind::Index { dim, .. } => (seqs * ctx * dim, 0),
                    StateKind::Recurrent { size } => (seqs * size, 0),
                };
                (0..s.copies).map(|_| (vec![0.0; k], vec![0.0; v])).collect()
            })
            .collect();
        Ok(CpuModel { plan, tensors, ctx, kv, history: vec![vec![0; ctx]; seqs], round: Round::None, kv8: false })
    }

    /// Processes a batch and returns logits for each token that asked for them, in order.
    pub fn forward(&mut self, batch: &[Token], loops: Option<usize>) -> Result<Vec<Vec<f32>>> {
        Ok(self.forward_both(batch, loops)?.0)
    }

    /// The same, and what the guessing head makes of each of those tokens, knowing the model's state only up to the one
    /// before. Its answer for the first token of a sequence means nothing.
    pub fn forward_both(&mut self, batch: &[Token], loops: Option<usize>) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let CpuModel { plan, tensors, ctx, kv, history, round, kv8 } = self;
        let (round, kv8) = (*round, *kv8);
        let exact = plan.exact_outputs();
        for t in batch {
            history[t.seq as usize][t.pos as usize] = t.id;
        }
        let mut vals: Vec<Vec<f32>> = vec![vec![]; plan.widths.len()];
        let head = plan.head.iter().map(|h| Section { ops: h.ops.clone(), loops: Loops::ONCE });
        for s in plan.sections.iter().cloned().chain(head) {
            for pass in 0..s.loops.resolve(loops)? {
                for op in &plan.ops[s.ops.clone()] {
                    let out = match op {
                        Op::Lookup { lookup, .. } => {
                            let l = &plan.lookups[*lookup];
                            let mut rows = vec![];
                            batch.iter().for_each(|t| l.rows(&history[t.seq as usize], t.pos as usize, &mut rows));
                            let w = plan.tensors[l.table.0].cols;
                            rows.iter().flat_map(|&r| tensors[l.table.0][r as usize * w..][..w].to_vec()).collect()
                        }
                        Op::GroupDot { a, b, out } => {
                            let g = plan.widths[a.0] / plan.widths[out.0];
                            let dot = |(a, b): (&[f32], &[f32])| a.iter().zip(b).map(|(a, b)| a * b).sum();
                            vals[a.0].chunks_exact(g).zip(vals[b.0].chunks_exact(g)).map(dot).collect()
                        }
                        Op::Gate { gates, x, .. } => {
                            let part = plan.widths[x.0] / plan.widths[gates.0];
                            let parts = vals[x.0].chunks_exact(part).zip(&vals[gates.0]);
                            parts.flat_map(|(x, g)| x.iter().map(move |x| x * g)).collect()
                        }
                        Op::Merge { x, out } => {
                            let w = plan.widths[out.0];
                            let sum =
                                |row: &[f32]| (0..w).map(|i| row.iter().skip(i).step_by(w).sum()).collect::<Vec<f32>>();
                            vals[x.0].chunks_exact(plan.widths[x.0]).flat_map(sum).collect()
                        }
                        Op::Spread { gates: None, x, out } => {
                            let (w, times) = (plan.widths[x.0], plan.widths[out.0] / plan.widths[x.0]);
                            vals[x.0].chunks_exact(w).flat_map(|r| r.repeat(times)).collect()
                        }
                        Op::Spread { gates: Some(gates), x, .. } => vals[gates.0]
                            .chunks_exact(plan.widths[gates.0])
                            .zip(vals[x.0].chunks_exact(plan.widths[x.0]))
                            .flat_map(|(g, x)| g.iter().flat_map(|g| x.iter().map(move |x| g * x)).collect::<Vec<_>>())
                            .collect(),
                        Op::Conv { x, kernel, dilation, state, .. } => {
                            let (w, k) = (plan.widths[x.0], &plan.tensors[kernel.0]);
                            let cache = &mut kv[*state][pass].0;
                            let at = |t: &Token, back: usize| (t.seq as usize * *ctx + t.pos as usize - back) * w;
                            for (t, x) in batch.iter().zip(vals[x.0].chunks_exact(w)) {
                                cache[at(t, 0)..][..w].copy_from_slice(x);
                            }
                            let mut y = vec![0.0; batch.len() * w];
                            for (t, y) in batch.iter().zip(y.chunks_exact_mut(w)) {
                                for j in 0..k.cols {
                                    let back = (k.cols - 1 - j) * dilation;
                                    if back <= t.pos as usize {
                                        let from = &cache[at(t, back)..][..w];
                                        let kernel = tensors[kernel.0].iter().skip(j).step_by(k.cols);
                                        y.iter_mut().zip(from).zip(kernel).for_each(|((y, x), k)| *y += x * k);
                                    }
                                }
                            }
                            y
                        }
                        Op::Embed { table, .. } => {
                            let w = plan.tensors[table.0].cols;
                            batch.iter().flat_map(|t| tensors[table.0][t.id as usize * w..][..w].to_vec()).collect()
                        }
                        Op::Linear { x, w, out } => {
                            let t = &plan.tensors[w.0];
                            // A single token goes through a kernel that doesn't round.
                            let several = vals[x.0].len() > t.cols;
                            let how = match round {
                                _ if !several => Round::None,
                                Round::Fast if exact.contains(out) => Round::Half,
                                r => r,
                            };
                            let input = rounded(&vals[x.0], how);
                            input
                                .chunks_exact(t.cols)
                                .flat_map(|x| {
                                    let row = |r: &[f32]| r.iter().zip(x).map(|(a, b)| a * b).sum::<f32>();
                                    tensors[w.0].chunks_exact(t.cols).map(row).collect::<Vec<_>>()
                                })
                                .collect()
                        }
                        Op::RmsNorm { x, scale, group, eps, .. } => {
                            let mut y = vals[x.0].clone();
                            for row in y.chunks_exact_mut(plan.widths[x.0]) {
                                for g in row.chunks_exact_mut(*group) {
                                    let ms = g.iter().map(|v| v * v).sum::<f32>() / *group as f32;
                                    let k = 1.0 / (ms + eps).sqrt();
                                    g.iter_mut().for_each(|v| *v *= k);
                                }
                                if let Some(scale) = scale {
                                    row.iter_mut().zip(tensors[scale.0].iter().cycle()).for_each(|(v, s)| *v *= s);
                                }
                            }
                            y
                        }
                        Op::Moe { x, scores, gate, up, down, spec, .. } => {
                            let step = |t: iris_model::Tensor| {
                                (tensors[t.0].as_slice(), plan.tensors[t.0].stack_step() * plan.tensors[t.0].cols)
                            };
                            let parts = [step(*gate), step(*up), step(*down)];
                            let rows = vals[x.0].chunks_exact(plan.widths[x.0]);
                            rows.zip(vals[scores.0].chunks_exact(spec.experts))
                                .flat_map(|(x, s)| moe(x, s, parts, spec, round))
                                .collect()
                        }
                        Op::Rope { x, head_dim, dims, pairs, theta, .. } => {
                            let (mut y, w) = (vals[x.0].clone(), plan.widths[x.0]);
                            for (row, t) in y.chunks_exact_mut(w).zip(batch) {
                                for head in row.chunks_exact_mut(*head_dim) {
                                    rotate(head, t.pos as usize, *dims, *pairs, *theta);
                                }
                            }
                            y
                        }
                        Op::Slice { x, group, start, len, .. } => {
                            vals[x.0].chunks_exact(*group).flat_map(|g| g[*start..][..*len].to_vec()).collect()
                        }
                        Op::Previous { x, state, .. } => {
                            let w = plan.widths[x.0];
                            let kept = &mut kv[*state][pass].0;
                            let at = |t: &Token, back: usize| (t.seq as usize * *ctx + t.pos as usize - back) * w;
                            for (t, x) in batch.iter().zip(vals[x.0].chunks_exact(w)) {
                                kept[at(t, 0)..][..w].copy_from_slice(x);
                            }
                            let before =
                                |t: &Token| if t.pos == 0 { vec![0.0; w] } else { kept[at(t, 1)..][..w].to_vec() };
                            batch.iter().flat_map(before).collect()
                        }
                        Op::DeltaNet { q, k, v, beta, decay, state, spec, .. } => {
                            let inputs = [q, k, v, beta, decay].map(|x| vals[x.0].as_slice());
                            delta_net(batch, inputs, &mut kv[*state][pass].0, spec)
                        }
                        Op::Attention { q, k, v, state, spec, index, skip_first, .. } => {
                            let allowed = index.as_ref().map(|i| {
                                let keys = &mut kv[i.state][pass].0;
                                select_blocks(batch, *ctx, &vals[i.q.0], &vals[i.k.0], &tensors[i.scale.0], keys, i)
                            });
                            let (k, v) = (&vals[k.0], &vals[v.0]);
                            // The GPU's cache holds 16-bit values.
                            let cached = if round == Round::None { Round::None } else { Round::Half };
                            let (k, v) = if kv8 && spec.head_dim.is_multiple_of(16) {
                                let heads = |x: &[f32]| -> Vec<f32> {
                                    x.chunks(spec.head_dim).flat_map(|h| rounded(h, Round::Fast)).collect()
                                };
                                (heads(k), heads(v))
                            } else {
                                (rounded(k, cached), rounded(v, cached))
                            };
                            attention(
                                batch,
                                *ctx,
                                [&vals[q.0], &k, &v],
                                &mut kv[*state][pass],
                                spec,
                                allowed.as_deref(),
                                *skip_first,
                            )
                        }
                        Op::Unary { f, x, .. } => vals[x.0].iter().map(|&v| unary(*f, v)).collect(),
                        Op::Binary { f, a, b, .. } => {
                            vals[a.0].iter().zip(&vals[b.0]).map(|(&a, &b)| binary(*f, a, b)).collect()
                        }
                        Op::VectorOp { f, x, t, pick, .. } => {
                            let w = plan.widths[x.0];
                            let row = &tensors[t.0][pick.row(loops, pass)? * w..][..w];
                            vals[x.0].iter().zip(row.iter().cycle()).map(|(&a, &b)| binary(*f, a, b)).collect()
                        }
                        Op::Scale { x, by, .. } => vals[x.0].iter().map(|v| v * by).collect(),
                        Op::Outputs { x, .. } => vals[x.0]
                            .chunks_exact(plan.widths[x.0])
                            .zip(batch)
                            .filter(|(_, t)| t.logits)
                            .flat_map(|(r, _)| r.to_vec())
                            .collect(),
                    };
                    vals[op.out().0] = out;
                }
            }
        }
        let rows = |v: Value| -> Vec<Vec<f32>> { vals[v.0].chunks_exact(plan.vocab).map(<[f32]>::to_vec).collect() };
        Ok((rows(plan.logits), plan.head.as_ref().map_or(vec![], |h| rows(h.logits))))
    }
}

fn delta_net(batch: &[Token], [q, k, v, beta, decay]: [&[f32]; 5], state: &mut [f32], s: &DeltaNet) -> Vec<f32> {
    let (dk, dv) = (s.key_dim, s.value_dim);
    let mut out = vec![0.0; v.len() / s.updates];
    for (n, t) in batch.iter().enumerate() {
        for h in 0..s.value_heads {
            // One dk x dv matrix, column by column.
            let m = &mut state[(t.seq as usize * s.value_heads + h) * dk * dv..][..dk * dv];
            if t.pos == 0 {
                m.fill(0.0);
            }
            let share = h * s.key_heads / s.value_heads;
            let (q, i) = (&q[(n * s.key_heads + share) * dk..][..dk], n * s.value_heads + h);
            for (c, column) in m.chunks_exact_mut(dk).enumerate() {
                column.iter_mut().for_each(|x| *x *= decay[i].exp());
                for u in n * s.updates..(n + 1) * s.updates {
                    let k = &k[(u * s.key_heads + share) * dk..][..dk];
                    let j = u * s.value_heads + h;
                    let known: f32 = column.iter().zip(k).map(|(a, b)| a * b).sum();
                    let delta = (v[j * dv + c] - known) * beta[j];
                    column.iter_mut().zip(k).for_each(|(x, k)| *x += k * delta);
                }
                out[i * dv + c] = column.iter().zip(q).map(|(a, b)| a * b).sum();
            }
        }
    }
    out
}

/// `parts` are the stacked gate, up and down matrices, each with the distance between experts.
fn moe(x: &[f32], scores: &[f32], parts: [(&[f32], usize); 3], spec: &Moe, round: Round) -> Vec<f32> {
    let x = &rounded(x, round)[..];
    let mut order: Vec<usize> = (0..spec.experts).collect();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a])); // stable, so ties go to the lower number
    let top = scores[order[0]];
    let sum: f32 = scores.iter().map(|s| (s - top).exp()).sum();
    let weight = |e: usize| match spec.score {
        Score::Softmax => (scores[e] - top).exp() / sum,
        Score::Sigmoid => 1.0 / (1.0 + (-scores[e]).exp()),
    };
    let chosen = &order[..spec.top_k];
    let total: f32 = if spec.normalize { chosen.iter().map(|&e| weight(e)).sum() } else { 1.0 };
    let times = |(m, step): (&[f32], usize), e: usize, rows: usize, x: &[f32]| -> Vec<f32> {
        let m = &m[e * step..][..rows * x.len()];
        m.chunks_exact(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
    };
    let mut out = vec![0.0; x.len()];
    for &e in chosen {
        let (g, u) = (times(parts[0], e, spec.hidden, x), times(parts[1], e, spec.hidden, x));
        let h: Vec<f32> = g.iter().zip(&u).map(|(g, u)| unary(spec.f, *g) * u).collect();
        let y = times(parts[2], e, x.len(), &rounded(&h, round));
        out.iter_mut().zip(&y).for_each(|(o, y)| *o += y * weight(e) / total);
    }
    out
}

/// For each token, which positions it may attend to.
fn select_blocks(
    batch: &[Token],
    ctx: usize,
    q: &[f32],
    k: &[f32],
    scale: &[f32],
    keys: &mut [f32],
    s: &BlockIndex,
) -> Vec<Vec<bool>> {
    let d = s.dim;
    for (t, k) in batch.iter().zip(k.chunks_exact(d)) {
        keys[(t.seq as usize * ctx + t.pos as usize) * d..][..d].copy_from_slice(k);
    }
    let block_key = |seq: usize, b: usize| -> Vec<f32> {
        let all = &keys[(seq * ctx + b * s.block) * d..][..s.block * d];
        let mean: Vec<f32> = (0..d).map(|i| all.iter().skip(i).step_by(d).sum::<f32>() / s.block as f32).collect();
        let norm = (mean.iter().map(|v| v * v).sum::<f32>() / d as f32 + s.eps).sqrt();
        let mut key: Vec<f32> = mean.iter().zip(scale).map(|(v, s)| v / norm * s).collect();
        rotate(&mut key, b * s.block, s.rotary_dims, s.rotary_dims / 2, s.theta);
        key
    };
    let pick = |(t, q): (&Token, &[f32])| {
        let (seen, complete) = (t.pos as usize + 1, (t.pos as usize + 1) / s.block);
        let score = |b: usize| -> f32 {
            let key = block_key(t.seq as usize, b);
            q.chunks_exact(d).map(|q| q.iter().zip(&key).map(|(a, b)| a * b).sum::<f32>().max(0.0)).sum()
        };
        let scores: Vec<f32> = (0..complete).map(score).collect();
        let mut order: Vec<usize> = (0..complete).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
        let mut allowed = vec![false; seen];
        allowed[complete * s.block..].fill(true);
        order.iter().take(s.top).for_each(|b| allowed[b * s.block..][..s.block].fill(true));
        allowed
    };
    batch.iter().zip(q.chunks_exact(s.heads * d)).map(pick).collect()
}

/// Rotary embedding of one head at a position.
fn rotate(head: &mut [f32], pos: usize, dims: usize, pairs: usize, theta: f32) {
    let half = dims / 2;
    for i in 0..pairs {
        let a = pos as f32 * theta.powf(-(i as f32) / half as f32);
        let (u, v) = (head[i], head[i + half]);
        head[i] = u * a.cos() - v * a.sin();
        head[i + half] = u * a.sin() + v * a.cos();
    }
}

fn attention(
    batch: &[Token],
    ctx: usize,
    [q, k, v]: [&[f32]; 3],
    cache: &mut (Vec<f32>, Vec<f32>),
    a: &Attention,
    allowed: Option<&[Vec<bool>]>,
    skip_first: bool,
) -> Vec<f32> {
    let (d, kw) = (a.head_dim, a.kv_heads * a.head_dim);
    for (i, t) in batch.iter().enumerate() {
        let at = (t.seq as usize * ctx + t.pos as usize) * kw;
        cache.0[at..at + kw].copy_from_slice(&k[i * kw..][..kw]);
        cache.1[at..at + kw].copy_from_slice(&v[i * kw..][..kw]);
    }
    let mut out = vec![0.0; q.len()];
    for (i, t) in batch.iter().enumerate() {
        for h in 0..a.heads {
            let q = &q[(i * a.heads + h) * d..][..d];
            let at = |p: usize| (t.seq as usize * ctx + p) * kw + h * a.kv_heads / a.heads * d;
            let mut s: Vec<f32> = (0..=t.pos as usize)
                .map(|p| q.iter().zip(&cache.0[at(p)..]).map(|(a, b)| a * b).sum::<f32>() * a.scale)
                .collect();
            if let Some(w) = a.window {
                let hidden = s.len().saturating_sub(w);
                s[..hidden].fill(f32::NEG_INFINITY);
            }
            if let Some(allowed) = allowed {
                s.iter_mut().zip(&allowed[i]).filter(|x| !x.1).for_each(|x| *x.0 = f32::NEG_INFINITY);
            }
            if skip_first && t.pos > 0 {
                s[0] = f32::NEG_INFINITY;
            }
            let top = s.iter().copied().fold(f32::MIN, f32::max);
            s.iter_mut().for_each(|x| *x = (*x - top).exp());
            let sum: f32 = s.iter().sum();
            let o = &mut out[(i * a.heads + h) * d..][..d];
            for (p, w) in s.iter().enumerate() {
                o.iter_mut().zip(&cache.1[at(p)..]).for_each(|(o, v)| *o += w / sum * v);
            }
        }
    }
    out
}

/// 8-bit rounding uses one 16-bit scale for every 32 values, as shaders/quantize.comp does.
fn rounded(x: &[f32], how: Round) -> Vec<f32> {
    match how {
        Round::None => return x.to_vec(),
        Round::Half => return x.iter().map(|&v| f16::from_f32(v).to_f32()).collect(),
        Round::Fast => {}
    }
    x.chunks(32)
        .flat_map(|g| {
            let top = g.iter().fold(0f32, |m, v| m.max(v.abs()));
            let (inv, step) = (if top > 0.0 { 127.0 / top } else { 0.0 }, f16::from_f32(top / 127.0).to_f32());
            g.iter().map(move |v| (v * inv).round().clamp(-127.0, 127.0) * step)
        })
        .collect()
}

fn binary(f: Binary, a: f32, b: f32) -> f32 {
    match f {
        Binary::Add => a + b,
        Binary::Mul => a * b,
    }
}

fn unary(f: Unary, x: f32) -> f32 {
    match f {
        Unary::Copy => x,
        Unary::Silu => x / (1.0 + (-x).exp()),
        Unary::Gelu => 0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2)),
        Unary::GeluTanh => 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh()),
        Unary::Relu => x.max(0.0),
        Unary::Sigmoid => 1.0 / (1.0 + (-x).exp()),
        Unary::Tanh => x.tanh(),
        Unary::Softplus if x > 30.0 => x,
        Unary::Softplus => x.exp().ln_1p(),
        Unary::SignedSqrt if x == 0.0 => 0.0,
        Unary::SignedSqrt => x.abs().max(1e-6).sqrt().copysign(x),
    }
}

/// Abramowitz and Stegun 7.1.26; accurate to 1.5e-7.
fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let p = t * (0.254_829_6 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    (1.0 - p * (-x * x).exp()).copysign(x)
}
