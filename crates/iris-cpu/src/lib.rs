//! Reference backend: plain loops, 32-bit floats, one buffer per value. Used to check the GPU.
use anyhow::{Result, ensure};
use iris_model::{Attention, Binary, Moe, Op, Plan, Score, TensorKind, Token, Unary};
use iris_store::{Format, Store, dequantize};

pub struct CpuModel {
    plan: Plan,
    tensors: Vec<Vec<f32>>,
    ctx: usize,
    /// Keys and values by state copy: [sequence][position][kv width].
    kv: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
    /// Token ids by sequence, for lookup tables.
    history: Vec<Vec<u32>>,
}

impl CpuModel {
    pub fn load(plan: Plan, store: &Store, seqs: usize, ctx: usize) -> Result<CpuModel> {
        let mut tensors = vec![];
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
                let n = seqs * ctx * s.kv_heads * s.head_dim;
                (0..s.copies).map(|_| (vec![0.0; n], vec![0.0; n])).collect()
            })
            .collect();
        Ok(CpuModel { plan, tensors, ctx, kv, history: vec![vec![0; ctx]; seqs] })
    }

    /// Processes a batch and returns logits for each token that asked for them, in order.
    pub fn forward(&mut self, batch: &[Token], loops: Option<usize>) -> Result<Vec<Vec<f32>>> {
        let CpuModel { plan, tensors, ctx, kv, history } = self;
        for t in batch {
            history[t.seq as usize][t.pos as usize] = t.id;
        }
        let mut vals: Vec<Vec<f32>> = vec![vec![]; plan.widths.len()];
        for s in &plan.sections {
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
                        Op::Spread { gates, x, .. } => vals[gates.0]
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
                        Op::Linear { x, w, .. } => {
                            let t = &plan.tensors[w.0];
                            vals[x.0]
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
                                row.iter_mut().zip(tensors[scale.0].iter().cycle()).for_each(|(v, s)| *v *= s);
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
                                .flat_map(|(x, s)| moe(x, s, parts, spec))
                                .collect()
                        }
                        Op::Rope { x, head_dim, theta, .. } => {
                            let (mut y, w, half) = (vals[x.0].clone(), plan.widths[x.0], head_dim / 2);
                            for (row, t) in y.chunks_exact_mut(w).zip(batch) {
                                for head in row.chunks_exact_mut(*head_dim) {
                                    for i in 0..half {
                                        let a = t.pos as f32 * theta.powf(-(i as f32) / half as f32);
                                        let (u, v) = (head[i], head[i + half]);
                                        head[i] = u * a.cos() - v * a.sin();
                                        head[i + half] = u * a.sin() + v * a.cos();
                                    }
                                }
                            }
                            y
                        }
                        Op::Attention { q, k, v, state, spec, .. } => {
                            attention(batch, *ctx, &vals[q.0], &vals[k.0], &vals[v.0], &mut kv[*state][pass], spec)
                        }
                        Op::Unary { f, x, .. } => vals[x.0].iter().map(|&v| unary(*f, v)).collect(),
                        Op::Binary { f, a, b, .. } => {
                            vals[a.0].iter().zip(&vals[b.0]).map(|(&a, &b)| binary(*f, a, b)).collect()
                        }
                        Op::VectorOp { f, x, t, .. } => {
                            vals[x.0].iter().zip(tensors[t.0].iter().cycle()).map(|(&a, &b)| binary(*f, a, b)).collect()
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
        Ok(vals[plan.logits.0].chunks_exact(plan.vocab).map(<[f32]>::to_vec).collect())
    }
}

/// `parts` are the stacked gate, up and down matrices, each with the distance between experts.
fn moe(x: &[f32], scores: &[f32], parts: [(&[f32], usize); 3], spec: &Moe) -> Vec<f32> {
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
        let y = times(parts[2], e, x.len(), &h);
        out.iter_mut().zip(&y).for_each(|(o, y)| *o += y * weight(e) / total);
    }
    out
}

fn attention(
    batch: &[Token],
    ctx: usize,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    cache: &mut (Vec<f32>, Vec<f32>),
    a: &Attention,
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
