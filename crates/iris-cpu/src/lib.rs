//! Reference backend: plain loops, 32-bit floats, one buffer per value. Used to check the GPU.
use anyhow::{Result, ensure};
use iris_model::{Attention, Binary, Op, Plan, TensorKind, Token, Unary};
use iris_store::{Store, dequantize};

pub struct CpuModel {
    plan: Plan,
    tensors: Vec<Vec<f32>>,
    ctx: usize,
    /// Keys and values by state copy: [sequence][position][kv width].
    kv: Vec<Vec<(Vec<f32>, Vec<f32>)>>,
}

impl CpuModel {
    pub fn load(plan: Plan, store: &Store, seqs: usize, ctx: usize) -> Result<CpuModel> {
        let mut tensors = vec![];
        for t in &plan.tensors {
            let e = store.get(&t.name)?;
            ensure!((e.rows, e.cols) == (t.rows, t.cols), "{} has the wrong shape", t.name);
            ensure!(
                (e.format == iris_store::Format::F32) == (t.kind == TensorKind::Vector),
                "{} has the wrong format",
                t.name
            );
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
        Ok(CpuModel { plan, tensors, ctx, kv })
    }

    /// Processes a batch and returns logits for each token that asked for them, in order.
    pub fn forward(&mut self, batch: &[Token], loops: Option<usize>) -> Result<Vec<Vec<f32>>> {
        let CpuModel { plan, tensors, ctx, kv } = self;
        let mut vals: Vec<Vec<f32>> = vec![vec![]; plan.widths.len()];
        for s in &plan.sections {
            for pass in 0..s.loops.resolve(loops)? {
                for op in &plan.ops[s.ops.clone()] {
                    let out = match op {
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
                        Op::RmsNorm { x, scale, eps, .. } => vals[x.0]
                            .chunks_exact(plan.widths[x.0])
                            .flat_map(|x| {
                                let ms = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
                                let k = 1.0 / (ms + eps).sqrt();
                                x.iter().zip(&tensors[scale.0]).map(|(v, s)| v * k * s).collect::<Vec<_>>()
                            })
                            .collect(),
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
    }
}

/// Abramowitz and Stegun 7.1.26; accurate to 1.5e-7.
fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let p = t * (0.254_829_59 + t * (-0.284_496_74 + t * (1.421_413_7 + t * (-1.453_152 + t * 1.061_405_4))));
    (1.0 - p * (-x * x).exp()).copysign(x)
}
