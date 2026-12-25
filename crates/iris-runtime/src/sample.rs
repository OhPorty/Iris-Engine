//! Picks the next token from logits.
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct Sampling {
    /// 0 always picks the most likely token.
    pub temperature: f32,
    /// Keep only this many of the most likely tokens; 0 keeps all.
    pub top_k: usize,
    /// Keep the most likely tokens that together reach this probability.
    pub top_p: f32,
    /// Drop tokens less likely than this fraction of the most likely one.
    pub min_p: f32,
    /// Above 1, makes recently used tokens less likely.
    pub repetition_penalty: f32,
    /// Makes sampling repeatable.
    pub seed: Option<u64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Sampling { temperature: 0.7, top_k: 0, top_p: 0.95, min_p: 0.0, repetition_penalty: 1.0, seed: None }
    }
}

const PENALTY_WINDOW: usize = 128;

pub struct Sampler {
    opt: Sampling,
    rng: u64,
}

impl Sampler {
    pub fn new(opt: Sampling) -> Sampler {
        let clock = || std::time::UNIX_EPOCH.elapsed().map_or(1, |d| d.as_nanos() as u64);
        let seed = opt.seed.unwrap_or_else(clock);
        Sampler { opt, rng: seed }
    }

    /// Uniform in 0..1 (splitmix64, which copes with any seed).
    fn random(&mut self) -> f32 {
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// The token that would be picked at temperature 0.
    pub fn likeliest(&self, logits: &mut [f32], recent: &[u32], allowed: Option<&[u32]>) -> Option<u32> {
        Sampler { opt: Sampling { temperature: 0.0, ..self.opt.clone() }, rng: 0 }.pick(logits, recent, allowed)
    }

    /// `allowed` limits the choice to the tokens whose bits are set, 32 to a number; returns `None` if nothing is possible.
    pub fn pick(&mut self, logits: &mut [f32], recent: &[u32], allowed: Option<&[u32]>) -> Option<u32> {
        let o = self.opt.clone();
        if o.repetition_penalty != 1.0 && o.repetition_penalty > 0.0 {
            let mut recent = recent[recent.len().saturating_sub(PENALTY_WINDOW)..].to_vec();
            recent.sort_unstable();
            recent.dedup();
            for t in recent {
                let l = &mut logits[t as usize];
                *l = if *l > 0.0 { *l / o.repetition_penalty } else { *l * o.repetition_penalty };
            }
        }
        let best = likeliest(logits, allowed)?;
        if o.temperature <= 0.0 {
            return Some(best.0);
        }
        // Anything this far below the best has a chance of practically zero.
        let floor = best.1 - 20.0 * o.temperature.max(0.01);
        let mut c = above(logits, floor, allowed);
        for x in &mut c {
            x.1 = ((x.1 - best.1) / o.temperature.max(0.01)).exp();
        }
        c.retain(|x| x.1 >= o.min_p.min(1.0));
        if o.top_k > 0 || o.top_p < 1.0 {
            c.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            if o.top_k > 0 {
                c.truncate(o.top_k);
            }
            let limit = o.top_p * c.iter().map(|x| x.1).sum::<f32>();
            let mut sum = 0.0;
            let keep = c
                .iter()
                .take_while(|x| {
                    let more = sum < limit;
                    sum += x.1;
                    more
                })
                .count();
            c.truncate(keep.max(1));
        }
        let mut at = self.random() * c.iter().map(|x| x.1).sum::<f32>();
        for x in &c {
            at -= x.1;
            if at < 0.0 {
                return Some(x.0);
            }
        }
        c.last().map(|x| x.0)
    }
}

/// How many tokens are looked at together. Most groups hold nothing of interest, and finding that out is quick.
const GROUP: usize = 32;

fn group(logits: &[f32], allowed: Option<&[u32]>, i: usize) -> [f32; GROUP] {
    let mut v = [f32::NEG_INFINITY; GROUP];
    let part = &logits[i * GROUP..logits.len().min((i + 1) * GROUP)];
    v[..part.len()].copy_from_slice(part);
    if let Some(bits) = allowed {
        let bits = bits.get(i).copied().unwrap_or(0);
        for (j, x) in v.iter_mut().enumerate() {
            *x = if bits >> j & 1 == 1 { *x } else { f32::NEG_INFINITY };
        }
    }
    v
}

fn groups(logits: &[f32], allowed: Option<&[u32]>) -> impl Iterator<Item = usize> {
    (0..logits.len().div_ceil(GROUP)).filter(move |&i| allowed.is_none_or(|a| a.get(i).is_some_and(|&b| b != 0)))
}

/// The first of the largest finite values.
fn likeliest(logits: &[f32], allowed: Option<&[u32]>) -> Option<(u32, f32)> {
    let mut best: Option<(u32, f32)> = None;
    for i in groups(logits, allowed) {
        let v = group(logits, allowed, i);
        // Written so that the compiler turns it into a few wide instructions. Not a number counts as lowest.
        let top = v.iter().fold(f32::NEG_INFINITY, |m, &x| if x > m { x } else { m });
        if top > best.map_or(f32::NEG_INFINITY, |b| b.1) {
            for (j, &x) in v.iter().enumerate() {
                if x.is_finite() && x > best.map_or(f32::NEG_INFINITY, |b| b.1) {
                    best = Some(((i * GROUP + j) as u32, x));
                }
            }
        }
    }
    best
}

/// All finite values of at least `floor`, in order.
fn above(logits: &[f32], floor: f32, allowed: Option<&[u32]>) -> Vec<(u32, f32)> {
    let mut out = vec![];
    for i in groups(logits, allowed) {
        let v = group(logits, allowed, i);
        if v.iter().fold(false, |any, &x| any | (x >= floor)) {
            let good = |x: &f32| *x >= floor && x.is_finite();
            out.extend(v.iter().enumerate().filter(|(_, x)| good(x)).map(|(j, &x)| ((i * GROUP + j) as u32, x)));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(o: Sampling) -> [usize; 4] {
        let mut s = Sampler::new(Sampling { seed: Some(1), ..o });
        let mut n = [0; 4];
        for _ in 0..10000 {
            // Probabilities 0.4, 0.3, 0.2, 0.1.
            let mut l = [0.4f32.ln(), 0.3f32.ln(), 0.2f32.ln(), 0.1f32.ln()];
            n[s.pick(&mut l, &[], None).unwrap() as usize] += 1;
        }
        n
    }

    #[test]
    fn follows_the_distribution() {
        let all = Sampling { temperature: 1.0, top_p: 1.0, ..Default::default() };
        for (n, want) in counts(all.clone()).iter().zip([4000, 3000, 2000, 1000]) {
            assert!(n.abs_diff(want) < 200, "{n} is far from {want}");
        }
        let kept = |o| counts(o).iter().filter(|&&n| n > 0).count();
        assert_eq!(kept(Sampling { top_k: 2, ..all.clone() }), 2);
        assert_eq!(kept(Sampling { top_p: 0.65, ..all.clone() }), 2);
        assert_eq!(kept(Sampling { min_p: 0.4, ..all.clone() }), 3);
        assert_eq!(kept(Sampling { temperature: 0.0, ..all }), 1);
    }

    #[test]
    fn respects_the_mask_and_penalty() {
        let mut s = Sampler::new(Sampling { temperature: 0.0, repetition_penalty: 2.0, ..Default::default() });
        assert_eq!(s.pick(&mut [3.0, 2.0, 1.0], &[], Some(&[!1])), Some(1));
        assert_eq!(s.pick(&mut [3.0, 2.0, 1.0], &[0], None), Some(1));
        assert_eq!(s.pick(&mut [3.0], &[], Some(&[0])), None);
    }

    /// Looking at groups must find the same as looking at every token.
    #[test]
    fn groups_miss_nothing() {
        let mut r = Sampler::new(Sampling { seed: Some(3), ..Default::default() });
        for n in [1, 31, 32, 33, 500] {
            for round in 0..40 {
                let mut l: Vec<f32> = (0..n).map(|_| (r.random() * 40.0).round() - 20.0).collect();
                for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                    let at = (r.random() * n as f32) as usize % n;
                    l[at] = bad;
                }
                let bits: Vec<u32> =
                    (0..n.div_ceil(32)).map(|_| if r.random() < 0.3 { 0 } else { r.rng as u32 }).collect();
                let allowed = (round % 2 == 1).then_some(&bits[..]);
                let ok = |t: usize| allowed.is_none_or(|b| b[t / 32] >> (t % 32) & 1 == 1);
                let all: Vec<_> = (0..n).filter(|&t| l[t].is_finite() && ok(t)).map(|t| (t as u32, l[t])).collect();
                let best = all.iter().copied().reduce(|a, b| if b.1 > a.1 { b } else { a });
                assert_eq!(likeliest(&l, allowed), best);
                let some: Vec<_> = all.into_iter().filter(|x| x.1 >= 3.0).collect();
                assert_eq!(above(&l, 3.0, allowed), some);
            }
        }
    }
}
