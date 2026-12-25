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
    pub fn likeliest(&self, logits: &mut [f32], recent: &[u32], allowed: impl Fn(u32) -> bool) -> Option<u32> {
        Sampler { opt: Sampling { temperature: 0.0, ..self.opt.clone() }, rng: 0 }.pick(logits, recent, allowed)
    }

    /// `allowed` limits the choice; returns `None` if nothing is possible.
    pub fn pick(&mut self, logits: &mut [f32], recent: &[u32], allowed: impl Fn(u32) -> bool) -> Option<u32> {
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
        let options = || (0u32..).zip(logits.iter().copied()).filter(|&(t, l)| l.is_finite() && allowed(t));
        let best = options().reduce(|a, b| if b.1 > a.1 { b } else { a })?;
        if o.temperature <= 0.0 {
            return Some(best.0);
        }
        // Anything this far below the best has a chance of practically zero.
        let floor = best.1 - 20.0 * o.temperature.max(0.01);
        let mut c: Vec<(u32, f32)> =
            (0u32..).zip(logits.iter().copied()).filter(|&(t, l)| l >= floor && l.is_finite() && allowed(t)).collect();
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

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(o: Sampling) -> [usize; 4] {
        let mut s = Sampler::new(Sampling { seed: Some(1), ..o });
        let mut n = [0; 4];
        for _ in 0..10000 {
            // Probabilities 0.4, 0.3, 0.2, 0.1.
            let mut l = [0.4f32.ln(), 0.3f32.ln(), 0.2f32.ln(), 0.1f32.ln()];
            n[s.pick(&mut l, &[], |_| true).unwrap() as usize] += 1;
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
        assert_eq!(s.pick(&mut [3.0, 2.0, 1.0], &[], |t| t > 0), Some(1));
        assert_eq!(s.pick(&mut [3.0, 2.0, 1.0], &[0], |_| true), Some(1));
        assert_eq!(s.pick(&mut [3.0], &[], |_| false), None);
    }
}
