//! Decides how far ahead a model should guess what it will write.
use iris_model::Plan;
use std::{collections::HashMap, time::Duration};

/// What makes the guesses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// The model's own extra layers (multi-token prediction).
    Head,
    /// The model with fewer loops.
    Loops(usize),
}

/// `None` for models that can't guess.
pub fn source(plan: &Plan) -> Option<Source> {
    if plan.head.is_some() {
        return Some(Source::Head); // far cheaper than a loop
    }
    let looped = plan.sections.iter().map(|s| s.loops).find(|l| l.max > l.min);
    looped.map(|l| Source::Loops(l.min))
}

/// How long things have taken lately, in seconds.
#[derive(Default)]
pub struct Pace {
    /// A step with all loops, by number of tokens.
    steps: HashMap<usize, f32>,
    /// One round of guesses, by number of requests.
    rounds: HashMap<usize, f32>,
    /// How often guesses have been right, for free text and for requests with a format.
    luck: [Option<f32>; 2],
    asked: usize,
}

fn note(known: &mut HashMap<usize, f32>, key: usize, took: f32) {
    // Quick to notice that something is faster than thought, slow to believe it became slower.
    let v = known.entry(key).or_insert(took);
    *v += (took - *v) * if took < *v { 0.5 } else { 0.1 };
}

impl Pace {
    pub fn step(&mut self, tokens: usize, took: Duration) {
        if tokens <= iris_gpu::FEW {
            note(&mut self.steps, tokens, took.as_secs_f32());
        }
    }

    /// What to expect of a new request.
    pub fn luck(&self, format: bool) -> f32 {
        self.luck[format as usize].unwrap_or(0.7)
    }

    /// Learns from one guess. `luck` is the request's own.
    pub fn learn(&mut self, format: bool, luck: &mut f32, right: bool) {
        let right = right as u8 as f32;
        *luck += 0.1 * (right - *luck);
        let all = self.luck[format as usize].get_or_insert(0.7);
        *all += 0.03 * (right - *all);
    }

    pub fn guessing(&mut self, requests: usize, rounds: usize, took: Duration) {
        note(&mut self.rounds, requests, took.as_secs_f32() / rounds.max(1) as f32);
    }

    /// How many tokens each of `requests` should guess, up to `most`, to write fastest. `pending` tokens have to be
    /// processed anyway, and `luck` is how often guesses are right.
    pub fn best(&mut self, requests: usize, pending: usize, most: usize, luck: f32) -> usize {
        self.asked += 1;
        let Some(&plain) = self.steps.get(&pending) else { return 0 };
        let Some(&round) = self.rounds.get(&requests) else { return most };
        let speed = |n: usize| {
            // A chain of guesses ends with the first wrong one. The check adds one token of its own.
            let written: f32 = (0..=n).map(|k| luck.powi(k as i32)).sum();
            // Lengths that haven't been tried yet are taken to cost nothing extra, so they get tried.
            let step = self.steps.get(&(pending + n * requests)).copied().unwrap_or(plain);
            written / (step + n as f32 * round)
        };
        let best = (1..=most).max_by(|&a, &b| speed(a).total_cmp(&speed(b))).unwrap_or(0);
        // Estimates are rough, so it has to be clearly faster.
        let best = if speed(best) > 1.06 * speed(0) { best } else { 0 };
        // Texts change, so check now and then whether guessing would work again.
        if best == 0 && self.asked.is_multiple_of(32) { most.min(1) } else { best }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guesses_only_while_it_pays() {
        let ms = Duration::from_millis;
        let mut p = Pace::default();
        assert_eq!(p.best(1, 1, 3, 0.9), 0, "nothing to compare with yet");
        p.step(1, ms(50));
        assert_eq!(p.best(1, 1, 3, 0.9), 3, "worth a try");
        p.guessing(1, 3, ms(30));
        [2, 3, 4].into_iter().for_each(|n| p.step(n, ms(60)));
        assert_eq!(p.best(1, 1, 3, 0.95), 3);
        assert_eq!(p.best(1, 1, 3, 0.05), 0);
        assert!((0..40).any(|_| p.best(1, 1, 3, 0.05) == 1), "never tries again");
        // Checking that costs as much as separate steps can't pay.
        (0..20).for_each(|_| [2, 3, 4].into_iter().for_each(|n| p.step(n, ms(50 * n as u64))));
        assert_eq!(p.best(1, 1, 3, 1.0), 0);
    }
}
