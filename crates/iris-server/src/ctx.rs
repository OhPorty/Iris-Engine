//! The `ctx` command: shows and sets how long each model's conversations can be.
use anyhow::{Context, Result, bail, ensure};
use iris_runtime::{Config, ModelContext, Registry, context, set_context};

/// In units of 1,024 tokens.
const PRESETS: [usize; 10] = [4, 8, 16, 24, 32, 64, 128, 256, 512, 1024];

pub const USAGE: &str = "\
usage: ctx                                show every model's context size
       ctx <model>... <size>              set it: 4k 8k 16k 24k 32k 64k 128k 256k 512k 1024k, max or default
       ctx <model>... --exact <tokens>    any other number
options: --seqs <number>                  most requests at once for these models
         <config.json>                    if your server uses one, always last
Use `all` for every model.";

#[derive(Debug, PartialEq)]
enum Size {
    Tokens(usize),
    Max,
    Default,
}

fn size(s: &str) -> Option<Size> {
    let s = s.to_lowercase();
    match s.as_str() {
        "max" => return Some(Size::Max),
        "default" => return Some(Size::Default),
        "1m" => return Some(Size::Tokens(1 << 20)),
        _ => {}
    }
    let tokens = match s.strip_suffix('k') {
        Some(k) => k.parse::<usize>().ok()?.checked_mul(1024)?,
        None => s.parse().ok()?,
    };
    PRESETS.iter().any(|p| p * 1024 == tokens).then_some(Size::Tokens(tokens))
}

fn show(tokens: usize) -> String {
    if tokens.is_multiple_of(1024) { format!("{}k", tokens / 1024) } else { tokens.to_string() }
}

fn take(args: &mut Vec<&str>, flag: &str) -> Result<Option<usize>> {
    let Some(i) = args.iter().position(|a| *a == flag) else { return Ok(None) };
    let n = args.get(i + 1).and_then(|n| n.replace(['_', ','], "").parse().ok());
    let n = n.filter(|n| *n > 0).with_context(|| format!("{flag} needs a whole number, such as {flag} 50000"))?;
    args.drain(i..i + 2);
    Ok(Some(n))
}

pub fn command(registry: &Registry, args: &[&str]) -> Result<()> {
    let mut args = args.to_vec();
    let config = match args.last() {
        Some(p) if p.ends_with(".json") => crate::load_config(args.pop().unwrap())?.engine,
        _ => Config::default(),
    };
    let (exact, seqs) = (take(&mut args, "--exact")?, take(&mut args, "--seqs")?);
    if let Some(a) = args.iter().find(|a| a.starts_with("--")) {
        bail!("unknown option {a}\n\n{USAGE}");
    }
    let mut known: Vec<String> = std::fs::read_dir(&config.models)
        .with_context(|| format!("reading models folder {}", config.models.display()))?
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.strip_suffix(".iris").map(str::to_string))
        .collect();
    known.sort();
    let mut wanted = exact.map(Size::Tokens);
    if let Some(&last) = args.last()
        && !known.iter().any(|k| k == last)
        && last != "all"
    {
        let found = size(last);
        let hint = match last.parse::<usize>() {
            Ok(n) => format!("{n} isn't a preset. Use --exact {n} for that number"),
            Err(_) => format!("{last:?} is neither a model nor a size. The models are: {}", known.join(", ")),
        };
        let found = found.with_context(|| format!("{hint}\n\n{USAGE}"))?;
        ensure!(wanted.is_none(), "give either a size or --exact, not both");
        wanted = Some(found);
        args.pop();
    }
    let changes = wanted.is_some() || seqs.is_some();
    ensure!(!changes || !args.is_empty(), "say which model, or `all`\n\n{USAGE}");
    let models = if args.is_empty() || args.contains(&"all") {
        known.clone()
    } else {
        args.iter().map(|a| a.to_string()).collect()
    };
    if let Some(m) = models.iter().find(|m| !known.contains(m)) {
        bail!("there is no model {m:?}; the models are: {}", known.join(", "));
    }
    ensure!(!models.is_empty(), "the models folder {} is empty", config.models.display());

    let mut rows: Vec<(&str, ModelContext)> = vec![];
    for m in &models {
        let now = context(registry, &config, m)?;
        if !changes {
            rows.push((m, now));
            continue;
        }
        let tokens = match wanted {
            Some(Size::Tokens(n)) => Some(n),
            Some(Size::Max) => {
                Some(now.max.with_context(|| format!("{m} doesn't say what its maximum is; give a number"))?)
            }
            Some(Size::Default) => None,
            None => now.own.then_some(now.ctx),
        };
        match (tokens, now.max) {
            (Some(n), Some(max)) if n > max => {
                eprintln!(
                    "warning: {m} supports at most {} ({max} tokens), so it was set to that instead of {n}",
                    show(max)
                );
            }
            (Some(_), None) if wanted.is_some() => {
                eprintln!(
                    "note: {m} doesn't say what its maximum is. Check its documentation; past it, replies turn to nonsense"
                );
            }
            _ => {}
        }
        rows.push((m, set_context(registry, &config, m, tokens, seqs)?));
    }
    let wide = models.iter().map(|m| m.len()).max().unwrap_or(0).max(5);
    println!(
        "{:<wide$}  {:>9}  {:>9}  {:>7}  {:>8}  {:>17}",
        "model", "context", "tokens", "maximum", "at once", "memory for each"
    );
    for (m, c) in rows {
        println!(
            "{m:<wide$}  {:>9}  {:>9}  {:>7}  {:>8}  {:>14.2} GB{}",
            show(c.ctx),
            c.ctx,
            c.max.map_or("unknown".into(), show),
            c.seqs,
            c.bytes as f64 / 1e9,
            if c.own { "" } else { "  (default)" }
        );
    }
    println!(
        "\nmemory for each: GPU memory per request running at once. If a GPU can't hold them all, fewer run at once."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes() {
        for (s, n) in [("4096", 4096), ("24k", 24576), ("128K", 131072), ("1024k", 1 << 20), ("1m", 1 << 20)] {
            assert_eq!(size(s), Some(Size::Tokens(n)), "{s}");
        }
        assert_eq!(size("max"), Some(Size::Max));
        assert!(["50000", "5k", "k", "-4k", "99999999999999999999k", ""].iter().all(|s| size(s).is_none()));
    }
}
