//! The `try` command: runs sample requests for a game feature, checks the results against its rules, and
//! compares models. See TRYING.md.
use anyhow::{Context, Result, bail, ensure};
use iris_runtime::{Done, Engine, Event, Format, Reason, Registry, Request, State};
use serde::Deserialize;
use serde_json::{Map, Value as Json, json};
use std::{collections::HashSet, sync::mpsc, time::Duration};

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Trial {
    /// Models to compare. All of them if left out.
    #[serde(default)]
    models: Vec<String>,
    /// What stays the same for every request.
    instructions: Text,
    #[serde(default)]
    format: Option<Json>,
    /// Add the format to the instructions, so that the model knows what is expected and can plan for it.
    #[serde(default = "yes")]
    show_format: bool,
    /// Request fields such as `temperature` and `max_tokens`.
    #[serde(default)]
    settings: Map<String, Json>,
    /// How often to repeat each case, each time with another seed.
    #[serde(default = "three")]
    runs: usize,
    /// Rules for every result.
    #[serde(default)]
    checks: Vec<Check>,
    cases: Vec<Case>,
}

fn yes() -> bool {
    true
}

fn three() -> usize {
    3
}

/// One string, or a list of lines, since JSON has no multi-line strings.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Text {
    One(String),
    Lines(Vec<String>),
}

impl Text {
    fn join(&self) -> String {
        match self {
            Text::One(s) => s.clone(),
            Text::Lines(l) => l.join("\n"),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    input: Text,
    /// Rules for this case only.
    #[serde(default)]
    checks: Vec<Check>,
}

/// A rule about one field. Every condition given must hold.
#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Check {
    /// Such as `reward.gold`, or `items.*.name` for every entry of a list. Leave out for the whole result.
    field: String,
    min: Option<Limit>,
    max: Option<Limit>,
    equals: Option<Json>,
    one_of: Option<Vec<Json>>,
    /// Upper and lower case don't matter for these two.
    contains: Option<String>,
    excludes: Option<Vec<String>>,
    /// Characters of a text, or entries of a list.
    min_length: Option<usize>,
    max_length: Option<usize>,
}

/// A number, or the name of another field to compare with.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Limit {
    Number(f64),
    Field(String),
}

impl Trial {
    pub fn read(text: &str) -> Result<Trial> {
        let t: Trial = serde_json::from_str(text)?;
        ensure!(!t.cases.is_empty(), "there are no cases to run");
        ensure!(t.runs > 0, "runs must be at least 1");
        const SETTINGS: [&str; 10] = [
            "max_tokens",
            "temperature",
            "top_k",
            "top_p",
            "min_p",
            "repetition_penalty",
            "stop",
            "loops",
            "deadline_ms",
            "template",
        ];
        if let Some(k) = t.settings.keys().find(|k| !SETTINGS.contains(&k.as_str())) {
            bail!("unknown setting {k:?}; the settings are {}", SETTINGS.join(", "));
        }
        for c in t.checks.iter().chain(t.cases.iter().flat_map(|c| &c.checks)) {
            ensure!(!c.is_empty(), "the check on {:?} doesn't say what to check", c.field);
        }
        if let Some(f) = &t.format {
            serde_json::from_value::<Format>(f.clone()).context("reading `format`")?;
        }
        Ok(t)
    }

    /// The first message of every request.
    fn system(&self) -> String {
        let mut s = self.instructions.join();
        if let Some(schema) = self.format.as_ref().filter(|_| self.show_format).and_then(|f| f.get("json_schema")) {
            s += &format!("\n\nAnswer with JSON that follows this schema:\n{schema}");
        }
        s
    }

    fn request(&self, model: &str, case: &Case, seed: usize) -> Result<Request> {
        let mut r = self.settings.clone();
        r.insert("model".into(), model.into());
        r.insert("seed".into(), seed.into());
        r.insert("format".into(), self.format.clone().unwrap_or(Json::Null));
        let system = json!({ "role": "system", "content": self.system() });
        let user = json!({ "role": "user", "content": case.input.join() });
        r.insert("messages".into(), json!([system, user]));
        serde_json::from_value(Json::Object(r)).context("reading `settings`")
    }
}

impl Check {
    fn is_empty(&self) -> bool {
        self.min.is_none()
            && self.max.is_none()
            && self.equals.is_none()
            && self.one_of.is_none()
            && self.contains.is_none()
            && self.excludes.is_none()
            && self.min_length.is_none()
            && self.max_length.is_none()
    }

    /// Adds a message for each way the result breaks this rule.
    fn apply(&self, result: &Json, problems: &mut Vec<String>) {
        let name = if self.field.is_empty() { "the result" } else { &self.field };
        let found = find(result, &self.field);
        if found.is_empty() {
            // An empty list has no entries to break a rule.
            let list = self.field.split_once(".*").map(|(l, _)| l);
            if !list.is_some_and(|l| find(result, l).iter().any(|v| v.is_array())) {
                problems.push(format!("{name} is missing"));
            }
        }
        for v in found {
            self.apply_to(v, name, result, problems);
        }
    }

    fn apply_to(&self, v: &Json, name: &str, result: &Json, problems: &mut Vec<String>) {
        for (limit, low) in [(&self.min, true), (&self.max, false)] {
            let Some(limit) = limit else { continue };
            let (bound, label) = match limit {
                Limit::Number(n) => (Some(*n), n.to_string()),
                Limit::Field(f) => {
                    let n = find(result, f).first().and_then(|v| v.as_f64());
                    (n, n.map_or(format!("{f}, which isn't a number"), |n| format!("{f} ({n})")))
                }
            };
            let word = if low { "below" } else { "above" };
            match (v.as_f64(), bound) {
                (Some(v), Some(b)) if (low && v >= b) || (!low && v <= b) => {}
                (Some(v), Some(_)) => problems.push(format!("{name} is {v}, {word} {label}")),
                (None, _) => problems.push(format!("{name} is {}, not a number", short(v))),
                (_, None) => problems.push(format!("{name} can't be compared with {label}")),
            }
        }
        if let Some(want) = &self.equals
            && v != want
        {
            problems.push(format!("{name} is {}, expected {}", short(v), short(want)));
        }
        if let Some(options) = &self.one_of
            && !options.contains(v)
        {
            problems.push(format!("{name} is {}, which isn't allowed", short(v)));
        }
        let text = v.as_str().map_or_else(|| v.to_string(), str::to_string).to_lowercase();
        if let Some(want) = self.contains.as_ref().filter(|w| !text.contains(&w.to_lowercase())) {
            problems.push(format!("{name} doesn't mention {want:?}"));
        }
        for bad in self.excludes.iter().flatten().filter(|b| text.contains(&b.to_lowercase())) {
            problems.push(format!("{name} mentions {bad:?}"));
        }
        if self.min_length.is_some() || self.max_length.is_some() {
            let n = v.as_array().map_or_else(|| v.as_str().map(|s| s.chars().count()), |a| Some(a.len()));
            match n {
                None => problems.push(format!("{name} is {}, which has no length", short(v))),
                Some(n) if self.min_length.is_some_and(|m| n < m) => {
                    problems.push(format!("{name} is too short ({n})"))
                }
                Some(n) if self.max_length.is_some_and(|m| n > m) => problems.push(format!("{name} is too long ({n})")),
                Some(_) => {}
            }
        }
    }
}

/// Values at a path such as `items.*.name`.
fn find<'a>(v: &'a Json, path: &str) -> Vec<&'a Json> {
    let mut at = vec![v];
    for part in path.split('.').filter(|p| !p.is_empty()) {
        at = at
            .into_iter()
            .flat_map(|v| match (part, v) {
                ("*", Json::Array(a)) => a.iter().collect(),
                ("*", _) => vec![],
                (_, Json::Array(a)) => part.parse::<usize>().ok().and_then(|i| a.get(i)).into_iter().collect(),
                _ => v.get(part).into_iter().collect(),
            })
            .collect();
    }
    at
}

fn short(v: &Json) -> String {
    let s = v.to_string();
    if s.chars().count() <= 60 { s } else { s.chars().take(57).collect::<String>() + "..." }
}

/// One finished request.
struct Outcome {
    text: String,
    done: Done,
    problems: Vec<String>,
}

fn run_one(engine: &Engine, trial: &Trial, case: &Case, request: Request) -> Result<Outcome> {
    let (tx, rx) = mpsc::channel();
    let _running = engine.generate(request, move |e| _ = tx.send(e))?;
    let mut text = String::new();
    let done = loop {
        match rx.recv().context("the engine stopped")? {
            Event::Text(t) => text += &t,
            Event::Done(d) => break d,
            Event::Error(e) => bail!("{e}"),
        }
    };
    let mut problems = vec![];
    if done.reason != Reason::Stop {
        problems.push("cut off before it was finished; raise max_tokens or shorten the format".to_string());
    }
    let wants_json = trial.format.as_ref().is_some_and(|f| f.get("json_schema").is_some());
    let result = if wants_json { serde_json::from_str(&text).ok() } else { Some(Json::String(text.clone())) };
    // Unfinished JSON has already been reported and has no fields to check.
    if let Some(result) = result {
        trial.checks.iter().chain(&case.checks).for_each(|c| c.apply(&result, &mut problems));
    }
    Ok(Outcome { text, done, problems })
}

/// Loads a model and waits for it. Returns how long that took.
fn load(engine: &Engine, model: &str) -> Result<(iris_runtime::Lease, Duration)> {
    let start = std::time::Instant::now();
    let (tx, rx) = mpsc::channel();
    let lease = engine.lease(model, move |s, e| _ = tx.send((s, e.map(str::to_string))))?;
    loop {
        match rx.recv().context("the engine stopped")? {
            (State::Ready, _) => return Ok((lease, start.elapsed())),
            (_, Some(e)) => bail!("{e}"),
            _ => {}
        }
    }
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

struct Summary {
    model: String,
    passed: usize,
    total: usize,
    varied: f32,
    first_ms: f32,
    total_ms: f32,
    speed: f32,
}

/// Runs a trial, prints a report and returns everything as JSON.
pub fn run(engine: &Engine, trial: &Trial) -> Result<Json> {
    let known: Vec<String> = engine.status()?.into_iter().map(|m| m.name).collect();
    let models = if trial.models.is_empty() { &known } else { &trial.models };
    ensure!(!models.is_empty(), "the models folder is empty");
    if let Some(m) = models.iter().find(|m| !known.contains(m)) {
        bail!("there is no model {m:?}; there are {}", known.join(", "));
    }
    // Mistakes in the settings or the format should show before a model spends time loading.
    trial.request(&models[0], &trial.cases[0], 0)?;

    println!("\nInstructions sent with every request:\n\n{}", trial.system());
    let (mut summaries, mut saved) = (vec![], vec![]);
    for model in models {
        println!("\n=== {model}");
        let (lease, took) = load(engine, model)?;
        println!("loaded in {:.1} s", took.as_secs_f32());
        let mut all: Vec<Outcome> = vec![];
        let mut varied = vec![];
        for (n, case) in trial.cases.iter().enumerate() {
            println!("\n{}. {}", n + 1, case.input.join().replace('\n', "\n   "));
            let mut seen = HashSet::new();
            for run in 0..trial.runs {
                let o = run_one(engine, trial, case, trial.request(model, case, run)?)?;
                let mark = if o.problems.is_empty() { "ok " } else { "BAD" };
                println!(
                    "   {mark} {:>5.0} ms  {}",
                    o.done.total_ms,
                    o.text.trim().replace('\n', "\n                 ")
                );
                o.problems.iter().for_each(|p| println!("                 - {p}"));
                seen.insert(o.text.trim().to_string());
                saved.push(json!({
                    "model": model, "case": n + 1, "run": run + 1, "input": case.input.join(), "text": o.text,
                    "problems": o.problems, "stats": o.done,
                }));
                all.push(o);
            }
            varied.push(seen.len() as f32 / trial.runs as f32);
        }
        drop(lease);
        let of = |f: fn(&Done) -> f32| median(all.iter().map(|o| f(&o.done)).collect());
        summaries.push(Summary {
            model: model.clone(),
            passed: all.iter().filter(|o| o.problems.is_empty()).count(),
            total: all.len(),
            varied: varied.iter().sum::<f32>() / varied.len() as f32,
            first_ms: of(|d| d.first_token_ms.unwrap_or(d.total_ms)),
            total_ms: of(|d| d.total_ms),
            speed: of(|d| d.output_tokens as f32 / d.total_ms * 1e3),
        });
        if models.len() > 1 {
            engine.unload(model)?; // so that models don't compete for memory
        }
    }

    let wide = summaries.iter().map(|s| s.model.len()).max().unwrap_or(0).max(5);
    println!(
        "\n{:<wide$}  {:>12}  {:>9}  {:>11}  {:>9}  {:>8}",
        "model", "followed", "different", "first word", "finished", "tokens/s"
    );
    for s in &summaries {
        println!(
            "{:<wide$}  {:>12}  {:>8.0}%  {:>8.0} ms  {:>6.0} ms  {:>8.0}",
            s.model,
            format!("{} of {}", s.passed, s.total),
            s.varied * 100.0,
            s.first_ms,
            s.total_ms,
            s.speed
        );
    }
    println!("\nfollowed: results that kept to the format and every check. different: how many of the repeats of a");
    println!("case were not the same. Times are medians. No check can tell whether a result is good: read some.");
    Ok(json!({ "instructions": trial.system(), "results": saved }))
}

/// `try <trial.json> [config.json] [--save <results.json>]`
pub fn command(registry: Registry, args: &[&str]) -> Result<()> {
    let mut args = args.to_vec();
    let save = match args.iter().position(|a| *a == "--save") {
        Some(i) if i + 1 < args.len() => {
            let path = args[i + 1].to_string();
            args.drain(i..i + 2);
            Some(path)
        }
        Some(_) => bail!("--save needs a file name"),
        None => None,
    };
    let (path, config) = match args[..] {
        [path] => (path, crate::ServerConfig::default()),
        [path, config] => (path, crate::load_config(config)?),
        _ => bail!("usage: try <trial.json> [config.json] [--save <results.json>]"),
    };
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    let trial = Trial::read(&text).with_context(|| format!("reading {path}"))?;
    let engine = Engine::start(config.gpu, registry, config.engine)?;
    println!("using {}", engine.gpu_name());
    let results = run(&engine, &trial)?;
    if let Some(p) = save {
        std::fs::write(&p, serde_json::to_vec_pretty(&results)?).with_context(|| format!("writing {p}"))?;
        println!("saved every result to {p}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn problems(check: Json, result: Json) -> Vec<String> {
        let mut p = vec![];
        serde_json::from_value::<Check>(check).unwrap().apply(&result, &mut p);
        p
    }

    #[test]
    fn checks_find_what_they_should() {
        let r = json!({ "name": "Tide Hook", "cost": 40, "value": 55, "tags": ["sea", "iron"], "parts": [{ "n": 2 }, { "n": 9 }], "none": [] });
        for good in [
            json!({ "field": "cost", "min": 40, "max": 40 }),
            json!({ "field": "cost", "max": "value" }),
            json!({ "field": "name", "contains": "tide", "excludes": ["fire"], "max_length": 9 }),
            json!({ "field": "tags", "min_length": 2, "max_length": 2 }),
            json!({ "field": "tags.*", "one_of": ["sea", "iron", "wood"] }),
            json!({ "field": "parts.1.n", "equals": 9 }),
            json!({ "field": "none.*.n", "min": 1 }),
        ] {
            assert_eq!(problems(good.clone(), r.clone()), [""; 0], "{good}");
        }
        for (bad, message) in [
            (json!({ "field": "cost", "min": 41 }), "cost is 40, below 41"),
            (json!({ "field": "value", "max": "cost" }), "value is 55, above cost (40)"),
            (json!({ "field": "parts.*.n", "max": 5 }), "parts.*.n is 9, above 5"),
            (json!({ "field": "weight", "min": 0 }), "weight is missing"),
            (json!({ "field": "name", "min": 0 }), "name is \"Tide Hook\", not a number"),
            (json!({ "field": "cost", "max": "name" }), "cost can't be compared with name, which isn't a number"),
            (json!({ "field": "name", "excludes": ["HOOK"] }), "name mentions \"HOOK\""),
            (json!({ "field": "tags", "min_length": 3 }), "tags is too short (2)"),
            (json!({ "field": "cost", "max_length": 3 }), "cost is 40, which has no length"),
        ] {
            assert_eq!(problems(bad.clone(), r.clone()), [message], "{bad}");
        }
        assert_eq!(
            problems(json!({ "contains": "storm" }), json!("A calm day")),
            ["the result doesn't mention \"storm\""]
        );
    }

    #[test]
    fn mistakes_in_the_file_are_explained() {
        let read = |v: Json| format!("{:#}", Trial::read(&v.to_string()).unwrap_err());
        let with = |k: &str, v: Json| {
            let mut t = json!({ "instructions": ["a", "b"], "cases": [{ "input": "x" }] });
            t[k] = v;
            t
        };
        assert!(Trial::read(&with("runs", json!(1)).to_string()).is_ok());
        assert!(read(with("cases", json!([]))).contains("no cases"));
        assert!(read(with("settings", json!({ "temprature": 1 }))).contains("temprature"));
        assert!(read(with("checks", json!([{ "field": "a" }]))).contains("doesn't say what to check"));
        assert!(read(with("checks", json!([{ "field": "a", "mx": 1 }]))).contains("mx"));
        assert!(read(with("format", json!({ "json": {} }))).contains("format"));
    }
}
