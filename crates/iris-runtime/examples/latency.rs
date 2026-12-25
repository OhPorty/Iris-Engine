//! Measures what a player would feel, with a large random model: `cargo run --release --example latency`.
use anyhow::Result;
use iris_runtime::{Config, Done, Engine, Event, Level, Prompt, Registry, Running, State};
use iris_testkit::{EXAMPLE_ARCHITECTURE, ExampleDecoder, TempDir, large_model};
use serde_json::{Value, json};
use std::{
    sync::mpsc::{Receiver, channel},
    time::{Duration, Instant},
};

fn send(e: &Engine, extra: Value) -> Result<(Running, Receiver<Event>)> {
    let mut v = json!({ "model": "large", "temperature": 0 });
    v.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    let (tx, rx) = channel();
    Ok((e.generate(serde_json::from_value(v)?, move |v| _ = tx.send(v))?, rx))
}

fn wait(rx: &Receiver<Event>) -> Done {
    loop {
        match rx.recv().unwrap() {
            Event::Text(_) => {}
            Event::Done(d) => return d,
            Event::Error(e) => panic!("{e}"),
        }
    }
}

fn load(e: &Engine, level: Level, want: State) -> Result<f32> {
    let t = Instant::now();
    e.prewarm("large", level)?;
    loop {
        let s = &e.status()?[0];
        anyhow::ensure!(s.error.is_none(), "{:?}", s.error);
        if s.state == want {
            return Ok(t.elapsed().as_secs_f32());
        }
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn main() -> Result<()> {
    let dir = TempDir::new()?;
    println!("writing random weights...");
    large_model(&dir.0.join("large.iris"), iris_store::Format::Q8)?;
    let config =
        Config { models: dir.0.clone(), cache: dir.0.join("cache"), seqs: 16, ctx: 2048, ..Default::default() };
    let e = Engine::start(None, Registry::new().with(EXAMPLE_ARCHITECTURE, ExampleDecoder), config)?;
    println!("{}, {:.2} GB, 8-bit", e.gpu_name(), e.status()?[0].bytes as f32 / 1e9);
    println!("disk to system memory: {:.2} s", load(&e, Level::Warm, State::Warm)?);
    println!("system memory to VRAM: {:.2} s", load(&e, Level::Ready, State::Ready)?);

    let words = json!({ "regex": "[a-z ]{1000}" });
    let rules = "A zone gets one major event at a time, by day or night. ".repeat(18); // 1,008 tokens
    let (_r, rx) = send(&e, json!({ "prompt": format!("{rules}Begin."), "max_tokens": 1, "format": words }))?;
    println!("first token after a 1,014-token prompt: {:.0} ms", wait(&rx).first_token_ms.unwrap());
    e.unload("large")?;
    load(&e, Level::Ready, State::Ready)?;
    let (tx, rx) = channel();
    let _r = e.bake("large", "rules", &Prompt::Prompt(rules), None, move |v| _ = tx.send(v))?;
    println!("baking it: {:.0} ms", wait(&rx).total_ms);
    e.unload("large")?;
    load(&e, Level::Ready, State::Ready)?;
    for name in ["baked, first use after loading", "baked, already in VRAM"] {
        let (_r, rx) = send(&e, json!({ "prefix": "rules", "prompt": "Begin.", "max_tokens": 1, "format": words }))?;
        println!("first token, {name}: {:.0} ms", wait(&rx).first_token_ms.unwrap());
    }

    let schema = json!({
        "type": "object", "additionalProperties": false, "required": ["event", "zone", "announcement", "danger"],
        "properties": {
            "event": { "enum": ["storm", "raid", "market", "calm"] }, "zone": { "enum": ["harbour", "forest"] },
            "announcement": { "type": "string", "minLength": 40, "maxLength": 40 }, "danger": { "enum": ["low", "high"] },
        },
    });
    let (_r, rx) = send(&e, json!({ "prefix": "rules", "prompt": "Decide:", "format": { "json_schema": schema } }))?;
    let d = wait(&rx);
    println!("JSON result: {} tokens, {} forced, {:.0} ms", d.output_tokens, d.forced_tokens, d.total_ms);

    for requests in [1, 4, 16] {
        let ask = |i: usize| {
            send(
                &e,
                json!({ "prefix": "rules", "prompt": format!("Zone {i}, midnight."), "max_tokens": 100, "format": words }),
            )
        };
        let t = Instant::now();
        let all = (0..requests).map(ask).collect::<Result<Vec<_>>>()?;
        let done: Vec<_> = all.iter().map(|(_, rx)| wait(rx)).collect();
        let total = done.iter().map(|d| d.output_tokens).sum::<usize>() as f32 / t.elapsed().as_secs_f32();
        let slowest = done.iter().filter_map(|d| d.first_token_ms).fold(0.0, f32::max);
        println!("{requests:>2} requests: slowest first token {slowest:.0} ms, {total:.0} tokens/s in total");
    }
    Ok(())
}
