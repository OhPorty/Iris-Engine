//! The Iris network server. A server binary is a few lines, because Iris ships without models:
//!
//! ```no_run
//! fn main() {
//!     let registry = iris_runtime::Registry::new(); // .with("SomeArchitecture", MyAdapter)
//!     iris_server::main(registry)
//! }
//! ```
//!
//! See PROTOCOL.md for the messages.
mod ctx;
mod http;
mod trial;
mod ws;

pub use trial::{Trial, run as run_trial};

use anyhow::{Context, Result, bail, ensure};
use iris_gpu::Gpu;
use iris_runtime::{Config, Engine, Registry};
use serde::Deserialize;
use std::{net::SocketAddr, path::Path, process::exit, sync::Arc};

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ServerConfig {
    pub listen: SocketAddr,
    /// Clients must send `Authorization: Bearer <token>`. Better set through `IRIS_TOKEN`.
    pub token: Option<String>,
    /// Which GPU to use; see `gpus`. Defaults to the first discrete one.
    pub gpu: Option<usize>,
    pub engine: Config,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig { listen: ([127, 0, 0, 1], 7878).into(), token: None, gpu: None, engine: Config::default() }
    }
}

pub(crate) struct App {
    pub engine: Engine,
    pub token: Option<String>,
}

const USAGE: &str = "\
usage:
  serve [config.json]                    start the server
  convert <model folder> <out.iris> [--q4]
                                         convert a Hugging Face model (8-bit unless --q4)
  try <trial.json> [config.json] [--save <results.json>]
                                         test a game feature on your models; see TRYING.md
  ctx [<model>... <size>] [config.json]  show or set how long conversations can be; see ctx --help
  gpus                                   list usable GPUs

IRIS_TOKEN sets the access token. It is required to listen on anything but this machine.";

/// Runs the command line and exits.
pub fn main(registry: Registry) -> ! {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let result = match args[..] {
        ["serve"] => start(registry, ServerConfig::default()),
        ["serve", path] => load_config(path).and_then(|c| start(registry, c)),
        ["convert", src, dst] => convert(&registry, src, dst, iris_store_format(false)),
        ["convert", src, dst, "--q4"] => convert(&registry, src, dst, iris_store_format(true)),
        ["try", ref rest @ ..] => trial::command(registry, rest),
        ["ctx", "--help"] => {
            println!("{}", ctx::USAGE);
            Ok(())
        }
        ["ctx", ref rest @ ..] => ctx::command(&registry, rest),
        ["gpus"] => Gpu::list().map(|l| l.iter().enumerate().for_each(|(i, c)| println!("{i}: {}", c.name))),
        _ => {
            eprintln!("{USAGE}");
            exit(2)
        }
    };
    if let Err(e) = result {
        eprintln!("error: {e:#}");
        exit(1)
    }
    exit(0)
}

fn load_config(path: &str) -> Result<ServerConfig> {
    let text = std::fs::read_to_string(path).with_context(|| format!("reading {path}"))?;
    serde_json::from_str(&text).with_context(|| format!("reading {path}"))
}

fn iris_store_format(q4: bool) -> iris_store::Format {
    if q4 { iris_store::Format::Q4 } else { iris_store::Format::Q8 }
}

fn convert(registry: &Registry, src: &str, dst: &str, format: iris_store::Format) -> Result<()> {
    iris_runtime::convert(registry, Path::new(src), Path::new(dst), format, |i, n| {
        eprint!("\r{i} of {n} tensors");
    })?;
    eprintln!("\nwrote {dst}");
    Ok(())
}

fn start(registry: Registry, mut config: ServerConfig) -> Result<()> {
    if let Ok(t) = std::env::var("IRIS_TOKEN") {
        config.token = Some(t);
    }
    tokio::runtime::Runtime::new()?.block_on(async {
        let listener = tokio::net::TcpListener::bind(config.listen)
            .await
            .with_context(|| format!("listening on {}", config.listen))?;
        println!("listening on {}", listener.local_addr()?);
        // Containers and service managers ask with SIGTERM.
        let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?;
        serve(registry, config, listener, async move {
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = term.recv() => {}
            }
        })
        .await
    })
}

/// Serves until `stop` resolves.
pub async fn serve(
    registry: Registry,
    config: ServerConfig,
    listener: tokio::net::TcpListener,
    stop: impl Future<Output = ()> + Send + 'static,
) -> Result<()> {
    let token = config.token.filter(|t| !t.is_empty());
    if let Some(t) = &token {
        ensure!(t.len() >= 16, "the token must be at least 16 characters");
    } else if !listener.local_addr()?.ip().is_loopback() {
        bail!("refusing to listen on the network without a token; set IRIS_TOKEN");
    }
    let engine = tokio::task::spawn_blocking(move || Engine::start(config.gpu, registry, config.engine)).await??;
    println!("using {}", engine.gpu_name());
    let app = Arc::new(App { engine, token });
    let (closing, closed) = tokio::sync::oneshot::channel::<()>();
    let graceful = async move {
        stop.await;
        let _ = closing.send(());
    };
    // Open WebSockets would hold a graceful shutdown forever, so they get two seconds.
    let limit = async {
        let _ = closed.await;
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
    };
    tokio::select! {
        r = axum::serve(listener, http::router(app)).with_graceful_shutdown(graceful) => r?,
        _ = limit => {}
    }
    Ok(())
}
