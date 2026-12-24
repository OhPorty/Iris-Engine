//! A server with a tiny random model, for developing a client without downloading anything. It writes
//! nonsense, but in the right format: `cargo run --release --example demo`.
use iris_testkit::{EXAMPLE_ARCHITECTURE, ExampleDecoder, tiny_model};

fn main() -> anyhow::Result<()> {
    std::fs::create_dir_all("models")?;
    if !std::path::Path::new("models/demo.iris").exists() {
        tiny_model("models/demo.iris".as_ref(), 7)?;
    }
    iris_server::main(iris_runtime::Registry::new().with(EXAMPLE_ARCHITECTURE, ExampleDecoder))
}
