# Iris

An LLM inference server for any dynamic system in a game, written in Rust. Your game sends a request, and gets back text or
structured data it can act on: a generated event, an item, a quest, a decision, a line of dialogue. What it is used for is up to
you; nothing in Iris assumes one kind of feature. It runs on another machine over your network (or in the
cloud), so it never competes with your game for VRAM or frame time.

- **Any Vulkan 1.3 GPU.** Fast paths for GPUs with matrix hardware, a fallback for the rest.
- **Loads on demand.** A model loads when your game opens a feature and unloads when nobody needs it.
- **Larger than VRAM.** Mixture-of-experts models keep their experts in system RAM and the busy ones in VRAM, at good speed.
  Dense models can spill over too, but become much slower.
- **Tables on disk.** Engram tables are read straight from the SSD and take no VRAM or RAM.
- **Baked prompts.** Process a feature's fixed instructions once, such as rules, lore or an item catalogue; every later request
  skips them, even after a restart.
- **Structured output.** Results your game can read directly, held to a JSON Schema, a list of choices, a regex or a grammar, unless cut off by a limit.
- **Many players at once.** Requests share each GPU step, with priorities, deadlines and cancellation.

**Status: early.** Dense, mixture-of-experts, Engram, looped, linear-attention (hybrid) and sparse-attention models work. It has been tested
on an NVIDIA RTX 2060 and an Intel UHD 630. One real model has been run so far, Qwen2.5-1.5B-Instruct: with 8-bit weights it is
practically as good as the original. AMD GPUs are untested. See
[ARCHITECTURE.md](ARCHITECTURE.md).

## Try it

You need Rust, CMake, a C++ compiler and a Vulkan driver. This starts a server with a tiny random model, so there is
nothing to download. It writes nonsense, but in the right format, which is enough to build a game client against.

```sh
cargo run --release -p iris-server --example demo serve
```

```sh
curl localhost:7878/v1/generate -H 'Content-Type: application/json' -d '{
  "model": "demo", "prompt": "The players have won three fights in a row. The next event is:",
  "format": {"choice": ["ambush", "storm", "merchant", "calm"]}
}'
```

[PROTOCOL.md](PROTOCOL.md) describes everything a client can do.

## Test a feature before building it

`try` runs sample requests for something your game needs, checks the results against your rules, and compares models. You
write one JSON file and no game code. [TRYING.md](TRYING.md) explains it, and `trials/` has two examples.

```sh
cargo run --release -- try trials/loot.json config.json
```

## Add a model

**Iris ships with no model support.** You add the architecture you want with a small Rust adapter, usually under 100
lines. You can write it yourself, but the quickest way is to give a coding agent this prompt with your model's link:

````text
Add support for a model to the Iris inference engine.

Model: <Hugging Face link>
Iris source: <path to this repository>

Read these first, in the Iris repository:
- ARCHITECTURE.md, the sections "Models" and "Correctness"
- crates/iris-model/src/lib.rs and blocks.rs: every operation available
- crates/iris-testkit/src/lib.rs: ExampleDecoder is a complete adapter to copy from; ExampleMoe,
  ExampleEngram and ExampleHybrid show experts, on-disk tables and linear attention, ExampleHead a guessing
  head (multi-token prediction),
  and ExampleCombined wires everything together
- tools/make_reference.py: how a reference test is made without downloading weights

Rules:
- Do not download model weights without asking me. Tell me the name, source and size first. The config, the
  safetensors index and the reference code are small and enough to write the adapter.
- Check the model's license and tell me anything that restricts using it in a game.
- Do not change the Iris repository. Work in a new crate next to it that depends on it by path.
- Never approximate. If the model needs something Iris lacks, stop and tell me exactly what is missing.

Steps:
1. Read the model's config.json, tensor names and shapes, and its reference implementation (in Hugging Face
   transformers or the model's own repository).
2. List every operation it uses, in order, and match each to an Iris operation. Look closely at: normalization type
   and position, bias terms, attention scaling, head size, rotary position details (theta, scaling, partial or
   interleaved rotation), extra norms on queries and keys, guessing heads (`mtp_*` or `num_nextn_predict_layers`), embedding or logit scaling, tied embeddings, and layers
   that differ from the others. Show me this list before writing code.
3. Create a crate `iris-<model>` with a struct that implements `iris_model::Adapter`. Read every size from the
   config; do not hard-code them. Return an error for config options you don't support.
4. Add a main.rs:
       fn main() {
           iris_server::main(iris_runtime::Registry::new().with("<architectures[0] from config.json>", MyAdapter))
       }
5. Test it without real weights:
   a. Adapt make_reference.py to build a tiny random version of this architecture with the reference code, and
      compare. The CPU backend must match within 1e-4, as in `matches_hugging_face` in
      crates/iris-testkit/tests/dense.rs.
   b. Run `iris_testkit::conformance` on the plan, in 8-bit and 4-bit.
   Do not loosen any limit to make a test pass.
6. Tell me the commands to download, convert and serve the model:
       cargo run --release -- convert <downloaded folder> models/<name>.iris
       cargo run --release -- serve
````

**From a GGUF file:** `convert` also accepts a folder with one `.gguf` file, with weights in F32, F16, BF16, Q8_0, Q6_K,
Q5_K, Q4_K, Q4_0, IQ4_XS or IQ3_XXS. Keep the default 8 bits for those with fewer: rounding a second time to `--q4` costs quality. Put `config.json`, `tokenizer.json` and the other small files of the
original model next to it, and add `gguf_name` to the adapter, because GGUF files name their tensors differently.

What an adapter can use today: attention with shared key/value heads, with or without rotary positions (full or partial), query/key normalization,
gating and sliding windows; sparse attention over scored blocks; linear attention (gated DeltaNet, also with several updates per token); parallel residual streams; RMS norm, linear layers, biases, feed-forward layers, mixture of experts, on-disk n-gram
tables (Engram), causal depthwise convolutions, gating, common activations, scaling, tied embeddings, and looped blocks with vectors that depend on the pass. Matrix
input widths must be multiples of 32 and head sizes multiples of 8. Extra layers for guessing ahead
(multi-token prediction, MTP) are described with `finish_with_head`. Not available yet: layer norm, and vision
or audio input.

### 8 or 4 bits?

Measured with Qwen2.5-1.5B-Instruct on 2,048 tokens of text (lower perplexity is better):

| | Perplexity | Size |
|---|---|---|
| Original, 16-bit | 26.81 | 3.09 GB |
| 8-bit, the default | 26.88 | 1.65 GB |
| 4-bit (`--q4`) | 29.06 | 0.99 GB |

With LFM3-1.7B, converted from its 8-bit GGUF file: 25.22 for those weights in the original code, 25.24 in Iris with 8 bits
(1.86 GB), and 27.41 with 4 bits (1.12 GB). Compare numbers only within one model.

Use 8 bits if the model fits. Small models suffer more from 4 bits than large ones.

## Set the context size

The context is how much a model can take in and write in one request, in tokens (about ¾ of an English word each). It is
**32k by default**, or the model's own maximum if that is lower. Set it for each model:

```sh
<your server> ctx                               # show every model's context, maximum and memory use
<your server> ctx my-model 128k                 # use a preset
<your server> ctx my-model --exact 50000        # use any other number
<your server> ctx my-model max                  # as much as the model supports
<your server> ctx my-model default              # back to the default
<your server> ctx small large 64k --seqs 4      # several models, and at most 4 requests at once for each
```

Presets: `4k` `8k` `16k` `24k` `32k` `64k` `128k` `256k` `512k` `1024k`. 1k is 1,024 tokens, and `4096` works as well as `4k`. Use
`all` for every model. If your server uses a config file, put it last: `ctx my-model 128k config.json`.

- **A size above the model's maximum** is lowered to that maximum, with a warning. If a model doesn't state one, Iris says so and
  uses your number.
- **Each running request takes memory for a whole context.** `ctx` shows how much. If the GPU can't hold `seqs` of them, Iris keeps
  the context you chose and runs fewer at once; the rest wait their turn.
- **A running server follows by itself** once the model has nothing to do. The setting is stored next to the model, in
  `<model>.settings.json`, so it moves with it. `ctx` in the config file changes the default for models without their own.
- **Longer prompts take longer to read.** [Bake](#bake-your-instructions) the part that stays the same.

## Run a server

```sh
export IRIS_TOKEN=$(openssl rand -hex 32)
cargo run --release -- serve config.json
```

```json
{
  "listen": "0.0.0.0:7878",
  "engine": { "models": "models", "cache": "cache", "seqs": 16, "hot_idle": 60 }
}
```

Every setting is optional. `seqs` is the most requests that run at once per model. `vram_mb` limits each model's VRAM; the rest of its weights stay in system RAM. `vram_headroom_mb`, 500 by
default, always stays free for the driver, the desktop and other programs. `precision` can be `fast` or `precise`. `kv_bits` is 8
by default: requests in progress take half the memory of `16`, with nearly the same quality. All
settings are documented in [`Config`](crates/iris-runtime/src/engine.rs).

Iris won't listen beyond your own machine without a token. It doesn't encrypt traffic itself, so on the internet put it
behind a TLS proxy. **Never ship the token inside your game:** players' machines should talk to your game server, and
your game server to Iris.

## Bake your instructions

Most of what a game sends is the same every time: rules, lore, an item catalogue, the format to answer in. Bake that part once, and
requests that start with it skip reading it.

```sh
curl http://127.0.0.1:7878/v1/models/my-model/prefixes -H "Authorization: Bearer $IRIS_TOKEN" -H "Content-Type: application/json" \
  -d '{"name": "world-events", "messages": [{"role": "system", "content": "You choose the next event..."}]}'
```

Then send requests as usual, with exactly the same system message first. Iris finds the baked part by itself.

Time to the first word, with about 250 tokens of instructions on an RTX 2060:

| | Not baked | Baked |
|---|---|---|
| Dory 2.0 4B, 4 loops | 580 ms | 140 ms |
| Qwen3.5-2B | 130 ms | 35 ms |
| LFM3-1.7B | 27 ms, as it had just read them | 27 ms |

- **Do this for models with linear attention,** such as Qwen 3.5 or Dory. They can't go back to an earlier point, so without baking
  they read the instructions again for every request. Others reuse what they have read lately, and baking helps them after a
  restart, or when much else has been asked in between.
- **Bake when the game or server starts.** It is saved on disk, so doing it again costs little, and changed instructions are picked
  up that way. Bake again after replacing the model file.
- **Every character counts.** Put what changes, such as the player's name or the time, into the user message.
- **Check `cached_tokens`** in a reply. If it is 0, the start of the prompt didn't match.

[PROTOCOL.md](PROTOCOL.md#reusing-prompts) has the details.

## Run in a container

For a cloud host. The image holds Iris with your adapter and the Vulkan drivers for AMD and Intel; NVIDIA's comes from the host. Models
stay outside, so the image is small and contains nobody else's work.

```sh
docker build -t iris --build-context adapter=../iris-mymodel .     # run in this repository

export IRIS_TOKEN=$(openssl rand -hex 32)
docker run -d --name iris --restart unless-stopped --runtime nvidia -p 7878:7878 -e IRIS_TOKEN \
  -v "$PWD/models:/data/models" -v iris-cache:/data/cache iris

docker exec iris iris ctx my-model 128k /etc/iris/config.json      # any command works this way
```

- **The adapter's `Cargo.toml` must refer to Iris as `../iris-engine/...`.** Without `--build-context` you get a demo that writes nonsense,
  which is enough to test a host.
- **NVIDIA:** the host needs the driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
  Use `--runtime nvidia`, or `--device nvidia.com/gpu=all`. With only `--gpus all`, some versions leave out what Vulkan needs.
  Check with `docker run --rm --runtime nvidia iris gpus`.
- **AMD and Intel:** use `--device /dev/dri --group-add $(stat -c %g /dev/dri/renderD128)` instead of `--runtime nvidia`. Not tested yet.
- **Settings:** mount your own file over `/etc/iris/config.json`. Keep `/data/models` and `/data/cache` in it. The server runs as user 1000,
  who must be able to write to both folders to set context sizes and bake prompts.
- **Health checks:** `GET /health` needs no token. The server stops cleanly when Docker asks it to.
- **The port isn't encrypted.** On the internet, publish it as `-p 127.0.0.1:7878:7878` and put a TLS proxy in front.

## Develop

`cargo test --release` needs a GPU but no downloads. `IRIS_GPU=0` picks one; `cargo run --release -p iris-server --example
demo gpus` lists them. For speed, see the `bench` example in `iris-testkit` and `latency` in `iris-runtime`.

## License

[MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), whichever you prefer. Use it for anything, including commercial and
closed-source games. Models have their own licenses.
