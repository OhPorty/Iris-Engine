# Iris architecture

Iris is an open-source LLM inference server, written in Rust, for any dynamic system in a game. It runs on a different
machine from the game (LAN in development, cloud in production), so it never competes with the
game for VRAM or frame time. The Unreal plugin will live in its own repository and talk to Iris
over the network protocol described here.

Status: dense, mixture-of-experts, Engram, looped, linear-attention and sparse-attention models work end to end, from a network request to
generated text, and may be larger than VRAM. Four real
models have been run: Qwen2.5-1.5B-Instruct, LFM3-1.7B, Dory 2.0 4B, a looped hybrid, and Qwen3.5-2B with its MTP head. `spikes/vulkan-kernels` is the original kernel test.

## Decisions

| Topic | Decision | Why |
|---|---|---|
| Engine | Written from scratch | No code, format or design from an existing runtime |
| GPU | Vulkan 1.3 compute only, through `ash` and our own GLSL shaders | One backend for NVIDIA, AMD and Intel; kernel test shows it can reach the memory limit |
| CPU | Slow, simple reference backend | Used to check GPU results, not to serve |
| Models | None included | Developers add their own with the adapter guide |
| Weights | Safetensors or GGUF in, converted once to `.iris` | Those are the usual formats on Hugging Face; `.iris` is laid out for fast loading |
| Scale | Batching from the start | A single-player game is a batch of one; an MMO adds servers |
| License | MIT OR Apache-2.0 | Commercial and closed-source use allowed; Apache adds a patent grant |

## Crates

```
iris-server    working   HTTP and WebSocket, access token, command line
iris-runtime   working   model lifecycle, scheduler, prompt cache, constrained decoding, converter
iris-model     working   adapter API, block library, plan builder
iris-store     working   .iris files, quantization, safetensors and GGUF reading, on-disk lookup tables
iris-gpu       working   Vulkan device, memory, kernels, executor
iris-cpu       working   reference backend
iris-testkit   working   conformance tests and benchmark
```

Dependencies point downward only. Nothing below `iris-model` knows a model's name.

## Models

An adapter supplies three things:

1. **Config:** parse the model's `config.json` into a typed struct.
2. **Weights:** map tensor names to block parameters.
3. **Graph:** assemble blocks into a plan.

```rust
fn build(cfg: &Config, b: &mut PlanBuilder) {
    b.embed(..);
    b.repeat(Loops::runtime(1..=4), |b| {   // looped models only
        for i in 0..cfg.layers {
            if cfg.has_engram(i) { b.engram(..); }
            b.attention(..);                // or linear_attention, or a custom block
            b.ffn(..);                      // or moe
        }
    });
    b.head(..);
}
```

Blocks expand into about 18 simple operations (`Op`), which are all a backend has to implement. Values that are
never needed at the same time share a buffer. The commands for each batch shape are recorded once and replayed, so
a decode step costs the CPU almost nothing. A `CustomBlock` trait for layers the library doesn't have is planned.

Current limits: matrix input widths must be multiples of 32, head sizes multiples of 8 (16 for the fast path), and
only rotary positions and RMS normalization are built in.

### Adding a model with a coding agent

[README.md](README.md) has a prompt to give a coding agent along with a Hugging Face link. The adapter lives in a crate of
its own, next to Iris, with a `main` that registers it and calls `iris_server::main`.

## Sequence state

What a sequence carries between steps comes in three kinds, each kept per loop pass:

- **Attention:** keys and values of every position, in 8 bits with a 16-bit scale for every 32 values (`kv_bits`). With LFM3-1.7B
  perplexity goes from 25.23 to 25.24, and prefill at 26,000 tokens from 2,490 to 2,440 tokens/s. Matrix hardware can't
  multiply 8-bit by 16-bit numbers, so blocks of 32 positions are unpacked for a pair of heads at a time. Can be cut back to
  any earlier token.
- **Convolution:** recent inputs. Models that can be cut back keep what the convolution can reach plus
  4,096 positions, so a conversation can drop up to that many tokens; otherwise only what it can still reach is kept.
- **Recurrent:** a fixed amount of numbers rewritten at every token, as in linear attention.

A model with recurrent state can only continue from exactly where a sequence is. The engine therefore reuses a cached
conversation or baked prompt only if the new prompt contains all of it. Continuing a conversation is as cheap as ever, but
asking a different second question about the same cached text is not, unless the shared part was baked.

## Architecture features

**Dense.** Fused kernels, memory planned at load, no allocation per token.

**MoE.** Routing happens entirely on the GPU, with no round trip to the CPU. Each token's best experts are picked, the
(token, expert) pairs are grouped by expert, and each group is padded to 16 so it fits the matrix kernels. The GPU then
sizes its own dispatches, so only experts that were chosen do any work. Router scores are always computed without rounding,
because a small error there can pick a different expert.

**Engram.** Tables stay on the SSD and are read row by row with direct I/O, so they use neither VRAM nor the OS cache.

- The adapter supplies a `RowPicker`: recent token ids in, row numbers out. Every model family hashes differently, and this
  is ordinary Rust code. The rest of the layer is built from normal operations.
- Work before the table's layer starts at once. The GPU itself waits, at that layer, for a signal that the rows are there.
- The rest of a prompt is known in advance, so its rows are fetched while the GPU works on the part before.
- Recently used rows are kept in system RAM, 64 MB per table by default (`table_cache_mb`).

Published measurements explain why the layer matters: with 128 sessions on DeepSeek-V4.1, layer 14 had about 9.3 ms before
it needed its rows, enough for an uncached 2-4 ms read, but layer 1 had only 0.3 ms [1].

**Linear attention.** Gated DeltaNet, the kind used by several published hybrid models. Each head keeps a matrix whose
columns never interact, so every column is one GPU thread that goes through a sequence's tokens in order. Decode speed hardly
depends on the length of the conversation. Because errors carry over from token to token, the few numbers that control how
much is forgotten are computed from unrounded inputs, and by default the whole model runs in precise mode.

**Sparse attention.** Tokens are grouped into blocks, each with one averaged key. A new token scores all earlier blocks and attends
only to the best, up to a budget, plus everything after the last complete block. Single tokens read just the chosen blocks. For
prompts, 16 tokens are computed together, and a stretch is skipped only if none of them chose it, so prompts gain less. Block scores
can tie, because negative ones count as zero; the earliest block then wins.

**Parallel residual streams** (hyper-connections) need nothing special: a value can be repeated, gated per stream, and merged.

**Looping.** Loop count is a request setting, the model's maximum by default, and part of every cache key. KV is kept per loop by
default. An adapter may opt in to keeping only the last loop's KV while decoding: with Ouro this
cut the cache 4x and barely moved GSM8K, but cost 2 points on MATH-500. Sharing KV during prefill cost
over 10 points on GSM8K [2], so Iris won't offer it.

**Loop drafting.** A looped model guesses up to three tokens with its fewest loops, then checks them all in one step with the loops
the request asked for. Every token that is kept was chosen from that full result, so drafting changes the speed and not the text. The
guesses borrow the first pass's cache and state, so they need none of their own.

- Recurrent state can't be rewound, so while tokens are checked the GPU saves a copy after each one, and the engine goes on from the
  copy after the last right guess. That is up to four copies instead of one. If they would push weights out of VRAM, drafting is off.
- The engine times steps and guesses as it runs and keeps count of how often guesses are right, separately for free text and formats.
  It drafts only while that is clearly faster, with few requests writing at once.
- `draft: false` in the config turns it off. `guessed_tokens` in each reply says how many guesses were right.

With Dory 2.0 4B at 4 loops, RTX 2060, one request, before later speedups: reasoning went from 18.5 to 23.0 tokens/s, free text from
18.3 to 20.2, and JSON from 23.9 to 24.3. One loop costs 24 ms, four cost 54, and checking four tokens costs 83, so even perfect guesses would give 1.4 times.

**Guessing heads (multi-token prediction, MTP).** Many models come with a layer or two trained to guess the token after next from the
model's state after one token and the embedding of the next. An adapter describes them with `PlanBuilder::finish_with_head`. They use
the same check as loop drafting, but a guess costs one layer and the output matrix instead of a whole loop.

- The head has a history of its own. After ordinary steps only what feeds it runs, which for attention is the way to its keys and
  values. The whole head runs only to guess.
- For a second and third guess the head goes on from its own state. Models are trained for a fixed number of guesses, usually one, so
  those are right less often. The engine measures that and guesses no further than it pays.
- With Qwen3.5-2B in 8 bits, 78% of first guesses are right, 56% of the time the first two, and 40% all three. A guess takes 2.9 ms,
  a step 10.0, and a step that checks three guesses 17.6. RTX 2060, one request: reasoning went from 94 to 120 tokens/s, free
  text from 93 to 99, and JSON stayed at 91.
- What the head starts from differs between descriptions of the same model. With the state after the last normalization, 78% of
  first guesses were right, with the state before it 73%. If guesses are poor, check this first.
- Quantizing tools often drop the head. Such files convert and run, only without guessing.
- Draft models, separate small models that guess for a large one, aren't supported.

## Weight formats

Every 32 weights share one 16-bit scale. In 8 bits the scale fits the largest weight. In 4 bits, with only 16 levels, the converter
tries 74 scales per group and keeps the one with the least squared error, and leaves the embedding and output matrices in 8 bits.
On Qwen2.5-1.5B that cut the perplexity lost to 4 bits from 15% to 8%.

## Precision

When several tokens are processed at once, matrix inputs are converted for the matrix hardware:

- **Fast:** 8 bits, one scale per 32 values. Router scores and linear attention's inputs are exempt.
- **Precise:** 16 bits, or 32 without matrix hardware. Prompts take about 28% longer on the RTX 2060; without matrix
  hardware, far longer.
- **Auto**, the default: fast. It used to be precise for models with recurrent state, in case errors build up from token to token.
  They don't: over 4,096 tokens perplexity was 19.90 in fast mode and 19.91 in precise mode with Qwen3.5-2B, 15.88 and 15.84 with
  Dory 2.0, without a trend. What feeds the recurrent state itself is never rounded to 8 bits.

A single token always uses full 32-bit inputs. Every rounding is done explicitly on the bits, because GPUs convert to 16 bits
differently: the RTX 2060 truncates, which used to shrink values slightly.

## Models larger than VRAM

At load, weights are placed by what it costs to have them far away. The embedding table goes to system RAM first, since only a
few rows are read. Then experts, evenly from every layer. Ordinary matrices go last.

- **Experts** all live in system RAM, and each layer has a VRAM cache of the ones used most recently. The GPU manages it alone:
  it finds what is missing, evicts, and copies over the bus, without waiting for the CPU. If one step needs more experts than
  fit, the rest are read directly.
- **Ordinary matrices** are read directly over the bus for a single token, which reaches the full 12.5 GB/s of PCIe 3 x16. For
  several tokens they are copied to VRAM first, so they cross the bus only once.

This suits MoE models. For dense ones it is a last resort: every token needs every weight, so each GB in system RAM adds about 80
ms per token on this machine. Running those layers on the CPU instead would be faster and is not built.

## Loading and unloading

```
Cold (disk) -> Warm (system RAM) -> Ready (VRAM)
```

- A client holds a **lease** while a feature is open. Leases belong to a connection, so a crashed game releases them.
- Without leases or requests, a model leaves VRAM after `hot_idle` seconds and system RAM after `warm_idle` more.
- Loading runs on its own thread, so other models keep answering. If VRAM runs out, idle models are dropped and the load is
  tried once more.
- Kernels are compiled during loading, not during someone's first request.
- `.iris` files are already in GPU layout and carry the tokenizer and chat template. Replacing a file is noticed.

## The engine thread

One thread owns the GPU and all models. Callers tokenize and compile grammars on their own threads first, so that work never
delays a step. Each step takes one token from every request that is writing, then fills up with prompt tokens, at most
`shared_batch` of them while anyone is writing, so a long prompt can't stall other players. Priorities decide who gets a
free slot and whose prompt goes first. Deadlines and cancellation take effect between steps.

Every slot remembers its tokens. A new request takes the longest matching start it can find: a finished conversation's slot,
a copy from one still running, or a **baked prompt** from disk. Baked prompts are tied to the exact model file and loop count.

**Constrained decoding** uses `llguidance`. JSON is held to the spacing models are used to, a space after each comma and colon: without
those spaces, 16 of 72 results from Qwen2.5-1.5B contained stray symbols, and with them none. Tokens the format dictates are added without sampling and processed together with
the next step.

Two NVIDIA driver problems shape the threading. It can deadlock when a thread that used the GPU exits while another opens or
closes it, so only the engine thread and one permanent loader thread touch the GPU. And it stops listing its GPUs after a few
dozen reloads, so Vulkan is initialized once per process.

## Network

[PROTOCOL.md](PROTOCOL.md) is the reference. WebSocket for games, HTTP for everything simple.

- Without a token the server only listens locally, and turns away requests that come from web pages.
- TLS is left to a proxy. Game clients should go through the game's own backend and never hold the token.
- Baked prompts are the only data kept, so instances can be added or stopped freely. Clients resend their history.

## Kernel test results

RTX 2060 (6 GB, laptop), generated data, every result checked against a CPU calculation.
`tokens` is how many tokens are processed at once.

| Kernel | Used for | 8-bit weights | 4-bit weights |
|---|---|---|---|
| `matvec`, 1 token | Decode | 320 GB/s | 309 GB/s |
| Memory read ceiling | - | 321 GB/s | 313 GB/s |
| `matmul_int8`, 256 tokens | Prefill, matrix hardware | 13.8 TFLOP/s | 15.1 TFLOP/s |
| `matmul_int8`, 16 tokens | Batched decode | 7.5 TFLOP/s | 8.3 TFLOP/s |
| `matmul_dot`, 16-256 tokens | No matrix hardware | 3.7-4.0 TFLOP/s | 3.8-4.1 TFLOP/s |

Reference: LFM3-1.7B Q8_0 on the same GPU, using Apollo's CUDA engine, ran at 114 tokens/s decode
(weights read at about 210 GB/s) and about 5,050 tokens/s prefill (up to about 17 TFLOP/s). Those are
whole-model figures and ours are single kernels, so they only compare roughly.

`matmul_int8` and `matmul_dot` also quantize the layer input to 8 bits, one scale per 32 values. The test
does that on the CPU and leaves it out of the timings. Its effect on model quality is unmeasured, so the
FP16 kernel `matmul_coop` (8.4-9.3 TFLOP/s) stays as the option that avoids it.

Lessons for `iris-gpu` and `.iris`:

- **Store weights in panels of 16 rows**, with each 32-value group of all 16 rows side by side. Tile loads
  become one contiguous block. This alone doubled matrix throughput, so `.iris` uses this layout.
- Use 16-byte loads, and have neighbouring invocations read neighbouring memory.
- Reuse each loaded tile across several rows and tokens, but tune the block size per GPU: 4x4 tiles was
  best here and 4x8 was ten times slower.

## Whole-model results

`cargo run --release -p iris-testkit --example bench [q4|q8] [profile]` runs a plain 32-layer decoder with 1.63
billion random weights. RTX 2060, times include everything from tokens in to logits out:

| | 8-bit | 4-bit |
|---|---|---|
| Load, file already in the OS cache | 0.5 s | 0.3 s |
| Prefill, 2,560 tokens | 2,945 tokens/s | 3,070 tokens/s |
| Decode, 1 sequence, near the start | 115 tokens/s | 156 tokens/s |
| Decode, 1 sequence, after 2,560 tokens | 88 tokens/s | 111 tokens/s |
| Decode, 4 sequences, total | 254 tokens/s | 276 tokens/s |
| Decode, 16 sequences, total | 696 tokens/s | 738 tokens/s |
| Unload | 0.1 s | 0.1 s |

LFM3-1.7B Q8_0 on Apollo ran at 114 decode and 5,050 prefill on this GPU. It is a different architecture, so this is
a guide, not a benchmark. The same file on the same GPU, 100 tokens including the prompt: 0.94 s in Iris and 0.92 s on Apollo.
Next speed work: the matrix kernels between 5 and 64 tokens, which don't keep the GPU busy, and prefill.

**Long contexts:** at 16,000 tokens (`bench q8 long`) prefill went from 930 to 1,605 tokens/s and decode from 42 to 58. Three
changes made the difference, measured with LFM3-1.7B at 26,000 tokens:

- **Keys and values are stored in 16x16 tiles,** the shape matrix hardware loads. That alone nearly halved attention's time.
- **Pairs of heads that share keys** run in one workgroup and read them once. Four at a time was slower, because fewer
  workgroups leave parts of the GPU idle.
- **One token's attention over a long history is split** into parts that run side by side and are joined afterwards.

**Waits:** a step has hundreds of kernels, and most have to wait for the one before. A Vulkan barrier that also covers the CPU,
copies and indirect dispatches costs an RTX 2060 several times as much as one between kernels only. The recorder tracks which
buffers copies and indirect dispatches touch and uses the long one just for those. That took a step of Qwen3.5-2B from 12.4 to 10.0 ms
and LFM3-1.7B from 91 to 112 tokens/s. `short_waits_are_enough` compares results with both kinds, bit for bit.

**Side by side:** a plan's operations are sorted by how many others they wait for, so independent ones run at the same time. That
made a step of Qwen3.5-2B 8% faster and LFM3-1.7B about 5%, for a few percent more memory between layers.

**A few tokens at once,** as when a few requests are writing: up to 4 tokens stream the weights once for all of them, so 2 tokens cost
12 ms instead of 22 (LFM3-1.7B). Results are copied into memory that is reused, which saved 18 ms of 49 at 32 tokens.

**MoE:** `bench q8 moe`, 16 layers of 32 experts with 4 per token, 3.52 billion random weights: 139 tokens/s decode, 4,100
tokens/s prefill, 779 tokens/s for 16 sequences.

**MoE larger than VRAM:** `bench q4 large`, 128 experts per layer with 4 per token, 13.19 billion random weights, 7.42 GB. On the
6 GB card with 7.25 GB in system RAM: 135 tokens/s decode, 1,780 prefill (1,165 the first time), 89% of needed experts found in
VRAM. Random routing on repeated tokens is only a rough stand-in for real use.

**Dense with limited VRAM** (`bench q8 vram=4000`): with 0.56 of 1.73 GB in system RAM, decode falls from 96 to 16 tokens/s and
prefill from 2,360 to 1,675. With 0.98 GB, 10 and 1,370.

**Hybrid:** `bench q8 hybrid`, 16 layers of which 12 use linear attention, 1.16 billion weights, in precise mode: 121 tokens/s decode
near the start and 118 after 2,560 tokens, 2,620 prefill.

**Sparse attention:** `bench q8 long sparse`, the dense model with a budget of 512 tokens, at 16,000 tokens of context: 70 tokens/s
decode against 42 with full attention, and 1,220 against 930 prefill. On short contexts choosing blocks only costs time: 77 against
96. The choices of a random model are scattered, so real prompts may gain more.

**Precise mode** on the dense model: 1,860 tokens/s prefill instead of 2,390. Decoding one sequence is unchanged.

**Engram:** `bench q8 engram`, the dense model plus an 8.7 GB table read by its third layer, 16 rows of 128 values per
token, from a Samsung PM9C1a SSD:

| | Without | With, new rows | With, rows seen before |
|---|---|---|---|
| Decode, 1 sequence | 95 tokens/s | 85 tokens/s | no measurable cost |
| Prefill, 2,560 tokens | 2,262 tokens/s | 2,114 tokens/s | 2,366 tokens/s |

The first row of prefill includes GPU warm-up, which is why the last column is faster than the first. Reading one token's 16
rows takes 0.4 ms (median) and 0.7 ms (99th percentile); 256 tokens' rows take 20 ms.

**A real model:** Qwen2.5-1.5B-Instruct through the server, with 246 tokens of fixed instructions:

| | 8-bit | 4-bit |
|---|---|---|
| First word, new prompt | 143 ms | 88 ms |
| First word, instructions baked | 29 ms | 25 ms |
| One request | 79 tokens/s | 95 tokens/s |
| 8 requests at once: slowest first word | 154 ms | 147 ms |
| 8 requests at once: total | 158 tokens/s | 149 tokens/s |

## Latency through the full engine

`cargo run --release -p iris-runtime --example latency`: the same size of model, 8-bit, on the RTX 2060. The tokenizer has one
token per character, so real models need several times fewer tokens for the same text.

| | |
|---|---|
| Disk (cached by the OS) to system RAM, then to VRAM | 0.7 s, 0.6 s |
| First token after a 1,014-token prompt | 428 ms |
| The same with the first 1,008 tokens baked, first use after loading | 91 ms |
| The same, already in VRAM | 12 ms |
| 16 requests sharing instructions: slowest first token | 228 ms |
| 16 requests: total | 438 tokens/s |

## Correctness

- **Against published code:** the CPU backend matches Hugging Face `transformers` within 4 parts in 100,000 on five tiny random
  models: a Llama-style decoder, a Qwen3-style MoE, Qwen4's n-gram memory layer, a Qwen3.5-style hybrid, and the complete Qwen4
  text architecture, which uses nearly every operation at once.
  `tools/make_reference.py` builds them; nothing is downloaded.
- **Fast kernels:** one layer at a time, the GPU matches the CPU doing the same rounding to about one part in a million.
- **Whole models:** both GPUs match the CPU for every operation, 4 and 8 bits, looped and not, one token at a time, with
  sequences mixed in a batch, after saving and restoring state, and without matrix hardware. Moving weights to system RAM changes
  nothing, down to the last digit.
- **A real model:** Qwen2.5-1.5B-Instruct, compared with the original weights in Hugging Face on the first 2,048 tokens of an earlier
  version of this document:

  | | Loss | Perplexity | Same top token |
  |---|---|---|---|
  | Original weights, 32-bit | 3.2886 | 26.81 | |
  | 8-bit weights, precise | 3.2905 | 26.86 | 98.5% |
  | 8-bit weights, fast (default) | 3.2912 | 26.88 | 96.8% |
  | 4-bit weights, precise | 3.3671 | 28.99 | 82.9% |
  | 4-bit weights, fast | 3.3694 | 29.06 | 82.7% |

  So fast mode's 8-bit inputs cost next to nothing here, although they looked alarming on tiny random models. That is one dense
  model. Whether it holds for MoE, and whether hybrids could use fast mode too, has not been tested with real weights.

## GPU support

| GPU | Path | Status |
|---|---|---|
| NVIDIA with cooperative matrix | `matmul_int8`, 16x16x32 tiles | Tested (RTX 2060) |
| NVIDIA with it turned off | `matmul_dot` | Tested (RTX 2060) |
| AMD RDNA3 and newer | `matmul_int8`, 16x16x16 tiles | Written from the driver source, **not run** |
| AMD RDNA1, RDNA2 | `matmul_dot` | Not run on AMD |
| Intel UHD 630 | `matmul_dot` or `matmul_plain` | Tested; correct, but a slow GPU |

AMD rules, from the RADV driver source [4] unless noted:

- Cooperative matrices are offered on RDNA3 and newer only, always 16x16x16, for INT8 and FP16.
- Compute shaders default to 64-wide subgroups. Matrix shaders must request 32 explicitly.
- AMD's Windows driver reportedly lists the extension on RDNA2 and older, which lack the hardware, and
  this has caused crashes [5]. On AMD, Iris also requires
  `integerDotProduct4x8BitPackedMixedSignednessAccelerated`, which RADV sets only on RDNA3 and newer.
- AMD advises workgroup sizes that are multiples of 64 [6]. `matmul_int8` uses 32, so try larger groups
  once there is an AMD GPU to measure on.

Planned: drivers can claim features they run slowly, so Iris will time the candidate kernels on first start and cache
the fastest choice per GPU and driver.

## Build order

1. **Kernel test:** done, except for a run on real AMD hardware.
2. **Dense path:** done, and checked against a real model.
3. **First usable server:** done.
4. **MoE, Engram, looping, linear attention, models larger than VRAM:** done. Sparse attention and sliding windows: done. Remaining: early exit, last-loop
   caching, and running spilled dense layers on the CPU.
5. **Release:** cloud container: done, tested on NVIDIA. Remaining: benchmarks, AMD testing.

## Sources

1. Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines, https://arxiv.org/abs/2611.13413
2. Ouro: Looped Language Models, https://arxiv.org/abs/2510.25741
3. Qwen4-35B-A3B, https://huggingface.co/Qwen/Qwen4-35B-A3B
4. RADV, Mesa's AMD Vulkan driver, https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/vulkan/radv_physical_device.c
5. Lichii pull request 657 (community report), https://github.com/zortos293/Lichii/pull/657
6. AMD RDNA Performance Guide, https://gpuopen.com/learn/rdna-performance-guide/
