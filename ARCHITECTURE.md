# Iris architecture

Iris is an open-source LLM inference server, written in Rust, for games. It runs on a different
machine from the game (LAN in development, cloud in production), so it never competes with the
game for VRAM or frame time. The Unreal plugin will live in its own repository and talk to Iris
over the network protocol described here.

Status: dense, mixture-of-experts, Engram and looped models work end to end, from a network request to generated
text. Linear attention and sliding windows are not built. No real model has been run yet. `spikes/vulkan-kernels` is the original kernel test.

## Decisions

| Topic | Decision | Why |
|---|---|---|
| Engine | Written from scratch | No code, format or design from an existing runtime |
| GPU | Vulkan 1.3 compute only, through `ash` and our own GLSL shaders | One backend for NVIDIA, AMD and Intel; kernel test shows it can reach the memory limit |
| CPU | Slow, simple reference backend | Used to check GPU results, not to serve |
| Models | None included | Developers add their own with the adapter guide |
| Weights | Safetensors in, converted once to `.iris` | Safetensors is the usual Hugging Face format; `.iris` is laid out for fast loading |
| Scale | Batching from the start | A single-player game is a batch of one; an MMO adds servers |
| License | MIT OR Apache-2.0 | Commercial and closed-source use allowed; Apache adds a patent grant |

## Crates

```
iris-server    working   HTTP and WebSocket, access token, command line
iris-runtime   working   model lifecycle, scheduler, prompt cache, constrained decoding, converter
iris-model     working   adapter API, block library, plan builder
iris-store     working   .iris files, quantization, safetensors reading, on-disk lookup tables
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

Blocks expand into about 15 simple operations (`Op`), which are all a backend has to implement. Values that are
never needed at the same time share a buffer. The commands for each batch shape are recorded once and replayed, so
a decode step costs the CPU almost nothing. A `CustomBlock` trait for layers the library doesn't have is planned.

Current limits: matrix input widths must be multiples of 32, head sizes multiples of 8 (16 for the fast path), and
only rotary positions and RMS normalization are built in.

### Adding a model with a coding agent

[README.md](README.md) has a prompt to give a coding agent along with a Hugging Face link. The adapter lives in a crate of
its own, next to Iris, with a `main` that registers it and calls `iris_server::main`.

## Sequence state

Iris treats everything a sequence carries as one `SequenceState`: attention KV, recurrent state
from linear-attention layers, convolution history, and loop state. Each part is indexed by
(layer, loop).

This matters because some hybrid models cannot be rewound. Qwen4-35B-A3B uses linear attention in
30 of 40 layers, and that state can't be cut back to an earlier token. Prefix caching therefore
stores whole snapshots at chosen points rather than slicing KV.

## Architecture features

**Dense.** Fused kernels, memory planned at load, no allocation per token.

**MoE.** Routing happens entirely on the GPU, with no round trip to the CPU. Each token's best experts are picked, the
(token, expert) pairs are grouped by expert, and each group is padded to 16 so it fits the matrix kernels. The GPU then
sizes its own dispatches, so only experts that were chosen do any work. Router scores are always computed without rounding,
because a small error there can pick a different expert. All experts must fit in VRAM; keeping cold ones in system RAM is
planned.

**Engram.** Tables stay on the SSD and are read row by row with direct I/O, so they use neither VRAM nor the OS cache.

- The adapter supplies a `RowPicker`: recent token ids in, row numbers out. Every model family hashes differently, and this
  is ordinary Rust code. The rest of the layer is built from normal operations.
- Work before the table's layer starts at once. The GPU itself waits, at that layer, for a signal that the rows are there.
- The rest of a prompt is known in advance, so its rows are fetched while the GPU works on the part before.
- Recently used rows are kept in system RAM, 64 MB per table by default (`table_cache_mb`).

Published measurements explain why the layer matters: with 128 sessions on DeepSeek-V4.1, layer 14 had about 9.3 ms before
it needed its rows, enough for an uncached 2-4 ms read, but layer 1 had only 0.3 ms [1].

**Looping.** Loop count is a request setting and part of every cache key. KV is kept per loop by
default. An adapter may opt in to keeping only the last loop's KV while decoding: with Ouro this
cut the cache 4x and barely moved GSM8K, but cost 2 points on MATH-500. Sharing KV during prefill cost
over 10 points on GSM8K [2], so Iris won't offer it.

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

**Constrained decoding** uses `llguidance`. Tokens the format dictates are added without sampling and processed together with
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
| Prefill, 2,560 tokens | 2,350 tokens/s | 2,440 tokens/s |
| Decode, 1 sequence, near the start | 95 tokens/s | 121 tokens/s |
| Decode, 1 sequence, after 2,560 tokens | 78 tokens/s | 97 tokens/s |
| Decode, 16 sequences, total | 626 tokens/s | 660 tokens/s |
| Unload | 0.1 s | 0.1 s |

LFM3-1.7B Q8_0 on Apollo ran at 114 decode and 5,050 prefill on this GPU. It is a different architecture, so this is
a guide, not a benchmark. Next speed work: fewer waits between small kernels in decode, which matter most at 4 bits,
and larger prefill batches.

**MoE:** `bench q8 moe`, 16 layers of 32 experts with 4 per token, 3.52 billion random weights: 139 tokens/s decode, 4,100
tokens/s prefill, 779 tokens/s for 16 sequences.

**Engram:** `bench q8 engram`, the dense model plus an 8.7 GB table read by its third layer, 16 rows of 128 values per
token, from a Samsung PM9C1a SSD:

| | Without | With, new rows | With, rows seen before |
|---|---|---|---|
| Decode, 1 sequence | 95 tokens/s | 85 tokens/s | no measurable cost |
| Prefill, 2,560 tokens | 2,262 tokens/s | 2,114 tokens/s | 2,366 tokens/s |

The first row of prefill includes GPU warm-up, which is why the last column is faster than the first. Reading one token's 16
rows takes 0.4 ms (median) and 0.7 ms (99th percentile); 256 tokens' rows take 20 ms.

## Latency through the full engine

`cargo run --release -p iris-runtime --example latency`: the same size of model, 8-bit, on the RTX 2060. The tokenizer has one
token per character, so real models need several times fewer tokens for the same text.

| | |
|---|---|
| Disk (cached by the OS) to system RAM, then to VRAM | 0.7 s, 0.6 s |
| First token after a 1,014-token prompt | 428 ms |
| The same with the first 1,008 tokens baked, first use after loading | 91 ms |
| The same, already in VRAM | 12 ms |
| 16 players sharing a character: slowest first token | 228 ms |
| 16 players: total | 438 tokens/s |

## Correctness

- The CPU backend matches Hugging Face `transformers` on a tiny random model to 3 parts in a million
  (`tools/make_reference.py` builds the fixture; nothing is downloaded).
- So do a tiny Qwen3-style MoE and Qwen4's n-gram memory layer, which cover experts and Engram the same way.
- Both GPUs match the CPU within 0.5% of the typical logit with floating-point inputs, for every operation, 4 and 8
  bits, looped and not. One-token-at-a-time and mixed-sequence batches are held to the same limit.
- MoE with 8-bit inputs: a few tokens near a tie between experts can switch to another one. In the tiny random test model 5
  of 40 did. Trained routers should have fewer near ties, but that is untested.
- With 8-bit inputs (the default), the worst logit differs by 5-7% on these tiny random models. What that means for
  real model quality is **not yet measured**. `Precision::Exact` avoids it but is much slower.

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
2. **Dense path:** done, except for a check against a real model.
3. **First usable server:** done.
4. **MoE, Engram, looping:** done. Remaining: keeping cold experts in system RAM, early exit and last-loop caching.
   **Linear attention** is next; hybrid models such as Qwen4 need it.
5. **Release:** cloud container, benchmarks, AMD testing.

## Sources

1. Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines, https://arxiv.org/abs/2611.13413
2. Ouro: Looped Language Models, https://arxiv.org/abs/2510.25741
3. Qwen4-35B-A3B, https://huggingface.co/Qwen/Qwen4-35B-A3B
4. RADV, Mesa's AMD Vulkan driver, https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/vulkan/radv_physical_device.c
5. Lichii pull request 657 (community report), https://github.com/zortos293/Lichii/pull/657
6. AMD RDNA Performance Guide, https://gpuopen.com/learn/rdna-performance-guide/
