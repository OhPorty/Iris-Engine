# Iris architecture

Iris is an open-source LLM inference server, written in Rust, for games. It runs on a different
machine from the game (LAN in development, cloud in production), so it never competes with the
game for VRAM or frame time. The Unreal plugin will live in its own repository and talk to Iris
over the network protocol described here.

Status: design, plus a working kernel test in `spikes/vulkan-kernels`. No engine code yet.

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
iris-server    network protocol, auth, sessions
iris-runtime   model lifecycle, scheduler, batching, state cache, constrained decoding
iris-model     adapter API, block library, plan compiler
iris-store     .iris files, streaming loader, Engram reads
iris-gpu       Vulkan device, memory, pipelines, kernels
iris-cpu       reference backend
iris-convert   safetensors -> .iris command-line tool
iris-testkit   conformance tests for adapters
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

The plan is compiled once at load: shapes are fixed, buffers assigned, and commands prepared.
Features a model doesn't use therefore cost nothing at run time. A `CustomBlock` trait (shader,
CPU reference, state description) covers layers the library doesn't have.

### Adding a model with a coding agent

The README will contain a prompt to paste into any capable coding agent along with a Hugging Face
link. It will direct the agent to:

1. Read the model's config, tensor list, reference code and license.
2. List every block it needs and mark which ones Iris already has.
3. Write the adapter in a crate of its own, outside the engine.
4. Run `iris-testkit` and fix failures until everything passes.
5. Report anything unsupported instead of approximating it.

The agent must ask before downloading weights. Most tests don't need them: `iris-testkit` builds a
tiny random-weight version of the architecture and compares it with the original reference code,
layer by layer. It also checks that batched, cached and single-request runs agree.

## Sequence state

Iris treats everything a sequence carries as one `SequenceState`: attention KV, recurrent state
from linear-attention layers, convolution history, and loop state. Each part is indexed by
(layer, loop).

This matters because some hybrid models cannot be rewound. Qwen4-35B-A3B uses linear attention in
30 of 40 layers, and that state can't be cut back to an earlier token. Prefix caching therefore
stores whole snapshots at chosen points rather than slicing KV.

## Architecture features

**Dense.** Fused kernels, memory planned at load, no allocation per token.

**MoE.** Tokens in a batch are grouped by expert so each active expert runs once. Cold experts can
stay in system RAM, with usage counters deciding which ones stay in VRAM.

**Engram.** Row numbers depend only on input tokens, so reads are issued before the forward pass.
Reads bypass the OS page cache (`io_uring` with direct I/O on Linux). Each table has a deadline,
which is the time until its layer runs. Tables that miss it get a share of a small, capped row
cache. Published measurements on DeepSeek-V4.1 with 128 sessions gave layer 14 about 9.3 ms, enough
for an uncached 2-4 ms read, but layer 1 only 0.3 ms [1]. Tokens forced by constrained decoding are
known early, so their rows can be fetched early too.

**Looping.** Loop count is a request setting and part of every cache key. KV is kept per loop by
default. An adapter may opt in to keeping only the last loop's KV while decoding: with Ouro this
cut the cache 4x and barely moved GSM8K, but cost 2 points on MATH-500. Sharing KV during prefill cost
over 10 points on GSM8K [2], so Iris won't offer it.

## Loading and unloading

```
Cold (disk) -> Warm (system RAM) -> Hot (VRAM)
```

- The game holds a **lease** while a feature is open. When the last lease ends, an idle timer starts;
  on expiry the model drops to Warm, then Cold. A crashed client's lease expires by itself.
- `prewarm` lets the game start loading before the player opens the feature.
- `.iris` files are aligned and already in GPU layout, so loading is a straight copy. Disk speed is
  the limit: 5 GB at 3 GB/s takes about 1.7 s from Cold.
- Compiled pipelines are cached on disk per GPU and driver.

## Game features

- **Baked prefixes:** a static prompt is processed once and its snapshot saved. The key covers the model,
  quantization, tokens, loop count and engine version. Pinned prefixes are never evicted.
- **Constrained decoding:** JSON Schema, grammars, and fixed choices. Where only one token is legal,
  sampling is skipped.
- **Scheduling:** each request has a priority and optional deadline. Prefill is split into chunks so a
  long prompt can't stall other players. Cancelling frees resources at the next step.

## Network

- WebSocket for sessions and token streaming; HTTP for health, load, unload and prewarm. Unreal
  supports both natively. The protocol is versioned and documented for any client.
- LAN: shared token. Cloud: TLS, with players going through the game's own backend. A shipped game
  client must never contain a server key.
- A server holds no permanent player data, so instances can be added or stopped freely. Clients can
  resume by resending their history, and baked prefixes keep that cheap.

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

## GPU support

| GPU | Path | Status |
|---|---|---|
| NVIDIA with cooperative matrix | `matmul_int8`, 16x16x32 tiles | Tested (RTX 2060) |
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

Drivers can claim features they run slowly, so Iris will time the candidate kernels on first start and cache
the fastest choice per GPU and driver.

## Build order

1. **Kernel test:** done, except for a run on real AMD hardware.
2. **Dense path:** `iris-gpu`, `iris-cpu`, `.iris`, plan compiler, test kit.
3. **First usable server:** batching, lifecycle, baked prefixes, constrained decoding, protocol document.
4. **Looping, then MoE, then Engram.** The state and plan designs already allow for them.
5. **Release:** README with the adapter prompt, cloud container, benchmarks.

## Sources

1. Placing LLM Lookup Tables by Per-Layer Prefetch Deadlines, https://arxiv.org/abs/2611.13413
2. Ouro: Looped Language Models, https://arxiv.org/abs/2510.25741
3. Qwen4-35B-A3B, https://huggingface.co/Qwen/Qwen4-35B-A3B
4. RADV, Mesa's AMD Vulkan driver, https://gitlab.freedesktop.org/mesa/mesa/-/blob/main/src/amd/vulkan/radv_physical_device.c
5. Lichii pull request 657 (community report), https://github.com/zortos293/Lichii/pull/657
6. AMD RDNA Performance Guide, https://gpuopen.com/learn/rdna-performance-guide/
