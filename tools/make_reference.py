"""Builds the reference fixtures used by iris-testkit.

Creates tiny models with random weights, runs them through Hugging Face transformers, and saves the
weights and logits. Nothing is downloaded. Needs torch and transformers.

    python tools/make_reference.py crates/iris-testkit/tests/fixtures
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpForCausalLM, Qwen4ExpTextConfig, Qwen4ExpTextPLELayer,
)
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, Qwen3_5TextConfig

out = Path(sys.argv[1])
SHARED = dict(
    vocab_size=256, hidden_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    max_position_embeddings=256, rms_norm_eps=1e-5, tie_word_embeddings=False, attn_implementation="eager",
)


def on_grid(p):
    """Random values on the 8-bit grid (a step of 2^-9 with a full-scale value in every group of 32), so
    quantizing them loses nothing and any difference in the logits is a bug."""
    q = (torch.randn_like(p) * 40).round().clamp(-127, 127)
    q[..., ::32] = 127 * torch.sign(torch.randn_like(q[..., ::32]))
    return q * 2.0**-9


def save(name, model, keys, rename=lambda state: state, extra=None):
    model = model.float().eval()
    state = {
        k: (p if not p.is_floating_point() else on_grid(p) if p.dim() > 1 else 1 + torch.randn_like(p) * 0.2).contiguous()
        for k, p in model.state_dict().items()
    }
    model.load_state_dict(state)
    tokens = torch.randint(0, 256, (1, 40))
    with torch.no_grad():
        logits = model(tokens).logits[0]
    save_file({k: v.contiguous().clone() for k, v in rename(state).items()}, out / f"{name}.safetensors")
    config = {k: getattr(model.config, k) for k in keys} | {"rope_theta": 10000.0} | (extra or {})
    rows = [[round(v, 6) for v in r] for r in logits.tolist()]
    (out / f"{name}.json").write_text(json.dumps({"config": config, "tokens": tokens[0].tolist(), "logits": rows}))
    print(name, "logit range", logits.min().item(), logits.max().item())


def split_experts(state):
    """Names experts the way published checkpoints do."""
    new = {}
    for k, v in state.items():
        if ".experts." not in k:
            new[k] = v
            continue
        prefix, part = k.rsplit(".", 1)
        for e, m in enumerate(v):
            if part == "gate_up_proj":
                gate, up = m.chunk(2)
                new[f"{prefix}.{e}.gate_proj.weight"], new[f"{prefix}.{e}.up_proj.weight"] = gate, up
            else:
                new[f"{prefix}.{e}.{part}.weight"] = m
    return new


KEYS = ["vocab_size", "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads", "rms_norm_eps"]
torch.manual_seed(1)
save("dense", LlamaForCausalLM(LlamaConfig(**SHARED, intermediate_size=160)), KEYS + ["intermediate_size"])
moe = Qwen3MoeConfig(
    **SHARED, head_dim=16, moe_intermediate_size=96, num_experts=12, num_experts_per_tok=3, norm_topk_prob=True,
    decoder_sparse_step=1, mlp_only_layers=[],
)
save("moe", Qwen3MoeForCausalLM(moe),
     KEYS + ["moe_intermediate_size", "num_experts", "num_experts_per_tok", "norm_topk_prob"], split_experts)


class Engram(torch.nn.Module):
    """A published n-gram memory layer between an embedding and an output layer."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.embed = torch.nn.Embedding(config.vocab_size, config.hidden_size)
        self.ple = Qwen4ExpTextPLELayer(config, 0, 0)
        self.head = torch.nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, ids):
        x = self.embed(ids)
        return SimpleNamespace(logits=self.head(x + self.ple(x, ids, None)))


def save_engram():
    config = SimpleNamespace(
        vocab_size=256, hidden_size=64, hc_count=1, rms_norm_eps=1e-5, seed=1234, eos_token_id=3, ngram_size=3,
        heads_per_ngram=4, ngram_vocab_size_base=500, make_ngram_vocab_size_divisible_by=128, ple_embed_dim=256,
        ple_conv_kernel_size=4,
    )
    model = Engram(config).float().eval()
    table = model.ple.ple_embedding
    config.table_rows, config.table_cols = table.ngram_embedding.weight.shape
    config.ngram = dict(
        multipliers=table.layer_multipliers.tolist(), sizes=table.head_vocab_sizes, heads=config.heads_per_ngram,
        boundary=config.eos_token_id,
    )
    keys = ["vocab_size", "hidden_size", "rms_norm_eps", "table_rows", "table_cols", "ngram"]
    fixed = {n: b.clone() for n, b in model.named_buffers()}
    state = {n: on_grid(p) if p.dim() == 2 else torch.randn_like(p) * 0.2 for n, p in model.named_parameters()}
    model.load_state_dict(state | fixed)
    # An end-of-text token in the middle checks that n-grams stop there.
    tokens = torch.randint(4, 256, (1, 40))
    tokens[0, 17] = 3
    with torch.no_grad():
        logits = model(tokens).logits[0]
    saved = {}
    for n, p in state.items():
        n = n.replace("ple.ple_embedding.ngram_embedding.weight", "ple.table")
        n = {"embed.weight": "embed", "head.weight": "head"}.get(n, n)
        # This family stores norm scales minus one.
        saved[n] = (p + 1 if ".norm_" in n else p.squeeze(1) if "conv1d" in n else p).contiguous().clone()
    save_file(saved, out / "engram.safetensors")
    rows = [[round(v, 6) for v in r] for r in logits.tolist()]
    text = json.dumps({"config": {k: getattr(config, k) for k in keys}, "tokens": tokens[0].tolist(), "logits": rows})
    (out / "engram.json").write_text(text)
    print("engram logit range", logits.min().item(), logits.max().item(), "table", config.table_rows, config.table_cols)


save_engram()

hybrid = Qwen3_5TextConfig(
    **SHARED | {"num_hidden_layers": 4}, head_dim=32, intermediate_size=160, full_attention_interval=3,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=32,
    linear_conv_kernel_dim=4,
)
hybrid.partial_rotary_factor = hybrid.rope_parameters["partial_rotary_factor"]
save("hybrid", Qwen3_5ForCausalLM(hybrid),
     KEYS + ["intermediate_size", "head_dim", "layer_types", "partial_rotary_factor", "linear_num_key_heads",
             "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim"],
     lambda state: {k: v.squeeze(1) if "conv1d" in k else v for k, v in state.items()})

combined = Qwen4ExpTextConfig(
    **SHARED | {"num_hidden_layers": 4}, head_dim=32, full_attention_interval=3, hc_count=2, hc_lowrank=32,
    linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=32,
    linear_conv_kernel_dim=4, moe_intermediate_size=64, shared_expert_intermediate_size=96, num_experts=6,
    num_experts_per_tok=2, ple_layer_ids=[2], ple_embed_dim=256, ngram_size=3, heads_per_ngram=4,
    ngram_vocab_size_base=500, eos_token_id=3, split_ngram_parts=1, indexer_n_heads=4, indexer_kv_heads=1,
    indexer_head_dim=32, indexer_budget=8, indexer_compress_ratio=4,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5},
)


class TieSpy:
    """Counts choices between equal scores. Index scores are clipped at zero, so several blocks can tie, and which
    of them PyTorch then picks is arbitrary and no basis for a comparison."""

    def __enter__(self):
        self.real, self.ties = torch.Tensor.topk, 0

        def topk(x, k, *args, **kwargs):
            if x.dim() == 1 and x.numel() > k:
                order = x.sort(descending=True).values
                self.ties += bool(order[k - 1] == order[k])
            return self.real(x, k, *args, **kwargs)

        torch.Tensor.topk = topk
        return self

    def __exit__(self, *_):
        torch.Tensor.topk = self.real


model = Qwen4ExpForCausalLM(combined)
table = model.model.layers[1].ple.ple_embedding
rows, cols = table.ngram_embedding.weight.shape


def rename_combined(state):
    new = {}
    for k, v in split_experts(state).items():
        if v.is_floating_point():
            new[k.replace("ple.ple_embedding.ngram_embedding.weight", "ple.table")] = v.squeeze(1) if "conv1d" in k else v
    return new


for seed in range(1000):
    torch.manual_seed(seed)
    with TieSpy() as spy:
        save("combined", model,
             KEYS + ["head_dim", "layer_types", "hc_count", "hc_lowrank", "linear_num_key_heads", "linear_num_value_heads",
                     "linear_key_head_dim", "linear_value_head_dim", "linear_conv_kernel_dim", "moe_intermediate_size",
                     "shared_expert_intermediate_size", "num_experts", "num_experts_per_tok", "norm_topk_prob", "indexer_n_heads",
                     "indexer_head_dim", "indexer_budget", "indexer_compress_ratio"],
             rename_combined,
             dict(partial_rotary_factor=combined.rope_parameters["partial_rotary_factor"], ple_layer=1, table_rows=rows,
                  table_cols=cols, ngram=dict(multipliers=table.layer_multipliers.tolist(), sizes=table.head_vocab_sizes,
                                              heads=4, boundary=3)))
    if spy.ties == 0:
        break
else:
    raise SystemExit("every seed has ties")
print("no ties with seed", seed)
