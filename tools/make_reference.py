"""Builds the reference fixtures used by iris-testkit.

Creates tiny models with random weights, runs them through Hugging Face transformers, and saves the
weights and logits. Nothing is downloaded. Needs torch and transformers.

    python tools/make_reference.py crates/iris-testkit/tests/fixtures
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3MoeConfig, Qwen3MoeForCausalLM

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


def save(name, model, keys, rename=lambda state: state):
    model = model.float().eval()
    state = {
        k: (on_grid(p) if p.dim() > 1 else 1 + torch.randn_like(p) * 0.2).contiguous()
        for k, p in model.state_dict().items()
    }
    model.load_state_dict(state)
    tokens = torch.randint(0, 256, (1, 40))
    with torch.no_grad():
        logits = model(tokens).logits[0]
    save_file({k: v.contiguous().clone() for k, v in rename(state).items()}, out / f"{name}.safetensors")
    config = {k: getattr(model.config, k) for k in keys} | {"rope_theta": 10000.0}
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
