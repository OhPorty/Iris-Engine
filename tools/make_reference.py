"""Builds the reference fixture used by iris-testkit.

Creates a tiny decoder with random weights, runs it through Hugging Face transformers, and saves the
weights and logits. Nothing is downloaded. Needs torch and transformers.

    python tools/make_reference.py crates/iris-testkit/tests/fixtures
"""
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import LlamaConfig, LlamaForCausalLM

out = Path(sys.argv[1])
torch.manual_seed(1)
config = LlamaConfig(
    vocab_size=256, hidden_size=64, intermediate_size=160, num_hidden_layers=2, num_attention_heads=4,
    num_key_value_heads=2, max_position_embeddings=256, rms_norm_eps=1e-5, rope_theta=10000.0,
    tie_word_embeddings=False, attn_implementation="eager",
)
model = LlamaForCausalLM(config).float().eval()

# Put matrices on the 8-bit grid (a step of 2^-9 with a full-scale value in every group of 32), so
# quantizing them loses nothing and any difference in the logits is a bug.
state = {}
for name, p in model.state_dict().items():
    if p.dim() == 2:
        q = (torch.randn_like(p) * 40).round().clamp(-127, 127)
        q[:, ::32] = 127 * torch.sign(torch.randn_like(q[:, ::32]))
        p = q * 2.0**-9
    else:
        p = 1 + torch.randn_like(p) * 0.2
    state[name] = p.contiguous()
model.load_state_dict(state)

tokens = torch.randint(0, 256, (1, 40))
with torch.no_grad():
    logits = model(tokens).logits[0]
save_file(state, out / "dense.safetensors")
cfg = {k: getattr(config, k) for k in (
    "vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "rms_norm_eps")}
cfg["rope_theta"] = 10000.0
(out / "dense.json").write_text(json.dumps(
    {"config": cfg, "tokens": tokens[0].tolist(), "logits": [[round(v, 6) for v in r] for r in logits.tolist()]}))
print("logit range", logits.min().item(), logits.max().item())
