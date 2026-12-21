"""Load expert projections and score candidate channels for the reduced on-card copy."""

import torch.nn.functional as F

from models.demos.blackhole.deepseek_v41.reference.loader import dequantize_weight

LIMIT = 10.0


def load_expert(ck, layer, expert):
    prefix = f"layers.{layer}.ffn.experts.{expert}."
    return tuple(dequantize_weight(ck.tensor(prefix + n + ".weight"), ck.tensor(prefix + n + ".scale")) for n in ("w1", "w2", "w3"))


def hidden_of(x, w1, w3):
    return F.silu((x @ w1.T).clamp(max=LIMIT)) * (x @ w3.T).clamp(-LIMIT, LIMIT)
