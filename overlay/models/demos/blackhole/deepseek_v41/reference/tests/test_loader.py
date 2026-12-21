"""Mapping of checkpoint keys to reference runtime names."""

import sys
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loader import runtime_name


def test_runtime_names():
    assert runtime_name("model.layers.2.self_attn.wq_a.weight_scale_inv") == "layers.2.attn.wq_a.scale"
    assert runtime_name("model.layers.2.mlp.gate.e_score_correction_bias") == "layers.2.ffn.gate.bias"
    assert runtime_name("model.vision.blocks.0.mlp.w1.weight") == "vision.blocks.0.mlp.w1.weight"
