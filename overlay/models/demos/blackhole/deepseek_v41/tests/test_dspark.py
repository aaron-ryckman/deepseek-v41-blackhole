# SPDX-License-Identifier: Apache-2.0
"""Host-only DSpark history tests; no accelerator is opened."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from models.demos.blackhole.deepseek_v41.tt.dspark import DSparkDrafter


def make_drafter():
    attentions = [
        SimpleNamespace(
            wkv=lambda x: x,
            kv_norm=lambda x: x,
            rope_head_dim=2,
            freqs_cis=torch.ones(32, 1, dtype=torch.complex64),
            window_size=4,
            window_kv_cache=torch.zeros(1, 4, 2),
        )
        for _ in range(3)
    ]
    blocks = [SimpleNamespace(attn=attention) for attention in attentions]
    blocks[0].main_proj = lambda x: x[..., :2]
    blocks[0].main_norm = lambda x: x
    upstream = SimpleNamespace(
        apply_rotary_emb=lambda *args: None,
        act_quant=lambda *args: None,
        fp8_block_size=32,
        scale_fmt=None,
        scale_dtype=torch.float32,
    )
    args = SimpleNamespace(
        dspark_target_layer_ids=(37, 38, 39),
        n_mtp_layers=3,
        dspark_block_size=5,
        n_layers=40,
        dim=2,
        max_seq_len=32,
        get_moe_config=lambda _: (128, 3),
    )
    drafter = DSparkDrafter(SimpleNamespace(mtp=blocks), upstream, args)
    drafter.seeded = True
    return drafter


def test_committed_rows_preserve_intermediate_history_across_wrap():
    drafter = make_drafter()
    # A verification block can accept several rows. Every one must enter the
    # draft ring, rather than only its final row before the next draft call.
    taps = torch.arange(42, dtype=torch.bfloat16).reshape(1, 7, 6)
    drafter.commit(taps, 2)
    expected = torch.stack([taps[0, row, :2] for row in (6, 3, 4, 5)]).unsqueeze(0)
    for block in drafter.model.mtp:
        torch.testing.assert_close(block.attn.window_kv_cache, expected.float())
    drafter.reset()
    assert not drafter.seeded
    assert all(not block.attn.window_kv_cache.count_nonzero() for block in drafter.model.mtp)


def test_input_taps_keep_layer_order_and_collapse_hc():
    taps = {layer: torch.full((1, 2, 4, 2), float(layer)) for layer in (39, 37, 38)}
    result = DSparkDrafter.concatenate_taps(taps)
    assert result.shape == (1, 2, 6)
    torch.testing.assert_close(result[0, 0], torch.tensor([37.0, 37.0, 38.0, 38.0, 39.0, 39.0]))
