"""Component checks for state, causality, and hierarchical selection."""

import torch
from models.demos.blackhole.deepseek_v41.tt.indexer import (
    HostCompressor,
    select_candidate_blocks,
    select_indices,
    score_index,
)


def test_partial_group_decode_matches_prefill():
    torch.manual_seed(41)
    wkv, gate, norm = torch.randn(32, 64), torch.randn(32, 64), torch.randn(32)
    x = torch.randn(1, 7, 64)
    prefill = HostCompressor(wkv, norm, 2, gate)
    expected = prefill(x, 0)
    decode = HostCompressor(wkv, norm, 2, gate)
    emitted = [decode(x[:, i : i + 1], i) for i in range(7)]
    assert all(emitted[i] is None for i in (0, 2, 4, 6))
    torch.testing.assert_close(torch.cat([y for y in emitted if y is not None], 1), expected)
    torch.testing.assert_close(decode.kv_state, prefill.kv_state)
    # A prefill ending in a partial group must carry into the following step.
    torch.testing.assert_close(prefill(x[:, :1], 7), decode(x[:, :1], 7))


def test_candidate_pins_newest_and_drops_unreachable_blocks():
    logits = torch.arange(24.0).flip(0).reshape(1, 1, 24)
    logits[..., 17:] = -torch.inf
    keep = select_candidate_blocks(logits, 17, topk_blocks=2, block_size=8)
    assert keep[..., :8].all() and keep[..., 16:24].all()
    assert not keep[..., 8:16].any()
    keep = select_candidate_blocks(logits, 17, topk_blocks=8, block_size=8)
    assert keep.all()  # A partly filled block's mask covers its entire block.
    assert not select_candidate_blocks(torch.full_like(logits, -torch.inf), 0).any()


def test_selection_ascending_and_causal():
    scores = torch.tensor([[[9.0, 7.0, 8.0, -torch.inf, -torch.inf]]])
    result = select_indices(scores, 3, topk=5, offset=128)
    assert result.tolist() == [[[128, 129, 130, -1, -1]]]
    assert select_indices(scores, 3, topk=2).tolist() == [[[128, 130]]]


def test_tp_reduction_matches_full_heads():
    torch.manual_seed(9)
    q, k, weights = torch.randn(1, 1, 32, 128), torch.randn(1, 500, 128), torch.randn(1, 1, 32)
    full = score_index(q, k, weights)
    parts = [score_index(a, k, b) for a, b in zip(q.chunk(4, 2), weights.chunk(4, 2))]
    torch.testing.assert_close(sum(parts), full)


def test_pool_state_remains_float32_with_bfloat16_default():
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        matrix = torch.eye(32, dtype=torch.float32)
        comp = HostCompressor(matrix, torch.ones(32), 2, matrix)
        assert comp(torch.ones(1, 1, 32), 0) is None
        assert comp.kv_state.dtype == comp.score_state.dtype == torch.float32
    finally:
        torch.set_default_dtype(previous)


def test_host_filled_selection_respects_prefill_offset():
    from models.demos.blackhole.deepseek_v41.tt.compressed_attention import selected_compressed_rows

    source = torch.arange(7 * 32).reshape(1, 7, 32).bfloat16()
    snapshot = {
        "attention_kv": source,
        "kv_window": source[:, :3],
        "attention_topk_ids": torch.tensor([[[0, 1, 2, 3, 5, -1]]]),
    }
    rows, mask = selected_compressed_rows(snapshot, capacity=4, head_dim=32)
    torch.testing.assert_close(rows[0, 0, :2], source[0, [3, 5]])
    assert mask.flatten().tolist() == [0.0, 0.0, -torch.inf, -torch.inf]


def test_append_cache_growth_reset_and_reuse():
    from models.demos.blackhole.deepseek_v41.tt.compressed_cache import AppendCache

    cache = AppendCache(4)
    expected = torch.arange(132.0).reshape(1, 33, 4).bfloat16()
    cache.append(expected[:, :31])
    cache.append(expected[:, 31:])
    torch.testing.assert_close(cache.view(), expected)
    assert cache.storage.shape[1] == 64
    cache.reset()
    assert cache.length == 0
    cache.append(-expected[:, :1])
    torch.testing.assert_close(cache.view(), -expected[:, :1])


def test_fixed_trace_freeze_rejects_uncomputed_oracle_and_advance():
    from models.demos.blackhole.deepseek_v41.tt.compressed_attention import CompressedAttention
    import pytest

    attention = CompressedAttention.__new__(CompressedAttention)
    attention.position = 7
    attention.last_live_position = None
    attention.oracle_mode = False
    attention.frozen = False
    with pytest.raises(RuntimeError, match="completed live selection"):
        attention.freeze_for_trace()
    attention.last_live_position = 7
    attention.oracle_mode = True
    with pytest.raises(RuntimeError, match="completed live selection"):
        attention.freeze_for_trace()
    attention.oracle_mode = False
    attention.freeze_for_trace()
    assert attention.frozen and attention.frozen_position == 7
    # Frozen forward's preparation does not access x/qr or call a host updater.
    attention.prepare_live_state(None, None)
    with pytest.raises(RuntimeError, match="cannot change position"):
        attention.prepare(8, None)
    attention.unfreeze_for_trace()
    assert not attention.frozen


def test_attention_precision_controls_single_round_and_denominator(monkeypatch):
    import sys
    from types import SimpleNamespace

    from models.demos.blackhole.deepseek_v41.tt.attention import attention_rms_norm, numerator_probability

    legacy_calls = []

    def multiply(a, b):
        assert a.dtype == b.dtype == torch.float32
        return a * b

    fake = SimpleNamespace(
        float32=torch.float32,
        bfloat16=torch.bfloat16,
        typecast=lambda x, dtype: x.to(dtype),
        multiply=multiply,
        mean=lambda x, dim, keepdim: x.mean(dim, keepdim=keepdim),
        add=lambda x, epsilon: x + epsilon,
        rsqrt=torch.rsqrt,
        rms_norm=lambda x, **kwargs: legacy_calls.append(kwargs) or x,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    torch.manual_seed(71)
    x = torch.randn(2, 128).bfloat16()
    weight = torch.randn(128).bfloat16()
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6)
    expected = (normalized * weight.float()).bfloat16()
    premature = (normalized.bfloat16() * weight).bfloat16()
    assert not torch.equal(expected, premature)
    torch.testing.assert_close(attention_rms_norm(x, weight, 1e-6, None, fp32=True), expected, rtol=0, atol=0)
    assert attention_rms_norm(x, weight, 1e-6, "kernel") is x
    assert legacy_calls == [dict(epsilon=1e-6, weight=weight, compute_kernel_config="kernel")]
    probability = torch.tensor([[0.123456, 0.567891]], dtype=torch.float32)
    denominator = probability.sum(-1)
    assert numerator_probability(probability) is probability
    rounded = numerator_probability(probability, bf16=True)
    assert rounded.dtype == torch.bfloat16
    torch.testing.assert_close(rounded, probability.bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(probability.sum(-1), denominator, rtol=0, atol=0)
    assert not torch.equal(rounded.float(), probability)
