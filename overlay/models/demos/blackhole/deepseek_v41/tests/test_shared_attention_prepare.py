"""Current-token sharing preserves exact attention operands and layer semantics."""

from types import SimpleNamespace as NS
import pytest
import torch
from models.demos.blackhole.deepseek_v41.tt.attention import WindowAttention, SharedAttentionPreparation, window_mask


def attention(config=None):
    obj = WindowAttention.__new__(WindowAttention)
    obj.config = config or NS(rope_head_dim=8, window_size=4, ring_size=4, head_dim=8, local_heads=2)
    obj.mesh = None
    obj.rotation, obj.write_mask, obj.valid_mask = object(), object(), object()
    obj.copies = []
    obj.values = {}

    def copy(value, destination):
        obj.copies.append(destination)
        obj.values[destination] = value.bfloat16().clone()

    obj.copy_host = copy
    return obj


def freq(*policy):
    if len(policy) == 1:
        policy = policy[0]
    width, length, original, theta, factor, fast, slow = policy
    phases = (
        torch.arange(length).float()[:, None] / (torch.arange(width // 2).float() + 1) * theta / 1000
        + original
        + factor
        + fast
        - slow
    )
    return torch.polar(torch.ones_like(phases), phases)


def expected(config, position, frequencies):
    matrix = torch.zeros(config.rope_head_dim, config.rope_head_dim)
    idx = torch.arange(config.rope_head_dim // 2) * 2
    cos, sin = frequencies.real.float(), frequencies.imag.float()
    matrix[idx, idx], matrix[idx + 1, idx + 1] = cos, cos
    matrix[idx, idx + 1], matrix[idx + 1, idx] = sin, -sin
    write = torch.zeros(1, 1, config.window_size, config.head_dim)
    write[:, :, position % config.window_size] = 1
    valid = (
        torch.where(window_mask(position, config.window_size), 0.0, -float("inf"))
        .reshape(1, 1, 1, -1)
        .expand(1, 1, config.local_heads, -1)
        .contiguous()
    )
    return tuple(x.bfloat16() for x in (matrix.reshape(1, 1, config.rope_head_dim, config.rope_head_dim), write, valid))


def test_grouped_inputs_bitwise_long_wrap_policy_and_same_position_refresh():
    layers = [attention() for _ in range(4)]
    raw = (8, 10001, 0, 1000.0, 2.0, 3.0, 4.0)
    compressed = (8, 10001, 4096, 2000.0, 2.0, 3.0, 4.0)
    manager = SharedAttentionPreparation(layers, [raw, compressed, compressed, raw])
    assert layers[0].rotation is layers[3].rotation and layers[0].rotation is not layers[1].rotation
    assert all(x.write_mask is layers[0].write_mask and x.valid_mask is layers[0].valid_mask for x in layers)
    pointers = [(x.rotation, x.write_mask, x.valid_mask) for x in layers]
    calls = []

    def precompute(*policy):
        calls.append(policy)
        return freq(policy)

    for position in (0, 3, 4, 129, 10000, 0, 0):
        before = sum(len(x.copies) for x in layers)
        with manager.token(position):
            for layer, obj in enumerate(layers):
                frequency = manager.frequency(layer, precompute)
                obj.prepare(position, frequency)
                exp = expected(obj.config, position, frequency)
                for pointer, want in zip(pointers[layer], exp):
                    got = next(owner.values[pointer] for owner in layers if pointer in owner.values)
                    assert torch.equal(got, want)
        assert sum(len(x.copies) for x in layers) - before == 4  # two rotations +one write +one valid
        assert pointers == [(x.rotation, x.write_mask, x.valid_mask) for x in layers]
    assert len(calls) == 14  # per-token, never memoized across reset/restore of sameposition


def test_geometry_separates_masks_and_equal_frequency_policy_merges_rotation():
    a = attention()
    b = attention(NS(rope_head_dim=8, window_size=8, ring_size=8, head_dim=16, local_heads=4))
    policy = (8, 20, 0, 1000.0, 2.0, 3.0, 4.0)
    manager = SharedAttentionPreparation([a, b], [policy, policy])
    assert a.rotation is b.rotation and a.write_mask is not b.write_mask and a.valid_mask is not b.valid_mask
    with manager.token(8):
        for i, obj in enumerate((a, b)):
            obj.prepare(8, manager.frequency(i, freq))
    assert sum(map(lambda x: len(x.copies), (a, b))) == 5


def test_scope_rejects_nested_or_mismatched_frequency_and_closes_after_failure():
    a, b = attention(), attention()
    policy = (8, 20, 0, 1000.0, 2.0, 3.0, 4.0)
    manager = SharedAttentionPreparation([a, b], [policy, policy])
    with manager.token(0):
        a.prepare(0, manager.frequency(0, freq))
        with pytest.raises(RuntimeError):
            with manager.token(0):
                pass
        with pytest.raises(ValueError):
            b.prepare(1, freq(policy)[1])
        with pytest.raises(ValueError):
            b.prepare(0, freq(policy)[0] * 1j)
    with manager.token(0):
        b.prepare(0, manager.frequency(1, freq))
    before = len(b.copies)
    b.prepare(0, freq(policy)[0])
    assert len(b.copies) == before + 3


def test_compressed_layer_flags_oracle_and_frozen_guard_are_unchanged(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import compressed_attention as module

    base = attention()
    compressed = module.CompressedAttention.__new__(module.CompressedAttention)
    compressed.__dict__.update(base.__dict__)
    compressed.frozen = False
    compressed.frozen_position = None
    compressed.prepared = False
    copied = []
    compressed._copy_selection = lambda rows, mask: copied.append((rows, mask))
    monkeypatch.setattr(module, "selected_compressed_rows", lambda *a, **k: ("rows", "mask"))
    policy = (8, 20, 4, 2000.0, 2.0, 3.0, 4.0)
    manager = SharedAttentionPreparation([compressed], [policy])
    with manager.token(3):
        compressed.prepare(3, manager.frequency(0, freq), dump={"explicit": True})
    assert compressed.position == 3 and compressed.prepared and compressed.oracle_mode
    assert copied == [("rows", "mask")]
    compressed.frozen = True
    compressed.frozen_position = 3
    before = len(base.copies)
    with pytest.raises(RuntimeError, match="Fixed-selection"):
        compressed.prepare(4, freq(policy)[4])
    with pytest.raises(RuntimeError, match="Fixed-selection"):
        compressed.prepare(3, freq(policy)[3], dump={})
    assert len(base.copies) == before
    with manager.token(3):
        compressed.prepare(3, manager.frequency(0, freq))
    assert not compressed.oracle_mode and compressed.position == 3


def test_actual_frequency_algorithm_matches_legacy_matrices_and_masks():
    from models.demos.blackhole.deepseek_v41.reference.loader import upstream_model

    precompute = upstream_model().precompute_freqs_cis
    config = NS(rope_head_dim=64, window_size=128, ring_size=128, head_dim=512, local_heads=32)
    raw = (64, 10001, 0, 10000.0, 16.0, 32.0, 1.0)
    compressed = (64, 10001, 4096, 1000000.0, 16.0, 32.0, 1.0)
    layers = [attention(config), attention(config)]
    manager = SharedAttentionPreparation(layers, [raw, compressed])
    for position in (0, 127, 128, 4097, 10000):
        with manager.token(position):
            for layer, obj in enumerate(layers):
                frequency = manager.frequency(layer, precompute)
                obj.prepare(position, frequency)
                for pointer, want in zip(
                    (obj.rotation, obj.write_mask, obj.valid_mask), expected(config, position, frequency)
                ):
                    actual = next(owner.values[pointer] for owner in layers if pointer in owner.values)
                    assert torch.equal(actual, want)
