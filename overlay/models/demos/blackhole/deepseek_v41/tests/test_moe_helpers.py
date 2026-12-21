# SPDX-License-Identifier: Apache-2.0
"""Host-only checks for full-call paired helpers. Off leaves the native keyword out."""

import ast
import os
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    COUNTERS,
    active_flags,
    note_paired_pass,
    stats_enabled,
)
from models.demos.blackhole.deepseek_v41.tt.moe_helpers import (
    SWITCH,
    formats_match,
    paired_helpers_enabled,
)

PACKAGE = "models.demos.blackhole.deepseek_v41.tt"
CAP96 = "QWEN38_DS41_MOE_CAP96"
STATS = "QWEN38_DS41_FID_STATS"
PAIRED_NAMES = ("paired_moe_helpers", "paired_moe_helpers_apply")


def _qualified(**overrides):
    args = dict(
        hidden_size=5120,
        intermediate_size=2304,
        ring_size=8,
        local_output=True,
        formats_match=True,
        bf16_activations=True,
        bf16_intermediates=True,
        fp32_dest_acc_en=True,
    )
    args.update(overrides)
    return args


@pytest.fixture
def routed(monkeypatch):
    calls, slices = [], []
    native = ModuleType("ttnn")
    native.bfloat16, native.bfloat4_b, native.float32 = "bf16", "bf4", "fp32"
    native.ROW_MAJOR_LAYOUT = "row"

    def tensor(dtype="bf16", shape=(1, 5, 5120)):
        return SimpleNamespace(dtype=dtype, shape=shape)

    native.to_layout = lambda value, layout: value
    native.reshape = lambda value, shape: tensor(value.dtype, shape)
    native.typecast = lambda value, dtype: tensor(dtype, value.shape)
    native.to_memory_config = lambda value, config: value
    native.deallocate = lambda value: None

    def compute(*args, **kwargs):
        calls.append((args, kwargs))
        return [object() for _ in range(5)]

    native.experimental = SimpleNamespace(moe_compute=compute)
    ccl = ModuleType("ttnn.operations.ccl")
    ccl.MoEActivationFunction = SimpleNamespace(SILU_CLAMPED="silu_clamped")
    monkeypatch.setitem(sys.modules, "ttnn", native)
    monkeypatch.setitem(sys.modules, "ttnn.operations", ModuleType("ttnn.operations"))
    monkeypatch.setitem(sys.modules, "ttnn.operations.ccl", ccl)
    card_slices = ModuleType(PACKAGE + ".card_slices")
    card_slices.slice_only = lambda: False
    monkeypatch.setitem(sys.modules, card_slices.__name__, card_slices)

    path = Path(__file__).resolve().parents[1] / "tt/moe_streaming.py"
    tree = ast.parse(path.read_text())
    defaults = next(
        node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "ds41_routed_compute_options"
    )
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DS41StreamingMoE")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "routed")
    scope = dict(ttnn=native, os=os, __package__=PACKAGE)
    exec(compile(ast.Module(body=[defaults, method], type_ignores=[]), str(path), "exec"), scope)
    backend = SimpleNamespace(
        _lock=threading.RLock(),
        _poisoned=False,
        rows=5,
        capacity=96,
        ring_size=8,
        local_output=True,
        height_dim=1,
        activation_dtype="bf16",
        table=object(),
        output=object(),
        routing_memory=object(),
        buffers={"w0_w1": tensor("bf4"), "w2": tensor("bf4")},
        weight_tile_bytes={"w0_w1": 576, "w2": 576},
        routed_compute_options=scope["ds41_routed_compute_options"](),
        routed_reducer=lambda output, weights: output,
    )

    def run(**kwargs):
        return scope["routed"](backend, tensor(), tensor(), tensor(), **kwargs)

    return SimpleNamespace(backend=backend, run=run, calls=calls, slices=slices, tensor=tensor)


@pytest.mark.parametrize("setting", [None, "0", "true"])
def test_switch_off_omits_the_keyword(routed, monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, setting)
    routed.run()
    assert "helper_cores" not in routed.calls[0][1]
    assert routed.backend.routed_compute_options == {"fp32_dest_acc_en": True}


@pytest.mark.parametrize("rows,capacity", [(5, 96), (9, 96), (32, 96), (5, 13)])
def test_qualified_bf4_full_call_sets_helpers_and_leaves_the_slice_options(routed, monkeypatch, rows, capacity):
    monkeypatch.setenv(SWITCH, "1")
    routed.backend.rows = rows
    routed.backend.capacity = capacity
    routed.backend.slice_bank = SimpleNamespace(run=lambda *args, **kwargs: routed.slices.append(kwargs))
    routed.run(slices=True)
    assert routed.calls[0][1]["helper_cores"] is True
    assert routed.slices[0]["compute_options"] == {"fp32_dest_acc_en": True}
    assert "helper_cores" not in routed.backend.routed_compute_options


@pytest.mark.parametrize(
    "change",
    ["ring", "prefill", "mixed", "activation", "shared", "compute_only"],
)
def test_unqualified_full_call_omits_the_keyword(routed, monkeypatch, change):
    monkeypatch.setenv(SWITCH, "1")
    backend = routed.backend
    if change == "ring":
        backend.ring_size = 4
    elif change == "prefill":
        backend.routed_compute_options["prefill_rings"] = 1
    elif change == "mixed":
        backend.weight_tile_bytes["w2"] = 320
    elif change == "activation":
        backend.activation_dtype = "fp32"
    elif change == "shared":
        backend.routed_compute_options["num_shared_experts_per_device"] = 1
    elif change == "compute_only":
        backend.routed_compute_options["compute_only"] = True
    routed.run()
    assert "helper_cores" not in routed.calls[0][1]


def test_both_bfp2_sets_helpers(routed, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    routed.backend.weight_tile_bytes = {"w0_w1": 320, "w2": 320}
    routed.run()
    kwargs = routed.calls[0][1]
    assert kwargs["helper_cores"] is True
    assert kwargs["w0_w1_bfp2"] is True and kwargs["w2_bfp2"] is True


def test_draft_scope_stays_owner_only(routed, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import baseline_kernel_variants

    monkeypatch.setenv(SWITCH, "1")
    with baseline_kernel_variants():
        routed.run()
    routed.run()
    assert "helper_cores" not in routed.calls[0][1]
    assert routed.calls[1][1]["helper_cores"] is True


def test_helpers_turns_on_where_cap96_left_the_key_false(routed, monkeypatch):
    monkeypatch.setenv(CAP96, "1")
    monkeypatch.setenv(SWITCH, "1")
    routed.backend.rows = 32
    routed.run()
    assert routed.calls[0][1]["helper_cores"] is True


def test_apply_counter_increments_only_when_the_call_sets_the_keyword(routed, monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setenv(STATS, "1")
    before = COUNTERS.paired_moe_helpers_apply
    routed.run()
    assert COUNTERS.paired_moe_helpers_apply == before
    monkeypatch.setenv(SWITCH, "1")
    routed.backend.ring_size = 4
    routed.run()
    assert COUNTERS.paired_moe_helpers_apply == before
    assert "helper_cores" not in routed.calls[-1][1]
    routed.backend.ring_size = 8
    routed.run()
    assert routed.calls[-1][1]["helper_cores"] is True
    assert COUNTERS.paired_moe_helpers_apply == before + 1
    monkeypatch.delenv(STATS, raising=False)
    routed.run()
    assert COUNTERS.paired_moe_helpers_apply == before + 1


def test_pass_counter_stays_hidden_until_the_switch_is_on(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setenv(STATS, "1")
    before = {name: getattr(COUNTERS, name) for name in PAIRED_NAMES}
    assert stats_enabled()
    assert not any(name.startswith("paired_") for name in COUNTERS.as_dict())
    assert SWITCH not in active_flags()
    note_paired_pass()
    assert {name: getattr(COUNTERS, name) for name in PAIRED_NAMES} == before
    monkeypatch.setenv(SWITCH, "0")
    note_paired_pass()
    assert not any(name.startswith("paired_") for name in COUNTERS.as_dict())
    monkeypatch.setenv(SWITCH, "1")
    note_paired_pass()
    shown = [name for name in COUNTERS.as_dict() if name.startswith("paired_")]
    assert shown == list(PAIRED_NAMES)
    assert COUNTERS.paired_moe_helpers == before["paired_moe_helpers"] + 1
    assert COUNTERS.paired_moe_helpers_apply == before["paired_moe_helpers_apply"]
    assert active_flags()[SWITCH] == "1"
    monkeypatch.delenv(STATS, raising=False)
    note_paired_pass()
    assert COUNTERS.paired_moe_helpers == before["paired_moe_helpers"] + 1


def test_selector_rejects_bias_hidden_and_prefill(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    assert paired_helpers_enabled(**_qualified())
    assert not paired_helpers_enabled(**_qualified(has_bias=True))
    assert not paired_helpers_enabled(**_qualified(hidden_size=4096))
    assert not paired_helpers_enabled(**_qualified(prefill_rings=2))
    assert not paired_helpers_enabled(**_qualified(formats_match=False))
    monkeypatch.setenv(SWITCH, "0")
    assert not paired_helpers_enabled(**_qualified())


def test_format_match_accepts_only_a_matched_pair():
    assert formats_match(
        w0_w1_dtype="bf4",
        w2_dtype="bf4",
        w0_w1_tile_bytes=576,
        w2_tile_bytes=576,
        w0_w1_bfp2=False,
        w2_bfp2=False,
        bf4_dtype="bf4",
    )
    assert formats_match(
        w0_w1_dtype="u8",
        w2_dtype="u8",
        w0_w1_tile_bytes=320,
        w2_tile_bytes=320,
        w0_w1_bfp2=True,
        w2_bfp2=True,
        bf4_dtype="bf4",
    )
    assert not formats_match(
        w0_w1_dtype="bf4",
        w2_dtype="u8",
        w0_w1_tile_bytes=576,
        w2_tile_bytes=320,
        w0_w1_bfp2=False,
        w2_bfp2=True,
        bf4_dtype="bf4",
    )
