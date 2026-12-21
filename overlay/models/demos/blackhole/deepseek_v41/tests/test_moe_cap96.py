# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of capacity-gated expert pairing at the routed call site."""

import ast
import importlib
import os
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

PACKAGE = "models.demos.blackhole.deepseek_v41.tt"
SWITCH = "QWEN38_DS41_MOE_CAP96"


@pytest.mark.parametrize("pairing,direct", [(False, False), (True, False), (False, True), (True, True)])
def test_actual_full_call_composes_independent_pairing_and_direct_slot(routed, monkeypatch, pairing, direct):
    monkeypatch.setenv(SWITCH, "1" if pairing else "0")
    monkeypatch.setenv("QWEN38_DS41_MOE_DIRECT_SLOT", "1" if direct else "0")
    monkeypatch.setenv("QWEN38_DS41_MOE_SLICE_TILIZE_CORES", "2")
    routed.run()
    kwargs = routed.calls[0][1]
    assert (kwargs.get("helper_cores", False) is True) == pairing
    assert (kwargs.get("direct_slot", False) is True) == direct
    assert ("direct_slot" in kwargs) == direct
    assert ("helper_cores" in kwargs) == pairing
    assert "tilize_cores" not in kwargs


def test_actual_full_startup_choices_stay_off_in_draft_scope(routed, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import baseline_kernel_variants

    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv("QWEN38_DS41_MOE_DIRECT_SLOT", "1")
    with baseline_kernel_variants():
        routed.run()
    kwargs = routed.calls[0][1]
    assert kwargs.get("helper_cores", False) is False
    assert "direct_slot" not in kwargs and "tilize_cores" not in kwargs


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
def test_switch_off_keeps_the_original_native_keyword_contract(routed, monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, setting)
    assert routed.run() is routed.backend.output
    kwargs = routed.calls[0][1]
    assert "helper_cores" not in kwargs
    assert kwargs["intermediate_size"] == 2304 and kwargs["local_combine"] is False
    assert routed.backend.routed_compute_options == {"fp32_dest_acc_en": True}


@pytest.mark.parametrize("rows", [5, 9])
def test_actual_full_capacity96_call_selects_pairing(routed, monkeypatch, rows):
    monkeypatch.setenv(SWITCH, "1")
    routed.backend.rows = rows
    routed.run()
    args, kwargs = routed.calls[0]
    assert kwargs["helper_cores"] is True
    assert args[4] is routed.backend.buffers["w0_w1"] and args[5] is routed.backend.buffers["w2"]


@pytest.mark.parametrize("capacity", [13, 32, 95])
def test_other_full_capacities_stay_owner_only(routed, monkeypatch, capacity):
    monkeypatch.setenv(SWITCH, "1")
    routed.backend.capacity = capacity
    routed.run()
    assert "helper_cores" not in routed.calls[0][1]


def test_full13_keeps_original_options_without_reading_the_switch(routed, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    routed.backend.capacity = 13
    original_options = routed.backend.routed_compute_options
    original_get = os.environ.get

    def get(name, *args):
        assert name != SWITCH, "smaller banks must bypass the selector before reading its switch"
        return original_get(name, *args)

    with monkeypatch.context() as patch:
        patch.setattr(os.environ, "get", get)
        routed.run()
    assert routed.backend.routed_compute_options is original_options
    assert original_options == {"fp32_dest_acc_en": True}
    assert "helper_cores" not in routed.calls[0][1]


@pytest.mark.parametrize("rows", [1, 4, 10, 32])
def test_unsupported_rows_stay_owner_only(routed, monkeypatch, rows):
    monkeypatch.setenv(SWITCH, "1")
    routed.backend.rows = rows
    routed.run()
    assert routed.calls[0][1]["helper_cores"] is False


@pytest.mark.parametrize("projection", ["w0_w1", "w2"])
def test_raw_bf2_projection_disables_pairing_without_changing_weights(routed, monkeypatch, projection):
    monkeypatch.setenv(SWITCH, "1")
    routed.backend.weight_tile_bytes[projection] = 320
    before = dict(routed.backend.buffers)
    routed.run()
    assert routed.calls[0][1]["helper_cores"] is False
    assert routed.calls[0][1]["w0_w1_bfp2"] is (projection == "w0_w1")
    assert routed.calls[0][1]["w2_bfp2"] is (projection == "w2")
    assert routed.backend.buffers == before


@pytest.mark.parametrize(
    "change",
    ["ring", "combine", "weight_dtype", "activation", "intermediate", "fp32", "shared", "prefill", "compute_only"],
)
def test_other_unsupported_envelopes_stay_owner_only(routed, monkeypatch, change):
    monkeypatch.setenv(SWITCH, "1")
    b = routed.backend
    if change == "ring":
        b.ring_size = 4
    elif change == "combine":
        b.local_output = False
    elif change == "weight_dtype":
        b.buffers["w2"].dtype = "fp32"
    elif change == "activation":
        b.activation_dtype = "fp32"
    elif change == "intermediate":
        b.routed_compute_options["intermediate_dtype"] = "fp32"
    elif change == "fp32":
        b.routed_compute_options["fp32_dest_acc_en"] = False
    elif change == "shared":
        b.routed_compute_options["num_shared_experts_per_device"] = 1
    elif change == "prefill":
        b.routed_compute_options["prefill_rings"] = 1
    elif change == "compute_only":
        b.routed_compute_options["compute_only"] = True
    routed.run()
    assert routed.calls[0][1]["helper_cores"] is False


def test_slice_call_never_inherits_full_call_pairing(routed, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    routed.backend.slice_bank = SimpleNamespace(run=lambda *args, **kwargs: routed.slices.append(kwargs))
    routed.run(slices=True)
    assert routed.calls[0][1]["helper_cores"] is True
    assert len(routed.slices) == 1
    assert routed.slices[0]["compute_options"] == {"fp32_dest_acc_en": True}
    assert "helper_cores" not in routed.backend.routed_compute_options


def test_slice_only_skips_full_call_without_adding_helper_options(routed, monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setattr(sys.modules[PACKAGE + ".card_slices"], "slice_only", lambda: True)
    routed.backend.slice_bank = SimpleNamespace(run=lambda *args, **kwargs: routed.slices.append(kwargs))
    routed.run()
    assert not routed.calls
    assert routed.slices == [{"compute_options": {"fp32_dest_acc_en": True}, "zero_fill": True}]


def test_draft_scope_keeps_actual_routed_call_on_owner_path_and_restores(routed, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import baseline_kernel_variants

    monkeypatch.setenv(SWITCH, "1")
    with baseline_kernel_variants():
        routed.run()
    routed.run()
    assert [kwargs["helper_cores"] for _, kwargs in routed.calls] == [False, True]
    assert os.environ[SWITCH] == "1"


def test_selector_rejects_slice_hidden_shape_and_bias(monkeypatch):
    selector = importlib.import_module(PACKAGE + ".moe_cap96").cap96_helper_enabled
    monkeypatch.setenv(SWITCH, "1")
    args = dict(
        capacity=96,
        rows=5,
        ring_size=8,
        local_output=True,
        bf4_weights=True,
        bf16_activations=True,
        bf16_intermediates=True,
        fp32_dest_acc_en=True,
    )
    assert selector(**args)
    assert not selector(**args, intermediate_size=256)
    assert not selector(**args, hidden_size=4096)
    assert not selector(**args, has_bias=True)
