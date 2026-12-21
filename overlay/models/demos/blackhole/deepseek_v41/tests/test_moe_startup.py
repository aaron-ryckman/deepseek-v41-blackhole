# SPDX-License-Identifier: Apache-2.0
"""Host-only admission checks for independent expert startup switches."""

import ast
import importlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

PACKAGE = "models.demos.blackhole.deepseek_v41.tt"
DIRECT = "QWEN38_DS41_MOE_DIRECT_SLOT"
GRID = "QWEN38_DS41_MOE_SLICE_TILIZE_CORES"


def options(**changes):
    path = Path(__file__).resolve().parents[1] / "tt/moe_startup.py"
    assert path.exists(), "startup admission module is missing"
    module = importlib.import_module(PACKAGE + ".moe_startup")
    values = dict(
        capacity=96,
        rows=5,
        intermediate_size=256,
        ring_size=8,
        local_output=True,
        bf4_w01=True,
        bf4_w2=False,
        bf2_w2=True,
        bf16_activations=True,
        bf16_intermediates=True,
        fp32_dest_acc_en=True,
    )
    values.update(changes)
    return module.moe_startup_options(**values)


@pytest.mark.parametrize("direct,grid", [(None, None), ("0", "0"), ("true", "true"), ("2", "1")])
def test_default_and_unrecognized_switches_keep_original_keyword_contract(monkeypatch, direct, grid):
    for name, value in ((DIRECT, direct), (GRID, grid)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    assert options() == {}


@pytest.mark.parametrize("rows", [5, 9])
@pytest.mark.parametrize(
    "direct,grid,expected",
    [
        (False, False, {}),
        (True, False, {"direct_slot": True}),
        (False, True, {"tilize_cores": 2}),
        (True, True, {"direct_slot": True, "tilize_cores": 2}),
    ],
)
def test_slice_switches_are_independent(monkeypatch, rows, direct, grid, expected):
    monkeypatch.setenv(DIRECT, "1" if direct else "0")
    monkeypatch.setenv(GRID, "2" if grid else "0")
    assert options(rows=rows) == expected


def test_full96_direct_slot_composes_with_pairing_but_grid_does_not(monkeypatch):
    monkeypatch.setenv(DIRECT, "1")
    monkeypatch.setenv(GRID, "2")
    assert options(intermediate_size=2304, bf4_w2=True, bf2_w2=False, helper_cores=True) == {"direct_slot": True}


@pytest.mark.parametrize(
    "changes",
    [
        {"capacity": 13},
        {"capacity": 95},
        {"rows": 1},
        {"rows": 4},
        {"rows": 32},
        {"hidden_size": 4096},
        {"ring_size": 4},
        {"local_output": False},
        {"bf4_w01": False},
        {"bf16_activations": False},
        {"bf16_intermediates": False},
        {"fp32_dest_acc_en": False},
        {"has_bias": True},
        {"num_shared_experts": 1},
        {"prefill_rings": 1},
        {"compute_only": True},
        {"intermediate_size": 640},
        {"bf4_w2": True, "bf2_w2": False},
    ],
)
def test_unsupported_envelopes_keep_legacy_keywords(monkeypatch, changes):
    monkeypatch.setenv(DIRECT, "1")
    monkeypatch.setenv(GRID, "2")
    assert options(**changes) == {}


def test_draft_baseline_scope_disables_both_switches(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import baseline_kernel_variants

    monkeypatch.setenv(DIRECT, "1")
    monkeypatch.setenv(GRID, "2")
    with baseline_kernel_variants():
        assert options() == {}
    assert options() == {"direct_slot": True, "tilize_cores": 2}


@pytest.mark.parametrize("rows", (5, 9))
@pytest.mark.parametrize("mode", ("direct", "both", "off", "draft"))
def test_actual_slice_call_passes_opt_in_without_mutating_shared_options(monkeypatch, rows, mode):
    import sys
    from types import ModuleType

    import contextlib
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import baseline_kernel_variants

    monkeypatch.setenv(DIRECT, "0" if mode == "off" else "1")
    monkeypatch.setenv(GRID, "2" if mode == "both" else "0")
    calls = []
    native = ModuleType("ttnn")
    native.bfloat16, native.bfloat4_b, native.uint8 = "bf16", "bf4", "u8"
    native.experimental = SimpleNamespace(
        moe_compute=lambda *args, **kwargs: calls.append((args, kwargs)) or [None] * 6
    )
    native.deallocate = lambda value: None
    ccl = ModuleType("ttnn.operations.ccl")
    ccl.MoEActivationFunction = SimpleNamespace(SILU_CLAMPED="silu")
    monkeypatch.setitem(sys.modules, "ttnn", native)
    monkeypatch.setitem(sys.modules, "ttnn.operations.ccl", ccl)
    path = Path(__file__).resolve().parents[1] / "tt/card_slices.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "SliceBank")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "run")
    scope = dict(DROP=False, FILES=("w0_w1", "w2"), PER_OWNER=96, BANKS=8, os=os, __package__=PACKAGE)
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), scope)
    bank = SimpleNamespace(
        rows=1,  # Shared bank is constructed before any active row plan.
        rank=256,
        table=object(),
        store=SimpleNamespace(tile_bytes={"w0_w1": 576, "w2": 320}),
        buffers={"w0_w1": SimpleNamespace(dtype="bf4"), "w2": SimpleNamespace(dtype="u8")},
    )
    sparse = SimpleNamespace(dtype="bf16", shape=(1, rows, 5120))
    shared = {"fp32_dest_acc_en": True}
    with baseline_kernel_variants() if mode == "draft" else contextlib.nullcontext():
        scope["run"](bank, sparse, object(), object(), object(), compute_options=shared)
    assert len(calls) == 1
    assert calls[0][0][0] is sparse
    assert calls[0][1].get("direct_slot", False) is (mode in ("direct", "both"))
    assert calls[0][1].get("tilize_cores", 0) == (2 if mode == "both" else 0)
    assert calls[0][1]["w2_bfp2"] is True and "helper_cores" not in calls[0][1]
    assert shared == {"fp32_dest_acc_en": True}
