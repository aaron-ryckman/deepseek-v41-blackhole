"""Exercise persistent MoE gather lifetimes with host tensors and recorded collectives."""

import sys
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

SWITCH = "QWEN38_DS41_MOE_GATHER_PERSIST"


@pytest.fixture
def native(monkeypatch):
    # The recorder below captures calls only. No kernel or device is initialized.
    ttnn = SimpleNamespace(
        float32="fp32", bfloat16="bf16", TILE_LAYOUT="tile", DRAM_MEMORY_CONFIG="dram",
        Topology=SimpleNamespace(Linear="linear"), MathFidelity=SimpleNamespace(HiFi4="hifi4"),
        WormholeComputeKernelConfig=SimpleNamespace,
    )
    fp = SimpleNamespace()
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setitem(sys.modules, "models.demos.blackhole.qwen38_flash_next.ttnn.fused", SimpleNamespace(program=fp))
    from models.demos.blackhole.deepseek_v41.tt import moe_reduce as m

    calls = []
    mesh = SimpleNamespace(shape=(1, 4), get_num_devices=lambda: 4)
    counter = [4096]
    class Tensor:
        def __init__(self, rows, *, shape=None, dtype=ttnn.float32):
            self.shape = shape or (1, 1, rows, 5120)
            self.padded_shape = (*self.shape[:-2], 32, self.shape[-1])
            self.dtype, self.layout = dtype, ttnn.TILE_LAYOUT
            self.address = counter[0]
            counter[0] += 65536
        def device(self): return mesh
        def memory_config(self): return ttnn.DRAM_MEMORY_CONFIG
        def is_sharded(self): return False
        def buffer_address(self): return self.address
    def allocate(shape, dtype, layout, device, memory):
        calls.append(("allocate", shape, dtype, layout, device, memory))
        return Tensor(shape[2], shape=shape, dtype=dtype)
    def topology(slot, reference):
        calls.append(("topology", slot, reference))
        return slot
    def cast(total, dtype):
        calls.append(("typecast", total, dtype))
        return Tensor(total.shape[2], dtype=dtype)
    def gather(total, **kw):
        calls.append(("all_gather", total, kw))
        return kw.get("output_tensor") or Tensor(total.shape[2], shape=(4, 1, total.shape[2], 5120), dtype=ttnn.bfloat16)
    def reduce(total, **kw):
        calls.append(("reduce", total, kw))
        return Tensor(total.shape[2])
    def reshape(total, shape, padded):
        calls.append(("reshape", total, shape, padded))
        return total
    fp.allocate, fp.stamp_topology = allocate, topology
    ttnn.typecast, ttnn.all_gather, ttnn.reshape = cast, gather, reshape
    ttnn.experimental = SimpleNamespace(fast_reduce_nc=reduce)
    monkeypatch.delenv(SWITCH, raising=False)
    backend = SimpleNamespace(reduce_fn=m.gather_reduce)
    def plan(rows=5, prefill=False):
        return SimpleNamespace(rows=rows, prefill=prefill, mesh=mesh, store={}, frozen=False,
            ffn_input=Tensor(rows), model=SimpleNamespace(blocks=[SimpleNamespace(ffn=SimpleNamespace(backend=backend)) for _ in range(3)]))
    return SimpleNamespace(m=m, ttnn=ttnn, Tensor=Tensor, plan=plan, calls=calls, backend=backend, mesh=mesh)


def test_default_off_keeps_exact_native_call_contract(native):
    n = native
    plan = n.plan()
    n.m.prepare_gather_outputs(plan)
    assert plan.store == {} and n.calls == []
    total = n.Tensor(5)
    n.m.gather_reduce_in_plan(plan, 0, total, n.backend)
    assert [c[0] for c in n.calls] == ["typecast", "all_gather", "reduce", "reshape"]
    options = n.calls[1][2]
    assert set(options) == {"dim", "cluster_axis", "memory_config", "topology"}
    assert options["dim"] == 0 and options["cluster_axis"] == 1
    assert options["memory_config"] == n.ttnn.DRAM_MEMORY_CONFIG
    assert options["topology"] == n.ttnn.Topology.Linear
    cfg = n.calls[2][2]["compute_kernel_config"]
    assert cfg.math_fidelity == n.ttnn.MathFidelity.HiFi4 and cfg.fp32_dest_acc_en


def test_slots_precede_collectives_and_are_disjoint_per_layer_and_plan(native, monkeypatch):
    n = native
    monkeypatch.setenv(SWITCH, "1")
    p5, p9 = n.plan(5), n.plan(9)
    n.m.prepare_gather_outputs(p5)
    n.m.prepare_gather_outputs(p9)
    n.m.stamp_gather_outputs(p5)
    n.m.stamp_gather_outputs(p9)
    assert len(p5.store) == len(p9.store) == 3
    addresses = [v.buffer_address() for p in (p5, p9) for v in p.store.values()]
    assert len(set(addresses)) == 6
    assert all(c[0] in ("allocate", "topology") for c in n.calls)
    before = len(n.calls)
    for p in (p5, p9):
        p.frozen = True
        for layer in range(3):
            n.m.gather_reduce_in_plan(p, layer, n.Tensor(p.rows), n.backend)
            assert n.calls[-3][0] == "all_gather"
            assert n.calls[-3][2]["output_tensor"] is p.store["moe_gather_output", layer]
    assert not any(c[0] == "allocate" for c in n.calls[before:])


@pytest.mark.parametrize("rows,prefill", [(1, False), (32, False), (32, True), (5, True), (9, True)])
def test_unsupported_and_prompt_plans_remain_baseline(native, monkeypatch, rows, prefill):
    n = native
    monkeypatch.setenv(SWITCH, "1")
    p = n.plan(rows, prefill)
    n.m.prepare_gather_outputs(p)
    assert not p.store and not n.calls
    n.m.gather_reduce_in_plan(p, 0, n.Tensor(rows), n.backend)
    assert "output_tensor" not in next(c[2] for c in n.calls if c[0] == "all_gather")


def test_draft_scope_and_custom_reducer_remain_baseline(native, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import baseline_kernel_variants
    n = native
    monkeypatch.setenv(SWITCH, "1")
    p = n.plan()
    with baseline_kernel_variants():
        n.m.prepare_gather_outputs(p)
        n.m.gather_reduce_in_plan(p, 0, n.Tensor(5), n.backend)
    assert not p.store
    assert "output_tensor" not in next(c[2] for c in n.calls if c[0] == "all_gather")
    sentinel = object()
    backend = SimpleNamespace(reduce_fn=lambda value: sentinel)
    assert n.m.gather_reduce_in_plan(p, 0, n.Tensor(5), backend) is sentinel


def test_missing_slot_fails_without_lazy_allocation(native, monkeypatch):
    n = native
    monkeypatch.setenv(SWITCH, "1")
    p = n.plan()
    p.frozen = True
    with pytest.raises(RuntimeError, match="prepared before capture"):
        n.m.gather_reduce_in_plan(p, 0, n.Tensor(5), n.backend)
    assert n.calls == []


def test_live_wrong_dtype_falls_back_without_changing_kwargs(native, monkeypatch):
    n = native
    monkeypatch.setenv(SWITCH, "1")
    p = n.plan()
    n.m.prepare_gather_outputs(p)
    n.calls.clear()
    n.m.gather_reduce_in_plan(p, 0, n.Tensor(5, dtype=n.ttnn.bfloat16), n.backend)
    assert "output_tensor" not in next(c[2] for c in n.calls if c[0] == "all_gather")


def test_prepare_hook_precedes_walks_and_store_drops_after_trace_release():
    path = Path(__file__).resolve().parents[1]/"tt/row_plan.py"
    tree = ast.parse(path.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RowPlan")
    allocate = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_allocate")
    assert any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "stamp_gather_outputs" for n in ast.walk(allocate))
    init = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__init__")
    prepare_line = next(n.lineno for n in ast.walk(init) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "prepare_gather_outputs")
    cards_line = next(n.lineno for n in ast.walk(init) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "RowCards")
    calls = [(n.lineno, n.func.attr) for n in ast.walk(init) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
    assert prepare_line < cards_line < min(line for line, name in calls if name == "_allocate") < min(line for line, name in calls if name == "segment")
    close = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "close")
    drop = next(n.lineno for n in ast.walk(close) if isinstance(n, ast.Assign) and any(isinstance(t, ast.Attribute) and t.attr == "store" for t in n.targets))
    assert all(n.lineno < drop for n in ast.walk(close) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "release_trace")
