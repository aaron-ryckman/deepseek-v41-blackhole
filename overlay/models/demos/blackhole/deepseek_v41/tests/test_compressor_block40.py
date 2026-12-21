"""The optional compressor block changes target descriptors without changing draft scope."""

import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

SWITCH = "QWEN38_DS41_COMPRESSOR_BLOCK40"


@pytest.fixture
def host(monkeypatch):
    # Capture the exact constructor arguments chosen by the production program builder.
    ttnn = SimpleNamespace(
        bfloat16="bf16", float32="fp32", TILE_LAYOUT="tile", ROW_MAJOR_LAYOUT="row",
        DRAM_MEMORY_CONFIG="dram", L1_MEMORY_CONFIG="l1", typecast=None, linear=None,
        MatmulMultiCoreReuseMultiCast1DProgramConfig=SimpleNamespace,
    )
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    monkeypatch.setitem(sys.modules, "models.demos.blackhole.qwen38_flash_next.ttnn.fused", SimpleNamespace(program=None))
    # Keep all module-level references to these test doubles local to this fixture.
    root = Path(__file__).resolve().parents[1] / "tt"
    for source in ("fused/compressed_rows", "fused/rope_tail", "fused/rope_rows", "device_compressed", "row_compressed"):
        name = "models.demos.blackhole.deepseek_v41.tt." + source.replace("/", ".")
        path = root / source
        spec = importlib.util.spec_from_file_location(name, path / "__init__.py" if path.is_dir() else path.with_suffix(".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)

    from models.demos.blackhole.deepseek_v41.tt.device_compressed import DeviceCompressedState
    from models.demos.blackhole.deepseek_v41.tt.moe_shared import interleaved_program

    class Tensor:
        def __init__(self, rows=5, *, dtype=None, layout=None, memory=None, shape=None):
            self.shape = shape or (1, 1, rows, 5120)
            self.dtype = ttnn.float32 if dtype is None else dtype
            self.layout = ttnn.TILE_LAYOUT if layout is None else layout
            self.memory = ttnn.DRAM_MEMORY_CONFIG if memory is None else memory

        def memory_config(self):
            return self.memory

    def state():
        value = object.__new__(DeviceCompressedState)
        value.mesh = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        value.args = SimpleNamespace(dim=5120, head_dim=512, norm_eps=1e-6)
        value.kernel = object()
        value.kv_program = interleaved_program(value.mesh, 5120, 512)
        value.factor_program = interleaved_program(value.mesh, 5120, 32)
        value.sources = {0: dict(ratio=2, wkv=object(), wgate=object())}
        return value

    return SimpleNamespace(ttnn=ttnn, Tensor=Tensor, state=state)


def snapshot(program):
    return dict(
        type=type(program).__name__,
        grid=program.compute_with_storage_grid_size,
        **{
            name: getattr(program, name)
            for name in (
                "in0_block_w",
                "out_subblock_h",
                "out_subblock_w",
                "per_core_M",
                "per_core_N",
                "fuse_batch",
                "fused_activation",
                "mcast_in0",
            )
        },
    )


@pytest.mark.parametrize("setting", [None, "0", "", "true", "40"])
def test_unset_and_non_one_return_the_identical_baseline_without_inspecting_input(host, monkeypatch, setting):
    if setting is None:
        monkeypatch.delenv(SWITCH, raising=False)
    else:
        monkeypatch.setenv(SWITCH, setting)
    state = host.state()
    assert state.compressor_program(object()) is state.kv_program
    assert state.kv_program.in0_block_w == state.factor_program.in0_block_w == 8
    assert not hasattr(state, "_kv_program40")


@pytest.mark.parametrize("rows", [5, 9])
def test_enabled_changes_only_block_and_reuses_source_builder(host, monkeypatch, rows):
    from models.demos.blackhole.deepseek_v41.tt.moe_shared import interleaved_program

    monkeypatch.setenv(SWITCH, "1")
    state = host.state()
    original = state.kv_program
    selected = state.compressor_program(host.Tensor(rows))
    assert snapshot(selected) == snapshot(interleaved_program(state.mesh, 5120, 512, block=40))
    before, after = snapshot(original), snapshot(selected)
    assert before.pop("in0_block_w") == 8
    assert after.pop("in0_block_w") == 40
    assert after == before
    assert state.kv_program is original
    assert state.factor_program.in0_block_w == 8
    assert state.compressor_program(host.Tensor(9 if rows == 5 else 5)) is selected


@pytest.mark.parametrize("change", ["rows1", "rows8", "batch", "k", "dtype", "layout", "memory", "dim", "head", "grid"])
def test_unmeasured_contracts_keep_baseline(host, monkeypatch, change):
    monkeypatch.setenv(SWITCH, "1")
    state, wide = host.state(), host.Tensor()
    if change == "rows1":
        wide = host.Tensor(1)
    elif change == "rows8":
        wide = host.Tensor(8)
    elif change == "batch":
        wide = host.Tensor(shape=(2, 1, 5, 5120))
    elif change == "k":
        wide = host.Tensor(shape=(1, 1, 5, 4096))
    elif change == "dtype":
        wide.dtype = host.ttnn.bfloat16
    elif change == "layout":
        wide.layout = host.ttnn.ROW_MAJOR_LAYOUT
    elif change == "memory":
        wide.memory = host.ttnn.L1_MEMORY_CONFIG
    elif change == "dim":
        state.args.dim = 4096
    elif change == "head":
        state.args.head_dim = 256
    elif change == "grid":
        state.mesh.compute_with_storage_grid_size = lambda: SimpleNamespace(x=8, y=8)
    assert state.compressor_program(wide) is state.kv_program
    assert not hasattr(state, "_kv_program40")


def test_cached_target_config_cannot_leak_into_nested_draft_scope_or_environment(host, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import baseline_kernel_variants

    monkeypatch.setenv(SWITCH, "1")
    state, wide = host.state(), host.Tensor()
    selected = state.compressor_program(wide)
    before = dict(os.environ)
    with pytest.raises(RuntimeError, match="stop"):
        with baseline_kernel_variants():
            assert state.compressor_program(object()) is state.kv_program
            with baseline_kernel_variants():
                assert state.compressor_program(wide) is state.kv_program
            raise RuntimeError("stop")
    assert state.compressor_program(wide) is selected
    assert dict(os.environ) == before
    monkeypatch.setenv(SWITCH, "0")
    assert state.compressor_program(wide) is state.kv_program


class ProjectionsComplete(Exception):
    pass


def projections(host, monkeypatch, state, rows, entry):
    from models.demos.blackhole.deepseek_v41.tt.row_compressed import RowCards

    ttnn = host.ttnn
    wide, x = host.Tensor(rows), host.Tensor(rows, dtype=ttnn.bfloat16)
    observed = []

    def linear(value, weight, **kwargs):
        assert value is wide
        assert kwargs["dtype"] == ttnn.float32
        assert kwargs["compute_kernel_config"] is state.kernel
        assert "memory_config" not in kwargs
        observed.append((weight, kwargs["program_config"]))
        if len(observed) == 2:
            raise ProjectionsComplete()
        return wide

    with monkeypatch.context() as local:
        local.setattr(ttnn, "typecast", lambda value, dtype: wide if value is x and dtype == ttnn.float32 else None)
        local.setattr(ttnn, "linear", linear)
        with pytest.raises(ProjectionsComplete):
            if entry == "rows":
                cards = object.__new__(RowCards)
                cards.cards, cards.plan, cards.rows = state, object(), rows
                cards.append(0, x)
            else:
                state.append(0, x, object())
    assert [weight for weight, _ in observed] == [state.sources[0]["wkv"], state.sources[0]["wgate"]]
    return tuple(program for _, program in observed)


@pytest.mark.parametrize("entry", ["rows", "single"])
@pytest.mark.parametrize("rows", [5, 9])
@pytest.mark.parametrize("enabled", [False, True])
def test_actual_append_routes_choose_both_projection_programs(host, monkeypatch, entry, rows, enabled):
    monkeypatch.setenv(SWITCH, "1" if enabled else "0")
    state = host.state()
    selected = projections(host, monkeypatch, state, rows, entry)
    assert all(program.in0_block_w == (40 if enabled else 8) for program in selected)
    assert selected[0] is selected[1]
    assert state.factor_program.in0_block_w == 8
