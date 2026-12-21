"""Host phase-bit/cache contracts and descriptor checks; no kernel execution."""

import ast
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.row_plan import phase_rows


@pytest.mark.parametrize("position,rows", [(0, 5), (1, 9), (4095, 32), (4096, 5), (8191, 32)])
def test_phase_window_reuses_exact_bits_and_gathers_even_predecessors(monkeypatch, position, rows):
    from models.demos.blackhole.deepseek_v41.tt.device_metadata import DevicePhaseCache

    table = {
        kind: torch.polar(
            torch.ones(8300, 32), torch.arange(8300 * 32).reshape(8300, 32).float() * (0.01 if kind else 0.02)
        )
        for kind in (False, True)
    }
    allocations, writes, gathers = [], [], []

    def upload(value, **kw):
        value = value.clone()
        allocations.append(value)
        return value

    plan = NS(
        config=NS(rope_head_dim=64),
        _frequencies=lambda kind: table[kind],
        upload=upload,
        write=lambda value, target: (target.copy_(value), writes.append(value.clone())),
        budget={},
    )
    monkeypatch.setitem(sys.modules, "ttnn", NS(float32="fp32", ROW_MAJOR_LAYOUT="row"))

    def gather(banks, outputs, offset, pair=None):
        for kind, output in outputs.items():
            output.copy_(banks[kind][:, :, offset : offset + output.shape[2]])
        if pair is not None:
            ids = torch.arange(offset, offset + pair.shape[2])
            pair.copy_(banks[True][:, :, ids - ids % 2])
        gathers.append(offset)

    monkeypatch.setitem(
        sys.modules, "models.demos.blackhole.deepseek_v41.tt.fused.row_metadata", NS(gather_phases=gather)
    )
    cache = DevicePhaseCache(plan)
    outputs = {kind: torch.empty(1, 1, rows, 64) for kind in (False, True)}
    pair = torch.empty(1, 1, rows, 64)
    cache.prepare(plan, position, outputs, pair=pair)
    for kind in outputs:
        assert torch.equal(
            outputs[kind].view(torch.int32), phase_rows(table[kind][position : position + rows]).view(torch.int32)
        )
    ids = torch.arange(position, position + rows)
    assert torch.equal(pair.view(torch.int32), phase_rows(table[True][ids - ids % 2]).view(torch.int32))
    initial = len(writes)
    cache.prepare(plan, position, outputs, pair=pair)
    assert len(writes) == initial and len(allocations) == 2
    assert allocations[0].numel() + allocations[1].numel() == 2 * (4096 + 64) * 64
    assert gathers[-1] == position % 4096


class Tensor:
    def __init__(self, address, shape, layout="row"):
        self.address, self.shape, self.layout, self.dtype = address, shape, layout, "fp32"

    def memory_config(self):
        return "dram"

    def device(self):
        return NS(compute_with_storage_grid_size=lambda: NS(x=10, y=11))

    def buffer_address(self):
        return self.address


class Recorder:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        def call(*args, **kw):
            self.calls.append((name, args, kw))
            if name == "split_work":
                return [NS(core=i, start=i, count=1) for i in range(kw["cores"])]
            if name == "accessor_args":
                return [7, 8]
            if name == "reader_kernel":
                self.kernel = NS(common_runtime_args=None)
                return self.kernel
            return NS()

        return call


def load_descriptor():
    path = Path(__file__).resolve().parents[1] / "tt/fused/row_metadata/__init__.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if not (isinstance(node, ast.Import) and any(alias.name == "ttnn" for alias in node.names))
        and not (isinstance(node, ast.ImportFrom) and node.module and node.module.endswith("ttnn.fused"))
    ]
    fp = Recorder()
    scope = dict(
        __file__=str(path),
        fp=fp,
        ttnn=NS(float32="fp32", ROW_MAJOR_LAYOUT="row", TILE_LAYOUT="tile", DRAM_MEMORY_CONFIG="dram"),
    )
    exec(compile(tree, str(path), "exec"), scope)
    return scope, fp


def test_phase_descriptor_records_both_policies_pair_flag_and_exact_row_offsets():
    scope, fp = load_descriptor()
    banks = {False: Tensor(10, (1, 1, 4160, 64)), True: Tensor(20, (1, 1, 4160, 64))}
    outputs = {False: Tensor(30, (1, 1, 9, 64)), True: Tensor(40, (1, 1, 9, 64))}
    pair = Tensor(50, (1, 1, 9, 64))
    scope["gather_phases"](banks, outputs, 4095, pair=pair)
    kernel = next(item for item in fp.calls if item[0] == "reader_kernel")
    assert kernel[1][0].endswith("phase_gather.cpp")
    named = dict(kernel[2]["named"])
    assert named["rows"] == 9 and named["pairs"] == 3 and named["pair_mask"] == 4
    assert fp.kernel.common_runtime_args == [4095, 10, 20, 20, 30, 40, 50]
    run = next(item for item in fp.calls if item[0] == "run_program")
    assert [tensor.address for tensor in run[1][0]] == [10, 20, 20, 30, 40, 50]


def test_carry_descriptor_batches_every_pair_and_rejects_a_second_tile_row():
    scope, fp = load_descriptor()
    sources = [Tensor(10 + i, (1, 1, 9, 64), "tile") for i in range(4)]
    targets = [Tensor(20 + i, (1, 1, 5, 64), "tile") for i in range(4)]
    scope["copy_carry"](sources, targets, 8)
    kernel = next(item for item in fp.calls if item[0] == "reader_kernel")
    assert kernel[1][0].endswith("carry_copy.cpp")
    assert dict(kernel[2]["named"])["pairs"] == 4
    assert fp.kernel.common_runtime_args == [8, 10, 11, 12, 13, 20, 21, 22, 23]
    sources[0].shape = (1, 1, 33, 64)
    with pytest.raises(ValueError):
        scope["copy_carry"](sources, targets, 8)


def test_phase_fill_preserves_fp32_bits_under_a_bfloat16_default(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.device_metadata import DevicePhaseCache

    value = torch.complex(
        torch.full((128, 32), 0.1234567, dtype=torch.float32), torch.full((128, 32), -0.2345678, dtype=torch.float32)
    )
    table = {False: value, True: value}
    plan = NS(
        config=NS(rope_head_dim=64),
        _frequencies=lambda kind: table[kind],
        upload=lambda value, **kw: value.clone(),
        write=lambda value, target: target.copy_(value),
        budget={},
    )
    monkeypatch.setitem(sys.modules, "ttnn", NS(float32="fp32", ROW_MAJOR_LAYOUT="row"))
    monkeypatch.setitem(
        sys.modules,
        "models.demos.blackhole.deepseek_v41.tt.fused.row_metadata",
        NS(gather_phases=lambda *a, **kw: None),
    )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        cache = DevicePhaseCache(plan)
        cache.prepare(plan, 1, {False: torch.empty(1, 1, 5, 64, dtype=torch.float32)})
    finally:
        torch.set_default_dtype(previous)
    assert cache.banks[False].dtype == torch.float32
    assert torch.equal(cache.banks[False][:, :, :128].view(torch.int32), phase_rows(value).view(torch.int32))


def test_reference_phase_prefix_bits_do_not_depend_on_plan_padding():
    import math

    path = Path(__file__).resolve().parents[1] / "reference/deepseek/model.py"
    function = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "precompute_freqs_cis"
    )
    from functools import lru_cache

    scope = dict(torch=torch, math=math, lru_cache=lru_cache)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec"), scope)
    for original, theta in ((0, 10000.0), (128, 100000.0)):
        args = (original, theta, 4.0, 32.0, 1.0)
        short = scope["precompute_freqs_cis"](64, 512 + 9, *args)
        long = scope["precompute_freqs_cis"](64, 512 + 32, *args)
        assert torch.equal(phase_rows(short).view(torch.int32), phase_rows(long[:521]).view(torch.int32))
