"""Host-only attention selector contracts; device operations are boundary fakes."""

import importlib
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


class Kernel:
    def __init__(self):
        self.math_fidelity = "hifi4"
        self.math_approx_mode = False
        self.fp32_dest_acc_en = True
        self.packer_l1_acc = False
        self.dst_full_sync_en = False


class Tensor:
    def __init__(self, shape, mesh, events, name):
        self.shape = shape
        self.padded_shape = (*shape[:-2], 32, shape[-1])
        self.dtype, self.layout, self.memory = "bf16", "tile", "dram"
        self.mesh, self.events, self.name = mesh, events, name
        self.allocated, self.sharded = True, False

    def device(self): return self.mesh
    def is_allocated(self): return self.allocated
    def is_sharded(self): return self.sharded
    def memory_config(self): return self.memory

    def __getitem__(self, index):
        self.events.append(("slice", self.name, index[-1].start, index[-1].stop))
        start, stop, _ = index[-1].indices(self.shape[-1])
        return Tensor((*self.shape[:-1], stop - start), self.mesh, self.events, "qa" if start == 0 else "kv")


@pytest.fixture
def setup(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "tt"
    package_name = "_attention_norm_test"
    package = ModuleType(package_name)
    package.__path__ = [str(root)]
    monkeypatch.setitem(sys.modules, package_name, package)
    ttnn = ModuleType("ttnn")
    ttnn.bfloat16, ttnn.TILE_LAYOUT, ttnn.DRAM_MEMORY_CONFIG = "bf16", "tile", "dram"
    ttnn.MathFidelity = SimpleNamespace(HiFi4="hifi4")
    ttnn.WormholeComputeKernelConfig = Kernel
    monkeypatch.setitem(sys.modules, "ttnn", ttnn)
    name = package_name + ".attention_norm_inputs"
    spec = importlib.util.spec_from_file_location(name, root / "attention_norm_inputs.py")
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    variants = importlib.import_module(package_name + ".fused.kernel_variants")
    events, mesh = [], object()
    source = Tensor((1, 1, 5, 1792), mesh, events, "joined")
    x = Tensor((1, 1, 5, 5120), mesh, events, "x")
    base = SimpleNamespace(kernel=Kernel(), fp32_attention_norm=False,
        config=SimpleNamespace(dim=5120, q_lora_rank=1280, head_dim=512, norm_eps=1e-20),
        wqakv=object(), wqakv_program=object(),
        qnorm=Tensor((1, 1, 1, 1280), mesh, events, "qweight"),
        kvnorm=Tensor((1, 1, 1, 512), mesh, events, "kvweight"))

    def linear(value, weight, *, program):
        events.append(("linear", value, weight, program))
        return source

    def baseline(value):
        events.append(("qa_kv", value))
        return "baseline_qa", "baseline_kv"

    def norm(value, weight):
        events.append(("native_norm", value, weight))
        return ("normalized", value, weight)

    def candidate(value, weight, **kwargs):
        events.append(("offset_norm", value, weight, kwargs))
        return ("normalized_offset", value, weight)

    base._linear, base._qa_kv, base._norm = linear, baseline, norm
    rms = ModuleType(package_name + ".fused.rms_rows")
    rms.rms_rows = candidate
    monkeypatch.setitem(sys.modules, rms.__name__, rms)
    monkeypatch.delenv(module.SWITCH, raising=False)
    return SimpleNamespace(module=module, base=base, x=x, source=source, events=events,
        variants=variants, monkeypatch=monkeypatch, mesh=mesh)


def test_default_off_preserves_original_calls_without_inspecting_metadata(setup):
    s = setup
    qa, kv = s.module.prepare_norm_inputs(s.base, object(), rows=5)
    s.module.normalize_input(s.base, qa, s.base.qnorm)
    s.events.append(("qb",))
    s.events.append(("query_rope",))
    s.module.normalize_input(s.base, kv, s.base.kvnorm)
    assert [event[0] for event in s.events] == ["qa_kv", "native_norm", "qb", "query_rope", "native_norm"]


@pytest.mark.parametrize("rows", (5, 9))
def test_enabled_views_project_once_and_normalize_lazily_with_frozen_one_core(setup, rows):
    s = setup
    s.x.shape = (1, 1, rows, 5120)
    s.source.shape = (1, 1, rows, 1792)
    s.monkeypatch.setenv(s.module.SWITCH, "1")
    qa, kv = s.module.prepare_norm_inputs(s.base, s.x, rows=rows)
    assert isinstance(qa, s.module.OffsetNormView) and isinstance(kv, s.module.OffsetNormView)
    assert len(s.events) == 1 and s.events[0][0] == "linear"
    s.module.normalize_input(s.base, qa, s.base.qnorm)
    s.events.extend((("qb",), ("query_rope",)))
    s.module.normalize_input(s.base, kv, s.base.kvnorm)
    assert [event[0] for event in s.events] == ["linear", "offset_norm", "qb", "query_rope", "offset_norm"]
    for event, width, offset in ((s.events[1], 1280, 0), (s.events[-1], 512, 1280)):
        assert event[1] is s.source
        assert event[3] == dict(epsilon=1e-20, width=width, column_offset=offset, source_width=1792, row_groups=1)


@pytest.mark.parametrize("field,value", (("math_fidelity", "hifi2"), ("math_approx_mode", True),
    ("fp32_dest_acc_en", False), ("packer_l1_acc", True), ("dst_full_sync_en", True),
    ("fp32_dest_acc_en", 1), ("math_approx_mode", 0)))
def test_unsupported_kernel_precision_uses_original_projection(setup, field, value):
    s = setup
    s.monkeypatch.setenv(s.module.SWITCH, "1")
    setattr(s.base.kernel, field, value)
    assert s.module.prepare_norm_inputs(s.base, s.x, rows=5) == ("baseline_qa", "baseline_kv")
    assert [event[0] for event in s.events] == ["qa_kv"]


@pytest.mark.parametrize("change", ("rows", "separate", "fp32", "epsilon", "rank", "head", "kernel_type"))
def test_other_unsupported_configs_keep_original_path(setup, change):
    s = setup
    s.monkeypatch.setenv(s.module.SWITCH, "1")
    rows = 5
    if change == "rows": rows = 32
    elif change == "separate": s.base.wqakv = None
    elif change == "fp32": s.base.fp32_attention_norm = True
    elif change == "epsilon": s.base.config.norm_eps = 1e-6
    elif change == "rank": s.base.config.q_lora_rank = 1024
    elif change == "head": s.base.config.head_dim = 128
    elif change == "kernel_type": s.base.kernel = SimpleNamespace(**vars(s.base.kernel))
    assert s.module.prepare_norm_inputs(s.base, s.x, rows=rows) == ("baseline_qa", "baseline_kv")
    assert s.events[0][0] == "qa_kv" and len(s.events) == 1


@pytest.mark.parametrize("target,field,value", (("x", "dtype", "fp32"), ("x", "layout", "rm"),
    ("x", "memory", "l1"), ("x", "shape", (1, 1, 5, 1024)),
    ("qnorm", "shape", (1, 1, 1, 1024)), ("kvnorm", "dtype", "fp32"),
    ("qnorm", "mesh", object()), ("kvnorm", "sharded", True), ("x", "allocated", False),
    ("x", "padded_shape", (1, 1, 64, 5120))))
def test_unsupported_inputs_and_weights_fall_back_before_projection(setup, target, field, value):
    s = setup
    s.monkeypatch.setenv(s.module.SWITCH, "1")
    setattr(s.x if target == "x" else getattr(s.base, target), field, value)
    assert s.module.prepare_norm_inputs(s.base, s.x, rows=5) == ("baseline_qa", "baseline_kv")
    assert [event[0] for event in s.events] == ["qa_kv"]


def test_postprojection_rejection_slices_existing_joined_without_reprojection(setup):
    s = setup
    s.monkeypatch.setenv(s.module.SWITCH, "1")
    s.source.dtype = "fp32"
    qa, kv = s.module.prepare_norm_inputs(s.base, s.x, rows=5)
    assert [event[0] for event in s.events] == ["linear", "slice", "slice"]
    assert [event[2:] for event in s.events[1:]] == [(None, 1280), (1280, None)]
    s.module.normalize_input(s.base, qa, s.base.qnorm)
    s.module.normalize_input(s.base, kv, s.base.kvnorm)
    assert [event[0] for event in s.events][-2:] == ["native_norm", "native_norm"]


@pytest.mark.parametrize("change", ("flag", "context", "weight", "weight_metadata", "precision", "owner"))
def test_late_guard_failure_materializes_view_then_uses_native_norm(setup, change):
    s = setup
    s.monkeypatch.setenv(s.module.SWITCH, "1")
    _, view = s.module.prepare_norm_inputs(s.base, s.x, rows=5)
    weight, base = s.base.kvnorm, s.base
    if change == "flag": s.monkeypatch.setenv(s.module.SWITCH, "0")
    elif change == "weight": weight = Tensor(weight.shape, s.mesh, s.events, "other")
    elif change == "weight_metadata": weight.mesh = object()
    elif change == "precision": s.base.fp32_attention_norm = True
    elif change == "owner": base = SimpleNamespace(**vars(s.base))
    if change == "context":
        with s.variants.baseline_kernel_variants(): s.module.normalize_input(base, view, weight)
    else: s.module.normalize_input(base, view, weight)
    assert [event[0] for event in s.events] == ["linear", "slice", "native_norm"]
    assert s.events[-1][2] is weight


def test_flags_are_independent_and_baseline_context_restores_nested_scopes(setup):
    s = setup
    s.monkeypatch.setenv("QWEN38_DS41_ATTN_OUTPUT_PARTS", "1")
    s.monkeypatch.setenv("QWEN38_DS41_FMT_FUSE", "1")
    assert s.module.prepare_norm_inputs(s.base, s.x, rows=5) == ("baseline_qa", "baseline_kv")
    s.monkeypatch.setenv(s.module.SWITCH, "1")
    assert s.variants.kernel_variants_enabled()
    with s.variants.baseline_kernel_variants():
        assert not s.variants.kernel_variants_enabled()
        assert s.module.prepare_norm_inputs(s.base, s.x, rows=5) == ("baseline_qa", "baseline_kv")
        with s.variants.baseline_kernel_variants():
            assert s.module.prepare_norm_inputs(s.base, s.x, rows=5) == ("baseline_qa", "baseline_kv")
        assert not s.variants.kernel_variants_enabled()
    assert s.variants.kernel_variants_enabled()
    qa, _ = s.module.prepare_norm_inputs(s.base, s.x, rows=5)
    assert isinstance(qa, s.module.OffsetNormView)
    with pytest.raises(RuntimeError):
        with s.variants.baseline_kernel_variants(): raise RuntimeError("scope exit")
    assert s.variants.kernel_variants_enabled()
