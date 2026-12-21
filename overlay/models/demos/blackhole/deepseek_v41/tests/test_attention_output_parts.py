"""Pure host selection contracts; the measured metadata guard runs unchanged."""

import importlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


PACKAGE = "models.demos.blackhole.deepseek_v41.tt"


@pytest.fixture
def selector(monkeypatch):
    events = []
    joined, native_output, segmented_output = object(), object(), object()
    mesh = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))

    class Program:
        def __init__(self, **values):
            self.values = values

        def to_json(self):
            return json.dumps(self.values, sort_keys=True)

    def concat(parts, **kwargs):
        events.append(("concat", parts, kwargs))
        return joined

    native = SimpleNamespace(
        bfloat16="BF16", bfloat8_b="BF8", TILE_LAYOUT="TILE", DRAM_MEMORY_CONFIG="DRAM",
        MathFidelity=SimpleNamespace(HiFi4="HiFi4"),
        MatmulMultiCoreReuseMultiCast1DProgramConfig=Program, concat=concat,
    )
    monkeypatch.setitem(sys.modules, "ttnn", native)
    # The measured helper imports the native program API at module load. Its
    # metadata validation and served config factory below execute unchanged.
    fp_package_name = "models.demos.blackhole.qwen38_flash_next.ttnn.fused"
    fp_package = ModuleType(fp_package_name)
    fp_package.program = SimpleNamespace()
    monkeypatch.setitem(sys.modules, fp_package_name, fp_package)
    helper_name = PACKAGE + ".fused.attention_parts"
    source = Path(__file__).resolve().parents[1] / "tt/fused/attention_parts/__init__.py"
    spec = importlib.util.spec_from_file_location(helper_name, source)
    helper = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, helper_name, helper)
    spec.loader.exec_module(helper)

    def candidate(*args, **kwargs):
        events.append(("segmented", args, kwargs))
        return segmented_output

    monkeypatch.setattr(helper, "wo_b_parts", candidate)
    module = importlib.import_module(PACKAGE + ".attention_output_parts")
    variants = importlib.import_module(PACKAGE + ".fused.kernel_variants")

    def tensor(shape, dtype, *, device=mesh):
        return SimpleNamespace(
            shape=shape,
            padded_shape=(*shape[:-2], (shape[-2] + 31) // 32 * 32, shape[-1]),
            dtype=dtype, layout="TILE", memory_config=lambda: "DRAM",
            device=lambda: device, is_allocated=lambda: True,
        )

    parts = [tensor((1, 1, 5, 1024), "BF16"), tensor((1, 1, 5, 1024), "BF16")]

    def linear(*args, **kwargs):
        events.append(("linear", args, kwargs))
        return native_output

    base = SimpleNamespace(
        activation_quantization=False,
        wob=tensor((1, 1, 2048, 5120), "BF8"),
        wob_program=helper.served_program(mesh),
        kernel=SimpleNamespace(math_fidelity="HiFi4", math_approx_mode=False, fp32_dest_acc_en=True,
                               packer_l1_acc=False, dst_full_sync_en=False),
        dense_kernel=object(), _linear=linear,
    )
    monkeypatch.delenv("QWEN38_DS41_WOB_PARTS", raising=False)
    return SimpleNamespace(**locals())


def assert_native(h, *, rows=5):
    assert h.module.project_output_parts(h.base, h.parts, rows=rows) is h.native_output
    assert h.events == [
        ("concat", h.parts, {"dim": -1}),
        ("linear", (h.joined, h.base.wob), {"program": h.base.wob_program}),
    ]


def test_default_off_preserves_exact_native_order_without_reading_metadata(selector):
    h = selector
    h.parts[:] = [object(), object()]
    h.base.kernel = object()
    assert_native(h)


@pytest.mark.parametrize("setting", ["0", "", "true", "2", "invalid"])
def test_only_literal_one_enables(selector, setting):
    selector.monkeypatch.setenv("QWEN38_DS41_WOB_PARTS", setting)
    assert_native(selector)


@pytest.mark.parametrize("rows", [5, 9])
def test_enabled_uses_original_parts_weight_program_and_base_kernel(selector, rows):
    h = selector
    h.monkeypatch.setenv("QWEN38_DS41_WOB_PARTS", "1")
    for part in h.parts:
        part.shape = (1, 1, rows, 1024)
    assert h.module.project_output_parts(h.base, h.parts, rows=rows) is h.segmented_output
    assert h.events == [("segmented", (h.parts, h.base.wob), {
        "program_config": h.base.wob_program, "compute_kernel_config": h.base.kernel,
    })]


def test_other_selectors_do_not_enable_wo_b_parts(selector):
    h = selector
    for name in ("QWEN38_DS41_RMS_ROWS", "QWEN38_DS41_FMT_FUSE", "QWEN38_DS41_HC_ROW_GROUPS"):
        h.monkeypatch.setenv(name, "1")
    assert_native(h)


@pytest.mark.parametrize("rows", [1, 32])
def test_prompt_and_single_row_stay_native(selector, rows):
    selector.monkeypatch.setenv("QWEN38_DS41_WOB_PARTS", "1")
    assert_native(selector, rows=rows)


@pytest.mark.parametrize("unsupported", [
    "part_count", "shape", "row_mismatch", "padding", "dtype", "layout", "memory", "unallocated", "mesh",
    "weight_shape", "weight_padding", "weight_dtype", "weight_layout", "weight_memory", "weight_unallocated",
    "weight_mesh", "program_missing", "program_type", "program_config", "kernel_missing", "fidelity", "approx",
    "fp32", "packer_l1", "dst_sync", "activation_quantization",
])
def test_unsupported_contracts_use_original_native_path(selector, unsupported):
    h = selector
    h.monkeypatch.setenv("QWEN38_DS41_WOB_PARTS", "1")
    part, weight, kernel = h.parts[1], h.base.wob, h.base.kernel
    if unsupported == "part_count":
        h.parts.pop()
    elif unsupported in ("shape", "row_mismatch"):
        h.parts[0].shape = (1, 1, 9, 1024) if unsupported == "row_mismatch" else (1, 1, 5, 512)
    elif unsupported == "padding":
        part.padded_shape = (1, 1, 64, 1024)
    elif unsupported == "dtype":
        part.dtype = "FP32"
    elif unsupported == "layout":
        part.layout = "RM"
    elif unsupported == "memory":
        part.memory_config = lambda: "L1"
    elif unsupported == "unallocated":
        part.is_allocated = lambda: False
    elif unsupported == "mesh":
        part.device = object
    elif unsupported == "weight_shape":
        weight.shape = (1, 1, 1024, 5120)
    elif unsupported == "weight_padding":
        weight.padded_shape = (1, 1, 4096, 5120)
    elif unsupported == "weight_dtype":
        weight.dtype = "BF16"
    elif unsupported == "weight_layout":
        weight.layout = "RM"
    elif unsupported == "weight_memory":
        weight.memory_config = lambda: "L1"
    elif unsupported == "weight_unallocated":
        weight.is_allocated = lambda: False
    elif unsupported == "weight_mesh":
        weight.device = object
    elif unsupported == "program_missing":
        h.base.wob_program = None
    elif unsupported == "program_type":
        h.base.wob_program = object()
    elif unsupported == "program_config":
        h.base.wob_program.values["in0_block_w"] = 8
    elif unsupported == "kernel_missing":
        h.base.kernel = None
    elif unsupported == "fidelity":
        kernel.math_fidelity = "HiFi2"
    elif unsupported == "approx":
        kernel.math_approx_mode = True
    elif unsupported == "fp32":
        kernel.fp32_dest_acc_en = False
    elif unsupported == "packer_l1":
        kernel.packer_l1_acc = True
    elif unsupported == "dst_sync":
        kernel.dst_full_sync_en = True
    elif unsupported == "activation_quantization":
        h.base.activation_quantization = True
    else:
        raise AssertionError(unsupported)
    assert_native(h)


def test_draft_scope_nested_restore_and_exception_keep_environment_unchanged(selector):
    h = selector
    h.monkeypatch.setenv("QWEN38_DS41_WOB_PARTS", "1")
    with pytest.raises(RuntimeError, match="stop"):
        with h.variants.baseline_kernel_variants():
            assert_native(h)
            h.events.clear()
            with h.variants.baseline_kernel_variants():
                assert_native(h)
            h.events.clear()
            assert_native(h)
            raise RuntimeError("stop")
    assert h.module.os.environ["QWEN38_DS41_WOB_PARTS"] == "1"
    assert h.variants.kernel_variants_enabled()
    h.events.clear()
    assert h.module.project_output_parts(h.base, h.parts, rows=5) is h.segmented_output


def test_selector_is_rechecked_per_call(selector):
    h = selector
    h.monkeypatch.setenv("QWEN38_DS41_WOB_PARTS", "1")
    assert h.module.project_output_parts(h.base, h.parts, rows=5) is h.segmented_output
    h.events.clear()
    h.monkeypatch.delenv("QWEN38_DS41_WOB_PARTS")
    assert_native(h)


@pytest.mark.parametrize("error", [ValueError("device contract failed"), RuntimeError("device launch failed")])
def test_candidate_execution_errors_propagate_without_native_retry(selector, error):
    h = selector
    h.monkeypatch.setenv("QWEN38_DS41_WOB_PARTS", "1")

    def fail(*args, **kwargs):
        raise error

    h.monkeypatch.setattr(h.helper, "wo_b_parts", fail)
    with pytest.raises(type(error), match=str(error)):
        h.module.project_output_parts(h.base, h.parts, rows=5)
    assert h.events == []
