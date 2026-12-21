# SPDX-License-Identifier: Apache-2.0
"""CPU-only descriptor and dispatch contracts for native-precision N4."""

import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "models.demos.blackhole.deepseek_v41.tt"
LEGACY = "QWEN38_DS41_QKPV_JIT_N4"
SWITCH = "QWEN38_DS41_QKPV_NATIVE_N4"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class NativeContractTests(unittest.TestCase):
    def setUp(self):
        self.scope = load(PREFIX + ".fused.kernel_variants", ROOT / "tt/fused/kernel_variants.py")
        self.modules = patch.dict(sys.modules, {PREFIX + ".fused.kernel_variants": self.scope})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.legacy = load(PREFIX + ".fused.attention_matmul_n4", ROOT / "tt/fused/attention_matmul_n4/__init__.py")
        sys.modules[PREFIX + ".fused.attention_matmul_n4"] = self.legacy
        self.addCleanup(sys.modules.pop, PREFIX + ".fused.attention_matmul_n4", None)
        self.contract = load(
            PREFIX + ".fused.attention_matmul_n4.native_contract",
            ROOT / "tt/fused/attention_matmul_n4/native_contract.py",
        )
        sys.modules[PREFIX + ".fused.attention_matmul_n4.native_contract"] = self.contract
        self.addCleanup(sys.modules.pop, PREFIX + ".fused.attention_matmul_n4.native_contract", None)
        self.mesh = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
        self.calls, self.programs = [], []
        self.sentinel = object()
        self.ttnn = SimpleNamespace(
            bfloat16="bf16",
            float32="fp32",
            TILE_LAYOUT="tile",
            DRAM_MEMORY_CONFIG="dram",
            MathFidelity=SimpleNamespace(HiFi4="hifi4"),
            CBDescriptor=lambda **kw: SimpleNamespace(**kw),
            CBFormatDescriptor=lambda **kw: SimpleNamespace(**kw),
            matmul=lambda a, b, **kw: self.calls.append((a, b, kw)) or self.sentinel,
        )
        self.fp = SimpleNamespace(
            REPO_ROOT=ROOT.parents[3],
            TILE_BYTES={"bf16": 2048, "fp32": 4096},
            allocate=lambda shape, dtype, layout, mesh: self.tensor(shape, dtype),
            split_work=lambda count, mesh: [
                SimpleNamespace(core=SimpleNamespace(x=i // 10, y=i % 10), start=i) for i in range(count)
            ],
            core_rectangle=lambda work, mesh: tuple((w.core.x, w.core.y) for w in work),
            cb_descriptor=lambda index, dtype, page, pages, cores: SimpleNamespace(
                index=index, dtype=dtype, page=page, pages=pages, cores=cores
            ),
            accessor_args=lambda tensor: [2, 2048 if tensor.dtype == "bf16" else 4096],
            reader_kernel=lambda source, cores, ct, rt, **kw: SimpleNamespace(
                source=source, cores=cores, ct=ct, rt=rt, options=kw
            ),
            writer_kernel=lambda source, cores, ct, rt, **kw: SimpleNamespace(
                source=source, cores=cores, ct=ct, rt=rt, options=kw
            ),
            compute_kernel=lambda source, cores, ct, **kw: SimpleNamespace(
                source=source, cores=cores, ct=ct, options=kw
            ),
            program_descriptor=lambda kernels, **kw: SimpleNamespace(kernels=kernels, **kw),
            program_meta=lambda *a, **kw: kw,
            run_program=lambda io, program, **kw: self.programs.append((io, program, kw)),
        )
        self.fake = patch.dict(
            sys.modules,
            {
                "ttnn": self.ttnn,
                "models.demos.blackhole.qwen38_flash_next.ttnn.fused": SimpleNamespace(program=self.fp),
            },
        )
        self.fake.start()
        self.addCleanup(self.fake.stop)
        self.compute = SimpleNamespace(
            math_fidelity="hifi4",
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=False,
            dst_full_sync_en=False,
        )
        self.env = patch.dict(os.environ, {LEGACY: "1", SWITCH: "1"})
        self.env.start()
        self.addCleanup(self.env.stop)
        tree = ast.parse((ROOT / "tt/row_plan.py").read_text())
        helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "own_attention_matmul")
        namespace = dict(__package__=PREFIX)
        exec(compile(ast.Module(body=[helper], type_ignores=[]), "own-attention-dispatch", "exec"), namespace)
        self.dispatch = namespace["own_attention_matmul"]
        self.legacy.attention_matmul_n4 = lambda a, b: "legacy-n4"

    def tensor(self, shape, dtype="bf16"):
        return SimpleNamespace(
            shape=tuple(shape),
            padded_shape=(*shape[:-2], (shape[-2] + 31) // 32 * 32, shape[-1]),
            dtype=dtype,
            layout="tile",
            is_sharded=lambda: False,
            memory_config=lambda: "dram",
            device=lambda: self.mesh,
            buffer_address=lambda: 65536,
        )

    def operands(self, rows=5, dtype="bf16"):
        return self.tensor((1, rows, 16, 512), dtype), self.tensor((1, rows, 512, 512))

    def test_k2_descriptor_has_double_buffers_and_full_precision_partials(self):
        for rows in (5, 9):
            for dtype in ("bf16", "fp32"):
                with self.subTest(rows=rows, dtype=dtype):
                    self.programs.clear()
                    a, b = self.operands(rows, dtype)
                    output = self.contract.native_attention_matmul_n4(a, b)
                    io, program, options = self.programs[-1]
                    self.assertEqual(io, [a, b, output])
                    self.assertEqual(program.kernels[2].ct, [2, 1, 2, 2, 1, 8, 4, 8, 1, 1, 1, 4, 4, 1, 4, 0, 0, 0])
                    self.assertEqual(program.kernels[2].options["unpack_to_dest_fp32"], (5,))
                    self.assertTrue(program.kernels[2].options["fp32_dest"])
                    self.assertFalse(program.kernels[2].options["approx"])
                    self.assertEqual((program.cbs[0].pages, program.cbs[1].pages), (4, 16))
                    self.assertEqual(len(program.kernels[0].cores), rows * 4)
                    self.assertTrue(program.kernels[0].source.endswith("reader_native_k2.cpp"))
                    self.assertEqual(program.cbs[2].total_size, 4 * 4096)
                    self.assertEqual([x.buffer_index for x in program.cbs[2].format_descriptors], [4, 5])
                    self.assertEqual(options["meta"]["outputs"], ((output, a),))

    def test_k1_diagnostic_changes_only_partial_precision(self):
        a, b = self.operands()
        self.contract.native_attention_matmul_n4(a, b, mode="k1_fp32")
        _, program, _ = self.programs[-1]
        self.assertEqual(program.kernels[2].ct, self.legacy.compute_args())
        self.assertEqual((program.cbs[0].pages, program.cbs[1].pages), (2, 8))
        self.assertTrue(program.kernels[0].source.endswith("/reader.cpp"))
        self.assertEqual(program.kernels[2].options["unpack_to_dest_fp32"], (5,))
        with self.assertRaises(ValueError):
            self.contract.native_attention_matmul_n4(a, b, mode="unknown")

    def test_k2_reader_preserves_every_k_and_n_tile_in_order(self):
        for rows in (5, 9):
            rhs = []
            for row in range(rows):
                for shard in range(4):
                    lhs, blocks, out = self.contract.tile_ids(row, shard, mode="k2_fp32")
                    self.assertEqual(lhs, list(range(row * 16, row * 16 + 16)))
                    self.assertEqual(len(blocks), 8)
                    for block, ids in enumerate(blocks):
                        expected = [
                            row * 256 + k * 16 + shard * 4 + n for k in (block * 2, block * 2 + 1) for n in range(4)
                        ]
                        self.assertEqual(ids, expected)
                        rhs.extend(ids)
                    self.assertEqual(out, [row * 16 + shard * 4 + n for n in range(4)])
            self.assertEqual(sorted(rhs), list(range(rows * 256)))
        source = (ROOT / "tt/fused/attention_matmul_n4/kernels/reader_native_k2.cpp").read_text()
        for fragment in (
            "k += 2",
            "lhs.reserve_back(2)",
            "rhs.reserve_back(8)",
            "lhs.push_back(2)",
            "rhs.push_back(8)",
        ):
            self.assertIn(fragment, source)

    def test_unsafe_legacy_no_grid_now_falls_back_without_new_flag(self):
        a, b = self.operands()
        os.environ.pop(SWITCH)
        kwargs = dict(dtype="fp32", compute_kernel_config=object())
        self.assertIs(self.dispatch(a, b, **kwargs), self.sentinel)
        self.assertEqual(self.calls, [(a, b, kwargs)])
        self.assertFalse(self.programs)

    def test_explicit_grid_keeps_legacy_precision_without_new_opt_in(self):
        a, b = self.operands()
        for setting in (None, "0"):
            if setting is None:
                os.environ.pop(SWITCH, None)
            else:
                os.environ[SWITCH] = setting
            self.assertEqual(self.dispatch(a, b, dtype="fp32", core_grid=SimpleNamespace(x=8, y=8)), "legacy-n4")
        kwargs = dict(dtype="fp32", core_grid=SimpleNamespace(x=4, y=8))
        self.assertIs(self.dispatch(a, b, **kwargs), self.sentinel)
        self.assertEqual(self.calls[-1], (a, b, kwargs))

    def test_explicit_grid_precision_opt_in_uses_measured_k2_full_fp32(self):
        for rows in (5, 9):
            for dtype in ("bf16", "fp32"):
                with self.subTest(rows=rows, dtype=dtype):
                    self.programs.clear()
                    a, b = self.operands(rows, dtype)
                    result = self.dispatch(a, b, dtype="fp32", core_grid=SimpleNamespace(x=8, y=8),
                                           compute_kernel_config=self.compute)
                    self.assertNotEqual(result, "legacy-n4")
                    self.assertEqual(len(self.programs), 1)
                    self.assertEqual(self.programs[0][1].kernels[2].ct, self.contract.compute_args("k2_fp32"))
                    self.assertEqual(self.programs[0][1].kernels[2].options["unpack_to_dest_fp32"], (5,))
        self.programs.clear()
        with self.scope.baseline_kernel_variants():
            kwargs = dict(dtype="fp32", core_grid=SimpleNamespace(x=8, y=8),compute_kernel_config=self.compute)
            self.assertIs(self.dispatch(a, b, **kwargs), self.sentinel)
            self.assertEqual(self.calls[-1], (a, b, kwargs))
        self.assertFalse(self.programs)

    def test_explicit_grid_precision_opt_in_keeps_native_fallback_for_unsupported_math(self):
        a, b = self.operands()
        for update in (dict(compute_kernel_config=None), dict(memory_config="l1"), dict(transpose_a=True)):
            with self.subTest(update=update):
                kwargs = dict(dtype="fp32", core_grid=SimpleNamespace(x=8, y=8), compute_kernel_config=self.compute)
                kwargs.update(update)
                self.assertIs(self.dispatch(a, b, **kwargs), self.sentinel)
                self.assertEqual(self.calls[-1], (a, b, kwargs))

    def test_native_flag_requires_legacy_flag_shape_output_and_target_scope(self):
        a, b = self.operands()
        self.assertIsNot(self.dispatch(a, b, dtype="fp32", compute_kernel_config=self.compute), self.sentinel)
        for flag in (None, "0", "true"):
            if flag is None:
                os.environ.pop(LEGACY, None)
            else:
                os.environ[LEGACY] = flag
            self.assertIs(self.dispatch(a, b, dtype="fp32", compute_kernel_config=self.compute), self.sentinel)
        os.environ[LEGACY] = "1"
        self.assertIs(self.dispatch(a, b, dtype="bf16"), self.sentinel)
        a, b = self.operands(rows=1)
        self.assertIs(self.dispatch(a, b, dtype="fp32", compute_kernel_config=self.compute), self.sentinel)
        a, b = self.operands()
        with self.scope.baseline_kernel_variants():
            self.assertIs(self.dispatch(a, b, dtype="fp32", compute_kernel_config=self.compute), self.sentinel)
            with self.scope.baseline_kernel_variants():
                self.assertFalse(self.contract.native_enabled())
        self.assertTrue(self.contract.native_enabled())

    def test_no_grid_native_flag_preserves_custom_kwargs_by_falling_back(self):
        a, b = self.operands()
        for update in (
            dict(compute_kernel_config=None),
            dict(
                compute_kernel_config=SimpleNamespace(
                    math_fidelity="hifi2", math_approx_mode=False, fp32_dest_acc_en=True
                )
            ),
            dict(
                compute_kernel_config=SimpleNamespace(
                    math_fidelity="hifi4", math_approx_mode=True, fp32_dest_acc_en=True
                )
            ),
            dict(
                compute_kernel_config=SimpleNamespace(
                    math_fidelity="hifi4", math_approx_mode=False, fp32_dest_acc_en=False
                )
            ),
            dict(
                compute_kernel_config=SimpleNamespace(
                    math_fidelity="hifi4", math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
                )
            ),
            dict(
                compute_kernel_config=SimpleNamespace(
                    math_fidelity="hifi4", math_approx_mode=False, fp32_dest_acc_en=True, dst_full_sync_en=True
                )
            ),
            dict(memory_config="l1"),
            dict(transpose_a=True),
            dict(transpose_b=False),
            dict(bias=object()),
            dict(program_config=object()),
        ):
            with self.subTest(update=update):
                self.calls.clear()
                self.programs.clear()
                kwargs = dict(dtype="fp32", compute_kernel_config=self.compute)
                kwargs.update(update)
                self.assertIs(self.dispatch(a, b, **kwargs), self.sentinel)
                self.assertEqual(self.calls, [(a, b, kwargs)])
                self.assertFalse(self.programs)

    def test_all_flags_unset_keeps_original_native_arguments(self):
        os.environ.pop(LEGACY)
        os.environ.pop(SWITCH)
        a, b = object(), object()
        kwargs = dict(dtype="fp32", compute_kernel_config=object(), core_grid=object())
        self.assertIs(self.dispatch(a, b, **kwargs), self.sentinel)
        self.assertEqual(self.calls, [(a, b, kwargs)])


if __name__ == "__main__":
    unittest.main()
