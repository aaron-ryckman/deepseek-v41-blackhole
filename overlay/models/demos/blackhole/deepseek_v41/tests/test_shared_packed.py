# SPDX-License-Identifier: Apache-2.0
"""Check packed shared-expert activation order and native conversion boundaries."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_off_activation_ast_matches_original_chain():
    tree = ast.parse((ROOT / "tt/moe_shared.py").read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SplitSharedExpert")
    call = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__call__")
    assignments = [
        n
        for n in ast.walk(call)
        if isinstance(n, ast.Assign)
        and isinstance(n.value, ast.Call)
        and isinstance(n.value.func, ast.Attribute)
        and n.value.func.attr == "multiply"
    ]
    assert len(assignments) == 1
    chain = assignments[0].value
    assert [ast.unparse(a) for a in chain.args] == ["both[:, :, :, :q]", "both[:, :, :, q:]"]
    assert [k.arg for k in chain.keywords] == [
        "dtype",
        "memory_config",
        "input_tensor_a_activations",
        "input_tensor_b_activations",
    ]


def test_compute_reuses_native_fp32_activation_pipeline():
    source = (ROOT / "tt/fused/shared_packed/kernels/compute.cpp").read_text()
    assert (
        '#include "ttnn/operations/eltwise/binary_ng/device/kernels/compute/eltwise_binary_sfpu_no_bcast.cpp"' in source
    )
    assert "unary_min_tile(i, 0x41200000u);" in source
    assert source.index("unary_min_tile(i,") < source.index("silu_tile(i);")
    assert "clamp_tile(i, 0xc1200000u, 0x41200000u);" in source
    assert "#define BINARY_SFPU_INIT mul_binary_tile_init();" in source
    assert "#define BINARY_SFPU_OP mul_binary_tile" in source


def test_compute_preserves_native_post_typecast_before_bf16_pack():
    source = (ROOT / "tt/fused/shared_packed/kernels/compute.cpp").read_text()
    assert "#define SFPU_OP_TYPECAST_INCLUDE 1" in source
    post = source.split("#define PROCESS_POST_ACTIVATIONS(i)", 1)[1].split("#define BINARY_SFPU_INIT", 1)[0]
    assert "typecast_tile_init<0u, 5u>();" in post
    assert "typecast_tile<0u, 5u>(i);" in post
    assert post.index("typecast_tile_init<0u, 5u>();") < post.index("typecast_tile<0u, 5u>(i);")
