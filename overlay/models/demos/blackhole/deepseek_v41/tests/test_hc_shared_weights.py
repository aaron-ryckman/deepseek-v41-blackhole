"""Source checks for HC shared weight selection and publication."""

import ast
from pathlib import Path

HC = Path(__file__).resolve().parents[1] / "tt/fused/hc_fast"


def test_explicit_shared_variant_is_admitted():
    module = ast.parse((HC / "__init__.py").read_text())
    call = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == "hc_project_rows")
    assert any(isinstance(node, ast.Constant) and node.value == "shared_weights_3" for node in ast.walk(call))


def test_weight_reader_publication_and_replay_lifecycle():
    source = (HC / "kernels/project_shared_reader.cpp").read_text()
    assert "if (group == 0)" in source
    assert source.index("wb.reserve_back") < source.index("if (group == 0)")
    # Every publisher retains its source pages until both peer copies complete.
    assert source.index("noc_async_read_barrier();") < source.index("noc_async_write(")
    assert source.index("noc_async_write_barrier();") < source.index("noc_semaphore_inc(")
    assert source.index("noc_async_atomic_barrier();") < source.index("wb.push_back")
    assert source.index("noc_semaphore_wait_min(ready, 1);") < source.index("noc_semaphore_set(ready, 0);")
    assert source.index("noc_semaphore_set(ready, 0);") < source.index("wb.push_back")
    assert "get_semaphore(2)" in source
    assert "get_semaphore(0)" not in source and "get_semaphore(1)" not in source
    assert "static_assert(noc_index == 0" in source
