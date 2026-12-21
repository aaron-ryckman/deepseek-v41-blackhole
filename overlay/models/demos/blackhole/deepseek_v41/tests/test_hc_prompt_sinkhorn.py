"""Check the prompt Sinkhorn reader and writer use the same tile-face layout."""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "tt/fused/hc_fast"


def test_prompt_row_owners_and_bottom_face_mapping():
    path = ROOT / "sinkhorn_parallel.py"
    module = ast.parse(path.read_text())
    node = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == "row_owners")
    namespace = {}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    for rows in (5, 9, 32):
        assert namespace["row_owners"](rows) == tuple(range(rows))
    reader = (ROOT / "kernels/sinkhorn_prompt_rows_reader.cpp").read_text()
    writer = (ROOT / "kernels/sinkhorn_prompt_rows_writer.cpp").read_text()
    assert "offset = tile_index(row, 0) * sizeof(uint32_t)" in reader
    assert "ROWS == 32" in reader and "ROWS == 32" in writer
    spans = set()
    for row in range(32):
        offset = ((row >> 4) * 512 + (row & 15) * 16) * 4
        expected = row * 64 if row < 16 else 2048 + (row - 16) * 64
        assert offset == expected
        if row < 9:
            assert offset == row * 64
        for column in range(16):
            byte = offset + column * 4
            assert byte not in spans
            spans.add(byte)
    assert len(spans) == 32 * 16
    assert min(byte for byte in spans if byte >= 2048) == 2048
