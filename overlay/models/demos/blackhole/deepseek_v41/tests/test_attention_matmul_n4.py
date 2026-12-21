"""Limit the N4 attention dispatcher to the per-row compressed slab."""

import ast
from pathlib import Path


def test_only_four_own_call_sites_are_dispatched():
    from models.demos.blackhole.deepseek_v41.tt import row_plan

    source = ast.parse(Path(row_plan.__file__).read_text())
    own = []
    for cls in source.body:
        if not isinstance(cls, ast.ClassDef) or cls.name != "RowAttention":
            continue
        for method in cls.body:
            if isinstance(method, ast.FunctionDef):
                for call in ast.walk(method):
                    if (
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id == "own_attention_matmul"
                    ):
                        own.append((method.name, ast.unparse(call.args[0])))
    assert own == [("score_own", "q"), ("attend_own", "own"), ("attend_own", "own"), ("attend_own", "own")]
