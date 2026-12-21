"""Exercise the actual row methods while replacing only device-operation boundaries."""
import ast
import importlib.util
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

TT = Path(__file__).resolve().parents[1] / "tt"
PACKAGE = "models.demos.blackhole.deepseek_v41.tt"


def method(name):
    source = ast.parse((TT / "row_plan.py").read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "RowAttention")
    node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    namespace = {"__package__": PACKAGE, "os": os, "row_heads_enabled": lambda: False}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(TT / "row_plan.py"), "exec"), namespace)
    return namespace[name]


def install(monkeypatch, name, **functions):
    module = ModuleType(name)
    for key, value in functions.items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def fresh_selector(monkeypatch, filename):
    name = PACKAGE + "." + filename
    spec = importlib.util.spec_from_file_location(name, TT / (filename + ".py"))
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def project_setup(monkeypatch, *, target=True):
    events = []
    qa, kv, qr, kn, wide, qh, qrot, krot, x, phases = [object() for _ in range(10)]
    wqb, qnorm, kvnorm, program = [object() for _ in range(4)]

    def inputs(value):
        assert value is x
        events.append("inputs")
        return qa, kv

    def normalize(value, weight):
        if value is qa:
            assert weight is qnorm
            events.append("QA norm")
            return qr
        assert value is kv and weight is kvnorm
        events.append("KV norm")
        return kn

    def linear(value, weight, *, program):
        assert value is qr and weight is wqb and program is base.wqb_program
        events.append("QB")
        return wide

    def reshape(value, shape):
        assert value is wide and shape == (1, 5, 16, 512)
        events.append("Q heads")
        return qh

    def rope(value, phase, *, target):
        assert target is row.target_rope
        assert phase is phases
        events.append("Q RoPE" if value is qh else "KV RoPE")
        assert value is qh or value is kn
        return qrot if value is qh else krot

    base = SimpleNamespace(config=SimpleNamespace(local_heads=16, head_dim=512),
        _qa_kv=inputs, _norm=normalize, _linear=linear, qnorm=qnorm, kvnorm=kvnorm,
        wqb=wqb, wqb_program=program)
    row = SimpleNamespace(base=base, rows=5, reshape=reshape, target_rope=target)
    install(monkeypatch, PACKAGE + ".fused.rope_rows", rope_rows=rope)
    return events, row, x, phases, (qa, kv), (qr, qrot, krot)


def test_project_uses_lazy_selector_at_original_normalization_positions(monkeypatch):
    events, row, x, phases, inputs, expected = project_setup(monkeypatch)

    def prepare(base, value, *, rows):
        assert base is row.base and value is x and rows == 5
        events.append("selector inputs")
        return inputs

    def normalize(base, value, weight):
        assert base is row.base
        return base._norm(value, weight)

    row.base._qa_kv = lambda value: pytest.fail("The row method bypassed the selector")
    install(monkeypatch, PACKAGE + ".attention_norm_inputs", prepare_norm_inputs=prepare, normalize_input=normalize)
    assert method("project")(row, x, phases) == expected
    assert events == ["selector inputs", "QA norm", "QB", "Q heads", "Q RoPE", "KV norm", "KV RoPE"]


@pytest.mark.parametrize("target", [False, True])
def test_project_default_off_keeps_native_call_order(monkeypatch, target):
    monkeypatch.delenv("QWEN38_DS41_ATTN_RMS_OFFSET", raising=False)
    install(monkeypatch, "ttnn")
    fresh_selector(monkeypatch, "attention_norm_inputs")
    events, row, x, phases, _, expected = project_setup(monkeypatch, target=target)
    assert method("project")(row, x, phases) == expected
    assert events == ["inputs", "QA norm", "QB", "Q heads", "Q RoPE", "KV norm", "KV RoPE"]


def output_setup(monkeypatch):
    events = []
    pieces, weights, parts = [[object(), object()] for _ in range(3)]
    joined, result, wob, program, woa_program = [object() for _ in range(5)]

    def linear(value, weight, *, program):
        for i in range(2):
            if value is pieces[i]:
                assert weight is weights[i] and program is woa_program
                events.append("woA" + str(i))
                return parts[i]
        assert value is joined and weight is wob and program is base.wob_program
        events.append("woB")
        return result

    def concat(values, *, dim):
        assert values == parts and dim == -1
        events.append("concat")
        return joined

    base = SimpleNamespace(woa_parts=weights, woa_program=woa_program, wob=wob,
        wob_program=program, _linear=linear)
    row = SimpleNamespace(base=base, rows=9)
    install(monkeypatch, "ttnn", concat=concat)
    return events, row, pieces, parts, result


def test_output_routes_both_projection_parts_through_selector(monkeypatch):
    events, row, pieces, parts, expected = output_setup(monkeypatch)

    def project(base, values, *, rows):
        assert base is row.base and values == parts and rows == 9
        events.append("selector output")
        return expected

    install(monkeypatch, PACKAGE + ".attention_output_parts", project_output_parts=project)
    assert method("output")(row, pieces) is expected
    assert events == ["woA0", "woA1", "selector output"]


def test_output_default_off_retains_concat_and_native_linear(monkeypatch):
    monkeypatch.delenv("QWEN38_DS41_WOB_PARTS", raising=False)
    events, row, pieces, _, expected = output_setup(monkeypatch)
    fresh_selector(monkeypatch, "attention_output_parts")
    assert method("output")(row, pieces) is expected
    assert events == ["woA0", "woA1", "concat", "woB"]
