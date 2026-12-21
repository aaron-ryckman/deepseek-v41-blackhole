"""Host-only startup-policy contract; no native imports or device calls."""
import ast
from pathlib import Path

import pytest

from models.demos.blackhole.deepseek_v41.tt.host_dispatch import NATIVE_SWITCH, SWITCH, configure


def test_absent_flag_is_identity_and_preserves_external_policy():
    for env in ({}, {NATIVE_SWITCH: "1"}, {NATIVE_SWITCH: "0"}):
        before = dict(env)
        assert configure(env, {"ttnn": object()}) is None
        assert env == before


@pytest.mark.parametrize("value", ["0", "1"])
def test_explicit_choice_sets_native_policy_and_reports_global_scope(value):
    env = {SWITCH: value}
    result = configure(env, {})
    assert env[NATIVE_SWITCH] == value
    assert result == dict(enabled=value == "1", native_switch=NATIVE_SWITCH, native_value=value,
                          scope="all_native_mesh_submissions", arithmetic_changes=False)


@pytest.mark.parametrize("value", ["", "true", "2", "01"])
def test_invalid_choice_rejected_without_mutation(value):
    env = {SWITCH: value}
    with pytest.raises(ValueError):
        configure(env, {})
    assert env == {SWITCH: value}


@pytest.mark.parametrize("module", ["ttnn", "ttnn._ttnn", "_ttnn"])
def test_changed_native_policy_after_import_rejected(module):
    env = {SWITCH: "1", NATIVE_SWITCH: "0"}
    with pytest.raises(RuntimeError):
        configure(env, {module: object()})
    assert env[NATIVE_SWITCH] == "0"


@pytest.mark.parametrize("value", ["0", "1"])
def test_already_applied_policy_is_idempotent_after_import(value):
    env = {SWITCH: value}
    first = configure(env, {})
    assert configure(env, {"ttnn": object()}) == first


def test_server_applies_policy_before_shared_http_import():
    source = Path(__file__).resolve().parents[1] / "server/main.py"
    module = ast.parse(source.read_text())
    calls = [n for n in module.body if isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
             and isinstance(n.value.func, ast.Name) and n.value.func.id == "configure_host_dispatch"]
    assert len(calls) == 1
    shared = next(n for n in module.body if isinstance(n, ast.ImportFrom)
                  and n.module == "models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_http")
    assert calls[0].lineno < shared.lineno
