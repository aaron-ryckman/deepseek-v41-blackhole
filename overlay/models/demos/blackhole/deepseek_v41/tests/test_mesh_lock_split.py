# SPDX-License-Identifier: Apache-2.0
"""Host-only checks for the mesh-lock split. Off leaves the native call positional."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt import mesh_lock
from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    COUNTERS,
    active_flags,
    note_submission_pass,
    stats_enabled,
)
from models.demos.blackhole.deepseek_v41.tt.mesh_lock import (
    RUNTIME,
    SWITCH,
    write_device_regions,
)

PACKAGE = Path(__file__).resolve().parents[1] / "tt"
STATS = "QWEN38_DS41_FID_STATS"
SUBMISSION_NAMES = ("submission_mesh_lock_split", "submission_mesh_lock_split_wait")
# Production modules that issue region writes.
PRODUCTION = (
    "card_slices.py",
    "cpu_miss.py",
    "device_compressed.py",
    "dspark_device.py",
    "moe_streaming.py",
    "row_compressed.py",
)


@pytest.fixture(autouse=True)
def _reset_log():
    mesh_lock._logged = False
    yield
    mesh_lock._logged = False


def _ttnn(native):
    return SimpleNamespace(_ttnn=SimpleNamespace(tensor=SimpleNamespace(experimental_write_device_regions=native)))


def test_off_calls_native_with_the_original_arguments(monkeypatch, capsys):
    monkeypatch.delenv(SWITCH, raising=False)
    seen = []

    def native(*args):
        seen.append(args)
        return "done"

    result = write_device_regions(_ttnn(native), ["t"], ["p"], ["c"], ["o"], 1)
    assert result == "done"
    assert seen == [(["t"], ["p"], ["c"], ["o"], 1)]
    assert capsys.readouterr().out == ""
    monkeypatch.setenv(SWITCH, "0")
    write_device_regions(_ttnn(native), ["t"], ["p"], ["c"], ["o"], 0)
    assert len(seen[-1]) == 5
    assert capsys.readouterr().out == ""


def test_on_passes_the_released_wait_and_logs_once(monkeypatch, capsys):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.delenv(STATS, raising=False)
    seen = []

    def native(*args):
        seen.append(args)

    before = COUNTERS.submission_mesh_lock_split_wait
    write_device_regions(_ttnn(native), ["t"], ["p"], ["c"], ["o"], 1)
    write_device_regions(_ttnn(native), ["t"], ["p"], ["c"], ["o"], 1)
    assert seen == [(["t"], ["p"], ["c"], ["o"], 1, True), (["t"], ["p"], ["c"], ["o"], 1, True)]
    assert capsys.readouterr().out.count('{"event": "mesh_lock_split"}') == 1
    assert COUNTERS.submission_mesh_lock_split_wait == before
    monkeypatch.setenv(STATS, "1")
    write_device_regions(_ttnn(native), ["t"], ["p"], ["c"], ["o"], 1)
    assert COUNTERS.submission_mesh_lock_split_wait == before + 1
    assert capsys.readouterr().out == ""


def test_missing_argument_fails_closed(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    before = COUNTERS.submission_mesh_lock_split_wait

    def native(*args):
        if len(args) != 5:
            raise TypeError("unexpected argument")

    with pytest.raises(RuntimeError, match=RUNTIME) as raised:
        write_device_regions(_ttnn(native), ["t"], ["p"], ["c"], ["o"], 1)
    assert SWITCH in str(raised.value)
    assert COUNTERS.submission_mesh_lock_split_wait == before


def test_pass_counter_stays_hidden_until_the_switch_is_on(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.setenv(STATS, "1")
    before = {name: getattr(COUNTERS, name) for name in SUBMISSION_NAMES}
    assert stats_enabled()
    assert not any(name.startswith("submission_") for name in COUNTERS.as_dict())
    assert SWITCH not in active_flags()
    note_submission_pass()
    assert {name: getattr(COUNTERS, name) for name in SUBMISSION_NAMES} == before
    monkeypatch.setenv(SWITCH, "0")
    note_submission_pass()
    assert not any(name.startswith("submission_") for name in COUNTERS.as_dict())
    monkeypatch.setenv(SWITCH, "1")
    note_submission_pass()
    shown = [name for name in COUNTERS.as_dict() if name.startswith("submission_")]
    assert shown == list(SUBMISSION_NAMES)
    assert COUNTERS.submission_mesh_lock_split == before["submission_mesh_lock_split"] + 1
    assert COUNTERS.submission_mesh_lock_split_wait == before["submission_mesh_lock_split_wait"]
    assert active_flags()[SWITCH] == "1"
    monkeypatch.delenv(STATS, raising=False)
    note_submission_pass()
    assert COUNTERS.submission_mesh_lock_split == before["submission_mesh_lock_split"] + 1


def test_production_region_writes_use_the_helper():
    for name in PRODUCTION:
        text = (PACKAGE / name).read_text()
        assert "experimental_write_device_regions(" not in text
        assert "write_device_regions(" in text
    helper = (PACKAGE / "mesh_lock.py").read_text()
    assert "experimental_write_device_regions(" not in helper
