"""Per-request fidelity on the completion and the pass log.

Stats off: the completion dict has no fidelity field, and a pass log has no fid key.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.session import Completion, DS41Session
from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine
from models.demos.blackhole.deepseek_v41.tt import fidelity
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, FidelityCounters

_FID = "QWEN38_DS41_FID_"
_QKPV = "QWEN38_DS41_QKPV_NATIVE_N4"


def _clear_fid(monkeypatch):
    for key in list(os.environ):
        if key.startswith(_FID) or key == _QKPV:
            monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def isolated_counters(monkeypatch):
    _clear_fid(monkeypatch)
    before = COUNTERS.as_dict()
    logged = fidelity._ERROR_LOGGED
    yield
    for name, value in before.items():
        setattr(COUNTERS, name, value)
    fidelity._ERROR_LOGGED = logged


class _SnapEngine(StubEngine):
    def __init__(self, snaps):
        super().__init__((11,))
        self._snaps = list(snaps)
        self.calls = 0

    def fidelity_snapshot(self):
        self.calls += 1
        return self._snaps.pop(0)


def _completion_kwargs():
    return dict(
        token_ids=[],
        finish_reason="length",
        prompt_tokens=1,
        prefix_reused=0,
        reset=True,
        prefill_tokens=1,
        prefill_seconds=0.0,
        ttft_seconds=0.0,
        decode_seconds=0.0,
        tokens_per_second=None,
        position=1,
    )


def test_as_dict_drops_only_a_missing_fidelity():
    bare = Completion(**_completion_kwargs())
    body = bare.as_dict()
    assert "fidelity" not in body
    assert "prefix_restored" in body and "mtp" in body
    assert "token_ids" not in body
    marked = Completion(**_completion_kwargs(), fidelity={"passes": 1})
    assert marked.as_dict()["fidelity"] == {"passes": 1}


def test_completion_carries_the_request_delta():
    before = FidelityCounters().as_dict()
    after = FidelityCounters().as_dict()
    after.update(
        early_mass=2.0,
        slice_mass=0.5,
        slice_picks=2,
        committed_rows=4,
        passes=1,
        loads_completed=4,
    )
    engine = _SnapEngine([before, after])
    session = DS41Session(SimpleNamespace(think_end_id=99), engine)
    result = session.complete([1], 1)
    assert engine.calls == 2
    assert result.token_ids == [11]
    assert result.fidelity["slice_mass_frac"] == pytest.approx(0.25)
    assert result.fidelity["slice_picks_per_token"] == pytest.approx(0.5)
    assert result.fidelity["loads_per_token"] == pytest.approx(1.0)
    assert result.fidelity["slice_mass"] == pytest.approx(0.5)
    assert result.fidelity["committed_rows"] == 4
    assert result.as_dict()["fidelity"] == result.fidelity
    assert result.as_dict()["prefix_restored"] is False
    assert "mtp" in result.as_dict()


def test_completion_omits_fidelity_without_a_snapshot():
    session = DS41Session(SimpleNamespace(think_end_id=99), StubEngine((11,)))
    result = session.complete([1], 1)
    assert result.fidelity is None
    body = result.as_dict()
    assert "fidelity" not in body
    assert body["prefix_restored"] is False
    assert "mtp" in body


def test_snapshot_failure_does_not_fail_the_completion():
    class Boom(StubEngine):
        def __init__(self):
            super().__init__((11,))

        def fidelity_snapshot(self):
            raise RuntimeError("snap broke")

    session = DS41Session(SimpleNamespace(think_end_id=99), Boom())
    result = session.complete([1], 1)
    assert result.token_ids == [11]
    assert result.fidelity is None
    assert "fidelity" not in result.as_dict()
    assert session.poisoned is False


class _Taps:
    def __getitem__(self, index):
        return self


def _logits(predictions, count):
    logits = torch.zeros(count, 100)
    logits[torch.arange(count), torch.tensor(predictions[:count])] = 1.0
    return logits


def _engine(predictions):
    base = SimpleNamespace(
        capacity=64,
        vocab_size=100,
        position=10,
        pending=20,
        prediction=20,
        logical_position=11,
        drive=SimpleNamespace(next_position=10),
        poisoned=False,
        trace=None,
    )
    base._room = lambda count: None
    drafter = SimpleNamespace(
        draft=lambda *args, count, head: [21, 22, 23, 24, 25][:count],
        commit=lambda *args: None,
        device=None,
    )

    def verify(tokens, position):
        return SimpleNamespace(logits=_logits(predictions, len(tokens)), predictions=None)

    def commit(count):
        base.drive.next_position = base.position + count

    verifier = SimpleNamespace(
        prepare=lambda position: (None, 0.0),
        head=None,
        verify=verify,
        commit=commit,
        taps=lambda count: _Taps(),
    )
    owner = DSparkDeviceEngine(base, drafter, verifier)
    owner._seeded, owner._latest_taps = True, _Taps()
    return owner


def test_engine_snapshot_is_none_until_stats():
    def boom():
        raise AssertionError("pager stats while off")

    owner = _engine([21])
    owner.verifier.plan = SimpleNamespace(pager=SimpleNamespace(stats=boom))
    assert owner.fidelity_snapshot() is None


def test_engine_snapshot_merges_pager_totals(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    published = COUNTERS.published_total
    COUNTERS.add(loads_completed=1, published_total=7)
    owner = _engine([21])
    owner.verifier.plan = SimpleNamespace(
        pager=SimpleNamespace(
            stats=lambda: {
                "loads_completed": 4,
                "background_enqueued_total": 2,
                "substitutions_total": 99,
            }
        )
    )
    snap = owner.fidelity_snapshot()
    assert snap["loads_completed"] == 4
    assert snap["background_enqueued_total"] == 2
    assert snap["published_total"] == published + 7
    assert "substitutions_total" not in snap
    assert snap["passes"] == COUNTERS.passes


def test_decode_pass_counts_only_when_stats_are_on(monkeypatch):
    owner = _engine([21])
    before = COUNTERS.passes
    assert owner.decode_batch(1) == [21]
    assert owner._stats["verifier_passes"] == 1
    assert COUNTERS.passes == before
    assert not hasattr(owner, "_fid_last")

    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    owner.decode_batch(1)
    assert COUNTERS.passes == before + 1
    assert owner._stats["verifier_passes"] == 2
    assert not hasattr(owner, "_fid_last")


def test_pass_log_records_this_pass_and_a_zero_baseline(monkeypatch):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    owner = _engine([21])
    owner.log_path = "pass.log"
    owner.passes = [{}]
    before = COUNTERS.as_dict()
    COUNTERS.add(
        slice_picks=3,
        slice_mass=0.2,
        wait_ms=0.5,
        exact_replays=2,
        exact_flips=1,
        exact_rows=5,
        exact_ms=1.25,
    )
    owner._log_pass(10, [], 0, 1.0, 1.0, 1.0, 1.0, {}, [], 1)
    fid = owner.passes[-1]["fid"]
    assert fid["slice_picks"] == before["slice_picks"] + 3
    assert fid["slice_mass"] == pytest.approx(before["slice_mass"] + 0.2)
    assert fid["wait_ms"] == pytest.approx(before["wait_ms"] + 0.5)
    assert fid["exact"] == {
        "replays": before["exact_replays"] + 2,
        "flips": before["exact_flips"] + 1,
        "rows": before["exact_rows"] + 5,
        "ms": pytest.approx(before["exact_ms"] + 1.25),
    }
    assert "flags" not in fid

    owner._fid_last = COUNTERS.as_dict()
    owner.passes = [{}, {}]
    COUNTERS.add(
        slice_picks=2,
        slice_mass=0.4,
        wait_ms=1.5,
        exact_replays=1,
        exact_flips=3,
        exact_rows=4,
        exact_ms=0.25,
    )
    owner._log_pass(11, [], 0, 1.0, 1.0, 1.0, 1.0, {}, [], 1)
    fid = owner.passes[-1]["fid"]
    assert fid["slice_picks"] == 2
    assert fid["slice_mass"] == pytest.approx(0.4)
    assert fid["wait_ms"] == pytest.approx(1.5)
    assert fid["exact"]["replays"] == 1
    assert fid["exact"]["flips"] == 3
    assert fid["exact"]["rows"] == 4
    assert fid["exact"]["ms"] == pytest.approx(0.25)
    assert len(owner.passes) == 3


def test_pass_log_omits_fid_when_stats_are_off():
    owner = _engine([21])
    owner.log_path = "pass.log"
    owner.passes = [{}]
    owner._log_pass(10, [], 0, 1.0, 1.0, 1.0, 1.0, {}, [], 1)
    assert "fid" not in owner.passes[-1]


def test_pass_log_swallows_a_pager_stats_failure(monkeypatch, capsys):
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    fidelity._ERROR_LOGGED = False

    def boom():
        raise RuntimeError("pager stats")

    owner = _engine([21])
    owner.verifier.plan = SimpleNamespace(pager=SimpleNamespace(stats=boom))
    owner.log_path = "pass.log"
    owner.passes = [{}]
    before = COUNTERS.counter_errors
    owner._log_pass(10, [], 0, 1.0, 1.0, 1.0, 1.0, {}, [], 1)
    assert "fid" not in owner.passes[-1]
    assert COUNTERS.counter_errors == before + 1
    assert '{"event": "fid_error", "where": "pass"}' in capsys.readouterr().out
