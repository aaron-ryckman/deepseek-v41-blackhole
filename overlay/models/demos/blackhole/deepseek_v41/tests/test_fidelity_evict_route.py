"""Route eviction is opt-in and reads its model at pager construction."""

import numpy as np
import pytest

from models.demos.blackhole.deepseek_v41.tests.test_fidelity_pager import _clear_fid, _drive
from models.demos.blackhole.deepseek_v41.tests.test_zero_stall_pager import make
from models.demos.blackhole.deepseek_v41.tt.evict_route import N_EXPERT, N_LAYER


def test_model_path_is_constructor_only(tmp_path, monkeypatch):
    _clear_fid(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT_MODEL", str(tmp_path / "missing.npz"))
    backend, pager = make()
    try:
        assert pager._route is None
    finally:
        pager.close()

    dist = np.zeros((N_LAYER, 10), dtype=np.float32)
    dist[:, 0] = 1.25
    path = tmp_path / "other.npz"
    np.savez(
        path,
        dist=dist,
        norm=np.zeros((N_LAYER, N_EXPERT, N_EXPERT), dtype=np.float32),
        has=np.zeros((N_LAYER, N_EXPERT), dtype=bool),
        freq=np.zeros((N_LAYER, N_EXPERT), dtype=np.float32),
    )
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT", "route")
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT_MODEL", str(path))
    backend, pager = make()
    try:
        assert pager._route is not None
        assert pager._route.dist[0, 0] == pytest.approx(1.25)
    finally:
        pager.close()
    monkeypatch.setenv("QWEN38_DS41_FID_EVICT_MODEL", str(tmp_path / "missing.npz"))
    with pytest.raises(ValueError, match="missing"):
        make()


def test_default_pager_uses_heat_and_preserves_queue_order(monkeypatch):
    _clear_fid(monkeypatch)
    first = _drive(prompt=False, weights=None)
    second = _drive(prompt=False, weights=None)
    assert first == second
    held, drained = first
    assert held["queue"] == [(0, [(0, 32), (1, 128), (2, 224), (3, 320)])]
    assert held["outstanding"] == {0}
    assert held["heats"][0][32][0] == 3.0
    assert held["heats"][0][33][0] == 1.0
    assert held["result"]["background_enqueued"] == 4
    assert drained["queue"] == []
    assert drained["stats"]["loads_completed"] == 4
    assert drained["heats"] == held["heats"]
    backend, pager = make()
    try:
        assert pager._route is None
        with pager._condition:
            expert = next(item for item in pager._maps[0][0] if item is not None)
            assert pager._value(0, expert) == pager._heat(0, expert)
    finally:
        pager.close()
