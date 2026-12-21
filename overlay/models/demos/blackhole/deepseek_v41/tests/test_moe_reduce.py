"""Device-free admission checks for gather reduction."""

import sys
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt.moe_reduce import gather_reduce


def test_gather_reduce_rejects_wrong_owner_axis_shape_before_submission(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())

    with pytest.raises(ValueError, match="shape"):
        gather_reduce(SimpleNamespace(shape=(4, 1, 32, 5120)))


def test_gather_reduce_rejects_non_four_owner_mesh_before_submission(monkeypatch):
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())

    mesh = SimpleNamespace(get_num_devices=lambda: 2)
    partial = SimpleNamespace(shape=(1, 1, 1, 5120), device=lambda: mesh)
    with pytest.raises(ValueError, match="four"):
        gather_reduce(partial)
