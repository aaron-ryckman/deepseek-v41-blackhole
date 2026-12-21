"""CPU row workers drain before source ownership and mesh lifetimes end."""

from types import SimpleNamespace as NS

import pytest

from models.demos.blackhole.deepseek_v41.server.device_engine import close_source_loaders


def test_server_drains_row_workers_before_releasing_source_loaders():
    events = []
    loader = NS(close=lambda: events.append("source"))
    drive = NS(
        close_engram_prefetch=lambda: events.append("rows"), model=NS(blocks=[NS(ffn=NS(pager=NS(loader=loader)))])
    )
    close_source_loaders(drive)
    assert events == ["rows", "source"]


def test_server_does_not_release_sources_if_row_drain_fails():
    events = []

    def fail():
        raise RuntimeError("row drain failure")

    loader = NS(close=lambda: events.append("source"))
    drive = NS(close_engram_prefetch=fail, model=NS(blocks=[NS(ffn=NS(pager=NS(loader=loader)))]))
    with pytest.raises(RuntimeError, match="row drain failure"):
        close_source_loaders(drive)
    assert events == []


def test_device_owner_keeps_mesh_if_row_worker_drain_fails():
    from models.demos.blackhole.deepseek_v41.server.device_engine import DeviceEngine

    events = []

    def fail():
        raise RuntimeError("row drain failure")

    owner = DeviceEngine.__new__(DeviceEngine)
    owner.closed = False
    owner.trace = owner._prefill_phase = None
    owner.drive = NS(close_engram_prefetch=fail)
    owner._close = lambda: events.append("mesh")
    with pytest.raises(RuntimeError, match="row drain failure"):
        owner.close()
    assert events == []
