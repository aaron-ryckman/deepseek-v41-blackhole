"""Write the unpublished landing slot during replay and fence the map event on the next pass."""

from models.demos.blackhole.deepseek_v41.tests.test_moe_streaming import mock_publication_runtime
from models.demos.blackhole.deepseek_v41.tests.test_rolling_publication import landed, rolling_backend
from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager


def _spare(monkeypatch, *, layers=1, order=False):
    ttnn = mock_publication_runtime(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_PAGER_GAP", "1")
    monkeypatch.setenv("QWEN38_DS41_PAGER_SPARE", "1")
    if order:
        monkeypatch.setenv("QWEN38_DS41_PAGER_ORDER", "1")
    else:
        monkeypatch.delenv("QWEN38_DS41_PAGER_ORDER", raising=False)
    ops = []

    def record_event(mesh, cq):
        event = ("event", len(ops), cq)
        ops.append(("record", event))
        return event

    def wait_for_event(cq, event):
        ops.append(("wait", cq, event))

    def sync(mesh, *, cq_id):
        ops.append(("sync", cq_id))

    monkeypatch.setattr(ttnn, "record_event", record_event)
    monkeypatch.setattr(ttnn, "wait_for_event", wait_for_event)
    monkeypatch.setattr(ttnn, "synchronize_device", sync)
    backends = [rolling_backend() for _ in range(layers)]
    stages = []

    def wrap(backend):
        original = backend.stage_inactive

        def stage_inactive(assignments, *, cq_id, submit=True, host_sync=True):
            stages.append((submit, host_sync))
            return original(assignments, cq_id=cq_id, submit=submit, host_sync=host_sync)

        backend.stage_inactive = stage_inactive

    for backend in backends:
        wrap(backend)
    pager = ZeroStallPager(
        backends,
        [lambda expert: {"expert": expert} for _ in backends],
        publication_mode="rolling",
    )
    return pager, backends, ops, stages


def _close(pager):
    if pager._running:
        if pager._segment is not None:
            pager.complete_segment(pager._segment[0])
        pager.abandon_token()
    pager.close()


def test_spare_writes_the_landing_slot_during_the_gap(monkeypatch):
    pager, backends, ops, stages = _spare(monkeypatch)
    backend = backends[0]
    try:
        assert pager.spare_gap and not pager.order_gap
        pager.hold_writes(True)
        pager.begin_token()
        lease = pager.reserve_segment([0], body_layers=[0])
        with pager._condition:
            pager._queue.append((0, [(0, 32)]))
            pager._outstanding.add(0)
            pager._condition.notify_all()
        assert not backend.write_started.wait(0.05)
        assert stages == []
        pager.hold_writes(False)
        assert backend.write_started.wait(2)
        with pager._condition:
            assert pager._condition.wait_for(lambda: not pager._writing or pager.poisoned, timeout=2)
        assert stages == [(True, True)]
        assert not pager._ordered_prepare
        assert pager._ordered_layers == []
        landing = backend._zero_inactive_slots[0]
        assert backend.slot_ids[0][landing] is None
        assert ops == []
        pager.complete_segment(lease)
        pager.abandon_token()
    finally:
        backend.allow_publish.set()
        _close(pager)


def test_spare_publishes_while_held_and_fences_the_map_once(monkeypatch):
    pager, backends, ops, _stages = _spare(monkeypatch)
    backend = backends[0]
    try:
        pager.hold_writes(True)
        pager.begin_token()
        lease = pager.reserve_segment([0], body_layers=[0])
        landed(pager, 0)
        assert not backend.enqueued.wait(0.05)
        pager.complete_segment(lease)
        assert backend.enqueued.wait(2)
        with pager._condition:
            assert pager._condition.wait_for(lambda: not pager._publishing and 0 not in pager._ready, timeout=2)
        records = [op for op in ops if op[0] == "record"]
        assert len(records) == 1 and records[0][1][2] == 1
        assert not any(op[0] == "wait" for op in ops)
        assert 32 in backend.slot_ids[0]
        pager.fence_spare()
        assert ops[-1] == ("wait", 0, records[0][1])
        again = len(ops)
        pager.fence_spare()
        assert len(ops) == again
        assert pager._spare_event is None
        pager.abandon_token()
    finally:
        backend.allow_publish.set()
        _close(pager)


def test_spare_fence_does_nothing_without_a_pending_event(monkeypatch):
    pager, backends, ops, _stages = _spare(monkeypatch)
    try:
        pager.fence_spare()
        assert ops == []
    finally:
        backends[0].allow_publish.set()
        _close(pager)


def test_order_wins_when_spare_is_also_set(monkeypatch):
    pager, backends, ops, _stages = _spare(monkeypatch, order=True)
    backend = backends[0]
    try:
        assert pager.order_gap and not pager.spare_gap
        pager.hold_writes(True)
        pager.begin_token()
        lease = pager.reserve_segment([0], body_layers=[0])
        pager.complete_segment(lease)
        landed(pager, 0)
        assert backend.enqueued.wait(2)
        with pager._condition:
            assert pager._condition.wait_for(lambda: not pager._publishing and 0 not in pager._ready, timeout=2)
        # Order's own replay-queue wait. Spare must not add a second map event.
        assert [op[0] for op in ops] == ["record", "wait", "sync"]
        assert pager._spare_event is None
        pager.fence_spare()
        assert [op[0] for op in ops] == ["record", "wait", "sync"]
        pager.abandon_token()
    finally:
        backend.allow_publish.set()
        _close(pager)


def test_spare_fence_waits_only_for_the_latest_map_event(monkeypatch):
    pager, backends, ops, _stages = _spare(monkeypatch, layers=2)
    try:
        pager.hold_writes(True)
        pager.begin_token()
        lease = pager.reserve_segment([0, 1], body_layers=[0, 1])
        pager.complete_segment(lease)
        landed(pager, 0)
        landed(pager, 1)
        with pager._condition:
            assert pager._condition.wait_for(
                lambda: not pager._publishing and not pager._ready and pager._layer_versions == [1, 1],
                timeout=2,
            )
        records = [op for op in ops if op[0] == "record"]
        assert len(records) == 2
        assert not any(op[0] == "wait" for op in ops)
        pager.fence_spare()
        waits = [op for op in ops if op[0] == "wait"]
        assert waits == [("wait", 0, records[-1][1])]
        pager.abandon_token()
    finally:
        for backend in backends:
            backend.allow_publish.set()
        _close(pager)
