"""Pack during replay, then write and wait for the replay queue before publication."""

from threading import Lock

from models.demos.blackhole.deepseek_v41.tests.test_moe_streaming import mock_publication_runtime
from models.demos.blackhole.deepseek_v41.tests.test_rolling_publication import landed, rolling_backend
from models.demos.blackhole.deepseek_v41.tests.test_zero_stall_pager import picks, true
from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager


def _ordered(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_PAGER_GAP", "1")
    monkeypatch.setenv("QWEN38_DS41_PAGER_ORDER", "1")
    ops = []

    def record_event(mesh, cq):
        ops.append(("record", cq))
        return ("event", cq, len(ops))

    def wait_for_event(cq, event):
        ops.append(("wait", cq, event))

    def sync(mesh, *, cq_id):
        ops.append(("sync", cq_id))

    monkeypatch.setattr(ttnn, "record_event", record_event)
    monkeypatch.setattr(ttnn, "wait_for_event", wait_for_event)
    monkeypatch.setattr(ttnn, "synchronize_device", sync)
    backend = rolling_backend()
    stages = []
    original = backend.stage_inactive

    def stage_inactive(assignments, *, cq_id, submit=True, host_sync=True):
        stages.append(submit)
        return original(assignments, cq_id=cq_id, submit=submit, host_sync=host_sync)

    backend.stage_inactive = stage_inactive
    original_enqueue = backend.enqueue_inactive_publication

    def enqueue(state, *, cq_id=0):
        ops.append(("map", cq_id))
        return original_enqueue(state, cq_id=cq_id)

    backend.enqueue_inactive_publication = enqueue
    pager = ZeroStallPager([backend], [lambda expert: {"expert": expert}], publication_mode="rolling")
    return pager, backend, ops, stages


def test_ordered_gap_writes_after_the_wait_and_publishes_after_the_replay_queue(monkeypatch):
    pager, backend, ops, stages = _ordered(monkeypatch)
    try:
        assert pager.order_gap
        pager.hold_writes(True)
        pager.begin_token()
        lease = pager.reserve_segment([0], body_layers=[0])
        pager.complete_segment(lease)
        pager.end_token(true(), picks())
        pager.begin_token()
        pager.open_ordered_prepare()
        with pager._condition:
            assert pager._condition.wait_for(lambda: pager._ordered_layers or pager.poisoned, timeout=2)
        assert stages == [False]
        assert ops == []
        assert backend._zero_staged == {}
        landing = backend._zero_inactive_slots[0]
        assert backend.slot_ids[0][landing] is None
        pager.flush_ordered_writes()
        assert stages == [False, True]
        assert ("sync", 1) not in ops
        assert ops[0] == ("record", 1)
        assert backend.slot_ids[0][landing] is None
        pager.fence_ordered([0])
        assert ops[1][0] == "wait" and ops[1][1] == 0
        again = len(ops)
        pager.fence_ordered([0])
        assert len(ops) == again
        with pager._condition:
            pager._eligible.add(0)
            pager._writes_held = True
            pager._ordered_prepare = False
            pager._condition.notify_all()
        assert backend.enqueued.wait(2)
        with pager._condition:
            assert pager._condition.wait_for(lambda: not pager._publishing and 0 not in pager._ready, timeout=2)
        kinds = [op[0] for op in ops]
        assert kinds == ["record", "wait", "map", "record", "wait", "sync"]
        assert backend.slot_ids[0][landing] == 32
        assert pager._writes_held is True
        pager.abandon_token()
    finally:
        if pager._running:
            pager.abandon_token()
        pager.close()


def test_ordered_prepare_does_not_publish_a_ready_layer(monkeypatch):
    pager, backend, ops, _stages = _ordered(monkeypatch)
    try:
        pager.hold_writes(True)
        pager.begin_token()
        landed(pager, 0)
        pager.open_ordered_prepare()
        with pager._condition:
            pager._eligible.add(0)
            pager._condition.notify_all()
        assert not backend.enqueued.wait(0.1)
        assert ops == []
        pager.flush_ordered_writes()
        assert backend.enqueued.wait(2)
        with pager._condition:
            assert pager._condition.wait_for(lambda: not pager._publishing, timeout=2)
        assert [op[0] for op in ops] == ["map", "record", "wait", "sync"]
        pager.abandon_token()
    finally:
        backend.allow_publish.set()
        if pager._running:
            pager.abandon_token()
        pager.close()


def test_force_resident_still_syncs_when_ordered(monkeypatch):
    pager, backend, ops, stages = _ordered(monkeypatch)
    try:
        pager._writes_held = True
        loaded, missing = pager.force_resident([(0, 32)], seconds=3)
        assert (loaded, missing) == (1, [])
        assert stages == [True]
        assert pager._writes_held is True
        assert ("sync", 1) in ops
        assert 32 in backend.slot_ids[0]
    finally:
        pager.close()


def test_submit_false_does_not_write_and_the_later_submit_skips_the_host_sync(monkeypatch):
    mock_publication_runtime(monkeypatch, streaming=True)
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend._lock = Lock()
    backend._zero_token_running = False
    packed = ([(0, 3, 32, {})], [], [], [], [], [])
    seen = []
    backend._pack_inactive = lambda assignments, cq_id: packed
    backend._write_inactive_locked = lambda payload, *, cq_id, host_sync: seen.append((payload, cq_id, host_sync))
    DS41StreamingMoE.stage_inactive(backend, [("row",)], cq_id=1, submit=False)
    assert seen == []
    assert backend._zero_ordered_pending is packed
    assert backend._zero_ordered_owners == {0}
    DS41StreamingMoE.stage_inactive(backend, [("row",)], cq_id=1)
    assert seen == [(packed, 1, True)]
    backend._zero_ordered_pending = packed
    DS41StreamingMoE.submit_ordered_inactive(backend, cq_id=1)
    assert seen[-1] == (packed, 1, False)
    assert backend._zero_ordered_pending is None
