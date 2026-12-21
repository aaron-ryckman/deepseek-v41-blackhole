"""Rolling publication obeys actual segment ownership and completed generations."""

from threading import Event
from types import SimpleNamespace as NS

import pytest

from models.demos.blackhole.deepseek_v41.tests.test_moe_streaming import mock_publication_runtime
from models.demos.blackhole.deepseek_v41.tests.test_zero_stall_pager import Backend, picks
from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager


def rolling_backend():
    backend = Backend()
    backend.mesh = object()
    backend.enqueued = Event()
    backend.allow_publish = Event()
    backend.allow_publish.set()

    def prepare(rows, *, rolling=False):
        assert rolling and backend._zero_rolling_publication
        assert not backend._zero_segment_active
        return dict(owners=[object()], replacements=rows)

    def enqueue(state, *, cq_id=0):
        assert cq_id == 1 and not backend._zero_segment_active
        backend.enqueued.set()
        assert backend.allow_publish.wait(5)

    def finish(state):
        running = backend._zero_token_running
        backend._zero_token_running = False
        try:
            backend.commit_inactive(state["replacements"])
        finally:
            backend._zero_token_running = running

    backend.prepare_inactive_publication = prepare
    backend.enqueue_inactive_publication = enqueue
    backend.finish_inactive_publication = finish
    return backend


def landed(pager, layer, expert=32):
    with pager._condition:
        backend = pager.backends[layer]
        slot = backend._zero_inactive_slots[0]
        backend._zero_staged[0] = (slot, expert)
        pager._ready[layer] = [(0, slot, expert)]
        pager._outstanding.add(layer)
        pager._condition.notify_all()


def test_finished_body_can_publish_while_next_prefix_layer_is_reserved(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh, *, cq_id: None)
    backends = [rolling_backend(), rolling_backend()]
    pager = ZeroStallPager(backends, [lambda e: {"expert": e}] * 2, publication_mode="rolling")
    try:
        pager.begin_token()
        lease = pager.reserve_segment([0, 1], body_layers=[0])
        landed(pager, 0)
        assert not backends[0].enqueued.wait(0.03)
        assert all(b._zero_segment_active for b in backends)
        pager.complete_segment(lease)
        assert backends[0].enqueued.wait(2)
        # Prefix-only layer1 is not eligible, even after its touched segment completes.
        landed(pager, 1)
        lease = pager.reserve_segment([1], body_layers=[1])
        assert not backends[1].enqueued.wait(0.03)
        pager.complete_segment(lease)
        assert backends[1].enqueued.wait(2)
        pager.end_token([picks()[0]] * 2, [picks()[0]] * 2)
    finally:
        pager.close()


def test_layer_reserve_waits_for_atomic_publication_but_not_other_layers(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch)
    from threading import Thread

    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh, *, cq_id: None)
    backends = [rolling_backend(), rolling_backend()]
    pager = ZeroStallPager(backends, [lambda e: {"expert": e}] * 2, publication_mode="rolling")
    done = Event()
    thread = None
    try:
        backends[0].allow_publish.clear()
        landed(pager, 0)
        assert backends[0].enqueued.wait(2)
        assert pager._layer_versions[0] == 0 and backends[0].slot_ids[0][0] is None
        pager.begin_token()  # Closes new eligibility without globally draining CQ1.
        other = pager.reserve_segment([1], body_layers=[1])
        pager.complete_segment(other)

        def reserve():
            lease = pager.reserve_segment([0], body_layers=[0])
            done.set()
            pager.complete_segment(lease)

        thread = Thread(target=reserve)
        thread.start()
        assert not done.wait(0.03)
        backends[0].allow_publish.set()
        assert done.wait(2)
        thread.join()
        assert pager._layer_versions[0] == 1
        assert pager._token_versions[0] == 1
        selected = [list(range(2, 8)), picks()[0]]
        pager.end_token(selected, selected)
    finally:
        backends[0].allow_publish.set()
        if thread:
            thread.join(3)
        pager.close()


def test_selected_validation_uses_body_version_even_after_finished_layer_eviction(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh, *, cq_id: None)
    backend = rolling_backend()
    pager = ZeroStallPager([backend], [lambda e: {"expert": e}], publication_mode="rolling")
    try:
        pager.begin_token()
        lease = pager.reserve_segment([0], body_layers=[0])
        # Evict expert 1 after the completed body used its previous mapping.
        pager._ages[0] = {expert: 100 for owner in backend.slot_ids for expert in owner if expert is not None}
        pager._ages[0][1] = -1
        landed(pager, 0)
        pager.complete_segment(lease)
        assert backend.enqueued.wait(2)
        with pager._condition:
            assert pager._condition.wait_for(lambda: not pager._publishing, timeout=2)
        assert 1 not in backend.residency[0] and 1 in pager.token_residency()[0][0]
        pager.end_token(picks(), picks())
    finally:
        pager.close()


def test_unpublished_pick_names_the_layer_and_map_version():
    backend = rolling_backend()
    pager = ZeroStallPager([backend], [lambda e: {"expert": e}], publication_mode="rolling")
    try:
        pager._token_maps = [backend.residency]
        pager._token_versions = [3]
        pager._layer_versions = [4]
        with pytest.raises(RuntimeError, match=r"layer=0 missing=\[999\].*map_version=3.*live_version=4"):
            pager._reject_unpublished(0, [1, 2, 3, 4, 5, 999], {1, 2, 3, 4, 5})
    finally:
        pager.close()


def test_rolling_mode_requires_cq1_and_real_segment_completion():
    with pytest.raises(ValueError, match="queue one"):
        ZeroStallPager([Backend()], [lambda e: {}], cq_id=0, publication_mode="rolling")
    pager = ZeroStallPager([Backend()], [lambda e: {}], publication_mode="rolling")
    try:
        pager.begin_token()
        lease = pager.reserve_segment([0], body_layers=[0])
        with pytest.raises(RuntimeError, match="segment"):
            pager.end_token(picks(), picks())
        with pytest.raises(RuntimeError, match="segment"):
            pager.complete_segment(object())
        pager.complete_segment(lease)
        pager.end_token(picks(), picks())
    finally:
        pager.close()


def test_trace_completion_follows_foreground_fence_and_retains_protection_on_error():
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_trace import execute_reserved_segment

    events = []
    pager = NS(
        reserve_segment=lambda touched, *, body_layers: events.append(("reserve", touched, body_layers)) or "lease",
        complete_segment=lambda ticket: events.append(("complete", ticket)),
    )
    execute_reserved_segment(
        pager, [0, 1], [0], lambda: events.append("enqueue"), lambda: events.append("CQ0-complete")
    )
    assert events == [("reserve", [0, 1], [0]), "enqueue", "CQ0-complete", ("complete", "lease")]
    events.clear()

    def fail():
        raise RuntimeError("uncertain foreground")

    with pytest.raises(RuntimeError, match="uncertain"):
        execute_reserved_segment(pager, [0, 1], [0], lambda: events.append("enqueue"), fail)
    assert events == [("reserve", [0, 1], [0]), "enqueue"]


def test_rolling_publication_fence_failure_poison_keeps_upload_owners(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch)
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import publish_inactive_rolling

    backend = rolling_backend()
    backend._zero_segment_active = False
    backend._zero_rolling_publication = True
    backend._zero_token_running = True
    monkeypatch.setattr(ttnn, "synchronize_device", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("CQ1unknown")))
    with pytest.raises(RuntimeError, match="CQ1unknown"):
        publish_inactive_rolling(backend, [])
    assert backend._poisoned and not backend._membership_current
    assert backend._zero_pending_publication["owners"]


def test_direct_bias_upload_refuses_a_reserved_layer(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch)
    from threading import RLock
    import torch
    from models.demos.blackhole.deepseek_v41.tt.moe_residency_bias import ResidencyBias

    backend = NS(
        _lock=RLock(),
        router=NS(rows=1),
        residency=[list(range(6)), [], [], []],
        _zero_segment_active=True,
        _zero_token_running=True,
    )
    bias = ResidencyBias(torch.zeros(384), resident_only=True)
    monkeypatch.setattr(ttnn, "from_torch", lambda *a, **k: pytest.fail("must refuse before host preparation"))
    with pytest.raises(RuntimeError, match="segment"):
        bias.prepare_publication(backend)


def test_reservation_uses_cached_published_map_without_waiting_on_inactive_write(monkeypatch):
    backend = rolling_backend()
    pager = ZeroStallPager([backend], [lambda e: {}], publication_mode="rolling")
    original = Backend.residency
    try:
        pager.begin_token()
        monkeypatch.setattr(
            Backend, "residency", property(lambda self: pytest.fail("foreground must not acquire writing backend lock"))
        )
        ticket = pager.reserve_segment([0], body_layers=[0])
        assert pager.token_residency()[0][0][1] == 1
        pager.complete_segment(ticket)
        monkeypatch.setattr(Backend, "residency", original)
        pager.end_token(picks(), picks())
    finally:
        monkeypatch.setattr(Backend, "residency", original)
        pager.close()


@pytest.mark.parametrize("capacity", [32, 58])
def test_real_backend_cq1_transaction_keeps_one_version_until_completed(monkeypatch, capacity):
    ttnn = mock_publication_runtime(monkeypatch, streaming=True)
    from threading import RLock
    import torch
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE
    from models.demos.blackhole.deepseek_v41.tt.moe_residency_bias import ResidencyBias
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import publish_inactive_rolling

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend._lock = RLock()
    backend.mesh = object()
    backend.rows = 1
    backend._poisoned = False
    backend._membership_current = True
    backend._zero_token_running = True
    backend._zero_segment_active = True
    backend._zero_rolling_publication = True
    backend.slot_ids = [[None] + [owner * 96 + i for i in range(1, capacity)] for owner in range(4)]
    backend._zero_inactive_slots = [0] * 4
    backend._zero_staged = {0: (0, 80)}
    backend.table, backend._resident_membership = object(), object()
    backend.router = NS(rows=1, bias=object())
    backend.residency_bias = ResidencyBias(torch.zeros(384), resident_only=True)
    monkeypatch.setattr(ttnn, "from_torch", lambda x, **k: x.clone())
    with pytest.raises(RuntimeError):
        backend.prepare_inactive_publication([(0, 0, 80, capacity - 1)], rolling=True)
    backend._zero_segment_active = False
    state = backend.prepare_inactive_publication([(0, 0, 80, capacity - 1)], rolling=True)
    with pytest.raises(RuntimeError, match="queue"):
        backend.enqueue_inactive_publication(state, cq_id=0)
    copies = []

    def copy(host, destination, *, cq_id):
        assert cq_id == 1 and backend.slot_ids[0][0] is None
        copies.append(destination)

    def fence(mesh, *, cq_id):
        assert mesh is backend.mesh and cq_id == 1
        assert copies == [backend.table, backend._resident_membership, backend.router.bias]
        assert backend.slot_ids[0][0] is None and backend.slot_ids[0][-1] == capacity - 1
        assert backend.residency_bias.last_publication is None
        assert len(backend._zero_pending_publication["owners"]) == 3

    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy)
    monkeypatch.setattr(ttnn, "synchronize_device", fence)
    publish_inactive_rolling(backend, [(0, 0, 80, capacity - 1)])
    assert backend.slot_ids[0][0] == 80 and backend.slot_ids[0][-1] is None
    assert backend._membership_current and not backend._zero_staged
    assert not hasattr(backend, "_zero_pending_publication")
