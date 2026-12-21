"""Inactive writes and token-boundary publication with controlled CPU workers."""

from threading import Event

import pytest

from models.demos.blackhole.deepseek_v41.tests.test_moe_streaming import _cpu_backend, mock_publication_runtime
from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager


class Backend:
    def __init__(self):
        self.slot_ids = [[owner * 96 + i for i in range(32)] for owner in range(4)]
        self._poisoned = False
        self.publications = []
        self.write_started, self.allow_write = Event(), Event()
        self.allow_write.set()
        self.fail = False

    @property
    def residency(self):
        return tuple(tuple(owner) for owner in self.slot_ids)

    def configure_inactive_slots(self, slots):
        self._zero_inactive_slots = list(slots)
        self._zero_staged = {}
        self._zero_token_running = False
        for owner, slot in enumerate(slots):
            self.slot_ids[owner][slot] = None

    def stage_inactive(self, assignments, *, cq_id, submit=True, host_sync=True):
        if not submit:
            self._zero_ordered_pending = list(assignments)
            self.write_started.set()
            return
        before = self.residency
        self.write_started.set()
        assert self.allow_write.wait(5)
        if self.fail:
            self._poisoned = True
            raise RuntimeError("write failed")
        for owner, slot, expert, pages in assignments:
            assert slot == self._zero_inactive_slots[owner] and self.slot_ids[owner][slot] is None
            assert pages == {"expert": expert}
            self._zero_staged[owner] = (slot, expert)
        assert self.residency == before

    def submit_ordered_inactive(self, *, cq_id):
        assignments = self._zero_ordered_pending
        self._zero_ordered_pending = None
        self.stage_inactive(assignments, cq_id=cq_id)

    def commit_inactive(self, replacements):
        assert not self._zero_token_running
        for owner, landing, expert, victim in replacements:
            assert self._zero_staged.pop(owner) == (landing, expert)
            self.slot_ids[owner][landing] = expert
            self.slot_ids[owner][victim] = None
            self._zero_inactive_slots[owner] = victim
        self.publications.append(self.residency)

    def prepare_inactive_publication(self, replacements, *, rolling=False):
        """Same precondition as the device backend's deferred publication."""
        controller = getattr(self, "residency_bias", None)
        if controller is None or not getattr(controller, "resident_only", False):
            raise RuntimeError("deferred publication requires resident-only bias controller")
        return {"replacements": list(replacements), "rolling": bool(rolling)}

    def enqueue_inactive_publication(self, state, *, cq_id=0):
        if cq_id != (1 if state.get("rolling") else 0):
            raise RuntimeError("publication queue or layer reservation differs")

    def finish_inactive_publication(self, state):
        running = self._zero_token_running
        self._zero_token_running = False
        try:
            self.commit_inactive(state["replacements"])
        finally:
            self._zero_token_running = running


def picks():
    return [[1, 2, 3, 4, 5, 6]]


def true():
    return [[32, 33, 128, 224, 320, 321]]


def make(cq=1):
    backend = Backend()
    return backend, ZeroStallPager([backend], [lambda expert: {"expert": expert}], cq_id=cq)


def test_inactive_copy_overlaps_token_without_publication_or_begin_wait():
    backend, pager = make()
    backend.allow_write.clear()
    pager.begin_token()
    pager.end_token(true(), picks())
    assert backend.write_started.wait(2)
    original = backend.residency
    stats = pager.begin_token()
    assert stats["published"] == 0 and backend.residency == original
    backend.allow_write.set()
    # Drain cannot run mid-token, even after inactive IO has completed.
    with pytest.raises(RuntimeError, match="running"):
        pager.quiesce()
    pager.end_token(picks(), picks())
    pager.quiesce()
    assert backend.residency == original and not backend.publications
    stats = pager.begin_token()
    assert stats["published"] == 4 and len(backend.publications) == 1
    assert all(sum(expert is not None for expert in owner) == 31 for owner in backend.residency)
    pager.end_token(picks(), picks())
    pager.close()
    pager.close()


def test_abandon_token_allows_the_next_begin():
    backend, pager = make()
    pager.begin_token()
    pager.abandon_token()
    with pytest.raises(RuntimeError, match="no token"):
        pager.abandon_token()
    pager.begin_token()
    assert pager.end_token(picks(), picks())["substitutions"] == 0
    pager.close()
    assert not backend._zero_token_running


def test_force_resident_refuses_a_running_token():
    _, pager = make()
    pager.begin_token()
    with pytest.raises(RuntimeError, match="running"):
        pager.force_resident([(0, 32)])
    pager.end_token(picks(), picks())
    pager.close()


def test_force_resident_loads_past_the_heat_gate_and_keeps_the_pin():
    backend, pager = make()
    pager._heats[0] = {
        expert: (5.0, pager._clock) for owner in backend.slot_ids for expert in owner if expert is not None
    }
    try:
        loaded, missing = pager.force_resident([(0, 32), (0, 33)], seconds=5)
        assert (loaded, missing) == (2, [])
        resident = {expert for expert in backend.slot_ids[0] if expert is not None}
        assert {32, 33} <= resident
        assert not pager._pinned
    finally:
        pager.close()


def test_force_resident_loads_while_the_pager_gap_holds_writes():
    """The gap holds writes across prepare. A redo has to let them run, then hold them again."""
    backend, pager = make()
    pager._writes_held = True
    try:
        loaded, missing = pager.force_resident([(0, 32)], seconds=3)
        assert (loaded, missing) == (1, [])
        assert pager._writes_held is True
        assert 32 in backend.slot_ids[0]
    finally:
        pager.close()


def test_force_resident_stops_at_its_deadline():
    backend, pager = make()
    backend.allow_write.clear()
    try:
        loaded, missing = pager.force_resident([(0, 32)], seconds=0.4)
        assert backend.write_started.wait(2)
        assert loaded == 0 and (0, 32) in missing
    finally:
        backend.allow_write.set()
        pager.quiesce()
        pager.close()


def test_one_off_miss_neither_loads_nor_evicts_a_warmer_expert():
    backend, pager = make()
    pager._heats[0] = {expert: (5.0, pager._clock) for owner in backend.slot_ids for expert in owner}
    pager.begin_token()
    assert pager.end_token(true(), picks())["background_enqueued"] == 0
    for _ in range(5):
        pager.begin_token()
        pager.end_token(true(), picks())
    pager.quiesce()
    pager.begin_token()
    assert pager.end_token(picks(), picks())["published"] > 0
    pager.close()


def test_queue_is_one_batch_per_layer_and_one_landing_per_owner():
    backend, pager = make()
    backend.allow_write.clear()
    pager.begin_token()
    result = pager.end_token(true(), picks())
    assert result["background_enqueued"] == 4 and result["substitutions"] == 6
    assert backend.write_started.wait(2)
    for _ in range(4):
        pager.begin_token()
        assert pager.end_token(true(), picks())["background_enqueued"] == 0
    assert len(pager._outstanding) == 1
    backend.allow_write.set()
    pager.quiesce()
    pager.close()


def test_fault_poison_retains_worker_owner_and_forbids_publication():
    backend, pager = make()
    backend.fail = True
    pager.begin_token()
    pager.end_token(true(), picks())
    with pytest.raises(RuntimeError, match="failed"):
        pager.quiesce()
    assert pager.poisoned and not backend.publications
    with pytest.raises(RuntimeError, match="poisoned"):
        pager.begin_token()
    with pytest.raises(RuntimeError, match="failed"):
        pager.close()
    pager._worker.join(2)
    assert not pager._worker.is_alive()


def test_cq0_only_writes_between_tokens_and_close_drains():
    backend, pager = make(cq=0)
    pager.begin_token()
    assert not backend.write_started.is_set()
    pager.end_token(true(), picks())
    pager.close()
    assert backend.write_started.is_set() and not pager._worker.is_alive()


def test_real_backend_stages_only_inactive_and_publishes_after_completion(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch, streaming=True)

    backend, events = _cpu_backend(monkeypatch)
    backend.slot_ids[0][:8] = list(range(8))
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh, **kwargs: events.append(("complete", kwargs)))
    backend._publish_table = lambda **kwargs: events.append(("publish", kwargs))
    backend._after_membership_commit = lambda **kwargs: events.append("bias")
    backend.configure_inactive_slots([31] * 4)
    before = backend.residency
    events.clear()

    def write(*args):
        assert backend.residency == before and backend._zero_token_running
        events.append("raw-inactive")

    monkeypatch.setattr(ttnn._ttnn.tensor, "experimental_write_device_regions", write, raising=False)
    backend._zero_token_running = True
    pages = {"w2": bytes(8 * 576)}
    with pytest.raises(ValueError, match="active"):
        backend.stage_inactive([(0, 0, 32, pages)])
    with pytest.raises(RuntimeError, match="CQ0"):
        backend.stage_inactive([(0, 31, 32, pages)], cq_id=0)
    backend.stage_inactive([(0, 31, 32, pages)], cq_id=1)
    assert events == ["raw-inactive", ("complete", {"cq_id": 1})] and backend.residency == before
    with pytest.raises(RuntimeError, match="boundary"):
        backend.commit_inactive([(0, 31, 32, 0)])
    backend._zero_token_running = False
    backend.commit_inactive([(0, 31, 32, 0)])
    assert backend.slot_ids[0][0] is None and backend.slot_ids[0][31] == 32
    assert backend._zero_inactive_slots[0] == 0 and events[-1] == "bias"


def test_underfull_initialization_preserves_hot_rows_and_never_loads_sources():
    backend = Backend()
    backend.slot_ids = [[None] * 32 for _ in range(4)]
    backend.slot_ids[0][4:10] = list(range(6))
    pager = ZeroStallPager([backend], [lambda _: pytest.fail("initialization loaded weights")])
    assert sum(expert is not None for row in backend.residency for expert in row) == 6
    assert backend.slot_ids[0][4:10] == list(range(6))
    pager.close()


def test_cq0_boundary_wait_is_explicit_and_never_runs_a_write_during_token():
    from threading import Thread

    backend, pager = make(cq=0)
    pager._heats[0].update({expert: (5.0, pager._clock) for expert in picks()[0]})
    backend.allow_write.clear()
    pager.begin_token()
    pager.end_token(true(), picks())
    assert backend.write_started.wait(2)
    begun = Event()
    thread = Thread(target=lambda: (pager.begin_token(), begun.set()))
    thread.start()
    assert not begun.wait(0.05)
    backend.allow_write.set()
    assert begun.wait(2)
    thread.join(2)
    pager.end_token(picks(), picks())
    pager.close()


def test_invalid_layer_is_rejected_before_any_layer_configuration():
    first, second = Backend(), Backend()
    second.slot_ids = [[None] * 32 for _ in range(4)]
    before = first.residency
    with pytest.raises(ValueError, match="six active"):
        ZeroStallPager([first, second], [lambda _: None, lambda _: None])
    assert first.residency == before and not hasattr(first, "_zero_inactive_slots")


def test_idle_abort_stops_non_daemon_worker_and_retains_poisoned_owners():
    backend, pager = make()
    pager.begin_token()
    pager.abort_token(RuntimeError("token failed"))
    pager._worker.join(2)
    assert not pager._worker.is_alive() and pager.poisoned
    with pytest.raises(RuntimeError, match="failed"):
        pager.close()
    assert hasattr(backend, "_zero_inactive_slots")


def test_constructor_publication_failure_clears_orphan_flags_and_poisons():
    first, second = Backend(), Backend()

    def fail(slots):
        second._zero_inactive_slots = slots
        raise RuntimeError("publication failed")

    second.configure_inactive_slots = fail
    with pytest.raises(RuntimeError, match="publication failed"):
        ZeroStallPager([first, second], [lambda _: None, lambda _: None])
    assert first._poisoned and second._poisoned
    assert not hasattr(first, "_zero_inactive_slots") and not hasattr(second, "_zero_inactive_slots")


def test_zero_publication_is_explicit_cq0_never_global_fence(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch, streaming=True)
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend, _ = _cpu_backend(monkeypatch)
    backend.table, backend._resident_membership, backend.rows = object(), object(), 1
    events = []
    monkeypatch.setattr(ttnn, "from_torch", lambda value, **kwargs: value)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda *args, **kwargs: events.append(("copy", kwargs)))
    monkeypatch.setattr(ttnn, "synchronize_device", lambda *args, **kwargs: events.append(("fence", kwargs)))
    DS41StreamingMoE._publish_table(backend, cq_id=0, queue_scoped=True)
    assert events == [("copy", {"cq_id": 0}), ("copy", {"cq_id": 0}), ("fence", {"cq_id": 0})]


def test_final_drained_stats_count_completed_unpublished_pages():
    backend, pager = make()
    pager.begin_token()
    row = pager.end_token(true(), picks())
    assert row["background_enqueued"] == 4 and row["substitutions"] == 6
    pager.close()
    final = pager.stats()
    assert final["loads_completed"] == 4 and final["published_total"] == 0
    assert final["discarded_ready"] == 4 and final["background_enqueued_total"] == 4
    assert final["substitutions_total"] == 6 and final["pending_layers"] == 0
    assert final["closed"] and not final["poisoned"]


@pytest.mark.parametrize("capacity", [32, 58])
def test_large_capacity_inactive_selection_uses_slots_above_32(capacity):
    backend = Backend()
    backend.slot_ids = [[owner * 96 + slot for slot in range(capacity)] for owner in range(4)]
    pager = ZeroStallPager([backend], [lambda expert: {"expert": expert}])
    try:
        pager._ages[0] = {expert: 1 for owner in backend.slot_ids for expert in owner if expert is not None}
        pager._heats[0][capacity - 1] = (0.0, pager._clock)
        stats = pager.begin_token()
        assert stats["maximum_active_per_owner"] == capacity - 1
        pager.end_token([[58, 59, 60, 61, 62, 63]], picks())
        pager.quiesce()
        pager.begin_token()
        assert backend._zero_inactive_slots[0] == capacity - 1
        pager.end_token(picks(), picks())
    finally:
        pager.close()


@pytest.mark.parametrize("tile_sizes", [(320, 320), (320, 576), (576, 320)])
def test_inactive_bfp2_large_slots_use_projection_byte_geometry(monkeypatch, tile_sizes):
    ttnn = mock_publication_runtime(monkeypatch, streaming=True)

    backend, events = _cpu_backend(monkeypatch)
    backend.slot_ids = [[None] * 58 for _ in range(4)]
    backend.slot_ids[0][:8] = list(range(8))
    backend.buffers = {name: object() for name in ("w0_w1", "w2")}
    backend.weight_shapes = {name: (8, 1, 58, 1, 32, 32) for name in backend.buffers}
    backend.weight_tile_bytes = dict(zip(backend.buffers, tile_sizes))
    backend._publish_table = lambda **kwargs: None
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh, **kwargs: None)
    backend.configure_inactive_slots([57] * 4)
    before = backend.residency
    calls = []

    def write(tensors, payloads, coords, offsets, cq_id):
        assert backend.residency == before and cq_id == 1
        expected_offsets = [(bank * 58 + 57) * tile_bytes for tile_bytes in tile_sizes for bank in range(8)]
        assert offsets == expected_offsets
        assert [payload.size for payload in payloads] == [size for size in tile_sizes for _ in range(8)]
        calls.append(offsets)

    monkeypatch.setattr(ttnn._ttnn.tensor, "experimental_write_device_regions", write)
    pages = {name: bytes(8 * size) for name, size in backend.weight_tile_bytes.items()}
    backend.stage_inactive([(0, 57, 58, pages)])
    assert len(calls) == 1
    assert backend._zero_staged == {0: (57, 58)}
    assert backend.residency == before
