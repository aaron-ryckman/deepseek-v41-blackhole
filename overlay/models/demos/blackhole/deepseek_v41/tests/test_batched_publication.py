"""One queue-scoped completion publishes all inactive generations together."""

from types import SimpleNamespace as NS

import pytest

from models.demos.blackhole.deepseek_v41.tests.test_moe_streaming import mock_publication_runtime


def test_batch_retains_hosts_and_marks_current_only_after_single_cq0_fence(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch)
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import publish_inactive_batch

    events = []

    class Backend:
        def __init__(self, layer):
            self.layer = layer
            self.mesh = "mesh"
            self._poisoned = False
            self._membership_current = True

        def prepare_inactive_publication(self, replacements):
            events.append(("prepare", self.layer))
            return dict(owners=[object()], replacements=replacements)

        def enqueue_inactive_publication(self, state):
            self._membership_current = False
            events.append(("enqueue", self.layer))

        def finish_inactive_publication(self, state):
            assert events[-1][0] in ("fence", "finish")
            self._membership_current = True
            events.append(("finish", self.layer))

    backends = [Backend(i) for i in range(3)]

    def fence(mesh, *, cq_id):
        assert cq_id == 0 and all(not b._membership_current for b in backends)
        assert all(len(b._zero_pending_publication["owners"]) == 1 for b in backends)
        events.append(("fence", cq_id))

    monkeypatch.setattr(ttnn, "synchronize_device", fence)
    publish_inactive_batch([(b, [(0, 0, 1, 2)]) for b in backends])
    assert sum(e[0] == "fence" for e in events) == 1
    assert all(b._membership_current and not hasattr(b, "_zero_pending_publication") for b in backends)


@pytest.mark.parametrize("fault", ["upload", "fence"])
def test_batch_failure_poison_all_and_keep_owners_without_finalization(monkeypatch, fault):
    ttnn = mock_publication_runtime(monkeypatch)
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import publish_inactive_batch

    events = []

    class Backend:
        mesh = "mesh"

        def __init__(self, i):
            self.i = i
            self._poisoned = False
            self._membership_current = True

        def prepare_inactive_publication(self, r):
            return {"owners": [object()]}

        def enqueue_inactive_publication(self, state):
            events.append(self.i)
            if fault == "upload" and self.i == 1:
                raise RuntimeError("upload")

        def finish_inactive_publication(self, state):
            raise AssertionError("must not publish")

    backends = [Backend(i) for i in range(3)]

    def fence(*a, **kw):
        raise RuntimeError("fence")

    monkeypatch.setattr(ttnn, "synchronize_device", fence)
    with pytest.raises(RuntimeError):
        publish_inactive_batch([(b, []) for b in backends])
    assert all(b._poisoned and not b._membership_current and b._zero_pending_publication["owners"] for b in backends)


def test_real_backend_prepares_identical_host_formats_and_retains_old_map_until_fence(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch, streaming=True)
    import torch
    from threading import RLock
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE, slot_mapping
    from models.demos.blackhole.deepseek_v41.tt.moe_residency_bias import ResidencyBias
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import publish_inactive_batch

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend._lock = RLock()
    backend._poisoned = False
    backend._membership_current = True
    backend.mesh = object()
    backend.rows = 1
    backend._zero_token_running = False
    backend.slot_ids = [[owner * 96 + i for i in range(31)] + [None] for owner in range(4)]
    backend._zero_inactive_slots = [31] * 4
    backend._zero_staged = {0: (31, 80)}
    backend.table = object()
    backend._resident_membership = object()
    backend.router = NS(rows=1, bias=object())
    backend.residency_bias = ResidencyBias(
        torch.arange(384).float() / 100, epsilon=0.005, calibrated_top6_mean=16, resident_only=True
    )
    copies = {}
    events = []
    monkeypatch.setattr(
        ttnn, "from_torch", lambda tensor, **kwargs: NS(data=tensor.clone(), format=(kwargs["dtype"], kwargs["layout"]))
    )

    def copy(host, dest, *, cq_id):
        assert cq_id == 0
        copies[dest] = host
        events.append("copy")

    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy)

    def fence(mesh, *, cq_id):
        assert cq_id == 0 and mesh is backend.mesh
        assert backend.slot_ids[0][31] is None and backend.slot_ids[0][0] == 0
        assert not backend._membership_current and backend.residency_bias.last_publication is None
        assert len(backend._zero_pending_publication["owners"]) == 3
        events.append("fence")

    monkeypatch.setattr(ttnn, "synchronize_device", fence)
    publish_inactive_batch([(backend, [(0, 31, 80, 0)])])
    assert events == ["copy", "copy", "copy", "fence"]
    assert backend.slot_ids[0][31] == 80 and backend.slot_ids[0][0] is None and backend._membership_current
    assert torch.equal(copies[backend.table].data, slot_mapping(backend.slot_ids))
    membership = copies[backend._resident_membership].data.reshape(-1)
    bias = copies[backend.router.bias].data.reshape(-1)
    assert membership[80] == 1 and membership[0] == 0 and torch.isneginf(bias[0]) and bias[80] == 0.8
    assert copies[backend.table].format == (ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT)
    assert copies[backend.router.bias].format == (ttnn.float32, ttnn.TILE_LAYOUT)
    assert backend.residency_bias.last_publication["resident_only"] is True


def test_pager_batch_failure_does_not_advance_generation_or_start_token(monkeypatch):
    from threading import Condition
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import ZeroStallPager

    pager = ZeroStallPager.__new__(ZeroStallPager)
    backend = NS(slot_ids=[[96 * owner + i for i in range(31)] + [None] for owner in range(4)])
    pager._condition = Condition()
    pager.backends = [backend]
    pager._ages = [{}]
    pager._heats, pager._redo_heats = [{}], [{}]
    pager._pinned, pager._fid_pins = set(), set()
    pager._route, pager._fast_heats = None, None
    pager._fid_adaptive = pager._fid_prefetch = False
    pager._maps = ["unchanged"]
    pager._ready = {0: [(0, 31, 80)]}
    pager._outstanding = {0}
    pager._poisoned = False
    pager._closed = False
    pager._closing = False
    pager._running = False
    pager._error = None
    pager.cq_id = 1
    pager.batch_publication = True
    pager.publication_mode = "boundary"
    pager._layer_versions = [0]
    pager.generation = 7

    def failure(changes):
        assert changes == [(backend, [(0, 31, 80, 0)])]
        raise RuntimeError("upload")

    monkeypatch.setattr("models.demos.blackhole.deepseek_v41.tt.zero_stall_pager.publish_inactive_batch", failure)
    with pytest.raises(RuntimeError, match="upload"):
        pager.begin_token()
    assert pager._poisoned and pager.generation == 7 and not pager._running
    assert pager._ready and pager._outstanding == {0} and pager._maps == ["unchanged"]


@pytest.mark.parametrize("capacity", [32, 58])
@pytest.mark.parametrize("batched", [False, True])
def test_real_backend_publication_accepts_last_capacity_slot(monkeypatch, capacity, batched):
    ttnn = mock_publication_runtime(monkeypatch, streaming=True)
    import torch
    from threading import RLock
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE
    from models.demos.blackhole.deepseek_v41.tt.moe_residency_bias import ResidencyBias
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_pager import publish_inactive_batch

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend._lock = RLock()
    backend._poisoned = False
    backend._membership_current = True
    backend._zero_token_running = False
    backend.mesh, backend.rows = object(), 1
    backend.slot_ids = [[None] + [owner * 96 + i for i in range(1, capacity)] for owner in range(4)]
    backend._zero_inactive_slots = [0] * 4
    backend._zero_staged = {0: (0, 80)}
    backend.table, backend._resident_membership = object(), object()
    backend.router = NS(rows=1, bias=object())
    backend.residency_bias = ResidencyBias(torch.zeros(384), epsilon=0, calibrated_top6_mean=16, resident_only=True)
    monkeypatch.setattr(ttnn, "from_torch", lambda tensor, **kwargs: tensor.clone())
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda *args, **kwargs: None)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda *args, **kwargs: None)
    backend._publish_table = lambda **kwargs: None
    replacement = [(0, 0, 80, capacity - 1)]
    if batched:
        publish_inactive_batch([(backend, replacement)])
    else:
        backend.commit_inactive(replacement)
    assert backend.slot_ids[0][0] == 80 and backend.slot_ids[0][-1] is None
    assert backend._zero_inactive_slots[0] == capacity - 1
    assert not backend._zero_staged and not backend._poisoned
