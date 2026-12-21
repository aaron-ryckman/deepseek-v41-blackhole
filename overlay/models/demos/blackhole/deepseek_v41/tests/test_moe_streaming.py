"""CPU checks for streaming slot mapping, staging and publication."""

import importlib.util
from pathlib import Path
import sys
import threading
from types import ModuleType, SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41 import tt


def mock_publication_runtime(monkeypatch, *, streaming=False):
    """Bind queue operations to test callbacks only, including import-time TTNN references."""

    def unexpected(*args, **kwargs):
        raise AssertionError("unexpected device operation")

    runtime = ModuleType("ttnn")
    runtime.uint16, runtime.float32 = "uint16", "float32"
    runtime.ROW_MAJOR_LAYOUT, runtime.TILE_LAYOUT = "row_major", "tile"
    runtime.MeshCoordinate = lambda row, col: (row, col)
    runtime.synchronize_device = runtime.record_event = runtime.wait_for_event = unexpected
    runtime.from_torch = runtime.copy_host_to_device_tensor = unexpected
    runtime._ttnn = SimpleNamespace(
        tensor=SimpleNamespace(
            experimental_write_device_regions=unexpected,
            experimental_write_device_region=unexpected,
        )
    )
    monkeypatch.setitem(sys.modules, "ttnn", runtime)
    if streaming:
        # Both modules bind ttnn globally. Restore their prior cache entries and
        # package attributes when this test ends, even if an assertion fails.
        for name in ("moe", "moe_streaming"):
            path = Path(__file__).resolve().parents[1] / "tt" / f"{name}.py"
            spec = importlib.util.spec_from_file_location(f"{tt.__name__}.{name}", path)
            module = importlib.util.module_from_spec(spec)
            monkeypatch.setitem(sys.modules, spec.name, module)
            monkeypatch.setattr(tt, name, module, raising=False)
            spec.loader.exec_module(module)
    return runtime


@pytest.fixture(autouse=True)
def _streaming_runtime(monkeypatch):
    mock_publication_runtime(monkeypatch, streaming=True)


def test_native_table_publication_encodes_exact_mapping_for_all_owners(monkeypatch):
    import numpy as np
    import torch
    import ttnn
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE, slot_mapping

    backend, events = _cpu_backend(monkeypatch)
    backend.table = object()
    backend.table_publication = "regions"
    received = []

    def write(tensors, payloads, coords, offsets, cq_id):
        assert tensors == [backend.table] * 4
        assert offsets == [0] * 4 and cq_id == 1
        assert [str(coord) for coord in coords] == [str(ttnn.MeshCoordinate(0, owner)) for owner in range(4)]
        assert all(payload is payloads[0] for payload in payloads)
        assert payloads[0].dtype == np.uint8 and payloads[0].flags.c_contiguous
        assert payloads[0].size == 3072
        actual = torch.from_numpy(payloads[0].view(np.uint16).reshape(4, 384).astype(np.int32))
        assert torch.equal(actual, slot_mapping(backend.residency))
        received.append(actual.clone())

    monkeypatch.setattr(ttnn._ttnn.tensor, "experimental_write_device_regions", write)
    monkeypatch.setattr(ttnn, "from_torch", lambda *args, **kwargs: pytest.fail("host tensor wrapping used"))
    DS41StreamingMoE._publish_table(backend, publish_membership=False, cq_id=1)
    assert len(received) == 1 and not events and not backend._membership_current
    with pytest.raises(RuntimeError, match="membership"):
        backend.combine(None)


def test_native_table_option_preserves_guarded_publication(monkeypatch):
    import ttnn
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend, events = _cpu_backend(monkeypatch)
    backend.table, backend._resident_membership, backend.rows = object(), object(), 1
    backend.table_publication = "regions"
    copied = []
    monkeypatch.setattr(ttnn, "from_torch", lambda tensor, **kwargs: tensor)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", lambda tensor, target: copied.append(target))
    monkeypatch.setattr(
        ttnn._ttnn.tensor, "experimental_write_device_regions", lambda *args: pytest.fail("guarded table native path")
    )
    DS41StreamingMoE._publish_table(backend)
    assert copied == [backend.table, backend._resident_membership]
    assert events == ["sync"] and backend._membership_current


def _cpu_backend(monkeypatch):
    import ttnn
    from models.demos.blackhole.deepseek_v41.tt import dma_safety
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    monkeypatch.setattr(dma_safety, "configure_dma_abort_report", lambda: pytest.fail("unexpected DMA submission"))
    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend.mesh = object()
    backend.slot_ids = [[None] * 32 for _ in range(4)]
    backend.slot_ids[0][0], backend.slot_ids[1][0] = 2, 98
    backend.buffers = {"w2": object()}
    backend.weight_shapes = {"w2": (8, 1, 32, 1, 32, 32)}
    backend._poisoned = False
    backend._lock = threading.RLock()
    events = []
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: events.append("sync"))
    monkeypatch.setattr(backend, "_publish_table", lambda: events.append(tuple(s[0] for s in backend.slot_ids)))
    return backend, events


def test_transfer_mode_rejected_before_mutation(monkeypatch):
    backend, events = _cpu_backend(monkeypatch)
    with pytest.raises(ValueError, match="transfer"):
        backend.set_slots([(0, 0, 1, {"w2": bytes(8 * 576)})], transfer="invalid")
    assert backend.residency[0][0] == 2 and not backend._poisoned and not events


def test_dma_rejects_partial_batch_before_preparation(monkeypatch):
    backend, events = _cpu_backend(monkeypatch)
    with pytest.raises(ValueError, match="incorrect expert page byte count"):
        backend.set_slots([(0, 0, 1, {"w2": bytes(8 * 576)}), (1, 0, 97, {"w2": bytes(8)})], transfer="dma")
    assert backend.residency[0][0] == 2 and backend.residency[1][0] == 98 and not events


def test_dma_cannot_bypass_native_transaction_owner(monkeypatch):
    backend, events = _cpu_backend(monkeypatch)
    backend._native_residency_owner = object()
    with pytest.raises(RuntimeError, match="ResidencyTransactions.mutate"):
        backend.set_slots([(0, 0, 1, {"w2": bytes(8 * 576)})], transfer="dma")
    assert backend.residency[0][0] == 2 and not events


def test_mapping_holes_and_owner_validation():
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import slot_mapping

    table = slot_mapping([[3, None, 1], [96], [], []])
    assert table.shape == (4, 384)
    assert table[0, 3] == 0
    assert table[0, 1] == 512
    assert table[0, 96] == 1
    assert table[0, 2] == 65535
    with pytest.raises(ValueError, match="expert must be unique and belong to its owner"):
        slot_mapping([[96], [], [], []])


def test_mapping_capacity_and_duplicate_rejection():
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import slot_mapping

    with pytest.raises(ValueError, match="expert must be unique and belong to its owner"):
        slot_mapping([[1, 1], [], [], []])
    with pytest.raises(ValueError, match="at most 96 slots per owner"):
        slot_mapping([[None] * 97, [], [], []])


def test_failed_publish_disables_route_admission(monkeypatch):
    import ttnn
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend.mesh = object()
    backend.slot_ids = [[None] * 32 for _ in range(4)]
    backend.buffers = {"w2": object()}
    backend.weight_shapes = {"w2": (8, 1, 32, 1, 32, 32)}
    backend._poisoned = False
    backend._lock = threading.RLock()
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)

    def fail_publish():
        raise RuntimeError("publication failed")

    monkeypatch.setattr(backend, "_publish_table", fail_publish)
    with pytest.raises(RuntimeError, match="publication failed"):
        backend.set_slot(0, 0, 1, {"w2": bytes(8 * 576)})
    assert backend.slot_ids[0][0] is None
    with pytest.raises(RuntimeError, match="slot update failed; rebuild backend before reuse"):
        backend.validate_routes()


def test_batch_slot_publish_follows_all_page_writes(monkeypatch):
    import ttnn
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend.mesh = object()
    backend.slot_ids = [[None] * 32 for _ in range(4)]
    backend.slot_ids[0][0], backend.slot_ids[1][0] = 2, 98
    backend.buffers = {"w2": object()}
    backend.weight_shapes = {"w2": (8, 1, 32, 1, 32, 32)}
    backend._poisoned = False
    backend._lock = threading.RLock()
    events = []
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: events.append("sync"))
    monkeypatch.setattr(backend, "_publish_table", lambda: events.append(tuple(s[0] for s in backend.slot_ids)))
    monkeypatch.setattr(
        ttnn._ttnn.tensor,
        "experimental_write_device_regions",
        lambda tensors, *args: events.extend(["write"] * len(tensors)),
        raising=False,
    )
    pages = {"w2": bytes(8 * 576)}
    backend.set_slots([(0, 0, 1, pages), (1, 0, 97, pages)])
    assert events[1] == (None, None, None, None)
    assert events[-1] == (1, 97, None, None)
    assert events.count("write") == 16
    assert events[-2] == "sync"


def test_route_readback_rejects_nonresident_pick():
    from types import SimpleNamespace
    import torch
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend._poisoned = False
    backend._lock = threading.RLock()
    backend.slot_ids = [[1], [97], [193], [289]]
    backend.router = SimpleNamespace(route_readback=lambda: torch.tensor([[1, 97, 193, 289, 2, 3]]))
    with pytest.raises(RuntimeError, match=r"oracle residency miss: expert ids \[2, 3\]"):
        backend.validate_routes()


def test_slot_batch_submits_all_owner_regions_once(monkeypatch):
    import ttnn
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend.mesh = object()
    backend.slot_ids = [[None] * 32 for _ in range(4)]
    backend.buffers = {"w2": object()}
    backend.weight_shapes = {"w2": (8, 1, 32, 1, 32, 32)}
    backend._poisoned = False
    backend._lock = threading.RLock()
    calls = []
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(backend, "_publish_table", lambda: None)

    def batch(tensors, payloads, coords, offsets, cq_id=0):
        calls.append((tensors, payloads, coords, offsets))

    def forbidden_serial(*args):
        raise AssertionError("individual blocking writes serialize owners")

    monkeypatch.setattr(ttnn._ttnn.tensor, "experimental_write_device_regions", batch, raising=False)
    monkeypatch.setattr(ttnn._ttnn.tensor, "experimental_write_device_region", forbidden_serial)
    pages = {"w2": bytes(8 * 576)}
    backend.set_slots([(0, 0, 1, pages), (1, 0, 97, pages)])
    assert len(calls) == 1
    tensors, payloads, coords, offsets = calls[0]
    assert len(tensors) == len(payloads) == len(coords) == len(offsets) == 16
    assert [len(payload) for payload in payloads] == [576] * 16


def test_concurrent_slot_transactions_do_not_interleave(monkeypatch):
    import ttnn
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend.mesh = object()
    backend.slot_ids = [[None] * 32 for _ in range(4)]
    backend.buffers = {"w2": object()}
    backend.weight_shapes = {"w2": (8, 1, 32, 1, 32, 32)}
    backend._poisoned = False
    backend._lock = threading.RLock()
    writing = threading.Event()
    release = threading.Event()
    second_started = threading.Event()
    events, errors = [], []
    monkeypatch.setattr(ttnn, "synchronize_device", lambda mesh: None)
    monkeypatch.setattr(backend, "_publish_table", lambda: events.append(tuple(backend.slot_ids[0][:2])))

    def batch(tensors, payloads, coords, offsets, cq_id=0):
        value = int(payloads[0][0])
        events.append(value)
        if value == 1:
            writing.set()
            assert release.wait(5)

    monkeypatch.setattr(ttnn._ttnn.tensor, "experimental_write_device_regions", batch, raising=False)

    def update(slot, expert):
        try:
            if slot == 1:
                second_started.set()
            backend.set_slots([(0, slot, expert, {"w2": bytes([expert]) * (8 * 576)})])
        except Exception as error:
            errors.append(error)

    first = threading.Thread(target=update, args=(0, 1))
    second = threading.Thread(target=update, args=(1, 2))
    first.start()
    try:
        assert writing.wait(5)
        second.start()
        assert second_started.wait(5)
        acquired = backend._lock.acquire(blocking=False)
        if acquired:
            backend._lock.release()
        assert not acquired, "transaction lock must remain held during native writes"
    finally:
        release.set()
        first.join(5)
        if second.ident is not None:
            second.join(5)
    assert not first.is_alive() and not second.is_alive()
    assert not errors
    assert events == [(None, None), 1, (1, None), (1, None), 2, (1, 2)]


def test_poisoned_forward_does_not_submit_router_work():
    from types import SimpleNamespace
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend._poisoned = True
    backend._lock = threading.RLock()
    calls = []

    def router_forward(value):
        calls.append(value)
        return None, None

    backend.router = SimpleNamespace(forward=router_forward)
    with pytest.raises(RuntimeError, match="slot update failed; rebuild backend before reuse"):
        backend.forward(object())
    assert not calls


def test_slot_mapping_supports_full_owner_capacity():
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import slot_mapping

    table = slot_mapping([list(range(96)), [], [], []])
    assert table[0, 58].item() == 58 << 8
    assert table[3, 95].item() == 95 << 8
    with pytest.raises(ValueError, match="96"):
        slot_mapping([[None] * 97, [], [], []])


def test_slot_write_above_32_uses_large_buffer_geometry(monkeypatch):
    import ttnn

    backend, events = _cpu_backend(monkeypatch)
    backend.slot_ids = [[None] * 58 for _ in range(4)]
    backend.weight_shapes = {"w2": (8, 1, 58, 1, 32, 32)}
    writes = []
    monkeypatch.setattr(
        ttnn._ttnn.tensor,
        "experimental_write_device_regions",
        lambda tensors, payloads, coords, offsets, cq_id: writes.append(offsets),
    )
    backend.set_slots([(0, 57, 57, {"w2": bytes(8 * 576)})])
    assert backend.slot_ids[0][57] == 57
    assert writes == [[(bank * 58 + 57) * 576 for bank in range(8)]]
