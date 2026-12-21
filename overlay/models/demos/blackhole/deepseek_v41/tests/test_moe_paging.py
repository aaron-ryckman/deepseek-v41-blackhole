"""Device-free residency policy checks."""

import pytest

from models.demos.blackhole.deepseek_v41.tt import moe_paging


def test_backend_adapter_forwards_explicit_dma_and_membership_option():
    calls = []

    class Backend:
        residency = [[0], [], [], []]

        def set_slots(self, assignments, **kwargs):
            calls.append((assignments, kwargs))

    pager = moe_paging.ExpertPager.from_backend(
        Backend(), lambda expert: b"page", transfer="dma", publish_membership=False
    )
    assert pager.ensure_resident([1])[0] == 1
    assert calls == [([(0, 0, 1, b"page")], {"transfer": "dma", "publish_membership": False})]


def test_backend_adapter_rejects_dma_without_batched_backend():
    class Backend:
        residency = [[0], [], [], []]

        def set_slot(self, *args):
            pytest.fail("legacy writer invoked")

    with pytest.raises(ValueError, match="batched backend"):
        moe_paging.ExpertPager.from_backend(Backend(), lambda expert: b"page", transfer="dma")


def test_transaction_keeps_required_hits_and_evicts_lru():
    writes = []
    policy = moe_paging.ExpertPager([[0, 1], [96, None], [], []], lambda e: e, writes.extend)
    assert policy.ensure_resident([[0, 96]])[0] == 0
    assert policy.ensure_resident([[2, 96]])[0] == 1
    assert policy.residency == [[0, 2], [96, None], [], []]
    assert writes == [(0, 1, 2, 2)]
    assert policy.ensure_resident([[2, 2]])[0] == 0


def test_capacity_rejected_before_loading_or_mutating():
    policy = moe_paging.ExpertPager([[0], [], [], []], lambda e: pytest.fail("loaded"), lambda a: None)
    with pytest.raises(ValueError, match="capacity"):
        policy.ensure_resident([[0, 1]])
    assert policy.residency[0] == [0]


def test_load_failure_leaves_policy_usable():
    def load(e):
        raise OSError("source unavailable")

    policy = moe_paging.ExpertPager([[0], [], [], []], load, lambda a: None)
    with pytest.raises(OSError):
        policy.ensure_resident([1])
    assert policy.ensure_resident([0])[0] == 0


def test_write_failure_poison_prevents_stale_mapping_use():
    def write(assignments):
        raise OSError("write failed")

    policy = moe_paging.ExpertPager([[0], [], [], []], lambda e: e, write)
    with pytest.raises(OSError):
        policy.ensure_resident([1])
    with pytest.raises(RuntimeError, match="poison"):
        policy.ensure_resident([0])


@pytest.mark.parametrize("picks", [[-1], [384], [1.5]])
def test_invalid_picks_rejected(picks):
    policy = moe_paging.ExpertPager([[0], [], [], []], lambda e: e, lambda a: None)
    with pytest.raises(ValueError):
        policy.ensure_resident(picks)


def test_invalid_residency_rejected():
    with pytest.raises(ValueError):
        moe_paging.ExpertPager([[96], [], [], []], lambda e: e, lambda a: None)


def test_page_store_reads_bank_major_slots_and_rejects_wrong_ring(tmp_path):
    import hashlib
    import json

    directory = tmp_path / "owner"
    directory.mkdir()
    payloads = {}
    for name in ("w0_w1", "w2"):
        payload = b"a" * 576 + b"b" * 576 + b"c" * 576 + b"d" * 576
        (directory / f"{name}.bin").write_bytes(payload)
        payloads[name] = {
            "shape": [2, 1, 2, 1, 32, 32],
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "identity": {"layer": 5, "die": 0, "ring_size": 2, "slots": [3, 7]},
                "payloads": payloads,
            }
        )
    )
    store = moe_paging.ExpertPageStore([directory], layer=5, ring_size=2)
    assert store(7)["w2"] == b"b" * 576 + b"d" * 576
    with pytest.raises(ValueError, match="identity"):
        moe_paging.ExpertPageStore(
            [directory], layer=5, ring_size=2, expected_identity={"converter_sha256": "different"}
        )
    with pytest.raises(ValueError, match="ring"):
        moe_paging.ExpertPageStore([directory], layer=5, ring_size=5)


def test_backend_adapter_batches_cards_and_updates_after_completion():
    class Backend:
        residency = [[None], [None], [], []]

        def set_slots(self, assignments):
            assert pager.residency == [[None], [None], [], []]
            assert assignments == [(0, 0, 2, b"2"), (1, 0, 97, b"97")]
            self.residency = [[2], [97], [], []]

    backend = Backend()
    pager = moe_paging.ExpertPager.from_backend(backend, lambda e: str(e).encode())
    misses, ms = pager.ensure_resident([[2, 97]])
    assert misses == 2 and ms >= 0
    assert pager.residency == backend.residency


def test_later_owner_capacity_failure_does_not_write_first_owner():
    pager = moe_paging.ExpertPager(
        [[0], [96], [], []], lambda e: pytest.fail("loaded"), lambda a: pytest.fail("written")
    )
    with pytest.raises(ValueError, match="capacity"):
        pager.ensure_resident([1, 96, 97])
    assert pager.residency == [[0], [96], [], []]


@pytest.mark.parametrize("expert", [True, -1.0])
def test_residency_rejects_noninteger_ids_and_sentinels(expert):
    with pytest.raises(ValueError, match="residency"):
        moe_paging.ExpertPager([[expert], [], [], []], lambda e: e, lambda a: None)


def test_concurrent_requests_preserve_both_experts_and_slot_contents():
    from threading import Event, Thread

    first_loading, second_started, second_loading = Event(), Event(), Event()
    device_slots = [None, None]
    errors = []

    def load(expert):
        if expert == 1:
            first_loading.set()
            assert second_started.wait(2)
            # An unprotected second transaction can now snapshot the same empty
            # slot. A serialized one waits until this transaction commits.
            second_loading.wait(0.3)
        else:
            second_loading.set()
        return bytes([expert])

    def write(assignments):
        for owner, slot, expert, pages in assignments:
            assert owner == 0 and pages == bytes([expert])
            device_slots[slot] = expert

    pager = moe_paging.ExpertPager([[None, None], [], [], []], load, write)

    def request(expert):
        if expert == 2:
            second_started.set()
        try:
            pager.ensure_resident([expert])
        except BaseException as error:
            errors.append(error)

    first, second = Thread(target=request, args=(1,)), Thread(target=request, args=(2,))
    first.start()
    assert first_loading.wait(2)
    second.start()
    first.join(2)
    second.join(2)
    assert not first.is_alive() and not second.is_alive()
    assert not errors
    assert set(device_slots) == {1, 2}
    assert pager.residency[0] == device_slots
    assert pager.ensure_resident([1, 2])[0] == 0


def test_write_failure_exposes_poisoned_state():
    def write(assignments):
        raise OSError("submission failed")

    pager = moe_paging.ExpertPager([[None], [], [], []], lambda e: e, write)
    assert not pager.poisoned
    with pytest.raises(OSError):
        pager.ensure_resident([1])
    assert pager.poisoned
    with pytest.raises(RuntimeError, match="poison"):
        pager.ensure_resident([1])


def test_page_store_retains_only_validated_snapshot_after_source_mutation(tmp_path, monkeypatch):
    import hashlib
    import json

    directory = tmp_path / "pages"
    directory.mkdir()
    payload = b"a" * 576 + b"b" * 576
    metadata = {"shape": [1, 1, 2, 1, 32, 32], "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    for name in ("w0_w1", "w2"):
        (directory / f"{name}.bin").write_bytes(payload)
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "identity": {"layer": 5, "die": 0, "ring_size": 1, "slots": [0, 1]},
                "payloads": {"w0_w1": metadata, "w2": metadata},
            }
        )
    )
    store = moe_paging.ExpertPageStore([directory], layer=5, ring_size=1, retain_experts={1})
    first = store(1)
    (directory / "w2.bin").write_bytes(b"x" * len(payload))
    with monkeypatch.context() as hot_path:
        hot_path.setattr(hashlib, "sha256", lambda *a, **kw: pytest.fail("hot path digested source"))
        hot_path.setattr(type(directory), "open", lambda *a, **kw: pytest.fail("hot path opened source"))
        assert store(1)["w2"] == b"b" * 576
        assert store(1)["w2"] is first["w2"]
    with pytest.raises(KeyError):
        store(0)
    with pytest.raises(ValueError, match="digest"):
        moe_paging.ExpertPageStore([directory], layer=5, ring_size=1, retain_experts={1})


def test_hit_keeps_residency_snapshot_and_updates_lru_before_next_miss():
    pager = moe_paging.ExpertPager([[0, 1], [], [], []], lambda e: e, lambda assignments: None)
    pager.ensure_resident([0])
    snapshot = pager.residency
    assert pager.ensure_resident([1, 1])[0] == 0
    assert pager.residency is snapshot
    assert pager.last_timings_ms["page_lookup"] == 0
    assert pager.last_timings_ms["apply"] == 0
    pager.ensure_resident([2])
    assert pager.residency[0] == [2, 1]


def test_store_close_releases_retained_pages_and_verified_fds_with_owner_alive(tmp_path):
    import os
    from models.demos.blackhole.deepseek_v41.tt.moe_paging import ExpertPageStore

    source = tmp_path / "payload"
    source.write_bytes(b"payload")
    handle = source.open("rb")
    store = ExpertPageStore.__new__(ExpertPageStore)
    store._closed = False
    store._experts = {0: {"w2": b"retained payload"}}
    store._verified_sources = [handle]
    descriptor = handle.fileno()
    store.close()
    store.close()
    assert store._closed and store._experts == {} and store._verified_sources == []
    with pytest.raises(OSError):
        os.fstat(descriptor)
    with pytest.raises(ValueError, match="closed"):
        store(0)


def test_large_capacity_preserves_hits_and_evicts_lru_above_slot_32():
    writes = []
    policy = moe_paging.ExpertPager([list(range(58)), [], [], []], lambda e: e, writes.extend)
    policy.ensure_resident(list(range(33)))
    policy.ensure_resident([58])
    assert writes == [(0, 33, 58, 58)]
    assert policy.residency[0][33] == 58


def test_capacity_cannot_exceed_owner_experts():
    with pytest.raises(ValueError, match="96"):
        moe_paging.ExpertPager([[None] * 97, [], [], []], lambda e: e, lambda a: None)
