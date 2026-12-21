# SPDX-License-Identifier: Apache-2.0
from threading import Event

import pytest

from models.demos.blackhole.deepseek_v41.tt.moe_background_pager import BackgroundPager, BoundedPageSource


class Backend:
    def __init__(self):
        self.residency = ((0, 1), (96, 97), (192, 193), (288, 289))
        self.writes = []

    def set_slots(self, assignments, **kwargs):
        assert kwargs == dict(publish_membership=False, cq_id=1)
        slots = [list(ids) for ids in self.residency]
        for owner, slot, expert, pages in assignments:
            self.writes.append(expert)
            slots[owner][slot] = expert
        self.residency = tuple(tuple(ids) for ids in slots)


def test_demand_priority_dedup_and_protected_next():
    backend = Backend()
    with BackgroundPager({0: backend, 1: Backend()}, lambda l, e: {"x": bytes([e % 256])}) as pager:
        pager.set_protected(0, 1)
        predicted = pager.request(0, 2)
        first = pager.request(0, 3)
        assert first is pager.request(0, 3, demand=True)
        assert not predicted.done() and not first.done()
        pager.set_protected()
        first.result(timeout=2)
        predicted.result(timeout=2)
        assert backend.writes == [3, 2]
        assert pager.stats["deduplicated"] == 1


def test_wait_for_inflight_read_and_publish_after_landed():
    backend = Backend()
    reading, finish = Event(), Event()

    def source(layer, expert):
        reading.set()
        assert finish.wait(2)
        return {"x": b"pages"}

    with BackgroundPager({0: backend}, source) as pager:
        future = pager.request(0, 2)
        assert reading.wait(2)
        assert future is pager.request(0, 2, demand=True)
        assert 2 not in backend.residency[0]
        finish.set()
        assert future.result(timeout=2)
        assert backend.writes == [2]


def test_coherent_required_group_and_capacity():
    backend = Backend()
    with BackgroundPager({0: backend}, lambda l, e: {"x": b"pages"}) as pager:
        count, _ = pager.ensure_resident(0, [0, 2])
        assert count == 1 and set(backend.residency[0]) == {0, 2}
        with pytest.raises(ValueError):
            pager.ensure_resident(0, [0, 1, 2])


def test_failed_write_poison():
    backend = Backend()

    def fail(*args, **kwargs):
        raise OSError("failed")

    backend.set_slots = fail
    with BackgroundPager({0: backend}, lambda l, e: {"x": b"pages"}) as pager:
        with pytest.raises(OSError):
            pager.request(0, 2).result(timeout=2)
        with pytest.raises(RuntimeError, match="poisoned"):
            pager.request(0, 3)


def test_bounded_hot_source():
    calls = []

    def reader(layer, expert):
        calls.append(expert)
        return {"x": b"1234"}

    source = BoundedPageSource(reader, max_bytes=4)
    source(0, 1)
    source(0, 1)
    source(0, 2)
    source(0, 1)
    assert calls == [1, 2, 1] and source.retained_bytes == 4


def test_native_protection_race_retries_without_poison():
    backend = Backend()

    class Native:
        def __init__(self):
            self.calls = 0

        def is_protected(self, layer):
            return False

        def mutate(self, layer, write):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("native layer protected")
            return write()

    native = Native()
    with BackgroundPager({0: backend}, lambda l, e: {"x": b"page"}, native_state=native) as pager:
        assert pager.request(0, 2, demand=True).result(timeout=2)
        assert native.calls == 2 and pager.failure is None


def test_unrelated_dma_does_not_block_pacing():
    from threading import Thread

    entered, finish, protected = Event(), Event(), Event()
    backend = Backend()
    original = backend.set_slots

    def write(*args, **kwargs):
        entered.set()
        assert finish.wait(2)
        original(*args, **kwargs)

    backend.set_slots = write
    with BackgroundPager({0: backend, 1: Backend(), 2: Backend()}, lambda l, e: {"x": b"page"}) as pager:
        future = pager.request(0, 2)
        assert entered.wait(2)
        thread = Thread(target=lambda: (pager.set_protected(1, 2), protected.set()))
        thread.start()
        try:
            assert protected.wait(1), "unrelated DMA blocked pacing lock"
        finally:
            finish.set()
            thread.join()
        future.result(timeout=2)


def test_admitted_picks_remain_pinned_until_next_admission():
    backend = Backend()
    with BackgroundPager({0: backend}, lambda l, e: {"x": b"page"}) as pager:
        pager.ensure_resident(0, [0, 1])
        predicted = pager.request(0, 2)
        pager.set_protected(0)
        assert not predicted.done()
        assert set(backend.residency[0]) == {0, 1}
        pager.set_protected()
        count, _ = pager.ensure_resident(0, [0, 2])
        assert count == 1 and predicted.done()
        assert set(backend.residency[0]) == {0, 2}


def test_background_pager_uses_attached_transaction_wrapper():
    from threading import RLock
    from types import SimpleNamespace
    from models.demos.blackhole.deepseek_v41.tt.moe_token_driver import ResidencyTransactions
    from models.demos.blackhole.deepseek_v41.tests.test_moe_token_driver import HostState

    backend = Backend()
    backend._lock, backend._poisoned = RLock(), False
    original = backend.set_slots

    def guarded(*args, **kwargs):
        owner = backend._native_residency_owner
        if backend._native_residency_transaction is not owner:
            raise RuntimeError("attached backend writes require ResidencyTransactions.mutate")
        original(*args, **kwargs)

    backend.set_slots = guarded
    wrapper = ResidencyTransactions({0: backend}, native_module=SimpleNamespace(NativeMoEResidency=HostState))
    with pytest.raises(RuntimeError, match="attached"):
        backend.set_slots([])
    with BackgroundPager({0: backend}, lambda l, e: {"x": b"page"}, native_state=wrapper) as pager:
        assert pager.request(0, 2, demand=True).result(timeout=2)
        assert 2 in wrapper.native.mapping[0]
        assert backend._native_residency_transaction is None
    wrapper.close()


def test_expiry_exact_future_once_and_replacement_causality():
    from models.demos.blackhole.deepseek_v41.tt.moe_background_pager import PredictionExpired

    backend = Backend()
    with BackgroundPager({0: backend}, lambda l, e: {"x": b"pages"}) as pager:
        pager.set_protected(0)
        old = pager.request(0, 2)
        assert pager.expire_prediction(0, 2, old)
        assert not pager.expire_prediction(0, 2, old)
        with pytest.raises(PredictionExpired):
            old.result()
        replacement = pager.request(0, 2)
        assert replacement is not old
        assert not pager.expire_prediction(0, 2, old)
        assert not replacement.done()
        assert pager.expire_prediction(0, 2, replacement)
        assert pager.stats["expired_not_started"] == 2
        assert not backend.writes


def test_expiry_never_cancels_demand_promotion():
    with BackgroundPager({0: Backend()}, lambda l, e: {"x": b"pages"}) as pager:
        pager.set_protected(0)
        future = pager.request(0, 2)
        assert pager.request(0, 2, demand=True) is future
        assert not pager.expire_prediction(0, 2, future)
        pager.set_protected()
        assert future.result(timeout=2)
        assert pager.stats["expired_not_started"] == 0


@pytest.mark.parametrize("phase", ["source", "write"])
def test_expiry_never_cancels_reserved_source_io_or_write(phase):
    entered, release = Event(), Event()
    backend = Backend()
    original = backend.set_slots

    def source(layer, expert):
        if phase == "source":
            entered.set()
            assert release.wait(2)
        return {"x": b"pages"}

    def write(*args, **kwargs):
        if phase == "write":
            entered.set()
            assert release.wait(2)
        return original(*args, **kwargs)

    backend.set_slots = write
    with BackgroundPager({0: backend}, source) as pager:
        try:
            future = pager.request(0, 2)
            assert entered.wait(2)
            assert not pager.expire_prediction(0, 2, future)
        finally:
            release.set()
        assert future.result(timeout=2)
        assert backend.writes == [2]
