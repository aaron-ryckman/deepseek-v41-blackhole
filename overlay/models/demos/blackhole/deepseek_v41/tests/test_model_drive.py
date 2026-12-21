"""Host checks for model wiring, route admission and page retention."""

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.drive import logits_metrics


def test_logits_metrics_direction_and_equality():
    result = logits_metrics(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0]))
    assert result["pcc"] == 1.0
    assert result["token_equal"]
    assert result["reference_to_actual_kld"] == 0.0
    assert result["finite"]
    shifted = logits_metrics(torch.tensor([4.0, 2.0, 3.0]), torch.tensor([1.0, 2.0, 3.0]))
    assert not shifted["token_equal"]
    assert shifted["reference_to_actual_kld"] > 0


class FailingRouteBackend:
    """Minimal backend exercising the adapter's exception/lifetime contract."""

    layer_id = 17

    def __init__(self, error):
        self.error = error
        self._covered_pick_count = torch.tensor([6.0])

    def forward(self, x, trace_safe=True):
        raise self.error

    def validate_routes(self):
        raise self.error


def test_moe_adapter_adds_layer_to_route_miss_and_preserves_cause():
    from models.demos.blackhole.deepseek_v41.tt.drive import MoEFFN

    original = RuntimeError("oracle residency miss: expert ids [3, 199]")
    backend = FailingRouteBackend(original)
    adapter = MoEFFN(backend)
    for operation in (lambda: adapter(None), adapter.validate_routes):
        with pytest.raises(RuntimeError, match=r"MoE layer=17: oracle residency miss: expert ids \[3, 199\]") as caught:
            operation()
        assert caught.value.__cause__ is original
        assert caught.value is not original
        assert backend._covered_pick_count is None


@pytest.mark.parametrize("error", [RuntimeError("device execution failed"), ValueError("invalid dimensions")])
def test_moe_adapter_leaves_nonroute_exceptions_unchanged(error):
    from models.demos.blackhole.deepseek_v41.tt.drive import MoEFFN

    backend = FailingRouteBackend(error)
    adapter = MoEFFN(backend)
    for operation in (lambda: adapter(None), adapter.validate_routes):
        with pytest.raises(type(error)) as caught:
            operation()
        assert caught.value is error
        assert caught.value.__cause__ is None
        assert backend._covered_pick_count is None


def test_streaming_admission_pages_live_picks_before_validating():
    from models.demos.blackhole.deepseek_v41.tt.drive import StreamingFFN
    from models.demos.blackhole.deepseek_v41.tt.moe_paging import ExpertPager

    events = []
    current = [[0] + [None] * 31] + [[None] * 32 for _ in range(3)]
    live = torch.tensor([[2, 96, 192, 288, 1, 3]])

    class Router:
        def forward(self, x):
            events.append("router")
            return "weights", "device-picks"

        def route_readback(self):
            events.append("readback")
            return live

    class Backend:
        layer_id = 4
        router = Router()

        def validate_routes(self):
            events.append("validate")
            resident = {eid for owner in current for eid in owner}
            assert set(live.flatten().tolist()) <= resident
            return live

    def apply(assignments):
        events.append("page")
        for die, slot, eid, payload in assignments:
            assert payload == b"pages"
            current[die][slot] = eid

    pager = ExpertPager(current, lambda eid: b"pages", apply)
    adapter = StreamingFFN(Backend(), pager)
    assert adapter.route_and_admit(None) == ("weights", "device-picks")
    assert events == ["router", "readback", "page", "validate"]
    assert adapter.last_stats["misses"] == 6
    events.clear()
    adapter.route_and_admit(None)
    assert events == ["router", "readback", "validate"]
    assert adapter.last_stats["misses"] == 0


def test_canonical_page_discovery_rejects_partial_stale_and_ambiguous(tmp_path):
    import json

    from models.demos.blackhole.deepseek_v41.tt.streaming_support import canonical_page_directories

    shard = tmp_path / "source.safetensors"
    shard.write_bytes(b"source")
    stat = shard.stat()
    root = tmp_path / "store"
    expected = dict(ring_size=8, converter_sha256="converter")
    for owner in range(4):
        directory = root / "layer-02" / f"die-{owner}-full"
        directory.mkdir(parents=True)
        identity = dict(
            expected,
            layer=2,
            die=owner,
            slots=list(range(owner * 96, (owner + 1) * 96)),
            checkpoint_shards={shard.name: dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)},
        )
        (directory / "manifest.json").write_text(json.dumps(dict(identity=identity)))
    result = canonical_page_directories(root, 2, expected, tmp_path)
    assert len(result) == 4
    duplicate = root / "layer-02/die-0-duplicate"
    duplicate.mkdir()
    source = result[0] / "manifest.json"
    (duplicate / "manifest.json").write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="matches=2"):
        canonical_page_directories(root, 2, expected, tmp_path)
    data = json.loads(source.read_text())
    data["identity"]["slots"] = [0]
    (duplicate / "manifest.json").write_text(json.dumps(data))
    assert canonical_page_directories(root, 2, expected, tmp_path) == result
    shard.write_bytes(b"changed source")
    with pytest.raises(ValueError, match="matches=0"):
        canonical_page_directories(root, 2, expected, tmp_path)


def test_retained_source_preflight_counts_complete_store_once(tmp_path):
    import json

    from models.demos.blackhole.deepseek_v41.tt.streaming_support import retained_store_preflight

    for layer in range(40):
        for owner in range(4):
            path = tmp_path / f"layer-{layer:02d}" / f"die-{owner}-full" / "manifest.json"
            path.parent.mkdir(parents=True)
            path.write_text(
                json.dumps(
                    dict(
                        identity=dict(layer=layer, die=owner, slots=list(range(owner * 96, (owner + 1) * 96))),
                        payloads=dict(w0_w1=dict(bytes=100), w2=dict(bytes=50)),
                    )
                )
            )
    result = retained_store_preflight(tmp_path, available_bytes=25000, headroom_bytes=1000)
    assert result == dict(source_bytes=24000, available_bytes=25000, headroom_bytes=1000)
    fallback = retained_store_preflight(tmp_path, available_bytes=9000, headroom_bytes=1000, fallback_budget_bytes=6000)
    assert fallback["source_mode"] == "bounded-retained-file-fallback"
    assert fallback["cache_budget_bytes"] == 6000
    full = retained_store_preflight(tmp_path, available_bytes=25000, headroom_bytes=1000, fallback_budget_bytes=6000)
    assert full["source_mode"] == "all-384-retained"
    assert full["cache_budget_bytes"] == 24000
    forced_bounded = retained_store_preflight(
        tmp_path, available_bytes=25000, headroom_bytes=1000, fallback_budget_bytes=6000, mode="bounded"
    )
    assert forced_bounded["source_mode"] == "bounded-retained-file-fallback"
    assert forced_bounded["requested_mode"] == "bounded"
    assert forced_bounded["cache_budget_bytes"] == 6000
    forced_full = retained_store_preflight(
        tmp_path, available_bytes=25000, headroom_bytes=1000, fallback_budget_bytes=6000, mode="full"
    )
    assert forced_full["source_mode"] == "all-384-retained"
    with pytest.raises(MemoryError, match="complete retained"):
        retained_store_preflight(
            tmp_path, available_bytes=9000, headroom_bytes=1000, fallback_budget_bytes=6000, mode="full"
        )
    with pytest.raises(MemoryError, match="bounded"):
        retained_store_preflight(
            tmp_path, available_bytes=6999, headroom_bytes=1000, fallback_budget_bytes=6000, mode="bounded"
        )
    with pytest.raises(ValueError, match="Source cache mode"):
        retained_store_preflight(tmp_path, available_bytes=25000, fallback_budget_bytes=6000, mode="unknown")
    with pytest.raises(MemoryError, match="bounded"):
        retained_store_preflight(tmp_path, available_bytes=6999, headroom_bytes=1000, fallback_budget_bytes=6000)
    with pytest.raises(MemoryError, match="Insufficient"):
        retained_store_preflight(tmp_path, available_bytes=24999, headroom_bytes=1000)
    path.unlink()
    with pytest.raises(ValueError, match="all 40"):
        retained_store_preflight(tmp_path, available_bytes=25000, headroom_bytes=1000)


def test_bounded_source_pages_lru_immutable_payloads_and_complete_cold_fallback(tmp_path):
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import BoundedSourcePages

    for expert in range(384):
        (tmp_path / str(expert)).write_bytes(expert.to_bytes(2, "little") * 2)

    class Loader:
        calls = []
        last_load_timings_ms = dict(page_read=2.0, host_copy=1.0, digest_validation=0.0)

        def __call__(self, expert):
            self.calls.append(expert)
            self.last_payload = bytearray((tmp_path / str(expert)).read_bytes())
            return dict(w0_w1=self.last_payload[:2], w2=self.last_payload[2:])

    loader = Loader()
    cache = BoundedSourcePages(loader, 8)
    first = cache(1)
    cache(2)
    assert cache.resident_bytes == 8
    assert cache(1) == first
    assert cache.last_load_timings_ms == dict(page_read=0.0, host_copy=0.0, digest_validation=0.0)
    cache(3)
    assert list(cache.pages) == [1, 3]
    assert cache.evictions == 1
    cache(2)
    assert loader.calls == [1, 2, 3, 2]
    assert cache.last_load_timings_ms["page_read"] == 2.0
    assert cache.resident_bytes == 8
    first["w0_w1"] = b"changed"
    retained = cache(2)
    expected = retained.copy()
    retained["w2"] = b"changed"
    loader.last_payload[:] = b"xxxx"
    assert cache(2) == expected
    assert all(isinstance(value, bytes) for value in cache(2).values())
    for expert in range(384):
        pages = cache(expert)
        assert b"".join(pages.values()) == expert.to_bytes(2, "little") * 2
        assert cache.resident_bytes <= cache.budget_bytes
    oversized = BoundedSourcePages(loader, 3)
    assert oversized(383) == cache(383)
    assert oversized.resident_bytes == 0 and not oversized.pages
    assert oversized(383) == cache(383)
    assert oversized.misses == 2
    with pytest.raises(ValueError, match="nonnegative"):
        BoundedSourcePages(loader, -1)


def test_parallel_source_admission_is_bounded_exact_once_and_main_thread_identity(monkeypatch):
    import threading
    import time
    from types import SimpleNamespace

    from models.demos.blackhole.deepseek_v41.tt import moe_paging
    from models.demos.blackhole.deepseek_v41.tt import streaming_support as support

    main_thread = threading.get_ident()
    import builtins

    original_import = builtins.__import__

    def checked_import(name, *args, **kwargs):
        if threading.get_ident() != main_thread and name.startswith("ttnn"):
            raise AssertionError("Native module import in source-verification worker")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", checked_import)
    state = dict(active=0, maximum=0, calls=[], identities=0)
    lock = threading.Lock()
    identity = {"verified": True}

    def expected(weights, root):
        assert threading.get_ident() == main_thread
        state["identities"] += 1
        return identity

    def discover(root, layer, actual, checkpoint):
        assert threading.get_ident() == main_thread
        assert actual is identity
        return [layer]

    class Store:
        def __init__(self, directories, *, layer, ring_size, expected_identity, retain_experts=None):
            assert threading.get_ident() != main_thread
            assert expected_identity is identity and retain_experts is None
            with lock:
                state["active"] += 1
                state["maximum"] = max(state["maximum"], state["active"])
                state["calls"].append(layer)
            time.sleep(0.01)
            self.layer, self.open_timings_ms = layer, {"digest_validation": 1.0}
            with lock:
                state["active"] -= 1

    monkeypatch.setattr(support, "source_store_identity", expected)
    monkeypatch.setattr(support, "canonical_page_directories", discover)
    monkeypatch.setattr(moe_paging, "ExpertPageStore", Store)
    actual, stores = support.prepare_file_source_stores(SimpleNamespace(directory="checkpoint"), "root", 12, 3)
    assert actual is identity and state["identities"] == 1
    assert sorted(state["calls"]) == list(range(12))
    assert 1 < state["maximum"] <= 3 and state["active"] == 0
    assert [stores[layer].layer for layer in range(12)] == list(range(12))


def test_parallel_source_admission_waits_for_workers_and_propagates_failure(monkeypatch):
    import threading
    import time
    from types import SimpleNamespace

    from models.demos.blackhole.deepseek_v41.tt import moe_paging
    from models.demos.blackhole.deepseek_v41.tt import streaming_support as support

    active = []
    lock = threading.Lock()
    monkeypatch.setattr(support, "source_store_identity", lambda *args: {})
    monkeypatch.setattr(support, "canonical_page_directories", lambda root, layer, *args: [layer])

    class Store:
        def close(self):
            pass

        def __init__(self, directories, *, layer, **kwargs):
            with lock:
                active.append(layer)
            try:
                time.sleep(0.01)
                if layer == 0:
                    raise ValueError("payload digest mismatch")
                self.open_timings_ms = {}
            finally:
                with lock:
                    active.remove(layer)

    monkeypatch.setattr(moe_paging, "ExpertPageStore", Store)
    with pytest.raises(ValueError, match="payload digest mismatch"):
        support.prepare_file_source_stores(SimpleNamespace(directory="checkpoint"), "root", 12, 3)
    assert active == []
