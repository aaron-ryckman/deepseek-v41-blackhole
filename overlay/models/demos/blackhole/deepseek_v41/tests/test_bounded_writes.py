"""Device-free payload and lifetime checks for opt-in bounded draft writes."""

from types import SimpleNamespace as NS

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.dspark_trace import DeviceDraft


def test_lru_evicts_before_building_and_bounds_retained_payload():
    from models.demos.blackhole.deepseek_v41.tt.host_overlap import BoundedHostCache

    cache = BoundedHostCache(12, max_entries=2)
    assert cache.get("a", 6, lambda: "A") == "A"
    assert cache.get("b", 6, lambda: "B") == "B"
    assert cache.get("a", 6, lambda: pytest.fail("cache miss")) == "A"

    def build():
        assert cache.bytes == 6 and len(cache.entries) == 1
        return "C"

    assert cache.get("c", 6, build) == "C"
    assert list(cache.entries) == ["a", "c"] and cache.bytes == 12
    assert cache.get("large", 99, lambda: "uncached") == "uncached"
    assert cache.bytes == 12 and len(cache.entries) == 2


def make_draft(monkeypatch, skip_keep):
    from models.demos.blackhole.deepseek_v41.tt.host_overlap import BoundedHostCache

    draft = DeviceDraft.__new__(DeviceDraft)
    draft.config = NS(ring_size=160, head_dim=64, window_size=128, local_heads=2)
    draft.commit_rows, draft.mesh, draft.queued = 9, None, []
    draft._bounded_writes = BoundedHostCache(64 * 1024 * 1024)
    draft._commit_keep_dead = skip_keep
    draft.blocks = [NS(attention=NS(_keep_dead=skip_keep)) for _ in range(3)]
    for name in ("commit_select", "commit_keep", "select", "keep", "mask"):
        setattr(draft, name, NS(padded_shape=(1, 1, 160, 64)))
    draft._cache_host = lambda value, like: value.clone()
    monkeypatch.setenv("QWEN38_DS41_BOUNDED_WRITES", "1")
    return draft


@pytest.mark.parametrize("skip_keep", [False, True])
def test_nine_row_commit_and_geometry_cache_equal_serial_at_wrap_and_short_window(monkeypatch, skip_keep):
    from models.demos.blackhole.deepseek_v41.tt.row_plan import ring_write_operands
    from models.demos.blackhole.deepseek_v41.tt.dspark_trace import DRAFT_ROWS

    draft = make_draft(monkeypatch, skip_keep)
    for queued in ([], [(1, 0)], [(9, 159)], [(2, 5), (4, 158)], [(0, 31)]):
        draft.queued = list(queued)
        original = draft._commit_operands()
        for _ in range(2):
            draft.queued = list(queued)
            actual = draft._bounded_commit()
            assert not draft.queued
            assert torch.equal(actual[0], original[0])
            assert (actual[1] is None) == skip_keep
            if not skip_keep:
                assert torch.equal(actual[1], original[1])
    for position in (0, 1, 126, 127, 158, 159, 160, 319):
        select, keep = ring_write_operands(position + 1, DRAFT_ROWS, 160, 64)
        for _ in range(2):
            actual = draft._bounded_geometry(position)
            assert torch.equal(actual[0], select)
            assert torch.equal(actual[2], draft._mask_value(position))
            assert (actual[1] is None) == skip_keep
            if not skip_keep:
                assert torch.equal(actual[1], keep)
    assert draft._bounded_writes.hits > 0 and draft._bounded_writes.bytes <= draft._bounded_writes.limit


def test_keep_uploads_require_all_consumers_proven_dead_and_never_drop_prompt_absorb(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

    plan = RowPlan.__new__(RowPlan)
    plan.frozen, plan.prefill, plan.device_draft = True, False, None
    plan.attentions = [NS(_keep_dead=True), NS(_keep_dead=True)]
    monkeypatch.delenv("QWEN38_DS41_BOUNDED_WRITES", raising=False)
    assert plan.needs_keep_upload()
    monkeypatch.setenv("QWEN38_DS41_BOUNDED_WRITES", "1")
    assert not plan.needs_keep_upload()
    plan.attentions[1]._keep_dead = False
    assert plan.needs_keep_upload()
    plan.attentions[1]._keep_dead = True
    plan.prefill, plan.device_draft = True, object()
    assert plan.needs_keep_upload()
    plan.device_draft, plan.frozen = None, False
    assert plan.needs_keep_upload()


@pytest.mark.parametrize("enabled", [False, True])
def test_install_preserves_legacy_nine_row_skip_off_and_is_lazy_on(monkeypatch, enabled):
    draft = DeviceDraft.__new__(DeviceDraft)
    draft.config, draft.commit_rows = NS(ring_size=160), 9
    draft._write_cache = draft._bounded_writes = None
    monkeypatch.setenv("QWEN38_DS41_WRITE_CACHE", "1")
    monkeypatch.setenv("QWEN38_DS41_BOUNDED_WRITES", "1" if enabled else "0")
    draft._cache_host = lambda *a: pytest.fail("eager tilization")
    draft._install_write_cache()
    assert draft._write_cache is None
    if enabled:
        assert draft._bounded_writes.bytes == 0 and len(draft._bounded_writes.entries) == 0
        assert draft._bounded_writes.limit == 128 * 1024 * 1024
    else:
        assert draft._bounded_writes is None
