"""CPU-only checks for bounded lookup deadlines and captured prefix ordering."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace as NS

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.engram import EngramRowPrefetch


def test_first_layer_result_does_not_wait_for_later_layer():
    from models.demos.blackhole.deepseek_v41.tt.host_overlap import LayerLookup

    started, release = Event(), Event()

    def slow(ids):
        started.set()
        assert release.wait(3)
        return ids + 14

    pool = EngramRowPrefetch({1: NS(lookup=lambda ids: ids + 1), 14: NS(lookup=slow)})
    with ThreadPoolExecutor(max_workers=1) as executor:
        lookup = LayerLookup(executor, pool, lambda: {1: torch.tensor([1]), 14: torch.tensor([2])})
        try:
            assert started.wait(3)
            assert torch.equal(lookup.result(1)[0], torch.tensor([2]))
            assert not release.is_set()
            with pytest.raises(RuntimeError, match="already active"):
                with pool.batch({}):
                    pass
            release.set()
            assert torch.equal(lookup.result(14)[0], torch.tensor([16]))
        finally:
            release.set()
            lookup.close()
    pool.close()


def test_lookup_failure_drains_batch_and_permits_next_batch():
    from models.demos.blackhole.deepseek_v41.tt.host_overlap import LayerLookup

    finished = Event()

    def fail(ids):
        raise ValueError("failed row")

    def other(ids):
        finished.set()
        return ids

    pool = EngramRowPrefetch({1: NS(lookup=fail), 14: NS(lookup=other)})
    with ThreadPoolExecutor(max_workers=1) as executor:
        lookup = LayerLookup(executor, pool, lambda: {1: torch.tensor([1]), 14: torch.tensor([2])})
        with pytest.raises(ValueError, match="failed row"):
            lookup.result(1)
        with pytest.raises(ValueError, match="failed row"):
            lookup.close()
        assert finished.is_set()
        with pool.batch({14: torch.tensor([3])}) as batch:
            assert batch.result(14)[0].item() == 3
    pool.close()


def test_each_engram_prefix_starts_after_its_boundary(monkeypatch):
    import sys
    from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

    monkeypatch.setitem(sys.modules, "ttnn", NS())
    plan = RowPlan.__new__(RowPlan)
    plan.segment_layers = [[0], [1, 2], [3], [14, 15], [16]]
    plan.segment_source = [None] * 5
    plan.engram_segment, plan.engram_push, plan.engram_early = 1, True, False
    plan.engram_deadlines = True
    plan.engram_segments = {1: 1, 3: 14}
    plan.cards = None
    plan.sources = ()
    plan.embedded_streams = lambda: "embedding"
    plan.initial_pre = "pre"
    plan.store = {}
    plan.keep = lambda key, value: plan.store.setdefault(key, value)
    plan.hc_kernels = lambda: (None, None, None)
    seen = []
    plan.prefix = lambda layer, streams, previous: seen.append(layer) or NS(layer=layer)
    plan.body = lambda context: (f"streams{context.layer}", f"pre{context.layer}")
    plan.persist = lambda context: setattr(plan, "carried", context)
    # Layer 1 and layer 14 must not execute as the preceding trace's carried prefix.
    plan.segment(0)
    assert seen == [0]
    plan.segment(1)
    assert seen == [0, 1, 2, 3]
    plan.segment(2)
    assert seen == [0, 1, 2, 3]
    plan.segment(3)
    assert seen == [0, 1, 2, 3, 14, 15, 16]
    assert len([key for key in plan.store if isinstance(key, tuple) and key[0] == "engram_streams"]) == 2


@pytest.mark.parametrize("fail_layer", [None, 14])
def test_fused_dispatch_orders_each_upload_and_drains_on_failure(monkeypatch, fail_layer):
    import sys
    from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_native import NativeZeroPlan

    events = []
    plan = RowPlan.__new__(RowPlan)
    plan.drive = NS(_device_attribution=None)
    plan.engram_deadlines, plan.engram_push, plan.lookup_pipe, plan.engram_segment = True, True, True, 1
    plan.engram_segments = {1: 1, 3: 14}
    plan.engram_rows, plan.mesh = {1: "rows1", 14: "rows14"}, "mesh"
    plan._cq1_armed = False
    plan.budget = dict(engram_lookup_ms=0.0, engram_lookup_wait_ms=0.0, engram_write_ms=0.0)

    def result(layer):
        events.append(("lookup", layer))
        if layer == fail_layer:
            raise ValueError("failed deadline")
        return torch.zeros(1, 2, 1, 4), 1.0, 0.5

    plan._layer_lookup = NS(result=result, close=lambda: events.append("drain"))
    plan.write = lambda value, destination, cq_id: events.append(("upload", destination, cq_id))
    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        NS(
            execute_trace=lambda mesh, trace, **kw: events.append(("trace", trace)),
            record_event=lambda mesh, cq: events.append(("event", cq)) or cq,
            wait_for_event=lambda cq, event: events.append(("wait", cq, event)),
            event_synchronize=lambda event: events.append(("sync", event)),
            synchronize_device=lambda mesh, cq_id: events.append(("sync", cq_id)),
        ),
    )
    wrapper = NativeZeroPlan.__new__(NativeZeroPlan)
    wrapper.plan, wrapper.ticket = plan, None
    wrapper.pager = NS(publication_mode="fixed")
    wrapper.specs = [dict(trace=index, touched=[index], bodies=[index]) for index in range(5)]
    if fail_layer:
        with pytest.raises(ValueError, match="failed deadline"):
            wrapper._replay_fused()
        assert events.index(("sync", 0)) < events.index("drain")
    else:
        wrapper._replay_fused()
        for index, layer in plan.engram_segments.items():
            assert events.index(("trace", index - 1)) < events.index(("lookup", layer))
            assert events.index(("upload", f"rows{layer}", 1)) < events.index(("trace", index))
        assert events.count(("wait", 0, 1)) == 2
        assert events[-1] == "drain" and plan._layer_lookup is None


def test_prompt_epochs_keep_current_inputs_and_reuse_ahead_on_retry():
    from models.demos.blackhole.deepseek_v41.tt.host_overlap import PromptInputs

    started, release = Event(), Event()
    with ThreadPoolExecutor(max_workers=1) as executor:
        epochs = PromptInputs(executor)
        current = (0, (1, 2), 0)
        following = (2, (3, 4), 0)
        first, hit, _ = epochs.prepare(current, lambda: [1, 2])
        assert first == [1, 2] and not hit

        def build():
            started.set()
            assert release.wait(3)
            return [3, 4]

        epochs.stage(following, build)
        assert started.wait(3)
        epochs.stage(following, lambda: pytest.fail("duplicate epoch"))
        assert first == [1, 2]
        release.set()
        # A retry may rebuild its inputs while retaining the exact following epoch.
        assert epochs.prepare(current, lambda: [1, 2])[0] == first
        second, hit, _ = epochs.prepare(following, lambda: pytest.fail("missed staged epoch"))
        assert hit and second == [3, 4] and first == [1, 2]
        epochs.close()


def test_prompt_epoch_wrong_tokens_and_failed_worker_are_drained():
    from models.demos.blackhole.deepseek_v41.tt.host_overlap import PromptInputs

    with ThreadPoolExecutor(max_workers=1) as executor:
        epochs = PromptInputs(executor)
        epochs.stage((4, (3, 4), 0), lambda: [3, 4])
        value, hit, _ = epochs.prepare((4, (8, 9), 0), lambda: [8, 9])
        assert not hit and value == [8, 9]

        def fail():
            raise ValueError("failed preparation")

        epochs.stage((6, (1, 2), 0), fail)
        with pytest.raises(ValueError, match="failed preparation"):
            epochs.close()
        assert epochs.current is None and epochs.pending is None


def test_decode_prepare_failure_drains_submitted_engram_batch():
    from threading import Lock
    from models.demos.blackhole.deepseek_v41.tt.live_trace import LiveDecodeTrace

    events = []

    def fail(*args):
        raise ValueError("input copy failed")

    plan = NS(engram_deadlines=True, prepare_host=fail, drain_layer_lookup=lambda: events.append("drain"))
    trace = LiveDecodeTrace.__new__(LiveDecodeTrace)
    trace._lifecycle, trace.closed, trace.poisoned = Lock(), False, False
    trace.rows, trace.row_engines, trace.drive = 2, {}, NS(next_position=0)
    trace._prepare = lambda *args: 0.0
    trace.engine = NS(plan=plan)
    with pytest.raises(ValueError, match="input copy failed"):
        trace.step_rows([1, 2], 0)
    assert trace.poisoned and events == ["drain"]


def test_close_releases_traces_even_when_background_preparation_failed(monkeypatch):
    import sys
    from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

    events = []

    def fail():
        raise ValueError("background failed")

    plan = RowPlan.__new__(RowPlan)
    plan._prompt_inputs = NS(close=fail)
    plan._layer_lookup = None
    plan.ahead_pool = NS(shutdown=lambda **kw: events.append("shutdown"))
    plan.mesh, plan.traces, plan.draft_trace, plan.encoder_trace = None, ["trace"], None, None
    plan.store = {"buffer": object()}
    monkeypatch.setitem(sys.modules, "ttnn", NS(release_trace=lambda *args: events.append("release")))
    with pytest.raises(ValueError, match="background failed"):
        plan.close()
    assert events == ["shutdown", "release"] and plan.store == {} and plan.traces == []
