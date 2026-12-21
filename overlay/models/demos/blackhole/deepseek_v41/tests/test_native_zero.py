"""Native causal segments use compiled trace entries, never callback trace dispatch."""

from types import SimpleNamespace as NS
import pytest


class NativeRunner:
    last_trace_replays = last_trace_completions = last_hits = last_miss_callbacks = last_host_callbacks = 0
    last_trace_wall_ns = []

    def __init__(self, state):
        self.entries = []

    def append_callback(self, callback):
        self.entries.append(callback)

    def append_trace(self, mesh, trace, cq_id=0):
        assert cq_id == 0
        self.entries.append(("native", trace))

    def run(self, pipeline_b=False):
        assert pipeline_b is False
        self.last_trace_replays = self.last_trace_completions = self.last_host_callbacks = 0
        self.last_trace_wall_ns = []
        for entry in self.entries:
            if callable(entry):
                self.last_host_callbacks += 1
                entry()
            else:
                self.last_trace_replays += 1
                entry[1]()
                self.last_trace_completions += 1
                self.last_trace_wall_ns.append(1000000)


def fake_plan():
    events = []

    class Pager:
        publication_mode = "rolling"

        def begin_token(self):
            events.append("begin")
            return {}

        def reserve_segment(self, touched, *, body_layers):
            events.append(("reserve", tuple(touched), tuple(body_layers)))
            return tuple(body_layers)

        def complete_segment(self, ticket):
            events.append(("complete", ticket))

        def abort_token(self, error):
            events.append(("abort", str(error)))

    specs = []
    for i in range(9):

        def trace(i=i):
            events.append(("compiled-trace", i))

        specs.append(dict(trace=trace, touched=[i, i + 1] if i < 8 else [i], bodies=[i]))
    plan = NS(
        drive=NS(mesh=object()),
        pager=Pager(),
        traces=[s["trace"] for s in specs],
        native_segment_specs=lambda: specs,
        begin_live=lambda stream: events.append(("begin-live", stream)) or {},
        prepare_source_group=lambda index: events.append(("prepare-current-source", index)) or 1.0,
        finish_live=lambda **kwargs: (events.append(("finish", kwargs)) or ("output", {"zero_stats": {}})),
        close=lambda: events.append("close-plan"),
    )
    return plan, events


def test_native_nine_segments_and_ten_callbacks_preserve_current_source_order():
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_native import NativeZeroPlan

    plan, events = fake_plan()
    wrapper = NativeZeroPlan(
        plan,
        num_command_queues=2,
        native_module=NS(NativeMoEResidency=lambda n: object(), NativeMoETokenRunner=NativeRunner),
        verify=lambda: None,
    )
    output, stats = wrapper.replay_live("current")
    assert output == "output"
    assert stats["native_runner"] is True and stats["native_runner_kind"] == "zero-causal-segments"
    assert stats["native_trace_replays"] == stats["native_trace_completions"] == 9
    assert stats["native_host_callbacks"] == 10 and stats["native_miss_callbacks"] == 0
    for i in range(8):
        assert (
            events.index(("compiled-trace", i))
            < events.index(("complete", (i,)))
            < events.index(("prepare-current-source", i))
            < events.index(("compiled-trace", i + 1))
        )
    assert events[-1][0] == "finish"
    assert events[-1][1]["already_completed"] is True
    wrapper.close()
    wrapper.close()
    assert events.count("close-plan") == 1


def test_missing_native_trace_api_refuses_without_public_replay_fallback():
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_native import NativeZeroPlan, native_zero_capabilities

    module = NS(NativeMoEResidency=lambda n: object(), NativeMoETokenRunner=NS(append_callback=lambda: None))
    assert native_zero_capabilities(module)["available"] is False
    with pytest.raises(RuntimeError, match="append_trace"):
        NativeZeroPlan(NS(), num_command_queues=2, native_module=module)


def test_native_completion_contract_failure_poison_does_not_release_segment():
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_native import NativeZeroPlan

    class Broken(NativeRunner):
        def run(self, pipeline_b=False):
            self.last_trace_completions = 0
            self.entries[0]()
            self.entries[2]()  # Pretend queued trace completed, but native counter did not advance.

    plan, events = fake_plan()
    wrapper = NativeZeroPlan(
        plan,
        num_command_queues=2,
        native_module=NS(NativeMoEResidency=lambda n: object(), NativeMoETokenRunner=Broken),
        verify=lambda: None,
    )
    with pytest.raises(RuntimeError, match="completion"):
        wrapper.replay_live("current")
    assert wrapper.poisoned and not any(e[0] == "complete" for e in events if isinstance(e, tuple))
    with pytest.raises(RuntimeError, match="poison"):
        wrapper.replay_live("later")
    wrapper.close()
