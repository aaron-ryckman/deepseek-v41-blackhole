"""Resident-only replay scheduling, current state, and release contracts."""

from types import SimpleNamespace as NS

import pytest

from models.demos.blackhole.deepseek_v41.tt.zero_stall_trace import partition_sources, replay_groups, validate_routes
from models.demos.blackhole.deepseek_v41.tt.live_trace import LiveDecodeTrace


@pytest.mark.parametrize("first_source", [0, 1])
def test_eight_current_source_boundaries_need_only_nine_causal_segments(first_source):
    sources = list(range(first_source, 40, 5))
    stages = [dict(layer=i, source=i in sources, compressed_live=i >= first_source) for i in range(40)]
    groups = partition_sources(stages)
    source_groups = [group for group in groups if group[0]["source"]]
    initial = groups[0] if not groups[0][0]["source"] else []
    events, projected, prepared = [], {}, {}
    state = dict(token=1, hidden=100, next_layer=0, dispatches=0)

    def prefix(layer):
        assert state["next_layer"] == layer
        projected[layer] = (state["token"], state["hidden"])
        events.append(("project", layer))

    def body(group):
        for stage in group:
            layer = stage["layer"]
            assert state["next_layer"] == layer
            if stage["compressed_live"]:
                assert prepared[layer][0] == state["token"]
            state["hidden"] += layer + 1
            state["next_layer"] += 1
            events.append(("compute", layer))

    def initial_segment():
        body(initial)
        prefix(sources[0])

    def segment(index):
        body(source_groups[index])
        if index + 1 < len(source_groups):
            prefix(sources[index + 1])
        else:
            events.append(("head-and-route-batch", 40))

    for index, group in enumerate(source_groups):
        group[0]["body_trace"] = lambda index=index: segment(index)

    def execute(trace):
        state["dispatches"] += 1
        trace()

    def prepare(stage):
        source = max(layer for layer in sources if layer <= stage["layer"])
        assert projected[source][0] == state["token"]
        prepared[stage["layer"]] = projected[source]
        events.append(("current-host", stage["layer"]))

    for token in (1, 2):
        events.clear()
        state.update(token=token, hidden=token * 100, next_layer=0, dispatches=0)
        result = replay_groups(
            source_groups,
            initial_trace=initial_segment,
            execute=execute,
            prepare=prepare,
            finish=lambda host, dispatch: (host, dispatch),
        )
        assert all(value >= 0 for value in result)
        assert state["dispatches"] == 9 and state["next_layer"] == 40
        assert state["hidden"] == token * 100 + sum(range(1, 41))
        assert [kind for kind, _ in events].count("project") == 8
        assert events[-1] == ("head-and-route-batch", 40)
        for source in sources:
            if source:
                assert events.index(("compute", source - 1)) < events.index(("project", source))
            assert (
                events.index(("project", source))
                < events.index(("current-host", source))
                < events.index(("compute", source))
            )
        assert not any(kind in ("admit", "read-route") for kind, _ in events)


def test_window_prefix_and_invalid_empty_partition():
    groups = partition_sources([dict(source=False), dict(source=False), dict(source=True)])
    assert list(map(len, groups)) == [2, 1]
    with pytest.raises(ValueError, match="backbone"):
        partition_sources([])


def test_batch_routes_checks_residency_and_true_substitutions():
    backends = [NS(residency=[list(range(6)), [], [], []])]
    assert validate_routes([list(range(6))], [[0, 1, 2, 3, 20, 21]], backends) == 2
    with pytest.raises(RuntimeError, match="inactive"):
        validate_routes([[0, 1, 2, 3, 4, 20]], [list(range(6))], backends)
    for bad in ([0] * 6, [0, 1, 2, 3, 4, 384], [0, 1]):
        with pytest.raises(ValueError, match="Invalid"):
            validate_routes([bad], [list(range(6))], backends)
    with pytest.raises(ValueError, match="Incomplete"):
        validate_routes([], [], backends)


def test_zero_requires_two_queues_and_native_requires_compiled_api(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import zero_stall_native

    drive = NS(live_generation_ready=True, zero_stall=True)
    with pytest.raises(ValueError, match="Zero-stall"):
        LiveDecodeTrace(drive, native=False, num_command_queues=1)
    monkeypatch.setattr(zero_stall_native, "native_zero_capabilities", lambda: {"available": False})
    with pytest.raises(RuntimeError, match="append_trace"):
        LiveDecodeTrace(drive, native=True, num_command_queues=2)
    monkeypatch.setattr(zero_stall_native, "native_zero_capabilities", lambda: {"available": True})
    trace = LiveDecodeTrace(drive, native=True, num_command_queues=2)
    assert trace.native is True


def lifecycle(monkeypatch):
    import sys
    from threading import RLock

    events = []
    backend = NS(residency=[[1], [], [], []], _lock=RLock())
    sync = NS(_lock=RLock(), _age={1: 0}, _required=set())
    drive = NS(
        live_generation_ready=True,
        zero_stall=True,
        zero_stall_pager_queue=1,
        next_position=3,
        model=NS(blocks=[NS(ffn=NS(backend=backend, pager=sync))]),
    )
    bias = NS(
        capture_paging=lambda d: events.append("snapshot-full") or "full",
        restore_paging=lambda d, state: events.append(("restore", state)),
        enable_zero_stall=lambda b: events.append("enable"),
        disable_zero_stall=lambda b: events.append("disable"),
    )

    class Pager:
        def __init__(self, d, cq_id):
            assert cq_id == 1
            events.append("reserve")

        def quiesce(self):
            events.append("quiesce")

        def close(self):
            events.append("drain-close")
            self.loads_completed = 9
            self._reported_loads = 6

    monkeypatch.setitem(sys.modules, "models.demos.blackhole.deepseek_v41.tt.serving_bias", bias)
    monkeypatch.setitem(
        sys.modules, "models.demos.blackhole.deepseek_v41.tt.zero_stall_pager", NS(ZeroStallPager=Pager)
    )
    return LiveDecodeTrace(drive, num_command_queues=2), events


def test_release_drains_releases_restores_then_disables(monkeypatch):
    runner, events = lifecycle(monkeypatch)
    runner._activate_zero()
    assert events == ["snapshot-full", "reserve", "enable"]
    runner.engine = NS(close=lambda: events.append("release-traces"))
    runner._release_captures()
    assert events[3:] == ["drain-close", "release-traces", ("restore", "full"), "disable"]
    assert runner.drive.last_zero_stall_pager_stats["loads_completed"] == 9
    assert runner.drive.last_zero_stall_pager_stats["drain_unreported_loads"] == 3
    assert runner._zero_pager is None and runner._zero_original is None
    runner.close()
    assert runner.closed


def test_reset_deactivates_before_eager_reset(monkeypatch):
    runner, events = lifecycle(monkeypatch)
    runner._activate_zero()
    runner.drive.reset_sequence = lambda: events.append("reset")
    runner.reset_sequence()
    assert events[-3:] == [("restore", "full"), "disable", "reset"]


def test_restore_failure_poison_refuses_eager_reuse(monkeypatch):
    import sys

    runner, events = lifecycle(monkeypatch)
    runner._activate_zero()

    def fail(*args):
        raise RuntimeError("physical restore failed")

    sys.modules["models.demos.blackhole.deepseek_v41.tt.serving_bias"].restore_paging = fail
    with pytest.raises(RuntimeError, match="physical restore"):
        runner.release_captures()
    assert runner.poisoned and "disable" not in events


@pytest.mark.parametrize("layer_count,sources,expected_traces", [(4, (0, 2), 3), (40, tuple(range(1, 40, 5)), 9)])
@pytest.mark.parametrize("rolling", [False, True])
def test_actual_engine_protocol_batches_routes_and_never_admits(
    monkeypatch, layer_count, sources, expected_traces, rolling
):
    import sys

    torch = pytest.importorskip("torch")
    from models.demos.blackhole.deepseek_v41.tt.zero_stall_trace import make_zero_stall_engine

    events, reads, capturing = [], [], [False]
    value = torch.ones(1, 1, 1, 6)

    class Attention:
        def __init__(self, layer):
            self.layer = layer

        def project_input(self, x):
            events.append(("project", self.layer))
            return x, x, x

        def prepare_live_state(self, x, qr):
            assert not capturing[0]
            assert (x is not None) == (self.layer in sources)
            events.append(("host", self.layer))

        def finish_attention(self, q, kv):
            events.append(("finish", self.layer))
            return q

    class Streaming:
        def __init__(self):
            picks = torch.arange(6).reshape(1, 1, 1, 6)
            self.backend = NS(
                router=NS(_zero_stall=True, _true_picks=picks.clone(), _picks=picks.clone()),
                residency=[list(range(6)), [], [], []],
            )

        def __call__(self, x, *, trace_safe=False):
            assert trace_safe
            events.append(("plan-safe", 0))
            return x

    class Fused:
        def plan_layer(self, layer, block, stream, pre):
            if hasattr(block.attention, "prepare_live_state"):
                block.attention.prepare_live_state(
                    stream if layer in sources else None, stream if layer in sources else None
                )
            self.plan_ffn(block, stream)
            return (
                dict(
                    layer=layer,
                    block=block,
                    attn_x=stream.clone(),
                    attn_output=stream.clone(),
                    output=stream.clone(),
                    ffn_pre=pre.clone(),
                    route_buffers={"_picks": block.ffn.backend.router._picks.clone()},
                ),
                stream,
                pre,
            )

        def phase(self, stage, name):
            events.append((name, stage["layer"]))

        def copy_inputs(self, stage, current, previous):
            events.append(("copy", stage["layer"]))

        def admit(self, *args, **kwargs):
            pytest.fail("Zero-stall engine must never admit inside a layer")

        def part_b(self, stage):
            events.append(("experts", stage["layer"]))

        def copy_head(self, *args):
            events.append(("head-copy", 0))

        def head(self):
            events.append(("head", 0))

        def capture(self, function):
            capturing[0] = True
            try:
                function()
            finally:
                capturing[0] = False
            self.traces.append(function)
            return function

        def close(self):
            self.traces.clear()

    class Pager:
        publication_mode = "rolling" if rolling else "boundary"

        def reserve_segment(self, touched, *, body_layers):
            assert not capturing[0]
            assert self.ticket is None
            self.ticket = (tuple(touched), tuple(body_layers))
            events.append(("reserve", self.ticket))
            return self.ticket

        def complete_segment(self, ticket):
            assert ticket is self.ticket and events[-1] == ("wait-cq", 0)
            events.append(("completed", ticket))
            self.ticket = None

        def token_residency(self):
            return [[list(range(6)), [], [], []]] * layer_count

        ticket = None

        def begin_token(self):
            events.append(("begin", 0))
            return dict(generation=1, boundary_ms=0.1)

        def end_token(self, *, true_picks, selected_picks):
            assert true_picks == selected_picks == [list(range(6))] * layer_count
            events.append(("end", 0))
            return dict(background_enqueued=3, loads_completed=12, publication_ms=0.25)

        def abort_token(self, error):
            events.append(("abort", 0))

    hc = NS(hc_backend="fused", pre=lambda x, previous: x)
    drive = NS(
        model=NS(
            initial_pre=value,
            head=lambda x: x,
            blocks=[
                NS(attention=Attention(i) if i >= sources[0] else NS(), ffn=Streaming(), attn_hc=hc, ffn_hc=hc)
                for i in range(layer_count)
            ],
        ),
        compressed_state=NS(kv_sources=(sources[0],), index_sources=sources, needs_inputs=lambda i: i in sources),
        mesh=None,
    )
    monkeypatch.setitem(
        sys.modules, "models.demos.blackhole.deepseek_v41.tt.drive", NS(FusedDecodeTrace=Fused, StreamingFFN=Streaming)
    )

    def read(x):
        reads.append(x)
        return x

    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        NS(
            clone=lambda x: x.clone(),
            concat=lambda rows, dim: torch.cat(rows, dim=dim),
            copy=lambda x, y: y.copy_(x),
            synchronize_device=lambda mesh, *, cq_id: events.append(("wait-cq", cq_id)),
            execute_trace=lambda mesh, trace, **kwargs: trace(),
            to_torch=read,
            get_device_tensors=lambda x: [x],
        ),
    )
    engine = make_zero_stall_engine(drive, value, Pager())
    assert len(engine.traces) == expected_traces
    assert [event for event in events if event[0] == "host"] == [("host", i) for i in range(sources[0], layer_count)]
    assert reads == []
    events.clear()
    _, stats = engine.replay_live(value)
    assert len(reads) == 1 and stats["traces"] == expected_traces
    assert stats["zero_stats"]["source_boundaries"] == len(sources)
    assert stats["zero_stats"]["segment_schedule"] == "initial-then-source-body-next-prefix"
    assert stats["zero_stats"]["trace_layout"] == "source-tail-fused"
    assert (
        events.index(("project", sources[0]))
        < events.index(("host", sources[0]))
        < events.index(("host", sources[0] + 1))
        < events.index(("finish", sources[0]))
    )
    assert (
        events.index(("experts", sources[1] - 1))
        < events.index(("project", sources[1]))
        < events.index(("host", sources[1]))
    )
    if rolling:
        reservations = [event[1] for event in events if event[0] == "reserve"]
        assert len(reservations) == expected_traces
        assert reservations[0] == (tuple(range(sources[0] + 1)), tuple(range(sources[0])))
        for index, (touched, bodies) in enumerate(reservations[1:]):
            following = sources[index + 1] if index + 1 < len(sources) else layer_count
            assert bodies == tuple(range(sources[index], following))
            assert touched == bodies + ((following,) if following < layer_count else ())
        assert events[-1] == ("end", 0)
    else:
        assert events[-3:] == [("head", 0), ("wait-cq", 0), ("end", 0)]
    assert stats["zero_stats"]["substitutions"] == 0
    assert stats["zero_stats"]["background_enqueued"] == 3
    assert stats["zero_stats"]["loads_completed"] == 12
    assert stats["zero_stats"]["publication_ms"] == 0.25
    # A current-source failure aborts the token; it cannot silently run old rows.
    drive.model.blocks[sources[0]].attention.prepare_live_state = lambda *args: (_ for _ in ()).throw(
        RuntimeError("source failure")
    )
    with pytest.raises(RuntimeError, match="source failure"):
        engine.replay_live(value)
    assert events[-1] == ("abort", 0)


def test_step_exposes_preparation_breakdown_without_misattributing_compressor():
    drive = NS(live_generation_ready=True, next_position=2, last_prepare_stats={"hash_ms": 4, "engram_lookup_ms": 7})
    drive.prepare_live = lambda token, position: token
    runner = LiveDecodeTrace(drive)
    runner.engine = NS(replay_live=lambda stream: (stream, dict(paging_ms=0, host_state_ms=3)))
    assert runner.step(5, 2) == 5
    assert runner.last_stats["prepare_stats"] == drive.last_prepare_stats
    assert runner.last_stats["host_state_ms"] == 3
    drive.last_prepare_stats["hash_ms"] = 99
    assert runner.last_stats["prepare_stats"]["hash_ms"] == 4


def test_native_refuses_inactive_slot_even_if_flag_was_changed():
    drive = NS(live_generation_ready=True, model=NS(blocks=[NS(ffn=NS(backend=NS(_zero_inactive_slots={0: 31})))]))
    with pytest.raises(ValueError, match="inactive slots"):
        LiveDecodeTrace(drive, native=True, num_command_queues=2)


def test_uncertain_close_retains_owner_and_refuses_repeated_restore(monkeypatch):
    runner, events = lifecycle(monkeypatch)
    runner._activate_zero()
    pager = runner._zero_pager

    def fail():
        events.append("uncertain-close")
        raise RuntimeError("uncertain write")

    pager.close = fail
    runner.engine = NS(close=lambda: events.append("release-traces"))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="uncertain write"):
            runner.close()
        assert runner._zero_pager is pager
        assert runner.engine is not None
    assert events.count("uncertain-close") == 2
    assert "release-traces" not in events and "disable" not in events
    assert not any(isinstance(event, tuple) and event[0] == "restore" for event in events)


@pytest.mark.parametrize(
    "state", [{"_zero_inactive_slots": {0: 31}}, {"_zero_inactive_slots": {}}, {"_poisoned": True}]
)
def test_direct_native_attachment_refuses_before_native_imports(monkeypatch, state):
    import sys
    from models.demos.blackhole.deepseek_v41.tt.live_native import NativeLivePlan

    monkeypatch.setitem(sys.modules, "ttnn", None)
    plan = NS(stages=[dict(block=NS(ffn=NS(backend=NS(**state))))])
    with pytest.raises(ValueError, match="inactive or poisoned"):
        NativeLivePlan(plan, num_command_queues=2)


@pytest.mark.parametrize("capacity", [32, 58])
def test_full_activation_snapshot_matches_active_policy_and_release_restores_full(monkeypatch, capacity):
    from threading import RLock
    from models.demos.blackhole.deepseek_v41.tt import serving_bias
    from models.demos.blackhole.deepseek_v41.tt.moe_paging import ExpertPager

    class Backend:
        transfer = "cq"
        _poisoned = False

        def __init__(self):
            self._lock = RLock()
            self.slot_ids = [[owner * 96 + slot for slot in range(capacity)] for owner in range(4)]

        @property
        def residency(self):
            return tuple(tuple(owner) for owner in self.slot_ids)

        def configure_inactive_slots(self, slots):
            self._zero_inactive_slots = list(slots)
            self._zero_staged = {}
            self._zero_token_running = False
            for owner, slot in enumerate(slots):
                self.slot_ids[owner][slot] = None

        def restore_residency(self, target, loader):
            self.slot_ids = [list(owner) for owner in target]

    backend = Backend()
    sync = ExpertPager(backend.residency, lambda expert: expert, lambda rows: None)
    required = {capacity - 1, capacity - 2, 96 + capacity - 1, 192 + capacity - 1, 288 + capacity - 1}
    sync._required = set(required)
    sync._age = {expert: (7 if expert in required else 2) for expert in sync._age}
    sync._clock = 7
    drive = NS(
        live_generation_ready=True,
        zero_stall=True,
        zero_stall_pager_queue=1,
        residency_bias=0.005,
        model=NS(blocks=[NS(ffn=NS(backend=backend, pager=sync))]),
    )
    monkeypatch.setattr(serving_bias, "enable_zero_stall", lambda backend: None)
    monkeypatch.setattr(serving_bias, "disable_zero_stall", lambda backend: None)
    original = serving_bias.capture_paging(drive)
    trace = LiveDecodeTrace(drive, num_command_queues=2)
    try:
        trace._activate_zero()
        active = {expert for owner in backend.residency for expert in owner if expert is not None}
        assert len(active) == 4 * (capacity - 1)
        assert set(sync._age) == active and sync._required == required <= active
        assert sync.residency == [list(owner) for owner in backend.residency]
        saved = serving_bias.capture_paging(drive)
        assert set(saved[0]["age"]) == active
        serving_bias.restore_paging(drive, saved)
    finally:
        trace.close()
    assert serving_bias.capture_paging(drive) == original
    assert all(len([expert for expert in owner if expert is not None]) == capacity for owner in backend.residency)
    assert sync._required == required


def test_active_policy_binding_refuses_lost_required_pick_without_partial_update():
    from threading import RLock

    def block(required):
        pager = NS(_lock=RLock(), _age={1: 2, 2: 3}, _required=set(required), residency=[[1, 2], [], [], []])
        backend = NS(_lock=RLock(), residency=[[None, 2], [], [], []])
        return NS(ffn=NS(pager=pager, backend=backend))

    blocks = [block([]), block([1])]
    trace = object.__new__(LiveDecodeTrace)
    trace.drive = NS(model=NS(blocks=blocks))
    with pytest.raises(ValueError, match="required picks"):
        trace._bind_active_zero_policy()
    assert all(block.ffn.pager._age == {1: 2, 2: 3} for block in blocks)
    assert all(block.ffn.pager.residency == [[1, 2], [], [], []] for block in blocks)
