"""Native live replay host policy and lifetime contracts."""

from threading import Condition
from types import SimpleNamespace as NS

import pytest

from models.demos.blackhole.deepseek_v41.tt.live_native import observe_token_routes, NativeLivePlan


def test_bulk_observation_is_causal_per_layer_and_preserves_required_hits():
    pager = NS(
        cv=Condition(),
        active=set(),
        pending={},
        failure=None,
        closed=False,
        required={},
        age={},
        clock=0,
        backends={0: NS(residency=[[1, 2], [], [], []]), 1: NS(residency=[[3, 4], [], [], []])},
    )
    observe_token_routes(pager, {0: [2, 1, 2], 1: [4]})
    assert pager.required == {0: {1, 2}, 1: {4}}
    assert pager.age[0, 1] == pager.age[0, 2] < pager.age[1, 4]
    observe_token_routes(pager, {0: [2], 1: [3]})
    assert pager.required == {0: {2}, 1: {3}}
    assert pager.age[0, 1] < pager.age[0, 2]


def test_bulk_observation_refuses_unknown_physical_route_and_poison():
    pager = NS(
        cv=Condition(),
        active=set(),
        pending={},
        failure=None,
        closed=False,
        required={},
        age={},
        clock=0,
        backends={0: NS(residency=[[1], [], [], []])},
    )
    with pytest.raises(RuntimeError, match="physical"):
        observe_token_routes(pager, {0: [2]})
    assert not pager.required and not pager.age
    pager.failure = ValueError("write failed")
    with pytest.raises(RuntimeError, match="poison"):
        observe_token_routes(pager, {0: [1]})


def test_native_plan_requires_two_queues_before_native_imports():
    with pytest.raises(ValueError, match="two command queues"):
        NativeLivePlan(NS(), num_command_queues=1)


def test_live_trace_native_mode_contract_and_serialization():
    from models.demos.blackhole.deepseek_v41.tt.live_trace import LiveDecodeTrace

    drive = NS(live_generation_ready=True, next_position=0, reset_sequence=lambda: None)
    with pytest.raises(ValueError, match="two command queues"):
        LiveDecodeTrace(drive, native=True)
    runner = LiveDecodeTrace(drive, native=True, num_command_queues=2)
    runner._lifecycle.acquire()
    try:
        for operation in (lambda: runner.step(1, 0), runner.reset_sequence, runner.close):
            with pytest.raises(RuntimeError, match="already running"):
                operation()
    finally:
        runner._lifecycle.release()
    assert not runner.poisoned


def test_native_replay_bulk_observes_real_picks_and_poison_on_failure():
    events = []

    class Host:
        def to_torch(self):
            return self

        def reshape(self, *args):
            return self

        def tolist(self):
            return [1] * 6

        def long(self):
            return self

    plan = NativeLivePlan.__new__(NativeLivePlan)
    plan.closed = plan.poisoned = False
    pager = NS(
        cv=Condition(),
        active=set(),
        pending={},
        closed=False,
        failure=None,
        required={},
        age={},
        clock=0,
        backends={0: NS(residency=[[1], [], [], []])},
    )
    native = NS(last_hits=1, last_miss_callbacks=0, last_host_callbacks=2)
    ffn = NS(last_picks=None)
    plan.plan = NS(stages=[dict(block=NS(ffn=ffn))], output="actual-output", traces=[1, 2])
    plan.views = [NS(backend=NS(layer_id=0), host_picks=Host())]
    plan.pager = pager
    plan.verify = lambda: events.append("verify")

    def run(**kwargs):
        assert kwargs == dict(pipeline_b=False)
        events.append("native A/read/admit/B")

    plan.runner = NS(run=run, native=native)
    output, stats = plan.replay_live("actual-token")
    assert output == "actual-output" and stats["native_hits"] == 1 and stats["misses"] == 0
    assert events == ["verify", "native A/read/admit/B"]
    assert pager.required == {0: {1}} and ffn.last_picks is not None
    plan.runner.run = lambda **kw: (_ for _ in ()).throw(RuntimeError("admission failed"))
    with pytest.raises(RuntimeError, match="admission failed"):
        plan.replay_live("token2")
    assert plan.poisoned
    with pytest.raises(RuntimeError, match="poisoned"):
        plan.replay_live("token3")


def test_native_before_layer_keeps_source_projection_before_actual_state(monkeypatch):
    import sys

    events = []
    monkeypatch.setitem(sys.modules, "ttnn", NS(execute_trace=lambda *a, **kw: events.append("P")))
    plan = NativeLivePlan.__new__(NativeLivePlan)
    attention = NS(prepare_live_state=lambda x, qr: events.append(("host", x, qr)))
    stage = dict(
        source=True,
        compressed_live=True,
        attn_x="actual-x",
        projection=["actual-qr"],
        p_trace=1,
        block=NS(attention=attention),
    )
    plan.plan = NS(
        stages=[stage],
        drive=NS(mesh="mesh", model=NS(initial_pre="pre")),
        copy_inputs=lambda *args: events.append("copy"),
    )
    plan.stream = "stream"
    plan.host_state_ms = 0
    plan.before_layer(0)
    assert events == ["copy", "P", ("host", "actual-x", "actual-qr")]
    events.clear()
    stage["source"] = False
    plan.before_layer(0)
    assert events == ["copy", ("host", None, None)]


def test_native_close_orders_runner_worker_residency_then_traces():
    events = []
    plan = NativeLivePlan.__new__(NativeLivePlan)
    plan.closed = False
    plan.views = []
    plan.runner = NS(close=lambda: events.append("runner"))
    plan.pager = NS(close=lambda: events.append("worker"))
    plan.residency = NS(close=lambda: events.append("residency"))
    plan.plan = NS(stages=[], close=lambda: events.append("traces"))
    plan.close()
    plan.close()
    assert events == ["runner", "worker", "residency", "traces"]


def test_real_worker_demand_completes_membership_publication_before_return():
    from threading import RLock
    from models.demos.blackhole.deepseek_v41.tt.moe_background_pager import BackgroundPager
    from models.demos.blackhole.deepseek_v41.tt.moe_token_driver import ResidencyTransactions

    events = []

    class State:
        def __init__(self, n):
            self.physical = {}
            self.protected = False

        def mutate(self, layer, write):
            events.append("transaction-begin")
            self.physical[layer] = write()
            events.append("physical-published")

        def is_protected(self, layer):
            return self.protected

    class Backend:
        _poisoned = False

        def __init__(self):
            self._lock = RLock()
            self.residency = [[1], [], [], []]

        def set_slots(self, assignments, **kwargs):
            assert kwargs == dict(publish_membership=False, cq_id=1)
            assert self._native_residency_transaction is state
            events.append("cq1-write")
            for owner, slot, expert, pages in assignments:
                self.residency[owner][slot] = expert

        def refresh_membership(self, *, cq_id):
            assert cq_id == 1
            events.append("membership-complete")

    backend = Backend()
    state = ResidencyTransactions({0: backend}, native_module=NS(NativeMoEResidency=State))
    pager = BackgroundPager(
        {0: backend},
        lambda layer, e: dict(page=b"real-bytes"),
        native_state=state,
        publication_hooks={0: lambda b, cq_id: b.refresh_membership(cq_id=cq_id)},
    )
    plan = NativeLivePlan.__new__(NativeLivePlan)
    plan.pager = pager
    plan.misses = 0
    plan.paging_ms = 0
    try:
        plan.demand(0, [2] * 6)
        events.append("demand-return-before-native-B")
        assert state.native.physical[0] == [2] and plan.misses == 1
        assert (
            events.index("cq1-write")
            < events.index("membership-complete")
            < events.index("demand-return-before-native-B")
        )
        assert events[-2:] == ["physical-published", "demand-return-before-native-B"]
    finally:
        pager.close()
        state.close()


def test_native_close_drops_callback_cycles_without_garbage_collection():
    import gc
    import weakref

    class Plan:
        stages = []

        def close(self):
            pass

    enabled = gc.isenabled()
    gc.disable()
    try:
        native = NativeLivePlan.__new__(NativeLivePlan)
        native.closed = False
        native.plan = Plan()
        plan_ref = weakref.ref(native.plan)
        view = NS(verify=native.verify)
        native.views = [view]
        native.runner = NS(servings=(view,), close=lambda: None)
        native.pager = NS(close=lambda: None)
        native.residency = NS(close=lambda: None)
        native.close()
        del view
        del native
        assert plan_ref() is None
    finally:
        if enabled:
            gc.enable()
