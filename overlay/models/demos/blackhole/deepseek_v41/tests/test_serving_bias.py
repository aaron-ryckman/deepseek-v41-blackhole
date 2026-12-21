"""Calibrated selection bias publication follows actual physical commits."""

import argparse
from threading import RLock
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tests.test_moe_streaming import mock_publication_runtime


def test_calibrated_install_is_exact_at_zero_and_initially_publishes_nonzero():
    from models.demos.blackhole.deepseek_v41.tt.serving_bias import install_serving_bias, CALIBRATED_TOP6_MEAN

    backend = NS(_lock=RLock(), _membership_current=True, _poisoned=False, residency=((0,), (), (), ()))
    with patch("models.demos.blackhole.deepseek_v41.tt.serving_bias._make_controller") as cls:
        install_serving_bias(backend, torch.zeros(384), 0)
        cls.assert_not_called()
        assert backend.residency_bias_metadata["epsilon"] == 0
        install_serving_bias(backend, torch.zeros(384), 0.005)
        assert cls.call_args.kwargs["calibrated_top6_mean"] == CALIBRATED_TOP6_MEAN
        cls.return_value.publish.assert_called_once_with(backend, cq_id=0)
        assert backend.residency_bias_metadata["scale_mode"] == "calibrated"


def test_bias_publication_runs_after_weights_and_membership_in_both_commit_paths(monkeypatch):
    mock_publication_runtime(monkeypatch, streaming=True)
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend._lock = RLock()
    backend._poisoned = False
    events = []
    backend._after_membership_commit = lambda *, cq_id: events.append(("bias", cq_id))

    def slots(*args, **kwargs):
        events.append(("weights-membership", kwargs.get("cq_id", 0)))

    backend._set_slots_locked = slots
    backend._publish_table = lambda **kwargs: events.append(("membership", kwargs.get("cq_id", 0)))
    backend.set_slots([], cq_id=0)
    assert events == [("weights-membership", 0), ("bias", 0)]
    events.clear()
    backend.set_slots([], publish_membership=False, cq_id=1)
    assert events == [("weights-membership", 1)]
    backend.refresh_membership(cq_id=1)
    assert events[-2:] == [("membership", 1), ("bias", 1)]


def test_failed_bias_publication_poison_prevents_replay(monkeypatch):
    mock_publication_runtime(monkeypatch, streaming=True)
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend._lock = RLock()
    backend._poisoned = False
    backend._publish_table = lambda **kwargs: None

    def failed(**kwargs):
        raise RuntimeError("publication failed")

    backend._after_membership_commit = failed
    with pytest.raises(RuntimeError, match="publication failed"):
        backend.refresh_membership(cq_id=1)
    assert backend._poisoned and not backend._membership_current


def test_model_options_default_to_exact_and_server_to_half_percent():
    from models.demos.blackhole.deepseek_v41.tools.run_live_pins import add_model_options, model_options

    p = argparse.ArgumentParser()
    add_model_options(p)
    assert model_options(p.parse_args([]))["residency_bias"] == 0
    assert model_options(p.parse_args(["--bias", ".005"]))["residency_bias"] == 0.005
    from models.demos.blackhole.deepseek_v41.server.main import parser

    assert parser().get_default("bias") == 0.005
    server_args = ["--checkpoint", "checkpoint", "--cache-root", "cache", "--engine", "device"]
    assert model_options(parser().parse_args(server_args))["engram_lock_mode"] == "auto"
    required = model_options(parser().parse_args(server_args + ["--lock-engram"]))
    assert required["lock_engram"] is True and required["engram_lock_mode"] is None
    assert model_options(parser().parse_args(server_args + ["--engram-lock-mode", "off"]))["engram_lock_mode"] == "off"
    with pytest.raises(SystemExit):
        p.parse_args(["--bias", "nan"])


def test_calibrated_publisher_requires_native_transaction_and_never_observes_scores(monkeypatch):
    ttnn = mock_publication_runtime(monkeypatch)
    from models.demos.blackhole.deepseek_v41.tt.moe_residency_bias import ResidencyBias
    from models.demos.blackhole.deepseek_v41.tt.serving_bias import CALIBRATED_TOP6_MEAN

    events = []
    owner = object()
    backend = NS(
        _lock=RLock(),
        router=NS(rows=1, bias="device-bias"),
        mesh="mesh",
        residency=((0,), (), (), ()),
        _native_residency_owner=owner,
    )
    bias = ResidencyBias(torch.zeros(384), epsilon=0.005, calibrated_top6_mean=CALIBRATED_TOP6_MEAN)
    with pytest.raises(RuntimeError, match="mutate"):
        bias.publish(backend, cq_id=1)
    backend._native_residency_transaction = owner
    monkeypatch.setattr(ttnn, "from_torch", lambda x, **kw: x)

    def copy(host, destination, **kw):
        assert destination == "device-bias" and kw["cq_id"] == 1
        assert float(host.flatten()[0]) == pytest.approx(0.005 * CALIBRATED_TOP6_MEAN)
        assert float(host.flatten()[1]) == 0
        events.append("copy")

    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy)
    monkeypatch.setattr(ttnn, "synchronize_device", lambda *a, **kw: events.append("complete"))
    bias.publish(backend, cq_id=1)
    assert events == ["copy", "complete"] and bias.last_publication["scale_mode"] == "calibrated"


def test_full_retention_refusal_reports_actual_budget_without_allocating(tmp_path):
    import json
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import retained_store_preflight

    for layer in range(40):
        for owner in range(4):
            p = tmp_path / f"layer-{layer:02d}" / f"die-{owner}-fixture"
            p.mkdir(parents=True)
            (p / "manifest.json").write_text(
                json.dumps(
                    dict(
                        identity=dict(layer=layer, die=owner, slots=list(range(owner * 96, (owner + 1) * 96))),
                        payloads=dict(w=dict(bytes=10)),
                    )
                )
            )
    with pytest.raises(
        MemoryError, match="source_bytes=1600 available_bytes=1601 headroom_bytes=32 required_bytes=1632"
    ):
        retained_store_preflight(tmp_path, available_bytes=1601, headroom_bytes=32, mode="full")


def test_resolved_bias_requires_uniform_actual_backend_policies():
    from models.demos.blackhole.deepseek_v41.tt.serving_bias import bias_provenance

    policies = [dict(epsilon=0.005) for _ in range(40)]
    drive = NS(
        residency_bias=0.005, model=NS(blocks=[NS(ffn=NS(backend=NS(residency_bias_metadata=p))) for p in policies])
    )
    assert bias_provenance(drive)["resolved_backend_count"] == 40
    policies[3]["epsilon"] = 0
    with pytest.raises(RuntimeError, match="nonuniform"):
        bias_provenance(drive)


@pytest.mark.parametrize("restored", [2, 3])
def test_physical_restore_reloads_changed_slots_preserves_none_and_publishes_last(restored, monkeypatch):
    mock_publication_runtime(monkeypatch, streaming=True)
    from models.demos.blackhole.deepseek_v41.tt.moe_streaming import DS41StreamingMoE

    backend = DS41StreamingMoE.__new__(DS41StreamingMoE)
    backend._lock = RLock()
    backend._poisoned = False
    backend.slot_ids = [[1, 2], [], [], []]
    backend.transfer = "cq"
    pages = {1: b"old-one", 2: b"old-two", 3: b"new-three"}
    physical = {(0, 0): pages[1], (0, 1): pages[2]}
    events = []

    def load(expert):
        events.append(("load", expert))
        return pages[expert]

    def write(assignments, **kwargs):
        assert kwargs["publish_membership"] is False
        from models.demos.blackhole.deepseek_v41.tt.moe_streaming import slot_mapping

        proposed = [list(slots) for slots in backend.slot_ids]
        for owner, slot, expert, payload in assignments:
            proposed[owner][slot] = expert
        slot_mapping(proposed)
        for owner, slot, expert, payload in assignments:
            physical[owner, slot] = payload
            backend.slot_ids[owner][slot] = expert
            events.append(("weight", expert))

    def publish(**kwargs):
        if kwargs.get("publish_membership") is False:
            events.append(("invalidate",))
            return
        assert physical[0, 0] == pages[restored] and backend.slot_ids == [[restored, None], [], [], []]
        events.append(("membership",))

    backend._set_slots_locked = write
    backend._publish_table = publish
    backend._after_membership_commit = lambda **kw: events.append(("bias",))
    backend.restore_residency([[restored, None], [], [], []], load)
    assert events == [("load", restored), ("invalidate",), ("weight", restored), ("membership",), ("bias",)]
    assert backend.slot_ids == [[restored, None], [], [], []]


def test_bias_physical_state_roundtrip_restores_pager_ages_and_mask():
    from models.demos.blackhole.deepseek_v41.tt.serving_bias import capture_paging, restore_paging

    backend = NS(_lock=RLock(), _poisoned=False, residency=[[1, None], [], [], []])
    pager = NS(_lock=RLock(), _poisoned=False, _age={1: 7}, _clock=9, loader=lambda e: bytes([e]))
    backend.restore_residency = lambda target, loader: setattr(backend, "residency", [list(x) for x in target])
    drive = NS(residency_bias=0.005, model=NS(blocks=[NS(ffn=NS(backend=backend, pager=pager))]))
    saved = capture_paging(drive)
    backend.residency = [[2, 3], [], [], []]
    pager._age = {2: 10, 3: 11}
    pager._clock = 11
    restore_paging(drive, saved)
    assert (
        backend.residency == pager.residency == [[1, None], [], [], []] and pager._age == {1: 0} and pager._clock == 0
    )
    with pytest.raises(ValueError, match="complete physical"):
        restore_paging(drive, None)


def test_capture_planning_restores_physical_selection_state_before_native_attachment(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import generation_state, live_trace, live_native
    from models.demos.blackhole.deepseek_v41.tt.serving_bias import capture_paging, restore_paging

    backend = NS(_lock=RLock(), _poisoned=False, residency=[[1, None], [], [], []])
    pager = NS(_lock=RLock(), _poisoned=False, _age={1: 4}, _clock=4, loader=lambda e: bytes([e]))
    backend.restore_residency = lambda target, loader: setattr(backend, "residency", [list(x) for x in target])
    drive = NS(
        residency_bias=0.005,
        model=NS(blocks=[NS(ffn=NS(backend=backend, pager=pager))]),
        prepare_live=lambda t, p: "stream",
    )
    monkeypatch.setattr(generation_state, "capture_drive", lambda d: capture_paging(d))
    monkeypatch.setattr(generation_state, "restore_drive", lambda d, s: restore_paging(d, s))

    def plan(*args):
        backend.residency = [[2, 3], [], [], []]
        pager._age = {2: 8, 3: 9}
        pager._clock = 9
        return NS(close=lambda: None)

    monkeypatch.setattr(live_trace, "_make_engine", plan)

    def attach(plan, **kwargs):
        assert backend.residency == [[1, None], [], [], []] and pager._age == {1: 0} and pager._clock == 0
        return plan

    monkeypatch.setattr(live_native, "NativeLivePlan", attach)
    trace = live_trace.LiveDecodeTrace.__new__(live_trace.LiveDecodeTrace)
    trace.drive = drive
    trace.native = True
    trace.rows = None
    trace.num_command_queues = 2
    trace._zero_pager = trace._zero_original = None
    trace._build(1, 0)
    assert backend.residency == [[1, None], [], [], []]


def test_native_attached_restore_updates_physical_native_and_both_pager_ages():
    from threading import Condition
    from models.demos.blackhole.deepseek_v41.tt.serving_bias import restore_paging

    events = []
    backend = NS(_poisoned=False, residency=[[2, None], [], [], []])
    pager = NS(_lock=RLock(), _age={2: 8}, _clock=8, loader=lambda e: bytes([e]))
    backend.restore_residency = lambda target, loader: (
        events.append("physical-membership-bias"),
        setattr(backend, "residency", [list(x) for x in target]),
    )
    bg = NS(cv=Condition(), active=set(), failure=None, pending={}, age={(0, 2): 8}, clock=8, required={0: {2}})

    def mutate(layer, write):
        events.append("native-lock")
        write()
        events.append("native-physical-published")

    drive = NS(
        residency_bias=0.005,
        _native_live_plan=NS(pager=bg, residency=NS(mutate=mutate)),
        model=NS(blocks=[NS(ffn=NS(backend=backend, pager=pager))]),
    )
    saved = [dict(residency=[[1, None], [], [], []], age={1: 3}, clock=5, required=[1])]
    restore_paging(drive, saved)
    assert events == ["native-lock", "physical-membership-bias", "native-physical-published"]
    assert pager._age == {1: 3} and pager._clock == 5 and pager.residency == [[1, None], [], [], []]
    assert bg.age == {(0, 1): 3} and bg.clock == 5 and bg.required == {0: {1}}
    saved[0]["required"] = [2]
    with pytest.raises(ValueError, match="required picks"):
        restore_paging(drive, saved)
    saved[0]["required"] = [1]
    saved[0]["clock"] = 5.0
    with pytest.raises(ValueError, match="ages"):
        restore_paging(drive, saved)


def test_real_sync_and_background_pagers_have_same_ties_and_future_evictions():
    from models.demos.blackhole.deepseek_v41.tt.moe_paging import ExpertPager
    from models.demos.blackhole.deepseek_v41.tt.moe_background_pager import BackgroundPager
    from models.demos.blackhole.deepseek_v41.tt.live_native import observe_token_routes
    from models.demos.blackhole.deepseek_v41.tt.serving_bias import capture_paging

    def backend(slots):
        value = NS(_lock=RLock(), _poisoned=False, slots=[list(x) for x in slots])
        type_ = type("Backend", (), {})
        obj = type_()
        obj._lock = RLock()
        obj._poisoned = False
        obj.slots = value.slots
        type_.residency = property(lambda self: tuple(tuple(x) for x in self.slots))

        def write(assignments, **kwargs):
            for owner, slot, expert, pages in assignments:
                obj.slots[owner][slot] = expert

        obj.set_slots = write
        return obj

    initial = [[[5, 2, 7], [], [], []], [[], [101, 102, 103], [], []]]
    eager_backends = {i: backend(slots) for i, slots in enumerate(initial)}
    native_backends = {i: backend(slots) for i, slots in enumerate(initial)}
    sync = {i: ExpertPager.from_backend(b, lambda expert: bytes([expert % 256])) for i, b in eager_backends.items()}
    old = {i: ExpertPager.from_backend(b, lambda expert: bytes([expert % 256])) for i, b in native_backends.items()}
    bg = BackgroundPager(native_backends, lambda layer, expert: bytes([expert % 256]))

    def drive(backends, pagers, native=None):
        return NS(
            residency_bias=0.005,
            _native_live_plan=native,
            model=NS(blocks=[NS(ffn=NS(backend=backends[i], pager=pagers[i])) for i in range(2)]),
        )

    eager = drive(eager_backends, sync)
    native = drive(native_backends, old, NS(pager=bg))
    try:
        for routes in ({0: [5, 2], 1: [101, 102]}, {0: [8], 1: [104]}, {0: [9], 1: [105]}):
            for layer, required in routes.items():
                sync[layer].ensure_resident(required)
                bg.ensure_resident(layer, required)
            observe_token_routes(bg, routes)
            assert capture_paging(eager) == capture_paging(native)
        # Equal-age row picks were opposite expert-id order in physical slots.
        # The future slot-order tie victim must remain the same in both engines.
        assert eager_backends[0].residency == native_backends[0].residency
    finally:
        bg.close()


def test_publication_and_seed_options_are_explicit():
    from models.demos.blackhole.deepseek_v41.tools.run_live_pins import add_model_options, model_options

    parser = argparse.ArgumentParser()
    add_model_options(parser)
    assert model_options(parser.parse_args([]))["zero_stall_publication_mode"] == "boundary"
    assert model_options(parser.parse_args(["--zero-stall"]))["zero_stall_publication_mode"] == "rolling"
    assert (
        model_options(
            parser.parse_args(
                ["--zero-stall", "--zero-stall-publication-mode", "boundary", "--zero-stall-pager-queue", "0"]
            )
        )["zero_stall_publication_mode"]
        == "boundary"
    )
    with pytest.raises(ValueError, match="CQ1"):
        model_options(parser.parse_args(["--zero-stall", "--zero-stall-pager-queue", "0"]))
    with pytest.raises(ValueError, match="both explicit"):
        model_options(parser.parse_args(["--residency-seed-profile", "code"]))
    options = model_options(
        parser.parse_args(["--residency-seed-profile", "code", "--residency-seed-root", "seed-root"])
    )
    assert options["residency_seed_profile"] == "code"
    assert options["residency_seed_root"] == "seed-root"
    assert options["lock_engram"] is False
    assert model_options(parser.parse_args(["--lock-engram"]))["lock_engram"] is True
