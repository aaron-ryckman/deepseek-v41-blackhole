"""Live sequence contract tests without accelerator imports."""

import pytest

from models.demos.blackhole.deepseek_v41.server.device_engine import DeviceEngine


class Drive:
    live_generation_ready = True

    def __init__(self):
        self.reset_sequence()
        self.fail = False

    def reset_sequence(self):
        self.tokens = []

    @property
    def next_position(self):
        return len(self.tokens)

    def prepare_live(self, token, position):
        assert position == len(self.tokens)
        self.tokens.append(token)
        return token

    def eager(self, token):
        if self.fail:
            raise RuntimeError("execution failed")
        # History-sensitive recurrence, including EOS id 1.
        chosen = (sum(self.tokens) + len(self.tokens)) % 7
        return [float(index == chosen) for index in range(7)]

    def read(self, output):
        return output


def engine(capacity=32):
    return DeviceEngine(Drive(), capacity=capacity, vocab_size=7, synchronize=lambda: None)


def test_pending_is_consumed_once_and_empty_prefill_does_not_flush():
    owner = engine()
    owner.prefill([0])
    assert owner.decode_next() == 1  # EOS is logically consumed too.
    assert owner.logical_position == 2 and owner.drive.tokens == [0]
    owner.prefill([])
    assert owner.drive.tokens == [0]
    owner.prefill([2])
    assert owner.drive.tokens == [0, 1, 2]
    assert owner.position == owner.logical_position == 3
    token = owner.decode_next()
    assert token == 6
    assert owner.decode_next() == 6
    assert owner.drive.tokens == [0, 1, 2, 6]


def test_whole_prefill_and_decode_capacity_are_checked_before_mutation():
    owner = engine(capacity=3)
    owner.prefill([0])
    owner.decode_next()
    before = owner.drive.tokens[:]
    with pytest.raises(ValueError, match="capacity"):
        owner.prefill([2, 3])
    assert owner.drive.tokens == before and owner.pending == 1
    owner.prefill([2])
    with pytest.raises(ValueError, match="capacity"):
        owner.decode_next()
    assert owner.drive.tokens == [0, 1, 2] and not owner.poisoned
    with pytest.raises(ValueError, match="vocabulary"):
        owner.prefill([7])
    assert not owner.poisoned


def test_callback_cancellation_is_not_execution_poison_and_reset_discards_history():
    owner = engine()

    def cancel(event):
        if event["position"] == 1:
            raise OSError("cancel")

    with pytest.raises(OSError, match="cancel"):
        owner.prefill([2, 3, 4], on_event=cancel)
    assert owner.drive.tokens == [2] and not owner.poisoned
    owner.reset()
    assert owner.logical_position == 0 and owner.prediction is None
    owner.prefill([0])
    owner.decode_next()
    owner.reset()
    assert owner.pending is None and owner.drive.tokens == []


def test_execution_faults_poison_and_cannot_be_reset_into_reuse():
    owner = engine()
    owner.drive.fail = True
    with pytest.raises(RuntimeError, match="execution"):
        owner.prefill([2])
    assert owner.poisoned
    with pytest.raises(RuntimeError, match="poisoned"):
        owner.reset()


def test_nonfinite_output_and_sync_failure_poison_and_close_is_idempotent():
    owner = engine()
    owner.drive.read = lambda output: [float("nan")]
    with pytest.raises(ValueError):
        owner.prefill([0])
    assert owner.poisoned
    other = engine()

    def fail():
        raise RuntimeError("sync")

    other._synchronize = fail
    with pytest.raises(RuntimeError, match="sync"):
        other.prefill([0])
    assert other.poisoned
    closed = []
    other._close = lambda: closed.append(1)
    other.close()
    other.close()
    assert closed == [1]


def test_device_factory_refuses_unguarded_open_before_import(monkeypatch):
    from models.demos.blackhole.deepseek_v41.server.device_engine import build_device_engine

    monkeypatch.delenv("DS41_DEVICE_LEASE", raising=False)
    with pytest.raises(RuntimeError, match="guarded"):
        build_device_engine(None, vocab_size=7)


def test_position_drift_fails_closed():
    owner = engine()
    owner.drive.prepare_live = lambda token, position: token
    with pytest.raises(RuntimeError, match="position"):
        owner.prefill([0])
    assert owner.poisoned


def test_traced_adapter_preserves_pending_and_closes_trace_before_mesh():
    drive, order = Drive(), []

    class Trace:
        def step(self, token, position):
            order.append(("step", token, position))
            return drive.eager(drive.prepare_live(token, position))

        def reset_sequence(self):
            order.append("reset")
            drive.reset_sequence()

        def close(self):
            order.append("trace-close")

    owner = DeviceEngine(
        drive,
        capacity=32768,
        vocab_size=7,
        synchronize=lambda: None,
        trace=Trace(),
        close=lambda: order.append("mesh-close"),
    )
    owner.prefill([0])
    assert owner.decode_next() == 1
    owner.prefill([2])
    assert drive.tokens == [0, 1, 2]
    owner.close()
    assert order[-2:] == ["trace-close", "mesh-close"]


def test_adapter_refuses_context_beyond_drive_allocation():
    drive = Drive()
    drive.context_capacity = 8192
    with pytest.raises(ValueError, match="allocation"):
        DeviceEngine(drive, capacity=32768, vocab_size=7, synchronize=lambda: None)


class PhaseTrace:
    def __init__(self, drive):
        self.drive, self.events = drive, []
        self.poisoned = False
        self.fused = True
        self.fail_release = self.fail_restore = False

    def reset_sequence(self):
        self.drive.reset_sequence()

    def step(self, token, position):
        self.events.append(("decode", token, self.fused))
        return self.drive.eager(self.drive.prepare_live(token, position))

    def composed_prefill(self):
        from contextlib import contextmanager

        @contextmanager
        def context():
            self.events.append("release")
            if self.fail_release:
                self.poisoned = True
                raise RuntimeError("release failure")
            old = self.fused
            self.fused = False
            try:
                yield self.forward
            finally:
                self.fused = old
                self.events.append("restore")
                if self.fail_restore:
                    self.poisoned = True
                    raise RuntimeError("restore failure")

        return context()

    def forward(self, token, position):
        self.events.append(("prefill", token, self.fused))
        return self.drive.eager(self.drive.prepare_live(token, position))


def phase_engine(capacity=32):
    drive = Drive()
    trace = PhaseTrace(drive)
    return DeviceEngine(drive, capacity=capacity, vocab_size=7, synchronize=lambda: None, trace=trace)


def test_composed_prefill_flushes_pending_eos_before_releasing_old_trace():
    owner = phase_engine()
    owner.prefill([0])
    assert owner.decode_next() == 1
    owner.trace.events.clear()
    callbacks = []
    owner.prefill([2], on_event=lambda event: callbacks.append((dict(event), list(owner.trace.events))))
    assert callbacks[0][0]["pending"] and callbacks[0][1] == []
    assert owner.trace.events == [("decode", 1, True), "release", ("prefill", 2, False), "restore"]
    assert owner.drive.tokens == [0, 1, 2] and owner.trace.fused
    owner.trace.events.clear()
    owner.prefill([])
    assert owner.trace.events == []


def test_composed_prefill_cancel_restores_flags_without_owner_poison():
    owner = phase_engine()

    def cancel(event):
        if event["position"] == 1:
            raise OSError("cancel")

    with pytest.raises(OSError, match="cancel"):
        owner.prefill([2, 3], on_event=cancel)
    assert owner.drive.tokens == [2]
    assert owner.trace.fused and not owner.trace.poisoned and not owner.poisoned
    owner.reset()
    assert owner.drive.tokens == []


@pytest.mark.parametrize("failure", ["fail_release", "fail_restore"])
def test_composed_context_failure_poisons_owner(failure):
    owner = phase_engine()
    setattr(owner.trace, failure, True)
    with pytest.raises(RuntimeError, match="failure"):
        owner.prefill([2])
    assert owner.poisoned and owner.trace.poisoned


def test_composed_forward_failure_poison_and_precheck_before_context():
    owner = phase_engine(capacity=2)
    with pytest.raises(ValueError, match="capacity"):
        owner.prefill([1, 2, 3])
    with pytest.raises(ValueError, match="vocabulary"):
        owner.prefill([7])
    assert owner.trace.events == []
    owner.drive.fail = True
    with pytest.raises(RuntimeError, match="execution"):
        owner.prefill([2])
    assert owner.poisoned and owner.trace.fused


def test_pending_callback_cancel_precedes_old_trace_flush_and_phase_switch():
    owner = phase_engine()
    owner.prefill([0])
    owner.decode_next()
    owner.trace.events.clear()

    def cancel(event):
        assert event["pending"]
        raise OSError("cancel pending")

    with pytest.raises(OSError, match="cancel pending"):
        owner.prefill([2], on_event=cancel)
    assert owner.trace.events == [] and owner.pending == 1
    assert owner.drive.tokens == [0] and not owner.poisoned


def test_callback_cancel_with_failed_phase_cleanup_poisons_owner():
    owner = phase_engine()
    owner.trace.fail_restore = True

    def cancel(event):
        raise OSError("cancel")

    with pytest.raises(RuntimeError, match="restore failure"):
        owner.prefill([2], on_event=cancel)
    assert owner.poisoned and owner.trace.poisoned


def test_eager_decode_uses_composed_prefill_without_any_capture():
    from types import SimpleNamespace as NS
    from models.demos.blackhole.deepseek_v41.tt.live_trace import LiveDecodeTrace

    drive = Drive()
    hc = NS(fused_stages=True, hc_backend="fused")
    drive.model = NS(blocks=[NS(attn_hc=hc, ffn_hc=hc)])
    modes = []
    eager = drive.eager

    def observe(token):
        modes.append(hc.fused_stages)
        return eager(token)

    drive.eager = observe
    phase = LiveDecodeTrace(drive)
    owner = DeviceEngine(drive, capacity=32, vocab_size=7, synchronize=lambda: None, prefill_phase=phase)
    owner.prefill([0])
    assert modes == [False] and hc.fused_stages
    assert owner.decode_next() == 1
    owner.decode_next()  # Pending EOS forwards through eager decode with original modes.
    assert modes == [False, True]
    assert owner.trace is None and phase.engine is None and phase.capture_ms == 0
    owner.close()
    assert phase.closed


def test_ready_options_record_actual_per_boundary_hc_modes_without_mutating_requests():
    from types import SimpleNamespace as NS
    from models.demos.blackhole.deepseek_v41.server.device_engine import resolved_device_options

    requested = dict(decode_mode="native", serving_pieces=True)
    drive = NS(model=NS(blocks=[NS(attn_hc=NS(fused_stages=True), ffn_hc=NS(fused_stages=False)) for _ in range(40)]))
    result = resolved_device_options(drive, requested, "fused")
    assert result["requested_hc_stages"] == "fused"
    assert result["resolved_fused_hc_stages"] == [True, False] * 40
    assert result["decode_mode"] == "native" and result["serving_pieces"]
    assert requested == dict(decode_mode="native", serving_pieces=True)


@pytest.mark.parametrize("native", [None, 0, -1, True, 1048577, "1048576"])
def test_factory_rejects_invalid_native_context_before_device_import(tmp_path, monkeypatch, native):
    import json
    from types import SimpleNamespace
    from models.demos.blackhole.deepseek_v41.server.device_engine import build_device_engine

    monkeypatch.setenv("DS41_DEVICE_LEASE", "1")
    text = {} if native is None else {"max_position_embeddings": native}
    (tmp_path / "config.json").write_text(json.dumps({"text_config": text}))
    with pytest.raises(ValueError, match="checkpoint context"):
        build_device_engine(SimpleNamespace(checkpoint=tmp_path, allocated_context=1048576), vocab_size=7)


def test_factory_accepts_actual_nested_native_context_schema_before_store_check(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace
    from models.demos.blackhole.deepseek_v41.server.device_engine import build_device_engine

    monkeypatch.setenv("DS41_DEVICE_LEASE", "1")
    (tmp_path / "config.json").write_text(json.dumps({"text_config": {"max_position_embeddings": 1048576}}))
    args = SimpleNamespace(
        checkpoint=tmp_path, allocated_context=1048576, page_store_root=tmp_path, cache_root=tmp_path
    )
    with pytest.raises(ValueError, match="complete device expert page store"):
        build_device_engine(args, vocab_size=7)
    args.allocated_context = 1048577
    with pytest.raises(ValueError, match="context capacity"):
        build_device_engine(args, vocab_size=7)


def test_page_store_ready_uses_admission_identity_and_actual_helper_bytes(tmp_path, monkeypatch):
    import hashlib
    import json
    from models.demos.blackhole.deepseek_v41.server.device_engine import page_store_provenance
    from models.demos.blackhole.deepseek_v41.tt import streaming_support

    helper = tmp_path / "helper.so"
    helper.write_bytes(b"qualified")
    (tmp_path / "FULL-STORE-READY").write_text(json.dumps(dict(helper_file="helper.so")))
    identity = dict(weight_rounding="bf4-dither", converter_sha256="admitted")
    weights = object()

    def admitted(actual_weights, root):
        assert actual_weights is weights and root == tmp_path.resolve()
        return identity

    monkeypatch.setattr(streaming_support, "source_store_identity", admitted)
    ready = page_store_provenance(weights, tmp_path)
    assert ready == dict(
        page_store_root=str(tmp_path.resolve()),
        identity=identity,
        helper=dict(file="helper.so", sha256=hashlib.sha256(b"qualified").hexdigest()),
    )


def test_close_drains_trace_then_releases_all_loaders_before_mesh_once():
    from types import SimpleNamespace

    events = []
    owner = engine()

    class Loader:
        def __init__(self):
            self.retained = [b"snapshot"]

        def close(self):
            events.append("loader")
            self.retained.clear()

    loader = Loader()
    block = SimpleNamespace(ffn=SimpleNamespace(pager=SimpleNamespace(loader=loader)))
    owner.drive.model = SimpleNamespace(blocks=[block, block])
    owner.trace = SimpleNamespace(close=lambda: events.append("drained"))
    owner._close = lambda: events.append("mesh")
    owner.close()
    owner.close()
    assert events == ["drained", "loader", "mesh"]
    assert loader.retained == []


def test_loader_failure_attempts_remaining_loaders_and_mesh_after_worker_drain():
    from types import SimpleNamespace

    events = []
    owner = engine()

    def fail():
        events.append("failed-loader")
        raise OSError("close failed")

    loaders = [SimpleNamespace(close=fail), SimpleNamespace(close=lambda: events.append("other-loader"))]
    owner.drive.model = SimpleNamespace(
        blocks=[SimpleNamespace(ffn=SimpleNamespace(pager=SimpleNamespace(loader=x))) for x in loaders]
    )
    owner.trace = SimpleNamespace(close=lambda: events.append("drained"))
    owner._close = lambda: events.append("mesh")
    with pytest.raises(OSError, match="close failed"):
        owner.close()
    assert events == ["drained", "failed-loader", "other-loader", "mesh"]


def test_failed_worker_drain_keeps_source_owners_and_mesh_alive():
    from types import SimpleNamespace

    events = []
    owner = engine()

    def fail():
        events.append("drain-failed")
        raise RuntimeError("worker uncertain")

    owner.trace = SimpleNamespace(close=fail)
    owner.drive.model = SimpleNamespace(
        blocks=[
            SimpleNamespace(
                ffn=SimpleNamespace(
                    pager=SimpleNamespace(loader=SimpleNamespace(close=lambda: events.append("FORBIDDEN-loader")))
                )
            )
        ]
    )
    owner._close = lambda: events.append("FORBIDDEN-mesh")
    with pytest.raises(RuntimeError, match="worker uncertain"):
        owner.close()
    assert events == ["drain-failed"]


def test_bfp2_ready_provenance_requires_no_bfp4_helper(tmp_path, monkeypatch):
    import json
    from models.demos.blackhole.deepseek_v41.server.device_engine import page_store_provenance
    from models.demos.blackhole.deepseek_v41.tt import streaming_support

    identity = dict(weight_rounding="bf2", bfp2_sha256="admitted")
    (tmp_path / "FULL-STORE-READY").write_text(json.dumps(dict(identity=identity)))
    monkeypatch.setattr(streaming_support, "source_store_identity", lambda *args: identity)
    assert page_store_provenance(object(), tmp_path) == dict(page_store_root=str(tmp_path.resolve()), identity=identity)
