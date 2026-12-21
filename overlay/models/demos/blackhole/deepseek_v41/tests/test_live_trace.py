"""Live trace scheduling and transactional capture contracts."""

import pytest

from models.demos.blackhole.deepseek_v41.tt.live_trace import LiveDecodeTrace


class Drive:
    live_generation_ready = True
    next_position = 3

    def __init__(self):
        self.events = []

    def prepare_live(self, token, position):
        assert self.next_position == position
        self.events.append((token, position))
        self.next_position += 1
        return token

    def reset_sequence(self):
        self.next_position = 0
        self.events.clear()


class Engine:
    def __init__(self, drive):
        self.drive = drive
        self.closed = False

    def replay_live(self, stream):
        return stream * 10, dict(paging_ms=2.0, host_state_ms=1.0, misses=4)

    def close(self):
        self.closed = True


def test_lazy_capture_restores_prefix_then_prepares_once(monkeypatch):
    drive = Drive()
    runner = LiveDecodeTrace(drive)
    snapshots = []

    def build(token, position):
        snapshots.append((drive.next_position, list(drive.events)))
        # The builder itself restores the complete prefix after planning.
        runner.engine = Engine(drive)

    monkeypatch.setattr(runner, "_build", build)
    assert drive.events == []
    assert runner.step(7, 3) == 70
    assert snapshots == [(3, [])]
    assert drive.events == [(7, 3)]
    assert runner.step(8, 4) == 80
    assert len(snapshots) == 1
    assert drive.events == [(7, 3), (8, 4)]
    assert runner.last_stats["capture_ms"] == 0
    assert runner.last_stats["compute_ms"] == pytest.approx(runner.last_stats["total_ms"] - 2)
    runner.reset_sequence()
    assert drive.next_position == 0
    assert runner.engine is not None
    runner.close()
    with pytest.raises(RuntimeError, match="closed"):
        runner.step(1, 0)


def test_failed_replay_poison_requires_no_further_work(monkeypatch):
    drive = Drive()
    runner = LiveDecodeTrace(drive)
    runner.engine = Engine(drive)

    def fail(stream):
        raise RuntimeError("device failure")

    monkeypatch.setattr(runner.engine, "replay_live", fail)
    with pytest.raises(RuntimeError, match="device failure"):
        runner.step(1, 3)
    with pytest.raises(RuntimeError, match="poison"):
        runner.step(1, 4)
    with pytest.raises(RuntimeError, match="poison"):
        runner.reset_sequence()
    assert len(drive.events) == 1


def test_position_and_nonlive_refusal_before_preparation():
    drive = Drive()
    runner = LiveDecodeTrace(drive)
    with pytest.raises(ValueError, match="position"):
        runner.step(1, 2)
    assert not drive.events
    drive.live_generation_ready = False
    with pytest.raises(ValueError, match="live"):
        LiveDecodeTrace(drive)


def test_build_restores_complete_prefix_even_when_capture_fails(monkeypatch):
    import sys
    from types import SimpleNamespace
    from models.demos.blackhole.deepseek_v41.tt import live_trace

    drive = Drive()
    runner = LiveDecodeTrace(drive)
    restored = []
    checkpoint_module = SimpleNamespace(
        capture_drive=lambda d: (d.next_position, list(d.events)),
        restore_drive=lambda d, saved: (
            restored.append(saved),
            setattr(d, "next_position", saved[0]),
            setattr(d, "events", list(saved[1])),
        ),
    )
    monkeypatch.setitem(sys.modules, "models.demos.blackhole.deepseek_v41.tt.generation_state", checkpoint_module)

    def fail(drive, stream):
        raise RuntimeError("capture failure")

    monkeypatch.setattr(live_trace, "_make_engine", fail)
    with pytest.raises(RuntimeError, match="capture failure"):
        runner.step(8, 3)
    assert restored == [(3, [])]
    assert drive.next_position == 3 and drive.events == []
    assert runner.poisoned


def test_device_partition_never_updates_host_state_during_warm_or_capture(monkeypatch):
    import sys
    from types import SimpleNamespace as NS
    from models.demos.blackhole.deepseek_v41.tt.live_trace import _make_engine

    events, traces = [], []
    capturing = [False]

    class Attention:
        def __init__(self, layer):
            self.layer = layer

        def project_input(self, x):
            events.append(("project", self.layer))
            return (x, x, x)

        def prepare_live_state(self, x, qr):
            assert not capturing[0]
            assert (x is not None) == (self.layer == 0)
            events.append(("host", self.layer))

        def finish_attention(self, q, kv):
            events.append(("finish", self.layer))
            return q

    class Streaming:
        pass

    class Fused:
        def plan_layer(self, layer, block, stream, pre):
            block.attention.prepare_live_state(stream if layer == 0 else None, stream if layer == 0 else None)
            stage = dict(layer=layer, block=block, attn_x=stream, attn_output=stream, output=stream, ffn_pre=pre)
            return stage, stream, pre

        def phase(self, stage, name):
            events.append((name, stage["layer"]))

        def copy_inputs(self, stage, current, previous):
            events.append(("copy", stage["layer"]))

        def admit(self, stage, require_warm):
            events.append(("admit", stage["layer"]))
            return dict(misses=0, paging_ms=0.0)

        def part_b(self, stage):
            events.append(("b", stage["layer"]))

        def copy_head(self, current, previous):
            pass

        def head(self):
            pass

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

    hc = NS(hc_backend="fused", pre=lambda stream, pre: stream)
    drive = NS(
        model=NS(
            initial_pre=1,
            head=lambda x: x,
            blocks=[NS(attention=Attention(layer), ffn=Streaming(), attn_hc=hc, ffn_hc=hc) for layer in range(2)],
        ),
        compressed_state=NS(kv_sources=(0,), index_sources=(0,), needs_inputs=lambda layer: layer == 0),
        mesh=None,
    )
    monkeypatch.setitem(
        sys.modules, "models.demos.blackhole.deepseek_v41.tt.drive", NS(FusedDecodeTrace=Fused, StreamingFFN=Streaming)
    )
    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        NS(
            clone=lambda x: x,
            copy=lambda x, y: None,
            synchronize_device=lambda mesh: None,
            execute_trace=lambda mesh, trace, **kwargs: trace(),
        ),
    )
    engine = _make_engine(drive, 2)
    assert [event for event in events if event[0] == "host"] == [("host", 0), ("host", 1)]
    assert len(engine.traces) == 6
    events.clear()
    output, stats = engine.replay_live(3)
    assert stats["traces"] == 6
    assert events.index(("project", 0)) < events.index(("host", 0)) < events.index(("finish", 0))
    assert events.index(("host", 1)) < events.index(("project", 1)) < events.index(("finish", 1))
    assert events.index(("admit", 0)) < events.index(("b", 0)) < events.index(("host", 1))


def test_refresh_uploads_use_host_storage_and_preserve_device_destinations(monkeypatch):
    import sys
    from types import SimpleNamespace as NS

    torch = pytest.importorskip("torch")
    from models.demos.blackhole.deepseek_v41.tt.attention import WindowAttention
    from models.demos.blackhole.deepseek_v41.tt.embedding import Embedding
    from models.demos.blackhole.deepseek_v41.tt.engram import Engram

    copies = []

    def from_torch(value, **kwargs):
        assert "device" not in kwargs
        return value

    monkeypatch.setitem(
        sys.modules,
        "ttnn",
        NS(
            from_torch=from_torch,
            bfloat16="bf16",
            TILE_LAYOUT="tile",
            ReplicateTensorToMesh=lambda mesh: "replicate",
            copy_host_to_device_tensor=lambda host, destination: copies.append((host.clone(), destination)),
        ),
    )
    embedding = Embedding.__new__(Embedding)
    embedding.table, embedding.mesh = torch.arange(24).reshape(3, 8), None
    embedding.config, embedding.buffer = NS(hc_mult=4), object()
    assert embedding.prepare(1) is embedding.buffer
    assert torch.equal(copies[-1][0][0, 0, 0], embedding.table[1].bfloat16())
    attention = WindowAttention.__new__(WindowAttention)
    attention.mesh = None
    destination = object()
    attention.copy_host(torch.ones(1, 1, 32, 32), destination)
    assert copies[-1][1] is destination
    engram = Engram.__new__(Engram)
    engram.mesh_device = None
    rows = torch.ones(1, 1, 4, 8)
    destination = NS(shape=(1, 1, 1, 32))
    assert engram.upload_rows(rows, output_tensor=destination) is destination
    assert copies[-1][1] is destination
    assert copies[-1][0].shape == (1, 1, 1, 32)
    with pytest.raises(ValueError, match="shape"):
        engram.upload_rows(rows, output_tensor=NS(shape=(1, 1, 1, 64)))


def test_failed_reset_poison_prevents_using_partial_state(monkeypatch):
    drive = Drive()
    runner = LiveDecodeTrace(drive)

    def fail():
        raise RuntimeError("reset failure")

    monkeypatch.setattr(drive, "reset_sequence", fail)
    with pytest.raises(RuntimeError, match="reset failure"):
        runner.reset_sequence()
    with pytest.raises(RuntimeError, match="poison"):
        runner.step(7, 3)


def phase_drive():
    from types import SimpleNamespace as NS

    drive = Drive()
    drive.model = NS(
        blocks=[
            NS(attn_hc=NS(hc_backend="fused", fused_stages=True), ffn_hc=NS(hc_backend="fused", fused_stages=False))
        ]
    )
    drive.eager = lambda stream: stream * 10
    return drive


def test_prepare_no_advance_and_release_preserves_configuration(monkeypatch):
    drive = phase_drive()
    runner = LiveDecodeTrace(drive, native=True, num_command_queues=2)
    built = []

    def build(token, position):
        built.append((token, position))
        runner.engine = Engine(drive)

    monkeypatch.setattr(runner, "_build", build)
    runner.prepare(7, 3)
    assert drive.next_position == 3 and drive.events == [] and runner.capture_ms >= 0
    runner.prepare(7, 3)
    assert built == [(7, 3)]
    engine = runner.engine
    runner.release_captures()
    assert engine.closed and runner.engine is None and not runner.closed
    assert runner.native and runner.num_command_queues == 2
    runner.prepare(7, 3)
    assert len(built) == 2 and drive.next_position == 3


def test_composed_prefill_releases_before_forward_and_restores_exact_modes():
    drive = phase_drive()
    runner = LiveDecodeTrace(drive)
    engine = Engine(drive)
    runner.engine = engine

    def eager(stream):
        assert engine.closed and runner.engine is None
        block = drive.model.blocks[0]
        assert not block.attn_hc.fused_stages and not block.ffn_hc.fused_stages
        return stream * 10

    drive.eager = eager
    with runner.composed_prefill() as forward:
        assert forward(7, 3) == 70
        assert forward(8, 4) == 80
        for operation in (
            lambda: runner.step(1, 5),
            runner.reset_sequence,
            runner.close,
            lambda: runner.prepare(1, 5),
            runner.release_captures,
        ):
            with pytest.raises(RuntimeError, match="already running"):
                operation()
    assert drive.next_position == 5
    block = drive.model.blocks[0]
    assert block.attn_hc.fused_stages is True and block.ffn_hc.fused_stages is False
    with pytest.raises(RuntimeError, match="prefill context"):
        forward(9, 5)


def test_external_prefill_cancel_keeps_committed_prefix_reusable():
    drive = phase_drive()
    runner = LiveDecodeTrace(drive)
    with pytest.raises(InterruptedError):
        with runner.composed_prefill() as forward:
            forward(7, 3)
            raise InterruptedError("callback cancellation")
    assert drive.next_position == 4 and not runner.poisoned
    assert drive.model.blocks[0].attn_hc.fused_stages
    runner.reset_sequence()
    assert drive.next_position == 0


def test_actual_prefill_failure_poison_and_restore_modes():
    drive = phase_drive()
    runner = LiveDecodeTrace(drive)
    drive.eager = lambda stream: (_ for _ in ()).throw(RuntimeError("actual forward failed"))
    with pytest.raises(RuntimeError, match="actual forward failed"):
        with runner.composed_prefill() as forward:
            forward(7, 3)
    assert runner.poisoned and drive.model.blocks[0].attn_hc.fused_stages
    with pytest.raises(RuntimeError, match="poison"):
        runner.reset_sequence()


def test_active_capture_rejects_resolved_hc_mode_change(monkeypatch):
    drive = phase_drive()
    runner = LiveDecodeTrace(drive)
    monkeypatch.setattr(runner, "_build", lambda *args: setattr(runner, "engine", Engine(drive)))
    runner.prepare(7, 3)
    drive.model.blocks[0].attn_hc.fused_stages = False
    with pytest.raises(RuntimeError, match="HC mode"):
        runner.step(7, 3)
    assert not drive.events and runner.poisoned


def test_prepare_and_release_failures_poison_and_do_not_advance(monkeypatch):
    drive = phase_drive()
    runner = LiveDecodeTrace(drive)
    monkeypatch.setattr(runner, "_build", lambda *args: (_ for _ in ()).throw(RuntimeError("capture failed")))
    with pytest.raises(RuntimeError, match="capture failed"):
        runner.prepare(7, 3)
    assert runner.poisoned and drive.next_position == 3
    runner = LiveDecodeTrace(drive)

    class BrokenEngine:
        def close(self):
            raise RuntimeError("release failed")

    runner.engine = BrokenEngine()
    with pytest.raises(RuntimeError, match="release failed"):
        with runner.composed_prefill():
            pytest.fail("must not enter body")
    assert runner.poisoned and drive.model.blocks[0].attn_hc.fused_stages


def test_prefill_mode_restoration_failure_poison_even_after_callback_cancel():
    drive = phase_drive()
    runner = LiveDecodeTrace(drive)

    class HC:
        value = True

        @property
        def fused_stages(self):
            return self.value

        @fused_stages.setter
        def fused_stages(self, value):
            if value:
                raise RuntimeError("restore failed")
            self.value = value

    drive.model.blocks[0].attn_hc = HC()
    drive.model.blocks[0].ffn_hc.fused_stages = True
    with pytest.raises(RuntimeError, match="restore failed"):
        with runner.composed_prefill():
            raise InterruptedError("cancelled")
    assert runner.poisoned
    assert drive.model.blocks[0].ffn_hc.fused_stages is True
    runner.close()  # Lock was released despite failed restoration.
