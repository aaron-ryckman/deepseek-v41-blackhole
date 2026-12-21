# SPDX-License-Identifier: Apache-2.0
"""CPU fakes for the device draft handoff. The switch is off unless a test sets it."""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt.draft_handoff import (
    SWITCH,
    HandoffBuffer,
    arm_next_draft,
    begin_draft,
    block_open_after,
    calls_block_open,
    enabled,
    log_once,
    prepare_pass,
    resolve_run,
    take_handoff,
    trace_reads_buffer,
)
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, active_flags, visible_fields

STATS = "QWEN38_DS41_FID_STATS"
NAMES = ("draft_handoff_passes", "draft_handoff_fallbacks")


class Grammar:
    """Enough of the calls grammar for the handoff decision. ``feed`` is the mutator."""

    def __init__(self, in_block=False, structural=False, fail_on=None):
        self.in_block = in_block
        self.structural = structural
        self.failed = False
        self.fail_on = fail_on
        self.fed = ""

    def constraining(self):
        return bool(self.in_block and self.structural and not self.failed)

    def clone(self):
        other = Grammar(self.in_block, self.structural, self.fail_on)
        other.fed = self.fed
        other.failed = self.failed
        return other

    def feed(self, text):
        if self.fail_on is not None and self.fail_on in text:
            self.failed = True
            self.structural = False
            return False
        self.fed += text
        if "<｜DSML｜ calls>" in self.fed:
            self.in_block = True
            self.structural = True
        return True


class Sampler:
    def __init__(self, grammar=None, pieces=None):
        self.dsml = grammar
        self.pieces = pieces or {}

    def _piece(self, token):
        return self.pieces.get(int(token), "t")


class Device:
    """The draft surface the engine calls. No ttnn."""

    def __init__(self, trace=True):
        self.handoff = HandoffBuffer()
        self.handoff_mode = "off"
        self.trace = object() if trace else None
        self.preloaded = None
        self.cleared = 0
        self._prewritten = None

    def clear_handoff(self):
        self.handoff.invalidate()
        self.handoff_mode = "off"
        self._prewritten = None
        self.preloaded = None
        self.cleared += 1

    def preload_handoff(self, seed, position, table, freqs, noise):
        self.preloaded = (seed, position, table, freqs, noise)
        self._prewritten = (seed, position)
        return True


@pytest.fixture(autouse=True)
def _switch_off(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(STATS, raising=False)
    import models.demos.blackhole.deepseek_v41.tt.draft_handoff as handoff

    handoff._logged = False
    # The process-wide counters are shared with every later test file; put them back so this file leaves no passes behind.
    saved_counters = dict(vars(COUNTERS))
    yield
    vars(COUNTERS).clear()
    vars(COUNTERS).update(saved_counters)
    handoff._logged = False


def test_off_is_inert(monkeypatch, capsys):
    monkeypatch.delenv(SWITCH, raising=False)
    device = Device()
    device.handoff.publish(2, 9, 4)
    assert enabled() is False
    assert begin_draft(device, Sampler()) == "off"
    assert device.handoff_mode == "off"
    assert device.handoff.peek().last_token == 9
    assert arm_next_draft(device, Sampler(), [9], 2, 9, 4, 5, "table", "freqs", 7) == "off"
    assert device.preloaded is None
    assert capsys.readouterr().out == ""
    monkeypatch.setenv(SWITCH, "0")
    assert begin_draft(device, None) == "off"
    monkeypatch.setenv(STATS, "1")
    before = (COUNTERS.draft_handoff_passes, COUNTERS.draft_handoff_fallbacks)
    begin_draft(device, Sampler(Grammar(in_block=True)))
    assert (COUNTERS.draft_handoff_passes, COUNTERS.draft_handoff_fallbacks) == before
    assert "draft_handoff_passes" not in visible_fields()
    assert SWITCH not in active_flags()


def test_visible_when_the_switch_is_on(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    assert set(NAMES) <= set(visible_fields())
    assert active_flags()[SWITCH] == "1"


def test_first_pass_publishes_and_the_next_draft_reads_the_buffer(monkeypatch, capsys):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    device = Device()
    passed = COUNTERS.draft_handoff_passes
    assert begin_draft(device, None) == "empty"
    assert COUNTERS.draft_handoff_passes == passed
    assert arm_next_draft(device, None, [11, 12], 2, 12, 10, 11, "table", "freqs", 3) == "preloaded"
    assert device.handoff.peek().consumed == 2
    assert device.handoff.peek().last_token == 12
    assert device.handoff.peek().position == 10
    assert device.preloaded[:2] == (12, 11)
    assert capsys.readouterr().out.count('{"event": "draft_device_handoff"}') == 1
    assert begin_draft(device, None) == "use"
    assert COUNTERS.draft_handoff_passes == passed + 1
    seed, keep, record = take_handoff(device, 99, 11)
    assert (seed, keep) == (12, True)
    assert record.last_token == 12
    assert device.handoff_mode == "empty"
    assert device.handoff.peek() is None
    # A redraft in the same pass does not read the record again.
    seed, keep, record = take_handoff(device, 40, 12)
    assert (seed, keep, record) == (40, False, None)
    log_once()
    assert capsys.readouterr().out == ""


def test_buffer_wins_when_the_host_seed_disagrees():
    record = SimpleNamespace(consumed=1, last_token=8, position=3)
    seed, keep = resolve_run(5, 4, record, None, "use")
    assert (seed, keep) == (8, False)
    seed, keep = resolve_run(8, 9, record, (8, 4), "use")
    assert (seed, keep) == (8, False)


def test_open_calls_block_falls_back_to_the_host_seed(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    device = Device()
    device.handoff.publish(3, 15, 6)
    device._prewritten = (15, 8)
    structural = Sampler(Grammar(in_block=True, structural=True))
    assert calls_block_open(structural) is True
    before = COUNTERS.draft_handoff_fallbacks
    assert begin_draft(device, structural) == "fallback"
    assert COUNTERS.draft_handoff_fallbacks == before + 1
    assert device.handoff.peek() is None
    # Same token and position: the queued writes are the host path's writes.
    seed, keep = resolve_run(15, 8, None, (15, 8), "fallback")
    assert (seed, keep) == (15, True)
    seed, keep = resolve_run(15, 9, None, (15, 8), "fallback")
    assert (seed, keep) == (15, False)
    # A value position is inside the block and is not structural. It still falls back.
    device.handoff.publish(1, 4, 1)
    value = Sampler(Grammar(in_block=True, structural=False))
    assert calls_block_open(value) is True
    assert prepare_pass(value, device.handoff) == "fallback"
    assert device.handoff.peek() is None


def test_publishing_stops_when_this_pass_opens_a_calls_block(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    device = Device()
    device.handoff.publish(1, 1, 0)
    device._prewritten = (1, 1)
    opener = Sampler(Grammar(), {1: "hello ", 2: "<｜DSML｜ calls>", 3: "bad"})
    assert block_open_after(opener, [1]) is False
    assert arm_next_draft(device, opener, [1], 1, 1, 2, 2, "table", "freqs", 0) == "preloaded"
    assert device.handoff.peek().last_token == 1
    assert block_open_after(opener, [2]) is True
    assert arm_next_draft(device, opener, [2], 1, 2, 3, 3, "table", "freqs", 0) == "skip"
    assert device.handoff.peek() is None
    assert device.preloaded is None
    assert device.cleared == 1
    # A grammar feed that fails stays on the host path too.
    failing = Sampler(Grammar(fail_on="bad"), {3: "bad"})
    device.trace = object()
    assert arm_next_draft(device, failing, [3], 1, 3, 4, 4, "table", "freqs", 0) == "skip"
    assert device.cleared == 2


def test_no_trace_publishes_without_preloading(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    device = Device(trace=False)
    assert arm_next_draft(device, None, [6], 1, 6, 1, 1, "table", "freqs", 1) == "published"
    assert device.handoff.peek().last_token == 6
    assert device.preloaded is None
    seed, keep = resolve_run(0, 1, device.handoff.peek(), None, "use")
    assert (seed, keep) == (6, False)


def test_host_drafter_does_nothing(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    assert begin_draft(None, Sampler(Grammar(in_block=True))) == "off"
    assert arm_next_draft(None, None, [1], 1, 1, 0, 0, "table", "freqs", 0) == "off"


def test_trace_reads_the_buffer_only_when_it_was_allocated():
    seen = []

    def copy(source, dest):
        seen.append((source, dest))

    assert trace_reads_buffer(None, None, copy) is False
    assert seen == []
    assert trace_reads_buffer("src", "dst", copy) is True
    assert seen == [("src", "dst")]


def test_off_mode_never_keeps_a_preload():
    record = SimpleNamespace(consumed=1, last_token=3, position=1)
    assert resolve_run(3, 2, record, (3, 2), "off") == (3, False)
    assert resolve_run(3, 2, record, (3, 2), "empty") == (3, False)
    # The python record can already be gone. The queued bytes are still this run's bytes.
    assert resolve_run(3, 2, None, (3, 2), "use") == (3, True)
    assert resolve_run(3, 9, None, (3, 2), "use") == (3, False)
    device = Device()
    device.handoff_mode = "off"
    device._prewritten = (3, 2)
    device.handoff.publish(1, 3, 1)
    assert take_handoff(device, 3, 2) == (3, False, None)
    assert device.handoff.peek().last_token == 3


def _wired_engine():
    """A decode engine whose drafter is the handoff fake, not a host lambda."""
    from models.demos.blackhole.deepseek_v41.tests.test_speculative_engine import engine

    owner, base, _, _ = engine([21, 22, 23, 24, 25, 26])
    device = Device()
    device.queued_rows = []
    device.queue = lambda count, position: device.queued_rows.append((count, position))
    seen = []

    def draft(seed, taps, position, *, count, head, overlap=None):
        mode = device.handoff_mode
        chosen, keep, _record = take_handoff(device, seed, position)
        seen.append((int(seed), int(position), mode, chosen, keep))
        return [21, 22, 23, 24, 25][:count]

    model = SimpleNamespace(mtp=[SimpleNamespace(attn=SimpleNamespace(freqs_cis="freqs"))])
    owner.drafter = SimpleNamespace(
        draft=draft,
        commit=lambda *_args: None,
        reset=lambda: None,
        device=device,
        embedding_table="table",
        model=model,
        args=SimpleNamespace(dspark_noise_token_id=7),
    )
    owner._rings_sent = True
    base.reset = lambda: None

    def commit(count):
        base.drive.next_position = base.position + count

    owner.verifier.commit = commit
    return owner, base, device, seen


def test_engine_publishes_the_decision_and_the_next_pass_keeps_it(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    owner, base, device, seen = _wired_engine()
    passed = COUNTERS.draft_handoff_passes
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert seen == [(20, 9, "empty", 20, False)]
    assert COUNTERS.draft_handoff_passes == passed
    assert device.queued_rows == [(6, 10)]
    assert device.preloaded[:2] == (26, 15)
    assert device.handoff.peek().consumed == 6
    assert device.handoff.peek().last_token == 26
    assert device.handoff.peek().position == 10
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert seen[1] == (26, 15, "use", 26, True)
    assert COUNTERS.draft_handoff_passes == passed + 1
    assert base.position == 22 and base.pending == 26
    base_cleared = device.cleared
    owner.reset()
    assert device.cleared == base_cleared + 1
    assert device.preloaded is None
    assert device.handoff.peek() is None


def test_engine_off_does_not_publish(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    owner, _base, device, seen = _wired_engine()
    before = (COUNTERS.draft_handoff_passes, COUNTERS.draft_handoff_fallbacks)
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert seen == [(20, 9, "off", 20, False)]
    assert device.preloaded is None
    assert device.handoff.peek() is None
    assert (COUNTERS.draft_handoff_passes, COUNTERS.draft_handoff_fallbacks) == before


def test_preload_updates_an_inference_buffer_from_outside_inference_mode(monkeypatch):
    """The served draft builds the embed buffer under inference mode.

    The handoff runs after that context ends. Creating the buffer inside
    ``torch.inference_mode`` and calling ``preload_handoff`` outside it is the
    first-decode failure: an inplace update of that buffer.
    """
    import torch

    from models.demos.blackhole.deepseek_v41.tt.dspark_trace import DeviceDraft

    monkeypatch.setenv("QWEN38_DS41_DRAFT_BUF", "1")
    monkeypatch.delenv("QWEN38_DS41_DRAFT_SEED", raising=False)
    draft = DeviceDraft.__new__(DeviceDraft)
    draft.config = SimpleNamespace(ring_size=8, head_dim=4, window_size=4, local_heads=1, hc_mult=1)
    draft.commit_rows = 6
    draft.queued = [(1, 2)]
    draft._write_cache = None
    draft._bounded_writes = None
    draft._embed_buf = None
    draft._draft_buf_logged = False
    draft._prewritten = None
    draft._seed_ready = False
    draft.handoff_tensor = None
    draft.handoff = HandoffBuffer()
    written = []

    def write(value, destination, cq_id=None):
        written.append(destination)

    draft.plan = SimpleNamespace(write=write)
    for name in ("commit_select", "commit_keep", "select", "keep", "mask", "phases", "inputs"):
        setattr(draft, name, name)
    table = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
    with torch.inference_mode():
        draft._embed_inputs(1, table, 0, 1)
    assert draft._embed_buf is not None and draft._embed_buf.is_inference()
    assert torch.is_inference_mode_enabled() is False
    before = table[1].reshape(-1).bfloat16()
    assert torch.equal(draft._embed_buf[0, 0, 0], before)
    freqs = torch.view_as_complex(torch.randn(16, 32, 2))
    assert draft.preload_handoff(3, 4, table, freqs, 0) is True
    assert draft.queued == [(1, 2)]
    assert draft._prewritten == (3, 4)
    expect = table[3].reshape(-1).bfloat16()
    assert torch.equal(draft._embed_buf[0, 0, 0], expect)
    assert "inputs" in written


def test_engine_failure_clears_a_queued_preload(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    owner, base, device, seen = _wired_engine()
    owner.sampler = Sampler(Grammar(in_block=True, structural=True))
    device.handoff.publish(1, 4, 1)
    device._prewritten = (4, 3)
    owner.verifier.verify = lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("stop after draft"))
    before = COUNTERS.draft_handoff_fallbacks
    with pytest.raises(RuntimeError, match="stop after draft"):
        owner.decode_batch(6)
    assert seen == [(20, 9, "fallback", 20, False)]
    assert COUNTERS.draft_handoff_fallbacks == before + 1
    assert base.poisoned is True
    assert device.cleared == 1
    assert device.preloaded is None
    assert device.handoff.peek() is None
    assert device.handoff_mode == "off"
