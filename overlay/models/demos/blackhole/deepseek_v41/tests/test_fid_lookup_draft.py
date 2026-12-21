"""Prompt-lookup drafts. QWEN38_DS41_LOOKUP_DRAFT defaults off."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41.server.prompt_lookup import PromptLookup
from models.demos.blackhole.deepseek_v41.tests.test_speculative_engine import Taps, engine, logits_for
from models.demos.blackhole.deepseek_v41.tt.fidelity import COUNTERS, active_flags, visible_fields

SWITCH = "QWEN38_DS41_LOOKUP_DRAFT"
STATS = "QWEN38_DS41_FID_STATS"
NAMES = ("lookup_drafts_proposed", "lookup_drafts_accepted", "lookup_rows_used")


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.delenv(SWITCH, raising=False)
    monkeypatch.delenv(STATS, raising=False)
    # decode counts passes on the process singleton. Put that back so a later
    # test still sees the zero it started with.
    saved = {name: getattr(COUNTERS, name) for name in ("passes", *NAMES)}
    for name in NAMES:
        setattr(COUNTERS, name, 0)
    yield
    for name, value in saved.items():
        setattr(COUNTERS, name, value)


def _host(owner, base):
    """Prefill and rollback fakes. The trace object must exist; prefill reads it."""
    base.trace = SimpleNamespace(prefill_rows=None)
    base.blocking_left = True
    base.prefill = lambda *args, **kwargs: None
    base.rollback = lambda keep: keep
    base.restore_session = lambda saved: None
    owner.drafter.reset = lambda: None


class _SizesGuard:
    """Raises if the off path reads the plan widths."""

    def __init__(self, inner):
        object.__setattr__(self, "_inner", inner)

    def __getattr__(self, name):
        if name == "sizes":
            raise AssertionError("off path read verifier.sizes")
        return getattr(self._inner, name)


def _reseed(owner):
    """Rollback drops the draft rings. The next prefill reseeds them; the fake just marks that done."""
    owner._seeded = True
    owner._latest_taps = Taps()


def _accept_all(rows):
    """Verify that accepts every proposed draft and records the checked ids."""

    def verify(token_ids, position, candidates=False):
        rows.append(list(token_ids))
        preds = list(token_ids[1:]) + [7]
        return SimpleNamespace(logits=logits_for(preds, len(token_ids)), predictions=preds, candidates=None)

    return verify


def test_off_is_inert_when_the_context_has_a_copy(monkeypatch):
    monkeypatch.setenv(STATS, "1")
    owner, base, rows, _commits = engine([14, 15, 30], drafts=2)
    _host(owner, base)
    owner.verifier = _SizesGuard(owner.verifier)
    owner.drafter.draft = lambda *args, count, head, **kwargs: [14, 15][:count]
    owner.prefill([10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 13])
    assert owner.decode_batch(9) == [14, 15, 30]
    assert rows == [[20, 14, 15]]
    assert all(getattr(COUNTERS, name) == 0 for name in NAMES)
    assert all(name not in visible_fields() for name in NAMES)
    assert SWITCH not in active_flags()


def test_copy_extends_the_device_drafts(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    tokens = [10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 13]
    index = PromptLookup()
    index.extend(tokens)
    extra = index.propose(6, [14, 15])
    assert extra[:2] == [16, 17]
    drafted = []

    def draft(*args, count, head, **kwargs):
        drafted.append(count)
        return [14, 15][:count]

    predictions = [14, 15, *extra, 40]
    owner, base, rows, _commits = engine(predictions, drafts=2)
    _host(owner, base)
    owner.verifier.sizes = (9,)
    owner.drafter.draft = draft
    owner.prefill(tokens)
    assert owner.decode_batch(9) == predictions
    assert rows == [[20, *predictions[:-1]]]
    assert drafted == [2]
    assert COUNTERS.lookup_drafts_proposed == len(extra)
    assert COUNTERS.lookup_rows_used == len(extra)
    assert COUNTERS.lookup_drafts_accepted == len(extra)
    shown = visible_fields()
    assert all(name in shown for name in NAMES)
    assert active_flags()[SWITCH] == "1"


def test_mismatch_keeps_the_device_drafts(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    owner, base, rows, _commits = engine([21, 22, 23, 24, 30], drafts=4)
    _host(owner, base)
    owner.verifier.sizes = (9,)
    owner.drafter.draft = lambda *args, count, head, **kwargs: [21, 22, 23, 24][:count]
    owner.prefill([1, 2, 3, 4, 5, 6, 7, 8])
    assert owner.decode_batch(9) == [21, 22, 23, 24, 30]
    assert rows == [[20, 21, 22, 23, 24]]
    assert all(getattr(COUNTERS, name) == 0 for name in NAMES)


def test_rollback_drops_the_discarded_continuation(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    owner, base, rows, _commits = engine([4, 5], drafts=1)
    _host(owner, base)
    owner.verifier.sizes = (9,)
    owner.drafter.draft = lambda *args, count, head, **kwargs: [4][:count]
    owner.prefill([1, 2, 3, 4, 5, 1, 2, 3, 9, 9])
    owner._lookup_index_for()
    assert owner.rollback(8) == 8
    assert owner.tokens == [1, 2, 3, 4, 5, 1, 2, 3]
    _reseed(owner)
    owner.verifier.verify = _accept_all(rows)
    owner.decode_batch(6)
    assert rows[0][1:3] == [4, 5]
    assert 9 not in rows[0]


def test_restore_same_length_rebuilds_the_index(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    owner, base, rows, _commits = engine([4], drafts=1)
    _host(owner, base)
    owner.verifier.sizes = (9,)
    owner.drafter.draft = lambda *args, count, head, **kwargs: [4][:count]
    owner.prefill([1, 2, 3, 4, 1, 2, 3, 9])
    owner._lookup_index_for()
    owner.restore_session({"base": {}, "tokens": [8, 1, 2, 3, 4, 1, 2, 3]})
    _reseed(owner)
    owner.verifier.verify = _accept_all(rows)
    owner.decode_batch(6)
    assert rows[0][1:5] == [4, 1, 2, 3]
    assert 9 not in rows[0]


def test_grammar_stops_a_lookup_run(monkeypatch):
    monkeypatch.setenv(SWITCH, "1")
    monkeypatch.setenv(STATS, "1")
    owner, base, rows, commits = engine([14, 15], drafts=2)
    _host(owner, base)
    owner.verifier.sizes = (9,)
    owner.drafter.draft = lambda *args, count, head, **kwargs: [14, 15][:count]
    owner.prefill([10, 11, 12, 13, 14, 15, 16, 17, 10, 11, 12, 13])

    def verify(token_ids, position, candidates=False):
        rows.append(list(token_ids))
        preds = list(token_ids[1:]) + [50]
        pools = [(torch.tensor([1.0, 0.0]), torch.tensor([pick, 0])) for pick in preds]
        return SimpleNamespace(logits=None, predictions=preds, candidates=pools)

    owner.verifier.verify = verify

    class Sampler:
        dsml = object()

        def choose(self, values, tokens, earlier=()):
            return int(tokens[0])

        def draft_allowed(self, draft, earlier=()):
            return int(draft) != 16

    owner.sampling_ready = True
    owner.set_sampler(Sampler())
    output = owner.decode_batch(9)
    assert 16 in rows[0]
    assert 17 in rows[0]
    assert 17 not in output
    assert commits == [len(output)]
    assert COUNTERS.lookup_drafts_proposed > 0
    assert COUNTERS.lookup_drafts_accepted == 0
