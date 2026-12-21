"""Doubt, loop signals, and one decode redo. No torch and no cards."""

import json
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine
from models.demos.blackhole.deepseek_v41.tt.exact_pass import (
    doubt_rows,
    exact_reason,
    experts_to_load,
    jump_confirms,
    jump_start_rows,
    leading_accept,
    ngram_repeat,
    pass_jump,
    pool_top,
    row_is_doubt,
    slice_confidence,
    written_against_argmax,
)


def test_pool_top_margin_probability_and_ties():
    margin, prob = pool_top([1.0, 0.0])
    assert margin == pytest.approx(1.0)
    assert prob == pytest.approx(1.0 / (1.0 + 2.718281828 ** -1), rel=1e-6)
    assert pool_top([2.0, 2.0])[0] == 0.0
    assert pool_top([3.0]) == (0.0, 1.0)


def test_slice_confidence_names_the_row_the_replay_flips():
    pools = [([2.0, 1.0], [7, 8]), ([0.1, 0.0], [3, 4]), ([], [])]
    rows = slice_confidence(pools, [7, 3], [7, 9])
    assert rows[0]["flip"] is False and rows[0]["pre"] == 7 and rows[0]["post"] == 7
    assert rows[0]["gap"] == pytest.approx(1.0)
    assert rows[1]["flip"] is True and rows[1]["pre"] == 3 and rows[1]["post"] == 9
    assert slice_confidence([([], [])], [], []) == []


def test_written_against_argmax_records_the_gap_only_on_a_mismatch():
    bucket = {"floats": 0, "walks": 0}
    scores = [_Score(5.0, bucket), _Score(0.0, bucket)]
    matched = written_against_argmax([(_Pool(scores, bucket), [100, 83])], [100])
    assert matched[0]["argmax"] == 100 and matched[0]["written"] == 100 and matched[0]["match"] is True
    assert matched[0]["gap"] is None and matched[0]["prob"] is None
    assert matched[0]["off"] is None and matched[0]["rank"] is None
    plain = written_against_argmax([(scores, [100, 83])], [100])
    assert plain[0]["match"] is True and plain[0]["gap"] is None
    assert bucket["walks"] == 0 and bucket["floats"] == 0
    missed = written_against_argmax([([5.0, 0.0], [100, 83])], [83])
    assert missed[0]["argmax"] == 100 and missed[0]["written"] == 83 and missed[0]["match"] is False
    assert missed[0]["gap"] == 5.0 and missed[0]["prob"] == 0.9933
    assert missed[0]["off"] == 5.0 and missed[0]["rank"] == 2
    deep = written_against_argmax([([5.0, 3.0, 1.0], [100, 50, 83])], [83])
    assert deep[0]["gap"] == 2.0 and deep[0]["off"] == 4.0 and deep[0]["rank"] == 3
    absent = written_against_argmax([([5.0, 0.0], [100, 9])], [83])
    assert absent[0]["match"] is False and absent[0]["off"] is None and absent[0]["rank"] is None
    empty = written_against_argmax([([], [])], [7])
    assert empty[0] == dict(argmax=7, written=7, match=True, gap=None, prob=None, off=None, rank=None)
    fallback = written_against_argmax(None, [83], [100])
    assert fallback[0]["argmax"] == 100 and fallback[0]["match"] is False and fallback[0]["gap"] is None
    assert fallback[0]["off"] is None and fallback[0]["rank"] is None


def test_doubt_is_a_close_margin_or_a_low_top_probability():
    assert row_is_doubt([1.0, 0.5], 1.0, 0.5)
    assert not row_is_doubt([1.0, 0.0], 1.0, 0.5)
    assert row_is_doubt([0.0, 0.0, 0.0], 1.0, 0.5)
    assert doubt_rows([([5.0, 0.0], [1, 2]), ([0.2, 0.0], [3, 4])], 1.0, 0.5, 2) == [1]


def test_ngram_sees_an_earlier_copy_and_not_itself():
    assert ngram_repeat([1, 2, 3, 1, 2, 3], 3)
    assert not ngram_repeat([1, 2, 3, 4], 3)
    assert not ngram_repeat([1, 2, 3, 1, 2, 3], 3, window=4)


def test_pass_jump_needs_history_and_a_real_increase():
    assert not pass_jump([1, 1, 1], 6)
    assert pass_jump([1, 1, 1, 1], 6)
    assert pass_jump([3, 3, 3, 3], 6)
    assert not pass_jump([4, 4, 4, 4], 6)


def test_experts_to_load_is_the_sliced_id_doubt_rows_first_and_ignores_padding():
    true_rows = [[[32, 1, 2, 3, 4, 5], [9, 1, 2, 3, 4, 5]]]
    selected = [[[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]]]
    assert experts_to_load(true_rows, selected, first_rows=(1,), limit=2) == [(0, 9), (0, 32)]
    # Picks are highest gate weight first. Rank 1-2 drops a miss that sits at rank 3.
    rank3 = [[[1, 2, 9, 3, 4, 5]]]
    assert experts_to_load(rank3, [[[1, 2, 3, 4, 5, 6]]], ranks=2) == []
    assert experts_to_load(rank3, [[[1, 2, 3, 4, 5, 6]]]) == [(0, 9)]
    assert experts_to_load(true_rows, selected, ranks=1) == [(0, 32), (0, 9)]
    assert experts_to_load(true_rows, selected, limit=1) == [(0, 32)]
    assert experts_to_load(true_rows, selected, rows=(0,)) == [(0, 32)]
    assert experts_to_load(true_rows, selected, rows=(1,)) == [(0, 9)]
    assert jump_start_rows(6) == (0,)
    assert jump_start_rows(0) == ()
    assert jump_confirms(True, False) is False
    assert jump_confirms(True, True) is True
    assert jump_confirms(False, True) is False
    assert experts_to_load(true_rows, true_rows, limit=2) == []
    assert leading_accept([21, 22, 9], [21, 22, 23]) == 2
    assert exact_reason(exact_decode=True, doubt=True, ngram=False, jump=False) == "exact-decode+doubt"
    assert exact_reason(exact_decode=False, doubt=False, ngram=False, jump=False) == ""


class Taps:
    def __getitem__(self, index):
        return self


def _engine(verify, plan, *, doubt=False):
    base = SimpleNamespace(
        capacity=64,
        vocab_size=100,
        position=10,
        pending=20,
        prediction=20,
        logical_position=11,
        drive=SimpleNamespace(next_position=10, model=SimpleNamespace(blocks=[])),
        poisoned=False,
        trace=SimpleNamespace(exact_restore_pair=False, exact_active=True),
    )
    base._room = lambda count: None
    drafter = SimpleNamespace(
        draft=lambda *args, count, head, **kwargs: [21, 22, 23, 24, 25][:count],
        commit=lambda *args, **kwargs: None,
        device=None,
    )
    commits = []

    def commit(count):
        commits.append(count)
        base.drive.next_position = base.position + count

    verifier = SimpleNamespace(
        plan=plan,
        prepare=lambda position: (plan, 0.0),
        head=None,
        verify=verify,
        commit=commit,
        taps=lambda count: Taps(),
    )
    owner = DSparkDeviceEngine(base, drafter, verifier)
    owner._seeded, owner._latest_taps = True, Taps()
    owner.exact_on_doubt = True
    if doubt:
        # The wide trigger. The engine default is the loop signals only.
        owner.exact_margin = 1.0
        owner.exact_top_prob = 0.5
    return owner, commits


def _plan(true, selected, cards=object()):
    pager = SimpleNamespace(abandoned=0, loaded=[])

    def abandon_token():
        pager.abandoned += 1

    def force_resident(wanted, seconds=30):
        pager.loaded.append(list(wanted))
        return len(wanted), []

    pager.abandon_token = abandon_token
    pager.force_resident = force_resident
    return SimpleNamespace(true=true, selected_picks=selected, card_slices=True, cards=cards, pager=pager), pager


def test_doubt_replays_once_and_keeps_the_second_result(capsys):
    calls = {"n": 0}
    tight = [([0.0, 0.0], [7, 8])] * 6

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[99] * 6, candidates=tight)
        return SimpleNamespace(logits=None, predictions=[21, 22, 23, 24, 25, 26], candidates=None)

    plan, pager = _plan([[[32, 1, 2, 3, 4, 5]] * 6], [[[1, 2, 3, 4, 5, 6]] * 6])
    owner, commits = _engine(verify, plan, doubt=True)
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert calls["n"] == 2 and commits == [6]
    assert pager.abandoned == 1 and pager.loaded == [[(0, 32)]]
    assert owner.base.trace.exact_restore_pair is True
    out = capsys.readouterr().out
    assert "EXACT_PASS" in out
    diff = json.loads(next(line for line in out.splitlines() if line.startswith("EXACT_DIFF ")).split(" ", 1)[1])
    assert diff["position"] == 10 and diff["rows"][0]["flip"] is True
    assert diff["rows"][0]["pre"] == 7 and diff["rows"][0]["post"] == 21 and diff["rows"][0]["gap"] == 0.0
    assert owner._last_exact["exact_replayed"] is True and owner._last_exact["exact_loaded"] == 1


def test_flag_off_and_already_exact_and_no_cards_do_not_replay(capsys):
    def verify(tokens, position, candidates=False):
        verify.calls += 1
        return SimpleNamespace(logits=None, predictions=[99] * len(tokens), candidates=[([0.0, 0.0], [7, 8])])

    verify.calls = 0
    plan, pager = _plan([[[32, 1, 2, 3, 4, 5]]], [[[1, 2, 3, 4, 5, 6]]])
    owner, _ = _engine(verify, plan, doubt=True)
    owner.exact_on_doubt = False
    assert owner.decode_batch(1) == [99]
    assert verify.calls == 1 and pager.abandoned == 0

    owner.exact_on_doubt = True
    plan.true = [[[1, 2, 3, 4, 5, 6]]]
    plan.selected_picks = [[[1, 2, 3, 4, 5, 6]]]
    assert owner.decode_batch(1) == [99]
    assert verify.calls == 2 and pager.abandoned == 0
    assert "already-exact" in capsys.readouterr().out

    plan.true = [[[32, 1, 2, 3, 4, 5]]]
    plan.cards = None
    assert owner.decode_batch(1) == [99]
    assert verify.calls == 3 and pager.abandoned == 0
    assert "no-cards" in capsys.readouterr().out


def test_a_jump_loads_only_the_row_where_it_starts(capsys):
    calls = {"n": 0}
    sure = [([5.0, 0.0], [token, 8]) for token in (21, 22, 23, 24, 25, 26)]

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[21, 22, 23, 24, 25, 26], candidates=sure)
        return SimpleNamespace(logits=None, predictions=[21, 22, 23, 24, 25, 26], candidates=None)

    true = [[[32, 1, 2, 3, 4, 5], [9, 1, 2, 3, 4, 5]]]
    selected = [[[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]]]
    plan, pager = _plan(true, selected)
    owner, commits = _engine(verify, plan)
    owner.exact_margin = 0.0
    owner.exact_top_prob = 0.0
    owner._pass_lengths = [1, 1, 1, 1]
    owner._jump_seen = True
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert calls["n"] == 2 and commits == [6]
    assert pager.loaded == [[(0, 32)]]
    assert owner._last_exact["exact_rows"] == [0]
    assert "EXACT_PASS" in capsys.readouterr().out


def test_a_lone_jump_waits_for_a_second_one(capsys):
    calls = {"n": 0}
    sure = [([5.0, 0.0], [token, 8]) for token in (21, 22, 23, 24, 25, 26)]

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        return SimpleNamespace(logits=None, predictions=[21, 22, 23, 24, 25, 26], candidates=sure)

    true = [[[32, 1, 2, 3, 4, 5], [9, 1, 2, 3, 4, 5]]]
    selected = [[[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]]]
    plan, pager = _plan(true, selected)
    owner, commits = _engine(verify, plan)
    owner.exact_margin = 0.0
    owner.exact_top_prob = 0.0
    owner._pass_lengths = [1, 1, 1, 1]
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert calls["n"] == 1 and pager.loaded == []
    assert owner._jump_seen is True
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert calls["n"] == 3 and pager.loaded == [[(0, 32)]]
    assert owner._last_exact["exact_reason"] == "jump"
    assert owner._last_exact["exact_rows"] == [0]
    assert "EXACT_PASS" in capsys.readouterr().out


def test_a_later_jump_confirms_across_a_short_pass(capsys):
    calls = {"n": 0}
    sure = [([5.0, 0.0], [token, 8]) for token in (21, 22, 23, 24, 25, 26)]

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 2:
            return SimpleNamespace(logits=None, predictions=[99, 98, 97, 96, 95], candidates=None)
        return SimpleNamespace(logits=None, predictions=[21, 22, 23, 24, 25, 26], candidates=sure)

    true = [[[32, 1, 2, 3, 4, 5], [9, 1, 2, 3, 4, 5]]]
    selected = [[[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]]]
    plan, pager = _plan(true, selected)
    owner, commits = _engine(verify, plan)
    owner.exact_margin = 0.0
    owner.exact_top_prob = 0.0
    owner._pass_lengths = [1, 1, 1, 1]
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert calls["n"] == 1 and pager.loaded == []
    assert owner.decode_batch(1) == [99]
    assert calls["n"] == 2 and pager.loaded == [] and owner._jump_seen is True
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert calls["n"] == 4 and pager.loaded == [[(0, 32)]]
    assert owner._last_exact["exact_reason"] == "jump"
    assert "EXACT_PASS" in capsys.readouterr().out


def test_an_ngram_redoes_without_a_previous_jump(capsys):
    calls = {"n": 0}
    sure = [([5.0, 0.0], [token, 8]) for token in (21, 22, 23, 24, 25, 26)]

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[21, 22, 23, 24, 25, 26], candidates=sure)
        return SimpleNamespace(logits=None, predictions=[21, 22, 23, 24, 25, 26], candidates=None)

    true = [[[32, 1, 2, 3, 4, 5], [9, 1, 2, 3, 4, 5]]]
    selected = [[[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6]]]
    plan, pager = _plan(true, selected)
    owner, commits = _engine(verify, plan)
    owner.exact_margin = 0.0
    owner.exact_top_prob = 0.0
    owner.exact_ngram = 3
    owner._recent = [24, 25, 26]
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert calls["n"] == 2 and commits == [6]
    assert pager.loaded == [[(0, 32), (0, 9)]]
    assert owner._last_exact["exact_reason"] == "ngram"
    assert owner._last_exact["exact_rows"] is None
    assert owner._jump_seen is False
    assert "EXACT_PASS" in capsys.readouterr().out


def test_route_pipe_books_the_picks_before_choosing_experts(capsys):
    """Ordinary decoding defers route reads until the next draft. The redo books them first."""
    calls = {"n": 0}
    booked = {"n": 0}
    tight = [([0.0, 0.0], [7, 8])] * 6

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[99] * 6, candidates=tight)
        return SimpleNamespace(logits=None, predictions=[21, 22, 23, 24, 25, 26], candidates=None)

    plan, pager = _plan([], [])

    def book():
        booked["n"] += 1
        plan.true = [[[32, 1, 2, 3, 4, 5]] * 6]
        plan.selected_picks = [[[1, 2, 3, 4, 5, 6]] * 6]
        return True

    plan.book_deferred_routes = book
    owner, commits = _engine(verify, plan, doubt=True)
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert booked["n"] == 1 and commits == [6]
    assert pager.loaded == [[(0, 32)]]
    assert "EXACT_PASS" in capsys.readouterr().out


def test_bias_restore_waits_until_the_replayed_token_commits(monkeypatch):
    """The card refuses a bias publish while the token still holds the permit."""
    import models.demos.blackhole.deepseek_v41.tt.serving_bias as serving_bias

    calls = {"n": 0}
    tight = [([0.0, 0.0], [7, 8])] * 6
    restored = []

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        pager._running = True
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[99] * 6, candidates=tight)
        return SimpleNamespace(logits=None, predictions=[21, 22, 23, 24, 25, 26], candidates=None)

    plan, pager = _plan([[[32, 1, 2, 3, 4, 5]] * 6], [[[1, 2, 3, 4, 5, 6]] * 6])
    pager._running = False

    def abandon_token():
        if not pager._running:
            raise RuntimeError("no token is running")
        pager._running = False
        pager.abandoned += 1

    pager.abandon_token = abandon_token
    owner, commits = _engine(verify, plan, doubt=True)

    def commit(count):
        commits.append(count)
        pager._running = False
        owner.base.drive.next_position = owner.base.position + count

    owner.verifier.commit = commit
    controller = SimpleNamespace(epsilon=0.005, resident_only=True)
    owner.base.drive.model.blocks = [
        SimpleNamespace(ffn=SimpleNamespace(backend=SimpleNamespace(residency_bias=controller)))
    ]

    def use_exact_bias(drive):
        def restore():
            if pager._running:
                raise RuntimeError("bias preparation requires an unreserved segment publication permit")
            restored.append("after-commit")

        return restore

    monkeypatch.setattr(serving_bias, "use_exact_bias", use_exact_bias)
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert calls["n"] == 2 and commits == [6]
    assert restored == ["after-commit"]
    assert pager.abandoned == 1 and not pager._running


def test_bias_restore_flushes_a_deferred_token_end(monkeypatch):
    """Finish-pipe commit leaves the token running. The bias publish waits for that flush."""
    import models.demos.blackhole.deepseek_v41.tt.serving_bias as serving_bias

    calls = {"n": 0}
    flushed = {"n": 0}
    tight = [([0.0, 0.0], [7, 8])] * 6
    restored = []

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        pager._running = True
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[99] * 6, candidates=tight)
        return SimpleNamespace(logits=None, predictions=[21, 22, 23, 24, 25, 26], candidates=None)

    plan, pager = _plan([[[32, 1, 2, 3, 4, 5]] * 6], [[[1, 2, 3, 4, 5, 6]] * 6])
    pager._running = False

    def abandon_token():
        if not pager._running:
            raise RuntimeError("no token is running")
        pager._running = False
        pager.abandoned += 1

    def flush():
        flushed["n"] += 1
        pager._running = False

    pager.abandon_token = abandon_token
    plan.flush_pending_rows = flush
    owner, commits = _engine(verify, plan, doubt=True)

    def commit(count):
        commits.append(count)
        pager._running = True
        owner.base.drive.next_position = owner.base.position + count

    owner.verifier.commit = commit
    controller = SimpleNamespace(epsilon=0.005, resident_only=True)
    owner.base.drive.model.blocks = [
        SimpleNamespace(ffn=SimpleNamespace(backend=SimpleNamespace(residency_bias=controller)))
    ]

    def use_exact_bias(drive):
        def restore():
            if pager._running:
                raise RuntimeError("bias preparation requires an unreserved segment publication permit")
            restored.append("after-flush")

        return restore

    monkeypatch.setattr(serving_bias, "use_exact_bias", use_exact_bias)
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert flushed["n"] == 1 and restored == ["after-flush"]
    assert not pager._running


def test_bias_restore_abandons_a_replay_that_fails(monkeypatch):
    import models.demos.blackhole.deepseek_v41.tt.serving_bias as serving_bias

    calls = {"n": 0}
    tight = [([0.0, 0.0], [7, 8])] * 6
    restored = []

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        pager._running = True
        if calls["n"] == 1:
            return SimpleNamespace(logits=None, predictions=[99] * 6, candidates=tight)
        raise RuntimeError("replay failed")

    plan, pager = _plan([[[32, 1, 2, 3, 4, 5]] * 6], [[[1, 2, 3, 4, 5, 6]] * 6])
    pager._running = False

    def abandon_token():
        if not pager._running:
            raise RuntimeError("no token is running")
        pager._running = False
        pager.abandoned += 1

    pager.abandon_token = abandon_token
    owner, _ = _engine(verify, plan, doubt=True)
    controller = SimpleNamespace(epsilon=0.005, resident_only=True)
    owner.base.drive.model.blocks = [
        SimpleNamespace(ffn=SimpleNamespace(backend=SimpleNamespace(residency_bias=controller)))
    ]

    def use_exact_bias(drive):
        def restore():
            if pager._running:
                raise RuntimeError("bias preparation requires an unreserved segment publication permit")
            restored.append("abandoned")

        return restore

    monkeypatch.setattr(serving_bias, "use_exact_bias", use_exact_bias)
    with pytest.raises(RuntimeError, match="replay failed"):
        owner.decode_batch(6)
    assert owner.base.poisoned is True
    assert pager.abandoned == 2 and not pager._running
    assert restored == ["abandoned"]


def test_default_trigger_does_not_request_the_candidate_pool():
    """The pool readback is the plain-pass cost. Loop signals decide from the argmax."""
    seen = []

    def verify(tokens, position, candidates=False):
        seen.append(candidates)
        return SimpleNamespace(logits=None, predictions=[9] * len(tokens), candidates=None)

    plan, pager = _plan([[[1, 2, 3, 4, 5, 6]]], [[[1, 2, 3, 4, 5, 6]]])
    owner, _ = _engine(verify, plan)
    assert owner.decode_batch(1) == [9]
    assert seen == [False]
    assert pager.abandoned == 0


def test_wide_trigger_requests_the_candidate_pool_on_a_greedy_pass():
    seen = []

    def verify(tokens, position, candidates=False):
        seen.append(candidates)
        return SimpleNamespace(
            logits=None,
            predictions=[9] * len(tokens),
            candidates=[([5.0, 0.0], [9, 8])] * len(tokens),
        )

    plan, _ = _plan([[[1, 2, 3, 4, 5, 6]]], [[[1, 2, 3, 4, 5, 6]]])
    owner, _ = _engine(verify, plan, doubt=True)
    assert owner.decode_batch(1) == [9]
    assert seen == [True]


def test_a_jump_replays_from_the_argmax_without_the_pool():
    """A confirmed jump replays from the argmax and does not read the pool."""
    calls = {"n": 0}

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        assert candidates is False
        return SimpleNamespace(logits=None, predictions=[21] * len(tokens), candidates=None)

    plan, pager = _plan([[[32, 1, 2, 3, 4, 5]] * 6], [[[1, 2, 3, 4, 5, 6]] * 6])
    owner, _ = _engine(verify, plan)
    owner.drafter.draft = lambda *args, count, head, **kwargs: [21] * count
    owner._pass_lengths = [1, 1, 1, 1]
    owner._jump_seen = True
    assert owner.decode_batch(6) == [21, 21, 21, 21, 21, 21]
    assert calls["n"] == 2 and pager.abandoned == 1
    assert owner._last_exact["exact_reason"] == "jump"


def test_loop_only_verify_does_not_read_candidates_while_exact_is_active():
    from models.demos.blackhole.deepseek_v41.server.speculative_engine import LiveRowVerifier

    reads = {"n": 0}

    def candidates():
        reads["n"] += 1
        return [([1.0, 0.0], [4, 5])] * 5

    plan = SimpleNamespace(
        token_top=object(),
        token_rows=object(),
        candidates=candidates,
        tokens=lambda: [4, 5, 6, 7, 8],
    )
    trace = SimpleNamespace(exact_active=True, step_rows=lambda tokens, position: plan)
    verifier = LiveRowVerifier(SimpleNamespace(trace=trace), 5)
    result = verifier.verify([1, 2], 10)
    assert reads["n"] == 0 and result.predictions == [4, 5] and result.candidates is None
    verifier.verify([1], 10, candidates=True)
    assert reads["n"] == 1


def test_default_trigger_skips_a_tie_and_replays_a_jump():
    """Margin 0 and top probability 0 are the engine default. A tie is not a redo.
    A long pass redoes only after an earlier jump in the reply."""
    calls = {"n": 0}

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return SimpleNamespace(
                logits=None, predictions=[99], candidates=[([0.0, 0.0], [7, 8])]
            )
        wide = [([4.0, 0.0], [21, 8])] * len(tokens)
        return SimpleNamespace(logits=None, predictions=[21] * len(tokens), candidates=wide)

    plan, pager = _plan([[[32, 1, 2, 3, 4, 5]] * 6], [[[1, 2, 3, 4, 5, 6]] * 6])
    owner, _ = _engine(verify, plan)
    assert owner.exact_margin == 0.0 and owner.exact_top_prob == 0.0
    assert owner.decode_batch(1) == [99]
    assert calls["n"] == 1 and pager.abandoned == 0

    owner.drafter.draft = lambda *args, count, head, **kwargs: [21] * count
    owner._pass_lengths = [1, 1, 1, 1]
    owner._jump_seen = True
    assert owner.decode_batch(6) == [21, 21, 21, 21, 21, 21]
    assert calls["n"] == 3 and pager.abandoned == 1
    assert owner._last_exact["exact_reason"] == "jump"


class _Score:
    def __init__(self, value, bucket):
        self.value = value
        self.bucket = bucket

    def __float__(self):
        self.bucket["floats"] += 1
        return float(self.value)


class _Pool:
    """A stand-in for a torch row: argmax is one call, and walking it is the tax."""

    def __init__(self, scores, bucket):
        self.scores = scores
        self.bucket = bucket

    def __iter__(self):
        self.bucket["walks"] += 1
        return iter(self.scores)

    def __len__(self):
        return len(self.scores)

    def __getitem__(self, index):
        return self.scores[index]

    def argmax(self):
        return max(range(len(self.scores)), key=lambda i: self.scores[i].value)


class _Pick:
    def choose(self, values, tokens, earlier=()):
        return int(tokens[int(values.argmax())])


def _sampled(owner):
    owner.sampling_ready = True
    owner.set_sampler(_Pick())
    owner.exact_margin = 0.0
    owner.exact_top_prob = 0.0


def test_a_loop_only_sampled_pass_does_not_walk_the_pool():
    bucket = {"walks": 0, "floats": 0}

    def row(token):
        scores = [_Score(0.0, bucket), _Score(5.0, bucket)]
        return _Pool(scores, bucket), [8, token]

    def verify(tokens, position, candidates=False):
        assert candidates is True
        return SimpleNamespace(logits=None, predictions=None, candidates=[row(21) for _ in tokens])

    plan, _ = _plan([[[1, 2, 3, 4, 5, 6]]], [[[1, 2, 3, 4, 5, 6]]])
    owner, _ = _engine(verify, plan)
    _sampled(owner)
    assert owner.decode_batch(1) == [21]
    assert bucket["walks"] == 0 and bucket["floats"] == 0


def test_a_confirmed_sampled_jump_does_not_walk_the_pool(capsys):
    bucket = {"walks": 0, "floats": 0}
    calls = {"n": 0}
    ids = [21, 22, 23, 24, 25, 21]

    def verify(tokens, position, candidates=False):
        calls["n"] += 1
        assert candidates is True
        pools = []
        for token in ids[: len(tokens)]:
            scores = [_Score(0.0, bucket), _Score(4.0, bucket)]
            pools.append((_Pool(scores, bucket), [8, token]))
        return SimpleNamespace(logits=None, predictions=None, candidates=pools)

    plan, pager = _plan([[[32, 1, 2, 3, 4, 5]] * 6], [[[1, 2, 3, 4, 5, 6]] * 6])
    owner, _ = _engine(verify, plan)
    owner.drafter.draft = lambda *args, count, head, **kwargs: [21, 22, 23, 24, 25][:count]
    owner._pass_lengths = [1, 1, 1, 1]
    owner._jump_seen = True
    _sampled(owner)
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 21]
    assert calls["n"] == 2 and pager.abandoned == 1
    assert bucket["walks"] == 0 and bucket["floats"] == 0
    assert owner._last_exact["exact_reason"] == "jump"
    assert owner._last_exact["exact_rows"] == [0]
    assert "EXACT_PASS" in capsys.readouterr().out


def test_a_positive_margin_still_walks_the_pool():
    bucket = {"floats": 0}

    def verify(tokens, position, candidates=False):
        return SimpleNamespace(
            logits=None,
            predictions=[9],
            candidates=[([_Score(1.0, bucket), _Score(0.0, bucket)], [9, 8])],
        )

    plan, _ = _plan([[[1, 2, 3, 4, 5, 6]]], [[[1, 2, 3, 4, 5, 6]]])
    owner, _ = _engine(verify, plan)
    owner.exact_margin = 1.0
    owner.exact_top_prob = 0.0
    assert owner.decode_batch(1) == [9]
    assert bucket["floats"] == 2


def test_a_sampled_mismatch_logs_the_written_token_against_the_argmax(capsys):
    class _Second:
        def choose(self, values, tokens, earlier=()):
            return int(tokens[1])

    def verify(tokens, position, candidates=False):
        assert candidates is True
        return SimpleNamespace(logits=None, predictions=None, candidates=[([5.0, 0.0], [100, 83])])

    plan, _ = _plan([[[1, 2, 3, 4, 5, 6]]], [[[1, 2, 3, 4, 5, 6]]])
    owner, _ = _engine(verify, plan)
    _sampled(owner)
    owner.set_sampler(_Second())
    assert owner.decode_batch(1) == [83]
    wrote = json.loads(next(line for line in capsys.readouterr().out.splitlines() if line.startswith("WROTE ")).split(" ", 1)[1])
    assert wrote["position"] == 10
    row = wrote["rows"][0]
    assert row["argmax"] == 100 and row["written"] == 83 and row["match"] is False
    assert row["gap"] == 5.0 and row["prob"] == 0.9933
    assert row["off"] == 5.0 and row["rank"] == 2
