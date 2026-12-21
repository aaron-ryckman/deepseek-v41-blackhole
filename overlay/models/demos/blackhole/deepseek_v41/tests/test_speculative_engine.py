"""CPU-only acceptance and pending-token contracts for the serving adapter."""

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine


class Taps:
    def __getitem__(self, index):
        return self


def logits_for(predictions, count):
    logits = torch.zeros(count, 100)
    logits[torch.arange(count), torch.tensor(predictions[:count])] = 1.0
    return logits


def engine(predictions, **options):
    base = SimpleNamespace(
        capacity=64,
        vocab_size=100,
        position=10,
        pending=20,
        prediction=20,
        logical_position=11,
        drive=SimpleNamespace(next_position=10),
        poisoned=False,
        trace=None,
    )
    base._room = lambda count: None

    def draft(input_token, main_hidden, position, *, count, head, overlap):
        assert input_token == base.pending and position == base.position - 1
        assert isinstance(main_hidden, Taps)
        assert head is None and overlap is None
        return [21, 22, 23, 24, 25][:count]

    drafter = SimpleNamespace(draft=draft, commit=lambda *args: None, device=None)
    commits = []
    rows = []

    def verify(tokens, position):
        rows.append(tokens)
        return SimpleNamespace(logits=logits_for(predictions, len(tokens)), predictions=None)

    def commit(count):
        commits.append(count)
        base.drive.next_position = 10 + count

    verifier = SimpleNamespace(
        prepare=lambda position: (None, 0.0), head=None, verify=verify, commit=commit, taps=lambda count: Taps()
    )
    result = DSparkDeviceEngine(base, drafter, verifier, **options)
    result._seeded, result._latest_taps = True, Taps()
    return result, base, rows, commits


def test_all_accepted_leaves_bonus_pending():
    owner, base, rows, commits = engine([21, 22, 23, 24, 25, 26])
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert rows == [[20, 21, 22, 23, 24, 25]]
    assert commits == [6] and base.position == 16 and base.pending == 26
    assert owner.summary()["acceptance_rate"] == 1


def test_rejection_commits_only_seed_and_accepted_rows():
    owner, base, _, commits = engine([21, 70, 23, 24, 25, 26])
    assert owner.decode_batch(6) == [21, 70]
    assert commits == [2] and base.position == 12 and base.pending == 70
    assert owner.summary()["drafts_accepted"] == 1


def test_eos_is_pending_and_later_accepted_rows_do_not_commit():
    owner, base, _, commits = engine([21, 22, 23, 24, 25, 26])
    assert owner.decode_batch(6, stop_ids=(22,)) == [21, 22]
    assert commits == [2] and base.pending == 22


def test_one_token_budget_verifies_seed_only():
    owner, base, rows, commits = engine([21])
    assert owner.decode_batch(1) == [21]
    assert rows == [[20]] and commits == [1] and base.pending == 21


def test_invalid_draft_count_refused():
    with pytest.raises(ValueError, match="draft count"):
        DSparkDeviceEngine(None, None, None, drafts=0)


def test_margin_keeps_a_draft_near_the_best_logit():
    owner, base, _, commits = engine([21, 70, 23, 24, 25, 26], margin=2.0)
    assert owner.decode_batch(6) == [21, 22, 23, 24, 25, 26]
    assert commits == [6] and base.pending == 26
