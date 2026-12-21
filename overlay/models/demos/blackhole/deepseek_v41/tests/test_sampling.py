"""CPU-only contracts for sampled decoding: the candidate sampler, exact draft acceptance and the request defaults."""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41.server.main import ModelProfile, parser
from models.demos.blackhole.deepseek_v41.server.sampling import DS41Sampler
from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_http import parse_chat_request


def parameters(**fields):
    base = dict(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0)
    return SimpleNamespace(**{**base, **fields})


def sampler(seed=0, **fields):
    return DS41Sampler(parameters(**fields), torch.Generator().manual_seed(seed))


def frequencies(choose, draws):
    counts = Counter(choose() for _ in range(draws))
    return {token: count / draws for token, count in counts.items()}


POOL = (torch.tensor([2.0, 1.0, 0.0, -1.0]), torch.tensor([7, 3, 11, 5]))


def test_temperature_one_follows_the_softmax():
    s = sampler()
    seen = frequencies(lambda: s.choose(*POOL), 20000)
    expected = torch.softmax(POOL[0], dim=0)
    for token, p in zip(POOL[1].tolist(), expected.tolist()):
        assert abs(seen.get(token, 0) - p) < 0.015


def test_low_temperature_sharpens_and_top_k_cuts():
    s = sampler(temperature=0.25)
    assert frequencies(lambda: s.choose(*POOL), 2000).get(7, 0) > 0.95
    s = sampler(top_k=2)
    assert set(frequencies(lambda: s.choose(*POOL), 2000)) == {7, 3}


def test_top_p_keeps_the_smallest_head_reaching_it():
    probabilities = torch.softmax(POOL[0], dim=0)  # 0.64, 0.24, 0.09, 0.03
    s = sampler(top_p=float(probabilities[0]) + 0.01)
    assert set(frequencies(lambda: s.choose(*POOL), 2000)) == {7, 3}
    s = sampler(top_p=0.5)
    assert set(frequencies(lambda: s.choose(*POOL), 500)) == {7}


def test_min_p_keeps_tokens_at_least_the_scaled_top():
    values = torch.tensor([4.0, 3.0, 2.0, 0.0, -1.0, -8.0])
    tokens = torch.arange(len(values))
    probabilities = torch.softmax(values, dim=0)
    min_p = 0.05
    kept = {int(token) for token, p in zip(tokens, probabilities) if float(p) >= min_p * float(probabilities.max())}
    assert kept < set(tokens.tolist())  # the tail is actually cut, so the check is not vacuous
    s = sampler(min_p=min_p)
    assert set(frequencies(lambda: s.choose(values, tokens), 4000)) == kept


def test_presence_penalty_counts_output_and_earlier_rows():
    s = sampler(temperature=0.05, presence_penalty=2.0)
    assert s.choose(*POOL) == 7
    s.emitted(7)
    assert s.choose(*POOL) == 3
    assert s.choose(*POOL, earlier=[3]) == 11


def test_same_seed_same_draws():
    a, b = sampler(seed=5), sampler(seed=5)
    assert [a.choose(*POOL) for _ in range(50)] == [b.choose(*POOL) for _ in range(50)]


def test_tokens_past_the_vocabulary_are_never_drawn():
    s = DS41Sampler(parameters(), torch.Generator().manual_seed(0), vocab_size=8)
    assert set(frequencies(lambda: s.choose(*POOL), 2000)) <= {7, 3, 5}


class Taps:
    def __getitem__(self, index):
        return self


def sampled_engine(rows_logits, drafts=(21, 22, 23, 24)):
    base = SimpleNamespace(
        capacity=64, vocab_size=100, position=10, pending=20, prediction=20, logical_position=11,
        drive=SimpleNamespace(next_position=10), poisoned=False, trace=None,
    )
    base._room = lambda count: None
    # decode_batch always passes overlap (None unless the host pipe is on).
    drafter = SimpleNamespace(
        draft=lambda *args, count, head, overlap=None: list(drafts)[:count],
        commit=lambda *args: None,
        device=None,
    )

    def verify(tokens, position, candidates=False):
        assert candidates
        pools = [(row, torch.arange(row.shape[-1])) for row in rows_logits[: len(tokens)]]
        return SimpleNamespace(logits=None, predictions=None, candidates=pools)

    def commit(count):
        base.drive.next_position = 10 + count

    verifier = SimpleNamespace(prepare=lambda position: (None, 0.0), head=None, verify=verify, commit=commit, taps=lambda count: Taps())
    owner = DSparkDeviceEngine(base, drafter, verifier, drafts=len(drafts))
    owner._seeded, owner._latest_taps = True, Taps()
    owner.sampling_ready = True
    return owner, base


def peaked(*tokens, size=100):
    """Rows whose distribution is all but certain of one token each."""
    rows = torch.full((len(tokens), size), -50.0)
    rows[torch.arange(len(tokens)), torch.tensor(tokens)] = 50.0
    return rows


def test_sampled_rows_keep_drafts_while_they_match():
    owner, base = sampled_engine(peaked(21, 22, 70, 24, 25))
    owner.set_sampler(sampler())
    assert owner.decode_batch(6) == [21, 22, 70]
    assert base.pending == 70 and base.position == 13


def test_sampled_rows_all_matching_draw_the_bonus_row():
    owner, base = sampled_engine(peaked(21, 22, 23, 24, 26))
    owner.set_sampler(sampler())
    assert owner.decode_batch(6) == [21, 22, 23, 24, 26]


def test_sampled_stop_token_ends_the_pass():
    owner, _ = sampled_engine(peaked(21, 22, 23, 24, 25))
    owner.set_sampler(sampler())
    assert owner.decode_batch(6, stop_ids=(22,)) == [21, 22]


def test_accept_rule_is_exact():
    """The first emitted token follows the target's row-0 distribution whatever the draft says."""
    row0 = torch.tensor([1.0, 0.5, 0.0] + [-30.0] * 97)
    rows = torch.stack([row0] + [torch.zeros(100)] * 4)
    target = torch.softmax(row0, dim=0)[:3]
    counts = Counter()
    s = sampler(seed=3)
    for _ in range(6000):
        owner, _ = sampled_engine(rows, drafts=(1, 2, 3, 4))
        owner.set_sampler(s)
        counts[owner.decode_batch(6)[0]] += 1
    for token in range(3):
        assert abs(counts[token] / 6000 - float(target[token])) < 0.02


def test_min_p_speculative_acceptance_matches_the_plain_draw():
    """The emitted token is the plain min_p draw, including when the draft sits in the cut tail.

    A second distribution for the accept decision would keep that tail draft or consume an extra
    random number, and the two sequences would split.
    """
    head = torch.tensor([4.0, 3.0, 2.0, 0.0, -1.0, -8.0])
    row = torch.full((100,), -30.0)
    row[: head.numel()] = head
    rows = torch.stack([row, *[torch.full((100,), -30.0) for _ in range(4)]])
    min_p = 0.05
    probabilities = torch.softmax(row, dim=0)
    threshold = min_p * float(probabilities.max())
    kept = {token for token, p in enumerate(probabilities.tolist()) if p >= threshold}
    assert 1 in kept and 5 not in kept  # a head token stays; the draft's token is cut
    plain = sampler(seed=11, min_p=min_p)
    spec = sampler(seed=11, min_p=min_p)
    ids = torch.arange(100)
    seen = set()
    for _ in range(400):
        owner, _ = sampled_engine(rows, drafts=(5, 6, 7, 8))
        owner.set_sampler(spec)
        emitted = owner.decode_batch(6)[0]
        assert emitted == plain.choose(row, ids)
        assert emitted in kept
        seen.add(emitted)
    assert len(seen) >= 2


def test_min_p_still_accepts_a_draft_that_is_the_draw():
    owner, base = sampled_engine(peaked(21, 22, 70, 24, 25))
    owner.set_sampler(sampler(min_p=0.5))
    assert owner.decode_batch(6) == [21, 22, 70]
    assert base.pending == 70 and base.position == 13


def test_set_sampler_needs_the_candidate_scan():
    owner, _ = sampled_engine(peaked(21))
    owner.sampling_ready = False
    with pytest.raises(ValueError, match="candidate scan"):
        owner.set_sampler(sampler())


def profile(default=(1.0, 1.0)):
    return ModelProfile("m", (1,), 2, default_sampling=default)


def test_no_temperature_takes_deepseek_defaults():
    document = profile().normalize_request({"messages": []})
    assert document["temperature"] == 1.0 and document["top_p"] == 1.0 and document["top_k"] == 0
    assert document["min_p"] == 0.0


def ask(document, default=(1.0, 1.0, 0.05)):
    return parse_chat_request(
        {"messages": [{"role": "user", "content": "hi"}], **document},
        seed=1,
        model_profile=profile(default),
    )["sampling"]


def test_request_min_p_reaches_the_sampler():
    parsed = ask({"temperature": 1.0, "min_p": 0.2}, default=(1.0, 1.0, 0.05))
    assert parsed.min_p == 0.2
    assert DS41Sampler(parsed, torch.Generator().manual_seed(0)).min_p == 0.2
    # A named min_p wins over the server default when the request names no temperature.
    assert ask({"min_p": 0.2}).min_p == 0.2


def test_default_min_p_applies_only_when_temperature_is_absent():
    sampled = ask({})
    assert (sampled.temperature, sampled.top_p, sampled.min_p, sampled.top_k) == (1.0, 1.0, 0.05, 0)
    # An explicit temperature suppresses the server default for min_p.
    named = ask({"temperature": 1.0, "top_p": 1.0, "seed": 3})
    assert (named.temperature, named.top_p, named.min_p, named.seed) == (1.0, 1.0, 0.0, 3)
    assert ask({"temperature": 0.6}).min_p == 0.0
    assert ask({"greedy": True}) is None
    assert ask({"temperature": 0}) is None


def test_default_min_p_flag_defaults_off():
    bare = parser().parse_args(["--checkpoint", "c", "--cache-root", "r"])
    assert bare.default_min_p == 0.0
    set_ = parser().parse_args(["--checkpoint", "c", "--cache-root", "r", "--default-min-p", "0.05"])
    assert set_.default_min_p == 0.05


def test_explicit_greedy_stays_greedy():
    assert profile().normalize_request({"temperature": 0})["temperature"] == 0
    assert "temperature" not in profile().normalize_request({"greedy": True})


def test_explicit_fields_win_and_top_k_defaults_to_none():
    document = profile().normalize_request({"temperature": 0.6, "top_p": 0.9})
    assert (document["temperature"], document["top_p"], document["top_k"]) == (0.6, 0.9, 0)
    assert profile().normalize_request({"temperature": 0.6, "top_k": 20})["top_k"] == 20


def test_greedy_server_adds_nothing_and_logprobs_are_refused():
    assert profile(None).normalize_request({"messages": []}) == {"messages": []}
    with pytest.raises(ValueError, match="logprobs"):
        profile().normalize_request({"logprobs": True})


PIECES = {1: "<", 2: "｜DSML｜", 3: " calls>", 4: "\n", 5: "</", 6: "text", 7: "x", 8: "y"}
MARKUP_POOL = (torch.tensor([1.0, 0.9, 0.8]), torch.tensor([7, 8, 6]))


def markup_sampler(seed=0):
    return DS41Sampler(parameters(), torch.Generator().manual_seed(seed), decode=PIECES.__getitem__, greedy_markup=True)


def test_greedy_inside_tool_call_markup_and_sampled_outside():
    s = markup_sampler()
    assert len(frequencies(lambda: s.choose(*MARKUP_POOL), 300)) == 3  # text: sampled
    for token in (6, 1, 2, 3, 4):
        s.emitted(token)
    assert {s.choose(*MARKUP_POOL) for _ in range(200)} == {7}  # inside <｜DSML｜ calls>: the argmax
    for token in (5, 2, 3):
        s.emitted(token)
    assert len(frequencies(lambda: s.choose(*MARKUP_POOL), 300)) == 3  # closed: sampled again


def test_greedy_markup_counts_this_pass_earlier_rows():
    s = markup_sampler()
    assert {s.choose(*MARKUP_POOL, earlier=[1, 2]) for _ in range(200)} == {7}
    assert len(frequencies(lambda: s.choose(*MARKUP_POOL), 300)) == 3


def test_greedy_markup_breaks_ties_on_the_lowest_id():
    s = markup_sampler()
    for token in (1, 2, 3):
        s.emitted(token)
    assert s.choose(torch.tensor([2.0, 2.0, 1.0]), torch.tensor([9, 4, 1])) == 4
