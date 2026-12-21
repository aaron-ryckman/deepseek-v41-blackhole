"""Greedy-only Markov scoring contracts without accelerator access."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.dspark import DSparkDrafter


def drafter_fixture():
    drafter = DSparkDrafter.__new__(DSparkDrafter)
    embed = torch.nn.Embedding.from_pretrained(
        torch.tensor([[0, 0], [1, 0], [0, 1], [1, 1], [2, -1]], dtype=torch.bfloat16)
    )
    head = NS(weight=torch.tensor([[0, 0], [0.3, 0.1], [-0.2, 0.4], [0.1, -0.3], [0.6, 0.2]], dtype=torch.float32))
    last = NS(
        markov_head=NS(embed=embed, head=head),
        confidence_head=NS(proj=NS(weight=torch.tensor([[0.0, 0.0, 0.5, -0.25]]))),
        attn=NS(freqs_cis=torch.ones(64, 1, dtype=torch.complex64)),
    )
    drafter.model, drafter.args, drafter.block_size = NS(mtp=[last]), NS(dim=2, dspark_noise_token_id=0), 5
    rows = [
        (torch.tensor([0.2, 0.8, -0.1, 0.3]), torch.tensor([4, 1, 3, 2])),
        (torch.tensor([0.6, 0.2, 0.3, 0.1]), torch.tensor([2, 4, 1, 3])),
    ]
    calls = []

    def score(base, selected, previous):
        calls.append(previous.clone())
        return base + selected @ previous.float().reshape(-1)

    drafter.device = NS(
        run=lambda *a, **kw: rows, hidden_confidence=[0.5, -0.5], markov_scorer=object(), score_markov=score
    )
    drafter.embedding_table = torch.zeros(5, 2)
    drafter._resident_markov = lambda markov: None
    drafter._sampled_request = False
    return drafter, calls


@pytest.mark.parametrize("direct", ["0", "1"])
def test_greedy_device_stage_preserves_serial_seed_alternatives_and_confidence(monkeypatch, direct):
    monkeypatch.setenv("QWEN38_DS41_MARKOV_DIRECT", direct)
    drafter, calls = drafter_fixture()
    monkeypatch.setenv("QWEN38_DS41_DEVICE_MARKOV", "0")
    reference = drafter.draft(1, None, 2, count=2)
    alts, confidence = list(drafter.last_alts), list(drafter.last_confidence)
    monkeypatch.setenv("QWEN38_DS41_DEVICE_MARKOV", "1")
    actual = drafter.draft(1, None, 2, count=2)
    assert len(calls) == 2 and actual == reference
    assert drafter.last_alts == alts and drafter.last_confidence == confidence
    embed = drafter.model.mtp[-1].markov_head.embed.weight
    assert torch.equal(calls[0].reshape(-1), embed[1])
    assert torch.equal(calls[1].reshape(-1), embed[actual[0]])


@pytest.mark.parametrize("sampled,no_markov", [(True, "0"), (False, "1")])
def test_sampled_and_disabled_markov_never_call_device_scorer(monkeypatch, sampled, no_markov):
    drafter, calls = drafter_fixture()
    drafter._sampled_request = sampled
    monkeypatch.setenv("QWEN38_DS41_DEVICE_MARKOV", "1")
    monkeypatch.setenv("QWEN38_DS41_DRAFT_NO_MARKOV", no_markov)
    drafter.draft(1, None, 2, count=2)
    assert not calls


def test_request_mode_is_set_for_sampled_and_return_to_greedy(monkeypatch):
    from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine

    engine = DSparkDeviceEngine.__new__(DSparkDeviceEngine)
    engine.sampling_ready, engine.drafter = True, NS()
    monkeypatch.setenv("QWEN38_DS41_DEVICE_MARKOV", "1")
    engine.set_sampler(object())
    assert engine.drafter._sampled_request is True
    engine.set_sampler(None)
    assert engine.drafter._sampled_request is False


def test_device_buffers_preserve_all_candidates_and_stable_outputs(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.device_markov import DeviceMarkovScorer

    uploads, writes, operations = [], [], []

    def upload(value, **kw):
        assert value.dtype == torch.float32 and kw["dtype"] == "fp32"
        uploads.append(value.clone())
        return uploads[-1]

    def matmul(a, b, **kw):
        operations.append("matmul")
        assert kw["dtype"] == "fp32" and kw["compute_kernel_config"] == "hifi4"
        kw["optional_output_tensor"].copy_(a @ b)
        return kw["optional_output_tensor"]

    def add(a, b, **kw):
        operations.append("add")
        kw["output_tensor"].copy_(a + b)
        return kw["output_tensor"]

    monkeypatch.setitem(sys.modules, "ttnn", NS(float32="fp32", matmul=matmul, add=add))
    plan = NS(
        upload=upload,
        write=lambda value, target: (target.copy_(value), writes.append(value.clone())),
        read=lambda value: value.clone(),
        model=NS(head=NS(kernel="hifi4")),
    )
    scorer = DeviceMarkovScorer(plan, rank=3, candidates=512)
    allocations = len(uploads)
    base = torch.linspace(-2, 2, 512)
    head = torch.arange(512 * 3, dtype=torch.float32).reshape(512, 3) / 100
    seed = torch.tensor([0.1234567, -0.3, 0.1])
    expected = base + head @ seed
    for count in (512, 17):
        scores = scorer.score(base[:count], head[:count], seed)
        torch.testing.assert_close(scores, expected[:count])
    assert len(uploads) == allocations == 5 and len(writes) == 6
    assert operations == ["matmul", "add"] * 3  # startup warm plus two rows
    with pytest.raises(ValueError):
        scorer.score(torch.zeros(513), torch.zeros(513, 3), seed)


def test_redraft_preserves_both_device_scoring_budgets(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tests.test_speculative_engine import engine

    owner, _, _, _ = engine([21, 22, 23], drafts=1, redraft=1)
    owner._rings_sent = True
    owner.drafter.device = NS(last_budget={}, queue=lambda *args: None)
    waves = []

    def draft(seed, taps, position, *, count, head, overlap=None):
        waves.append(seed)
        owner.drafter.device.last_budget = dict(
            write_ms=1.0, trace_ms=2.0, read_ms=3.0, markov_device_ms=4.0, markov_device_calls=1
        )
        return [seed + 1]

    owner.drafter.draft = draft
    monkeypatch.setenv("QWEN38_DS41_DEVICE_MARKOV", "1")
    owner.decode_batch(3)
    assert len(waves) == 2
    assert owner.drafter.device.last_budget["markov_device_ms"] == 8.0
    assert owner.drafter.device.last_budget["markov_device_calls"] == 2
