"""Host equivalence of striped selection and page-wise hyper-connection updates."""

import importlib.util
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.hc import hc_post_host


@pytest.fixture
def host(monkeypatch):
    # The host helpers share modules with kernel builders. Fail on any use of the latter.
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace())
    monkeypatch.setitem(sys.modules, "models.demos.blackhole.qwen38_flash_next.ttnn.fused", SimpleNamespace(program=None))

    def load(name):
        path = Path(__file__).resolve().parents[1] / "tt/fused" / name / "__init__.py"
        spec = importlib.util.spec_from_file_location("models.demos.blackhole.deepseek_v41.tt.fused." + name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return SimpleNamespace(stripes=load("topk_stripes"), pages=load("hc_post_pages"))


def test_chunk_ranges_follow_split_work(host):
    chunk_ranges = host.stripes.chunk_ranges
    assert chunk_ranges(5, 3) == [(0, 2), (2, 4), (4, 5)]
    assert chunk_ranges(4, 4) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert chunk_ranges(4, 2) == [(0, 2), (2, 4)]
    assert chunk_ranges(1, 2) == []


def test_stripe_count_fits_one_core_per_unit(host):
    stripe_count = host.stripes.stripe_count
    assert stripe_count(4, 5, 110) == 4
    assert stripe_count(4, 9, 110) == 4
    assert stripe_count(4, 32, 110) == 3
    assert stripe_count(2, 32, 110) == 2
    assert stripe_count(1, 5, 110) == 0
    assert stripe_count(4, 60, 110) == 0


def test_stripe_merge_matches_one_pass_including_ties(host):
    K, select_topk = host.stripes.K, host.stripes.select_topk
    stripe_merge, chunk_ranges = host.stripes.stripe_merge, host.stripes.chunk_ranges
    rng = random.Random(12)
    width, chunk = 2560, 512
    scores = [rng.uniform(-3.0, 3.0) for _ in range(width)]
    scores[10] = scores[2000] = 1.25
    scores[40] = scores[41] = scores[900] = -0.5
    scores[50] = float("nan")
    scores[60] = float("-inf")
    scores[70] = float("inf")
    for length in (None, 1500, 512, 2560, 1):
        one = select_topk(scores, K, length)
        chunks = width // chunk
        for stripes in (2, 3, 4):
            assert stripe_merge(scores, chunk_ranges(chunks, stripes), K, chunk, length) == one
        if length is None and len(set(scores)) == len(scores):
            picked = torch.topk(torch.tensor(scores), K).indices.tolist()
            assert set(one[:K]) == set(picked)


def test_unique_scores_match_torch_topk_set(host):
    K, select_topk = host.stripes.K, host.stripes.select_topk
    stripe_merge, chunk_ranges = host.stripes.stripe_merge, host.stripes.chunk_ranges
    rng = random.Random(4)
    scores = [index + rng.random() for index in range(2048)]
    one = select_topk(scores, K, 1800)
    picked = torch.topk(torch.tensor(scores[:1800]), K).indices.tolist()
    assert set(one[:K]) == set(picked)
    assert stripe_merge(scores, chunk_ranges(4, 3), K, 512, 1800) == one


def test_page_set_matches_tile_major_order_without_overlap(host):
    page_units, tile_major_pages = host.pages.page_units, host.pages.tile_major_pages
    core_spans = host.pages.core_spans
    for rows, tiles in ((1, 4), (5, 160), (9, 160), (32, 8)):
        units = page_units(rows, tiles)
        assert len(units) == len(set(units)) == rows * tiles
        assert set(units) == set(tile_major_pages(rows, tiles))
        for cores in (1, 7, 110, rows * tiles):
            if cores > rows * tiles:
                continue
            owned = []
            for first, count in core_spans(rows * tiles, cores):
                owned.extend(range(first, first + count))
            assert owned == list(range(rows * tiles))


def test_post_tiles_match_the_full_host_call():
    torch.manual_seed(7)
    rows, width = 5, 128
    x = torch.randn(1, 1, rows, width)
    residual = torch.randn(1, rows, 4, width)
    post = torch.randn(1, 1, rows, 4)
    comb = torch.randn(1, rows, 4, 4)
    full = hc_post_host(x, residual, post, comb)
    parts = [
        hc_post_host(x[..., start : start + 32], residual[..., start : start + 32], post, comb)
        for start in range(0, width, 32)
    ]
    assert torch.equal(torch.cat(parts, dim=-1), full)
    one = hc_post_host(x[:, :, :1], residual[:, :1], post[:, :, :1], comb[:, :1])
    assert torch.equal(
        hc_post_host(x[:, :, :1, :32], residual[:, :1, :, :32], post[:, :, :1], comb[:, :1]),
        one[..., :32],
    )
