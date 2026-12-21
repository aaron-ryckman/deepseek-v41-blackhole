"""CPU checks for per-row selection bookkeeping. No cards."""

from pathlib import Path

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.row_select import (
    INDEX_TOPK,
    blocks_hidden,
    own_segment_attention,
    per_row_slab,
    prepared_own_segment,
    row_lengths,
    row_select_mode,
    selection_mode,
    selection_overlap,
    slab_segment_mask,
    slab_slot,
    wide_segment_attention,
)

ROOT = Path(__file__).resolve().parents[1]


def test_row_lengths_follow_each_rows_causal_cut():
    assert row_lengths(10, 4, 2) == (5, 6, 6, 7)
    assert row_lengths(0, 1, 1) == (1,)
    with pytest.raises(ValueError):
        row_lengths(-1, 1, 1)
    with pytest.raises(ValueError):
        row_lengths(0, 1, 0)


def test_segment_mask_opens_only_that_rows_slab():
    mask = slab_segment_mask(3, k=4)
    assert mask.shape == (3, 12)
    for row in range(3):
        own = mask[row, row * 4 : (row + 1) * 4]
        assert torch.count_nonzero(own) == 0
        others = torch.cat((mask[row, : row * 4], mask[row, (row + 1) * 4 :]))
        assert torch.isneginf(others).all()
    assert slab_slot(2, 3, k=4) == 11
    with pytest.raises(ValueError):
        slab_slot(0, 4, k=4)


def test_overlap_accepts_an_exact_top_k_and_a_tie_at_the_cut():
    scores = torch.tensor([5.0, 4.0, 3.0, 3.0, 1.0])
    exact = selection_overlap([0, 1, 2], scores, 3)
    assert exact["ok"] is True and exact["overlap"] == 3 and exact["misses"] == []
    swapped = selection_overlap([0, 1, 3], scores, 3)
    assert swapped["overlap"] == 2 and swapped["ok"] is True and swapped["matched"] == 3
    worse = selection_overlap([0, 1, 4], scores, 3)
    assert worse["ok"] is False and 4 in worse["misses"] and worse["worst_ulps"] is not None
    copies = selection_overlap([0, 1, 1], scores, 3)
    assert copies["ok"] is False and copies["unique"] == 2 and copies["misses"] == []


def test_overlap_rejects_an_id_outside_the_scored_rows():
    found = selection_overlap([0, 1, 9], torch.tensor([4.0, 3.0, 2.0]), 3)
    assert found["ok"] is False and 9 in found["misses"]
    with pytest.raises(ValueError):
        selection_overlap([0, 1], torch.tensor([1.0, 2.0]), 3)


def test_prefill_stays_shared_until_a_prefill_mode_is_passed():
    assert selection_mode(True, "per-row") == "shared"
    assert selection_mode(False, "per-row") == "per-row"
    assert selection_mode(True, "shared", prefill_mode="per-row") == "per-row"
    with pytest.raises(ValueError):
        selection_mode(False, "both")


def test_explicit_row_select_wins_over_the_environment(monkeypatch):
    monkeypatch.delenv("DS41_ROW_SELECT", raising=False)
    monkeypatch.delenv("QWEN38_DS41_ROW_SELECT", raising=False)
    assert row_select_mode(None) == "shared"
    assert row_select_mode("") == "shared"
    monkeypatch.setenv("QWEN38_DS41_ROW_SELECT", "per-row")
    assert row_select_mode(None) == "per-row"
    assert row_select_mode("shared") == "shared"
    monkeypatch.setenv("DS41_ROW_SELECT", "shared")
    assert row_select_mode(None) == "shared"
    with pytest.raises(ValueError):
        row_select_mode("both")
    with pytest.raises(ValueError):
        row_select_mode(1)


def test_per_row_scores_one_program_and_topk_reads_that_rows_page():
    text = (ROOT / "tt" / "row_compressed.py").read_text()
    body = text[text.index("    def select_per_row(") : text.index("    def read_selection(")]
    assert "index_scores_rows(" in body
    assert "self.row_scores[ratio]" in body
    assert "self.row_length_words[ratio]" in body
    assert "precise=True" in body
    assert "ttnn.matmul" not in body
    assert "topk_live_enabled()" in body
    assert "self.row_length_words[ratio][row]" in body
    assert "row=row" in body
    assert "topk_large_indices(one, k=args.index_topk)" in body
    alloc = text[text.index("    def _allocate_per_row(") : text.index("    def _row_major(")]
    assert "self.row_scores" in alloc
    lengths = text[text.index("    def write_row_lengths(") : text.index("    def commit(")]
    assert "row_lengths(" in lengths
    assert "_write_length_word(self.row_length_words[ratio][row]" in lengths
    assert "valid_rows(" not in lengths
    select = text[text.index("    def select_per_row(") : text.index("    def read_selection(")]
    assert "row_valid" not in select
    live = (ROOT / "tt" / "fused" / "topk_live" / "__init__.py").read_text()
    assert "def topk_live(scores, length, k=K, *, row=0)" in live
    assert "[scores.buffer_address(), row, 1, width // K, chunk_bytes, width * 2, length.buffer_address()]" in live


def test_per_row_query_and_factors_are_one_call():
    text = (ROOT / "tt" / "row_compressed.py").read_text()
    body = text[text.index("    def select_per_row(") : text.index("    def read_selection(")]
    assert "self.project_query_rows(layer, qr)" in body
    assert "self.project_factor_rows(layer, x)" in body
    assert "qr[:, :, row" not in body
    assert "x[:, :, row" not in body
    query = text[text.index("    def project_query_rows(") : text.index("    def project_factor_rows(")]
    assert query.count("ttnn.linear(") == 1
    assert "rows_to_heads(" in query
    assert "rope_rows(heads, self.plan.phases[True], shared=self.rows == 1, target=not self.plan.prefill)" in query
    assert "scatter_query_rows(" in query
    assert "ttnn.copy" not in query
    query_kernel = (ROOT / "tt" / "fused" / "query_rows" / "kernels" / "scatter.cpp").read_text()
    assert "row * tiles_per_row + tile" in query_kernel
    query_host = (ROOT / "tt" / "fused" / "query_rows" / "__init__.py").read_text()
    assert "SLOTS = 32" in query_host
    assert "addresses.extend([0] * (SLOTS - n))" in query_host
    factor = text[text.index("    def project_factor_rows(") : text.index("    def select(")]
    assert factor.count("ttnn.linear(") == 1
    assert "program_config=cards.factor_program" in factor
    assert "scatter_factor_rows(" in factor
    assert "ttnn.copy" not in factor
    kernel = (ROOT / "tt" / "fused" / "factor_rows" / "kernels" / "scatter.cpp").read_text()
    swap = (ROOT / "tt" / "fused" / "row_heads" / "kernels" / "swap.cpp").read_text()
    formula = "return (row >> 4) * 1024 + (row & 15) * ROW_BYTES;"
    assert formula in kernel and formula in swap
    assert "row_offset(0)" in kernel
    host = (ROOT / "tt" / "fused" / "factor_rows" / "__init__.py").read_text()
    assert "SLOTS = 32" in host
    assert "addresses.extend([0] * (SLOTS - n))" in host
    shared = text[text.index("    def select(") : text.index("    def select_per_row(")]
    assert "project_query_rows" not in shared
    assert "qr[:, :, :1, :]" in shared
    plan = (ROOT / "tt" / "row_plan.py").read_text()
    assert ".phase_row" not in plan
    assert ".phase_row" not in text
    assert "rows_cards.project_query_rows(layer, qr)" in plan
    assert "rows_cards.project_factor_rows(layer, x)" in plan


def test_per_row_slab_is_one_select():
    text = (ROOT / "tt" / "row_compressed.py").read_text()
    body = text[text.index("    def select_per_row(") : text.index("    def read_selection(")]
    assert body.count("select_row_slab(") == 1
    assert body.index("for row in range(self.rows):") < body.index("select_row_slab(")
    assert "select_rows(" not in body
    assert "ttnn.concat" not in body
    assert "ttnn.repeat" not in body
    assert "_pack_segments" not in body
    assert "self.pieces" not in text
    shared = text[text.index("    def select(") : text.index("    def select_per_row(")]
    assert "select_row_slab" not in shared
    assert "select_rows(" in shared
    program = (ROOT / "tt" / "fused" / "compressed_rows" / "__init__.py").read_text()
    rows_kernel = program[program.index("def select_rows(") : program.index("def select_row_slab(")]
    assert "select_slab" not in rows_kernel
    assert 'KERNEL_DIR / "select_writer.cpp"' in rows_kernel
    slab = program[program.index("def select_row_slab(") :]
    assert 'KERNEL_DIR / "select_slab_reader.cpp"' in slab
    assert 'KERNEL_DIR / "select_slab_writer.cpp"' in slab
    assert 'KERNEL_DIR / "select_compute.cpp"' in slab
    assert "select_reader.cpp" not in slab
    assert "select_writer.cpp" not in slab
    writer = (ROOT / "tt" / "fused" / "compressed_rows" / "kernels" / "select_slab_writer.cpp").read_text()
    assert "(q * head_tiles + h) * width_tiles + band" in writer
    assert "NEGATIVE_INFINITY" in writer
    plan = (ROOT / "tt" / "row_plan.py").read_text()
    assert "select_row_slab(" in plan
    assert "select_pack" not in plan
    selected = plan[plan.index("self.slabs") : plan.index("self.masks")]
    assert '-float("inf")' in selected
    assert "rows_cards.pieces" not in plan


def test_shared_select_still_scores_row_zero_only():
    text = (ROOT / "tt" / "row_compressed.py").read_text()
    body = text[text.index("    def select(") : text.index("    def select_per_row(")]
    assert "return self.select_per_row" in body
    assert "index_scores_rows" not in body
    assert "qr[:, :, :1, :]" in body
    assert "x[:, :, :1, :]" in body
    plan = (ROOT / "tt" / "row_plan.py").read_text()
    assert "ttnn.repeat(self.selected[source], (1, self.rows, 1, 1))" in plan


def test_server_leaves_row_select_unset():
    from models.demos.blackhole.deepseek_v41.server.main import parser

    args = parser().parse_args(["--checkpoint", "c", "--cache-root", "r", "--engine", "stub"])
    assert args.row_select is None


def test_the_pass_start_cut_hides_blocks_a_later_row_has_finished():
    assert blocks_hidden(30403, 2, 2) == 1
    assert blocks_hidden(30403, 2, 1) == 2
    assert blocks_hidden(30546, 3, 2) == 2
    assert blocks_hidden(30546, 3, 1) == 3
    assert blocks_hidden(10, 0, 2) == 0
    with pytest.raises(ValueError):
        blocks_hidden(10, -1, 2)


def test_per_row_slab_is_one_segment_a_row():
    assert per_row_slab(9, 9 * INDEX_TOPK) is True
    assert per_row_slab(5, 5 * INDEX_TOPK) is True
    assert per_row_slab(1, INDEX_TOPK) is False
    assert per_row_slab(9, INDEX_TOPK) is False
    assert per_row_slab(32, INDEX_TOPK) is False
    assert per_row_slab(5, 640) is False
    with pytest.raises(ValueError):
        per_row_slab(5, 2560, k=0)


def test_own_segment_matches_the_wide_matmul_with_closed_columns():
    torch.manual_seed(0)

    def case(rows, k, ring=160, heads=2, dim=8):
        q = torch.randn(rows, heads, dim, dtype=torch.float64)
        cache = torch.randn(ring, dim, dtype=torch.float64)
        slab = torch.randn(rows * k, dim, dtype=torch.float64)
        mask = torch.full((rows, heads, ring + rows * k), -float("inf"), dtype=torch.float64)
        segment = slab.view(rows, k, dim)
        for row in range(rows):
            mask[row, :, : 16 + row] = 0.0
            own = slice(ring + row * k, ring + (row + 1) * k)
            mask[row, :, own] = 0.0
            mask[row, :, own][..., -3:] = -float("inf")
            mask[row, :, own][..., 1] = -float("inf")
            # Closed columns hold garbage. An open column stays a normal key.
            segment[row, -3:] = 1.0e6
            segment[row, 1] = -1.0e6
        cache[16 + rows - 1 :] = 1.0e6
        sink = torch.linspace(-1.5, 0.5, heads, dtype=torch.float64).view(1, heads, 1)
        wide = wide_segment_attention(q, cache, slab, mask, sink)
        narrow = own_segment_attention(q, cache, slab, mask, sink, k=k)
        assert wide.abs().sum() > 0
        assert torch.allclose(wide, narrow, rtol=1e-8, atol=1e-8)
        leaked = mask.clone()
        leaked[0, :, ring + k] = 0.0
        segment[1, 0] = 40.0
        assert not torch.allclose(
            wide_segment_attention(q, cache, slab, leaked, sink),
            own_segment_attention(q, cache, slab, leaked, sink, k=k),
            rtol=1e-4,
            atol=1e-4,
        )

    case(9, INDEX_TOPK)
    case(5, INDEX_TOPK)
    case(4, 32, ring=32, heads=1, dim=4)


def test_finish_keeps_the_wide_path_for_shared():
    plan = (ROOT / "tt" / "row_plan.py").read_text()
    finish = plan[plan.index("    def finish(") : plan.index("    def place(")]
    head, tail = finish.split("else:", 1)
    assert "self.own_segment(slab)" in head
    assert "self.score_own(" in head and "self.attend_own(" in head
    assert "self.score_own" not in tail and "self.attend_own" not in tail
    assert "combined = self.place(kv, select, keep, slab)" in tail
    assert "scores = self.score(q, combined, mask)" in tail
    assert "attended = self.attend(scores, combined)" in tail
    place = plan[plan.index("    def place(") : plan.index("    def score(")]
    assert "return base.cache if slab is None else ttnn.concat((base.cache, slab), dim=-2)" in place
    score = plan[plan.index("    def score(") : plan.index("    def attend(")]
    assert "score_own" not in score and "attend_own" not in score
    method = plan[plan.index("    def own_segment(") : plan.index("    def _own_rows(")]
    assert "prepared_own_segment(" in method
    assert "per_row_slab(" not in method


def test_prepared_segment_is_one_row_block():
    assert prepared_own_segment(9, (1, 9, INDEX_TOPK, 128)) is True
    assert prepared_own_segment(5, (1, 5, INDEX_TOPK, 128)) is True
    assert prepared_own_segment(9, (1, 1, 9 * INDEX_TOPK, 128)) is False
    assert prepared_own_segment(1, (1, 1, INDEX_TOPK, 128)) is False
    assert prepared_own_segment(9, (1, 9, 640, 128)) is False
    assert prepared_own_segment(32, (1, 32, INDEX_TOPK, 128)) is True
    assert prepared_own_segment(32, (1, 1, INDEX_TOPK, 128)) is False
    with pytest.raises(ValueError):
        prepared_own_segment(5, (1, 5, INDEX_TOPK, 128), k=0)


def test_explicit_prefill_select_wins_over_the_environment(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.row_select import prefill_select_mode

    monkeypatch.delenv("DS41_PREFILL_SELECT", raising=False)
    monkeypatch.delenv("QWEN38_DS41_PREFILL_SELECT", raising=False)
    monkeypatch.delenv("DS41_ROW_SELECT", raising=False)
    monkeypatch.delenv("QWEN38_DS41_ROW_SELECT", raising=False)
    assert prefill_select_mode(None) == "shared"
    assert prefill_select_mode("") == "shared"
    monkeypatch.setenv("QWEN38_DS41_PREFILL_SELECT", "per-row")
    assert prefill_select_mode(None) == "per-row"
    assert prefill_select_mode("shared") == "shared"
    assert row_select_mode(None) == "shared"
    monkeypatch.setenv("DS41_PREFILL_SELECT", "shared")
    assert prefill_select_mode(None) == "shared"
    monkeypatch.setenv("QWEN38_DS41_ROW_SELECT", "per-row")
    monkeypatch.delenv("QWEN38_DS41_PREFILL_SELECT", raising=False)
    monkeypatch.delenv("DS41_PREFILL_SELECT", raising=False)
    assert row_select_mode(None) == "per-row"
    assert prefill_select_mode(None) == "shared"
    with pytest.raises(ValueError):
        prefill_select_mode("both")
    with pytest.raises(ValueError):
        prefill_select_mode(1)


def test_server_leaves_prefill_select_unset():
    from models.demos.blackhole.deepseek_v41.server.main import parser

    args = parser().parse_args(["--checkpoint", "c", "--cache-root", "r", "--engine", "stub"])
    assert args.prefill_select is None
    assert args.row_select is None
    asked = parser().parse_args(
        ["--checkpoint", "c", "--cache-root", "r", "--engine", "stub", "--prefill-select", "per-row", "--row-select", "shared"]
    )
    assert asked.prefill_select == "per-row"
    assert asked.row_select == "shared"


def test_prompt_per_row_reuses_one_slab_and_still_scores_each_row():
    plan = (ROOT / "tt" / "row_plan.py").read_text()
    alloc = plan[plan.index("    def _allocate(") : plan.index("    def keep(")]
    assert "self.prefill and self.per_row" in alloc
    assert "{source: slab for source in self.sources}" in alloc
    assert "{source: selected for source in self.sources}" in alloc
    assert "{source: mask for source in self.sources}" in alloc
    assert "{source: segment for source in self.sources}" in alloc
    text = (ROOT / "tt" / "row_compressed.py").read_text()
    body = text[text.index("    def _allocate_per_row(") : text.index("    def _row_major(")]
    assert "self.row_valid = {}" in body
    assert 'getattr(plan, "prefill", False)' in body
    assert "self.row_scores" in body
    lengths = text[text.index("    def write_row_lengths(") : text.index("    def commit(")]
    assert "self.row_length_words.items()" in lengths
    live = (ROOT / "tt" / "live_trace.py").read_text()
    assert "prefill_select_mode(prefill_select)" in live
    engine = (ROOT / "server" / "device_engine.py").read_text()
    assert 'prefill_select=getattr(args, "prefill_select", None)' in engine
    select = text[text.index("    def select(") : text.index("    def select_per_row(")]
    assert "qr[:, :, :1, :]" in select
    assert "return self.select_per_row" in select
    assert "self.prefill_half" in alloc
    assert "16 * 512" in alloc
    assert "if not self.prefill_half:" in plan
    half = text[text.index("    def select_prefill_halves(") : text.index("    def step(")]
    assert half.count("select_row_slab(") == 2
    assert "index_scores_rows(" in half
    assert "publish_prefill_half" in half


def test_prompt_topk_searches_every_row_on_its_own_core():
    text = (ROOT / "tt" / "row_compressed.py").read_text()
    half = text[text.index("    def select_prefill_halves(") : text.index("    def step(")]
    assert "topk_live_rows(" in half
    assert half.count("topk_live(") == 0
    assert "[self.row_length_words[ratio][row] for row in range(self.rows)]" in half
    assert "[self.picked[layer][row] for row in range(self.rows)]" in half
    assert "topk_large_indices(one, k=args.index_topk)" in half
    decode = text[text.index("    def select_per_row(") : text.index("    def read_selection(")]
    assert "use_live = topk_live_enabled()" in decode
    stripe_gate = 'if use_live and os.environ.get("QWEN38_DS41_TOPK_ROW_STRIPES") == "1":'
    row_gate = 'if not striped and use_live and os.environ.get("QWEN38_DS41_TOPK_ROWS") == "1":'
    assert decode.index("striped = False") < decode.index(stripe_gate) < decode.index(row_gate)
    striped, gated = decode[decode.index(stripe_gate):].split(row_gate, 1)
    assert "take_rows(" in striped and "is True" in striped
    batched, serial = gated.split("elif not striped:", 1)
    assert "topk_live_rows(" in batched
    assert "for row in range(self.rows):" in serial
    assert "ids = topk_live(" in serial
    assert "k=args.index_topk, row=row" in serial
    assert "ttnn.copy(ids, self.picked[layer][row])" in serial
    live = (ROOT / "tt" / "fused" / "topk_live" / "__init__.py").read_text()
    assert "def topk_live(scores, length, k=K, *, row=0)" in live
    rows = live[live.index("def topk_live_rows(") :]
    assert "fp.split_work(rows, mesh)" in rows
    assert "if any(item.count != 1 for item in work)" in rows
    assert "lengths[item.start].buffer_address()" in rows
    assert "outputs[item.start].buffer_address()" in rows
    assert "item.start,\n                    1," in rows
    plan = (ROOT / "tt" / "row_plan.py").read_text()
    body = plan[plan.index("    def _census_select(") : plan.index("    def draft_head(")]
    timed = body[body.index("def time_topk()") : body.index("def time_gather()")]
    assert "self.prefill_half and live_topk" in timed
    assert "topk_live_rows(" in timed
    assert "row=row" in timed


def test_own_path_publishes_the_segment_once():
    plan = (ROOT / "tt" / "row_plan.py").read_text()
    score = plan[plan.index("    def score_own(") : plan.index("    def attend_own(")]
    attend = plan[plan.index("    def attend_own(") : plan.index("\ndef row_view(")]
    assert "_own_rows" not in score and "_narrow_mask" not in score
    assert "_own_rows" not in attend and "_narrow_mask" not in attend
    publish = plan[plan.index("    def _publish_own(") : plan.index("    def segment(")]
    assert "ttnn.copy(attention._own_rows(self.slabs[source]), self.slab_segments[source])" in publish
    assert "ttnn.copy(attention._narrow_mask(self.masks[source]), self.narrow_masks[source])" in publish
    body = plan[plan.index("    def body(") : plan.index("    def _publish_own(")]
    per, shared = body.split("else:", 1)
    assert "self.narrow_masks[source]" in per and "self.slab_segments[source]" in per
    assert "self.masks[source] if compressed else self.valid" in shared
    assert "self.slabs[source] if compressed else None" in shared
    segment = plan[plan.index("                if self.per_row:") : plan.index("        streams, previous = self.body(context)")]
    per, shared = segment.split("else:", 1)
    assert "_publish_own(source)" in per
    assert "ttnn.repeat(self.selected[source]" in shared
    assert "_publish_own" not in shared
