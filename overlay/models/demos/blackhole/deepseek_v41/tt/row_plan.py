# SPDX-License-Identifier: Apache-2.0
"""One causal multi-row pass over the live zero-stall serving path.

R rows at consecutive positions travel through all forty layers in one set of
traces: [seed, draft 1 .. draft R-1] in decode, the next R prompt tokens in
prefill. Attention and experts run jointly on
[1,1,R,dim]. Each row writes its raw KV into a ring with spare slots, and a
per-row mask decides what that row sees: the newest window positions up to and
including its own, and its own compressed selection. A rejected row therefore
needs no device rollback: its slot is masked, then overwritten by the next pass.

Compressed selection stays a host boundary, one stop per index source. All layers
behind a source share one slab holding the union of the rows' selections, so the
upload is per source, not per layer and per row. Only the rows the caller commits
reach host compressor state or pager recency.
"""

from __future__ import annotations

import copy
import json
import os
import time
from types import SimpleNamespace

import torch

from .fidelity import (
    COUNTERS,
    gates_enabled,
    hidden_live_enabled,
    note_counter_error,
    env_on,
    note_memory_pass,
    note_paired_pass,
    note_submission_pass,
    note_hc_norm_pass,
    note_kernel_gate_fallback,
    note_kernel_pass,
    note_host_roles_decode,
    note_decode_pass,
    note_decode_prompt_finish,
    router_prefetch_enabled,
    stats_enabled,
)
from .fid_shift import observe_committed, shift_enabled
from .host_roles import worker_kwargs

RING_ROWS = 160
SLAB_ROWS = 640
TAP_LAYERS = (37, 38, 39)
ROUTE_FAULT_LINES = int(os.environ.get("QWEN38_DS41_ROUTE_FAULT_LINES", "40"))


def attention_grid():
    """Matmul core-grid argument for the attention score and numerator. DS41_ATTENTION_GRID=8x8 sets it (QWEN38_DS41_ATTENTION_GRID too: the card container forwards only QWEN38_ variables); unset keeps ttnn's own pick."""
    spec = (os.environ.get("QWEN38_DS41_SWK_ATTENTION_GRID") or os.environ.get("DS41_ATTENTION_GRID") or os.environ.get("QWEN38_DS41_ATTENTION_GRID", ""))
    if not spec:
        return {}
    import ttnn

    y, x = (int(part) for part in spec.lower().split("x"))
    return dict(core_grid=ttnn.CoreGrid(y=y, x=x))


def own_attention_matmul(left, right, **kwargs):
    """Use the qualified own-slab variant only in target graph scope."""
    import ttnn

    from .fused.attention_matmul_n4 import attention_matmul_n4, enabled, fits

    if enabled() and kwargs.get("dtype") == ttnn.float32 and fits(left, right) and left.shape[1] in (5, 9):
        grid = kwargs.get("core_grid")
        explicit_grid = grid is not None and (getattr(grid, "x", None), getattr(grid, "y", None)) == (8, 8)
        if grid is None or explicit_grid:
            from .fused.attention_matmul_n4.native_contract import (
                native_attention_matmul_n4, native_enabled, native_kwargs_match,
            )

            # On an explicit grid this opt-in changes TF32 partials to FP32.
            if native_enabled():
                if native_kwargs_match(kwargs):
                    return native_attention_matmul_n4(left, right)
            elif explicit_grid:
                return attention_matmul_n4(left, right)
    return ttnn.matmul(left, right, **kwargs)


def row_heads_enabled():
    """DS41_ROW_HEADS=1 (or QWEN38_DS41_ROW_HEADS=1) swaps rows and heads in one program instead of to_layout, reshape, to_layout."""
    return (os.environ.get("DS41_ROW_HEADS") or os.environ.get("QWEN38_DS41_ROW_HEADS", "")) == "1"


def softmax_nomax():
    """DS41_SOFTMAX_NOMAX=fused|separate (or QWEN38_DS41_SOFTMAX_NOMAX): exp(scale*s + mask) with no max pass.

    Softmax is shift-invariant, and attention logits sit far below exp's FP32 limit of 88, so the max, the maximum
    with the sink and both subtractions go. The sink enters the denominator as exp(sink), computed once. ``fused``
    folds the scale and exp into the mask add; ``separate`` keeps three ops."""
    value = os.environ.get("DS41_SOFTMAX_NOMAX") or os.environ.get("QWEN38_DS41_SOFTMAX_NOMAX", "")
    return value if value in ("fused", "separate") else ""


def ring_write_operands(position, rows, ring, head_dim):
    """Select matrix and keep mask placing rows at their physical ring slots."""
    select = torch.zeros(1, 1, ring, rows)
    keep = torch.ones(1, 1, ring, head_dim)
    for row in range(rows):
        slot = (position + row) % ring
        select[0, 0, slot, row] = 1.0
        keep[0, 0, slot] = 0.0
    return select, keep


def ring_visibility(position, rows, window, ring, *, floor=0):
    """Additive [rows,ring] mask: each row sees its newest window positions, none before ``floor``."""
    from .attention import ring_slots

    mask = torch.full((rows, ring), -float("inf"))
    for row in range(rows):
        newest = position + row
        count = min(newest + 1 - floor, window)
        if count > 0:
            mask[row, ring_slots(newest, count, ring)] = 0.0
    return mask


def phase_rows(frequencies):
    """Host [1,1,rows,64]: each row's 32 cosines then 32 sines, as FP32."""
    return torch.cat((frequencies.real.float(), frequencies.imag.float()), dim=-1).unsqueeze(0).unsqueeze(0)


def slab_union(chosen, capacity):
    """Sorted union of per-row selections; earlier rows win when it overflows."""
    union = torch.cat(chosen).unique() if chosen else torch.empty(0, dtype=torch.int64)
    if union.numel() <= capacity:
        return union, 0
    kept = chosen[0]
    for row in chosen[1:]:
        fresh = row[~torch.isin(row, kept)]
        kept = torch.cat((kept, fresh[: capacity - kept.numel()]))
    return kept.sort().values, union.numel() - kept.numel()


class RowIndex:
    """Advance the host compressor/index for R rows; commit any prefix of them."""

    def __init__(self, state, rows, capacity=SLAB_ROWS):
        self.state, self.rows, self.capacity = state, rows, capacity
        self.dropped = 0

    def begin(self, position):
        self.position = position
        self.ids, self.after = {}, {}
        self.candidates = None

    def _kv_source(self, layer):
        return max(source for source in self.state.kv_sources if source <= layer)

    def _compress_rows(self, compressor, x):
        """Same pooling as HostCompressor for R contiguous rows, one product per weight."""
        import torch.nn.functional as F

        from .indexer import rms_norm

        start, count = self.position, x.shape[1]
        if start != compressor.next_position:
            raise ValueError("Compressor requires contiguous rows")
        latents, states = [], []
        if compressor.ratio == 1:
            kv = rms_norm(F.linear(x.float(), compressor.wkv_float).to(x.dtype), compressor.norm.to(x.dtype), compressor.eps)
            compressor.next_position += count
            return [kv[:, row : row + 1] for row in range(count)], [(None, None, start + row + 1) for row in range(count)]
        kv, scores = F.linear(x.float(), compressor.wkv_float), F.linear(x.float(), compressor.wgate_float)
        if compressor.kv_state is None:
            compressor.kv_state = torch.zeros(1, compressor.ratio, kv.shape[-1], dtype=torch.float32)
            compressor.score_state = torch.full_like(compressor.kv_state, -torch.inf)
        for row in range(count):
            slot = (start + row) % compressor.ratio
            compressor.kv_state[:, slot] = kv[:, row]
            compressor.score_state[:, slot] = scores[:, row]
            latent = None
            if slot == compressor.ratio - 1:
                pooled = (compressor.kv_state * compressor.score_state.softmax(1)).sum(1, keepdim=True)
                latent = rms_norm(pooled.to(x.dtype), compressor.norm.to(x.dtype), compressor.eps)
            latents.append(latent)
            states.append((compressor.kv_state.clone(), compressor.score_state.clone(), start + row + 1))
        compressor.next_position += count
        return latents, states

    def update(self, layer, x, qr):
        """One index stop over all rows. Row order is causal: masks stop each row at its own length."""
        import torch.nn.functional as F

        from .indexer import rms_norm, select_candidate_blocks, select_indices
        from ..reference.kernel import act_quant, fp4_act_quant

        state, position, count = self.state, self.position, self.rows
        args = state.args
        state._ensure_frequencies(position + count)
        kv_source = self._kv_source(layer)
        ratio = args.compress_ratios[layer]
        indexer = state._indexer(layer)
        owner = state._indexer(kv_source)
        if layer in state.kv_sources:
            if layer not in state.compressors:
                from .indexer import HostCompressor

                state.compressors[layer] = HostCompressor.from_weights(state.weights, layer, ratio, args.norm_eps)
            latents, states = self._compress_rows(state.compressors[layer], x)
            complete = [row for row, latent in enumerate(latents) if latent is not None]
            kv_length, keys_length = state.kv[layer].length, indexer.key_store.length
            if complete:
                stacked = torch.cat([latents[row] for row in complete], 1)
                groups = torch.tensor([position + row + 1 - ratio for row in complete])
                keys = rms_norm(F.linear(stacked.float(), indexer.wk).to(x.dtype), indexer.knorm.to(x.dtype), indexer.eps)
                fp4_act_quant(indexer._rotate(keys, groups), 32, True)
                indexer.keys = indexer.key_store.append(keys)
                rd = args.rope_head_dim
                tail = stacked[..., -rd:]
                turned = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)).contiguous())
                phase = state.frequencies[groups].reshape(1, len(complete), -1)
                tail.copy_(torch.view_as_real(turned * phase).flatten(-2))
                fp4_act_quant(stacked, 16, True, scale_dtype=torch.float8_e4m3fn)
                state.kv[layer].append(stacked)
            done = 0
            for row in range(count):
                done += row in complete
                self.after[layer, row] = dict(kv=kv_length + done, keys=keys_length + done, compressor=states[row])
        keys = owner.keys
        lengths = (position + 1 + torch.arange(count)).reshape(count, 1) // ratio
        if keys is None:
            empty = torch.empty(1, 1, 0, dtype=torch.int32)
            self.ids[layer] = [empty] * count
            state.next_positions[layer] = position + count
            return self.ids[layer]
        visible = keys[:, : int(lengths.max())]
        latent_q = qr
        if indexer.activation_quantization:
            latent_q = qr.clone()
            act_quant(latent_q, 32, "ue8m0", torch.float32, inplace=True)
        q = F.linear(latent_q.float(), indexer.wq).to(x.dtype).unflatten(-1, (indexer.n_heads, indexer.head_dim))
        fp4_act_quant(indexer._rotate(q, torch.arange(position, position + count)), 32, True)
        factors = F.linear(x.float(), indexer.weights_proj).to(x.dtype)
        factors = factors * (indexer.head_dim**-0.5 * indexer.n_heads**-0.5)
        scores = (torch.einsum("bshd,btd->bsht", q, visible).relu() * factors.unsqueeze(-1)).sum(-2)
        scores = scores.masked_fill(torch.arange(scores.shape[-1]) >= lengths, -torch.inf)
        candidates = None
        if indexer.is_candidate_source:
            candidates = select_candidate_blocks(scores, lengths, indexer.block_count, indexer.block_size)
            self.candidates = candidates
        elif indexer.uses_candidates:
            candidates = self.candidates
        ids = select_indices(scores, lengths, topk=indexer.topk, offset=0, candidates=candidates)
        self.ids[layer] = [ids[:, row : row + 1] for row in range(count)]
        state.next_positions[layer] = position + count
        return self.ids[layer]

    def slab(self, layer):
        """Return shared rows [1,1,capacity,head] and additive mask [R,capacity]."""
        state = self.state
        chosen = [ids[0, 0][ids[0, 0] >= 0].long() for ids in self.ids[layer]]
        union, dropped = slab_union(chosen, self.capacity)
        self.dropped += dropped
        head_dim = state.args.head_dim
        rows = torch.zeros(1, 1, self.capacity, head_dim, dtype=torch.bfloat16)
        mask = torch.full((self.rows, self.capacity), -float("inf"))
        count = union.numel()
        if count:
            cache = state.kv[self._kv_source(layer)].view()
            rows[0, 0, :count] = cache[0, union].bfloat16()
            lookup = torch.full((cache.shape[1],), -1, dtype=torch.int64)
            lookup[union] = torch.arange(count)
            for row, ids in enumerate(chosen):
                slots = lookup[ids]
                mask[row, slots[slots >= 0]] = 0.0
        return rows, mask

    def commit(self, consumed):
        state = self.state
        last = self.position + consumed - 1
        row = consumed - 1
        for layer in state.kv_sources:
            after = self.after[layer, row]
            state.kv[layer].length = after["kv"]
            indexer = state.indexers[layer]
            indexer.key_store.length = after["keys"]
            indexer.keys = indexer.key_store.view() if after["keys"] else None
            compressor = state.compressors[layer]
            compressor.kv_state, compressor.score_state, compressor.next_position = after["compressor"]
            state.source_positions[layer] = last
        for layer in state.index_sources:
            state.index_positions[layer] = last
            state.selections[layer] = self.ids[layer][row]
        state.candidates = None if self.candidates is None else self.candidates[:, row : row + 1]
        state.candidate_position = last
        for layer, ratio in enumerate(state.args.compress_ratios[: state.args.n_layers]):
            if ratio > 0:
                state.next_positions[layer] = last + 1


class _AttentionIslandScores:
    """Keep raw score parts and their mask alive until the fused consumer runs."""

    def __init__(self, raw_parts, mask):
        self.raw_parts, self.mask = raw_parts, mask


class RowAttention:
    """Joint causal attention over one shared KV and per-row masks."""

    def __init__(self, base, rows, *, target_rope=False):
        if base.activation_quantization:
            raise ValueError("Row attention requires unquantized activations")
        self.base, self.rows = base, rows
        self.target_rope = target_rope
        self.nomax = softmax_nomax()
        if self.nomax:
            import ttnn

            self.exp_sink = ttnn.exp(base.sink)

    @staticmethod
    def reshape(value, shape):
        import ttnn

        # Moving rows into batch or head axes must exclude tile padding.
        row_major = ttnn.to_layout(value, ttnn.ROW_MAJOR_LAYOUT)
        return ttnn.to_layout(ttnn.reshape(row_major, shape), ttnn.TILE_LAYOUT)

    def project(self, x, phases):
        from .fused.rope_rows import rope_rows

        base, c, rows = self.base, self.base.config, self.rows
        from .attention_norm_inputs import normalize_input, prepare_norm_inputs

        qa, kv = prepare_norm_inputs(base, x, rows=rows)
        qr = normalize_input(base, qa, base.qnorm)
        wide = base._linear(qr, base.wqb, program=base.wqb_program)
        if row_heads_enabled():
            from .fused.row_heads import rows_to_heads

            if os.environ.get("QWEN38_DS41_ROPE_MOVE_FUSE", "0") == "1" and rows > 1:
                from .fused.rope_move import fits, rope_rows_to_heads

                if fits(wide, phases, heads=c.local_heads, head_dim=c.head_dim):
                    q = rope_rows_to_heads(wide, phases, c.local_heads, c.head_dim)
                else:
                    q = rope_rows(rows_to_heads(wide, c.local_heads, c.head_dim), phases, target=self.target_rope)
            else:
                q = rope_rows(rows_to_heads(wide, c.local_heads, c.head_dim), phases, target=self.target_rope)
        else:
            q = rope_rows(self.reshape(wide, (1, rows, c.local_heads, c.head_dim)), phases, target=self.target_rope)
        kv = rope_rows(normalize_input(base, kv, base.kvnorm), phases, target=self.target_rope)
        return qr, q, kv

    def finish(self, q, kv, select, keep, mask, slab, phases):
        # A per-row slab is one 512-wide segment per row. Other segments are -inf, so the
        # window plus this row's segment matches the wide masked matmul. Closed columns
        # inside the segment stay -inf. Shared and a single row keep the wide concat.
        if self.own_segment(slab):
            cache = self.place(kv, select, keep, None)
            scores = self.score_own(q, cache, slab, mask)
            attended = self.attend_own(scores, cache, slab)
        else:
            combined = self.place(kv, select, keep, slab)
            scores = self.score(q, combined, mask)
            attended = self.attend(scores, combined)
        return self.reduce(self.output(self.unrotate(attended, phases)))

    def place(self, kv, select, keep, slab):
        """New rows into the ring; returns the ring with the compressed slab under it."""
        import ttnn

        from .fused.ring_place import ring_place, ring_place_enabled, ring_place_fits

        base = self.base
        if ring_place_enabled() and ring_place_fits(base.cache, kv, select):
            # One program instead of four; keep is zero exactly where select picks a slot, so the values match.
            self._keep_dead = getattr(self, "_keep_dead", True)
            ring_place(base.cache, kv, select)
        else:
            self._keep_dead = False
            placed = ttnn.matmul(select, kv, dtype=ttnn.bfloat16, compute_kernel_config=base.kernel)
            ttnn.copy(ttnn.add(ttnn.multiply(base.cache, keep), placed), base.cache)
        return base.cache if slab is None else ttnn.concat((base.cache, slab), dim=-2)

    def _scaled_mask(self, raw, mask):
        import ttnn

        scale = self.base.config.head_dim**-0.5
        if os.environ.get("QWEN38_DS41_SCALE_MASK_FUSE") == "1":
            return ttnn.add(
                raw,
                mask,
                input_tensor_a_activations=[
                    ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, scale)
                ],
            )
        return ttnn.add(ttnn.multiply(raw, scale), mask)

    def score(self, q, combined, mask):
        import ttnn

        base, c = self.base, self.base.config
        raw = ttnn.matmul(
            q, ttnn.transpose(combined, -1, -2), dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()
        )
        if os.environ.get("QWEN38_DS41_ATTN_ISLAND", "0") == "1" and not self.nomax:
            from .fused.attention_island import island_fits

            if island_fits(
                (raw,), mask, base.sink, (combined,), scale=c.head_dim**-0.5,
                probability_bf16=base.probability_bf16,
            ):
                return _AttentionIslandScores((raw,), mask)
        if self.nomax == "fused":
            return ttnn.add(
                raw,
                mask,
                input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, c.head_dim**-0.5)],
                activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP, 0.0)],
            )
        scores = self._scaled_mask(raw, mask)
        return ttnn.exp(scores) if self.nomax else scores

    def attend(self, scores, combined):
        import ttnn

        base = self.base
        if isinstance(scores, _AttentionIslandScores):
            from .fused.attention_island import attention_island

            return attention_island(
                scores.raw_parts, scores.mask, base.sink, (combined,),
                scale=base.config.head_dim**-0.5, probability_bf16=base.probability_bf16,
            )
        if os.environ.get("QWEN38_DS41_SOFTMAX_FUSE", "0") == "1" and not self.nomax:
            from .fused.attention_softmax import attention_softmax, softmax_fits

            if softmax_fits(scores, base.sink):
                (probabilities,), denominator = attention_softmax(scores, base.sink)
                numerator_operand = ttnn.typecast(probabilities, ttnn.bfloat16) if base.probability_bf16 else probabilities
                numerator = ttnn.matmul(
                    numerator_operand, combined, dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()
                )
                return ttnn.divide(numerator, denominator)
        if self.nomax:
            # ``scores`` are exp(scale*s + mask) already.
            denominator = ttnn.add(ttnn.sum(scores, dim=-1, keepdim=True), self.exp_sink)
            numerator = ttnn.matmul(
                scores, combined, dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()
            )
            return ttnn.divide(numerator, denominator, dtype=ttnn.bfloat16)
        maximum = ttnn.maximum(ttnn.max(scores, dim=-1, keepdim=True), base.sink)
        probabilities = ttnn.exp(ttnn.subtract(scores, maximum))
        denominator = ttnn.add(
            ttnn.sum(probabilities, dim=-1, keepdim=True), ttnn.exp(ttnn.subtract(base.sink, maximum))
        )
        numerator_operand = ttnn.typecast(probabilities, ttnn.bfloat16) if base.probability_bf16 else probabilities
        numerator = ttnn.matmul(
            numerator_operand, combined, dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()
        )
        return ttnn.divide(numerator, denominator)

    def unrotate(self, attended, phases):
        import ttnn

        from .fused.rope_rows import rope_rows

        c, rows = self.base.config, self.rows
        narrow = attended if attended.dtype == ttnn.bfloat16 else ttnn.typecast(attended, ttnn.bfloat16)
        if (
            os.environ.get("QWEN38_DS41_ROPE_MOVE_FUSE", "0") == "1"
            and rows > 1
            and row_heads_enabled()
            and c.local_heads * c.head_dim == c.local_groups * (c.n_heads * c.head_dim // c.o_groups)
        ):
            from .fused.rope_move import fits, rope_heads_to_groups

            if fits(narrow, phases, groups=c.local_groups):
                return rope_heads_to_groups(narrow, phases, c.local_groups)
        output = rope_rows(narrow, phases, inverse=True, target=self.target_rope)
        if row_heads_enabled() and c.local_heads * c.head_dim == c.local_groups * (c.n_heads * c.head_dim // c.o_groups):
            from .fused.row_heads import heads_to_groups

            return heads_to_groups(output, c.local_groups)
        return ttnn.transpose(
            self.reshape(output, (1, rows, c.local_groups, c.n_heads * c.head_dim // c.o_groups)), 1, 2
        )

    def output(self, grouped):
        import ttnn

        base = self.base
        pieces = grouped if isinstance(grouped, list) else [grouped[:, part : part + 1, :, :] for part in range(len(base.woa_parts))]
        parts = [base._linear(piece, weight, program=base.woa_program) for piece, weight in zip(pieces, base.woa_parts)]
        from .attention_output_parts import project_output_parts

        return project_output_parts(base, parts, rows=self.rows)

    def reduce(self, local):
        import ttnn

        return ttnn.all_reduce(
            local,
            cluster_axis=1,
            topology=ttnn.Topology.Linear,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        )

    def own_segment(self, slab):
        """True when ``slab`` is already one 512-wide segment per row."""
        if slab is None:
            return False
        from .row_select import prepared_own_segment

        return prepared_own_segment(self.rows, tuple(slab.shape))

    def _own_rows(self, slab):
        """(1, 1, rows*512, dim) to (1, rows, 512, dim). The round trip drops tile padding."""
        from .row_select import INDEX_TOPK

        return self.reshape(slab, (1, self.rows, INDEX_TOPK, int(tuple(slab.shape)[-1])))

    def _narrow_mask(self, mask):
        """Window columns plus each row's diagonal block. Closed ids in that block stay closed."""
        import ttnn

        from .row_select import INDEX_TOPK

        ring, k = self.base.config.ring_size, INDEX_TOPK
        window = mask[:, :, :, :ring]
        blocks = []
        for row in range(self.rows):
            start = ring + row * k
            blocks.append(mask[:, row : row + 1, :, start : start + k])
        return ttnn.concat((window, ttnn.concat(blocks, dim=1)), dim=-1)

    def score_own(self, q, cache, slab, mask):
        import ttnn

        base, c = self.base, self.base.config
        # ``slab`` is (1, rows, 512, dim) and ``mask`` is the window plus that segment.
        # Both are published once per source. Doing it here made every layer pay the reshape.
        window = ttnn.matmul(
            q, ttnn.transpose(cache, -1, -2), dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()
        )
        from .fmt_attention import own_qk
        from .format_fusion import enabled as format_fusion_enabled
        from .fused.attention_matmul_n4 import enabled as n4_enabled

        # The else call stays own_attention_matmul(q, ...) so the dispatch census
        # still sees this site. Reader transpose is off unless format fusion is
        # on and legacy N4 is off.
        if format_fusion_enabled() and not n4_enabled():
            own = own_qk(
                q, slab, rows=self.rows, kernel=base.kernel,
                matmul_kwargs=attention_grid(), enabled=True,
                baseline_matmul=own_attention_matmul,
            )
        else:
            own = own_attention_matmul(
                q,
                ttnn.transpose(slab, -1, -2),
                dtype=ttnn.float32,
                compute_kernel_config=base.kernel,
                **attention_grid(),
            )
        if os.environ.get("QWEN38_DS41_ATTN_ISLAND", "0") == "1" and not self.nomax:
            from .fused.attention_island import island_fits

            if island_fits(
                (window, own), mask, base.sink, (cache, slab), scale=c.head_dim**-0.5,
                probability_bf16=base.probability_bf16,
            ):
                return _AttentionIslandScores((window, own), mask)
        raw = ttnn.concat((window, own), dim=-1)
        if self.nomax == "fused":
            return ttnn.add(
                raw,
                mask,
                input_tensor_a_activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.MUL_UNARY_SFPU, c.head_dim**-0.5)],
                activations=[ttnn.UnaryWithParam(ttnn.UnaryOpType.EXP, 0.0)],
            )
        scores = self._scaled_mask(raw, mask)
        return ttnn.exp(scores) if self.nomax else scores

    def attend_own(self, scores, cache, slab):
        import ttnn

        base = self.base
        ring = base.config.ring_size
        if isinstance(scores, _AttentionIslandScores):
            from .fused.attention_island import attention_island

            return attention_island(
                scores.raw_parts, scores.mask, base.sink, (cache, slab),
                scale=base.config.head_dim**-0.5, probability_bf16=base.probability_bf16,
            )
        if os.environ.get("QWEN38_DS41_SOFTMAX_FUSE", "0") == "1" and not self.nomax:
            from .fused.attention_softmax import attention_softmax, softmax_fits

            if softmax_fits(scores, base.sink):
                (window, own), denominator = attention_softmax(scores, base.sink, split=ring)
                if base.probability_bf16:
                    window = ttnn.typecast(window, ttnn.bfloat16)
                    own = ttnn.typecast(own, ttnn.bfloat16)
                numerator = ttnn.add(
                    ttnn.matmul(window, cache, dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()),
                    own_attention_matmul(own, slab, dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()),
                )
                return ttnn.divide(numerator, denominator)
        if self.nomax:
            denominator = ttnn.add(ttnn.sum(scores, dim=-1, keepdim=True), self.exp_sink)
            window = scores[:, :, :, :ring]
            own = scores[:, :, :, ring:]
            numerator = ttnn.add(
                ttnn.matmul(window, cache, dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()),
                own_attention_matmul(own, slab, dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()),
            )
            return ttnn.divide(numerator, denominator, dtype=ttnn.bfloat16)
        maximum = ttnn.maximum(ttnn.max(scores, dim=-1, keepdim=True), base.sink)
        probabilities = ttnn.exp(ttnn.subtract(scores, maximum))
        denominator = ttnn.add(
            ttnn.sum(probabilities, dim=-1, keepdim=True), ttnn.exp(ttnn.subtract(base.sink, maximum))
        )
        numerator_operand = ttnn.typecast(probabilities, ttnn.bfloat16) if base.probability_bf16 else probabilities
        window = numerator_operand[:, :, :, :ring]
        own = numerator_operand[:, :, :, ring:]
        numerator = ttnn.add(
            ttnn.matmul(window, cache, dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()),
            own_attention_matmul(own, slab, dtype=ttnn.float32, compute_kernel_config=base.kernel, **attention_grid()),
        )
        return ttnn.divide(numerator, denominator)


def row_view(base, rows, output, *, slices=False, route_check=False):
    """Same pages, table and bias as the serving backend, in R-row geometry."""
    import ttnn

    view = copy.copy(base)
    view.rows = rows
    view.output = output
    router = type(base.router).__new__(type(base.router))
    router.__dict__.update(base.router.__dict__)
    router.rows = rows
    router._weights = router._picks = None
    router.true_routing, router.weights_output = slices, None
    router.resident_shadow = slices and route_check
    for name in ("_tiled_indices", "_tiled_weights"):
        router.__dict__.pop(name, None)
    router._true_picks, router.picks_output = (
        ttnn.from_torch(
            torch.zeros((rows, 1, 1, 6), dtype=torch.int32),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=base.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(base.mesh),
        )
        for _ in range(2)
    )
    # Gate mass for the counters. Off unless FID_GATES=1, so the trace is unchanged.
    if gates_enabled():
        router.weights_output = ttnn.from_torch(
            torch.zeros((rows, 1, 1, 6), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=base.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(base.mesh),
        )
    view.router = router
    shard = base.routing_memory.shard_spec
    view.routing_memory = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard.grid, [rows, 6], ttnn.ShardOrientation.ROW_MAJOR),
    )
    from .format_fusion import prepare_routing_shadows

    prepare_routing_shadows(view)
    return view


class EncoderPlan:
    """A prefill plan's segments up to the last KV source, for the native runner.

    Layers from that source on read older rows only through its compressed KV, so a
    prompt row far from the end has done all it must once the source has appended it.
    """

    def __init__(self, plan):
        self.plan, self.pager, self.drive = plan, plan.pager, plan.drive
        self.specs = plan.native_segment_specs()[: plan.encoder_segment + 1]
        self.specs[-1] = dict(self.specs[-1], trace=plan.encoder_trace)
        self.traces = [spec["trace"] for spec in self.specs]

    @property
    def budget(self):
        """The pass's timing notes live on the prefill plan, which resets them each pass."""
        return self.plan.budget

    @budget.setter
    def budget(self, value):
        self.plan.budget = value

    @property
    def mesh(self):
        return self.plan.mesh

    def native_segment_specs(self):
        return self.specs

    def begin_live(self, stream):
        return self.plan.begin_live(stream)

    def prepare_source_group(self, index):
        return self.plan.prepare_source_group(index)

    def finish_live(self, **kwargs):
        return self.plan.finish_encoder(**kwargs)

    @property
    def _prompt_finish(self):
        return getattr(self.plan, "_prompt_finish", None)

    def prompt_finish_ready(self):
        self.plan.prompt_finish_ready()

    def prompt_finish_completed(self):
        self.plan.prompt_finish_completed()

    def abort_prompt_finish(self):
        self.plan.abort_prompt_finish()

    def close(self):
        """The prefill plan owns the traces."""


def _finish_future(job):
    """Wait for a future that has started. Cancel one that has not. Leave the pool up."""
    if job is None:
        return
    cancel = getattr(job, "cancel", None)
    if callable(cancel) and cancel():
        return
    job.result()


def drain_plan(plan):
    """Finish in-flight CQ1, lookup, and prompt work before sequence state is dropped.

    MESH_LOCK_SPLIT lets a CQ1 finish sleep outside the mesh API mutex. Joining
    only enqueues a CQ0 wait; the synchronize is what blocks until that finish
    returns. The ahead pool stays open. Shutting it down belongs to close().
    """
    if plan is None:
        return
    if getattr(plan, "_cq1_armed", False):
        plan._join_cq1()
        mesh = getattr(plan, "mesh", None)
        if mesh is not None:
            import ttnn

            ttnn.synchronize_device(mesh, cq_id=0)
    drain = getattr(plan, "drain_layer_lookup", None)
    if callable(drain):
        drain()
    job = getattr(plan, "_lookup_job", None)
    if job is not None:
        plan._lookup_job = None
        _finish_future(job)
    ahead = getattr(plan, "ahead", None)
    if ahead is not None:
        plan.ahead = None
        _finish_future(ahead[1])
    clear = getattr(plan, "clear_prompt_inputs", None)
    if callable(clear):
        clear()


class _PromptSlot:
    """One tensor prepare_host writes, so a wide pass can stage it and copy it back."""

    def __init__(self, box, key):
        self.box, self.key = box, key

    def get(self):
        if isinstance(self.box, (dict, list)):
            return self.box[self.key]
        return getattr(self.box, self.key)

    def set(self, value):
        if isinstance(self.box, (dict, list)):
            self.box[self.key] = value
        else:
            setattr(self.box, self.key, value)


class RowPlan:
    """Captured causal segments, driven by the native zero-stall runner."""

    def __init__(
        self,
        drive,
        pager,
        rows,
        position,
        *,
        device_draft=None,
        prefill=False,
        dense=False,
        skip=False,
        binds_draft=True,
        row_select="shared",
        prefill_select="shared",
    ):
        import ttnn

        started = time.perf_counter()
        if not getattr(drive, "zero_stall", False):
            raise ValueError("Row passes run on the zero-stall path")
        self.drive, self.pager, self.rows = drive, pager, rows
        self.model = model = drive.model
        self.config = c = model.config
        self.mesh = drive.mesh
        if c.ring_size < c.window_size + rows:
            raise ValueError("Attention ring has no spare slot for speculative rows")
        self.store, self.traces = {}, []
        self.draft_trace = None
        self.device_draft = device_draft
        # A prefill plan feeds the draft rings inside its own passes and never drafts.
        self.prefill = prefill
        self.prompt_prep_pipe = prefill and os.environ.get("QWEN38_DS41_PROMPT_PREP_PIPE") == "1"
        self._prompt_inputs = None
        if self.prompt_prep_pipe and not getattr(drive, "_prompt_prep_pipe_logged", False):
            print(json.dumps(dict(event="prompt_prep_pipe", host_epochs=2)), flush=True)
            drive._prompt_prep_pipe_logged = True
        from .row_select import selection_mode

        self.row_select = selection_mode(prefill, row_select, prefill_select)
        # Prompt plans stay shared until a prefill mode is passed in. Decode is the switch.
        self.per_row = self.row_select == "per-row"
        self.dense = dense
        # Prompt rows may stop at the last KV source; this adds an encoder trace and a second ring mask.
        self.skip = skip and prefill
        self.feed_picks = os.environ.get("DS41_PROMPT_PICKS", "1") == "1"
        self.cards = None
        self.frozen = False
        self.position = position
        self.layers = len(model.blocks)
        self.index = RowIndex(drive.compressed_state, rows)
        self.sources = tuple(layer for layer in range(self.layers) if drive.compressed_state.needs_inputs(layer))
        source_at = {layer: index for index, layer in enumerate(self.sources)}
        cuts = {0, *self.sources, self.layers}
        first_engram = min(model.engrams) if model.engrams else None
        self.engram_early = False
        self.engram_push = False
        self.lookup_pipe = False
        self.engram_segment = None
        # The first Engram prefix has to leave segment 0, and no source may sit in front of it.
        split_ok = (
            not prefill
            and first_engram not in (None, 0)
            and first_engram not in self.sources
            and all(source > first_engram for source in self.sources)
        )
        self.engram_deadlines = (
            os.environ.get("QWEN38_DS41_ENGRAM_DEADLINES") == "1"
            and os.environ.get("QWEN38_DS41_SEGMENT_FUSE") == "1"
            and os.environ.get("QWEN38_DS41_ENGRAM_EARLY") != "1"
            and split_ok
        )
        want_early = os.environ.get("QWEN38_DS41_ENGRAM_EARLY") == "1" and split_ok
        # The upload runs during segment 0. Lookup stays in front unless LOOKUP_PIPE.
        want_push = (
            os.environ.get("QWEN38_DS41_ENGRAM_PUSH") == "1"
            and os.environ.get("QWEN38_DS41_SEGMENT_FUSE") == "1"
            and os.environ.get("QWEN38_DS41_ENGRAM_EARLY") != "1"
            and split_ok
        )
        want_push = want_push or self.engram_deadlines
        if self.engram_deadlines:
            cuts.update(model.engrams)
        if want_early or want_push:
            cuts.add(first_engram)
        starts = tuple(sorted(cuts))
        self.segment_layers = [list(range(a, b)) for a, b in zip(starts, starts[1:])]
        self.segment_source = [source_at.get(layers[0]) for layers in self.segment_layers]
        if (want_early or want_push) and first_engram not in self.segment_layers[0]:
            found = next(index for index, layers in enumerate(self.segment_layers) if layers[0] == first_engram)
            if found == 1:
                self.engram_segment = found
                self.engram_early = want_early
                self.engram_push = want_push
        self.engram_segments = {
            index: layers[0]
            for index, layers in enumerate(self.segment_layers)
            if self.engram_deadlines and layers[0] in model.engrams
        }
        if self.engram_deadlines and not getattr(drive, "_engram_deadlines_logged", False):
            print(json.dumps(dict(event="engram_deadlines", cuts=list(self.engram_segments.values()))), flush=True)
            drive._engram_deadlines_logged = True
        if self.engram_early and not getattr(drive, "_engram_early_logged", False):
            print('{"event": "engram_early", "cut": %d}' % first_engram, flush=True)
            drive._engram_early_logged = True
        if self.engram_push and not getattr(drive, "_engram_push_logged", False):
            print('{"event": "engram_push", "cut": %d}' % first_engram, flush=True)
            drive._engram_push_logged = True
        if self.engram_push and (self.engram_deadlines or os.environ.get("QWEN38_DS41_LOOKUP_PIPE") == "1"):
            # Hash and gather while layer 0 runs. The upload still waits for that trace.
            self.lookup_pipe = True
            if not getattr(drive, "_lookup_pipe_logged", False):
                print('{"event": "lookup_pipe"}', flush=True)
                drive._lookup_pipe_logged = True
        # Prompt rows far from the end stop once the last KV source has appended them.
        last_kv_source = max(drive.compressed_state.kv_sources)
        self.encoder_segment = next(
            index for index, layers in enumerate(self.segment_layers) if layers[-1] + 1 == last_kv_source
        )
        self.encoder_layers = last_kv_source
        self.encoder_trace = None
        self.ring_floor = 0
        self.input_stream = None
        self.budget = {}
        self._geometry_ready = None
        self._geometry_budget = {}
        self._cq1_armed = False
        self._engram_pending = None
        self._engram_ready = None
        self._lookup_job = None
        self._layer_lookup = None
        self.ahead, self.ahead_pool = None, None
        self.frequency_tables = {}
        self.prompt_trace_groups = 1
        self._prompt_groups_armed = False
        self._prompt_finish_groups = 0
        self._prompt_staging = []
        self._prompt_route_stash = []
        self._prompt_slots = []
        self._prompt_live = None
        self._prompt_valid_lengths = None
        try:
            from .moe_reduce import prepare_gather_outputs

            prepare_gather_outputs(self)
            compressed = getattr(drive, "device_compressed", None)
            if compressed is not None and position + rows <= compressed.capacity:
                from .row_compressed import RowCards

                self.cards = RowCards(compressed, self)
            if self.engram_deadlines and self.cards is None:
                raise ValueError("Engram deadlines require device row cards")
            self._hidden_slots = None
            self._hidden_basis = None
            self._hidden_mean = None
            self._hidden_program = None
            self._hidden_compute = None
            self._hidden_row_mask = None
            self._raw_hidden = None
            self._pending_hidden = None
            self._allocate()
            self.prepare_host([0] * rows, position, warm=True)
            # Decode plans of several sizes share one draft trace, bound to the largest.
            walk_draft = (
                device_draft.bind(self) if device_draft is not None and not prefill and binds_draft else None
            )
            for _ in range(2):
                # The first walk allocates persistent buffers; the second warms their copies.
                for index in range(len(self.segment_layers)):
                    self.segment(index, encoder=self.skip and index == self.encoder_segment)
                if not prefill:
                    self.draft_head()
                if walk_draft is not None:
                    walk_draft()
            ttnn.synchronize_device(self.mesh)
            # Accept both names for optional row profiling.
            # "prefill" times the prompt plan only. Decode plans stay allocated and skip the timers.
            census = os.environ.get("QWEN38_DS41_ROW_CENSUS") or os.environ.get("DS41_ROW_CENSUS") or ""
            if census == "1" or (census == "prefill" and self.prefill):
                self.census()
            self.walk_draft = walk_draft
            self.started = started
            self._arm_prompt_groups()
        except BaseException:
            self.close()
            raise

    def capture_traces(self):
        """Capture after every plan's walk: a buffer allocated beside live traces would be overwritten on replay."""
        import ttnn

        rows, prefill, device_draft = self.rows, self.prefill, self.device_draft
        try:
            self.frozen = True
            self.segment_traces = []
            for index in range(len(self.segment_layers)):
                # The encoder trace is captured while this segment's carried layer is still current.
                # Its early return persists the next segment, so the full trace must start again
                # from the layer this segment owns.
                self._capture_segment(index, encoder=self.skip and index == self.encoder_segment)
            if not prefill:
                self._kernel_cap = ("draft", None)
                self.draft_trace = self.capture(self.draft_head)
                self.traces.remove(self.draft_trace)
            if self.walk_draft is not None:
                self._kernel_cap = ("draft_walk", None)
                device_draft.trace = self.capture(self.walk_draft)
                self.traces.remove(device_draft.trace)
            if getattr(self, "_expert_major_ready", False):
                from .prompt_expert_major_traced import capture_pass

                self._kernel_cap = ("expert_major", None)
                capture_pass(self)
            view = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
            try:
                trace_bytes = int(ttnn.get_memory_view(self.mesh, ttnn.BufferType.TRACE).total_bytes_allocated_per_bank)
            except Exception:
                trace_bytes = None
            print(
                "ROW_PLAN "
                + json.dumps(
                    dict(
                        rows=rows,
                        prefill=prefill,
                        dense=self.dense,
                        attention_grid=str(attention_grid().get("core_grid")),
                        trace_bytes_per_bank=trace_bytes,
                        capture_seconds=time.perf_counter() - self.started,
                        dram_free_per_bank=int(view.total_bytes_free_per_bank),
                        dram_largest_free_per_bank=int(view.largest_contiguous_bytes_free_per_bank),
                        dram_banks=int(view.num_banks),
                        **(
                            {"compressor_pool": dict(getattr(self.cards, "pool_fused_layers", {}))}
                            if os.environ.get("QWEN38_DS41_COMPRESSOR_POOL_FUSE") == "1"
                            else {}
                        ),
                        **(
                            {"expert_major_traces": len(self._expert_major_trace_ids)}
                            if getattr(self, "_expert_major_armed", False)
                            else {}
                        ),
                    )
                ),
                flush=True,
            )
        except BaseException:
            self.close()
            raise

    def upload(self, value, dtype=None, layout=None):
        import ttnn

        return ttnn.from_torch(
            value,
            device=self.mesh,
            dtype=dtype or ttnn.bfloat16,
            layout=layout or ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def host_tensor(self, value, destination):
        """Build a detached host transfer object without touching a device input."""
        import ttnn

        return ttnn.from_torch(
            value,
            dtype=destination.dtype,
            layout=destination.layout,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def write(self, value, destination, cq_id=None):
        import ttnn

        host = self.host_tensor(value, destination)
        if cq_id is None:
            ttnn.copy_host_to_device_tensor(host, destination)
        else:
            ttnn.copy_host_to_device_tensor(host, destination, cq_id=cq_id)

    def _allocate(self):
        import ttnn

        c, rows = self.config, self.rows
        ring = c.ring_size
        zeros = lambda *shape: torch.zeros(*shape, dtype=torch.bfloat16)
        self.embedded = self.upload(zeros(1, 1, rows, c.dim))
        self.input_stream = self.embedded
        self.phase_cache = None
        self.phases = {
            policy: self.upload(
                torch.zeros(1, 1, rows, c.rope_head_dim), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT
            )
            for policy in (False, True)
        }
        if os.environ.get("QWEN38_DS41_DEVICE_METADATA") == "1" and rows <= 64 and c.rope_head_dim == 64:
            from .device_metadata import DevicePhaseCache

            if getattr(self.drive, "_row_phase_cache", None) is None:
                self.drive._row_phase_cache = DevicePhaseCache(self)
                print(json.dumps(dict(event="device_metadata", phase_chunk=4096, phase_span=4160)), flush=True)
            self.phase_cache = self.drive._row_phase_cache
        self.select = self.upload(zeros(1, 1, ring, rows))
        self.keep_mask = self.upload(zeros(1, 1, ring, c.head_dim))
        self.valid = self.upload(zeros(1, rows, c.local_heads, ring))
        self.valid_late = self.upload(zeros(1, rows, c.local_heads, ring)) if self.skip else None
        slab_rows = self.rows * 512 if self.cards is not None and self.per_row else (512 if self.cards is not None else SLAB_ROWS)
        # A prompt pass selects the next source only after this source's rows have attended, so one
        # wide slab, one block-diagonal mask and one narrow copy serve every source. Eight copies of
        # a 32 by 512 slab do not fit the served context. Decode keeps a set per source. Shared still
        # allocates the 512-wide set per source, which is the default prompt path.
        # A 32-row window mask is 4235264 B a bank. The fit's largest free block was 2097152 B, so a
        # 32-row prompt gathers 16 rows at a time into the same narrow segment.
        share = self.prefill and self.per_row and self.cards is not None and len(self.sources) > 1
        self.prefill_half = bool(share and self.rows == 32)
        scratch_rows = 16 * 512 if self.prefill_half else slab_rows
        gather_rows = 16 if self.prefill_half else rows
        if share:
            slab = self.upload(zeros(1, 1, scratch_rows, c.head_dim))
            self.slabs = {source: slab for source in self.sources}
        else:
            self.slabs = {source: self.upload(zeros(1, 1, slab_rows, c.head_dim)) for source in self.sources}
        if self.cards is not None:
            # Shared keeps one 512-wide head mask and repeats it. Per-row starts closed. The slab
            # select opens row r on its own segment and leaves every other segment closed.
            if self.per_row:
                selected_value = torch.full(
                    (1, gather_rows, c.local_heads, scratch_rows), -float("inf"), dtype=torch.bfloat16
                )
            else:
                selected_value = zeros(1, 1, c.local_heads, slab_rows)
            if share:
                selected = self.upload(selected_value)
                self.selected = {source: selected for source in self.sources}
            else:
                self.selected = {source: self.upload(selected_value) for source in self.sources}
        if share:
            # Halves publish into the narrow segment, so the 4 MiB window mask is not allocated.
            mask = selected if self.prefill_half else self.upload(zeros(1, rows, c.local_heads, ring + slab_rows))
            self.masks = {source: mask for source in self.sources}
        else:
            self.masks = {source: self.upload(zeros(1, rows, c.local_heads, ring + slab_rows)) for source in self.sources}
        # Per-row layers share one split slab and one narrow mask per source. Shared allocates neither.
        # A shared prompt slab points every source at that one pair as well.
        self.slab_segments = {}
        self.narrow_masks = {}
        if self.cards is not None and self.per_row:
            from .row_select import INDEX_TOPK

            k = INDEX_TOPK
            if share:
                segment = self.upload(zeros(1, rows, k, c.head_dim))
                narrow = self.upload(zeros(1, rows, c.local_heads, ring + k))
                self.slab_segments = {source: segment for source in self.sources}
                self.narrow_masks = {source: narrow for source in self.sources}
            else:
                self.slab_segments = {source: self.upload(zeros(1, rows, k, c.head_dim)) for source in self.sources}
                self.narrow_masks = {
                    source: self.upload(zeros(1, rows, c.local_heads, ring + k)) for source in self.sources
                }
        if share:
            print(
                "PREFILL_SLAB "
                + json.dumps(
                    {
                        "rows": self.rows,
                        "sources": len(self.sources),
                        "slab_rows": scratch_rows,
                        "shared": True,
                        "half": 16 if self.prefill_half else 0,
                    }
                ),
                flush=True,
            )
        self.engram_rows, self.gate_weights = {}, {}
        for layer, engram in self.model.engrams.items():
            shape = tuple(engram.projection.shape)[-2]
            self.engram_rows[layer] = self.upload(zeros(1, 1, rows, shape))
            weight = engram.gate_weight
            self.gate_weights[layer] = ttnn.permute(weight, (0, 2, 1, 3)) if self.dense else weight
        planes = torch.zeros(6, rows, c.dim, dtype=torch.bfloat16)
        self.planes = self.upload(planes, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.ffn_input = self.upload(zeros(1, 1, rows, c.dim))
        self.token_rows = None
        if getattr(self.drive, "device_token_max", None) is not None:
            from .fused.token_max import token_max_rows_result

            self.token_rows = token_max_rows_result(self.mesh, rows)
        # Sampling reads each verified row's candidates: eight logits per scanning core, the global top 8 among them.
        # Decode plans only; the greedy scan above stays as it is, so a greedy request is unchanged.
        self.token_top = None
        if self.token_rows is not None and getattr(self.drive, "device_token_top", False) and not self.prefill:
            from .fused.token_max import top_rows_result

            self.token_top = top_rows_result(self.mesh, rows)
        self.tap_means = []
        coefficients = torch.zeros(1, 1, rows, 32)
        coefficients[..., : c.hc_mult] = 0.25
        self.quarters = self.upload(coefficients, dtype=ttnn.float32)
        coefficients = torch.zeros(1, 1, rows, 32)
        coefficients[..., 0] = 1.0
        self.initial_pre = self.upload(coefficients, dtype=ttnn.float32)
        self.draft_rows = rows - 1
        if not self.prefill:
            self.draft_input = self.upload(zeros(1, 1, self.draft_rows, c.dim))
        topology = self.ffn_input.tensor_topology()
        self.ffn_topology = ttnn.TensorTopology(
            topology.distribution_shape(), topology.placements(), topology.mesh_coords()
        )
        self.card_slices = getattr(self.drive, "card_slices", False)
        self.route_check = self.card_slices and getattr(self.drive, "route_check", False)
        self.route_totals = dict(passes=0, faults=0)
        self.views = [
            row_view(block.ffn.backend, rows, self.planes, slices=self.card_slices, route_check=self.route_check)
            for block in self.model.blocks
        ]
        self.attentions = [RowAttention(block.attention, rows, target_rope=not self.prefill) for block in self.model.blocks]
        from .moe_reduce import stamp_gather_outputs

        stamp_gather_outputs(self)
        from .format_fusion import plan_metadata

        fmt_metadata = plan_metadata(self)
        if fmt_metadata is not None:
            print("FMT_FUSION " + json.dumps(fmt_metadata, sort_keys=True), flush=True)
        from .hidden_live import prepare_hidden_state
        # Empty unless hidden live appends its projection. The router scorer
        # is installed only for a decode plan with that switch on. When both
        # buffers exist, capture packs them and finish_live reads once.
        self._router_ahead = None
        self._fid_layer_batches = []
        self._encoder_segment = False
        if not self.prefill and router_prefetch_enabled():
            from .fid_router_ahead import install_router_ahead

            install_router_ahead(self)

        prepare_hidden_state(self)

    def keep(self, key, value):
        """Retain a value across trace boundaries in a stable persistent buffer."""
        import ttnn

        if key not in self.store:
            if self.frozen:
                raise RuntimeError(f"persistent buffer {key} allocated after capture")
            self.store[key] = ttnn.clone(value)
        else:
            ttnn.copy(value, self.store[key])
        return self.store[key]

    def hc_kernels(self, layer=None):
        """Mixes, pre and post for this plan's stream layout: [1,4,R,D] when dense, else [1,R,4,D]."""
        if self.dense:
            from .fused.hc_bands import band_mixes, band_post, band_pre

            from .fused.kernel_variants import kernel_variants_enabled

            if self.prefill and kernel_variants_enabled() and (
                os.environ.get("QWEN38_DS41_HC_PROMPT_FOLD_SHARDS", "0") == "32"
                or os.environ.get("QWEN38_DS41_HC_PROMPT_SINKHORN_ROWS", "0") == "1"
            ):
                from functools import partial

                return partial(band_mixes, prompt=True), band_pre, band_post
            return band_mixes, band_pre, band_post
        from .hc import row_kernels

        return row_kernels(99 if getattr(self, "_boundary", False) else layer)

    def prefix(self, layer, streams, previous):
        """Engram, attention HC and projection for one layer, ending before host state."""
        from .model import hc_pre_norm

        hc_mixes_rows, hc_pre_rows, _ = self.hc_kernels(layer)

        block = self.model.blocks[layer]
        engram = self.model.engrams.get(layer)
        if layer in TAP_LAYERS and self.device_draft is not None:
            # Each row's mean HC stream entering this layer, in rows on the cards.
            self.tap_means.append(hc_pre_rows(streams, self.quarters))
        elif layer in TAP_LAYERS and not self.prefill:
            self.keep(("tap", layer), streams)
        residual = self.engram(layer, streams) if engram else streams
        pre, post, comb = hc_mixes_rows(residual, block.attn_hc)
        context = SimpleNamespace(layer=layer, residual=residual, pre=pre, post=post, comb=comb)
        context.x = hc_pre_norm(
            hc_pre_rows,
            context.residual,
            previous,
            block.attn_norm_row,
            epsilon=self.config.norm_eps,
            kernel=block.attn_hc.kernel,
        )
        phases = self.phases[bool(self.config.compress_ratios[layer])]
        context.qr, context.q, context.kv = self.attentions[layer].project(context.x, phases)
        if self.cards is not None and layer in self.sources:
            self.cards.step(layer, context.x, context.qr, self.slabs[layer], self.selected[layer])
        return context

    def engram_program(self, uploaded, engram):
        """Map a 1D multicast over the full grid."""
        from .moe_shared import interleaved_program

        return interleaved_program(self.mesh, uploaded.shape[-1], engram.projection.shape[-1])

    def engram(self, layer, streams):
        """Engram over all rows at once; the same arithmetic as ``Engram.__call__`` with a batch axis."""
        import ttnn

        engram, uploaded = self.model.engrams[layer], self.engram_rows[layer]
        rows, copies, dim = self.rows, engram.copies, engram.dim
        reshape = RowAttention.reshape
        kv = ttnn.matmul(uploaded, engram.projection, program_config=self.engram_program(uploaded, engram))
        if self.dense:
            key = ttnn.concat([kv[..., copy * dim : (copy + 1) * dim] for copy in range(copies)], dim=1)
            value = kv[..., copies * dim :]
        else:
            key = reshape(kv[..., : copies * dim], (1, rows, copies, dim))
            value = reshape(kv[..., copies * dim :], (1, rows, 1, dim))
        from .kernel_capture import note_engram

        if os.environ.get("QWEN38_DS41_ENGRAM_DEVICE_GATE") == "1":
            fused = None
            if self.dense:
                note_kernel_gate_fallback()
                note_engram(layer, "chain")
            else:
                from .fused.engram_gate import engram_gate

                fused = engram_gate(
                    streams, key, value, self.gate_weights[layer], eps=engram.eps, dim=dim
                )
                if fused is not None:
                    note_engram(layer, "fused")
                    return fused
                note_engram(layer, "chain")
        else:
            note_engram(layer, "off")
        h = ttnn.typecast(streams, ttnn.float32)
        key = ttnn.typecast(key, ttnn.float32)
        rstd = ttnn.multiply(
            ttnn.rsqrt(ttnn.add(ttnn.mean(ttnn.square(h), dim=-1, keepdim=True), engram.eps)),
            ttnn.rsqrt(ttnn.add(ttnn.mean(ttnn.square(key), dim=-1, keepdim=True), engram.eps)),
        )
        dot = ttnn.multiply(
            ttnn.multiply(
                ttnn.sum(ttnn.multiply(ttnn.multiply(h, self.gate_weights[layer]), key), dim=-1, keepdim=True), rstd
            ),
            dim**-0.5,
        )
        magnitude = ttnn.sqrt(ttnn.maximum(ttnn.abs(dot), 1e-6))
        gate = ttnn.sigmoid(ttnn.where(ttnn.ge(dot, 0), magnitude, ttnn.neg(magnitude)))
        return ttnn.typecast(ttnn.add(h, ttnn.multiply(gate, value)), ttnn.bfloat16)

    def embedded_streams(self):
        """[1,1,R,D] embeddings to four identical HC streams per row."""
        import ttnn

        c = self.config
        if self.dense:
            return ttnn.repeat(self.embedded, (1, c.hc_mult, 1, 1))
        one = ttnn.reshape(ttnn.to_layout(self.embedded, ttnn.ROW_MAJOR_LAYOUT), (1, self.rows, 1, c.dim))
        return ttnn.to_layout(ttnn.repeat(one, (1, 1, c.hc_mult, 1)), ttnn.TILE_LAYOUT)

    def persist(self, context):
        context.residual = self.keep("residual", context.residual)
        for name in ("pre", "post", "comb", "x", "qr", "q", "kv"):
            setattr(context, name, self.keep(name, getattr(context, name)))
        self.carried = context

    def experts(self, layer, x):
        import ttnn

        view, backend = self.views[layer], self.model.blocks[layer].ffn.backend
        ttnn.copy(x, self.ffn_input)
        self.ffn_input.update_tensor_topology(self.ffn_topology)
        # Off unless the live switch armed the slots at capture, so the trace is unchanged.
        if self._hidden_slots is not None:
            from .hidden_live import project_router_row

            project_router_row(
                self.ffn_input,
                self._hidden_basis,
                self._hidden_slots[layer],
                self._hidden_program,
                self._hidden_compute,
                self._hidden_row_mask,
            )
        weights, picks = view.router.forward(self.ffn_input)
        # After this layer's own route, while the residual is still in ffn_input.
        # Off path is the None check: the trace gains no extra gate.
        ahead = getattr(self, "_router_ahead", None)
        if ahead is not None and not getattr(self, "_encoder_segment", False):
            ahead.score(layer, self.ffn_input)
        routed = view.routed(self.ffn_input, weights, picks, slices=self.card_slices)
        total = ttnn.add(ttnn.typecast(routed, ttnn.float32), backend.shared_expert(self.ffn_input))
        return self.reduce_experts(layer, total, backend)

    def reduce_experts(self, layer, total, backend):
        from .moe_reduce import gather_reduce_in_plan

        return gather_reduce_in_plan(self, layer, total, backend)

    def body(self, context):
        """Attention, HC and experts for one layer, from a completed prefix."""
        import ttnn

        from .model import hc_pre_norm

        hc_mixes_rows, hc_pre_rows, hc_post_rows = self.hc_kernels(context.layer)
        layer = context.layer
        block = self.model.blocks[layer]
        compressed = bool(self.config.compress_ratios[layer])
        source = max((s for s in self.sources if s <= layer), default=None)
        if compressed and self.per_row:
            mask, slab = self.narrow_masks[source], self.slab_segments[source]
        else:
            mask = self.masks[source] if compressed else self.valid
            slab = self.slabs[source] if compressed else None
        attended = self.attentions[layer].finish(
            context.q,
            context.kv,
            self.select,
            self.keep_mask,
            mask,
            slab,
            self.phases[compressed],
        )
        from .kernel_capture import bind_layer

        bind_layer(layer)
        try:
            mids = hc_post_rows(attended, context.residual, context.post, context.comb)
            following, post, comb = hc_mixes_rows(mids, block.ffn_hc)
            x = hc_pre_norm(
                hc_pre_rows,
                mids,
                context.pre,
                block.ffn_norm_row,
                epsilon=self.config.norm_eps,
                kernel=block.ffn_hc.kernel,
            )
            output = self.experts(layer, x)
            return hc_post_rows(output, mids, post, comb), following
        finally:
            bind_layer(None)

    def attend_to_ffn(self, context):
        """Attention and the FFN hyper-connection, stopping before experts.

        ``body`` stays inline so the captured segment is unchanged. The
        expert-major prompt programs call this split.
        """
        from .model import hc_pre_norm

        hc_mixes_rows, hc_pre_rows, hc_post_rows = self.hc_kernels(context.layer)
        layer = context.layer
        block = self.model.blocks[layer]
        compressed = bool(self.config.compress_ratios[layer])
        source = max((s for s in self.sources if s <= layer), default=None)
        if compressed and self.per_row:
            mask, slab = self.narrow_masks[source], self.slab_segments[source]
        else:
            mask = self.masks[source] if compressed else self.valid
            slab = self.slabs[source] if compressed else None
        attended = self.attentions[layer].finish(
            context.q,
            context.kv,
            self.select,
            self.keep_mask,
            mask,
            slab,
            self.phases[compressed],
        )
        from .kernel_capture import bind_layer

        bind_layer(layer)
        try:
            mids = hc_post_rows(attended, context.residual, context.post, context.comb)
        finally:
            bind_layer(None)
        following, post, comb = hc_mixes_rows(mids, block.ffn_hc)
        x = hc_pre_norm(
            hc_pre_rows,
            mids,
            context.pre,
            block.ffn_norm_row,
            epsilon=self.config.norm_eps,
            kernel=block.ffn_hc.kernel,
        )
        return mids, following, post, comb, x

    def finish_ffn(self, layer, mids, post, comb, output):
        """Hyper-connection after experts. ``following`` was produced before the MoE."""
        from .kernel_capture import bind_layer

        _, _, hc_post_rows = self.hc_kernels(layer)
        bind_layer(layer)
        try:
            return hc_post_rows(output, mids, post, comb)
        finally:
            bind_layer(None)

    def direct_narrow_enabled(self):
        """Direct publication is opt-in and applies only to per-row device selection."""
        return (
            os.environ.get("QWEN38_DS41_NARROW_PUBLISH", "0") == "1"
            and self.cards is not None
            and self.per_row
            and 1 <= self.config.local_heads <= 16
            and self.config.ring_size >= 32
            and self.config.ring_size % 32 == 0
        )

    def gather_narrow(self, source, picked, kv_cache, *, start=0):
        """Gather directly into the persistent consumer buffers, including a prompt half offset."""
        from .fused.compressed_rows.narrow import select_row_narrow

        valid = self.valid_late if self.skip and source >= self.encoder_layers else self.valid
        select_row_narrow(
            picked, kv_cache, self.slab_segments[source], self.narrow_masks[source], valid, row_start=start
        )

    def _half_narrow(self, source, start, count):
        """Window plus this half's own blocks. ``selected`` is local to the half, so row 0 is ``start``."""
        import ttnn

        from .row_select import INDEX_TOPK

        k = INDEX_TOPK
        valid = self.valid_late if self.skip and source >= self.encoder_layers else self.valid
        window = valid[:, start : start + count, :, :]
        selected = self.selected[source]
        blocks = [selected[:, row : row + 1, :, row * k : (row + 1) * k] for row in range(count)]
        own = ttnn.concat(blocks, dim=1)
        narrow = ttnn.concat((window, own), dim=-1)
        ttnn.deallocate(window)
        ttnn.deallocate(own)
        for block in blocks:
            ttnn.deallocate(block)
        return narrow

    def publish_prefill_half(self, source, start, count):
        """Copy one 16-row gather into the 32-row segment this pass attends.

        The scratch slab is only ``count`` rows tall. The first half is held until the second
        gather has its own rows, then both are copied into the persistent narrow buffers.
        """
        import ttnn

        from .row_select import INDEX_TOPK

        attention = self.attentions[source]
        slab = self.slabs[source]
        gathered = attention.reshape(slab, (1, count, INDEX_TOPK, int(tuple(slab.shape)[-1])))
        narrow = self._half_narrow(source, start, count)
        if start == 0:
            self._half_rows = gathered
            self._half_mask = narrow
            return
        rows = ttnn.concat((self._half_rows, gathered), dim=1)
        ttnn.copy(rows, self.slab_segments[source])
        ttnn.deallocate(rows)
        ttnn.deallocate(gathered)
        ttnn.deallocate(self._half_rows)
        self._half_rows = None
        mask = ttnn.concat((self._half_mask, narrow), dim=1)
        ttnn.copy(mask, self.narrow_masks[source])
        ttnn.deallocate(mask)
        ttnn.deallocate(narrow)
        ttnn.deallocate(self._half_mask)
        self._half_mask = None

    def _publish_own(self, source):
        """One reshape and one diagonal mask for every layer that shares this source."""
        import ttnn

        attention = self.attentions[source]
        ttnn.copy(attention._own_rows(self.slabs[source]), self.slab_segments[source])
        ttnn.copy(attention._narrow_mask(self.masks[source]), self.narrow_masks[source])

    def segment(self, index, *, encoder=False):
        """Run one segment's layers, ending with the next source's projection."""
        # The encoder capture is the prompt trace. Router-ahead is decode-only,
        # so that capture must not record the extra gate.
        self._encoder_segment = bool(encoder)
        import ttnn

        _, hc_pre_rows, _ = self.hc_kernels()
        layers = self.segment_layers[index]
        if index == 0:
            streams, previous = self.embedded_streams(), self.initial_pre
            context = self.prefix(layers[0], streams, previous)
        elif getattr(self, "engram_deadlines", False) and index in self.engram_segments:
            layer = self.engram_segments[index]
            streams = self.store[("engram_streams", layer)]
            previous = self.store[("engram_previous", layer)]
            self._boundary = layer in self.sources and os.environ.get("QWEN38_DS41_HC_FAST_BOUNDARY") == "rows"
            try:
                context = self.prefix(layers[0], streams, previous)
            finally:
                self._boundary = False
        elif index == self.engram_segment:
            # Rows were uploaded while the previous trace ran. This prefix is what reads them.
            streams, previous = self.boundary_streams, self.boundary_previous
            context = self.prefix(layers[0], streams, previous)
        else:
            context = self.carried
        if index:
            source_index = self.segment_source[index]
            if self.cards is not None and source_index is not None:
                # Each row sees its own window and the source's one selection.
                source = self.sources[source_index]
                if self.per_row:
                    # Prompt halves already wrote the narrow segment during select. Decode still
                    # publishes the wide slab. ``selected`` is [1, R, heads, R*512] on that path.
                    if not self.prefill_half:
                        if not self.direct_narrow_enabled():
                            valid = self.valid_late if self.skip and source >= self.encoder_layers else self.valid
                            ttnn.copy(ttnn.concat((valid, self.selected[source]), dim=-1), self.masks[source])
                            # Once for every layer behind this source. Per-layer reshape ate the matmul win.
                            self._publish_own(source)
                else:
                    selected = ttnn.repeat(self.selected[source], (1, self.rows, 1, 1))
                    valid = self.valid_late if self.skip and source >= self.encoder_layers else self.valid
                    ttnn.copy(ttnn.concat((valid, selected), dim=-1), self.masks[source])
        streams, previous = self.body(context)
        for layer in layers[1:]:
            streams, previous = self.body(self.prefix(layer, streams, previous))
        if getattr(self, "engram_deadlines", False) and index + 1 in self.engram_segments:
            layer = self.engram_segments[index + 1]
            self.keep(("engram_streams", layer), streams)
            self.keep(("engram_previous", layer), previous)
            self.carried = SimpleNamespace(layer=layer)
            return
        if (self.engram_early or self.engram_push) and index + 1 == self.engram_segment:
            # Stop before the Engram prefix. The next trace starts there, after the upload.
            self.boundary_streams = self.keep("boundary_streams", streams)
            self.boundary_previous = self.keep("boundary_previous", previous)
            self.carried = SimpleNamespace(layer=self.segment_layers[index + 1][0])
            return
        if index + 1 < len(self.segment_layers):
            # QWEN38_DS41_HC_FAST_BOUNDARY=rows computes the carried prefix with the row kernels.
            self._boundary = os.environ.get("QWEN38_DS41_HC_FAST_BOUNDARY") == "rows"
            try:
                self.persist(self.prefix(self.segment_layers[index + 1][0], streams, previous))
            finally:
                self._boundary = False
            if encoder:
                views = self.views[: self.encoder_layers]
                routes = [view.router.picks_output for view in views]
                routes += [view.router._true_picks for view in views]
                self.keep("encoder_routes", ttnn.concat(routes, dim=0))
                self._capture_hidden(self.encoder_layers)
            return
        collapsed = hc_pre_rows(streams, previous)
        if self.token_rows is None:
            self.keep("logits", self.model.head(collapsed))
        else:
            from .fused.token_max import token_max_rows

            local = self.model.head.local(collapsed)
            if getattr(self.drive, "keep_row_logits", False):
                self.keep("local_logits", local)
            token_max_rows(local, self.token_rows, self.rows)
            if self.token_top is not None:
                from .fused.token_max import top_rows

                top_rows(local, self.token_top, self.rows)
        if self.device_draft is not None:
            if self.prefill:
                # Off adds no device op. On, the three means are kept in this same segment.
                from .tap_dump import stash_prefill_taps

                stash_prefill_taps(self)
                self.device_draft.absorb(self.tap_means, self)
            else:
                self.device_draft.tap_rows(self.tap_means, self)
            self.tap_means = []
        routes = [view.router.picks_output for view in self.views]
        routes += [view.router._true_picks for view in self.views]
        self.keep("routes", ttnn.concat(routes, dim=0))
        ahead = getattr(self, "_router_ahead", None)
        if ahead is not None:
            ahead.keep_ids(self)
        if gates_enabled():
            self.keep(
                "route_weights",
                ttnn.concat([view.router.weights_output for view in self.views], dim=0),
            )
        self._capture_hidden(self.layers)
        # No device op unless both side buffers were kept above.
        from .fid_router_ahead import pack_fid_side

        pack_fid_side(self)

    def _capture_hidden(self, count):
        """Fold this pass's per-layer projections into one buffer. No-op when live is off.

        The concat is inside the captured trace, same as the route ids. The host
        reads that one buffer after the sync ``finish_live`` already performs.
        """
        slots = self._hidden_slots
        if not slots:
            return
        import ttnn

        key = "hidden_proj" if count == self.layers else "encoder_hidden"
        self.keep(key, ttnn.concat(slots[:count], dim=2))

    def _census_length(self):
        """Token position written into the length word before select timers run.

        The default is 25000, the decode census. A prompt census sets
        QWEN38_DS41_CENSUS_LENGTH to the pass it is measuring.
        """
        raw = os.environ.get("QWEN38_DS41_CENSUS_LENGTH") or os.environ.get("DS41_CENSUS_LENGTH") or "25000"
        try:
            length = int(raw)
        except ValueError as error:
            raise ValueError("census length must be a positive token count") from error
        if length < 1:
            raise ValueError("census length must be a positive token count")
        return length

    def _census_free(self, held, *, keep=()):
        """Drop tensors a select fill allocated. ``keep`` survives for the next source."""
        import ttnn

        for key, value in list(held.items()):
            if key in keep:
                continue
            try:
                if isinstance(value, list):
                    for tensor in value:
                        ttnn.deallocate(tensor)
                elif hasattr(value, "buffer_address"):
                    ttnn.deallocate(value)
            except Exception:
                pass
            held.pop(key, None)

    def _time_stage(self, function):
        """Median device time of one callable, from a captured replay. The first call warms it."""
        import statistics

        import ttnn

        function()
        ttnn.synchronize_device(self.mesh)
        trace = ttnn.begin_trace_capture(self.mesh, cq_id=0)
        function()
        ttnn.end_trace_capture(self.mesh, trace, cq_id=0)
        times = []
        for _ in range(12):
            started = time.perf_counter()
            ttnn.execute_trace(self.mesh, trace, cq_id=0, blocking=True)
            times.append((time.perf_counter() - started) * 1e6)
        ttnn.release_trace(self.mesh, trace)
        return round(statistics.median(times[2:]), 1)

    def _census_finish_layers(self, query):
        """Score and attend on every layer, then sum them.

        One layer does not say what the pass spends. ``place`` writes the ring, so this only
        times the two matmuls. A prepared per-row segment is the window plus that row's own 512.
        The reshape and the diagonal mask are published once per source, outside this timer, and
        the width is that narrow width. Shared still concatenates its one slab. A window layer
        has no slab.
        """
        import ttnn

        found = []
        score_sum = attend_sum = 0.0
        counted = 0
        for layer in range(self.layers):
            attention = self.attentions[layer]
            compressed = bool(self.config.compress_ratios[layer])
            source = max((item for item in self.sources if item <= layer), default=None)
            cache = attention.base.cache
            if compressed and self.per_row and source is not None:
                mask, slab = self.narrow_masks[source], self.slab_segments[source]
            else:
                slab = self.slabs[source] if compressed and source is not None else None
                mask = self.masks[source] if slab is not None else self.valid
            combined, scored = cache, None
            width = None
            try:
                if attention.own_segment(slab):
                    from .row_select import INDEX_TOPK

                    width = int(attention.base.config.ring_size) + INDEX_TOPK
                    scored = attention.score_own(query, cache, slab, mask)

                    def time_score(attention=attention, cache=cache, slab=slab, mask=mask):
                        attention.score_own(query, cache, slab, mask)

                    def time_attend(attention=attention, scored=scored, cache=cache, slab=slab):
                        attention.attend_own(scored, cache, slab)
                else:
                    if slab is not None:
                        combined = ttnn.concat((cache, slab), dim=-2)
                    width = int(tuple(combined.shape)[-2])
                    scored = attention.score(query, combined, mask)

                    def time_score(attention=attention, combined=combined, mask=mask):
                        attention.score(query, combined, mask)

                    def time_attend(attention=attention, scored=scored, combined=combined):
                        attention.attend(scored, combined)

                score_us = self._time_stage(time_score)
                attend_us = self._time_stage(time_attend)
            except Exception as error:
                found.append(dict(layer=layer, compressed=compressed, width=width, error=repr(error)[:160]))
            else:
                found.append(dict(layer=layer, compressed=compressed, width=width, score=score_us, attend=attend_us))
                score_sum += score_us
                attend_sum += attend_us
                counted += 1
            if scored is not None:
                if isinstance(scored, _AttentionIslandScores):
                    for raw_part in scored.raw_parts:
                        ttnn.deallocate(raw_part)
                else:
                    ttnn.deallocate(scored)
            if slab is not None and combined is not cache:
                ttnn.deallocate(combined)
        return found, dict(score=round(score_sum, 1), attend=round(attend_sum, 1), layers=counted)

    def census(self):
        """Replay each phase of the last source layer alone and print its wall time.

        Attention stages use the plan's own buffers. Select stages, when the cards are on, are timed
        with the length word at the census position (25000 unless QWEN38_DS41_CENSUS_LENGTH is set)
        so the live top-k is not measured on an empty cache.
        Plans are captured at the prefill position, before that context exists. Finish score and
        attend are also summed over every layer.
        """
        hc_mixes_rows, hc_pre_rows, hc_post_rows = self.hc_kernels()
        context = self.carried
        layer = context.layer
        block = self.model.blocks[layer]
        attention = self.attentions[layer]
        phases = self.phases[True]
        source = max(s for s in self.sources if s <= layer)
        attended = self.ffn_input
        compressed_here = bool(self.config.compress_ratios[layer])
        if compressed_here and self.per_row:
            mask, slab = self.narrow_masks[source], self.slab_segments[source]
        else:
            slab = self.slabs[source] if compressed_here else None
            mask = self.masks[source] if compressed_here else self.valid
        if attention.own_segment(slab):
            attention.place(context.kv, self.select, self.keep_mask, None)
            cache = attention.base.cache
            scored = attention.score_own(context.q, cache, slab, mask)
            weighted = attention.attend_own(scored, cache, slab)

            def finish_place(attention=attention):
                attention.place(context.kv, self.select, self.keep_mask, None)

            def finish_score(attention=attention, cache=cache, slab=slab, mask=mask, q=context.q):
                attention.score_own(q, cache, slab, mask)

            def finish_attend(attention=attention, scored=scored, cache=cache, slab=slab):
                attention.attend_own(scored, cache, slab)
        else:
            combined = attention.place(context.kv, self.select, self.keep_mask, slab)
            scored = attention.score(context.q, combined, mask)
            weighted = attention.attend(scored, combined)

            def finish_place(attention=attention, slab=slab):
                attention.place(context.kv, self.select, self.keep_mask, slab)

            def finish_score(attention=attention, combined=combined, mask=mask, q=context.q):
                attention.score(q, combined, mask)

            def finish_attend(attention=attention, scored=scored, combined=combined):
                attention.attend(scored, combined)
        grouped = attention.unrotate(weighted, phases)
        local = attention.output(grouped)
        one = {
            "mixes_rows": lambda: hc_mixes_rows(context.residual, block.attn_hc),
            "pre_rows": lambda: hc_pre_rows(context.residual, context.pre),
            "project": lambda: attention.project(context.x, phases),
            "finish": lambda: attention.finish(
                context.q, context.kv, self.select, self.keep_mask, mask, slab, phases
            ),
            "finish_place": finish_place,
            "finish_score": finish_score,
            "finish_attend": finish_attend,
            "finish_unrotate": lambda: attention.unrotate(weighted, phases),
            "finish_output": lambda: attention.output(grouped),
            "finish_reduce": lambda: attention.reduce(local),
            "post_rows": lambda: hc_post_rows(attended, context.residual, context.post, context.comb),
            "experts": lambda: self.experts(layer, attended),
        }
        # Once per source, not once per layer. The per-layer timer must not include it.
        if self.per_row:
            if self.prefill_half:
                # The half path publishes inside select. The wide reshape reads a 32-row slab this plan does not have.
                def time_half_publish(source=source):
                    self.publish_prefill_half(source, 0, 16)
                    self.publish_prefill_half(source, 16, 16)

                one["own_publish"] = time_half_publish
            else:
                one["own_publish"] = lambda: self._publish_own(source)
        if self.direct_narrow_enabled():
            # Publication now belongs to the gather; do not time stale scratch buffers.
            one.pop("own_publish", None)
        result = {}
        for name, function in one.items():
            try:
                result[name] = self._time_stage(function)
            except Exception as error:
                result[name] = repr(error)[:200]
        by_source = self._census_select(context, source, result)
        try:
            finish_layers, finish_sum = self._census_finish_layers(context.q)
        except Exception as error:
            finish_layers, finish_sum = [], dict(error=repr(error)[:200])
        compressed = sum(1 for index in range(self.layers) if self.config.compress_ratios[index])
        stages_by_source = result.pop("stages_by_source", {})
        stage_names = (
            "select_query",
            "select_factor",
            "select_scores",
            "select_topk",
            "select_gather",
            "select_mask",
            "select_publish",
        )
        stage_sum = {}
        for name in stage_names:
            values = [
                item[name]
                for item in stages_by_source.values()
                if isinstance(item, dict) and isinstance(item.get(name), (int, float))
            ]
            if values:
                stage_sum[name] = round(sum(values), 1)
        whole = [value for value in by_source.values() if isinstance(value, (int, float))]
        if whole:
            stage_sum["select"] = round(sum(whole), 1)
        # On the half path the publish timer includes the mask build. Mask is also timed alone.
        if "select_publish" in stage_sum and "select_mask" in stage_sum:
            stage_sum["select_publish_includes_mask"] = True
        if self.direct_narrow_enabled():
            stage_sum.pop("select_publish_includes_mask", None)
            stage_sum["select_publication_in_gather"] = True
        length = self._census_length() if self.cards is not None else None
        print(
            "ROW_CENSUS "
            + json.dumps(
                dict(
                    rows=self.rows,
                    per_row=self.per_row,
                    prefill=self.prefill,
                    half=16 if self.prefill_half else 0,
                    layer=layer,
                    sources=len(self.sources),
                    compressed=compressed,
                    select_length=length,
                    select_index_scores=result.pop("select_index_scores", None),
                    select_topk_live=result.pop("select_topk_live", None),
                    select_by_source=by_source,
                    select_stages=stages_by_source,
                    select_stage_sum=stage_sum,
                    finish_sum=finish_sum,
                    finish_by_layer=finish_layers,
                    us=result,
                )
            ),
            flush=True,
        )

    def _census_select(self, context, source, result):
        """Time each select stage on every index source, and the whole select on each.

        The length word and the causal masks move to the census position for the timing and are put back.
        A prompt half gather is two 16-row slab selects plus the publish that copies them into the 32-row
        segment. ``select_publish`` includes that mask build; ``select_mask`` times the build alone.
        Key values stay whatever the warm walk wrote. The matmul walks the allocated rows either
        way. ``select_by_source`` is one source's whole select, in microseconds.

        A tensor created inside a timed call dies when that call's trace is released. Later stages
        read buffers filled before any timed call. Per-row scores are one program into the persistent
        score slab, and a per-row search reads that row's page and length word. Decode gather is one
        program into the slab. A 32-row prompt gather is the two halves the pass actually runs.
        Shared fused scores stay behind the env flag. Both paths take the live top-k when that switch is on.
        """
        if self.cards is None:
            return {}
        import ttnn

        from .fused.compressed_rows import select_row_slab, select_rows
        from .fused.rope_rows import rope_rows
        from .fused.topk_live import topk_live, topk_live_rows
        from .row_compressed import fp_allocate_scores, index_scores_enabled, topk_live_enabled

        rows_cards, state = self.cards, self.cards.cards
        saved = state.position
        by_source = {}
        held = {}
        # Per-row scores are one program over every row. Shared fused scores stay behind the env flag.
        fused_scores = not rows_cards.per_row and index_scores_enabled()
        rows_fused = rows_cards.per_row
        live_topk = topk_live_enabled()
        result["select_index_scores"] = fused_scores or rows_fused
        result["select_topk_live"] = live_topk
        index_scores_fn = None
        state.position = self._census_length()
        try:
            if rows_fused:
                from .fused.index_scores import index_scores_rows
            elif fused_scores:
                from .fused.index_scores import index_scores as index_scores_fn

            rows_cards.write_lengths()
            layer = source
            kernel, args = state.kernel, state.args
            scale = args.index_head_dim**-0.5 * args.index_n_heads**-0.5
            x, qr = context.x, context.qr
            k = args.index_topk

            def matmul_ranked(q, factors, turned, valid):
                """One score row. ``valid`` is added before the cast; None leaves that add to the caller."""
                dots = ttnn.matmul(q, turned, compute_kernel_config=kernel)
                activated = ttnn.relu(dots)
                ttnn.deallocate(dots)
                weighted = ttnn.multiply(activated, ttnn.transpose(factors, -1, -2))
                ttnn.deallocate(activated)
                scores = ttnn.sum(weighted, dim=-2, keepdim=True)
                ttnn.deallocate(weighted)
                if valid is None:
                    ranked = ttnn.to_layout(ttnn.typecast(scores, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
                    ttnn.deallocate(scores)
                    return ranked
                masked = ttnn.add(scores, valid)
                ttnn.deallocate(scores)
                ranked = ttnn.to_layout(ttnn.typecast(masked, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
                ttnn.deallocate(masked)
                return ranked

            def bind(index_layer):
                """One source. Shared fills are freed before the next source so the score row matches its keys."""
                layer = index_layer
                index = state.index[layer]
                owner = state.sources[index["owner"]]
                ratio = owner["ratio"]

                def linear_query(row_qr, phases):
                    raw = ttnn.linear(row_qr, index["wq"], dtype=ttnn.bfloat16, compute_kernel_config=kernel)
                    return rope_rows(
                        ttnn.reshape(raw, (1, 1, args.index_n_heads, args.index_head_dim)), phases, shared=True
                    )

                def linear_factor(row_x):
                    return ttnn.multiply(
                        ttnn.linear(
                            row_x,
                            index["weights_proj"],
                            dtype=ttnn.bfloat16,
                            compute_kernel_config=kernel,
                            program_config=state.factor_program,
                        ),
                        scale,
                    )

                def fill_inputs():
                    if rows_cards.per_row:
                        rows_cards.project_query_rows(layer, qr)
                        rows_cards.project_factor_rows(layer, x)
                        return
                    held["q"] = linear_query(qr[:, :, :1, :], self.phases[True])
                    held["factors"] = linear_factor(x[:, :, :1, :])

                def fill_ranked():
                    if rows_fused:
                        index_scores_rows(
                            rows_cards.query[index_layer],
                            rows_cards.factors[index_layer],
                            owner["keys"],
                            rows_cards.row_scores[ratio],
                            rows_cards.row_length_words[ratio],
                            precise=True,
                            compression_ratio=ratio,
                        )
                        return
                    if fused_scores:
                        held["ranked"] = fp_allocate_scores(owner["keys"])
                        index_scores_fn(
                            held["q"],
                            held["factors"],
                            owner["keys"],
                            held["ranked"],
                            state.length_words[ratio],
                            precise=True,
                        )
                        return
                    turned = ttnn.transpose(owner["keys"], -1, -2)
                    if rows_cards.per_row:
                        ranked = []
                        for row in range(self.rows):
                            one = matmul_ranked(
                                rows_cards.query[index_layer][row],
                                rows_cards.factors[index_layer][row],
                                turned,
                                None,
                            )
                            ranked.append(ttnn.add(one, rows_cards.row_valid[ratio][row]))
                            ttnn.deallocate(one)
                        held["ranked"] = ranked
                    else:
                        held["ranked"] = matmul_ranked(held["q"], held["factors"], turned, state.valid[ratio])
                    ttnn.deallocate(turned)

                def time_query():
                    if rows_cards.per_row:
                        rows_cards.project_query_rows(layer, qr)
                        return
                    linear_query(qr[:, :, :1, :], self.phases[True])

                def time_factor():
                    if rows_cards.per_row:
                        rows_cards.project_factor_rows(layer, x)
                        return
                    linear_factor(x[:, :, :1, :])

                def time_scores():
                    if rows_fused:
                        index_scores_rows(
                            rows_cards.query[index_layer],
                            rows_cards.factors[index_layer],
                            owner["keys"],
                            rows_cards.row_scores[ratio],
                            rows_cards.row_length_words[ratio],
                            precise=True,
                            compression_ratio=ratio,
                        )
                        return
                    if fused_scores:
                        ranked = fp_allocate_scores(owner["keys"])
                        index_scores_fn(
                            held["q"],
                            held["factors"],
                            owner["keys"],
                            ranked,
                            state.length_words[ratio],
                            precise=True,
                        )
                        ttnn.deallocate(ranked)
                        return
                    turned = ttnn.transpose(owner["keys"], -1, -2)
                    if rows_cards.per_row:
                        for row in range(self.rows):
                            one = matmul_ranked(
                                rows_cards.query[index_layer][row],
                                rows_cards.factors[index_layer][row],
                                turned,
                                None,
                            )
                            masked = ttnn.add(one, rows_cards.row_valid[ratio][row])
                            ttnn.deallocate(one)
                            ttnn.deallocate(masked)
                    else:
                        ranked = matmul_ranked(held["q"], held["factors"], turned, state.valid[ratio])
                        ttnn.deallocate(ranked)
                    ttnn.deallocate(turned)

                def time_topk():
                    # The prompt pass searches every row in one launch. Time that launch, not thirty-two.
                    if rows_cards.per_row and self.prefill_half and live_topk:
                        topk_live_rows(
                            rows_cards.row_scores[ratio],
                            [rows_cards.row_length_words[ratio][row] for row in range(self.rows)],
                            [rows_cards.picked[index_layer][row] for row in range(self.rows)],
                            k=k,
                        )
                        return
                    if rows_cards.per_row:
                        for row in range(self.rows):
                            if live_topk:
                                ids = topk_live(
                                    rows_cards.row_scores[ratio],
                                    rows_cards.row_length_words[ratio][row],
                                    k=k,
                                    row=row,
                                )
                            else:
                                one = rows_cards.row_scores[ratio][:, :, row : row + 1, :]
                                ids = ttnn.experimental.topk_large_indices(one, k=k)
                                ttnn.deallocate(one)
                            ttnn.copy(ids, rows_cards.picked[index_layer][row])
                            ttnn.deallocate(ids)
                        return
                    if live_topk:
                        ids = topk_live(held["ranked"], state.length_words[ratio], k=k)
                    else:
                        ids = ttnn.experimental.topk_large_indices(held["ranked"], k=k)
                    ttnn.copy(ids, held["ids"])
                    ttnn.deallocate(ids)

                def time_gather():
                    if self.direct_narrow_enabled():
                        picked = rows_cards.picked[index_layer]
                        if self.prefill_half:
                            self.gather_narrow(index_layer, picked[:16], owner["kv"], start=0)
                            self.gather_narrow(index_layer, picked[16:], owner["kv"], start=16)
                        else:
                            self.gather_narrow(index_layer, picked, owner["kv"])
                        return
                    # A 32-row prompt slab is 16 rows tall. The pass gathers each half into that scratch.
                    if rows_cards.per_row and self.prefill_half:
                        picked = rows_cards.picked[index_layer]
                        select_row_slab(
                            picked[:16], owner["kv"], self.slabs[index_layer], self.selected[index_layer]
                        )
                        select_row_slab(
                            picked[16:], owner["kv"], self.slabs[index_layer], self.selected[index_layer]
                        )
                        return
                    if rows_cards.per_row:
                        select_row_slab(
                            rows_cards.picked[index_layer],
                            owner["kv"],
                            self.slabs[index_layer],
                            self.selected[index_layer],
                        )
                        return
                    select_rows(held["ids"], owner["kv"], self.slabs[index_layer], self.selected[index_layer])

                def time_mask():
                    # Half gathers build the window inside the publish. This times that build alone.
                    if self.prefill_half:
                        for start in (0, 16):
                            narrow = self._half_narrow(index_layer, start, 16)
                            ttnn.deallocate(narrow)
                        return
                    valid = self.valid_late if self.skip and index_layer >= self.encoder_layers else self.valid
                    if self.per_row:
                        ttnn.copy(
                            ttnn.concat((valid, self.selected[index_layer]), dim=-1), self.masks[index_layer]
                        )
                    else:
                        selected = ttnn.repeat(self.selected[index_layer], (1, self.rows, 1, 1))
                        valid = self.valid_late if self.skip and index_layer >= self.encoder_layers else self.valid
                        ttnn.copy(ttnn.concat((valid, selected), dim=-1), self.masks[index_layer])

                def time_publish():
                    self.publish_prefill_half(index_layer, 0, 16)
                    self.publish_prefill_half(index_layer, 16, 16)

                try:
                    fill_inputs()
                    fill_ranked()
                except Exception as error:
                    self._census_free(held, keep=("ids",))
                    return {"select_setup": repr(error)[:200]}
                found = {}
                stages = [
                    ("select_query", time_query),
                    ("select_factor", time_factor),
                    ("select_scores", time_scores),
                    ("select_topk", time_topk),
                    ("select_gather", time_gather),
                    ("select_mask", time_mask),
                ]
                if self.prefill_half:
                    stages.append(("select_publish", time_publish))
                if self.direct_narrow_enabled():
                    stages = [(name, call) for name, call in stages if name not in ("select_mask", "select_publish")]
                    found.update(select_mask=0.0, select_publish=0.0, select_publication_in_gather=True)
                for name, function in stages:
                    try:
                        found[name] = self._time_stage(function)
                    except Exception as error:
                        found[name] = repr(error)[:200]
                self._census_free(held, keep=("ids",))
                return found

            stages_by_source = {}
            try:
                if not rows_cards.per_row:
                    held["ids"] = rows_cards._uint_row(k)
                for index_layer in self.sources:
                    stages_by_source[str(index_layer)] = bind(index_layer)
                for name, value in stages_by_source.get(str(layer), {}).items():
                    result[name] = value
                for index_layer in self.sources:
                    try:
                        by_source[str(index_layer)] = self._time_stage(
                            lambda index_layer=index_layer: rows_cards.select(
                                index_layer, x, qr, self.slabs[index_layer], self.selected[index_layer]
                            )
                        )
                    except Exception as error:
                        by_source[str(index_layer)] = repr(error)[:200]
                if isinstance(by_source.get(str(layer)), (int, float)):
                    result["select"] = by_source[str(layer)]
            except Exception as error:
                result["select_setup"] = repr(error)[:200]
            result["stages_by_source"] = stages_by_source
        except Exception as error:
            result["select_setup"] = repr(error)[:200]
        finally:
            for value in held.values():
                try:
                    if isinstance(value, list):
                        for tensor in value:
                            ttnn.deallocate(tensor)
                    elif hasattr(value, "buffer_address"):
                        ttnn.deallocate(value)
                except Exception:
                    pass
            state.position = saved
            try:
                rows_cards.write_lengths()
            except Exception as error:
                result["select_restore"] = repr(error)[:200]
        return by_source

    def draft_head(self):
        """The drafter's vocabulary product shares the target's head weights."""
        import ttnn

        head = self.model.head
        local = ttnn.linear(self.draft_input, head.weight, dtype=ttnn.float32, compute_kernel_config=head.kernel)
        self.keep(
            "draft_logits",
            ttnn.all_gather(
                local, dim=3, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG
            ),
        )

    def draft_logits(self, normalized):
        """[1,rows,dim] host rows to [1,rows,vocab] logits, without allocating on device."""
        import ttnn

        self.write(normalized.bfloat16().reshape(1, 1, self.draft_rows, self.config.dim), self.draft_input)
        ttnn.execute_trace(self.mesh, self.draft_trace, cq_id=0, blocking=True)
        return self.read(self.store["draft_logits"]).reshape(1, self.draft_rows, -1)

    def _capture_segment(self, index, *, encoder):
        if encoder:
            self._kernel_cap = ("encoder", index)
            self._log_capture(index, "encoder")
            carried = self.carried
            self.encoder_trace = self.capture(lambda: self.segment(index, encoder=True))
            self.traces.remove(self.encoder_trace)
            self.carried = carried
        self._kernel_cap = ("full", index)
        self._log_capture(index, "full")
        self.segment_traces.append(self.capture(lambda: self.segment(index)))

    def _log_capture(self, index, kind):
        """Which layer this capture starts from. A mismatch means the trace bakes in the wrong layer."""
        print(
            "ROW_CAPTURE "
            + json.dumps(
                dict(
                    index=index,
                    kind=kind,
                    expected=self.segment_layers[index][0],
                    carried=getattr(self.carried, "layer", None),
                )
            ),
            flush=True,
        )

    def capture(self, function):
        import ttnn

        from .kernel_capture import begin, finish

        kind, index = getattr(self, "_kernel_cap", ("other", None))
        begin(
            rows=self.rows,
            prefill=bool(self.prefill),
            dense=bool(getattr(self, "dense", False)),
            kind=kind,
            index=index,
        )
        try:
            ttnn.synchronize_device(self.mesh)
            trace_id = ttnn.begin_trace_capture(self.mesh, cq_id=0)
            self.traces.append(trace_id)
            try:
                function()
            finally:
                ttnn.end_trace_capture(self.mesh, trace_id, cq_id=0)
        finally:
            finish()
        return trace_id

    def _frequencies(self, compressed):
        from ..reference.loader import upstream_model

        if compressed not in self.frequency_tables:
            # Layer 2 is the first compressed layer and layer 0 the first window layer.
            policy = list(self.drive._attention_frequency_policy(2 if compressed else 0))
            # Padding rows of a pass may run past the context limit.
            policy[1] += self.rows
            self.frequency_tables[compressed] = upstream_model().precompute_freqs_cis(*policy)
        return self.frequency_tables[compressed]

    def needs_keep_upload(self):
        if os.environ.get("QWEN38_DS41_BOUNDED_WRITES") != "1" or not self.frozen:
            return True
        # Prompt absorption still uses matmul(cache * keep); every attention
        # fallback/census call records a read and permanently vetoes elision.
        if self.prefill and self.device_draft is not None:
            return True
        return not all(getattr(attention, "_keep_dead", False) for attention in self.attentions)

    def prepare_geometry(self, position, *, cq_id=None, encoder=False, staged=None):
        """Upload cards, ring masks and phases. Embed and Engram stay on the caller's queue.

        The default queue drains compressed lengths inside ``begin``, before the mask copies.
        A second queue drains them after the copies, so one finish on that queue covers the upload
        while the draft trace still runs on the first queue.
        """
        if staged is not None:
            return self.upload_prompt_geometry(staged, position, cq_id=cq_id, encoder=encoder)
        c, rows = self.config, self.rows
        ring = c.ring_size
        self.position = position
        marks = [time.perf_counter()]
        if self.cards is not None:
            if getattr(self, "phase_cache", None) is None:
                self.cards.begin(position, cq_id=cq_id, valid=cq_id is None)
            else:
                self.cards.begin(position, cq_id=cq_id, valid=cq_id is None, device_phases=True)
        marks.append(time.perf_counter())
        select, keep = ring_write_operands(position, rows, ring, c.head_dim)
        self.write(select, self.select, cq_id=cq_id)
        if self.needs_keep_upload():
            self.write(keep, self.keep_mask, cq_id=cq_id)
        visible = ring_visibility(position, rows, c.window_size, ring)
        self.visible = visible
        self.write(visible.reshape(1, rows, 1, ring).expand(1, rows, c.local_heads, ring).contiguous(), self.valid, cq_id=cq_id)
        if self.skip and not encoder:
            late = ring_visibility(position, rows, c.window_size, ring, floor=self.ring_floor)
            self.write(
                late.reshape(1, rows, 1, ring).expand(1, rows, c.local_heads, ring).contiguous(),
                self.valid_late,
                cq_id=cq_id,
            )
        if getattr(self, "phase_cache", None) is None:
            for compressed in (False, True):
                self.write(
                    phase_rows(self._frequencies(compressed)[position : position + rows]),
                    self.phases[compressed],
                    cq_id=cq_id,
                )
        else:
            self.phase_cache.prepare(
                self, position, self.phases, pair=None if self.cards is None else self.cards.pair_phases
            )
        if self.cards is not None and cq_id is not None:
            self.cards.write_lengths(cq_id)
        marks.append(time.perf_counter())
        self.budget.update(
            cards_ms=(marks[1] - marks[0]) * 1000, masks_ms=(marks[2] - marks[1]) * 1000
        )
        if cq_id == 1:
            self._cq1_armed = True

    def _join_cq1(self):
        """Order queue 0 behind geometry uploaded on queue 1. This only enqueues the wait."""
        if not self._cq1_armed:
            return
        import ttnn

        event = ttnn.record_event(self.mesh, 1)
        ttnn.wait_for_event(0, event)
        self._cq1_armed = False

    def prompt_input_key(self, tokens, position):
        # Geometry depends on the skip floor; embedding reuse requires every padded id.
        return position, tuple(tokens), self.ring_floor

    def build_prompt_inputs(self, tokens, position):
        """CPU-only shadow epoch. Never changes plan/card position or live inputs.

        Phase tables were initialized by the warm prepare. All arrays and TTNN
        host transfer objects here are private to this epoch and never rewritten.
        Late masks are staged too, so the encoder/full transition needs no guess.
        """
        c, rows = self.config, self.rows
        started = time.perf_counter()
        select, keep = ring_write_operands(position, rows, c.ring_size, c.head_dim)
        visible = ring_visibility(position, rows, c.window_size, c.ring_size)
        values = dict(select=select)
        if self.needs_keep_upload():
            values["keep_mask"] = keep
        values["valid"] = (
            visible.reshape(1, rows, 1, c.ring_size).expand(1, rows, c.local_heads, c.ring_size).contiguous()
        )
        if self.skip:
            late = ring_visibility(position, rows, c.window_size, c.ring_size, floor=self.ring_floor)
            values["valid_late"] = (
                late.reshape(1, rows, 1, c.ring_size).expand(1, rows, c.local_heads, c.ring_size).contiguous()
            )
        hosts = {name: self.host_tensor(value, getattr(self, name)) for name, value in values.items()}
        phases = (
            {}
            if getattr(self, "phase_cache", None) is not None
            else {
                kind: self.host_tensor(
                    phase_rows(self._frequencies(kind)[position : position + rows]), self.phases[kind]
                )
                for kind in (False, True)
            }
        )
        embedding = self.model.embedding.table[torch.tensor(tokens)].bfloat16().reshape(1, 1, rows, -1)
        hosts["embedded"] = self.host_tensor(embedding, self.embedded)
        if self.cards is not None:
            slots = torch.tensor(
                [[(p // 2 if p % 2 else -1), p, 0, 0] for p in range(position, position + rows)], dtype=torch.int32
            )
            hosts["slots"] = self.host_tensor(slots.reshape(1, 1, rows, 4), self.cards.slots)
            pairs = torch.arange(position, position + rows)
            if getattr(self, "phase_cache", None) is None:
                hosts["pair_phases"] = self.host_tensor(
                    phase_rows(self._frequencies(True)[pairs - pairs % 2]), self.cards.pair_phases
                )
        return dict(hosts=hosts, phases=phases, visible=visible, work_ms=(time.perf_counter() - started) * 1000)

    def upload_prompt_geometry(self, staged, position, *, cq_id=None, encoder=False):
        import ttnn

        def upload(host, destination):
            if cq_id is None:
                ttnn.copy_host_to_device_tensor(host, destination)
            else:
                ttnn.copy_host_to_device_tensor(host, destination, cq_id=cq_id)

        started = time.perf_counter()
        self.position = position
        if self.cards is not None:
            # Carry selection and compressed lengths use the just-committed state.
            if getattr(self, "phase_cache", None) is None:
                self.cards.begin(position, cq_id=cq_id, valid=cq_id is None, staged=staged["hosts"])
            else:
                self.cards.begin(position, cq_id=cq_id, valid=cq_id is None, staged=staged["hosts"], device_phases=True)
        cards_done = time.perf_counter()
        for name in ("select", "keep_mask", "valid"):
            if name != "keep_mask" or self.needs_keep_upload():
                upload(staged["hosts"][name], getattr(self, name))
        self.visible = staged["visible"]
        if self.skip and not encoder:
            upload(staged["hosts"]["valid_late"], self.valid_late)
        if getattr(self, "phase_cache", None) is None:
            for kind in (False, True):
                upload(staged["phases"][kind], self.phases[kind])
        else:
            self.phase_cache.prepare(
                self, position, self.phases, pair=None if self.cards is None else self.cards.pair_phases
            )
        if self.cards is not None and cq_id is not None:
            self.cards.write_lengths(cq_id)
        self.budget.update(cards_ms=(cards_done - started) * 1000, masks_ms=(time.perf_counter() - cards_done) * 1000)
        if cq_id == 1:
            self._cq1_armed = True

    def prepare_prompt_finish(self, position, *, encoder):
        if not self.prefill or os.environ.get("QWEN38_DS41_PROMPT_FINISH") is None:
            return
        from .prompt_finish import PromptFinish, read_control

        control = read_control()
        if (control["enabled"] or control["check"]) and (
            not self.card_slices or self.pager.publication_mode != "rolling"
        ):
            raise ValueError("prompt finish preparation requires rolling card slices")
        if getattr(self, "_prompt_finish", None) is None:
            self._prompt_finish = PromptFinish()
        self._prompt_finish.prepare(
            control,
            position=position,
            encoder=encoder,
            layers=self.encoder_layers if encoder else self.layers,
            budget=self.budget,
        )
        if control["enabled"]:
            note_decode_prompt_finish()

    def prompt_finish_ready(self):
        state = getattr(self, "_prompt_finish", None)
        if state is not None:
            maps = self.pager.token_residency(state.layers) if state.needs_tables else None
            state.start(maps, self.budget)

    def prompt_finish_completed(self):
        state = getattr(self, "_prompt_finish", None)
        if state is not None:
            state.completed(self.budget)

    def abort_prompt_finish(self):
        state = getattr(self, "_prompt_finish", None)
        if state is not None:
            state.abort()

    def clear_prompt_inputs(self):
        if self._prompt_inputs is not None:
            self._prompt_inputs.close()

    def prepare_host(self, tokens, position, *, warm=False, encoder=False):
        """Upload everything rows need before the first segment runs. An encoder pass stops before the late mask."""
        if not warm:
            from .tap_dump import remember_tokens

            remember_tokens(self, tokens, encoder=encoder)
        if not warm and self.prefill and os.environ.get("QWEN38_DS41_PROMPT_FINISH") is not None:
            self.prepare_prompt_finish(position, encoder=encoder)
        carry = getattr(self, "_device_carry_budget", None)
        if carry is not None:
            self.budget.update(carry)
            self._device_carry_budget = None
        staged = None
        if not warm and getattr(self, "prompt_prep_pipe", False):
            from .host_overlap import PromptInputs

            if self.ahead_pool is None:
                from concurrent.futures import ThreadPoolExecutor

                self.ahead_pool = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="engram-ahead", **worker_kwargs("prepare")
                )
            if self._prompt_inputs is None:
                self._prompt_inputs = PromptInputs(self.ahead_pool)
            staged, hit, wait_ms = self._prompt_inputs.prepare(
                self.prompt_input_key(tokens, position), lambda: self.build_prompt_inputs(tokens, position)
            )
            self.budget.update(
                prompt_stage_hit=int(hit), prompt_stage_wait_ms=wait_ms, prompt_stage_work_ms=staged["work_ms"]
            )
        ready = self._geometry_ready == (position, bool(encoder))
        saved = dict(self._geometry_budget) if ready else None
        self._geometry_ready = None
        self._geometry_budget = {}
        self.position = position
        if saved is None:
            if staged is None:
                self.prepare_geometry(position, encoder=encoder)
            else:
                self.prepare_geometry(position, encoder=encoder, staged=staged)
        else:
            self.budget.update(saved)
        self._join_cq1()
        c, rows = self.config, self.rows
        if not warm and self.lookup_pipe:
            # Ids are known. Layer 0 does not read the rows, so the gather overlaps the embed upload.
            # An early lookup is kept only when its token list is this verify list.
            reused = False
            if getattr(getattr(self, "drive", None), "_early_engram", None) is not None:
                from .engram_hash_last import reuse_early_lookup

                reused = reuse_early_lookup(self, tokens, position)
            if not reused:
                self._submit_lookup(tokens, position)
        elif not warm and getattr(getattr(self, "drive", None), "_early_engram", None) is not None:
            from .engram_hash_last import cancel_early_lookup

            cancel_early_lookup(self)
        started = time.perf_counter()
        table = self.model.embedding.table
        if staged is None:
            self.write(table[torch.tensor(tokens)].bfloat16().reshape(1, 1, rows, -1), self.embedded)
        else:
            import ttnn

            ttnn.copy_host_to_device_tensor(staged["hosts"]["embedded"], self.embedded)
        self.budget["inputs_ms"] = (time.perf_counter() - started) * 1000
        if warm:
            if self.cards is None:
                hidden = torch.full((rows, SLAB_ROWS), -float("inf"))
                for source in self.sources:
                    self._write_slab(source, torch.zeros(1, 1, SLAB_ROWS, c.head_dim), hidden)
            return
        if self.engram_early:
            # Lookup starts once layer 0 is launched. The rows have to be on the card before layer 1.
            self._engram_pending = (list(tokens), position)
        elif self.engram_push and not self.lookup_pipe:
            # Ids are known now. Segment 0 does not read the rows, so the upload waits for that trace.
            self._lookup_engram(tokens, position)
        elif not self.engram_push:
            self.prepare_engram(tokens, position)
        if self.cards is None:
            self.index.begin(position)

    def _lookup_engram(self, tokens, position):
        """Hash and fetch Engram rows. The caller uploads them."""
        started = time.perf_counter()
        self._engram_ready = self._engram_rows(tokens, position)
        looked_up = time.perf_counter()
        lookup_ms = (looked_up - started) * 1000
        self.budget.update(engram_lookup_ms=lookup_ms, engram_write_ms=0.0, engram_ms=lookup_ms)

    def offer_early_engram(self, tokens, position):
        """Start the Engram lookup from the last Markov iteration, when that switch is on."""
        from .engram_hash_last import offer

        offer(self, tokens, position)

    def _submit_lookup(self, tokens, position):
        """Start the hash and gather. The replay waits once layer 0 is in flight."""
        from concurrent.futures import ThreadPoolExecutor

        if self._lookup_job is not None:
            self._lookup_job.result()
            self._lookup_job = None
        if self.ahead_pool is None:
            self.ahead_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="engram-ahead", **worker_kwargs("prepare")
            )
        tokens = list(tokens)

        def work(tokens=tokens, position=position):
            started = time.perf_counter()
            found = self._engram_lookup(self._engram_ids(tokens, position))
            return found, (time.perf_counter() - started) * 1000

        if self.engram_deadlines:
            from .host_overlap import LayerLookup

            self.drain_layer_lookup()
            self._layer_lookup = LayerLookup(
                self.ahead_pool, self.drive.engram_prefetch, lambda: self._engram_ids(tokens, position)
            )
        else:
            self._lookup_job = self.ahead_pool.submit(work)
        self.budget.update(
            lookup_pipe=1, engram_lookup_ms=0.0, engram_lookup_wait_ms=0.0, engram_write_ms=0.0, engram_ms=0.0
        )

    def upload_engram_deadline(self, layer):
        """Join and upload only this prefix's rows, then order CQ0 behind CQ1."""
        if self._layer_lookup is None:
            raise RuntimeError("Per-layer Engram lookup was not started")
        found, work_ms, wait_ms = self._layer_lookup.result(layer)
        self.budget["engram_lookup_ms"] += work_ms
        self.budget["engram_lookup_wait_ms"] += wait_ms
        self.budget[f"engram_layer_{layer}_wait_ms"] = wait_ms
        started = time.perf_counter()
        self.write(found.flatten(-2).unsqueeze(1).bfloat16(), self.engram_rows[layer], cq_id=1)
        self._cq1_armed = True
        self._join_cq1()
        write_ms = (time.perf_counter() - started) * 1000
        self.budget["engram_write_ms"] += write_ms
        self.budget["engram_ms"] = self.budget["engram_lookup_ms"] + self.budget["engram_write_ms"]
        self.budget["engram_deadlines"] = 1

    def drain_layer_lookup(self):
        pending, self._layer_lookup = getattr(self, "_layer_lookup", None), None
        if pending is not None:
            pending.close()

    def _join_lookup(self):
        """Block until the lookup started before replay has rows."""
        job = self._lookup_job
        self._lookup_job = None
        if job is None:
            raise RuntimeError("Engram lookup was not started")
        started = time.perf_counter()
        found, work_ms = job.result()
        wait_ms = (time.perf_counter() - started) * 1000
        self.budget["engram_lookup_ms"] = work_ms
        self.budget["engram_lookup_wait_ms"] = wait_ms
        self.budget["engram_ms"] = work_ms
        self._engram_ready = found
        return found

    def _upload_engram(self, found, cq_id):
        for layer in self.model.engrams:
            self.write(found[layer].flatten(-2).unsqueeze(1).bfloat16(), self.engram_rows[layer], cq_id=cq_id)
        if cq_id == 1:
            self._cq1_armed = True

    def prepare_engram(self, tokens, position, *, cq_id=None):
        """Hash, fetch and upload Engram rows. A second queue keeps the upload off the running trace."""
        started = time.perf_counter()
        found = self._engram_rows(tokens, position)
        looked_up = time.perf_counter()
        self._upload_engram(found, cq_id)
        finished = time.perf_counter()
        self.budget.update(
            engram_ms=(finished - started) * 1000,
            engram_lookup_ms=(looked_up - started) * 1000,
            engram_write_ms=(finished - looked_up) * 1000,
        )

    def _engram_ids(self, tokens, position):
        drive = self.drive
        drive.ensure_hash_state()
        hashes = drive.hash_state(torch.tensor([tokens], dtype=torch.int64), position)
        return {layer: hashes[:, :, drive.values["engram_layer_ids"].index(layer)] for layer in self.model.engrams}

    def _engram_lookup(self, ids):
        with self.drive.engram_prefetch.batch(ids) as pending:
            return {layer: pending.result(layer)[0] for layer in self.model.engrams}

    def _engram_rows(self, tokens, position):
        ahead, self.ahead = self.ahead, None
        if ahead is not None:
            read, job = ahead
            if read == (position, tuple(tokens)):
                return job.result()
            if read[0] > position:
                # This pass is running again; the lookup still belongs to the pass after it.
                self.ahead = ahead
            else:
                job.result()
        return self._engram_lookup(self._engram_ids(tokens, position))

    def read_ahead(self, tokens, position):
        """Fetch a later pass's Engram rows while this one runs: they depend only on token ids."""
        from concurrent.futures import ThreadPoolExecutor

        if self.ahead_pool is None:
            self.ahead_pool = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="engram-ahead", **worker_kwargs("prepare")
            )
        ids = self._engram_ids(tokens, position)
        self.ahead = (position, tuple(tokens)), self.ahead_pool.submit(self._engram_lookup, ids)
        if getattr(self, "prompt_prep_pipe", False):
            # One CPU worker, one future epoch, no device allocations or writes.
            tokens = tuple(tokens)
            self._prompt_inputs.stage(
                self.prompt_input_key(tokens, position), lambda: self.build_prompt_inputs(tokens, position)
            )

    def _write_slab(self, source, rows, mask):
        c = self.config
        self.write(rows, self.slabs[source])
        combined = torch.cat((self.visible, mask), dim=-1)
        self.write(
            combined.reshape(1, self.rows, 1, -1)
            .expand(1, self.rows, c.local_heads, combined.shape[-1])
            .contiguous(),
            self.masks[source],
        )

    def read(self, tensor):
        import ttnn

        return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])

    def snapshot_pair_prior(self):
        """Save the ratio-2 prior row an exact redo must replay against.

        The row append copies this pass's kv over every row of ``last``. Row 0's
        prior is ``last[carry_row]``, and ``carry_row`` moves only on commit, so
        a second replay of this same pass would compress against itself.
        """
        cards = getattr(self, "cards", None)
        if cards is None or not getattr(cards, "last", None):
            self._pair_prior = None
            return
        row = cards.carry_row
        saved = {}
        for layer, pair in cards.last.items():
            saved[layer] = tuple(self.read(value)[0, 0, row].detach().clone() for value in pair)
        self._pair_prior = (row, saved)

    def restore_pair_prior(self):
        """Put the snapshotted prior back. Raises if commit has moved ``carry_row``."""
        cards = getattr(self, "cards", None)
        prior = getattr(self, "_pair_prior", None)
        if cards is None or prior is None:
            return
        row, saved = prior
        if cards.carry_row != row:
            raise RuntimeError("compressed pair row moved before the exact redo")
        for layer, rows in saved.items():
            for value, saved_row in zip(cards.last[layer], rows):
                full = self.read(value).clone()
                full[0, 0, row] = saved_row.to(dtype=full.dtype).reshape(-1)
                self.write(full, value)
        self._pair_prior = None

    def native_segment_specs(self):
        result = []
        for index, layers in enumerate(self.segment_layers):
            following = self.segment_layers[index + 1][0] if index + 1 < len(self.segment_layers) else None
            # This trace does not run the Engram prefix, so that layer stays out of the reservation.
            if ((self.engram_early or self.engram_push) and index + 1 == self.engram_segment) or (
                self.engram_deadlines and index + 1 in self.engram_segments
            ):
                following = None
            touched = layers + ([following] if following is not None else [])
            result.append(dict(trace=self.segment_traces[index], touched=touched, bodies=list(layers)))
        return result

    def begin_live(self, stream):
        return self.pager.begin_token()

    def prepare_source_group(self, index):
        """Host stop before segment index + 1: read rows, select, upload one slab."""
        if self.cards is not None:
            return 0.0
        started = time.perf_counter()
        c = self.config
        layer = self.sources[index]
        x = self.read(self.store["x"]).reshape(1, self.rows, c.dim)
        qr = self.read(self.store["qr"]).reshape(1, self.rows, c.q_lora_rank)
        read = time.perf_counter()
        self.index.update(layer, x, qr)
        updated = time.perf_counter()
        rows, mask = self.index.slab(layer)
        built = time.perf_counter()
        self._write_slab(layer, rows, mask)
        finished = time.perf_counter()
        for key, begin, end in (
            ("source_read_ms", started, read),
            ("index_ms", read, updated),
            ("slab_ms", updated, built),
            ("slab_write_ms", built, finished),
        ):
            self.budget[key] = self.budget.get(key, 0.0) + (end - begin) * 1000
        return (finished - started) * 1000

    def finish_live(
        self,
        *,
        boundary,
        host_ms,
        dispatch_ms,
        segment_completion_ms=0.0,
        reservation_ms=0.0,
        already_completed=False,
    ):
        import ttnn

        rolling = getattr(self.pager, "publication_mode", "boundary") == "rolling"
        started = time.perf_counter()
        if not rolling and not already_completed:
            ttnn.synchronize_device(self.mesh, cq_id=0)
        wait_ms = (time.perf_counter() - started) * 1000 + segment_completion_ms
        started = time.perf_counter()
        rows = self.read(self.store["routes"]).reshape(2, self.layers, self.rows, 6).long().tolist()
        read_ms = (time.perf_counter() - started) * 1000
        # Captured for both the pipe path and the direct book path. The next pass
        # overwrites the device buffer, so the host copy has to land here.
        self._fid_read_weights()
        # Hidden projection and router ids. Both on is one packed copy.
        # Both off does not touch the device.
        self._fid_read_side()
        # The read has to finish before the next draft uses queue 0. Booking the
        # stand-ins does not, and the next draft trace is idle while it runs.
        if os.environ.get("QWEN38_DS41_ROUTE_PIPE") == "1" and self._pipe_token_end():
            if not getattr(self, "_route_pipe_logged", False):
                self._route_pipe_logged = True
                print('{"event": "route_pipe"}', flush=True)
            self._raw_routes = rows
            faults = 0
        else:
            faults = self.book_routes(rows, self.layers, rolling)
        self.boundary = boundary
        return self.store.get("logits"), dict(
            paging_ms=0.0,
            misses=0,
            host_state_ms=host_ms,
            traces=len(self.traces),
            zero_stats=dict(
                boundary,
                route_faults=faults,
                route_readback_ms=read_ms,
                replay_dispatch_ms=max(0.0, dispatch_ms - segment_completion_ms - reservation_ms),
                segment_completion_ms=segment_completion_ms,
                segment_reservation_ms=reservation_ms,
                completion_wait_ms=wait_ms,
                compressed_host_ms=host_ms,
            ),
        )

    def book_routes(self, rows, layers, rolling):
        """Split the routes read back into true and selected picks for the pager; return route faults found.

        With slices the first half is the true picks and the map names the stand-ins, so the pager's own
        check cannot fail here. ``route_check`` puts in the second half what each layer picked from its own
        published bias, which has to lie in that layer's map for the token.
        """
        self.selected_picks, self.true = rows
        if not self.card_slices:
            return 0
        from .zero_stall_trace import resident_rows, route_faults

        maps = self.pager.token_residency(layers) if rolling else [view.residency for view in self.views[:layers]]
        finish = getattr(self, "_prompt_finish", None) if self.prefill else None
        native_booked = None
        if finish is None:
            if env_on("QWEN38_DS41_ROUTE_BOOK_NATIVE"):
                from .route_book import book_resident_routes

                native_booked, found = book_resident_routes(
                    self.selected_picks, self.true if self.route_check else None, maps
                )
            else:
                found = route_faults(self.true, maps) if self.route_check else []
        else:
            booked, found = finish.book(rows, maps, self.route_check, self.budget)
        self.note_route_faults(found)
        self.true = self.selected_picks
        cache = os.environ.get("QWEN38_DS41_ROUTE_BOOK_CACHE") == "1"
        if finish is None:
            self.selected_picks = (
                native_booked
                if native_booked is not None
                else [resident_rows(layer, mapping, cache=cache) for layer, mapping in zip(self.true, maps)]
            )
        else:
            self.selected_picks = booked

        if not getattr(self, "_stands_logged", False):
            self._stands_logged = True
            print(json.dumps({"event": "stand_in", "layers": len(maps), "spare": "lazy"}), flush=True)
        self.note_expert_balance(self.true, maps)
        return len(found)

    def book_deferred_routes(self):
        """Book routes the route pipe left unread.

        With the pipe on, ``finish_live`` keeps the raw picks and ``commit``
        books them on the next draft. A redo has to know the sliced experts
        before that draft, and before it abandons the pass. Booking clears the
        raw buffer so the abandoned pass is not booked again.
        """
        raw = getattr(self, "_raw_routes", None)
        if raw is None:
            return False
        rolling = getattr(self.pager, "publication_mode", "boundary") == "rolling"
        self.book_routes(raw, self.layers, rolling)
        self._raw_routes = None
        return True

    def note_expert_balance(self, picks, maps):
        """One line: distinct full experts per card, early layers and the full late bank."""
        if os.environ.get("QWEN38_DS41_EXPERT_BALANCE") != "1" and os.environ.get("DS41_EXPERT_BALANCE") != "1":
            return
        groups = {"early": [], "late": []}
        cards = {"early": [[] for _ in range(4)], "late": [[] for _ in range(4)]}
        for layer_picks, mapping in zip(picks, maps):
            resident = {
                expert
                for owner in mapping
                for expert in owner
                if isinstance(expert, int) and not isinstance(expert, bool) and expert >= 0
            }
            seen = [set() for _ in range(4)]
            for row in layer_picks:
                for expert in row:
                    if not isinstance(expert, int) or isinstance(expert, bool) or not 0 <= expert < 384:
                        continue
                    if expert not in resident:
                        continue
                    seen[expert // 96].add(expert)
            counts = [len(bucket) for bucket in seen]
            name = "late" if mapping and len(mapping[0]) >= 96 else "early"
            groups[name].append(max(counts))
            for die, count in enumerate(counts):
                cards[name][die].append(count)

        def mean(values):
            values = [value for value in values if isinstance(value, (int, float))]
            return round(sum(values) / len(values), 2) if values else None

        print(
            "EXPERT_BALANCE "
            + json.dumps(
                dict(
                    position=getattr(self, "position", None),
                    prefill=getattr(self, "prefill", None),
                    early_busy=mean(groups["early"]),
                    early_avg=mean([mean(die) for die in cards["early"]]),
                    early_cards=[mean(die) for die in cards["early"]],
                    late_busy=mean(groups["late"]),
                    late_avg=mean([mean(die) for die in cards["late"]]),
                    late_cards=[mean(die) for die in cards["late"]],
                )
            ),
            flush=True,
        )

    def note_route_faults(self, found):
        """Report what the cards used against what the map says, and keep serving: the answer is the judge."""
        if not self.route_check:
            return
        self.route_totals["passes"] += 1
        versions = list(getattr(self.pager, "_token_versions", None) or [])
        for layer, row, expert in found[: max(0, ROUTE_FAULT_LINES - self.route_totals["faults"])]:
            print(
                "ROUTE_FAULT "
                + json.dumps(
                    dict(
                        prefill=self.prefill,
                        position=self.position,
                        layer=layer,
                        row=row,
                        expert=expert,
                        version=versions[layer] if layer < len(versions) else None,
                    )
                ),
                flush=True,
            )
        self.route_totals["faults"] += len(found)

    def finish_encoder(self, *, boundary, host_ms, dispatch_ms, segment_completion_ms=0.0, reservation_ms=0.0, **_):
        """An encoder pass ends at the last KV source, so only its layers report picks."""
        started = time.perf_counter()
        groups = int(getattr(self, "_prompt_finish_groups", 0) or 0)
        self._prompt_finish_groups = 0
        self._prompt_groups_armed = False
        if groups > 1:
            from .prompt_trace import concat_route_halves

            parts = [
                self.read(stash).reshape(2, self.encoder_layers, self.rows, 6).long().tolist()
                for stash in self._prompt_route_stash[:groups]
            ]
            rows = concat_route_halves(parts)
        else:
            rows = self.read(self.store["encoder_routes"]).reshape(2, self.encoder_layers, self.rows, 6).long().tolist()
        if getattr(self, "_expert_major_pass", False):
            from .prompt_expert_major_traced import note_expert_major_routes

            try:
                note_expert_major_routes(rows)
            finally:
                self._expert_major_pass = False
        read_ms = (time.perf_counter() - started) * 1000
        self._fid_read_hidden("encoder_hidden", self.encoder_layers)
        rolling = getattr(self.pager, "publication_mode", "boundary") == "rolling"
        faults = self.book_routes(rows, self.encoder_layers, rolling)
        self.boundary = boundary
        return None, dict(
            paging_ms=0.0,
            misses=0,
            host_state_ms=host_ms,
            traces=self.encoder_segment + 1,
            zero_stats=dict(
                boundary,
                route_faults=faults,
                route_readback_ms=read_ms,
                replay_dispatch_ms=max(0.0, dispatch_ms - segment_completion_ms - reservation_ms),
                segment_completion_ms=segment_completion_ms,
                segment_reservation_ms=reservation_ms,
                completion_wait_ms=segment_completion_ms,
                compressed_host_ms=host_ms,
            ),
        )

    def logits(self):
        return self.read(self.store["logits"]).reshape(self.rows, -1)

    def row_logits(self):
        """Every row's logits for tools. With the token scan on, each card holds its share."""
        import ttnn

        if self.token_rows is None:
            return self.logits()
        parts = [ttnn.to_torch(shard) for shard in ttnn.get_device_tensors(self.store["local_logits"])]
        return torch.cat(parts, dim=-1).reshape(self.rows, -1)

    def tokens(self):
        from .fused.token_max import read_token_max_rows

        return read_token_max_rows(self.token_rows, self.model.head.weight.shape[-1], self.rows)

    def candidates(self):
        """Each row's (logits, token ids) for a sampler: the cards' top-8 per core, or the full row without the token scan."""
        if self.token_top is not None:
            from .fused.token_max import read_top_rows

            return read_top_rows(self.token_top, self.model.head.weight.shape[-1], self.rows)
        if self.token_rows is None:
            logits = self.logits().float()
            return [(row, torch.arange(row.shape[-1])) for row in logits]
        raise RuntimeError("sampling needs the candidate scan (device_token_top) or full logits")

    def taps(self, consumed):
        """Mean HC stream entering layers 37-39 for each committed row."""
        rows = [
            torch.cat(
                [self.read(self.store["tap", layer])[:, row : row + 1].float().mean(dim=-2) for layer in TAP_LAYERS],
                dim=-1,
            )
            for row in range(consumed)
        ]
        return torch.cat(rows, dim=1)

    def _arm_prompt_groups(self):
        """Stage one extra copy of each prepare input per group past the first. Off at 32."""
        if not (self.prefill and self.skip and self.rows == 32):
            return
        from .prompt_trace import admitted_rows, log_admission

        width = admitted_rows()
        if width <= self.rows:
            return
        self.prompt_trace_groups = width // self.rows
        self._allocate_prompt_staging()
        from .prompt_expert_major_traced import armed, allocate

        if armed(width):
            allocate(self)
        log_admission(width, self.prompt_trace_groups)

    def _allocate_prompt_staging(self):
        import ttnn

        slots = []

        def bind(box, key):
            slots.append(_PromptSlot(box, key))

        bind(self, "embedded")
        bind(self, "select")
        bind(self, "keep_mask")
        bind(self, "valid")
        for flag in (False, True):
            bind(self.phases, flag)
        for layer in list(self.engram_rows):
            bind(self.engram_rows, layer)
        cards = self.cards
        if cards is not None:
            bind(cards, "slots")
            bind(cards, "pair_phases")
            bind(cards, "carry")
            for words in cards.row_length_words.values():
                for index in range(len(words)):
                    bind(words, index)
            compressed = cards.cards
            for ratio in list(compressed.valid):
                bind(compressed.valid, ratio)
                bind(compressed.length_words, ratio)
        groups = self.prompt_trace_groups
        staging = [[ttnn.clone(slot.get()) for slot in slots] for _ in range(groups)]
        stash = [ttnn.clone(self.store["encoder_routes"]) for _ in range(groups)]
        self._prompt_slots = slots
        self._prompt_staging = staging
        self._prompt_route_stash = stash

    def prepare_prompt_groups(self, tokens, position):
        """Write every 32-row group into DRAM staging. One replay installs them in order."""
        groups = int(self.prompt_trace_groups)
        micro = self.rows
        if groups < 2 or len(tokens) != micro * groups or not self._prompt_staging:
            raise ValueError("Wide prompt pass needs one staged group per 32 rows")
        compressed = None if self.cards is None else self.cards.cards
        saved_lengths = None if compressed is None else dict(compressed.valid_lengths)
        saved_position = None if compressed is None else compressed.position
        saved_carry = None if self.cards is None else self.cards.carry_row
        self._prompt_groups_armed = True
        self._prompt_finish_groups = groups
        self.budget["wide_groups"] = groups
        try:
            for group in range(groups):
                chunk = list(tokens[group * micro : (group + 1) * micro])
                # The previous micro filled the 32-row buffer, so the carry mark is its last row.
                if group and self.cards is not None:
                    self.cards.carry_row = micro - 1
                self._seed_prompt_group(group)
                self._swap_prompt_group(group)
                try:
                    self.prepare_host(chunk, position + group * micro, encoder=True)
                    if group + 1 == groups and compressed is not None:
                        self._prompt_valid_lengths = dict(compressed.valid_lengths)
                finally:
                    self._swap_prompt_group(None)
                if compressed is not None and saved_lengths is not None:
                    compressed.valid_lengths = dict(saved_lengths)
                    compressed.position = saved_position
                if self.cards is not None:
                    self.cards.carry_row = saved_carry
        finally:
            self.position = position
            self._clear_prompt_engram_jobs()

    def _seed_prompt_group(self, group):
        """Copy the live mask into staging so a length delta starts from this pass."""
        import ttnn

        for slot, staged in zip(self._prompt_slots, self._prompt_staging[group]):
            ttnn.copy(slot.get(), staged)

    def _swap_prompt_group(self, group):
        if group is None:
            saved = self._prompt_live
            if not saved:
                return
            for slot, value in zip(self._prompt_slots, saved):
                slot.set(value)
            self._prompt_live = None
            return
        self._prompt_live = [slot.get() for slot in self._prompt_slots]
        for slot, staged in zip(self._prompt_slots, self._prompt_staging[group]):
            slot.set(staged)

    def install_prompt_group(self, group):
        """Device copy of one staged group onto the addresses the captured trace reads."""
        import ttnn

        for slot, staged in zip(self._prompt_slots, self._prompt_staging[group]):
            ttnn.copy(staged, slot.get())

    def stash_prompt_routes(self, group):
        import ttnn

        ttnn.copy(self.store["encoder_routes"], self._prompt_route_stash[group])

    def apply_prompt_lengths(self):
        """The last group's mask is what replay left on the live tensor."""
        lengths = self._prompt_valid_lengths
        if lengths is None or self.cards is None:
            return
        self.cards.cards.valid_lengths = dict(lengths)
        self._prompt_valid_lengths = None

    def _clear_prompt_engram_jobs(self):
        """Drop a lookup that prepare started. Replay must not upload it into the live rows."""
        job = getattr(self, "_lookup_job", None)
        self._lookup_job = None
        if job is not None:
            try:
                job.result()
            except BaseException:
                pass
        pending = getattr(self, "_layer_lookup", None)
        self._layer_lookup = None
        if pending is not None:
            try:
                pending.close()
            except BaseException:
                pass
        self._engram_ready = None
        self._engram_pending = None

    def commit(self, consumed):
        """Keep rows 0..consumed-1. Every later row stays masked and is overwritten."""
        from .prompt_trace import local_commit_row

        groups = int(getattr(self, "prompt_trace_groups", 1) or 1)
        limit = self.rows * groups if groups > 1 else self.rows
        if not 1 <= consumed <= limit:
            raise ValueError("Commit requires one to R rows")
        # A wide pass's last token is the last row of the last 32-row micro.
        local = local_commit_row(consumed, self.rows)
        if self.cards is not None:
            self.cards.commit(local)
        else:
            self.index.commit(local)
        raw = getattr(self, "_raw_routes", None)
        if raw is not None:
            self._raw_routes = None
        defer = self._pipe_token_end()
        if raw is not None and defer:
            # Stand-ins are booked on the next draft, after this pass is logged.
            self._pending_rows = ("routes", raw, consumed, getattr(self, "_raw_weights", None))
            self._defer_hidden()
            stats = {"substitutions": None}
        else:
            if raw is not None:
                rolling = getattr(self.pager, "publication_mode", "boundary") == "rolling"
                self.book_routes(raw, self.layers, rolling)
            selected = [row[:consumed] for row in self.selected_picks]
            true = [row[:consumed] for row in self.true]
            weights = self._fid_slice_weights(consumed)
            # The next draft trace already waits on the cards. Token end runs there.
            if defer:
                self._pending_rows = (true, selected, weights)
                self._defer_hidden()
                stats = {"substitutions": self.row_misses(consumed)}
            else:
                self._fid_observe(true, selected, weights)
                self._fid_offer_hidden()
                stats = self.pager.end_token_rows(
                    true, selected, prompt=self.prefill and self.feed_picks, weights=weights
                )
        self.drive.next_position = self.position + consumed
        return stats

    def _pipe_token_end(self):
        return (
            os.environ.get("QWEN38_DS41_FINISH_PIPE") == "1"
            and os.environ.get("QWEN38_DS41_HOST_PIPE") == "1"
            and not self.prefill
        )

    def flush_pending_rows(self):
        """Run the token end stashed by ``commit``. No-op when this pass did not defer."""
        pending = getattr(self, "_pending_rows", None)
        if pending is None:
            return
        self._pending_rows = None
        if not getattr(self, "_finish_pipe_logged", False):
            self._finish_pipe_logged = True
            print('{"event": "finish_pipe"}', flush=True)
        if isinstance(pending, tuple) and pending[0] == "routes":
            # ("routes", raw, consumed) or ("routes", raw, consumed, raw_weights).
            rows, consumed = pending[1], pending[2]
            raw_weights = pending[3] if len(pending) > 3 else None
            rolling = getattr(self.pager, "publication_mode", "boundary") == "rolling"
            self.book_routes(rows, self.layers, rolling)
            true = [row[:consumed] for row in self.true]
            selected = [row[:consumed] for row in self.selected_picks]
            weights = None if raw_weights is None else [row[:consumed] for row in raw_weights]
            self._last_route_subs = self.row_misses(consumed)
            self._fid_observe(true, selected, weights)
            self._fid_offer_hidden(pending=True)
            self.pager.end_token_rows(true, selected, prompt=False, weights=weights)
            return
        # (true, selected) from older callers, or (true, selected, weights).
        weights = pending[2] if len(pending) > 2 else None
        self._fid_observe(pending[0], pending[1], weights)
        self._fid_offer_hidden(pending=True)
        self.pager.end_token_rows(pending[0], pending[1], prompt=False, weights=weights)

    def _fid_late(self):
        """Late layers hold a full owner (96). Cached for the life of the plan."""
        cached = getattr(self, "_fid_late_layers", None)
        if cached is None:
            cached = [len(mapping[0]) >= 96 for mapping in self.pager._maps]
            self._fid_late_layers = cached
        return cached

    def _defer_hidden(self):
        """Hold this pass's projection until the deferred ``end_token_rows``."""
        hidden = getattr(self, "_raw_hidden", None)
        if hidden is None:
            return
        self._pending_hidden = hidden
        self._raw_hidden = None

    def _fid_read_side(self):
        """One device copy of this token's side channels, or none.

        Both switches on: read the packed buffer once. The wait is split by
        payload bytes into ``evict_hidden_readback_ms`` and
        ``prefetch_router_ms`` (see ``split_side_wait``). Either switch alone
        reads its own buffer once. Both off returns before any device read.
        ``fid_side_reads`` counts those copies.
        """
        store = getattr(self, "store", None) or {}
        hidden = hidden_live_enabled() and "hidden_proj" in store
        ahead = getattr(self, "_router_ahead", None)
        router = (
            router_prefetch_enabled()
            and not getattr(self, "prefill", False)
            and ahead is not None
            and "router_ids" in store
        )
        if hidden and router:
            from .fid_router_ahead import read_packed_side

            read_packed_side(self)
            return
        if hidden:
            self._fid_read_hidden("hidden_proj", self.layers, count_side=True)
        foreign = [
            item
            for item in (getattr(self, "_fid_layer_batches", None) or [])
            if item is not None and item is not getattr(self, "_fid_hidden_batch", None)
        ]
        if router or foreign:
            from .fid_router_ahead import read_fid_layers

            read_fid_layers(self)

    def _fid_read_hidden(self, key, layers, *, count_side=False):
        """One host copy of the projections this trace wrote. No read when live is off.

        ``count_side`` marks a decode-token read. The encoder buffer is not
        packed with the router ids (that buffer is not on the encoder segment)
        and does not count toward ``fid_side_reads``.
        """
        if not hidden_live_enabled() or key not in getattr(self, "store", {}):
            return
        started = time.perf_counter()
        tensor = self.read(self.store[key])
        elapsed = (time.perf_counter() - started) * 1000.0
        COUNTERS.add(evict_hidden_readback_ms=elapsed)
        if count_side:
            COUNTERS.add(fid_side_reads=1)
        self._raw_hidden = tensor.detach().float().reshape(layers, 128).numpy()

    def _fid_offer_hidden(self, *, pending=False, consume=True):
        """Hand the stashed projection to the pager. The next score consumes it.

        ``pending`` is the deferred token end. A retry (``learn``) offers without
        consuming, so the commit that follows still sees the same projection.
        """
        if not hidden_live_enabled():
            return False
        attr = "_pending_hidden" if pending else "_raw_hidden"
        values = getattr(self, attr, None)
        if values is None:
            return False
        accepted = False
        try:
            from .hidden_live import assemble_offer

            offered = assemble_offer(values, getattr(self, "_hidden_mean", None))
            offer = getattr(self.pager, "offer_hidden", None)
            accepted = bool(offer(offered)) if offer is not None else False
        except Exception:
            note_counter_error("hidden_live")
            accepted = False
        if accepted:
            COUNTERS.add(evict_hidden_offers=1)
        if consume:
            setattr(self, attr, None)
        return accepted

    def _fid_slice_weights(self, consumed):
        """Committed rows of the gate readback, or None when this pass has none."""
        if self.prefill:
            return None
        raw = getattr(self, "_raw_weights", None)
        if raw is None:
            return None
        return [row[:consumed] for row in raw]

    def _fid_read_weights(self):
        """Host copy of the gate weights. No device read unless FID_GATES is on."""
        if not gates_enabled():
            return
        if "route_weights" not in self.store:
            self._raw_weights = None
            return
        self._raw_weights = (
            self.read(self.store["route_weights"]).reshape(self.layers, self.rows, 6).float().tolist()
        )

    def _fid_observe(self, true, selected, weights):
        """Count one decode pass. A failure is counted and logged once, then dropped.

        Topic-shift warm-up, when FID_SHIFT is on, also sees prefill rows. It only
        enqueues idle prefetch for later tokens; this pass's picks are unchanged.
        """
        if shift_enabled():
            try:
                observe_committed(true)
            except Exception:
                note_counter_error("shift")
        if self.prefill or not stats_enabled():
            return
        try:
            note_decode_pass()
            note_host_roles_decode()
            note_memory_pass()
            note_paired_pass()
            note_submission_pass()
            note_hc_norm_pass()
            note_kernel_pass()
            COUNTERS.observe_rows(true, selected, weights, self._fid_late())
        except Exception:
            note_counter_error("observe")

    def row_misses(self, consumed):
        """Substitutions over the first ``consumed`` rows of the pass just read back."""
        return sum(
            len(set(true) - set(selected))
            for trues, selections in zip(self.true, self.selected_picks)
            for true, selected in zip(trues[:consumed], selections[:consumed])
        )

    def learn(self, consumed):
        """Give the pager this pass's true picks and commit nothing: the rows run again."""
        selected = [row[:consumed] for row in self.selected_picks]
        true = [row[:consumed] for row in self.true]
        # The commit after a retry offers again. This score sees the same projection.
        self._fid_offer_hidden(consume=False)
        return self.pager.end_token_rows(true, selected, prompt=True)

    def close(self):
        import ttnn

        failure = None
        finish = getattr(self, "_prompt_finish", None)
        if finish is not None:
            try:
                finish.close()
            except BaseException as error:
                failure = error
        for pending in (getattr(self, "_prompt_inputs", None), getattr(self, "_layer_lookup", None)):
            if pending is not None:
                try:
                    pending.close()
                except BaseException as error:
                    failure = failure or error
        self._layer_lookup = None
        if self.ahead_pool is not None:
            self.ahead_pool.shutdown(wait=True)
            self.ahead_pool, self.ahead, self._lookup_job = None, None, None
        # Programs already removed from self.traces. Ones still listed are released below.
        if getattr(self, "_expert_major_trace_ids", None) or getattr(self, "_expert_major_owned", None):
            from .prompt_expert_major_traced import release

            try:
                release(self)
            except BaseException as error:
                failure = failure or error
        for trace_id in [*self.traces, *([] if self.draft_trace is None else [self.draft_trace])]:
            ttnn.release_trace(self.mesh, trace_id)
        self.traces, self.draft_trace = [], None
        if self.encoder_trace is not None:
            ttnn.release_trace(self.mesh, self.encoder_trace)
            self.encoder_trace = None
        if (
            getattr(self, "walk_draft", None) is not None
            and self.device_draft is not None
            and self.device_draft.trace is not None
        ):
            ttnn.release_trace(self.mesh, self.device_draft.trace)
            self.device_draft.trace = None
        self.store = {}
        for group in getattr(self, "_prompt_staging", ()) or ():
            for tensor in group:
                try:
                    ttnn.deallocate(tensor)
                except BaseException as error:
                    failure = failure or error
        for tensor in getattr(self, "_prompt_route_stash", ()) or ():
            try:
                ttnn.deallocate(tensor)
            except BaseException as error:
                failure = failure or error
        self._prompt_staging = []
        self._prompt_route_stash = []
        if failure is not None:
            raise failure
