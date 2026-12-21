# SPDX-License-Identifier: Apache-2.0
"""Compressed KV, keys and selection on the cards for row passes.

Every verified row appends to the caches at its own position, so a rejected row
is overwritten by the next pass and hidden by length masks until then. Selection
runs once per index source. Shared mode, the default, scores row 0 and every row
reads that slab. Per-row mode scores each row. One program writes that row's
segment of the slab and opens only that segment of the mask. Either way, a row's
own newest tokens are in the raw window.
"""

import torch

from .fused.compressed_rows import append_row_band, select_row_slab, select_rows
from .mesh_lock import write_device_regions
from .fused.rope_rows import rope_rows
from .row_plan import phase_rows

SLAB_ROWS = 512


def index_scores_enabled():
    """DS41_INDEX_SCORES=1 (or QWEN38_DS41_INDEX_SCORES=1): one program for q.keys, relu, head weights, sum and the length cut."""
    import os

    return (os.environ.get("DS41_INDEX_SCORES") or os.environ.get("QWEN38_DS41_INDEX_SCORES", "")) == "1"


def topk_live_enabled():
    """DS41_TOPK_LIVE=1 (or QWEN38_DS41_TOPK_LIVE=1): the top-k searches only the live length, read on the card."""
    import os

    return (os.environ.get("DS41_TOPK_LIVE") or os.environ.get("QWEN38_DS41_TOPK_LIVE", "")) == "1"


def fp_allocate_scores(keys):
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    return fp.allocate((1, 1, 1, keys.shape[-2]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, keys.device())


class RowCards:
    def __init__(self, cards, plan):
        import ttnn

        self.cards, self.plan, self.rows = cards, plan, plan.rows
        args, rows = cards.args, self.rows
        self.slots = ttnn.from_torch(
            torch.full((1, 1, rows, 4), -1, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=plan.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(plan.mesh),
        )
        fp32 = dict(dtype=ttnn.float32)
        shift = torch.zeros(1, 1, rows, rows)
        for row in range(1, rows):
            shift[0, 0, row, row - 1] = 1.0
        self.shift = plan.upload(shift, **fp32)
        self.carry = plan.upload(torch.zeros(1, 1, rows, rows), **fp32)
        self.pair_phases = plan.upload(
            torch.zeros(1, 1, rows, args.rope_head_dim), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        self.last = {
            layer: tuple(plan.upload(torch.zeros(1, 1, rows, args.head_dim), **fp32) for _ in range(2))
            for layer, source in cards.sources.items()
            if source["ratio"] == 2
        }
        self.carry_row = 0
        self.per_row = bool(getattr(plan, "per_row", False))
        self.row_valid = {}
        self.row_length_words = {}
        self.row_scores = {}
        self.query = self.factors = self.picked = {}
        if self.per_row:
            self._allocate_per_row()

    def _allocate_per_row(self):
        """Buffers for one top-k per row. Absent in shared mode, so that path allocates nothing new."""
        import ttnn

        plan, cards, rows = self.plan, self.cards, self.rows
        args = cards.args
        k = args.index_topk
        zeros = lambda *shape: torch.zeros(*shape, dtype=torch.bfloat16)
        ratios = tuple(cards.valid)
        # The live scorer cuts on the length word. Decode keeps one full-width mask a row for the
        # unfused reconstruction. A prompt pass does not allocate it: nothing on this path reads it,
        # and 32 rows at the served capacity is several mebibytes a bank.
        if getattr(plan, "prefill", False):
            self.row_valid = {}
        else:
            self.row_valid = {
                ratio: [
                    self._row_major((1, 1, 1, int(cards.valid[ratio].shape[-1])), ttnn.bfloat16) for _ in range(rows)
                ]
                for ratio in ratios
            }
        # One int32 word a row, 16-wide so the live top-k's 64-byte read stays inside the tensor.
        self.row_length_words = {ratio: [self._length_word() for _ in range(rows)] for ratio in ratios}
        # One row-major page a row. The score writer cuts that page, and the live top-k reads it by page.
        self.row_scores = {
            ratio: self._row_major((1, 1, rows, int(cards.valid[ratio].shape[-1])), ttnn.bfloat16) for ratio in ratios
        }
        self.query = {
            layer: [plan.upload(zeros(1, 1, args.index_n_heads, args.index_head_dim)) for _ in range(rows)]
            for layer in cards.index
        }
        self.factors = {
            layer: [plan.upload(zeros(1, 1, 1, args.index_n_heads)) for _ in range(rows)] for layer in cards.index
        }
        self.picked = {layer: [self._uint_row(k) for _ in range(rows)] for layer in cards.index}

    def _row_major(self, shape, dtype):
        import ttnn

        host = torch.zeros(*shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16)
        return ttnn.from_torch(
            host,
            dtype=dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.plan.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.plan.mesh),
        )

    def _length_word(self):
        import ttnn

        return ttnn.from_torch(
            torch.zeros(1, 1, 1, 16, dtype=torch.int32),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.plan.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.plan.mesh),
        )

    def _write_length_word(self, word, length, cq_id):
        import numpy as np
        import ttnn

        payload = np.zeros(16, dtype=np.int32)
        payload[0] = int(length)
        payload = payload.view(np.uint8)
        write_device_regions(ttnn,
            [word] * 4,
            [payload] * 4,
            [ttnn.MeshCoordinate(0, card) for card in range(4)],
            [0] * 4,
            cq_id,
        )

    def _uint_row(self, k):
        import ttnn

        return ttnn.from_torch(
            torch.zeros(1, 1, 1, k, dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.plan.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.plan.mesh),
        )

    def begin(self, position, cq_id=None, *, valid=True, staged=None, device_phases=False):
        import ttnn

        rows, cards = self.rows, self.cards
        if position >= cards.capacity:
            raise ValueError("Device compressed capacity exceeded")
        if staged is None:
            values = torch.tensor(
                [[(p // 2 if p % 2 else -1), p, 0, 0] for p in range(position, position + rows)], dtype=torch.int32
            )
            host = ttnn.from_torch(
                values.reshape(1, 1, rows, 4),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.plan.mesh),
            )
            if cq_id is None:
                ttnn.copy_host_to_device_tensor(host, self.slots)
            else:
                ttnn.copy_host_to_device_tensor(host, self.slots, cq_id=cq_id)
            if not device_phases:
                table = self.plan._frequencies(True)
                pairs = torch.arange(position, position + rows)
                self.plan.write(phase_rows(table[pairs - pairs % 2]), self.pair_phases, cq_id=cq_id)
        else:
            kwargs = {} if cq_id is None else dict(cq_id=cq_id)
            ttnn.copy_host_to_device_tensor(staged["slots"], self.slots, **kwargs)
            if not device_phases:
                ttnn.copy_host_to_device_tensor(staged["pair_phases"], self.pair_phases, **kwargs)
        carry = torch.zeros(1, 1, rows, rows)
        carry[0, 0, 0, self.carry_row] = 1.0
        self.plan.write(carry, self.carry, cq_id=cq_id)
        cards.position = position
        if valid:
            self.write_lengths(cq_id)

    def write_lengths(self, cq_id=None):
        cards = self.cards
        queue = 0 if cq_id is None else cq_id
        for ratio in cards.valid:
            cards.write_valid(ratio, (cards.position + 1) // ratio, cq_id=queue)
        if self.per_row:
            self.write_row_lengths(queue)

    def write_row_lengths(self, cq_id):
        """One length word per row. Shared ``cards.valid`` stays the row-0 length.

        ``index_scores_rows`` writes -inf past that word and does not read ``row_valid``.
        Decode keeps the full-capacity masks for the matmul reconstruction and does not
        upload them. A prompt pass does not allocate those masks. The length words are
        what this write fills, for either plan.
        """
        from .row_select import row_lengths

        import os

        if os.environ.get("QWEN38_DS41_BATCH_ROW_LENGTHS") == "1":
            return self._write_row_lengths_batch(cq_id)
        position = int(self.cards.position)
        for ratio, words in self.row_length_words.items():
            lengths = row_lengths(position, self.rows, int(ratio))
            for row in range(len(words)):
                self._write_length_word(self.row_length_words[ratio][row], lengths[row], cq_id)

    def _write_row_lengths_batch(self, cq_id):
        """Same per-row words and destination addresses, with one blocking batch fence.

        The native region writer retains all array owners until completion. Each
        row has a distinct allocation; its four mesh destinations are disjoint.
        Shared masks and the shared length words keep their existing ordering.
        """
        import numpy as np
        import ttnn

        from .row_select import row_lengths

        tensors, payloads, coordinates, offsets = [], [], [], []
        position = int(self.cards.position)
        for ratio, words in self.row_length_words.items():
            lengths = row_lengths(position, self.rows, int(ratio))
            for word, length in zip(words, lengths):
                payload = np.zeros(16, dtype=np.int32)
                payload[0] = length
                payload = payload.view(np.uint8)
                for card in range(4):
                    tensors.append(word)
                    payloads.append(payload)
                    coordinates.append(ttnn.MeshCoordinate(0, card))
                    offsets.append(0)
        if tensors:
            write_device_regions(ttnn,
                tensors, payloads, coordinates, offsets, cq_id
            )

    def commit(self, consumed):
        self.carry_row = consumed - 1

    def adopt(self, other):
        """Take the partial pair from another plan's last committed row."""
        import os

        if (
            os.environ.get("QWEN38_DS41_DEVICE_METADATA") == "1"
            and self.last
            and self.rows <= 32
            and other.rows <= 32
            and torch.get_default_dtype() == torch.float32
        ):
            from time import perf_counter
            from .fused.row_metadata import copy_carry

            if self.plan.mesh is not other.plan.mesh:
                raise ValueError("Device carry transfer requires the same mesh owner")
            started = perf_counter()
            sources, targets = [], []
            for layer, mine in self.last.items():
                sources.extend(other.last[layer])
                targets.extend(mine)
            copy_carry(sources, targets, other.carry_row)
            self.carry_row = 0
            self.plan._device_carry_budget = dict(
                device_carry=1, device_carry_pairs=len(sources), device_carry_ms=(perf_counter() - started) * 1000
            )
            return
        for layer, mine in self.last.items():
            for value, target in zip(other.last[layer], mine):
                row = other.plan.read(value)[0, 0, other.carry_row]
                self.plan.write(self._row(row), target)
        self.carry_row = 0

    def seed(self, state, position):
        """After capture: host rows to the cards, and the partial group into row 0."""
        self.cards.push(state, position)
        self.carry_row = 0
        if not position:
            return
        for layer, (kv, gate) in self.last.items():
            compressor = state.compressors[layer]
            slot = (position - 1) % 2
            self.plan.write(self._row(compressor.kv_state[:, slot]), kv)
            self.plan.write(self._row(compressor.score_state[:, slot]), gate)

    def _row(self, value):
        rows = torch.zeros(1, 1, self.rows, value.shape[-1])
        rows[0, 0, 0] = value.float().reshape(-1)
        return rows

    def sync(self):
        """Hand the partial group back to the single-row buffers before a host pull."""
        import ttnn

        for layer, (kv, gate) in self.last.items():
            source = self.cards.sources[layer]
            for value, destination in ((kv, source["prev_kv"]), (gate, source["prev_gate"])):
                row = self.plan.read(value)[0, 0, self.carry_row].float().reshape(1, 1, 1, -1).contiguous()
                self.cards._upload(row, destination, ttnn.TILE_LAYOUT)

    def append(self, layer, x):
        import ttnn

        cards, plan = self.cards, self.plan
        source = cards.sources[layer]
        eps, kernel = cards.args.norm_eps, cards.kernel
        wide = ttnn.typecast(x, ttnn.float32)
        program = cards.compressor_program(wide)
        kv = ttnn.linear(wide, source["wkv"], dtype=ttnn.float32, compute_kernel_config=kernel, program_config=program)
        if source["ratio"] == 2:
            gate = ttnn.linear(
                wide, source["wgate"], dtype=ttnn.float32, compute_kernel_config=kernel, program_config=program
            )
            last_kv, last_gate = self.last[layer]

            import os

            fused_pool = False
            if os.environ.get("QWEN38_DS41_COMPRESSOR_POOL_FUSE") == "1":
                from .fused.compressor_pool import compressor_pool, compressor_pool_supported

                fused_pool = compressor_pool_supported(kv, gate, last_kv, last_gate, self.carry, self.shift)
            if fused_pool:
                pooled = compressor_pool(kv, gate, last_kv, last_gate, self.carry, self.shift)
                if not hasattr(self, "pool_fused_layers"):
                    self.pool_fused_layers = {}
                self.pool_fused_layers[layer] = {
                    "kernel": "ds41_compressor_pool", "variant": "pair_rows", "rows": self.rows, "width": 512
                }
            else:
                def before(value, last):
                    # Each row's previous token: row j-1, and for row 0 the last committed row.
                    carried = ttnn.matmul(self.carry, last, dtype=ttnn.float32, compute_kernel_config=kernel)
                    shifted = ttnn.matmul(self.shift, value, dtype=ttnn.float32, compute_kernel_config=kernel)
                    return ttnn.add(carried, shifted)

                prior_kv, prior_gate = before(kv, last_kv), before(gate, last_gate)
                share = ttnn.sigmoid(ttnn.subtract(gate, prior_gate))
                pooled = ttnn.add(ttnn.multiply(kv, share), ttnn.multiply(prior_kv, ttnn.rsub(share, 1.0)))
                ttnn.copy(kv, last_kv)
                ttnn.copy(gate, last_gate)
            turn = self.pair_phases
        else:
            pooled = kv
            turn = plan.phases[True]
        latent = ttnn.rms_norm(
            ttnn.typecast(pooled, ttnn.bfloat16), weight=source["norm"], epsilon=eps, compute_kernel_config=kernel
        )
        key = ttnn.rms_norm(
            ttnn.linear(latent, source["wk"], dtype=ttnn.bfloat16, compute_kernel_config=kernel),
            weight=source["knorm"],
            epsilon=eps,
            compute_kernel_config=kernel,
        )
        append_row_band(
            rope_rows(latent, turn, target=not plan.prefill),
            rope_rows(key, turn, target=not plan.prefill),
            source["kv"],
            source["keys"],
            self.slots,
            rows=self.rows,
            slot_index=source["slot_index"],
        )

    def project_query_rows(self, layer, qr):
        """One query linear, one head swap and one RoPE over every verify row.

        One row is a head tile, so the shared phase is row 0. More rows are bands,
        and band r takes phase row r of the table attention already uploaded.
        """
        import ttnn

        from .fused.rope_rows import rope_rows
        from .row_plan import RowAttention, row_heads_enabled

        cards, args = self.cards, self.cards.args
        if tuple(qr.shape)[2] != self.rows:
            qr = qr[:, :, : self.rows, :]
        wide = ttnn.linear(
            qr, cards.index[layer]["wq"], dtype=ttnn.bfloat16, compute_kernel_config=cards.kernel
        )
        if row_heads_enabled():
            from .fused.row_heads import rows_to_heads

            heads = rows_to_heads(wide, args.index_n_heads, args.index_head_dim)
        else:
            heads = RowAttention.reshape(wide, (1, self.rows, args.index_n_heads, args.index_head_dim))
        ttnn.deallocate(wide)
        rope_rows(heads, self.plan.phases[True], shared=self.rows == 1, target=not self.plan.prefill)
        # One launch. A copy per row was most of this stage.
        from .fused.query_rows import scatter_query_rows

        scatter_query_rows(heads, self.query[layer])
        ttnn.deallocate(heads)

    def project_factor_rows(self, layer, x):
        """One factor linear over every verify row. Its program's M tile holds the pass."""
        import ttnn

        cards, args = self.cards, self.cards.args
        scale = args.index_head_dim**-0.5 * args.index_n_heads**-0.5
        if tuple(x.shape)[2] != self.rows:
            x = x[:, :, : self.rows, :]
        raw = ttnn.linear(
            x,
            cards.index[layer]["weights_proj"],
            dtype=ttnn.bfloat16,
            compute_kernel_config=cards.kernel,
            program_config=cards.factor_program,
        )
        factors = ttnn.multiply(raw, scale)
        ttnn.deallocate(raw)
        # One launch. A copy per row was most of this stage.
        from .fused.factor_rows import scatter_factor_rows

        scatter_factor_rows(factors, self.factors[layer])
        ttnn.deallocate(factors)

    def select(self, layer, x, qr, slab, mask):
        if self.per_row:
            if getattr(self.plan, "prefill_half", False):
                return self.select_prefill_halves(layer, x, qr)
            return self.select_per_row(layer, x, qr, slab, mask)
        import ttnn

        cards, plan, args = self.cards, self.plan, self.cards.args
        index = cards.index[layer]
        owner = cards.sources[index["owner"]]
        kernel = cards.kernel
        query = ttnn.linear(qr[:, :, :1, :], index["wq"], dtype=ttnn.bfloat16, compute_kernel_config=kernel)
        q = rope_rows(
            ttnn.reshape(query, (1, 1, args.index_n_heads, args.index_head_dim)), plan.phases[True], shared=True
        )
        factors = ttnn.multiply(
            ttnn.linear(
                x[:, :, :1, :],
                index["weights_proj"],
                dtype=ttnn.bfloat16,
                compute_kernel_config=kernel,
                program_config=cards.factor_program,
            ),
            args.index_head_dim**-0.5 * args.index_n_heads**-0.5,
        )
        if index_scores_enabled():
            from .fused.index_scores import index_scores

            ranked = fp_allocate_scores(owner["keys"])
            index_scores(q, factors, owner["keys"], ranked, cards.length_words[owner["ratio"]], precise=True)
        else:
            dots = ttnn.matmul(q, ttnn.transpose(owner["keys"], -1, -2), compute_kernel_config=kernel)
            scores = ttnn.sum(ttnn.multiply(ttnn.relu(dots), ttnn.transpose(factors, -1, -2)), dim=-2, keepdim=True)
            masked = ttnn.add(scores, cards.valid[owner["ratio"]])
            ranked = ttnn.to_layout(ttnn.typecast(masked, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        import os

        ids = None
        striped = False
        if topk_live_enabled() and os.environ.get("QWEN38_DS41_TOPK_ROW_STRIPES") == "1":
            from .fused.topk_stripes import take_one

            ids = take_one(ranked, cards.length_words[owner["ratio"]], k=args.index_topk)
            striped = ids is not None
        if ids is None and topk_live_enabled():
            from .fused.topk_live import topk_live

            ids = topk_live(ranked, cards.length_words[owner["ratio"]], k=args.index_topk)
        elif ids is None:
            ids = ttnn.experimental.topk_large_indices(ranked, k=args.index_topk)
        from .kernel_capture import record_topk

        record_topk(layer, striped)
        select_rows(ids, owner["kv"], slab, mask)

    def select_per_row(self, layer, x, qr, slab, mask):
        """Each row's own query, scores and top-k, gathered into one slab.

        The query linear, the RoPE and the factor linear each run once over the pass.
        One program scores every row and reads the keys once. It writes -inf past each row's own
        length, so this path does not add the row mask again. The live top-k searches that row's
        page of the score slab; with the switch off, the full-width top-k searches the same page.
        A prompt pass searches every row in one launch (``select_prefill_halves``). Decode still
        launches one row at a time. One program then writes every row's segment of the slab and
        opens only that segment.
        """
        import ttnn

        from .fused.index_scores import index_scores_rows

        cards, args = self.cards, self.cards.args
        index = cards.index[layer]
        owner = cards.sources[index["owner"]]
        ratio = owner["ratio"]
        self.project_query_rows(layer, qr)
        self.project_factor_rows(layer, x)
        index_scores_rows(
            self.query[layer],
            self.factors[layer],
            owner["keys"],
            self.row_scores[ratio],
            self.row_length_words[ratio],
            precise=True,
            compression_ratio=ratio,
        )
        import os

        use_live = topk_live_enabled()
        striped = False
        if use_live and os.environ.get("QWEN38_DS41_TOPK_ROW_STRIPES") == "1":
            from .fused.topk_stripes import take_rows

            striped = (
                take_rows(
                    self.row_scores[ratio],
                    self.row_length_words[ratio],
                    self.picked[layer],
                    k=args.index_topk,
                )
                is True
            )
        if not striped and use_live and os.environ.get("QWEN38_DS41_TOPK_ROWS") == "1":
            from .fused.topk_live import topk_live_rows

            # Same row search kernel and length words, writing the persistent ids directly.
            topk_live_rows(
                self.row_scores[ratio],
                self.row_length_words[ratio],
                self.picked[layer],
                k=args.index_topk,
            )
        elif not striped:
            use_live = topk_live_enabled()
            if use_live:
                from .fused.topk_live import topk_live
            for row in range(self.rows):
                if use_live:
                    ids = topk_live(
                        self.row_scores[ratio], self.row_length_words[ratio][row], k=args.index_topk, row=row
                    )
                else:
                    one = self.row_scores[ratio][:, :, row : row + 1, :]
                    ids = ttnn.experimental.topk_large_indices(one, k=args.index_topk)
                    ttnn.deallocate(one)
                ttnn.copy(ids, self.picked[layer][row])
                ttnn.deallocate(ids)
        from .kernel_capture import record_topk

        record_topk(layer, striped)
        if self.plan.direct_narrow_enabled():
            self.plan.gather_narrow(layer, self.picked[layer], owner["kv"])
            return
        select_row_slab(self.picked[layer], owner["kv"], slab, mask)

    def read_selection(self):
        """This pass's per-row ids, post-rope queries and scaled head factors, keyed by index source."""
        import ttnn

        if not self.per_row:
            raise RuntimeError("shared selection does not keep a row's own ids")
        args = self.cards.args
        found = {}
        for layer, rows in self.picked.items():
            ids, queries, factors = [], [], []
            for row in range(self.rows):
                raw = ttnn.to_torch(ttnn.get_device_tensors(rows[row])[0], dtype=torch.int32).reshape(-1)
                ids.append(raw.to(torch.int64))
                queries.append(
                    self.plan.read(self.query[layer][row]).reshape(args.index_n_heads, args.index_head_dim).float()
                )
                factors.append(self.plan.read(self.factors[layer][row]).reshape(-1).float())
            found[int(layer)] = dict(ids=torch.stack(ids), query=torch.stack(queries), factors=torch.stack(factors))
        return found

    def select_prefill_halves(self, layer, x, qr):
        """Score every prompt row once, then gather 16 rows at a time.

        One 32-row slab select does not fit the served context. Each ``select_row_slab`` writes
        only that half's ids into the scratch slab. The plan copies both halves into the 32-row
        segment the pass attends. A row never reads the other half's picks. The live top-k is one
        launch: each core searches one row up to that row's length and writes that row's ids.
        """
        import ttnn

        from .fused.index_scores import index_scores_rows

        cards, args = self.cards, self.cards.args
        index = cards.index[layer]
        owner = cards.sources[index["owner"]]
        ratio = owner["ratio"]
        self.project_query_rows(layer, qr)
        self.project_factor_rows(layer, x)
        index_scores_rows(
            self.query[layer],
            self.factors[layer],
            owner["keys"],
            self.row_scores[ratio],
            self.row_length_words[ratio],
            precise=True,
            compression_ratio=ratio,
        )
        import os

        striped = False
        if topk_live_enabled() and os.environ.get("QWEN38_DS41_TOPK_ROW_STRIPES") == "1":
            from .fused.topk_stripes import take_rows

            striped = (
                take_rows(
                    self.row_scores[ratio],
                    [self.row_length_words[ratio][row] for row in range(self.rows)],
                    [self.picked[layer][row] for row in range(self.rows)],
                    k=args.index_topk,
                )
                is True
            )
        if not striped and topk_live_enabled():
            from .fused.topk_live import topk_live_rows

            topk_live_rows(
                self.row_scores[ratio],
                [self.row_length_words[ratio][row] for row in range(self.rows)],
                [self.picked[layer][row] for row in range(self.rows)],
                k=args.index_topk,
            )
        elif not striped:
            for row in range(self.rows):
                one = self.row_scores[ratio][:, :, row : row + 1, :]
                ids = ttnn.experimental.topk_large_indices(one, k=args.index_topk)
                ttnn.deallocate(one)
                ttnn.copy(ids, self.picked[layer][row])
                ttnn.deallocate(ids)
        from .kernel_capture import record_topk

        record_topk(layer, striped)
        picked = self.picked[layer]
        if self.plan.direct_narrow_enabled():
            self.plan.gather_narrow(layer, picked[:16], owner["kv"], start=0)
            self.plan.gather_narrow(layer, picked[16:], owner["kv"], start=16)
            return
        slab, mask = self.plan.slabs[layer], self.plan.selected[layer]
        select_row_slab(picked[:16], owner["kv"], slab, mask)
        self.plan.publish_prefill_half(layer, 0, 16)
        select_row_slab(picked[16:], owner["kv"], slab, mask)
        self.plan.publish_prefill_half(layer, 16, 16)

    def step(self, layer, x, qr, slab, mask):
        if layer in self.cards.sources:
            self.append(layer, x)
        self.select(layer, x, qr, slab, mask)
