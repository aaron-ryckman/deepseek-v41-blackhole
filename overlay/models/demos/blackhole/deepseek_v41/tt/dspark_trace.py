# SPDX-License-Identifier: Apache-2.0
"""The checkpoint's three draft blocks and head as one device trace.

Blocks share the target's fused HC, joint attention and expert kernels. Rows are
one seed and noise embeddings at the positions after the committed tap, and
every row sees the same 128 committed slots plus the whole block. Static BFP4 expert
banks stay on the cards, and routing runs on the cards too, so a draft has no
host stop. The host computes each committed tap's KV rows and the Markov step.
"""

from __future__ import annotations

import os
import time

import torch

from .attention import ring_slots
from .fused.kernel_variants import baseline_kernel_variants

# One seed plus noise rows. The checkpoint block is 5; a larger width is the same three blocks on more positions.
DRAFT_ROWS = int(os.environ.get("QWEN38_DS41_DRAFT_ROWS") or os.environ.get("DS41_DRAFT_ROWS") or "5")
TOP_K = 3


class _SharedBackend:
    """The surface InterleavedSharedExpert reads from a serving backend."""

    def __init__(self, mesh, rows, shared):
        self.mesh, self.rows, self.shared = mesh, rows, shared


class DraftBlock:
    def __init__(self, weights, mesh, stage, config):
        import ttnn

        from .attention import WindowAttention
        from .hc import HyperConnections
        from .model import row_norm_weight
        from .moe_shared import InterleavedSharedExpert
        from .row_plan import RowAttention

        layer, prefix = config.n_layers + stage, f"mtp.{stage}"
        self.stage, self.mesh = stage, mesh
        base = WindowAttention(weights, mesh, layer, config, prefix=f"{prefix}.attn.")
        self.attention = RowAttention(base, DRAFT_ROWS)
        self.attn_hc = HyperConnections(weights, mesh, layer, "attn", config, prefix=prefix)
        self.ffn_hc = HyperConnections(weights, mesh, layer, "ffn", config, prefix=prefix)
        self.attn_norm = row_norm_weight(weights.dense(f"{prefix}.attn_norm.weight"), mesh)
        self.ffn_norm = row_norm_weight(weights.dense(f"{prefix}.ffn_norm.weight"), mesh)
        self.gate_config = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        replicate = ttnn.ReplicateTensorToMesh(mesh)
        self.gate = ttnn.from_torch(
            weights.tensor(f"{prefix}.ffn.gate.weight").float().T.contiguous(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=replicate,
        )
        self.bias = ttnn.from_torch(
            weights.tensor(f"{prefix}.ffn.gate.bias").float().reshape(1, 1, 1, -1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=replicate,
        )
        from .moe_shared import SplitSharedExpert, shared_split_enabled, split_shared_shards

        if shared_split_enabled():
            # A quarter of the intermediate a die, as the main layers do (moe_shared.SplitSharedExpert).
            whole = [weights.dense(f"{prefix}.ffn.shared_experts.{p}.weight").T.contiguous().bfloat16() for p in ("w1", "w3", "w2")]
            backend = _SharedBackend(mesh, DRAFT_ROWS, list(split_shared_shards(*whole, mesh)))
            self.shared_expert = SplitSharedExpert(backend)
            return
        shared = []
        for projection in ("w1", "w3", "w2"):
            matrix = weights.dense(f"{prefix}.ffn.shared_experts.{projection}.weight").T.contiguous().bfloat16()
            shards = torch.zeros((4, 1, *matrix.shape), dtype=torch.bfloat16)
            shards[stage % 4, 0] = matrix
            shared.append(
                ttnn.from_torch(
                    shards,
                    dtype=ttnn.bfloat8_b,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                )
            )
        self.shared_expert = InterleavedSharedExpert(
            _SharedBackend(mesh, DRAFT_ROWS, shared), fused_activation=True, projection_dtype="float32"
        )


class DeviceDraft:
    """Weights load once at startup; ``bind`` captures the trace with each row plan."""

    def __init__(self, weights, mesh, config, experts, keep=8):
        import ttnn

        from .model import row_norm_weight

        if type(keep) is not int or not 1 <= keep <= 32:
            raise ValueError("draft logit keep must be in 1..32")
        # ``self.keep`` is the ring operand allocated in ``bind``. This width is separate.
        self.weights, self.mesh, self.config, self.experts = weights, mesh, config, experts
        self.logit_keep = keep
        self.blocks = [DraftBlock(weights, mesh, stage, config) for stage in range(3)]
        self.final_norm = row_norm_weight(weights.dense("mtp.2.norm.weight"), mesh)
        self.main_proj = weights.device("mtp.0.main_proj.weight", mesh, transpose=True, dtype=ttnn.bfloat8_b)
        self.main_norm = row_norm_weight(weights.dense("mtp.0.main_norm.weight"), mesh)
        # The draft head can read BF8 weights, halving vocabulary projection traffic.
        # The verifier still uses BF16 weights to check the proposed tokens.
        self.head_weight = None
        if (os.environ.get("DS41_DRAFT_HEAD_BF8") or os.environ.get("QWEN38_DS41_DRAFT_HEAD_BF8", "")) == "1":
            self.head_weight = weights.device("head.weight", mesh, transpose=True, dtype=ttnn.bfloat8_b)
        # The confidence head's hidden share runs here; the host adds the Markov share per row.
        proj = weights.tensor("mtp.2.confidence_head.proj.weight").float()[0, : config.dim]
        self.confidence_weight = ttnn.from_torch(
            torch.nn.functional.pad(proj.reshape(1, 1, config.dim, 1), (0, 31)),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.trace = None
        self.plan = None
        self.ring_seed = None
        self.queued = []
        self._write_cache = None
        self._bounded_writes = None
        self._embed_buf = None
        self._seed_ready = False
        self._seed_bad = False
        self.markov_rank = self.markov_scorer = None
        from .draft_handoff import HandoffBuffer

        # The next draft reads this. Off leaves the tensors unallocated, so a
        # captured trace has no extra op.
        self.handoff = HandoffBuffer()
        self.handoff_mode = "off"
        self.handoff_tensor = None
        self.handoff_keep = None
        self._prewritten = None
        self._handoff_write_ms = 0.0

    def bind(self, plan):
        """Allocate I/O through the plan, walk twice to warm, return the walker to capture."""
        import ttnn

        self.plan = plan
        self.markov_scorer = None
        self._commit_keep_dead = True
        c, rows = self.config, plan.rows
        ring = c.ring_size
        zeros = lambda *shape: torch.zeros(*shape, dtype=torch.bfloat16)
        upload = plan.upload
        self.inputs = upload(zeros(1, DRAFT_ROWS, c.hc_mult, c.dim))
        self.handoff_tensor = None
        self.handoff_keep = None
        from .draft_handoff import enabled

        if enabled():
            blank = torch.zeros(1, 1, 1, 4, dtype=torch.int32)
            self.handoff_tensor = upload(blank, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
            self.handoff_keep = upload(torch.zeros(1, 1, 1, 4, dtype=torch.int32), dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT)
        self.phases = upload(
            torch.zeros(1, 1, DRAFT_ROWS, c.rope_head_dim), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT
        )
        self.select = upload(zeros(1, 1, ring, DRAFT_ROWS))
        self.keep = upload(zeros(1, 1, ring, c.head_dim))
        self.mask = upload(zeros(1, DRAFT_ROWS, c.local_heads, ring))
        self.commit_rows = rows
        self.commit_select = upload(zeros(1, 1, ring, rows))
        self.commit_keep = upload(zeros(1, 1, ring, c.head_dim))
        from .fused.token_max import top_rows_result

        self.candidates = top_rows_result(plan.mesh, DRAFT_ROWS, self.logit_keep)
        self.confidence = upload(torch.zeros(1, 1, DRAFT_ROWS, 32), dtype=ttnn.float32)
        self.planes = upload(zeros(TOP_K, DRAFT_ROWS, c.dim), layout=ttnn.ROW_MAJOR_LAYOUT)
        coefficients = torch.zeros(1, 1, DRAFT_ROWS, 32)
        coefficients[..., 0] = 1.0
        self.initial_pre = upload(coefficients, dtype=ttnn.float32)
        self.ffn_input = upload(zeros(1, 1, DRAFT_ROWS, c.dim))
        topology = self.ffn_input.tensor_topology()
        self.ffn_topology = ttnn.TensorTopology(
            topology.distribution_shape(), topology.placements(), topology.mesh_coords()
        )
        shard = plan.views[0].routing_memory.shard_spec
        self.routing_memory = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(shard.grid, [DRAFT_ROWS, TOP_K], ttnn.ShardOrientation.ROW_MAJOR),
        )
        # No committed tap yet: zero selects keep the rings as seeded.
        plan.write(torch.ones(1, 1, ring, c.head_dim), self.commit_keep)
        plan.write(torch.ones(1, 1, ring, c.head_dim), self.keep)
        self._install_write_cache()
        if os.environ.get("QWEN38_DS41_DEVICE_MARKOV") == "1" and self.markov_rank is not None:
            from .device_markov import DeviceMarkovScorer
            from .fused.token_max import CORES

            candidates = len(ttnn.get_device_tensors(self.candidates)) * CORES * self.logit_keep
            self.markov_scorer = DeviceMarkovScorer(plan, rank=self.markov_rank, candidates=candidates)
        return self.walk

    def score_markov(self, base, head, previous_embedding):
        if self.markov_scorer is None:
            raise RuntimeError("Device Markov scorer was not provisioned before capture")
        started = time.perf_counter()
        scores = self.markov_scorer.score(base, head, previous_embedding)
        self.last_budget["markov_device_ms"] += (time.perf_counter() - started) * 1000
        self.last_budget["markov_device_calls"] += 1
        return scores

    def route(self, block, x):
        """Same score, bias and normalization as the checkpoint gate, on the cards."""
        import ttnn

        # The draft gate can reuse the main router block size for the 5120x128 multicast.
        block_tiles = int(os.environ.get("DS41_ROUTER_BLOCK") or os.environ.get("QWEN38_DS41_ROUTER_BLOCK") or 0)
        program = None
        if block_tiles:
            from .moe_shared import interleaved_program

            program = interleaved_program(x.device(), x.shape[-1], block.gate.shape[-1], block=block_tiles)
        logits = ttnn.matmul(
            x, block.gate, dtype=ttnn.float32, compute_kernel_config=block.gate_config, program_config=program
        )
        scores = ttnn.sqrt(ttnn.softplus(logits, beta=1.0, threshold=20.0))
        _, indices = ttnn.topk(ttnn.add(scores, block.bias), TOP_K, dim=-1)
        selected = ttnn.gather(scores, dim=-1, index=indices)
        weights = ttnn.multiply(ttnn.div(selected, ttnn.sum(selected, dim=-1, keepdim=True)), 1.5)
        row_weights = ttnn.reshape(
            ttnn.to_layout(ttnn.typecast(weights, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT), (DRAFT_ROWS, TOP_K)
        )
        picks = ttnn.reshape(
            ttnn.to_layout(ttnn.typecast(indices, ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT), (DRAFT_ROWS, TOP_K)
        )
        return weights, row_weights, picks

    def expert_pass(self, block, x):
        import ttnn
        from ttnn.operations.ccl import MoEActivationFunction

        from .moe_reduce import gather_reduce

        ttnn.copy(x, self.ffn_input)
        self.ffn_input.update_tensor_topology(self.ffn_topology)
        weights, row_weights, picks = self.route(block, self.ffn_input)
        sparse = ttnn.reshape(ttnn.to_layout(self.ffn_input, ttnn.ROW_MAJOR_LAYOUT), (1, DRAFT_ROWS, self.config.dim))
        bank = self.experts.banks[block.stage]
        outputs = ttnn.experimental.moe_compute(
            sparse,
            ttnn.to_memory_config(picks, self.routing_memory),
            ttnn.to_memory_config(row_weights, self.routing_memory),
            self.experts.table,
            bank["w0_w1"],
            bank["w2"],
            layer_id=0,
            output_height_shard_dim=1,
            intermediate_size=2304,
            has_bias=False,
            cluster_axis=0,
            topology=None,
            num_links=None,
            mux_core_range_set=None,
            optional_output_tensor=self.planes,
            activation_type=MoEActivationFunction.SILU_CLAMPED,
            local_combine=False,
            packed_slot_mapping=True,
            zero_fill_non_owned_rows=True,
            **self.experts.options,
        )
        for index in (0, 1, 2, 4):
            ttnn.deallocate(outputs[index])
        planes = ttnn.reshape(
            ttnn.to_layout(self.planes, ttnn.TILE_LAYOUT), (TOP_K, 1, DRAFT_ROWS, self.config.dim)
        )
        coefficients = ttnn.permute(ttnn.typecast(weights, ttnn.bfloat16), (3, 0, 2, 1))
        routed = ttnn.sum(ttnn.multiply(planes, coefficients), dim=0, keepdim=True)
        total = ttnn.add(ttnn.typecast(routed, ttnn.float32), block.shared_expert(self.ffn_input))
        return gather_reduce(total)

    @baseline_kernel_variants()
    def walk(self):
        import ttnn

        from .fused.ring_place import ring_place, ring_place_enabled, ring_place_fits

        # The copy is captured only when the switch is on and bind allocated the
        # buffer. Off is the previous walk: do not read handoff_tensor. A draft
        # built the old way (no such field) must still walk.
        from .draft_handoff import enabled, trace_reads_buffer

        if enabled():
            trace_reads_buffer(
                getattr(self, "handoff_tensor", None), getattr(self, "handoff_keep", None), ttnn.copy
            )
        from .fused.token_max import top_rows
        from .hc import row_kernels
        from .model import row_norm

        hc_mixes_rows, hc_pre_rows, hc_post_rows = row_kernels()
        if (os.environ.get("DS41_HC_FAST_DRAFT") or os.environ.get("QWEN38_DS41_HC_FAST_DRAFT", "1")) == "0":
            from .fused.hc_rows import hc_mixes_rows, hc_post_rows, hc_pre_rows
        plan, c = self.plan, self.config
        streams, previous = self.inputs, self.initial_pre
        for index, block in enumerate(self.blocks):
            ring = block.attention.base
            committed = plan.store["commit_kv", index]
            if ring_place_enabled() and ring_place_fits(ring.cache, committed, self.commit_select):
                # One program instead of four; the commit keep is zero exactly where the commit select picks a slot.
                ring_place(ring.cache, committed, self.commit_select)
            else:
                self._commit_keep_dead = False
                placed = ttnn.matmul(self.commit_select, committed, dtype=ttnn.bfloat16, compute_kernel_config=ring.kernel)
                ttnn.copy(ttnn.add(ttnn.multiply(ring.cache, self.commit_keep), placed), ring.cache)
            pre, post, comb = hc_mixes_rows(streams, block.attn_hc)
            x = row_norm(
                hc_pre_rows(streams, previous), block.attn_norm, epsilon=c.norm_eps, kernel=block.attn_hc.kernel
            )
            _, q, kv = block.attention.project(x, self.phases)
            attended = block.attention.finish(q, kv, self.select, self.keep, self.mask, None, self.phases)
            mids = hc_post_rows(attended, streams, post, comb)
            following, ffn_post, ffn_comb = hc_mixes_rows(mids, block.ffn_hc)
            x = row_norm(hc_pre_rows(mids, pre), block.ffn_norm, epsilon=c.norm_eps, kernel=block.ffn_hc.kernel)
            output = self.expert_pass(block, x)
            streams = hc_post_rows(output, mids, ffn_post, ffn_comb)
            previous = following
        head = plan.model.head
        collapsed = hc_pre_rows(streams, previous)
        share = ttnn.linear(collapsed, self.confidence_weight, dtype=ttnn.float32, compute_kernel_config=head.kernel)
        ttnn.copy(share, self.confidence)
        normalized = row_norm(collapsed, self.final_norm, epsilon=c.norm_eps, kernel=head.kernel)
        weight = head.weight if self.head_weight is None else self.head_weight
        local = ttnn.linear(normalized, weight, dtype=ttnn.float32, compute_kernel_config=head.kernel)
        top_rows(local, self.candidates, DRAFT_ROWS, self.logit_keep)

    def seed_rings(self, rings, length):
        """rings: one host [1,window,head] per block, slot p % window; device slot is p % ring."""
        c = self.config
        ring = c.ring_size
        for block, host in zip(self.blocks, rings):
            rows = torch.zeros(1, 1, ring, c.head_dim, dtype=torch.bfloat16)
            for position in range(max(0, length - c.window_size), length):
                rows[0, 0, position % ring] = host[0, position % c.window_size].bfloat16()
            self.plan.write(rows, block.attention.base.cache)

    def _tap_kv(self, taps, plan):
        import ttnn

        from .fused.rope_rows import rope_rows
        from .model import row_norm

        main = ttnn.concat(taps, dim=-1)
        main = ttnn.linear(main, self.main_proj, dtype=ttnn.bfloat16, compute_kernel_config=plan.model.head.kernel)
        main = row_norm(main, self.main_norm, epsilon=self.config.norm_eps, kernel=plan.model.head.kernel)
        for index, block in enumerate(self.blocks):
            base = block.attention.base
            kv = base._linear(main, base.wkv, program=base.wkv_program)
            with baseline_kernel_variants():
                rotated = rope_rows(base._norm(kv, base.kvnorm), plan.phases[False])
            yield index, base, rotated

    def tap_rows(self, taps, plan=None):
        """KV rows of every verified row, built in the pass; a draft commits a prefix.

        A shorter plan's rows go into the same buffers: its tile holds them, and the
        commit select never names a row past the ones committed.
        """
        import ttnn

        plan = plan or self.plan
        for index, _, kv in self._tap_kv(taps, plan):
            if plan.rows != self.commit_rows:
                kv = ttnn.reshape(kv, ttnn.Shape([1, 1, self.commit_rows, self.config.head_dim]), kv.padded_shape)
            self.plan.keep(("commit_kv", index), kv)

    def absorb(self, taps, plan):
        """Prefill: every row of the pass commits, so its KV goes straight into the draft rings."""
        import ttnn

        for _, base, kv in self._tap_kv(taps, plan):
            placed = ttnn.matmul(plan.select, kv, dtype=ttnn.bfloat16, compute_kernel_config=base.kernel)
            ttnn.copy(ttnn.add(ttnn.multiply(base.cache, plan.keep_mask), placed), base.cache)

    def queue(self, count, position):
        """The first ``count`` rows verified from ``position`` become committed taps."""
        self.queued.append((count, position))

    def _mask_value(self, position):
        c = self.config
        ring = c.ring_size
        visible = torch.full((ring,), -float("inf"))
        visible[ring_slots(position, c.window_size, ring)] = 0.0
        start = position + 1
        visible[(start + torch.arange(DRAFT_ROWS)) % ring] = 0.0
        return visible.reshape(1, 1, 1, ring).expand(1, DRAFT_ROWS, c.local_heads, ring).contiguous()

    def _cache_host(self, value, like):
        import ttnn

        return ttnn.from_torch(
            value,
            dtype=like.dtype,
            layout=like.layout,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def _copy_host(self, host, destination, cq):
        import ttnn

        if cq is None:
            ttnn.copy_host_to_device_tensor(host, destination)
        else:
            ttnn.copy_host_to_device_tensor(host, destination, cq_id=cq)

    def _install_write_cache(self):
        """Tilize the ring-shaped draft inputs once. A pass only copies the matching host tensor."""
        import json
        import os

        from .row_plan import ring_write_operands

        if os.environ.get("QWEN38_DS41_BOUNDED_WRITES") == "1":
            from .host_overlap import BoundedHostCache

            self._write_cache = None
            self._bounded_writes = BoundedHostCache(128 * 1024 * 1024)
            print(
                json.dumps(dict(event="bounded_writes", rows=self.commit_rows, bytes=self._bounded_writes.limit)),
                flush=True,
            )
            return
        if os.environ.get("QWEN38_DS41_WRITE_CACHE") != "1":
            return
        c = self.config
        ring = c.ring_size
        if ring > 256 or self.commit_rows > 8:
            print(
                json.dumps({"event": "write_cache", "skip": "size", "ring": ring, "rows": self.commit_rows}),
                flush=True,
            )
            return
        commit_select, commit_keep = [], []
        for count in range(self.commit_rows + 1):
            selects, keeps = [], []
            for slot in range(ring):
                if count == 0 and slot:
                    selects.append(selects[0])
                    keeps.append(keeps[0])
                    continue
                select = torch.zeros(1, 1, ring, self.commit_rows)
                keep = torch.ones(1, 1, ring, c.head_dim)
                for row in range(count):
                    at = (slot + row) % ring
                    select[0, 0, at, row] = 1.0
                    keep[0, 0, at] = 0.0
                selects.append(self._cache_host(select, self.commit_select))
                keeps.append(self._cache_host(keep, self.commit_keep))
            commit_select.append(selects)
            commit_keep.append(keeps)
        draft_select, draft_keep, mask_full = [], [], []
        for slot in range(ring):
            select, keep = ring_write_operands(slot, DRAFT_ROWS, ring, c.head_dim)
            draft_select.append(self._cache_host(select, self.select))
            draft_keep.append(self._cache_host(keep, self.keep))
            # position % ring == slot, and the window is already full.
            mask_full.append(self._cache_host(self._mask_value(slot + ring), self.mask))
        mask_short = [
            self._cache_host(self._mask_value(position), self.mask) for position in range(c.window_size - 1)
        ]
        self._write_cache = dict(
            ring=ring,
            commit_select=commit_select,
            commit_keep=commit_keep,
            select=draft_select,
            keep=draft_keep,
            mask_full=mask_full,
            mask_short=mask_short,
        )
        print(json.dumps({"event": "write_cache", "ring": ring, "commits": self.commit_rows + 1}), flush=True)

    @staticmethod
    def _host_charge(like):
        from math import prod

        # These cached operands are BF16. Charge all four mesh replicas and tile
        # padding, plus a second payload's allowance for conversion backing.
        return 2 * 4 * 2 * prod(like.padded_shape)

    def _bounded_commit(self, consume=True):
        dead = bool(getattr(self, "_commit_keep_dead", False))
        key = ("commit", dead, tuple((count, at % self.config.ring_size) for count, at in self.queued))
        cost = self._host_charge(self.commit_select) + (0 if dead else self._host_charge(self.commit_keep))

        def build():
            # The outer ``consume`` flag owns the queue. A preload builds the
            # same masks and leaves the queue so a dropped write can rebuild them.
            select, keep = self._commit_operands(consume=False)
            return self._cache_host(select, self.commit_select), (
                None if dead else self._cache_host(keep, self.commit_keep)
            )

        value = self._bounded_writes.get(key, cost, build)
        if consume:
            self.queued = []
        return value

    def _bounded_geometry(self, position):
        from .row_plan import ring_write_operands

        dead = all(getattr(block.attention, "_keep_dead", False) for block in self.blocks)
        c = self.config
        at = ("full", position % c.ring_size) if position >= c.window_size - 1 else ("short", position)
        cost = (
            self._host_charge(self.select)
            + self._host_charge(self.mask)
            + (0 if dead else self._host_charge(self.keep))
        )

        def build():
            select, keep = ring_write_operands(position + 1, DRAFT_ROWS, c.ring_size, c.head_dim)
            return (
                self._cache_host(select, self.select),
                None if dead else self._cache_host(keep, self.keep),
                self._cache_host(self._mask_value(position), self.mask),
            )

        return self._bounded_writes.get(("geometry", dead, at), cost, build)

    def _take_cached_commit(self, consume=True):
        cache = self._write_cache
        if not cache:
            return None
        queued = self.queued
        if not queued:
            return cache["commit_select"][0][0], cache["commit_keep"][0][0]
        if len(queued) != 1:
            return None
        count, at = queued[0]
        if type(count) is not int or type(at) is not int or not 0 <= count <= self.commit_rows:
            return None
        if consume:
            self.queued = []
        slot = at % cache["ring"]
        return cache["commit_select"][count][slot], cache["commit_keep"][count][slot]

    def _commit_operands(self, consume=True):
        c, ring = self.config, self.config.ring_size
        select = torch.zeros(1, 1, ring, self.commit_rows)
        keep = torch.ones(1, 1, ring, c.head_dim)
        for count, position in self.queued:
            for row in range(count):
                slot = (position + row) % ring
                select[0, 0, slot, row] = 1.0
                keep[0, 0, slot] = 0.0
        if consume:
            self.queued = []
        return select, keep

    def _embed_inputs(self, seed, embedding_table, noise, hc_mult):
        """One buffer for the draft rows. Noise rows stay; only the seed row changes."""
        row = embedding_table[seed]
        if row.ndim > 1:
            row = row.reshape(-1)
        row = row.bfloat16()
        buf = self._embed_buf
        if buf is None or buf.shape[-1] != row.numel():
            noise_row = embedding_table[noise]
            if noise_row.ndim > 1:
                noise_row = noise_row.reshape(-1)
            buf = row.new_empty(1, DRAFT_ROWS, hc_mult, row.numel())
            buf[:, 1:] = noise_row.bfloat16()
            self._embed_buf = buf
            if not getattr(self, "_draft_buf_logged", False):
                self._draft_buf_logged = True
                print('{"event": "draft_buf"}', flush=True)
        buf[:, 0] = row
        return buf

    def _seed_pages(self):
        """Pages in draft row 0. The stream stores row j at page j * width_tiles."""
        shape = [int(n) for n in self.inputs.shape]
        tile = 32
        shape[-2] = (shape[-2] + tile - 1) // tile
        shape[-1] = (shape[-1] + tile - 1) // tile
        pages = 1
        for index, size in enumerate(shape):
            if index == 1:
                continue
            pages *= size
        return pages

    def _write_seed_row(self, value, cq):
        """Upload the seed row. The noise rows already sit in the later pages."""
        import json

        import numpy as np
        import ttnn

        if self._seed_bad:
            self.plan.write(value, self.inputs, cq_id=cq)
            return
        row = value[:, :1]
        if not row.is_contiguous():
            row = row.contiguous()
        host = ttnn.from_torch(
            row,
            dtype=self.inputs.dtype,
            layout=self.inputs.layout,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        coord = self.inputs.device_coords()[0]
        shard = host.host_buffer().get_shard(coord)
        raw = None if shard is None else np.ascontiguousarray(torch.from_dlpack(shard).reshape(-1).numpy())
        pages = self._seed_pages()
        expected = pages * int(self.inputs.buffer_page_size())
        if raw is None or raw.size != expected:
            self._seed_bad = True
            if not getattr(self, "_draft_seed_logged", False):
                self._draft_seed_logged = True
                print(
                    json.dumps(
                        {
                            "event": "draft_seed",
                            "skip": "size",
                            "got": None if raw is None else int(raw.size),
                            "expected": expected,
                        }
                    ),
                    flush=True,
                )
            self.plan.write(value, self.inputs, cq_id=cq)
            return
        ttnn._ttnn.tensor.experimental_write_device_region(
            self.inputs, raw, coord, 0, 0 if cq is None else int(cq), True
        )
        if not getattr(self, "_draft_seed_logged", False):
            self._draft_seed_logged = True
            print(json.dumps({"event": "draft_seed", "bytes": int(raw.size), "pages": pages}), flush=True)

    def _write_handoff_tensor(self, record, cq):
        """Copy the accepted-count record into the buffer the draft trace reads."""
        if getattr(self, "handoff_tensor", None) is None or record is None:
            return
        value = torch.tensor(
            [1, int(record.consumed), int(record.last_token), int(record.position)],
            dtype=torch.int32,
        ).reshape(1, 1, 1, 4)
        self.plan.write(value, self.handoff_tensor, cq_id=cq)

    def _write_inputs(self, seed, position, embedding_table, frequencies, noise, cq, consume=True):
        """Write commit, geometry, phases, and the seed row. Return the timing marks.

        ``consume`` false leaves ``queued`` in place. A preload uses that so a
        later drop can build the same masks again.
        """
        import os

        from .row_plan import phase_rows, ring_write_operands

        started = time.perf_counter()
        plan, c = self.plan, self.config
        ring = c.ring_size
        marks = [started]
        bounded = getattr(self, "_bounded_writes", None)
        cached = self._bounded_commit(consume=consume) if bounded is not None else self._take_cached_commit(consume=consume)
        if cached is None:
            select, keep = self._commit_operands(consume=consume)
            plan.write(select, self.commit_select, cq_id=cq)
            plan.write(keep, self.commit_keep, cq_id=cq)
        else:
            self._copy_host(cached[0], self.commit_select, cq)
            if cached[1] is not None:
                self._copy_host(cached[1], self.commit_keep, cq)
        marks.append(time.perf_counter())
        start = position + 1
        cache = self._write_cache
        if bounded is not None:
            select, keep, mask = self._bounded_geometry(position)
            self._copy_host(select, self.select, cq)
            if keep is not None:
                self._copy_host(keep, self.keep, cq)
            self._copy_host(mask, self.mask, cq)
        elif cache is None:
            select, keep = ring_write_operands(start, DRAFT_ROWS, ring, c.head_dim)
            plan.write(select, self.select, cq_id=cq)
            plan.write(keep, self.keep, cq_id=cq)
            plan.write(self._mask_value(position), self.mask, cq_id=cq)
        else:
            slot = start % ring
            self._copy_host(cache["select"][slot], self.select, cq)
            self._copy_host(cache["keep"][slot], self.keep, cq)
            if position >= c.window_size - 1:
                mask = cache["mask_full"][position % ring]
            else:
                mask = cache["mask_short"][position]
            self._copy_host(mask, self.mask, cq)
        marks.append(time.perf_counter())
        plan.write(phase_rows(frequencies[start : start + DRAFT_ROWS]), self.phases, cq_id=cq)
        marks.append(time.perf_counter())
        if os.environ.get("QWEN38_DS41_DRAFT_BUF") == "1":
            value = self._embed_inputs(seed, embedding_table, noise, c.hc_mult)
        else:
            tokens = torch.tensor([seed, *([noise] * (DRAFT_ROWS - 1))])
            value = embedding_table[tokens].bfloat16().reshape(1, DRAFT_ROWS, 1, -1).expand(1, DRAFT_ROWS, c.hc_mult, -1)
            value = value.contiguous()
        if os.environ.get("QWEN38_DS41_DRAFT_SEED") == "1" and self._seed_ready:
            self._write_seed_row(value, cq)
        else:
            plan.write(value, self.inputs, cq_id=cq)
            if os.environ.get("QWEN38_DS41_DRAFT_SEED") == "1":
                self._seed_ready = True
        marks.append(time.perf_counter())
        return started, marks, marks[-1], bounded

    def _wait_cq1(self):
        """Block until the queued draft-input writes have landed."""
        import ttnn

        ttnn.event_synchronize(ttnn.record_event(self.mesh, 1))

    def _drop_preload(self):
        """Finish any queued input writes and forget them. The commit queue stays."""
        if getattr(self, "_prewritten", None) is None:
            return
        self._wait_cq1()
        self._prewritten = None
        self._handoff_write_ms = 0.0

    def clear_handoff(self):
        """Drop a published record and any input writes queued for the next draft."""
        handoff = getattr(self, "handoff", None)
        if handoff is not None:
            handoff.invalidate()
        self.handoff_mode = "off"
        self._drop_preload()

    def preload_handoff(self, seed, position, embedding_table, frequencies, noise):
        """Queue the next draft's inputs on command queue 1. Does not consume ``queued``.

        The host stretch after verify (the session emit) overlaps this DMA. The
        next ``run`` waits only for what is still in flight.
        """
        if self._prewritten is not None:
            self._wait_cq1()
            self._prewritten = None
        started = time.perf_counter()
        record = self.handoff.peek() if getattr(self, "handoff_tensor", None) is not None else None
        try:
            # The draft that filled ``_embed_buf`` ran under inference mode, so that
            # buffer is an inference tensor. This call is after that context ends.
            # Re-enter the mode for the write; an inplace update is illegal outside it.
            with torch.inference_mode():
                if record is not None:
                    self._write_handoff_tensor(record, 1)
                self._write_inputs(
                    int(seed), int(position), embedding_table, frequencies, noise, 1, consume=False
                )
        except BaseException:
            self._prewritten = None
            try:
                self._wait_cq1()
            except BaseException:
                pass
            raise
        self._prewritten = (int(seed), int(position))
        self._handoff_write_ms = (time.perf_counter() - started) * 1000
        return True

    def _execute_draft(self, overlap, started, marks, written, bounded, *, preloaded_write_ms=None, tensor_ms=0.0):
        """Replay the draft trace and read its candidates. The write section has already finished."""
        import ttnn

        plan = self.plan
        overlap_ms = None
        if preloaded_write_ms is not None:
            # The inputs were queued on the previous pass. Wait for that DMA, then replay.
            waited = time.perf_counter()
            event = ttnn.record_event(self.mesh, 1)
            if overlap is None:
                ttnn.event_synchronize(event)
            else:
                ttnn.wait_for_event(0, event)
            residual_ms = (time.perf_counter() - waited) * 1000
            trace_start = time.perf_counter()
            if overlap is None:
                ttnn.execute_trace(self.mesh, self.trace, cq_id=0, blocking=True)
            else:
                ttnn.execute_trace(self.mesh, self.trace, cq_id=0, blocking=False)
                trace_event = ttnn.record_event(self.mesh, 0)
                window = time.perf_counter()
                try:
                    overlap()
                finally:
                    overlapped = time.perf_counter()
                    ttnn.event_synchronize(trace_event)
                overlap_ms = (overlapped - window) * 1000
            ran = time.perf_counter()
            write_ms = residual_ms
            write_commit_ms = write_geom_ms = write_phase_ms = write_embed_ms = 0.0
        else:
            if overlap is None:
                ttnn.execute_trace(self.mesh, self.trace, cq_id=0, blocking=True)
            else:
                # Queue 0 stalls until the draft inputs land, without the host waiting first.
                event = ttnn.record_event(self.mesh, 1)
                ttnn.wait_for_event(0, event)
                ttnn.execute_trace(self.mesh, self.trace, cq_id=0, blocking=False)
                trace_event = ttnn.record_event(self.mesh, 0)
                window = time.perf_counter()
                try:
                    overlap()
                finally:
                    overlapped = time.perf_counter()
                    ttnn.event_synchronize(trace_event)
                overlap_ms = (overlapped - window) * 1000
            ran = time.perf_counter()
            write_ms = (written - started) * 1000 + tensor_ms
            write_commit_ms = (marks[1] - marks[0]) * 1000
            write_geom_ms = (marks[2] - marks[1]) * 1000
            write_phase_ms = (marks[3] - marks[2]) * 1000
            write_embed_ms = (marks[4] - marks[3]) * 1000
            trace_start = written
        from .fused.token_max import read_top_rows

        candidates = read_top_rows(self.candidates, plan.model.head.weight.shape[-1], DRAFT_ROWS, self.logit_keep)
        self.hidden_confidence = plan.read(self.confidence).reshape(1, 1, DRAFT_ROWS, 32)[0, 0, :, 0].tolist()
        self.last_budget = dict(
            write_ms=write_ms,
            write_commit_ms=write_commit_ms,
            write_geom_ms=write_geom_ms,
            write_phase_ms=write_phase_ms,
            write_embed_ms=write_embed_ms,
            trace_ms=(ran - trace_start) * 1000,
            read_ms=(time.perf_counter() - ran) * 1000,
        )
        if preloaded_write_ms is not None:
            # The enqueue happened on the previous pass. This pass only waited out the remainder.
            self.last_budget["handoff_write_ms"] = preloaded_write_ms
            self.last_budget["handoff"] = 1
        if self.markov_scorer is not None:
            self.last_budget.update(markov_device_ms=0.0, markov_device_calls=0)
        if bounded is not None:
            self.last_budget.update(
                bounded_write_bytes=bounded.bytes,
                bounded_write_hits=bounded.hits,
                bounded_write_misses=bounded.misses,
                bounded_write_evictions=bounded.evictions,
            )
        if overlap_ms is not None:
            self.last_budget["overlap_ms"] = overlap_ms
            self.last_budget["pipe"] = 1
        return candidates

    def run(self, seed, position, embedding_table, frequencies, noise, *, overlap=None):
        """Draft the rows after committed ``position``; return each row's (values, tokens).

        With ``overlap``, input writes go out on queue 1 and the trace waits for them there.
        The host runs ``overlap`` while queue 0 replays, then waits for that replay before the read.
        A kept preload skips those writes: they were queued at the end of the previous pass.
        """
        from .draft_handoff import enabled, take_handoff

        # Off keeps the host seed and does not read the handoff fields.
        use_preload, record = False, None
        if enabled():
            seed, use_preload, record = take_handoff(self, seed, position)
        if use_preload:
            write_ms = float(self._handoff_write_ms)
            self._prewritten = None
            # The masks for these rows are already on the device. The trace commits them.
            self.queued = []
            return self._execute_draft(
                overlap, None, None, None, getattr(self, "_bounded_writes", None), preloaded_write_ms=write_ms
            )
        if getattr(self, "_prewritten", None) is not None:
            self._drop_preload()
        cq = 1 if overlap is not None else None
        tensor_ms = 0.0
        if record is not None and getattr(self, "handoff_tensor", None) is not None:
            tensor_started = time.perf_counter()
            self._write_handoff_tensor(record, cq)
            tensor_ms = (time.perf_counter() - tensor_started) * 1000
        started, marks, written, bounded = self._write_inputs(
            seed, position, embedding_table, frequencies, noise, cq, consume=True
        )
        return self._execute_draft(overlap, started, marks, written, bounded, tensor_ms=tensor_ms)
