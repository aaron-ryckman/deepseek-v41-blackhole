"""Compressed KV, index keys and selection on the cards, inside the token's traces.

The host path in ``compressed_cache.py`` stays the record of the sequence during
prefill. ``push`` hands it to the cards at capture and ``pull`` takes it back
before the next prefill. Between them a token needs no host read: each source
layer appends its latent and key, scores the keys and writes the selection that
its layers read.

What differs from the host path: FP4 activation rounding of KV rows, keys and
queries is not applied, and selected rows stay in score order, which attention
does not depend on. The host's candidate block pruning acts only past 16,384
rows and only narrows the rows top-512 may pick, so above that length the cards
take top-512 over every row.
"""

import torch

from .attention import _rotation_operand
from .mesh_lock import write_device_regions
from .compressed_cache import compressed_frequencies
from .fused.compressed_rows import append_rows, select_rows
from .fused.rope_tail import rope_tail
from .moe_shared import interleaved_program

MAX_CAPACITY = 1 << 20


def _replicated(weights, mesh, name, dtype):
    """Transposed dense weight on every card; the attention path shards index weights."""
    import ttnn

    value = weights.dense(name).T.contiguous()
    while value.ndim < 4:
        value = value.unsqueeze(0)
    cache = None
    if weights.cache_dir:
        directory = weights.cache_dir / weights.identity
        directory.mkdir(parents=True, exist_ok=True)
        cache = str(directory / f"{name}.replicated.transpose1.{dtype}.bin")
    return ttnn.as_tensor(
        value,
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        cache_file_name=cache,
    )


RING_SLOT = 2


def row_slots(position, window=128):
    """Rows written at this token: [ratio two, ratio one, raw ring]; -1 writes nothing."""
    return [position // 2 if position % 2 else -1, position, position % window]


def source_rows(capacity, ratio):
    """Rows a source of this ratio needs for ``capacity`` tokens, tile aligned, covering top-k."""
    return max(512, ((capacity // ratio + 31) // 32) * 32)


def valid_rows(length, capacity):
    """Additive score mask for the rows a query at this length may select."""
    return torch.where(torch.arange(capacity) < length, 0.0, -torch.inf).reshape(1, 1, 1, capacity)


def valid_tiles(first, count, length):
    """BF16 tile bytes of the score mask for ``count`` tiles from tile ``first``: 0 selectable, -inf not."""
    import numpy as np

    tiles = np.zeros((count, 1024), dtype=np.uint16)
    rows = np.arange(first * 32, (first + count) * 32).reshape(count, 32)
    values = np.where(rows < length, 0, 0xFF80).astype(np.uint16)
    tiles[:, :16], tiles[:, 256:272] = values[:, :16], values[:, 16:]
    return tiles.reshape(-1).view(np.uint8)


class DeviceCompressedState:
    def __init__(self, weights, mesh, args, *, capacity):
        import ttnn

        if capacity < args.index_topk or capacity % 32 or capacity > MAX_CAPACITY:
            raise ValueError("Device compressed capacity must be tile aligned and cover top-k")
        self.mesh, self.args, self.capacity = mesh, args, capacity
        self.kernel = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        self.kv_program = interleaved_program(mesh, args.dim, args.head_dim)
        self.factor_program = interleaved_program(mesh, args.dim, args.index_n_heads)
        self.sources, self.index = {}, {}
        for layer in args.kv_source_layers:
            ratio = args.compress_ratios[layer]
            compressor = f"layers.{layer}.attn.compressor."
            indexer = f"layers.{layer}.attn.indexer."
            source = dict(
                ratio=ratio,
                slot_index=0 if ratio == 2 else 1,
                wkv=_replicated(weights, mesh, compressor + "wkv.weight", ttnn.bfloat16),
                norm=weights.device(compressor + "norm.weight", mesh, dtype=ttnn.bfloat16),
                wk=_replicated(weights, mesh, indexer + "wk.weight", ttnn.bfloat16),
                knorm=weights.device(indexer + "k_norm.weight", mesh, dtype=ttnn.bfloat16),
                kv=self._zeros((1, 1, source_rows(capacity, ratio), args.head_dim), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT),
                keys=self._zeros(
                    (1, 1, source_rows(capacity, ratio), args.index_head_dim), ttnn.bfloat16, ttnn.TILE_LAYOUT
                ),
            )
            if ratio == 2:
                source.update(
                    wgate=_replicated(weights, mesh, compressor + "wgate.weight", ttnn.bfloat16),
                    prev_kv=self._zeros((1, 1, 1, args.head_dim), ttnn.float32, ttnn.TILE_LAYOUT),
                    prev_gate=self._zeros((1, 1, 1, args.head_dim), ttnn.float32, ttnn.TILE_LAYOUT),
                )
            elif ratio != 1:
                raise ValueError("Device compression supports ratios one and two")
            self.sources[layer] = source
        for layer in args.index_source_layers:
            indexer = f"layers.{layer}.attn.indexer."
            self.index[layer] = dict(
                owner=max(source for source in args.kv_source_layers if source <= layer),
                wq=_replicated(weights, mesh, indexer + "wq_b.weight", ttnn.bfloat8_b),
                weights_proj=_replicated(weights, mesh, indexer + "weights_proj.weight", ttnn.bfloat16),
            )
        self.slot = self._host_to_device(self._slot_host(0), None)
        rotation = (1, 1, args.rope_head_dim, args.rope_head_dim)
        self.pair_rotation = self._zeros(rotation, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.inverse_rotation = self._zeros(rotation, ttnn.bfloat16, ttnn.TILE_LAYOUT)
        self.valid = {
            ratio: self._zeros((1, 1, 1, source_rows(capacity, ratio)), ttnn.bfloat16, ttnn.TILE_LAYOUT)
            for ratio in sorted({args.compress_ratios[layer] for layer in args.kv_source_layers})
        }
        # The same lengths as one int32 word a ratio, for the fused index score (64 bytes: one aligned NoC read).
        self.length_words = {
            ratio: ttnn.from_torch(
                torch.zeros(1, 1, 1, 16, dtype=torch.int32),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                device=mesh,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
            )
            for ratio in self.valid
        }
        self.frequencies = None
        self.position = None
        self.lengths = {}
        self.valid_lengths = {}

    def write_length_word(self, ratio, length, cq_id=0):
        import numpy as np
        import ttnn

        payload = np.zeros(16, dtype=np.int32)
        payload[0] = length
        payload = payload.view(np.uint8)
        write_device_regions(ttnn,
            [self.length_words[ratio]] * 4, [payload] * 4, [ttnn.MeshCoordinate(0, card) for card in range(4)], [0] * 4, cq_id
        )

    def rows_for(self, ratio):
        return source_rows(self.capacity, ratio)

    def write_valid(self, ratio, length, cq_id=0):
        """Advance one selectable-row mask. Only the tiles that change go across PCIe."""
        import ttnn

        mask, known = self.valid[ratio], self.valid_lengths.get(ratio)
        if known != length:
            self.write_length_word(ratio, length, cq_id)
        if known is None or length < known:
            self._upload(valid_rows(length, self.rows_for(ratio)).bfloat16(), mask, ttnn.TILE_LAYOUT, cq_id=cq_id)
        elif length > known:
            first = known // 32
            count = (length - 1) // 32 - first + 1
            payload = valid_tiles(first, count, length)
            write_device_regions(ttnn,
                [mask] * 4,
                [payload] * 4,
                [ttnn.MeshCoordinate(0, card) for card in range(4)],
                [first * 2048] * 4,
                cq_id,
            )
        self.valid_lengths[ratio] = length

    def _zeros(self, shape, dtype, layout):
        import ttnn

        return ttnn.from_torch(
            torch.zeros(shape, dtype=torch.float32 if dtype == ttnn.float32 else torch.bfloat16),
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def _slot_host(self, position):
        import ttnn

        values = torch.tensor([[[row_slots(position, self.args.window_size) + [0]]]], dtype=torch.int32)
        return ttnn.from_torch(
            values,
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def _host_to_device(self, host, destination):
        import ttnn

        if destination is None:
            return ttnn.to_device(host, self.mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.copy_host_to_device_tensor(host, destination)
        return destination

    def _upload(self, value, destination, layout, cq_id=0):
        import ttnn

        host = ttnn.from_torch(
            value,
            dtype=destination.dtype,
            layout=layout,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, destination, cq_id=cq_id)

    def _frequency(self, position):
        if self.frequencies is None or position >= self.frequencies.shape[0]:
            self.frequencies = compressed_frequencies(self.args, max(8192, 1 << (position + 1).bit_length()))
        return self.frequencies[position]

    def begin_token(self, position):
        """Upload this token's slots, the pooled rows' rotation and the selectable lengths."""
        import ttnn

        if position >= self.capacity:
            raise ValueError("Device compressed capacity exceeded")
        self._host_to_device(self._slot_host(position), self.slot)
        if position % 2:
            # Only a completed pair reads this rotation.
            self._upload(
                _rotation_operand(self.args, self._frequency(position - 1)).bfloat16(),
                self.pair_rotation,
                ttnn.TILE_LAYOUT,
            )
        self._upload(
            _rotation_operand(self.args, self._frequency(position)).transpose(-1, -2).bfloat16(),
            self.inverse_rotation,
            ttnn.TILE_LAYOUT,
        )
        for ratio, mask in self.valid.items():
            length = (position + 1) // ratio
            if self.lengths.get(ratio) != length:
                self._upload(valid_rows(length, self.rows_for(ratio)).bfloat16(), mask, ttnn.TILE_LAYOUT)
                self.write_length_word(ratio, length)
                self.lengths[ratio] = length
        self.position = position

    def compressor_program(self, wide):
        """Choose the measured target block while draft captures retain the baseline."""
        import os

        from .fused.kernel_variants import kernel_variants_enabled

        if not kernel_variants_enabled() or os.environ.get("QWEN38_DS41_COMPRESSOR_BLOCK40") != "1":
            return self.kv_program
        import ttnn

        shape = tuple(wide.shape)
        if (
            self.args.dim != 5120
            or self.args.head_dim != 512
            or shape not in ((1, 1, 5, 5120), (1, 1, 9, 5120))
            or wide.dtype != ttnn.float32
            or wide.layout != ttnn.TILE_LAYOUT
            or wide.memory_config() != ttnn.DRAM_MEMORY_CONFIG
        ):
            return self.kv_program
        grid = self.mesh.compute_with_storage_grid_size()
        if (grid.x, grid.y) != (11, 10):
            return self.kv_program
        program = getattr(self, "_kv_program40", None)
        if program is None:
            program = interleaved_program(self.mesh, self.args.dim, self.args.head_dim, block=40)
            self._kv_program40 = program
        return program

    def append(self, layer, x, rotation):
        """Run the compressor on this token and store a completed row and its index key."""
        import ttnn

        source = self.sources[layer]
        eps = self.args.norm_eps
        wide = ttnn.typecast(x, ttnn.float32)
        program = self.compressor_program(wide)
        kv = ttnn.linear(
            wide,
            source["wkv"],
            dtype=ttnn.float32,
            compute_kernel_config=self.kernel,
            program_config=program,
        )
        if source["ratio"] == 2:
            gate = ttnn.linear(
                wide,
                source["wgate"],
                dtype=ttnn.float32,
                compute_kernel_config=self.kernel,
                program_config=program,
            )
            # Softmax over two tokens, feature by feature. Even tokens produce a
            # partial pool that the slot tensor discards.
            share = ttnn.sigmoid(ttnn.subtract(gate, source["prev_gate"]))
            pooled = ttnn.add(ttnn.multiply(kv, share), ttnn.multiply(source["prev_kv"], ttnn.rsub(share, 1.0)))
            ttnn.copy(kv, source["prev_kv"])
            ttnn.copy(gate, source["prev_gate"])
        else:
            pooled = kv
        latent = ttnn.rms_norm(
            ttnn.typecast(pooled, ttnn.bfloat16),
            weight=source["norm"],
            epsilon=eps,
            compute_kernel_config=self.kernel,
        )
        key = ttnn.rms_norm(
            ttnn.linear(latent, source["wk"], dtype=ttnn.bfloat16, compute_kernel_config=self.kernel),
            weight=source["knorm"],
            epsilon=eps,
            compute_kernel_config=self.kernel,
        )
        turn = self.pair_rotation if source["ratio"] == 2 else rotation
        append_rows(
            rope_tail(latent, turn),
            rope_tail(key, turn),
            source["kv"],
            source["keys"],
            self.slot,
            slot_index=source["slot_index"],
        )

    def select(self, layer, x, qr, rotation, rows, mask):
        """Score this query against the owner's keys and fill the layer group's selection."""
        import ttnn

        args = self.args
        index = self.index[layer]
        owner = self.sources[index["owner"]]
        q = ttnn.linear(qr, index["wq"], dtype=ttnn.bfloat16, compute_kernel_config=self.kernel)
        q = rope_tail(ttnn.reshape(q, (1, 1, args.index_n_heads, args.index_head_dim)), rotation)
        factors = ttnn.multiply(
            ttnn.linear(
                x,
                index["weights_proj"],
                dtype=ttnn.bfloat16,
                compute_kernel_config=self.kernel,
                program_config=self.factor_program,
            ),
            args.index_head_dim**-0.5 * args.index_n_heads**-0.5,
        )
        dots = ttnn.matmul(q, ttnn.transpose(owner["keys"], -1, -2), compute_kernel_config=self.kernel)
        scores = ttnn.sum(ttnn.multiply(ttnn.relu(dots), ttnn.transpose(factors, -1, -2)), dim=-2, keepdim=True)
        masked = ttnn.add(scores, self.valid[owner["ratio"]])
        ranked = ttnn.to_layout(ttnn.typecast(masked, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        ids = ttnn.experimental.topk_large_indices(ranked, k=args.index_topk)
        select_rows(ids, owner["kv"], rows, mask)

    def step(self, layer, x, qr, rotation, rows, mask):
        if layer in self.sources:
            self.append(layer, x, rotation)
        self.select(layer, x, qr, rotation, rows, mask)

    def push(self, state, position):
        """Copy the host's rows and partial groups to the cards before decode captures."""
        import ttnn

        for layer, source in self.sources.items():
            ratio, length = source["ratio"], position // source["ratio"]
            capacity = self.rows_for(ratio)
            rows = torch.zeros(1, 1, capacity, self.args.head_dim, dtype=torch.bfloat16)
            keys = torch.zeros(1, 1, capacity, self.args.index_head_dim, dtype=torch.bfloat16)
            if length:
                rows[0, 0, :length] = state.kv[layer].view()[0].bfloat16()
                keys[0, 0, :length] = state.indexers[layer].key_store.view()[0].bfloat16()
            self._upload(rows, source["kv"], ttnn.ROW_MAJOR_LAYOUT)
            self._upload(keys, source["keys"], ttnn.TILE_LAYOUT)
            if ratio == 2 and position:
                compressor = state.compressors[layer]
                slot = (position - 1) % ratio
                self._upload(
                    compressor.kv_state[:, slot].float().reshape(1, 1, 1, -1).contiguous(),
                    source["prev_kv"],
                    ttnn.TILE_LAYOUT,
                )
                self._upload(
                    compressor.score_state[:, slot].float().reshape(1, 1, 1, -1).contiguous(),
                    source["prev_gate"],
                    ttnn.TILE_LAYOUT,
                )

    def pull(self, state, position):
        """Take the sequence back from the cards so host prefill can continue it."""
        import ttnn

        def read(tensor):
            return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])

        ttnn.synchronize_device(self.mesh, cq_id=0)
        state._ensure_frequencies(max(position, 1))
        for layer, source in self.sources.items():
            ratio, length = source["ratio"], position // source["ratio"]
            cache, indexer = state.kv[layer], state.indexers[layer]
            cache.reset()
            indexer.key_store.reset()
            indexer.keys = None
            if length:
                cache.append(read(source["kv"])[:, :, :length].reshape(1, length, -1))
                indexer.keys = indexer.key_store.append(read(source["keys"])[:, :, :length].reshape(1, length, -1))
            compressor = state.compressors[layer]
            compressor.next_position = position
            if ratio == 2 and position:
                slot = (position - 1) % ratio
                compressor.kv_state[:, slot] = read(source["prev_kv"]).reshape(1, -1)
                compressor.score_state[:, slot] = read(source["prev_gate"]).reshape(1, -1)
        for layer in range(self.args.n_layers):
            if self.args.compress_ratios[layer]:
                state.next_positions[layer] = position
        last = position - 1
        state.source_positions = {layer: last for layer in self.sources}
        state.index_positions = {layer: last for layer in self.index}
