"""Live compressed attention with an explicit CPU boundary on device outputs.

Default execution computes compression and index selections from the actual
current device stream. An optional dump argument retains the older oracle A/B
path. Device projections, raw ring, sink attention and output reduction remain
on device in either mode.
"""

import torch

from .attention import WindowAttention, quantize_activation, numerator_probability
from .compressed_cache import CompressedState


def selected_compressed_rows(dump, row=0, *, capacity=512, head_dim=512):
    """Extract one query's selected compressed rows from an attention snapshot.

    Prefill's raw source has its actual sequence length while decode uses a full
    ring. The snapshot's window tensor determines the compressed index offset.
    Returned tensors have fixed shapes; unreachable selections stay masked.
    """
    source = dump["attention_kv"]
    indices = dump["attention_topk_ids"][0, row].long()
    window_width = dump["kv_window"].shape[-2]
    indices = indices[indices >= window_width]
    if indices.numel() > capacity:
        raise ValueError("Compressed selection exceeds fixed attention capacity")
    if source.shape[-1] != head_dim or torch.any(indices >= source.shape[-2]):
        raise ValueError("Attention snapshot has inconsistent selected cache rows")
    rows = torch.zeros(1, 1, capacity, head_dim, dtype=torch.bfloat16)
    mask = torch.full((1, 1, 1, capacity), -torch.inf, dtype=torch.bfloat16)
    count = indices.numel()
    rows[0, 0, :count] = source[0, indices].bfloat16()
    mask[..., :count] = 0
    return rows, mask


def share_selections(attentions, state):
    """Bind each index source's consumers to one device selection before capture.

    Every layer behind an index source selects the same rows from the same KV
    cache, so one buffer per source replaces one per layer. The source layer
    writes it; followers read it after their own forward begins, in layer order.
    """
    import ttnn

    leaders = {}
    for attention in attentions:
        if not hasattr(attention, "compressed"):
            continue
        leader = leaders.setdefault(state.index_source(attention.layer), attention)
        if leader is not attention:
            ttnn.deallocate(attention.compressed)
            ttnn.deallocate(attention.compressed_mask)
            attention.compressed, attention.compressed_mask = leader.compressed, leader.compressed_mask
            attention.selection_follower = True
    return len(leaders)


class CompressedAttention(WindowAttention):
    """One-row TP4 attention with live host-computed compression/index state."""

    selection_follower = False

    def __init__(
        self,
        weights,
        mesh,
        layer,
        config,
        *,
        activation_quantization=False,
        state=None,
        attention_weight_dtype="bf8",
        fp32_attention_norm=False,
        probability_bf16=False,
    ):
        super().__init__(
            weights,
            mesh,
            layer,
            config,
            activation_quantization=activation_quantization,
            allow_compressed=True,
            attention_weight_dtype=attention_weight_dtype,
            fp32_attention_norm=fp32_attention_norm,
            probability_bf16=probability_bf16,
        )
        if config.compress_ratios[layer] == 0:
            raise ValueError("CompressedAttention requires a compressed layer")
        self.compressed = self.upload(torch.zeros(1, 1, 512, config.head_dim))
        self.compressed_mask = self.upload(torch.full((1, 1, config.local_heads, 512), -torch.inf))
        self.state = state if state is not None else CompressedState(weights)
        self.prepared = False
        self.position = None
        self.last_live_position = None
        self.oracle_mode = False
        self.frozen = False
        self.frozen_position = None

    def prepare(self, position, frequencies, dump=None, row=0):
        """Prepare position; only an explicit dump opts into legacy oracle fill."""
        if self.frozen and (position != self.frozen_position or dump is not None):
            raise RuntimeError("Fixed-selection trace cannot change position or use an oracle")
        super().prepare(position, frequencies)
        self.position = position
        self.oracle_mode = dump is not None
        if self.oracle_mode:
            rows, mask = selected_compressed_rows(dump, row, head_dim=self.config.head_dim)
            self._copy_selection(rows, mask)
        self.prepared = True

    def _copy_selection(self, rows, mask):
        import ttnn

        mask = mask.expand(1, 1, self.config.local_heads, 512).contiguous()
        self.copy_host(rows, self.compressed)
        self.copy_host(mask, self.compressed_mask)

    def reset_sequence(self):
        """Clear this layer's device state; reset the shared state once per model."""
        import ttnn

        self.copy_host(torch.zeros(1, 1, self.config.ring_size, self.config.head_dim), self.cache)
        self._copy_selection(torch.zeros(1, 1, 512, self.config.head_dim), torch.full((1, 1, 1, 512), -torch.inf))
        self.prepared = False
        self.position = self.last_live_position = None
        self.frozen = False
        self.frozen_position = None
        self.oracle_mode = False

    def freeze_for_trace(self):
        """Reuse a completed LIVE selection for one fixed-position trace only."""
        if self.oracle_mode or self.position is None or self.last_live_position != self.position:
            raise RuntimeError("Trace freeze requires a completed live selection at the current position")
        self.frozen = True
        self.frozen_position = self.position

    def unfreeze_for_trace(self):
        self.frozen = False
        self.frozen_position = None

    def prepare_live_state(self, x, qr):
        """Explicit eager CPU boundary from current device outputs, never dumps."""
        import ttnn

        if self.oracle_mode:
            return
        if self.frozen:
            if self.position != self.frozen_position:
                raise RuntimeError("Frozen compressed selection belongs to another position")
            return
        host_x = host_qr = None
        if self.state.needs_inputs(self.layer):
            host_x = ttnn.to_torch(ttnn.get_device_tensors(x)[0]).reshape(1, 1, self.config.dim)
            host_qr = ttnn.to_torch(ttnn.get_device_tensors(qr)[0]).reshape(1, 1, self.config.q_lora_rank)
        selection = self.state.update(self.layer, self.position, host_x, host_qr, follower=self.selection_follower)
        if selection is not None:
            self._copy_selection(*selection)
        self.last_live_position = self.position

    def seed_window(self, dump):
        """Explicit oracle window initialization for isolated decode validation."""
        import ttnn

        rows = dump["kv_window"]
        if rows.shape[-2] != self.config.window_size:
            raise ValueError("Decode seed requires a complete raw-window ring snapshot")
        ttnn.copy(self.upload(rows.unsqueeze(1)), self.cache)

    def _rope(self, x, inverse=False):
        if self.ring_slot is None:
            return super()._rope(x, inverse=inverse)
        from .fused.rope_tail import rope_tail

        return rope_tail(x, self.inverse_rotation if inverse else self.rotation)

    def project_input(self, x):
        import ttnn

        if not self.prepared:
            raise RuntimeError("Compressed attention must prepare a position before forward")
        c = self.config
        dense = self.dense_kernel
        qa, kv = self._qa_kv(x, kernel=dense)
        qr = self._norm(qa, self.qnorm)
        q = self._rope(ttnn.reshape(self._linear(qr, self.wqb, program=self.wqb_program, kernel=dense), (1, 1, c.local_heads, c.head_dim)))
        kv = self._rope(self._norm(kv, self.kvnorm))
        if self.activation_quantization:
            kv = quantize_activation(kv)
        return qr, q, kv

    def finish_attention(self, q, kv):
        """Device-only half, suitable for a fixed-selection decode trace."""
        import ttnn

        c = self.config
        self.write_ring(kv)
        combined = ttnn.concat((self.cache, self.compressed), dim=-2)
        mask = ttnn.concat((self.valid_mask, self.compressed_mask), dim=-1)
        scores = ttnn.multiply(
            ttnn.matmul(q, ttnn.transpose(combined, -1, -2), dtype=ttnn.float32, compute_kernel_config=self.kernel),
            c.head_dim**-0.5,
        )
        scores = ttnn.add(scores, mask)
        maximum = ttnn.maximum(ttnn.max(scores, dim=-1, keepdim=True), self.sink)
        probabilities = ttnn.exp(ttnn.subtract(scores, maximum))
        denominator = ttnn.add(
            ttnn.sum(probabilities, dim=-1, keepdim=True), ttnn.exp(ttnn.subtract(self.sink, maximum))
        )
        probability_for_pv = numerator_probability(probabilities, bf16=self.probability_bf16)
        numerator = ttnn.matmul(probability_for_pv, combined, dtype=ttnn.float32, compute_kernel_config=self.kernel)
        return self._project_output(self._rope(ttnn.typecast(ttnn.divide(numerator, denominator), ttnn.bfloat16), inverse=True))

    def __call__(self, x):
        qr, q, kv = self.project_input(x)
        self.prepare_live_state(x, qr)
        return self.finish_attention(q, kv)
