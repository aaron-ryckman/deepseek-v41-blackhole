"""Compression and sparse-index primitives.

Host classes are explicit bring-up exceptions, never trace-safe implementations.
Device primitives accept persistent tensors and perform no host reads. The caller
owns cache updates, query/key RoPE, collectives, and selection masks.
"""

import torch
import torch.nn.functional as F


def rms_norm(x, weight, eps=1e-20):
    normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return (normalized * weight.float()).to(x.dtype)


def select_candidate_blocks(logits, compress_lens, topk_blocks=2048, block_size=8):
    """Select block maxima and force the newest partially filled block into the set."""
    if block_size < 1 or topk_blocks < 1:
        raise ValueError("Block size and candidate count must be positive")
    width = logits.shape[-1]
    if width == 0:
        return torch.zeros_like(logits, dtype=torch.bool)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(-1)
    lens = torch.as_tensor(compress_lens, device=logits.device)
    newest = (lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(scores.shape[-1], device=logits.device) == newest, torch.inf)
    top = scores.topk(min(topk_blocks, scores.shape[-1]), dim=-1)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top.indices, top.values > -torch.inf)
    return keep.repeat_interleave(block_size, -1)[..., :width]


def select_indices(scores, compress_lens, *, topk=512, offset=128, candidates=None):
    """Return ascending positions and -1 for unreachable positions, as upstream does."""
    if candidates is not None:
        scores = scores.masked_fill(~candidates, -torch.inf)
    count = min(topk, scores.shape[-1])
    if count == 0:
        return torch.empty((*scores.shape[:-1], 0), dtype=torch.int32, device=scores.device)
    ids = scores.topk(count, sorted=False, dim=-1).indices.sort(dim=-1).values
    return torch.where(ids < compress_lens, ids + offset, -1).int()


def score_index(q, keys, weights):
    """q [B,S,H,D], keys [B,T,D], weights [B,S,H] already scaled."""
    return (torch.einsum("bshd,btd->bsht", q.float(), keys.float()).relu() * weights.float().unsqueeze(-1)).sum(-2)


class HostCompressor:
    """Exact pooling state machine for component validation; host execution exception."""

    def __init__(self, wkv, norm, ratio, wgate=None, eps=1e-20):
        if ratio not in (1, 2) or (ratio > 1 and wgate is None):
            raise ValueError("Ratio 2 requires a featurewise gate projection")
        self.wkv, self.norm, self.ratio, self.wgate, self.eps = wkv, norm, ratio, wgate, eps
        # Converting these matrices once costs less than one token's conversions.
        self.wkv_float = wkv.float()
        self.wgate_float = None if wgate is None else wgate.float()
        self.kv_state = self.score_state = None
        self.next_position = 0

    @classmethod
    def from_weights(cls, weights, layer, ratio, eps=1e-20):
        prefix = f"layers.{layer}.attn.compressor."
        return cls(
            weights.dense(prefix + "wkv.weight"),
            weights.dense(prefix + "norm.weight"),
            ratio,
            weights.dense(prefix + "wgate.weight") if ratio > 1 else None,
            eps,
        )

    def __call__(self, x, start_pos):
        if start_pos != self.next_position or x.ndim != 3:
            raise ValueError("Compressor requires contiguous [batch,sequence,hidden] input")
        if start_pos and x.shape[1] != 1:
            raise ValueError("Only initial prefill may contain multiple tokens")
        bsz, length, _ = x.shape
        if self.ratio == 1:
            kv = F.linear(x.to(self.wkv.dtype), self.wkv).to(x.dtype)
            self.next_position += length
            return rms_norm(kv, self.norm.to(x.dtype), self.eps)
        kv, scores = F.linear(x.float(), self.wkv_float), F.linear(x.float(), self.wgate_float)
        if self.kv_state is None:
            self.kv_state = torch.zeros(bsz, self.ratio, kv.shape[-1], dtype=torch.float32, device=kv.device)
            self.score_state = torch.full_like(self.kv_state, -torch.inf)
        pooled = []
        for i in range(length):
            slot = (start_pos + i) % self.ratio
            self.kv_state[:, slot] = kv[:, i]
            self.score_state[:, slot] = scores[:, i]
            if slot == self.ratio - 1:
                pooled.append((self.kv_state * self.score_state.softmax(1)).sum(1))
        self.next_position += length
        if not pooled:
            return None
        return rms_norm(torch.stack(pooled, 1).to(x.dtype), self.norm.to(x.dtype), self.eps)


class DeviceCompressor:
    """Stateless device projections/pooling; caller retains partial-group tensors.

    Ratio-two projection returns (kv,gate). Stack exactly two projected rows along
    dimension -2 and call pool when complete. No partially filled group is pooled.
    This separates fixed-shape phase traces from the host's position counter.
    """

    def __init__(self, wkv, norm, ratio, wgate=None, eps=1e-20):
        if ratio not in (1, 2) or (ratio == 2 and wgate is None):
            raise ValueError("Ratio 2 requires gate weights")
        self.wkv, self.norm, self.ratio, self.wgate, self.eps = wkv, norm, ratio, wgate, eps

    def project(self, x):
        import ttnn

        kernel = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        dtype = ttnn.float32 if self.ratio > 1 else ttnn.bfloat16
        source = ttnn.typecast(x, dtype)
        kv = ttnn.matmul(source, self.wkv, dtype=dtype, compute_kernel_config=kernel)
        if self.ratio == 1:
            return ttnn.rms_norm(kv, weight=self.norm, epsilon=self.eps)
        return kv, ttnn.matmul(source, self.wgate, dtype=dtype, compute_kernel_config=kernel)

    def pool(self, kv, gate):
        import ttnn

        if self.ratio != 2 or kv.shape[-2] != 2 or gate.shape != kv.shape:
            raise ValueError("Pool requires exactly one complete two-row group")
        # Softmax independently for every feature, over the two source tokens.
        transposed = ttnn.transpose(gate, -1, -2)
        probabilities = ttnn.transpose(ttnn.softmax(transposed, dim=-1), -1, -2)
        pooled = ttnn.sum(ttnn.multiply(kv, probabilities), dim=-2, keepdim=True)
        return ttnn.rms_norm(ttnn.typecast(pooled, ttnn.bfloat16), weight=self.norm, epsilon=self.eps)


class DeviceIndexerCore:
    """Composed decode score/selection, with caller-provided additive masks.

    q [1,1,H,D], keys [1,1,T,D], scaled weights [1,1,H,1].
    all_reduce is mandatory for head-sharded TP and supplied by the mesh owner.
    A fixed-width score mask contains zero for valid slots, -inf elsewhere.
    Position sorting stays on-device and preserves a compact sentinel suffix.
    FP4 activation quantization is not provided.
    """

    def __init__(self, all_reduce=None, topk=512):
        self.all_reduce, self.topk = all_reduce, topk

    def score(self, q, keys, weights):
        import ttnn

        kernel = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        dots = ttnn.matmul(q, ttnn.transpose(keys, -1, -2), compute_kernel_config=kernel)
        partial = ttnn.sum(ttnn.multiply(ttnn.relu(dots), weights), dim=-2, keepdim=True)
        return self.all_reduce(partial) if self.all_reduce else partial

    def candidates(self, scores, newest_block_mask, *, topk_blocks=2048, block_size=8):
        """Device block selection on a padded cache, before second-level masking.

        scores must already mask unreachable positions with -inf. The caller
        uploads newest_block_mask when advancing position, outside capture; a
        zero-length prefix uses an all-zero mask. Capacity is a multiple of 8.
        """
        import ttnn

        width = scores.shape[-1]
        if width % block_size:
            raise ValueError("Candidate cache capacity must contain complete blocks")
        blocks = width // block_size
        grouped = ttnn.reshape(scores, (1, 1, blocks, block_size))
        maxima = ttnn.reshape(ttnn.max(grouped, dim=-1, keepdim=True), (1, 1, 1, blocks))
        pinned = ttnn.where(newest_block_mask, float("inf"), maxima)
        values, ids = ttnn.topk(pinned, k=min(topk_blocks, blocks), dim=-1, largest=True, sorted=False)
        live = ttnn.gt(values, -float("inf"))
        # Scatter rejects FP32 tiled values and long tiled UINT32 indices.
        # Its row-major contract supports both without reducing score precision.
        blank = ttnn.to_layout(ttnn.zeros_like(maxima), ttnn.ROW_MAJOR_LAYOUT)
        indices = ttnn.to_layout(ids, ttnn.ROW_MAJOR_LAYOUT)
        source = ttnn.to_layout(ttnn.typecast(live, maxima.dtype), ttnn.ROW_MAJOR_LAYOUT)
        keep = ttnn.scatter(blank, -1, indices, source)
        return ttnn.repeat_interleave(ttnn.to_layout(keep, ttnn.TILE_LAYOUT), block_size, dim=-1)

    def select(self, scores, additive_mask):
        import ttnn

        if scores.shape[-1] < self.topk:
            raise ValueError("Fixed cache capacity must cover the selection width")
        masked = ttnn.add(scores, additive_mask)
        scores_rm = ttnn.to_layout(ttnn.typecast(masked, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT)
        ids = ttnn.experimental.topk_large_indices(scores_rm, k=self.topk)
        # uint32 sentinel converts to a large positive float, so ascending sort
        # moves it behind all valid positions. Return signed -1 for unreachable positions.
        ordered, _ = ttnn.sort(
            ttnn.typecast(ttnn.to_layout(ids, ttnn.TILE_LAYOUT), ttnn.float32), dim=-1, descending=False
        )
        return ttnn.typecast(ttnn.where(ttnn.lt(ordered, scores.shape[-1]), ordered, -1.0), ttnn.int32)


class HostIndexer:
    """Checkpoint-backed indexer oracle, including index FP4 activation rounding.

    This host exception is for validation. Shared keys/candidate masks are
    explicit arguments so ownership and reuse cannot silently leak across models.
    Supply the compressed-context frequency table used by attention.
    """

    def __init__(self, weights, layer, args, freqs_cis, *, activation_quantization=False):
        prefix = f"layers.{layer}.attn.indexer."
        self.wq = weights.dense(prefix + "wq_b.weight").float()
        self.activation_quantization = activation_quantization
        self.key_store = None
        self.weights_proj = weights.dense(prefix + "weights_proj.weight").float()
        self.n_heads = args.index_n_heads
        self.head_dim = args.index_head_dim
        self.rope_dim = args.rope_head_dim
        self.ratio = args.compress_ratios[layer]
        self.topk = args.index_topk
        self.eps = args.norm_eps
        self.is_candidate_source = layer == args.candidate_source_layer
        self.uses_candidates = layer > args.candidate_source_layer >= 0
        self.block_count, self.block_size = args.candidate_topk_blocks, args.candidate_block_size
        self.freqs_cis = freqs_cis
        self.keys = None
        self.wk = self.knorm = None
        if layer in args.kv_source_layers:
            self.wk = weights.dense(prefix + "wk.weight").float()
            self.knorm = weights.dense(prefix + "k_norm.weight")

    def _rotate(self, x, positions):
        tail = x[..., -self.rope_dim :]
        z = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)).contiguous())
        phase = self.freqs_cis[positions]
        phase = phase.view(1, x.shape[1], *([1] if x.ndim == 4 else []), -1)
        tail.copy_(torch.view_as_real(z * phase).flatten(-2))
        return x

    def __call__(self, x, qr, latent, start_pos, *, shared_keys=None, candidates=None, offset=128):
        from models.demos.blackhole.deepseek_v41.reference.kernel import fp4_act_quant

        bsz, length, _ = x.shape
        end_pos = start_pos + length
        if self.wk is not None and latent is not None:
            k = rms_norm(F.linear(latent.float(), self.wk).to(x.dtype), self.knorm.to(x.dtype), self.eps)
            positions = (
                torch.arange(0, length - length % self.ratio, self.ratio)
                if start_pos == 0
                else torch.tensor([end_pos - self.ratio])
            )
            fp4_act_quant(self._rotate(k, positions), 32, True)
            if self.key_store is not None:
                self.keys = self.key_store.append(k)
            elif start_pos == 0 or self.keys is None:
                self.keys = k.clone()
            else:
                self.keys = torch.cat((self.keys, k), 1)
        keys = self.keys if self.wk is not None else shared_keys
        if keys is None:
            # No complete compressed group yet: return the correctly shaped empty selection.
            if end_pos // self.ratio == 0:
                return torch.empty(bsz, length, 0, dtype=torch.int32), None
            raise ValueError("Index-key consumer requires the owning layer cache")
        if self.activation_quantization:
            from models.demos.blackhole.deepseek_v41.reference.kernel import act_quant

            qr = qr.clone()
            act_quant(qr, 32, "ue8m0", torch.float32, inplace=True)
        q = F.linear(qr.float(), self.wq).to(x.dtype).unflatten(-1, (self.n_heads, self.head_dim))
        fp4_act_quant(self._rotate(q, torch.arange(start_pos, end_pos)), 32, True)
        factors = F.linear(x.float(), self.weights_proj).to(x.dtype)
        factors = factors * (self.head_dim**-0.5 * self.n_heads**-0.5)
        # Preserve the checkpoint's activation-dtype rounding points for rank
        # fidelity: BF16 dot, weighted product, then head reduction.
        scores = (
            torch.einsum("bshd,btd->bsht", q, keys[:, : end_pos // self.ratio]).relu() * factors.unsqueeze(-1)
        ).sum(-2)
        lens = torch.arange(1, length + 1).reshape(length, 1) // self.ratio if start_pos == 0 else end_pos // self.ratio
        scores.masked_fill_(torch.arange(scores.shape[-1]) >= lens, -torch.inf)
        if self.is_candidate_source:
            candidates = select_candidate_blocks(scores, lens, self.block_count, self.block_size)
        elif self.uses_candidates and candidates is None:
            raise ValueError("Candidate-consuming indexer requires source block mask")
        ids = select_indices(
            scores, lens, topk=self.topk, offset=offset, candidates=candidates if self.uses_candidates else None
        )
        return ids, candidates


def device_sparse_attention(q, window_kv, compressed_kv, compressed_ids, sink, window_mask, scale):
    """Composed one-row attention over window plus selected compressed latents.

    Cache tensors are [1,1,T,D], q [1,1,H,D], compressed_ids [1,1,1,K]
    with zero-based compressed positions and -1 sentinels, sink [1,1,H,1].
    window_mask is additive zero/-inf [1,1,1,W] or [1,1,H,W].
    This supports sixteen local heads without sparse_sdpa head padding and
    implements one normalization over both sources plus the learned sink.
    Invalid sentinels may be interspersed; they are masked after safe gather.
    """
    import ttnn

    kernel = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
    )
    count, width = compressed_ids.shape[-1], compressed_kv.shape[-1]
    live = ttnn.logical_and(ttnn.ge(compressed_ids, 0), ttnn.lt(compressed_ids, compressed_kv.shape[-2]))
    safe = ttnn.typecast(ttnn.where(live, compressed_ids, 0), ttnn.uint32)
    repeated = ttnn.repeat(ttnn.reshape(safe, (1, 1, count, 1)), (1, 1, 1, width))
    selected = ttnn.gather(compressed_kv, dim=2, index=repeated)
    kv = ttnn.concat((window_kv, selected), dim=-2)
    compressed_mask = ttnn.typecast(ttnn.where(live, 0.0, -float("inf")), window_mask.dtype)
    # A head-sharded window mask may have H rows; expand the shared selected
    # mask using a device broadcast before concatenating the two sources.
    if window_mask.shape[-2] != 1:
        compressed_mask = ttnn.repeat(compressed_mask, (1, 1, window_mask.shape[-2], 1))
    mask = ttnn.concat((window_mask, compressed_mask), dim=-1)
    scores = ttnn.multiply(
        ttnn.matmul(q, ttnn.transpose(kv, -1, -2), dtype=ttnn.float32, compute_kernel_config=kernel), scale
    )
    scores = ttnn.add(scores, mask)
    maximum = ttnn.maximum(ttnn.max(scores, dim=-1, keepdim=True), sink)
    probability = ttnn.exp(ttnn.subtract(scores, maximum))
    denominator = ttnn.add(ttnn.sum(probability, dim=-1, keepdim=True), ttnn.exp(ttnn.subtract(sink, maximum)))
    numerator = ttnn.matmul(probability, kv, dtype=ttnn.float32, compute_kernel_config=kernel)
    return ttnn.typecast(ttnn.divide(numerator, denominator), ttnn.bfloat16)
