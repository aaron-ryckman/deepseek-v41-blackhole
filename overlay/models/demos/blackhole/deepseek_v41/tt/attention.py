"""Decode attention baseline using dense 128-row window operations and a sink."""

from contextlib import contextmanager

import torch


def dense_compute_config(mesh):
    """Compute config for one-row matmuls on BF8 weights; set DS41_DENSE_FIDELITY=HiFi2 to select lower fidelity."""
    import os
    import ttnn

    fidelity = getattr(ttnn.MathFidelity, os.environ.get("DS41_DENSE_FIDELITY", "HiFi4"))
    return ttnn.init_device_compute_kernel_config(
        mesh.arch(), math_fidelity=fidelity, math_approx_mode=False, fp32_dest_acc_en=True
    )


def joined_linears_enabled():
    """DS41_ATTN_LINEARS=1 (or QWEN38_DS41_ATTN_LINEARS=1): wq_a and wkv as one linear, wq_b and wo_b on the 1D
    multicast program. Same bits as the separate linears: each output tile reads the same weight tiles in the same
    order."""
    import os

    return (os.environ.get("DS41_ATTN_LINEARS") or os.environ.get("QWEN38_DS41_ATTN_LINEARS", "")) == "1"


def joined_weight(weights, names, mesh):
    """Replicated transposed weights side by side, [1,1,K,sum N]. Each part's tiles are the tiles it has alone."""
    import ttnn

    dtypes = {
        ttnn.bfloat16 if weights.tensor(name).dtype == torch.bfloat16 else ttnn.bfloat8_b for name in names
    }
    if len(dtypes) != 1:
        raise ValueError("Joined attention weights need one dtype")
    dtype = dtypes.pop()
    value = torch.cat([weights.dense(name).T for name in names], dim=-1).contiguous()
    cache = None
    if weights.cache_dir:
        directory = weights.cache_dir / weights.identity
        directory.mkdir(parents=True, exist_ok=True)
        cache = str(directory / f"{'+'.join(names)}.transpose1.{dtype}.bin")
    return ttnn.as_tensor(
        value.reshape(1, 1, *value.shape),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        cache_file_name=cache,
    )


def window_mask(position, window=128):
    return torch.arange(window) < min(position + 1, window)


def ring_slots(position, window, ring):
    """Physical slots holding the newest ``window`` positions up to ``position``."""
    return (position - torch.arange(min(position + 1, window))) % ring


def _rotation_operand(config, frequencies):
    matrix = torch.zeros(config.rope_head_dim, config.rope_head_dim)
    cos, sin = frequencies.real.float(), frequencies.imag.float()
    idx = torch.arange(config.rope_head_dim // 2) * 2
    matrix[idx, idx], matrix[idx + 1, idx + 1] = cos, cos
    matrix[idx, idx + 1], matrix[idx + 1, idx] = sin, -sin
    return matrix.reshape(1, 1, config.rope_head_dim, config.rope_head_dim)


def _write_operand(config, position):
    write = torch.zeros(1, 1, config.ring_size, config.head_dim)
    write[:, :, position % config.ring_size] = 1
    return write


def _valid_operand(config, position):
    valid = torch.full((config.ring_size,), -float("inf"))
    valid[ring_slots(position, config.window_size, config.ring_size)] = 0.0
    return valid.reshape(1, 1, 1, config.ring_size).expand(1, 1, config.local_heads, -1).contiguous()


class SharedAttentionPreparation:
    """Bind read-only device inputs before capture; reuse work only within a token.

    Attention writes its own KV cache, never these rotation/write/valid operands.
    Standalone and oracle preparation outside a token scope refresh all operands.
    Bound layers share one model position before forward; independently positioned
    component calls require unbound layers.
    """

    def __init__(self, attentions, policies):
        if len(attentions) != len(policies) or not attentions:
            raise ValueError("Attention frequency policy inventory differs")
        self.policies = tuple(tuple(policy) for policy in policies)
        groups = {}
        self.active = False
        self.ring_by_slot = False
        self._full_window = set()
        self._prepared, self._frequency_rows, self._rotation_rows = set(), {}, {}
        for attention, policy in zip(attentions, self.policies):
            c = attention.config
            if len(policy) != 7 or policy[0] != c.rope_head_dim:
                raise ValueError("Attention rotation geometry differs from frequency policy")
            mesh = id(attention.mesh)
            keys = (
                ("rotation", mesh, c.rope_head_dim, policy),
                ("write_mask", mesh, c.ring_size, c.head_dim),
                ("valid_mask", mesh, c.ring_size, c.local_heads),
            )
            for attribute, key in zip(("rotation", "write_mask", "valid_mask"), keys):
                if key not in groups:
                    groups[key] = getattr(attention, attribute)
                setattr(attention, attribute, groups[key])
            attention._shared_inputs, attention._shared_input_keys = self, keys
        self.group_counts = {
            name: sum(key[0] == name for key in groups) for name in ("rotation", "write_mask", "valid_mask")
        }

    def forget_window(self):
        """A new sequence refills the ring, so its valid mask must be written again."""
        self._full_window.clear()

    def reset(self):
        if self.active:
            raise RuntimeError("Cannot reset active attention preparation")
        self._prepared.clear()
        self._frequency_rows.clear()
        self._rotation_rows.clear()

    @contextmanager
    def token(self, position):
        if self.active:
            raise RuntimeError("Attention preparation token scope is already active")
        if type(position) is not int or position < 0:
            raise ValueError("Invalid attention preparation position")
        self.reset()
        self.position, self.active = position, True
        try:
            yield self
        finally:
            self.active = False
            self.reset()

    def frequency(self, layer, precompute):
        if not self.active:
            raise RuntimeError("Frequency sharing requires a current token")
        policy = self.policies[layer]
        if self.position >= policy[1]:
            raise ValueError("Attention frequency capacity exceeded")
        if policy not in self._frequency_rows:
            self._frequency_rows[policy] = precompute(*policy)[self.position]
        return self._frequency_rows[policy]

    def prepare(self, attention, position, frequencies):
        keys = attention._shared_input_keys
        if self.active and position != self.position:
            raise ValueError("Attention preparation position differs from current token")
        prepared = self._prepared if self.active else set()
        if self.active and keys[0] in self._rotation_rows:
            if not torch.equal(frequencies, self._rotation_rows[keys[0]]):
                raise ValueError("Shared attention frequency policy produced different rows")
        if self.active:
            self._rotation_rows[keys[0]] = frequencies
        for key, attribute, build in (
            (keys[0], "rotation", lambda: _rotation_operand(attention.config, frequencies)),
            (keys[1], "write_mask", lambda: _write_operand(attention.config, position)),
            (keys[2], "valid_mask", lambda: _valid_operand(attention.config, position)),
        ):
            if key in prepared or (attribute == "write_mask" and self.ring_by_slot):
                continue
            if attribute == "valid_mask" and self.ring_by_slot and position >= attention.config.window_size:
                # Every ring row is live from here on, so one upload covers the rest.
                if key in self._full_window:
                    continue
                self._full_window.add(key)
            attention.copy_host(build(), getattr(attention, attribute))
            prepared.add(key)


def rotate_tail(x, frequencies, inverse=False):
    result = x.clone()
    width = frequencies.shape[-1] * 2
    tail = torch.view_as_complex(x[..., -width:].float().reshape(*x.shape[:-1], -1, 2))
    freq = frequencies.conj() if inverse else frequencies
    result[..., -width:] = torch.view_as_real(tail * freq).flatten(-2).to(x.dtype)
    return result


def attention_host(q, kv, sink, ids, scale):
    result = torch.empty_like(q)
    for b in range(q.shape[0]):
        for s in range(q.shape[1]):
            valid = ids[b, s] >= 0
            selected = kv[b, ids[b, s, valid].long()].float()
            score = q[b, s].float() @ selected.T * scale
            maximum = torch.maximum(score.amax(-1), sink)
            prob = (score - maximum[:, None]).exp()
            result[b, s] = (prob @ selected / (prob.sum(-1) + (sink - maximum).exp())[:, None]).to(q.dtype)
    return result


def e4m3_round_host(value):
    """Arithmetic E4M3 finite rounding oracle, including subnormal ties."""
    exponent = torch.floor(torch.log2(value.abs().clamp_min(2**-6)))
    step = torch.exp2(exponent - 3)
    return (torch.round(value / step) * step).clamp(-448, 448)


def quantize_activation(x):
    """Composed device FP8 block-32 emulation; expensive precision fallback.

    Uses power-of-two scales and round-to-even E4M3. No host reads. Enabled only by request.
    """
    import ttnn

    shape = tuple(x.shape)
    value = ttnn.reshape(ttnn.typecast(x, ttnn.float32), (1, 1, -1, 32))
    maximum = ttnn.maximum(ttnn.max(ttnn.abs(value), dim=-1, keepdim=True), 1e-4)
    scale = ttnn.exp2(ttnn.ceil(ttnn.log2(ttnn.multiply(maximum, 1 / 448.0))))
    normalized = ttnn.divide(value, scale)
    exponent = ttnn.floor(ttnn.log2(ttnn.maximum(ttnn.abs(normalized), 2**-6)))
    step = ttnn.exp2(ttnn.add(exponent, -3.0))
    rounded = ttnn.multiply(ttnn.round(ttnn.divide(normalized, step)), step)
    rounded = ttnn.minimum(ttnn.maximum(rounded, -448.0), 448.0)
    return ttnn.reshape(ttnn.typecast(ttnn.multiply(rounded, scale), ttnn.bfloat16), shape)


def numerator_probability(probability, *, bf16=False):
    """Round only the PV numerator operand, preserving the FP32 denominator."""
    import ttnn

    return ttnn.typecast(probability, ttnn.bfloat16) if bf16 else probability


def attention_rms_norm(x, weight, epsilon, kernel, *, fp32=False):
    """Optional composed single-round normalization for precision diagnosis."""
    import ttnn

    if not fp32:
        return ttnn.rms_norm(x, epsilon=epsilon, weight=weight, compute_kernel_config=kernel)
    value = ttnn.typecast(x, ttnn.float32)
    variance = ttnn.mean(ttnn.multiply(value, value), dim=-1, keepdim=True)
    normalized = ttnn.multiply(value, ttnn.rsqrt(ttnn.add(variance, epsilon)))
    weighted = ttnn.multiply(normalized, ttnn.typecast(weight, ttnn.float32))
    return ttnn.typecast(weighted, ttnn.bfloat16)


class WindowAttention:
    """TP4 one-row window attention. Input preparation is outside a captured step.

    The fixed cache and parameter buffers survive capture. No device reads occur
    in forward. A selection mask updates the ring with ordinary device ops, or
    one program at a slot from a tensor while a decode plan binds ``ring_slot``.
    """

    ring_slot = None

    def __init__(
        self,
        weights,
        mesh,
        layer,
        config,
        *,
        activation_quantization=False,
        allow_compressed=False,
        attention_weight_dtype="bf8",
        fp32_attention_norm=False,
        probability_bf16=False,
        prefix=None,
    ):
        import ttnn

        if attention_weight_dtype not in ("bf8", "bf16"):
            raise ValueError("Attention weight dtype must be bf8 or bf16")
        self.fp32_attention_norm = fp32_attention_norm
        self.probability_bf16 = probability_bf16
        self.attention_weight_dtype = attention_weight_dtype
        dense_dtype = ttnn.bfloat16 if attention_weight_dtype == "bf16" else None
        self.mesh, self.config = mesh, config
        self.activation_quantization = activation_quantization
        self.layer = layer
        if config.compress_ratios[layer] != 0 and not allow_compressed:
            raise ValueError("WindowAttention cannot replace a compressed attention layer")
        prefix = prefix or f"layers.{layer}.attn."
        self.kernel = ttnn.init_device_compute_kernel_config(
            mesh.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True
        )
        self.dense_kernel = dense_compute_config(mesh)
        joined = joined_linears_enabled() and attention_weight_dtype == "bf8"
        self.wqakv = joined_weight(weights, (prefix + "wq_a.weight", prefix + "wkv.weight"), mesh) if joined else None
        self.wqa = None if joined else weights.device(prefix + "wq_a.weight", mesh, transpose=True, dtype=dense_dtype)
        self.wqb = weights.device(prefix + "wq_b.weight", mesh, transpose=True, dtype=dense_dtype)
        self.wkv = weights.device(prefix + "wkv.weight", mesh, transpose=True, dtype=dense_dtype)
        self.wob = weights.device(prefix + "wo_b.weight", mesh, transpose=True, dtype=dense_dtype)
        self.qnorm = weights.device(prefix + "q_norm.weight", mesh, dtype=ttnn.bfloat16)
        self.kvnorm = weights.device(prefix + "kv_norm.weight", mesh, dtype=ttnn.bfloat16)
        groups = config.o_groups
        group_width = config.n_heads * config.head_dim // groups
        woa = weights.dense(prefix + "wo_a.weight").reshape(groups, config.o_lora_rank, group_width)
        woa = woa.transpose(-1, -2).unsqueeze(0).contiguous()
        # One weight per local group: a multicast program cannot take a batched
        # second operand, and the batched program takes twice as long.
        self.woa_parts = [
            ttnn.from_torch(
                woa[:, part :: config.local_groups].contiguous(),
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1),
                dtype=ttnn.bfloat16,
                layout=ttnn.TILE_LAYOUT,
            )
            for part in range(config.local_groups)
        ]
        sink = weights.tensor(prefix + "attn_sink").float().reshape(1, 4, config.local_heads, 1)
        self.sink = ttnn.from_torch(
            sink,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
        )
        self.cache = self.upload(torch.zeros(1, 1, config.ring_size, config.head_dim))
        self.rotation = self.upload(
            torch.eye(config.rope_head_dim).reshape(1, 1, config.rope_head_dim, config.rope_head_dim)
        )
        self.write_mask = self.upload(torch.zeros(1, 1, config.ring_size, config.head_dim))
        self.valid_mask = self.upload(torch.zeros(1, 1, config.local_heads, config.ring_size))
        from .moe_shared import interleaved_program

        # A multicast program reads the wide weights over twice as fast as the default.
        self.wqa_program = interleaved_program(mesh, config.dim, config.q_lora_rank)
        self.wkv_program = interleaved_program(mesh, config.dim, config.head_dim)
        self.woa_program = interleaved_program(mesh, group_width, config.o_lora_rank)
        self.wqakv_program = self.wqb_program = self.wob_program = None
        if joined:
            self.wqakv_program = interleaved_program(mesh, config.dim, config.q_lora_rank + config.head_dim)
            self.wqb_program = interleaved_program(mesh, config.q_lora_rank, config.local_heads * config.head_dim)
            self.wob_program = interleaved_program(mesh, config.o_lora_rank * config.local_groups, config.dim, block=4)

    def _project_output(self, o):
        """Grouped readout, one multicast linear per local group, then wo_b across all of them."""
        import ttnn

        c = self.config
        grouped = ttnn.reshape(o, (1, c.local_groups, 1, c.n_heads * c.head_dim // c.o_groups))
        parts = [
            self._linear(grouped[:, part : part + 1, :, :], weight, program=self.woa_program)
            for part, weight in enumerate(self.woa_parts)
        ]
        local = self._linear(ttnn.concat(parts, dim=-1), self.wob, program=self.wob_program, kernel=self.dense_kernel)
        return ttnn.all_reduce(
            local, cluster_axis=1, topology=ttnn.Topology.Linear, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    def upload(self, value):
        import ttnn

        return ttnn.from_torch(
            value.bfloat16(),
            device=self.mesh,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )

    def copy_host(self, value, destination):
        """Refresh persistent storage without allocating a temporary device tensor."""
        import ttnn

        host = ttnn.from_torch(
            value.bfloat16(),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        ttnn.copy_host_to_device_tensor(host, destination)

    def write_ring(self, kv):
        import ttnn

        if self.ring_slot is not None:
            from .device_compressed import RING_SLOT
            from .fused.compressed_rows import write_ring_row

            write_ring_row(kv, self.cache, self.ring_slot, slot_index=RING_SLOT)
            return
        updated = ttnn.add(
            ttnn.multiply(self.cache, ttnn.add(ttnn.neg(self.write_mask), 1.0)), ttnn.multiply(kv, self.write_mask)
        )
        ttnn.copy(updated, self.cache)

    def prepare(self, position, frequencies):
        """Update stable input buffers before eager forward or trace replay."""
        shared = getattr(self, "_shared_inputs", None)
        if shared is not None:
            shared.prepare(self, position, frequencies)
            return
        for target, host in (
            (self.rotation, _rotation_operand(self.config, frequencies)),
            (self.write_mask, _write_operand(self.config, position)),
            (self.valid_mask, _valid_operand(self.config, position)),
        ):
            self.copy_host(host, target)

    def _linear(self, x, weight, *, quantize=True, program=None, kernel=None):
        import ttnn

        if quantize and self.activation_quantization:
            x = quantize_activation(x)
        return ttnn.linear(
            x, weight, dtype=ttnn.bfloat16, compute_kernel_config=kernel or self.kernel, program_config=program
        )

    def _qa_kv(self, x, kernel=None):
        """wq_a and wkv outputs, unnormed: one linear and two slices when the weights are joined."""
        if self.wqakv is None:
            return (
                self._linear(x, self.wqa, program=self.wqa_program, kernel=kernel),
                self._linear(x, self.wkv, program=self.wkv_program, kernel=kernel),
            )
        both = self._linear(x, self.wqakv, program=self.wqakv_program, kernel=kernel)
        rank = self.config.q_lora_rank
        return both[:, :, :, :rank], both[:, :, :, rank:]

    def _norm(self, x, weight):
        return attention_rms_norm(x, weight, self.config.norm_eps, self.kernel, fp32=self.fp32_attention_norm)

    def _rope(self, x, inverse=False):
        import ttnn

        c = self.config
        nope = x[:, :, :, : c.head_dim - c.rope_head_dim]
        tail = x[:, :, :, c.head_dim - c.rope_head_dim :]
        rotation = ttnn.transpose(self.rotation, -1, -2) if inverse else self.rotation
        return ttnn.concat((nope, self._linear(tail, rotation, quantize=False)), dim=-1)

    def __call__(self, x):
        import ttnn

        c = self.config
        dense = self.dense_kernel
        qa, kv = self._qa_kv(x, kernel=dense)
        qr = self._norm(qa, self.qnorm)
        q = self._rope(ttnn.reshape(self._linear(qr, self.wqb, program=self.wqb_program, kernel=dense), (1, 1, c.local_heads, c.head_dim)))
        kv = self._rope(self._norm(kv, self.kvnorm))
        if self.activation_quantization:
            kv = quantize_activation(kv)
        self.write_ring(kv)
        scores = ttnn.multiply(
            ttnn.matmul(q, ttnn.transpose(self.cache, -1, -2), dtype=ttnn.float32, compute_kernel_config=self.kernel),
            c.head_dim**-0.5,
        )
        scores = ttnn.add(scores, self.valid_mask)
        maximum = ttnn.maximum(ttnn.max(scores, dim=-1, keepdim=True), self.sink)
        probability = ttnn.exp(ttnn.subtract(scores, maximum))
        denominator = ttnn.add(ttnn.sum(probability, dim=-1, keepdim=True), ttnn.exp(ttnn.subtract(self.sink, maximum)))
        probability_for_pv = numerator_probability(probability, bf16=self.probability_bf16)
        numerator = ttnn.matmul(probability_for_pv, self.cache, dtype=ttnn.float32, compute_kernel_config=self.kernel)
        o = ttnn.typecast(ttnn.divide(numerator, denominator), ttnn.bfloat16)
        return self._project_output(self._rope(o, inverse=True))
