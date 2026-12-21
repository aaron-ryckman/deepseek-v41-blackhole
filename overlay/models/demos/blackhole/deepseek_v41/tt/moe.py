# SPDX-License-Identifier: Apache-2.0
"""DeepSeek V4.1 routing front end.

The router keeps scores and correction bias in FP32: rounding these to BF16
changes near-tied expert ranks. Host logging is explicit and must happen outside
trace capture.
"""

from __future__ import annotations

import torch

import ttnn


def _decode_routed_weight(weight, scale):
    """Reuse the reference's bit-exact CPU native FP4 decoder when available."""
    from models.demos.blackhole.deepseek_v41.reference import fast_kernels
    from models.demos.blackhole.deepseek_v41.reference.loader import dequantize_weight

    if (
        weight.dtype in (torch.uint8, torch.int8, torch.float4_e2m1fn_x2)
        and scale.dtype == torch.float8_e8m0fnu
        and weight.is_contiguous()
        and scale.is_contiguous()
        and fast_kernels._native_decoder() is not None
    ):
        return fast_kernels._dequantize_fp4(weight, scale), "native_fp4"
    if weight.dtype == torch.uint8:
        weight = weight.view(torch.int8)
    return dequantize_weight(weight, scale), "torch"


class DS41Router:
    """Replicated [1,1,rows,5120] input to (weights, global expert ids).

    Outputs are ROW_MAJOR [rows,1,1,6], as expected by dispatch metadata.
    Construct separate instances for different row counts before capture.
    """

    def __init__(self, mesh, gate_weight: torch.Tensor, gate_bias: torch.Tensor, *, rows: int = 1):
        if tuple(gate_weight.shape) != (384, 5120):
            raise ValueError("gate_weight must have shape [384,5120]")
        if tuple(gate_bias.shape) != (384,):
            raise ValueError("gate_bias must have shape [384]")
        if rows < 1:
            raise ValueError("rows must be positive")
        self.rows = rows
        self.mesh = mesh
        self.compute_config = ttnn.init_device_compute_kernel_config(
            mesh.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        padded_weight = torch.nn.functional.pad(gate_weight.float().T.contiguous(), (0, 128))
        padded_bias = torch.nn.functional.pad(gate_bias.float(), (0, 128), value=-1e9)
        self.weight = ttnn.from_torch(
            padded_weight,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.bias = ttnn.from_torch(
            padded_bias.reshape(1, 1, 1, 512),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self._picks = None
        self._weights = None

    def enable_zero_stall(self, base_bias):
        """Allocate true-route recording before capture; selected bias stays mutable."""
        if getattr(self, "_zero_stall", False):
            raise RuntimeError("zero-stall routing is already enabled")
        if self.rows != 1:
            raise ValueError("zero-stall routing requires one row")
        base = torch.as_tensor(base_bias).detach().cpu().float()
        if base.shape != (384,) or not torch.isfinite(base).all():
            raise ValueError("base bias must be finite [384]")
        self._true_bias = ttnn.from_torch(
            torch.nn.functional.pad(base, (0, 128), value=-torch.inf).reshape(1, 1, 1, 512),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        self._true_picks = ttnn.from_torch(
            torch.zeros((self.rows, 1, 1, 6), dtype=torch.int32),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
        )
        self._zero_stall = True

    def forward(self, x_tensor, trace_safe: bool = True):
        """Run only device operations; ``trace_safe`` never permits host reads."""
        if tuple(x_tensor.shape) != (1, 1, self.rows, 5120):
            raise ValueError(f"input must have shape [1,1,{self.rows},5120]")
        logits = ttnn.matmul(x_tensor, self.weight, dtype=ttnn.float32, compute_kernel_config=self.compute_config)
        scores = ttnn.sqrt(ttnn.softplus(logits, beta=1.0, threshold=20.0))
        _, indices = ttnn.topk(ttnn.add(scores, self.bias), 6, dim=-1)
        if getattr(self, "_zero_stall", False):
            _, true_indices = ttnn.topk(ttnn.add(scores, self._true_bias), 6, dim=-1)
            true_picks = ttnn.reshape(
                ttnn.to_layout(ttnn.typecast(true_indices, ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT),
                (self.rows, 1, 1, 6),
            )
            ttnn.copy(true_picks, self._true_picks)
        selected = ttnn.gather(scores, dim=-1, index=indices)
        weights = ttnn.multiply(ttnn.div(selected, ttnn.sum(selected, dim=-1, keepdim=True)), 1.5)
        self._tiled_weights, self._tiled_indices = weights, indices
        self._weights = ttnn.reshape(
            ttnn.to_layout(ttnn.typecast(weights, ttnn.bfloat16), ttnn.ROW_MAJOR_LAYOUT), (self.rows, 1, 1, 6)
        )
        self._picks = ttnn.reshape(
            ttnn.to_layout(ttnn.typecast(indices, ttnn.uint16), ttnn.ROW_MAJOR_LAYOUT), (self.rows, 1, 1, 6)
        )
        return self._weights, self._picks

    def route_readback(self):
        """Read current picks explicitly, after forward/replay has finished."""
        if self._picks is None:
            raise RuntimeError("route_readback requires a completed forward")
        return ttnn.to_torch(ttnn.get_device_tensors(self._picks)[0]).reshape(self.rows, 6).long()

    @staticmethod
    def golden(x: torch.Tensor, gate_weight: torch.Tensor, gate_bias: torch.Tensor):
        scores = torch.nn.functional.softplus(x.float().reshape(-1, 5120) @ gate_weight.float().T).sqrt()
        picks = torch.topk(scores + gate_bias.float(), 6, dim=-1, sorted=True).indices
        selected = scores.gather(-1, picks)
        return selected / (selected.sum(-1, keepdim=True) + 1e-20) * 1.5, picks


class DS41MoE:
    """Composed oracle-resident bring-up backend, computing every resident expert.

    This correctness backend does not use the streaming moe_compute kernel and is
    intentionally explicit about its extra work. Residency is immutable; paging
    needs a different backend. One expert's weights are nonzero only on its owner
    die; the shared expert is nonzero only on layer_id % 4. The final collective
    sums those partial results into a replicated hidden state.
    """

    def __init__(self, mesh, layer_id, residency, *, checkpoint=None, rows=1):
        import os

        from models.demos.blackhole.deepseek_v41.reference.loader import MappedCheckpoint, dequantize_weight

        if not 0 <= layer_id < 40 or len(residency) != 4 or mesh.get_num_devices() != 4:
            raise ValueError("expected backbone layer and four owner residency lists")
        if not 1 <= rows <= 32:
            raise ValueError("rows must be in 1..32")
        for die, ids in enumerate(residency):
            if len(set(ids)) != len(ids) or any(not 0 <= e < 384 or e // 96 != die for e in ids):
                raise ValueError("residency ids must be unique and belong to their owner die")
        checkpoint = checkpoint or os.environ.get("MODEL_WEIGHTS_DIR")
        if not checkpoint:
            raise ValueError("checkpoint or MODEL_WEIGHTS_DIR is required")
        self.mesh, self.layer_id, self.rows = mesh, layer_id, rows
        self.residency = tuple(tuple(ids) for ids in residency)
        mapped = MappedCheckpoint(checkpoint)
        prefix = f"layers.{layer_id}.ffn"
        self.router = DS41Router(
            mesh, mapped.tensor(prefix + ".gate.weight"), mapped.tensor(prefix + ".gate.bias"), rows=rows
        )
        self.compute_config = self.router.compute_config
        self.experts = []
        self.native_decoded_projections = 0

        def upload_slot(names, dtype):
            matrices = []
            for projection in ("w1", "w3", "w2"):
                k, n = (2304, 5120) if projection == "w2" else (5120, 2304)
                shards = torch.zeros((4, 1, k, n), dtype=torch.bfloat16)
                for owner, name in enumerate(names):
                    if name is None:
                        continue
                    key = f"{prefix}.{name}.{projection}"
                    weight = mapped.tensor(key + ".weight")
                    if key + ".scale" in mapped.names:
                        scale = mapped.tensor(key + ".scale")
                        if weight.dtype in (torch.uint8, torch.int8, torch.float4_e2m1fn_x2):
                            weight, backend = _decode_routed_weight(weight, scale)
                            self.native_decoded_projections += int(backend == "native_fp4")
                        else:
                            weight = dequantize_weight(weight, scale)
                    shards[owner, 0] = weight.T.contiguous().bfloat16()
                matrices.append(
                    ttnn.from_torch(
                        shards,
                        dtype=dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=mesh,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG,
                        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                    )
                )
            return tuple(matrices)

        # One mesh slot holds a different local expert on every owner. Allocating
        # one mesh tensor per global expert would waste three zero copies and
        # exceed the DRAM budget when many layers are resident.
        for ids in self._slot_ids(self.residency):
            local_ids = ttnn.from_torch(
                torch.tensor(ids, dtype=torch.float32).reshape(4, 1, 1, 1),
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                device=mesh,
                mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
            )
            names = [f"experts.{eid}" if eid >= 0 else None for eid in ids]
            self.experts.append((local_ids, upload_slot(names, ttnn.bfloat4_b)))
        self.shared = upload_slot(
            ["shared_experts" if die == layer_id % 4 else None for die in range(4)], ttnn.bfloat8_b
        )
        membership = torch.zeros(1, 1, rows, 512)
        membership[..., [eid for local in self.residency for eid in local]] = 1.0
        self._resident_membership = ttnn.from_torch(
            membership,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        from loguru import logger

        logger.info(
            "DS41MoE layer={} local_slots={} persistent_parameter_page_bytes_by_die={} native_fp4_projections={}",
            layer_id,
            len(self.experts),
            self.allocation_bytes_by_die(),
            self.native_decoded_projections,
        )

    @staticmethod
    def _slot_ids(residency):
        return tuple(
            tuple(local[slot] if slot < len(local) else -1 for local in residency)
            for slot in range(max(map(len, residency), default=0))
        )

    def allocation_bytes_by_die(self):
        """Actual aligned parameter page bytes, excluding bank reservation padding and scratch."""
        tensors = [self.router.weight, self.router.bias, self._resident_membership, *self.shared]
        for ids, matrices in self.experts:
            tensors.extend((ids, *matrices))
        sizes = [0] * 4
        for tensor in tensors:
            for die, local in enumerate(ttnn.get_device_tensors(tensor)):
                sizes[die] += local.buffer_num_pages() * local.buffer_aligned_page_size()
        return sizes

    def _expert(self, x, matrices, coefficient=None):
        w1, w3, w2 = matrices
        gate = ttnn.matmul(x, w1, dtype=ttnn.float32, compute_kernel_config=self.compute_config)
        up = ttnn.matmul(x, w3, dtype=ttnn.float32, compute_kernel_config=self.compute_config)
        gate = ttnn.minimum(gate, 10.0)
        up = ttnn.clamp(up, min=-10.0, max=10.0)
        intermediate = ttnn.multiply(ttnn.silu(gate), up)
        if coefficient is not None:
            intermediate = ttnn.multiply(intermediate, coefficient)
        return ttnn.matmul(
            ttnn.typecast(intermediate, ttnn.bfloat16),
            w2,
            dtype=ttnn.float32,
            compute_kernel_config=self.compute_config,
        )

    def _local_partial(self, x_tensor):
        weights = self.router._tiled_weights
        indices = ttnn.typecast(self.router._tiled_indices, ttnn.float32)
        total = self._expert(x_tensor, self.shared)
        for local_ids, matrices in self.experts:
            mask = ttnn.typecast(ttnn.eq(indices, local_ids), ttnn.float32)
            coefficient = ttnn.sum(ttnn.multiply(weights, mask), dim=-1, keepdim=True)
            total = ttnn.add(total, self._expert(x_tensor, matrices, coefficient))
        covered = ttnn.gather(self._resident_membership, dim=-1, index=self.router._tiled_indices)
        self._covered_pick_count = ttnn.sum(covered, dim=-1, keepdim=True)
        return ttnn.where(ttnn.eq(self._covered_pick_count, 6.0), total, float("nan"))

    def _combine(self, total):
        # Same replicated-output all_reduce mechanism as the attention port.
        return ttnn.all_reduce(
            ttnn.typecast(total, ttnn.bfloat16),
            cluster_axis=1,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            topology=ttnn.Topology.Linear,
        )

    def forward(self, x_tensor, trace_safe=True):
        """Eager first light uses trace_safe=False and raises before expert work.

        Capture/replay uses trace_safe=True; the caller must validate_routes after
        replay before accepting outputs. Missing routes poison their rows as NaN.
        """
        self.router.forward(x_tensor, trace_safe=trace_safe)
        if not trace_safe:
            self.route_readback()
        return self._combine(self._local_partial(x_tensor))

    def set_slot(self, die, slot, expert_id, pages):
        raise NotImplementedError("composed oracle residency is immutable; dynamic slots require the streaming backend")

    @staticmethod
    def assert_resident_picks(picks, residency):
        resident = {expert for ids in residency for expert in ids}
        missing = sorted(set(picks.flatten().tolist()) - resident)
        if missing:
            raise RuntimeError(f"oracle residency miss: expert ids {missing}")

    def route_readback(self):
        picks = self.router.route_readback()
        self.assert_resident_picks(picks, self.residency)
        return picks

    def validate_routes(self):
        """Required host-side validation after trace replay; raises on any miss."""
        return self.route_readback()
