# SPDX-License-Identifier: Apache-2.0
"""Opt-in FP32 router: projection followed by a fused score/select tail."""

from __future__ import annotations

import torch


def router_tail_reference(logits, bias, *, top_k=6):
    """Selection ties use the lower global expert id; weights exclude selection bias."""
    if not 6 <= top_k <= 16:
        raise ValueError("top_k must be in 6..16")
    scores = torch.nn.functional.softplus(logits.float()[..., :384]).sqrt()
    picks = torch.argsort(scores + bias.float()[..., :384], descending=True, stable=True)[..., :top_k]
    selected = scores.gather(-1, picks[..., :6])
    return selected / selected.sum(-1, keepdim=True) * 1.5, picks


def _predictor_top_k(enabled, count):
    if enabled and not 6 <= count <= 16:
        raise ValueError("prefetch_k must be in 6..16")
    return count if enabled else 6


class DS41FusedRouter:
    """Same public contract as DS41Router, restricted to one padded tile (1..32 rows)."""

    picks_output = None
    _wide_program = None

    def __init__(self, mesh, gate_weight, gate_bias, *, rows=1, predictor_mode=False, prefetch_k=12):
        import ttnn
        from .moe import DS41Router

        if not 1 <= rows <= 32:
            raise ValueError("fused router rows must be in 1..32")
        self._top_k = _predictor_top_k(predictor_mode, prefetch_k)
        base = DS41Router(mesh, gate_weight, gate_bias, rows=rows)
        self.__dict__.update(base.__dict__)
        self.compute_config = base.compute_config
        self._ttnn = ttnn
        from .fused.router_tail import router_tail_prepare

        router_tail_prepare(mesh)

    @classmethod
    def from_router(cls, router, *, predictor_mode=False, prefetch_k=12):
        """Reuse an already uploaded composed router without allocating parameters."""
        if not 1 <= router.rows <= 32:
            raise ValueError("fused router rows must be in 1..32")
        import ttnn

        result = cls.__new__(cls)
        result.__dict__.update(router.__dict__)
        result._ttnn = ttnn
        result._top_k = _predictor_top_k(predictor_mode, prefetch_k)
        for name in ("_tiled_indices", "_tiled_weights"):
            result.__dict__.pop(name, None)
        from .fused.router_tail import router_tail_prepare

        router_tail_prepare(router.mesh)
        return result

    def enable_zero_stall(self, base_bias):
        from .moe import DS41Router

        DS41Router.enable_zero_stall(self, base_bias)

    def materialize_tiled_outputs(self):
        """Explicit compatibility path for the single-trace poison guard (extra programs)."""
        if self._picks is None:
            raise RuntimeError("tiled outputs require a completed forward")
        ttnn = self._ttnn
        self._tiled_indices = ttnn.to_layout(
            ttnn.reshape(ttnn.typecast(self._picks, ttnn.uint32), (1, 1, self.rows, 6)), ttnn.TILE_LAYOUT
        )
        self._tiled_weights = ttnn.to_layout(
            ttnn.reshape(ttnn.typecast(self._weights, ttnn.float32), (1, 1, self.rows, 6)), ttnn.TILE_LAYOUT
        )
        return self._tiled_weights, self._tiled_indices

    def forward(self, x_tensor, trace_safe=True):
        from .fused.router_tail import fused_router_tail
        from .format_fusion import publication_kwargs, remember_primary

        if tuple(x_tensor.shape) != (1, 1, self.rows, 5120):
            raise ValueError(f"input must have shape [1,1,{self.rows},5120]")
        if self.rows <= 32 and hasattr(self._ttnn, "linear"):
            from .moe_shared import interleaved_program

            if self._wide_program is None:
                # A 40-tile block groups more DRAM reads per core than the 8-tile default.
                import os

                block = int(os.environ.get("DS41_ROUTER_BLOCK") or os.environ.get("QWEN38_DS41_ROUTER_BLOCK") or 8)
                self._wide_program = interleaved_program(x_tensor.device(), 5120, 512, block=block)
            logits = self._ttnn.linear(
                x_tensor,
                self.weight,
                dtype=self._ttnn.float32,
                compute_kernel_config=self.compute_config,
                program_config=self._wide_program,
            )
        else:
            logits = self._ttnn.matmul(
                x_tensor, self.weight, dtype=self._ttnn.float32, compute_kernel_config=self.compute_config
            )
        for name in ("_tiled_indices", "_tiled_weights"):
            self.__dict__.pop(name, None)
        if getattr(self, "true_routing", False):
            # The serving backend handles picks missing from the full bank.
            outputs = fused_router_tail(
                logits, self._true_bias, top_k=6, picks_output=self.picks_output, weights_output=self.weights_output,
                **publication_kwargs(self)
            )
            if getattr(self, "resident_shadow", False):
                # Not served: what this layer's published bias allows, so the host can check it against the map.
                fused_router_tail(logits, self.bias, top_k=6, picks_output=self._true_picks)
            remember_primary(self, outputs)
            self._weights, self._picks = outputs[:2]
            self._topk = self._picks
            return self._weights, self._picks
        outputs = fused_router_tail(logits, self.bias, top_k=self._top_k, picks_output=self.picks_output,
            **publication_kwargs(self))
        if getattr(self, "_zero_stall", False):
            fused_router_tail(logits, self._true_bias, top_k=6, picks_output=self._true_picks)
        remember_primary(self, outputs)
        self._weights, self._picks = outputs[:2]
        self._topk = outputs[2] if self._top_k > 6 else self._picks
        return self._weights, self._picks

    def route_readback(self):
        if self._picks is None:
            raise RuntimeError("route_readback requires a completed forward")
        return self._ttnn.to_torch(self._ttnn.get_device_tensors(self._picks)[0]).reshape(self.rows, 6).long()

    def topk_readback(self):
        """Separate advisory readback; never changes the required six routes."""
        if self._picks is None:
            raise RuntimeError("topk_readback requires a completed forward")
        return self._ttnn.to_torch(self._ttnn.get_device_tensors(self._topk)[0]).reshape(self.rows, self._top_k).long()
