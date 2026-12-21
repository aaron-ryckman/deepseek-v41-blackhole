"""Checkpoint configuration and the canonical four-rank device layout."""

from dataclasses import dataclass, field, fields
import json
import os
from pathlib import Path


@dataclass(frozen=True)
class Config:
    dim: int = 5120
    n_heads: int = 64
    o_groups: int = 8
    n_layers: int = 40
    q_lora_rank: int = 1280
    head_dim: int = 512
    rope_head_dim: int = 64
    o_lora_rank: int = 1024
    window_size: int = 128
    # Physical raw-KV ring rows; zero keeps the ring exactly window_size rows.
    # Speculative rows need spare slots so a rejected row never destroys an old one.
    attention_ring: int = 0
    norm_eps: float = 1e-20
    hc_mult: int = 4
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6
    tp: int = 4
    compress_ratios: tuple = field(default_factory=lambda: (0, 0) + (2,) * 18 + (1,) * 20)

    def __post_init__(self):
        if self.tp != 4 or self.n_heads % self.tp or self.o_groups % self.tp:
            raise ValueError("Attention requires four ranks with divisible heads and groups")
        if len(self.compress_ratios) < self.n_layers:
            raise ValueError("Missing layer compression ratios")

    @property
    def ring_size(self):
        return self.attention_ring or self.window_size

    @property
    def local_heads(self):
        return self.n_heads // self.tp

    @property
    def local_groups(self):
        return self.o_groups // self.tp

    @classmethod
    def from_dict(cls, values):
        allowed = {f.name for f in fields(cls)}
        values = {k: v for k, v in values.items() if k in allowed}
        if "compress_ratios" in values:
            values["compress_ratios"] = tuple(values["compress_ratios"])
        return cls(**values)

    @classmethod
    def load(cls, checkpoint):
        return cls.from_dict(json.loads((Path(checkpoint) / "inference/config.json").read_text()))


def open_mesh(trace_region_size=0, *, num_command_queues=1):
    """The caller needs exclusive access to all four cards until the mesh closes."""
    import ttnn
    import yaml
    from models.demos.blackhole.qwen38_flash_next.tools.physical_route import (
        derive_canonical_line_route,
        parse_chips_with_mmio,
    )

    if num_command_queues not in (1, 2):
        raise ValueError("Mesh requires one or two command queues")
    descriptor = yaml.safe_load(Path(ttnn.cluster.serialize_cluster_descriptor()).read_text())
    mapping = parse_chips_with_mmio(descriptor, expected_device_nodes={0, 1, 2, 3})
    route = derive_canonical_line_route(descriptor, mapping)
    ttnn.set_fabric_config(
        ttnn.FabricConfig.FABRIC_1D, ttnn.FabricReliabilityMode.STRICT_INIT, None, ttnn.FabricTensixConfig.DISABLED
    )
    # QWEN38_DS41_KERNEL_RING_KB grows the kernel config ring from its 69 KB, out of allocatable L1, so that a trace can
    # keep its binaries on the cores instead of sending them again.
    ring = int(os.environ.get("QWEN38_DS41_KERNEL_RING_KB", "0"))
    sizes = {"worker_l1_size": 1461248 - ring * 1024} if ring else {}
    mesh = ttnn.open_mesh_device(
        mesh_shape=ttnn.MeshShape(1, 4),
        physical_device_ids=list(route),
        l1_small_size=24576,
        trace_region_size=trace_region_size,
        num_command_queues=num_command_queues,
        **sizes,
    )
    mesh.enable_program_cache()
    return mesh
