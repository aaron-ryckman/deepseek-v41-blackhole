# SPDX-License-Identifier: Apache-2.0
"""Static BFP4 expert banks for the three DSpark blocks.

Each stage has 128 experts, with expert ``e`` on owner ``e % 4``.
``prepare_pages`` needs no device; the banks are read by ``dspark_trace``.
"""

from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .mesh_lock import write_device_regions


def prepare_pages(checkpoint, cache_root, *, stages=range(3)):
    """Prepare executable BFP4 pages without a device; use a checkpoint-specific cache.

    Reuse the serving model's expert layout and standalone tile encoder. Each
    expert is staged independently, so preparation never materializes all
    dequantized draft weights at once.
    """
    from ..reference.loader import MappedCheckpoint, dequantize_weight
    from .expert_store import host_packer, pack_tensor, prepare_expert

    root = Path(cache_root)
    root.mkdir(parents=True, exist_ok=True)
    mapped = MappedCheckpoint(checkpoint)
    packer, _ = host_packer(root)
    shapes = {}
    started = perf_counter()
    for stage in stages:
        directory = root / f"mtp-{stage}"
        directory.mkdir(parents=True, exist_ok=True)
        geometry = directory / "shapes.json"
        if geometry.exists():
            shapes[stage] = json.loads(geometry.read_text())
        for expert in range(128):
            paths = {name: directory / f"expert-{expert}-{name}.bin" for name in ("w0_w1", "w2")}
            if stage in shapes and all(path.exists() for path in paths.values()):
                continue
            projections = []
            for name in ("w1", "w2", "w3"):
                prefix = f"mtp.{stage}.ffn.experts.{expert}.{name}"
                projections.append(
                    dequantize_weight(mapped.tensor(prefix + ".weight"), mapped.tensor(prefix + ".scale"))
                )
            prepared = prepare_expert(*projections, ring_size=8)
            shapes[stage] = {name: list(value.shape) for name, value in prepared.items()}
            for name, value in prepared.items():
                temporary = paths[name].with_suffix(".tmp")
                temporary.write_bytes(pack_tensor(value, packer))
                temporary.replace(paths[name])
            geometry.write_text(json.dumps(shapes[stage]))
            if expert % 8 == 7 or expert == 0:
                print(f"DSpark pages stage={stage} expert={expert} seconds={perf_counter() - started:.1f}", flush=True)
    return shapes


class DSparkExperts:
    """Three static BFP4 expert banks sharing an existing four-device mesh."""

    def __init__(self, mesh, checkpoint, *, cache_root, prepare=True, routed_compute_options=None):
        import os

        import ttnn
        from ttnn.experimental.moe_compute_utils import effective_matmul_ring_size
        from .expert_store import expert_byte_ranges

        if mesh.get_num_devices() != 4 or effective_matmul_ring_size(mesh) != 8:
            raise ValueError("DSpark expert layout requires four devices and eight DRAM banks")
        self.mesh, self.root = mesh, Path(cache_root)
        # moe_compute defaults to LoFi. FP32 dest is already on, so fidelity is the remaining accumulation knob.
        fidelity = os.environ.get("QWEN38_DS41_DRAFT_FIDELITY", "").strip()
        intermediate = os.environ.get("QWEN38_DS41_DRAFT_INTERMEDIATE", "").strip()
        options = {"fp32_dest_acc_en": True}
        if fidelity:
            if fidelity not in ("LoFi", "HiFi2", "HiFi3", "HiFi4"):
                raise ValueError("QWEN38_DS41_DRAFT_FIDELITY must be LoFi, HiFi2, HiFi3 or HiFi4")
            options["math_fidelity"] = getattr(ttnn.MathFidelity, fidelity)
        if intermediate:
            dtype = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32}.get(intermediate)
            if dtype is None:
                raise ValueError("QWEN38_DS41_DRAFT_INTERMEDIATE must be bf16 or fp32")
            options["intermediate_dtype"] = dtype
        print(f"DRAFT_FIDELITY {fidelity or 'LoFi'} intermediate {intermediate or 'bf16'}", flush=True)
        self.options = {**options, **(routed_compute_options or {})}
        self.banks = []
        shapes = (
            prepare_pages(checkpoint, self.root)
            if prepare
            else {stage: json.loads((self.root / f"mtp-{stage}/shapes.json").read_text()) for stage in range(3)}
        )
        configs = ttnn.experimental.get_weight_mem_configs(
            mesh, num_layers=1, experts_per_device=32, hidden_size=5120, intermediate_size=2304, has_bias=False
        )
        table = torch.empty(4, 128, dtype=torch.int32)
        for expert in range(128):
            table[:, expert] = ((expert // 4) << 8) | (expert % 4)
        self.table = self._upload(table, ttnn.uint16, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.L1_MEMORY_CONFIG)
        for stage in range(3):
            buffers = {}
            for name, one_expert_shape in shapes[stage].items():
                shape = list(one_expert_shape)
                shape[2] = 32
                buffers[name] = ttnn.empty(
                    tuple(shape),
                    dtype=ttnn.bfloat4_b,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    memory_config=getattr(configs, name),
                )
            self.banks.append(buffers)
            for expert in range(128):
                owner, slot = expert % 4, expert // 4
                payloads, tensors, coords, offsets = [], [], [], []
                for name, one_expert_shape in shapes[stage].items():
                    shape = list(one_expert_shape)
                    shape[2] = 32
                    raw = np.fromfile(self.root / f"mtp-{stage}/expert-{expert}-{name}.bin", dtype=np.uint8)
                    ranges = expert_byte_ranges(shape, slot)
                    expected = sum(size for _, size in ranges)
                    if raw.nbytes != expected:
                        raise ValueError("DSpark packed expert page size differs from bank geometry")
                    cursor = 0
                    for offset, size in ranges:
                        tensors.append(buffers[name])
                        payloads.append(raw[cursor : cursor + size])
                        coords.append(ttnn.MeshCoordinate(0, owner))
                        offsets.append(offset)
                        cursor += size
                write_device_regions(ttnn, tensors, payloads, coords, offsets, 0)
                # Sources live through the blocking fence before the next expert.
                ttnn.synchronize_device(mesh)

    def _upload(self, value, dtype, layout, **kwargs):
        import ttnn

        return ttnn.from_torch(
            value,
            dtype=dtype,
            layout=layout,
            device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
            **kwargs,
        )
