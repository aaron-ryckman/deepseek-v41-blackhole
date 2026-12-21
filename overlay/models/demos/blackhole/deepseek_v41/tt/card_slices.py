# SPDX-License-Identifier: Apache-2.0
"""A small version of every expert on the cards, so a missing expert never stops at the host.

Each owner holds a bank with one slot per expert. An expert's slice is its own weights, keeping its
strongest hidden channels: the same SwiGLU shape as the full expert, with a narrower hidden size. The bank
runs through a second ``moe_compute`` on the same true picks, with a table that lists exactly the experts
the full bank does not hold, so each pick is served by one bank or the other and the op's rows are filled
by whichever ran it. The second call leaves the first call's rows alone.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .mesh_lock import write_device_regions

HIDDEN = 5120
OWNERS = 4
PER_OWNER = 96
BANKS = 8
FILES = ("w0_w1", "w2")
# For comparison only: leave every expert the full bank lacks out of the sum.
DROP = os.environ.get("DS41_SLICE_DROP") == "1"


def slice_ring_options(compute_options, *, zero_fill):
    """Return the slice-bank ``moe_compute`` kwargs after startup admission.

    ``QWEN38_DS41_SLICE_RINGS=1`` asks for ``prefill_rings=2`` only when this call
    does not zero-fill. The kernel prohibits combining that option with
    ``direct_slot``, ``tilize_cores`` or ``helper_cores``. In these cases the
    call retains the original options.
    """
    if os.environ.get("QWEN38_DS41_SLICE_RINGS") != "1" or zero_fill:
        return compute_options
    blocked = (
        compute_options.get("direct_slot")
        or compute_options.get("tilize_cores")
        or compute_options.get("helper_cores")
    )
    from .fidelity import note_slice_rings_apply, note_slice_rings_refuse

    if blocked:
        note_slice_rings_refuse()
        return compute_options
    updated = dict(compute_options)
    updated["prefill_rings"] = 2
    note_slice_rings_apply()
    return updated


def slice_only():
    """Serve every pick from the slice bank and skip the full call."""
    return os.environ.get("QWEN38_DS41_SLICE_ONLY") == "1" or os.environ.get("DS41_SLICE_ONLY") == "1"


def slice_table(residency):
    """[4, 384] packed slot words: every expert the full bank does not hold, at slot ``expert % 96`` of its owner.

    With slice-only, every expert is listed, including the ones the full bank holds.
    """
    import torch

    if slice_only():
        words = [((expert % PER_OWNER) << 8) | (expert // PER_OWNER) for expert in range(384)]
    else:
        resident = {expert for owner in residency for expert in owner if expert is not None}
        words = [
            65535 if expert in resident else ((expert % PER_OWNER) << 8) | (expert // PER_OWNER)
            for expert in range(384)
        ]
    return torch.tensor(words, dtype=torch.int32).repeat(OWNERS, 1)


def slice_tile_ranges(shape, *, tile_bytes=576):
    """The whole bank's byte runs, one contiguous run per DRAM bank."""
    banks, layers, slots, blocks, rows, cols = shape
    run = slots * blocks * (rows // 32) * (cols // 32) * tile_bytes
    return tuple((bank * run, run) for bank in range(banks))


def pack_slice(stand_ins, layer, expert, packer, *, rounding="bf4-dither"):
    """One expert's slice as bank-major tile bytes, with their tensor shapes."""
    import torch

    from .expert_store import pack_tensor, prepare_expert, projection_formats

    w1, w2, w3 = (
        torch.from_numpy(np.array(matrix, dtype=np.float32)) for matrix in stand_ins.load_slice(layer, expert)
    )
    tensors = prepare_expert(w1, w2, w3, weight_rounding=rounding)
    tiles = projection_formats(rounding)
    return {
        name: (pack_tensor(tensor, packer, tile_bytes=tiles[name]), tuple(tensor.shape))
        for name, tensor in tensors.items()
    }


class SliceStore:
    """Read side of the table ``tools/make_card_slices.py`` writes: one file per layer, owner and projection."""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.rank = self.manifest["rank"]
        self.shapes = {name: tuple(self.manifest["shapes"][name]) for name in FILES}
        self.tile_bytes = self.manifest.get("tile_bytes", dict.fromkeys(FILES, 576))

    def path(self, layer, owner, name):
        return self.root / f"layer-{layer:02d}" / f"die-{owner}-{name}.bin"

    def pages(self, layer, owner, name):
        return np.memmap(self.path(layer, owner, name), mode="r", dtype=np.uint8)


class SliceBank:
    """One layer's slices on the cards: persistent weights plus a table, driven by the true picks."""

    def __init__(self, mesh, layer, store, *, rows=1):
        import ttnn

        from .moe_streaming import slot_mapping
        from .weight_storage import raw_weight_geometry

        self.mesh, self.layer, self.store, self.rows = mesh, layer, store, rows
        self.rank = store.rank
        configs = ttnn.experimental.get_weight_mem_configs(
            mesh,
            num_layers=1,
            experts_per_device=PER_OWNER,
            hidden_size=HIDDEN,
            intermediate_size=self.rank,
            has_bias=False,
        )
        self.buffers = {}
        for name in FILES:
            config, shape, raw = getattr(configs, name), store.shapes[name], store.tile_bytes[name] == 320
            if raw:
                shape, shard = raw_weight_geometry(shape, 320)
                config = ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.DRAM,
                    ttnn.ShardSpec(config.shard_spec.grid, shard, ttnn.ShardOrientation.ROW_MAJOR),
                )
            self.buffers[name] = ttnn.empty(
                tuple(shape),
                dtype=ttnn.uint8 if raw else ttnn.bfloat4_b,
                layout=ttnn.ROW_MAJOR_LAYOUT if raw else ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=config,
            )
        self.table = ttnn.from_torch(
            slot_mapping([[None] * PER_OWNER for _ in range(OWNERS)]),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )

    def load(self, *, cq_id=0):
        """Write the whole bank, one run per owner and DRAM bank."""
        import ttnn

        tensors, payloads, coords, offsets = [], [], [], []
        for name, buffer in self.buffers.items():
            for owner in range(OWNERS):
                pages = self.store.pages(self.layer, owner, name)
                for offset, size in slice_tile_ranges(self.store.shapes[name], tile_bytes=self.store.tile_bytes[name]):
                    tensors.append(buffer)
                    payloads.append(np.asarray(pages[offset : offset + size]))
                    coords.append(ttnn.MeshCoordinate(0, owner))
                    offsets.append(offset)
        write_device_regions(ttnn, tensors, payloads, coords, offsets, cq_id)
        ttnn.synchronize_device(self.mesh, cq_id=cq_id)

    def host_table(self, residency):
        import ttnn

        return ttnn.from_torch(slice_table(residency), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)

    def publish(self, residency, *, cq_id=0, queue_scoped=False):
        """Queue the table beside the full bank's; the caller's fence covers both, so the host copy stays held."""
        import ttnn

        self._host = self.host_table(residency)
        ttnn.copy_host_to_device_tensor(self._host, self.table, **({"cq_id": cq_id} if cq_id or queue_scoped else {}))

    def run(self, sparse, indices, scores, output, *, compute_options, zero_fill=False):
        """Fill the output rows of the picks this bank serves, leaving every other row as it is.

        ``zero_fill`` writes the rows this bank does not own, for a pass that skipped the full call.
        """
        if DROP:
            return
        import ttnn
        from ttnn.operations.ccl import MoEActivationFunction

        if (
            os.environ.get("QWEN38_DS41_MOE_DIRECT_SLOT") == "1"
            or os.environ.get("QWEN38_DS41_MOE_SLICE_TILIZE_CORES") == "2"
        ):
            from .moe_startup import moe_startup_options

            compute_options = dict(
                compute_options,
                **moe_startup_options(
                    capacity=PER_OWNER,
                    rows=int(sparse.shape[-2]),
                    hidden_size=sparse.shape[-1],
                    intermediate_size=self.rank,
                    ring_size=BANKS,
                    local_output=True,
                    bf4_w01=(self.store.tile_bytes["w0_w1"] == 576 and self.buffers["w0_w1"].dtype == ttnn.bfloat4_b),
                    bf4_w2=(self.store.tile_bytes["w2"] == 576 and self.buffers["w2"].dtype == ttnn.bfloat4_b),
                    bf2_w2=self.store.tile_bytes["w2"] == 320,
                    bf16_activations=sparse.dtype == ttnn.bfloat16,
                    bf16_intermediates=(compute_options.get("intermediate_dtype") or ttnn.bfloat16) == ttnn.bfloat16,
                    fp32_dest_acc_en=compute_options.get("fp32_dest_acc_en", False),
                    num_shared_experts=compute_options.get("num_shared_experts_per_device") or 0,
                    prefill_rings=compute_options.get("prefill_rings", 0),
                    compute_only=compute_options.get("compute_only", False),
                    helper_cores=compute_options.get("helper_cores", False),
                ),
            )
        from .card_slices import slice_ring_options

        compute_options = slice_ring_options(compute_options, zero_fill=zero_fill)
        outputs = ttnn.experimental.moe_compute(
            sparse,
            indices,
            scores,
            self.table,
            self.buffers["w0_w1"],
            self.buffers["w2"],
            layer_id=0,
            output_height_shard_dim=1,
            intermediate_size=self.rank,
            has_bias=False,
            cluster_axis=0,
            topology=None,
            num_links=None,
            mux_core_range_set=None,
            optional_output_tensor=output,
            activation_type=MoEActivationFunction.SILU_CLAMPED,
            local_combine=False,
            packed_slot_mapping=True,
            zero_fill_non_owned_rows=zero_fill,
            **(
                {name + "_bfp2": self.store.tile_bytes[name] == 320 for name in FILES}
                if 320 in self.store.tile_bytes.values()
                else {}
            ),
            **compute_options,
        )
        for index in (0, 1, 2, 4):
            ttnn.deallocate(outputs[index])
