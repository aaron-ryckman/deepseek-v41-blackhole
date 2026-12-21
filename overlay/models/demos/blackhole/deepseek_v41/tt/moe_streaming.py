# SPDX-License-Identifier: Apache-2.0
"""Resident-page streaming MoE with explicit host-side route admission.

Slot replacement invalidates the old mapping before writes and publishes the new
mapping only after completion. Eager methods serialize on an instance lock;
external trace execution must never overlap a slot transaction. Call validate_routes after every replay before
accepting the output; nonresident routes are never admitted by this interface.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import numpy as np
import torch

import ttnn

from .expert_store import expert_byte_ranges, projection_formats
from .weight_storage import raw_weight_geometry
from .moe import DS41MoE, DS41Router
from .mesh_lock import write_device_regions
from .moe_paging import expert_page_segments

_W2_PAGES = {}


def bfp2_w2_page(root, layer, expert):
    """One expert's down-projection bytes from a complete BFP2 store.

    The gate and up projections stay on the bf4 store. This reads only w2.
    It lives outside expert_store so that file's hash still admits the store.
    """
    if not 0 <= expert < 384 or not 0 <= layer < 40:
        raise ValueError("invalid layer or expert")
    owner, slot = divmod(expert, 96)
    key = (str(root), layer, owner)
    cached = _W2_PAGES.get(key)
    if cached is None:
        matches = []
        for path in sorted((Path(root) / f"layer-{layer:02d}").glob(f"die-{owner}-*/manifest.json")):
            manifest = json.loads(path.read_text())
            identity = manifest.get("identity", {})
            payload = manifest.get("payloads", {}).get("w2", {})
            if identity.get("slots") != list(range(owner * 96, (owner + 1) * 96)):
                continue
            if identity.get("weight_rounding") != "bf2" or payload.get("tile_bytes") != 320:
                continue
            matches.append((path.parent, payload["shape"]))
        if len(matches) != 1:
            raise ValueError(f"expected one BFP2 w2 payload for layer {layer} owner {owner}")
        directory, shape = matches[0]
        cached = (np.memmap(directory / "w2.bin", mode="r", dtype=np.uint8), shape)
        _W2_PAGES[key] = cached
    mapped, shape = cached
    page = b"".join(
        mapped[offset : offset + size].tobytes() for offset, size in expert_byte_ranges(shape, slot, tile_bytes=320)
    )
    if len(page) != 3942400:
        raise ValueError("BFP2 w2 page is the wrong length")
    return page


class W2Bfp2Pages:
    """Pager loader: keep the base gate and up pages, replace the down projection with BFP2."""

    def __init__(self, base, root, layer):
        self.base, self.root, self.layer = base, root, layer

    def __call__(self, expert):
        pages = self.base(expert)
        pages["w2"] = bfp2_w2_page(self.root, self.layer, expert)
        self.last_load_timings_ms = dict(getattr(self.base, "last_load_timings_ms", {}))
        return pages

    def close(self):
        closer = getattr(self.base, "close", None)
        if closer is not None:
            closer()


def slot_mapping(residency):
    if len(residency) != 4:
        raise ValueError("expected four owner lists")
    table = [65535] * 384
    for owner, slots in enumerate(residency):
        if len(slots) > 96:
            raise ValueError("at most 96 slots per owner")
        for slot, expert in enumerate(slots):
            if expert is None or expert == -1:
                continue
            if not 0 <= expert < 384 or expert // 96 != owner or table[expert] != 65535:
                raise ValueError("expert must be unique and belong to its owner")
            table[expert] = (slot << 8) | owner
    return torch.tensor(table, dtype=torch.int32).repeat(4, 1)


def ds41_routed_compute_options(overrides=None):
    """DS41-only accumulation default; explicit False preserves the old baseline."""
    return {"fp32_dest_acc_en": True, **(overrides or {})}


class DS41StreamingMoE:
    """Fixed-capacity streaming experts, device weighting, and mesh all-reduce."""

    def __init__(
        self,
        mesh,
        layer_id,
        residency,
        *,
        checkpoint,
        rows=1,
        cache_root=None,
        weight_rounding="bf4",
        local_output=True,
        routed_compute_options=None,
        routed_reducer=None,
        transfer="cq",
        table_publication="ttnn",
        dma_pinned_buffers=None,
        capacity=32,
        w2_overlay=None,
    ):
        from ttnn.experimental.moe_compute_utils import auto_output_width_shard_dim, effective_matmul_ring_size

        from ..reference.loader import MappedCheckpoint, dequantize_weight
        from .expert_store import pack_owner

        if transfer not in ("cq", "dma"):
            raise ValueError("transfer must be cq or dma")
        if table_publication not in ("ttnn", "regions"):
            raise ValueError("table_publication must be ttnn or regions")
        self.table_publication = table_publication
        self.dma_pinned_buffers = None if dma_pinned_buffers is None else list(dma_pinned_buffers)
        if self.dma_pinned_buffers == []:
            raise ValueError("dma_pinned_buffers must contain explicit pin handles")
        if type(capacity) is not int or not 1 <= capacity <= 96:
            raise ValueError("capacity must be in 1..96")
        if any(len(owner) > capacity for owner in residency):
            raise ValueError("initial residency exceeds capacity")
        slot_mapping(residency)
        if not 0 <= layer_id < 40 or mesh.get_num_devices() != 4:
            raise ValueError("expected a backbone layer and four devices")
        self.mesh, self.layer_id, self.rows = mesh, layer_id, rows
        self.slot_ids = [[None] * capacity for _ in range(4)]
        self.local_output = local_output
        self.routed_compute_options = ds41_routed_compute_options(routed_compute_options)
        self.routed_reducer = routed_reducer
        self.activation_dtype = self.routed_compute_options.get("activation_dtype") or ttnn.bfloat16
        self.capacity = capacity
        self.weight_tile_bytes = projection_formats(weight_rounding)
        self.w2_overlay = w2_overlay
        if w2_overlay:
            # Down projection only. Gate and up stay at the store's own rounding.
            self.weight_tile_bytes = dict(self.weight_tile_bytes)
            self.weight_tile_bytes["w2"] = 320
            if not getattr(bfp2_w2_page, "logged", False):
                print(
                    f"EXPERT_W2 bf2 down-projection on layers below the cutoff, gate and up unchanged, layer {layer_id}",
                    flush=True,
                )
                bfp2_w2_page.logged = True
        self._poisoned = False
        self._lock = threading.RLock()
        self.ring_size = effective_matmul_ring_size(mesh)
        if self.ring_size != 8:
            raise ValueError("expert page store requires eight DRAM banks")
        self.height_dim = 1
        width = auto_output_width_shard_dim(5120, matmul_ring_size=self.ring_size)
        drain = ttnn.experimental.get_moe_tilize_drain_core(mesh, self.height_dim, width, 5120)
        cores = ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)})
        self.routing_memory = ttnn.MemoryConfig(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
            ttnn.BufferType.L1,
            ttnn.ShardSpec(cores, [rows, 6], ttnn.ShardOrientation.ROW_MAJOR),
        )
        mapped = MappedCheckpoint(checkpoint)
        prefix = f"layers.{layer_id}.ffn"
        self.router = DS41Router(
            mesh, mapped.tensor(prefix + ".gate.weight"), mapped.tensor(prefix + ".gate.bias"), rows=rows
        )
        self.compute_config = self.router.compute_config
        self.table = ttnn.from_torch(
            slot_mapping(self.slot_ids),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.L1_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self._resident_membership = ttnn.from_torch(
            torch.zeros(1, 1, rows, 512),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        self.output = ttnn.from_torch(
            torch.zeros(6, rows, 5120, dtype=torch.bfloat16),
            dtype=self.activation_dtype,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
        )
        configs = ttnn.experimental.get_weight_mem_configs(
            mesh,
            num_layers=1,
            experts_per_device=self.capacity,
            hidden_size=5120,
            intermediate_size=2304,
            has_bias=False,
        )
        self.buffers, self.weight_shapes = {}, {}
        cache_root = cache_root or os.environ.get("DS41_BF4_CACHE")
        if not cache_root:
            raise ValueError("cache_root or DS41_BF4_CACHE is required")
        manifests = []
        for owner, ids in enumerate(residency):
            live = [expert for expert in ids if expert is not None and expert >= 0]
            if live:
                manifest = pack_owner(checkpoint, cache_root, layer_id, owner, live, weight_rounding=weight_rounding)
                candidates = Path(cache_root).glob(f"layer-{layer_id:02d}/die-{owner}-*/manifest.json")
                path = next(
                    path.parent
                    for path in candidates
                    if json.loads(path.read_text())["identity"] == manifest["identity"]
                )
                manifests.append((owner, ids, manifest, path))
        if not manifests:
            raise ValueError("initial residency must contain at least one expert")
        for name, entry in manifests[0][2]["payloads"].items():
            shape = list(entry["shape"])
            shape[2] = self.capacity
            self.weight_shapes[name] = tuple(shape)
            config = getattr(configs, name)
            raw = self.weight_tile_bytes[name] == 320
            allocation_shape = tuple(shape)
            if raw:
                allocation_shape, shard_shape = raw_weight_geometry(shape, 320)
                config = ttnn.MemoryConfig(
                    ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                    ttnn.BufferType.DRAM,
                    ttnn.ShardSpec(config.shard_spec.grid, shard_shape, ttnn.ShardOrientation.ROW_MAJOR),
                )
            self.buffers[name] = ttnn.empty(
                allocation_shape,
                dtype=ttnn.uint8 if raw else ttnn.bfloat4_b,
                layout=ttnn.ROW_MAJOR_LAYOUT if raw else ttnn.TILE_LAYOUT,
                device=mesh,
                memory_config=config,
            )
        for owner, ids, manifest, path in manifests:
            for slot, expert in enumerate(ids):
                if expert is None or expert < 0:
                    continue
                source_slot = manifest["identity"]["slots"].index(expert)
                pages = {}
                for name, entry in manifest["payloads"].items():
                    if name == "w2" and self.w2_overlay:
                        pages[name] = bfp2_w2_page(self.w2_overlay, layer_id, expert)
                        continue
                    payload = np.memmap(path / f"{name}.bin", mode="r", dtype=np.uint8)
                    pages[name] = b"".join(
                        payload[offset : offset + size].tobytes()
                        for offset, size in expert_byte_ranges(
                            entry["shape"], source_slot, tile_bytes=self.weight_tile_bytes[name]
                        )
                    )
                self.set_slot(owner, slot, expert, pages)
        from .moe_shared import shared_split_enabled, split_shared_shards

        self.shared = []
        self.shared_split = shared_split_enabled()
        whole = {}
        for projection in ("w1", "w3", "w2"):
            key = f"{prefix}.shared_experts.{projection}"
            weight = dequantize_weight(mapped.tensor(key + ".weight"), mapped.tensor(key + ".scale"))
            transposed = weight.T.contiguous().bfloat16()
            if self.shared_split:
                whole[projection] = transposed
                continue
            shards = torch.zeros((4, 1, *transposed.shape), dtype=torch.bfloat16)
            shards[layer_id % 4, 0] = transposed
            self.shared.append(
                ttnn.from_torch(
                    shards,
                    dtype=ttnn.bfloat8_b,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                )
            )
        if self.shared_split:
            # Four quarters, one a die; the final reduce sums them. See moe_shared.SplitSharedExpert.
            self.shared = list(split_shared_shards(whole["w1"], whole["w3"], whole["w2"], mesh))
        # Bootstrap through CQ so a constructor failure cannot orphan an
        # uncertain DMA transfer before the caller owns this backend.
        self.transfer = transfer

    @property
    def residency(self):
        with self._lock:
            return tuple(tuple(slots) for slots in self.slot_ids)

    def _publish_table(self, *, publish_membership=True, cq_id=0, queue_scoped=False):
        self._membership_current = False
        if getattr(self, "slice_bank", None) is not None:
            self.slice_bank.publish(self.slot_ids, cq_id=cq_id, queue_scoped=queue_scoped)
        if not publish_membership and getattr(self, "table_publication", "ttnn") == "regions":
            # The row-major uint16 table has four 384-entry rows. Keep the
            # contiguous byte owner alive until the native batch's blocking
            # queue finish; all four devices receive the complete same table.
            payload = (
                np.ascontiguousarray(slot_mapping(self.slot_ids).numpy(), dtype=np.uint16).reshape(-1).view(np.uint8)
            )
            write_device_regions(ttnn,
                [self.table] * 4,
                [payload] * 4,
                [ttnn.MeshCoordinate(0, owner) for owner in range(4)],
                [0] * 4,
                cq_id,
            )
            return
        host = ttnn.from_torch(slot_mapping(self.slot_ids), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)
        ttnn.copy_host_to_device_tensor(host, self.table, **({"cq_id": cq_id} if cq_id or queue_scoped else {}))
        if not publish_membership:
            ttnn.synchronize_device(self.mesh, **({"cq_id": cq_id} if cq_id or queue_scoped else {}))
            return
        membership = torch.zeros(1, 1, self.rows, 512)
        live = [expert for slots in self.slot_ids for expert in slots if expert is not None]
        membership[..., live] = 1.0
        host_membership = ttnn.from_torch(membership, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
        ttnn.copy_host_to_device_tensor(
            host_membership, self._resident_membership, **({"cq_id": cq_id} if cq_id or queue_scoped else {})
        )
        ttnn.synchronize_device(self.mesh, **({"cq_id": cq_id} if cq_id or queue_scoped else {}))
        self._membership_current = True

    def refresh_membership(self, *, cq_id=0):
        """Restore guarded execution after admitted table-only paging.

        External captured guard traces must also stay stopped until this returns.
        A failed refresh poisons the backend just like a residency publication.
        """
        with self._lock:
            if self._poisoned:
                raise RuntimeError("slot update failed; rebuild backend before reuse")
            try:
                self._publish_table(**({"cq_id": cq_id} if cq_id else {}))
                hook = getattr(self, "_after_membership_commit", None)
                if hook is not None:
                    hook(cq_id=cq_id)
            except BaseException:
                self._membership_current = False
                self._poisoned = True
                raise

    def restore_residency(self, target, loader):
        """Restore checkpoint slot contents before publishing its physical map."""
        with self._lock:
            if self._poisoned:
                raise RuntimeError("Cannot restore poisoned physical residency")
            owner = getattr(self, "_native_residency_owner", None)
            if owner is not None and getattr(self, "_native_residency_transaction", None) is not owner:
                raise RuntimeError("Attached restore requires residency transaction")
            target = [list(slots) for slots in target]
            if len(target) != 4 or any(len(slots) != len(self.slot_ids[die]) for die, slots in enumerate(target)):
                raise ValueError("Checkpoint residency slot geometry differs")
            slot_mapping(target)
            assignments = [
                (die, slot, expert, loader(expert))
                for die, slots in enumerate(target)
                for slot, expert in enumerate(slots)
                if expert is not None and self.slot_ids[die][slot] != expert
            ]
            try:
                # Remove every changed mapping before moves: a checkpoint may
                # relocate an expert from a slot that will become empty.
                self.slot_ids = [
                    [expert if expert == target[die][slot] else None for slot, expert in enumerate(slots)]
                    for die, slots in enumerate(self.slot_ids)
                ]
                self._publish_table(publish_membership=False)
                if assignments:
                    self._set_slots_locked(assignments, publish_membership=False, transfer=self.transfer)
                self.slot_ids = target
                self._publish_table()
                hook = getattr(self, "_after_membership_commit", None)
                if hook is not None:
                    hook(cq_id=0)
            except BaseException:
                self._membership_current = False
                self._poisoned = True
                raise

    def set_slot(self, die, slot, expert_id, pages):
        return self.set_slots([(die, slot, expert_id, pages)])

    def set_slots(self, assignments, *, publish_membership=True, cq_id=0, transfer=None):
        """Serialize a complete residency transaction against eager execution.

        Table-only publication is for host-admitted unguarded execution. Guarded
        combine is disabled until refresh_membership completes; callers must also
        stop any previously captured native guard traces while it is disabled.
        A failed direct DMA write retains its prepared owners because transfer
        quiescence is unknown. Stop replay and recover hardware before releasing
        this backend or rebuilding residency; do not continue device work.
        """
        with self._lock:
            owner = getattr(self, "_native_residency_owner", None)
            if owner is not None and getattr(self, "_native_residency_transaction", None) is not owner:
                raise RuntimeError("attached backend writes require ResidencyTransactions.mutate")
            result = self._set_slots_locked(
                assignments,
                publish_membership=publish_membership,
                transfer=getattr(self, "transfer", "cq") if transfer is None else transfer,
                **({"cq_id": cq_id} if cq_id else {}),
            )
            hook = getattr(self, "_after_membership_commit", None)
            if publish_membership and hook is not None:
                try:
                    hook(cq_id=cq_id)
                except BaseException:
                    self._membership_current = False
                    self._poisoned = True
                    raise
            return result

    def _set_slots_locked(self, assignments, *, publish_membership=True, cq_id=0, transfer="cq"):
        """Invalidate victims together, complete all owner writes, then publish."""
        if self._poisoned:
            raise RuntimeError("slot update failed; rebuild backend before reuse")
        if transfer not in ("cq", "dma"):
            raise ValueError("transfer must be cq or dma")
        from time import perf_counter

        began = perf_counter()
        timings = {}
        assignments = list(assignments)
        if not assignments:
            return
        proposed = [list(slots) for slots in self.slot_ids]
        prepared, targets = [], set()
        for die, slot, expert_id, pages in assignments:
            if (
                not 0 <= die < 4
                or not 0 <= slot < len(self.slot_ids[die])
                or not 0 <= expert_id < 384
                or expert_id // 96 != die
            ):
                raise ValueError("invalid owner, slot or expert")
            if (die, slot) in targets:
                raise ValueError("duplicate target slot")
            targets.add((die, slot))
            proposed[die][slot] = expert_id
            for name, buffer in self.buffers.items():
                ranges = expert_byte_ranges(
                    self.weight_shapes[name], slot, tile_bytes=getattr(self, "weight_tile_bytes", {}).get(name, 576)
                )
                payload = tuple(
                    np.frombuffer(part, dtype=np.uint8)
                    for part in expert_page_segments(pages[name], ranges, projection=name, expert=expert_id)
                )
                prepared.append((die, buffer, ranges, payload))
        slot_mapping(proposed)
        tensors, payloads, coords, offsets = [], [], [], []
        for die, buffer, ranges, payload in prepared:
            for (offset, size), part in zip(ranges, payload):
                tensors.append(buffer)
                payloads.append(part)
                coords.append(ttnn.MeshCoordinate(0, die))
                offsets.append(offset)
        prepared_at = perf_counter()
        direct = None
        if transfer == "dma":
            from .dma_safety import configure_dma_abort_report, abort_dma_execution

            configure_dma_abort_report()
            # Validate and retain every source/destination before invalidating
            # any routing entry. Preparation performs no device writes.
            handles = getattr(self, "dma_pinned_buffers", None)
            if handles is None:
                direct = ttnn._ttnn.tensor.experimental_prepare_direct_regions(
                    tensors, payloads, coords, offsets, "dma"
                )
            else:
                direct = ttnn._ttnn.tensor.experimental_prepare_direct_regions(
                    tensors, payloads, coords, offsets, "zero_copy", pinned_buffers=handles
                )
            self.last_transfer_info = direct.info()
        else:
            self.last_transfer_info = {
                "mode": "cq",
                "bytes": sum(payload.size for payload in payloads),
                "runs": len(payloads),
            }
        stamp = perf_counter()
        timings["preparation"] = (prepared_at - began) * 1000
        timings["direct_preparation"] = (stamp - prepared_at) * 1000
        direct_started, direct_completed = False, False
        try:
            ttnn.synchronize_device(self.mesh, **({"cq_id": cq_id} if cq_id else {}))
            now = perf_counter()
            timings["pre_fence"] = (now - stamp) * 1000
            stamp = now
            for die, slot in targets:
                self.slot_ids[die][slot] = None
            if publish_membership:
                self._publish_table(**({"cq_id": cq_id} if cq_id else {}))
            else:
                self._publish_table(publish_membership=False, **({"cq_id": cq_id} if cq_id else {}))
            now = perf_counter()
            timings["invalidate_table"] = (now - stamp) * 1000
            stamp = now
            now = perf_counter()
            timings["batching"] = (now - stamp) * 1000
            stamp = now
            if direct is None:
                write_device_regions(ttnn, tensors, payloads, coords, offsets, cq_id)
            else:
                # Join native DMA calls for every owner before publication.
                # This completion path is independent of command queues.
                direct_started = True
                try:
                    direct.write()
                except BaseException as error:
                    try:
                        self._poisoned = True
                        self._failed_direct_transfer = direct
                        abort_dma_execution(self, error, cq_id)
                    finally:
                        os._exit(1)
                direct_completed = True
            now = perf_counter()
            timings["copy_submit"] = (now - stamp) * 1000
            stamp = now
            if direct is None:
                ttnn.synchronize_device(self.mesh, **({"cq_id": cq_id} if cq_id else {}))
            now = perf_counter()
            timings["post_fence"] = (now - stamp) * 1000 if direct is None else 0.0
            stamp = now
            self.slot_ids = proposed
            if publish_membership:
                self._publish_table(**({"cq_id": cq_id} if cq_id else {}))
            else:
                self._publish_table(publish_membership=False, **({"cq_id": cq_id} if cq_id else {}))
            timings["publish_table"] = (perf_counter() - stamp) * 1000
            self.last_paging_timings_ms = timings
        except BaseException:
            self._poisoned = True
            if direct_started and not direct_completed:
                # An exception/timeout does not prove that DMA stopped using
                # borrowed buffers. Retain them until explicit hardware recovery.
                self._failed_direct_transfer = direct
            for die, slot in targets:
                self.slot_ids[die][slot] = None
            raise

    def configure_inactive_slots(self, slots):
        """Reserve one physical landing slot per owner at a quiescent boundary."""
        with self._lock:
            if getattr(self, "_native_residency_owner", None) is not None or hasattr(self, "_zero_inactive_slots"):
                raise RuntimeError("zero-stall staging requires exclusive non-native ownership")
            if (
                self._poisoned
                or len(slots) != 4
                or any(
                    type(slot) is not int or not 0 <= slot < len(self.slot_ids[owner])
                    for owner, slot in enumerate(slots)
                )
            ):
                raise ValueError("invalid inactive slot configuration")
            proposed = [list(owner) for owner in self.slot_ids]
            for die, slot in enumerate(slots):
                proposed[die][slot] = None
            if sum(expert is not None for owner in proposed for expert in owner) < 6:
                raise ValueError("zero-stall routing requires at least six active experts")
            self._zero_inactive_slots = list(slots)
            self._zero_staged = {}
            self._zero_token_running = False
            self.slot_ids = proposed
            try:
                self._publish_table(cq_id=0, queue_scoped=True)
                hook = getattr(self, "_after_membership_commit", None)
                if hook is not None:
                    hook(cq_id=0)
            except BaseException:
                self._membership_current = False
                self._poisoned = True
                raise

    def _pack_inactive(self, assignments, cq_id):
        """Validate one landing write and pack its bytes. Caller holds ``_lock``. The card is not touched."""
        if (
            self._poisoned
            or getattr(self, "_native_residency_owner", None) is not None
            or getattr(self, "transfer", "cq") != "cq"
        ):
            raise RuntimeError("inactive staging requires a healthy unattached CQ backend")
        if cq_id not in (0, 1) or (cq_id == 0 and self._zero_token_running):
            raise RuntimeError("CQ0 inactive writes require a token boundary")
        assignments = list(assignments)
        prepared, targets = [], set()
        pending = getattr(self, "_zero_ordered_owners", ())
        for die, slot, expert, pages in assignments:
            if (
                type(die) is not int
                or not 0 <= die < 4
                or type(slot) is not int
                or slot != self._zero_inactive_slots[die]
                or self.slot_ids[die][slot] is not None
                or type(expert) is not int
                or not 0 <= expert < 384
                or expert // 96 != die
                or die in targets
                or die in self._zero_staged
                or die in pending
                or any(expert in owner for owner in self.slot_ids)
            ):
                raise ValueError("inactive write targets an active or occupied landing slot")
            targets.add(die)
            for name, buffer in self.buffers.items():
                ranges = expert_byte_ranges(
                    self.weight_shapes[name], slot, tile_bytes=getattr(self, "weight_tile_bytes", {}).get(name, 576)
                )
                payload = tuple(
                    np.frombuffer(part, dtype=np.uint8)
                    for part in expert_page_segments(pages[name], ranges, projection=name, expert=expert)
                )
                prepared.append((die, buffer, ranges, payload))
        tensors, payloads, coords, offsets = [], [], [], []
        for die, buffer, ranges, payload in prepared:
            for (offset, size), part in zip(ranges, payload):
                tensors.append(buffer)
                payloads.append(part)
                coords.append(ttnn.MeshCoordinate(0, die))
                offsets.append(offset)
        return assignments, prepared, tensors, payloads, coords, offsets

    def _write_inactive_locked(self, packed, *, cq_id, host_sync):
        """Queue packed bytes. A host sync is the caller's proof that the write finished."""
        assignments, prepared, tensors, payloads, coords, offsets = packed
        try:
            if tensors:
                write_device_regions(ttnn, tensors, payloads, coords, offsets, cq_id)
                # The blocking region API already finished this queue, with all
                # payload owners retained. Opt in only with that runtime contract.
                if host_sync and os.environ.get("QWEN38_DS41_SKIP_REDUNDANT_PAGE_SYNC") != "1":
                    ttnn.synchronize_device(self.mesh, cq_id=cq_id)
            self._zero_staged.update({die: (slot, expert) for die, slot, expert, _ in assignments})
        except BaseException:
            self._poisoned = True
            self._zero_failed_pages = prepared
            raise

    def stage_inactive(self, assignments, *, cq_id=1, submit=True, host_sync=True):
        """Complete raw writes into unpublished landing slots; never change routing.

        ``submit=False`` packs the bytes and returns. The landing slot stays empty and the card
        is not written. ``host_sync=False`` queues the write and returns before it finishes.
        """
        with self._lock:
            packed = self._pack_inactive(assignments, cq_id)
            if not submit:
                if getattr(self, "_zero_ordered_pending", None):
                    raise RuntimeError("ordered inactive payload is already waiting")
                self._zero_ordered_pending = packed
                self._zero_ordered_owners = {die for die, _, _, _ in packed[0]}
                return
            self._write_inactive_locked(packed, cq_id=cq_id, host_sync=host_sync)

    def submit_ordered_inactive(self, *, cq_id=1):
        """Queue a payload packed during the replay wait. The caller records the queue event."""
        with self._lock:
            if cq_id not in (0, 1) or (cq_id == 0 and self._zero_token_running):
                raise RuntimeError("CQ0 inactive writes require a token boundary")
            packed = getattr(self, "_zero_ordered_pending", None)
            if not packed:
                raise RuntimeError("no ordered inactive payload")
            self._zero_ordered_pending = None
            self._zero_ordered_owners = set()
            self._write_inactive_locked(packed, cq_id=cq_id, host_sync=False)

    def prepare_inactive_publication(self, replacements, *, rolling=False):
        """Own table, membership and bias bytes for one guarded layer transaction."""
        with self._lock:
            if (
                self._poisoned
                or not self._membership_current
                or (self._zero_token_running and not rolling)
                or (
                    rolling
                    and (
                        not getattr(self, "_zero_rolling_publication", False)
                        or getattr(self, "_zero_segment_active", False)
                    )
                )
                or getattr(self, "_native_residency_owner", None) is not None
            ):
                raise RuntimeError("deferred publication requires a healthy unreserved non-native layer")
            controller = getattr(self, "residency_bias", None)
            if controller is None or not controller.resident_only:
                raise RuntimeError("deferred publication requires resident-only bias controller")
            replacements = list(replacements)
            proposed = [list(owner) for owner in self.slot_ids]
            seen = set()
            for die, landing, expert, victim in replacements:
                if (
                    die in seen
                    or self._zero_staged.get(die) != (landing, expert)
                    or landing != self._zero_inactive_slots[die]
                    or proposed[die][landing] is not None
                    or not 0 <= victim < len(self.slot_ids[die])
                    or victim == landing
                ):
                    raise ValueError("inactive publication differs from completed write")
                seen.add(die)
                proposed[die][landing], proposed[die][victim] = expert, None
            table = ttnn.from_torch(slot_mapping(proposed), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT)
            membership = torch.zeros(1, 1, self.rows, 512)
            live = [expert for owner in proposed for expert in owner if expert is not None]
            membership[..., live] = 1.0
            member = ttnn.from_torch(membership, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT)
            bias, metadata = controller.prepare_publication(self, residency=proposed)
            bank = getattr(self, "slice_bank", None)
            return dict(
                owners=[table, member, bias] + ([bank.host_table(proposed)] if bank is not None else []),
                proposed=proposed,
                replacements=replacements,
                bias_metadata=metadata,
                rolling=rolling,
            )

    def enqueue_inactive_publication(self, state, *, cq_id=0):
        """Enqueue one queue-ordered version; caller retains owners until its fence."""
        with self._lock:
            rolling = state.get("rolling", False)
            if (
                cq_id != (1 if rolling else 0)
                or getattr(self, "_zero_segment_active", False)
                or (rolling and not getattr(self, "_zero_rolling_publication", False))
            ):
                raise RuntimeError("publication queue or layer reservation differs")
            self._membership_current = False
            destinations = [self.table, self._resident_membership, self.router.bias]
            if getattr(self, "slice_bank", None) is not None:
                destinations.append(self.slice_bank.table)
            for host, destination in zip(state["owners"], destinations):
                ttnn.copy_host_to_device_tensor(host, destination, cq_id=cq_id)

    def finish_inactive_publication(self, state):
        """Finalize CPU maps only after the owning publication queue completes."""
        with self._lock:
            self.slot_ids = state["proposed"]
            for die, landing, expert, victim in state["replacements"]:
                self._zero_inactive_slots[die] = victim
                del self._zero_staged[die]
            self.residency_bias.last_publication = state["bias_metadata"]
            self._membership_current = True

    def commit_inactive(self, replacements):
        """Swap completed landing slots with active victims at a token boundary."""
        with self._lock:
            if self._poisoned or self._zero_token_running or getattr(self, "_native_residency_owner", None) is not None:
                raise RuntimeError("inactive publication requires a healthy token boundary")
            proposed = [list(owner) for owner in self.slot_ids]
            seen = set()
            for die, landing, expert, victim in replacements:
                if (
                    die in seen
                    or self._zero_staged.get(die) != (landing, expert)
                    or landing != self._zero_inactive_slots[die]
                    or proposed[die][landing] is not None
                    or not 0 <= victim < len(self.slot_ids[die])
                    or victim == landing
                ):
                    raise ValueError("inactive publication differs from completed write")
                seen.add(die)
                proposed[die][landing] = expert
                proposed[die][victim] = None
            slot_mapping(proposed)
            try:
                self.slot_ids = proposed
                self._publish_table(cq_id=0, queue_scoped=True)
                hook = getattr(self, "_after_membership_commit", None)
                if hook is not None:
                    hook(cq_id=0)
                for die, landing, expert, victim in replacements:
                    self._zero_inactive_slots[die] = victim
                    del self._zero_staged[die]
            except BaseException:
                self._membership_current = False
                self._poisoned = True
                raise

    def routed(self, x_tensor, weights, picks, *, slices=False):
        """Run the picks the full bank holds; with ``slices`` the small bank runs the rest.

        Slice-only skips the full call on a layer that already has a slice bank. A layer at 96
        slots has no slice bank, so it still runs the full call.
        """
        with self._lock:
            if self._poisoned:
                raise RuntimeError("slot update failed; rebuild backend before reuse")
            from ttnn.operations.ccl import MoEActivationFunction

            from .card_slices import slice_only

            sparse = ttnn.reshape(ttnn.to_layout(x_tensor, ttnn.ROW_MAJOR_LAYOUT), (1, self.rows, 5120))
            if sparse.dtype != self.activation_dtype:
                sparse = ttnn.typecast(sparse, self.activation_dtype)
            from .format_fusion import enabled as format_fusion_enabled, routing_inputs

            published = (routing_inputs(self.router, weights, picks, self.routing_memory)
                         if format_fusion_enabled() else None)
            if published is None:
                indices = ttnn.to_memory_config(ttnn.reshape(picks, (self.rows, 6)), self.routing_memory)
                scores = ttnn.to_memory_config(ttnn.reshape(weights, (self.rows, 6)), self.routing_memory)
            else:
                scores, indices = published
            skip_full = slice_only() and getattr(self, "slice_bank", None) is not None
            if skip_full and not getattr(slice_only, "logged", False):
                import sys

                print(
                    "SLICE_ONLY: full moe_compute skipped where a slice bank is loaded",
                    file=sys.stderr,
                    flush=True,
                )
                slice_only.logged = True
            if not skip_full:
                compute_options = self.routed_compute_options
                if self.capacity == 96 and os.environ.get("QWEN38_DS41_MOE_CAP96") == "1":
                    from .moe_cap96 import cap96_helper_enabled

                    compute_options = dict(
                        compute_options,
                        helper_cores=cap96_helper_enabled(
                            capacity=self.capacity,
                            rows=self.rows,
                            hidden_size=sparse.shape[-1],
                            intermediate_size=2304,
                            ring_size=self.ring_size,
                            local_output=self.local_output,
                            bf4_weights=(
                                all(self.weight_tile_bytes[name] == 576 for name in ("w0_w1", "w2"))
                                and all(self.buffers[name].dtype == ttnn.bfloat4_b for name in ("w0_w1", "w2"))
                                and not compute_options.get("w0_w1_bfp2", False)
                                and not compute_options.get("w2_bfp2", False)
                            ),
                            bf16_activations=sparse.dtype == ttnn.bfloat16,
                            bf16_intermediates=(compute_options.get("intermediate_dtype") or ttnn.bfloat16)
                            == ttnn.bfloat16,
                            fp32_dest_acc_en=compute_options.get("fp32_dest_acc_en", False),
                            num_shared_experts=compute_options.get("num_shared_experts_per_device") or 0,
                            prefill_rings=compute_options.get("prefill_rings", 0),
                            compute_only=compute_options.get("compute_only", False),
                        ),
                    )
                # After cap96 so an off helpers switch leaves that key untouched.
                # A qualified helpers switch may turn the key on where cap96 left it false.
                if os.environ.get("QWEN38_DS41_MOE_HELPERS") == "1":
                    from .fidelity import note_paired_moe_helpers_apply
                    from .moe_helpers import effective_bfp2, formats_match, paired_helpers_enabled

                    w01_bfp2, w2_bfp2 = effective_bfp2(self.weight_tile_bytes, compute_options)
                    if paired_helpers_enabled(
                        hidden_size=sparse.shape[-1],
                        intermediate_size=2304,
                        ring_size=self.ring_size,
                        local_output=self.local_output,
                        formats_match=formats_match(
                            w0_w1_dtype=self.buffers["w0_w1"].dtype,
                            w2_dtype=self.buffers["w2"].dtype,
                            w0_w1_tile_bytes=self.weight_tile_bytes["w0_w1"],
                            w2_tile_bytes=self.weight_tile_bytes["w2"],
                            w0_w1_bfp2=w01_bfp2,
                            w2_bfp2=w2_bfp2,
                            bf4_dtype=ttnn.bfloat4_b,
                        ),
                        bf16_activations=sparse.dtype == ttnn.bfloat16,
                        bf16_intermediates=(compute_options.get("intermediate_dtype") or ttnn.bfloat16)
                        == ttnn.bfloat16,
                        fp32_dest_acc_en=compute_options.get("fp32_dest_acc_en", False),
                        has_bias=bool(compute_options.get("has_bias", False)),
                        num_shared_experts=compute_options.get("num_shared_experts_per_device") or 0,
                        prefill_rings=compute_options.get("prefill_rings", 0),
                        compute_only=compute_options.get("compute_only", False),
                    ):
                        compute_options = dict(compute_options, helper_cores=True)
                        note_paired_moe_helpers_apply()
                if self.capacity == 96 and os.environ.get("QWEN38_DS41_MOE_DIRECT_SLOT") == "1":
                    from .moe_startup import moe_startup_options

                    compute_options = dict(
                        compute_options,
                        **moe_startup_options(
                            capacity=self.capacity,
                            rows=self.rows,
                            hidden_size=sparse.shape[-1],
                            intermediate_size=2304,
                            ring_size=self.ring_size,
                            local_output=self.local_output,
                            bf4_w01=(
                                self.weight_tile_bytes["w0_w1"] == 576
                                and self.buffers["w0_w1"].dtype == ttnn.bfloat4_b
                                and not compute_options.get("w0_w1_bfp2", False)
                            ),
                            bf4_w2=(
                                self.weight_tile_bytes["w2"] == 576
                                and self.buffers["w2"].dtype == ttnn.bfloat4_b
                                and not compute_options.get("w2_bfp2", False)
                            ),
                            bf2_w2=compute_options.get("w2_bfp2", False),
                            bf16_activations=sparse.dtype == ttnn.bfloat16,
                            bf16_intermediates=(compute_options.get("intermediate_dtype") or ttnn.bfloat16)
                            == ttnn.bfloat16,
                            fp32_dest_acc_en=compute_options.get("fp32_dest_acc_en", False),
                            num_shared_experts=compute_options.get("num_shared_experts_per_device") or 0,
                            prefill_rings=compute_options.get("prefill_rings", 0),
                            compute_only=compute_options.get("compute_only", False),
                            helper_cores=compute_options.get("helper_cores", False),
                        ),
                    )
                outputs = ttnn.experimental.moe_compute(
                    sparse,
                    indices,
                    scores,
                    self.table,
                    self.buffers["w0_w1"],
                    self.buffers["w2"],
                    layer_id=0,
                    output_height_shard_dim=self.height_dim,
                    intermediate_size=2304,
                    has_bias=False,
                    cluster_axis=0,
                    topology=None,
                    num_links=None,
                    mux_core_range_set=None,
                    optional_output_tensor=self.output,
                    activation_type=MoEActivationFunction.SILU_CLAMPED,
                    local_combine=not self.local_output,
                    packed_slot_mapping=True,
                    zero_fill_non_owned_rows=True,
                    **(
                        {
                            "w0_w1_bfp2": self.weight_tile_bytes["w0_w1"] == 320,
                            "w2_bfp2": self.weight_tile_bytes["w2"] == 320,
                        }
                        if 320 in self.weight_tile_bytes.values()
                        else {}
                    ),
                    **compute_options,
                )
                for index in (0, 1, 2, 4):
                    ttnn.deallocate(outputs[index])
            if (slices or skip_full) and getattr(self, "slice_bank", None) is not None:
                self.slice_bank.run(
                    sparse,
                    indices,
                    scores,
                    self.output,
                    compute_options=self.routed_compute_options,
                    zero_fill=skip_full,
                )
            if self.routed_reducer is not None:
                return self.routed_reducer(self.output, weights)
            # The fused op routes each unweighted expert result into its pick plane.
            # Routing scores in the metadata are diagnostic; combine does not apply them.
            tiled_scores = ttnn.to_layout(ttnn.reshape(weights, (1, 1, self.rows, 6)), ttnn.TILE_LAYOUT)
            coefficients = ttnn.permute(tiled_scores, (3, 0, 2, 1))
            planes = ttnn.reshape(ttnn.to_layout(self.output, ttnn.TILE_LAYOUT), (6, 1, self.rows, 5120))
            weighted = ttnn.multiply(planes, coefficients)
            return ttnn.sum(weighted, dim=0, keepdim=True)

    def shared_expert(self, x_tensor):
        """Compute the BF8 shared expert on its designated owner."""
        with self._lock:
            if self._poisoned:
                raise RuntimeError("slot update failed; rebuild backend before reuse")
            return DS41MoE._expert(self, x_tensor, self.shared)

    def combine(self, total):
        """Poison missing routes as nonfinite, then reduce owner partials."""
        with self._lock:
            if self._poisoned:
                raise RuntimeError("slot update failed; rebuild backend before reuse")
            if not getattr(self, "_membership_current", True):
                raise RuntimeError("membership is stale after table-only paging; refresh before guarded execution")
            if not hasattr(self.router, "_tiled_indices") and hasattr(self.router, "materialize_tiled_outputs"):
                self.router.materialize_tiled_outputs()
            covered = ttnn.gather(self._resident_membership, dim=-1, index=self.router._tiled_indices)
            covered_count = ttnn.sum(covered, dim=-1, keepdim=True)
            self._covered_pick_count = covered_count
            guarded = ttnn.where(ttnn.eq(covered_count, 6.0), total, float("nan"))
            reduce_fn = getattr(self, "reduce_fn", None)
            return reduce_fn(guarded) if reduce_fn is not None else DS41MoE._combine(self, guarded)

    def combine_resident(self, total):
        """Reduce owner partials for picks the router could only take from resident slots.

        Zero-stall routing masks every inactive expert and the host validates each
        layer's picks after the token, so the per-layer poison guard is not needed.
        """
        with self._lock:
            if self._poisoned:
                raise RuntimeError("slot update failed; rebuild backend before reuse")
            reduce_fn = getattr(self, "reduce_fn", None)
            return reduce_fn(total) if reduce_fn is not None else DS41MoE._combine(self, total)

    def forward(self, x_tensor, trace_safe=True):
        with self._lock:
            if self._poisoned:
                raise RuntimeError("slot update failed; rebuild backend before reuse")
            weights, picks = self.router.forward(x_tensor)
            if not trace_safe:
                self.validate_routes()
            routed = self.routed(x_tensor, weights, picks)
            shared = self.shared_expert(x_tensor)
            return self.combine(ttnn.add(ttnn.typecast(routed, ttnn.float32), shared))

    def route_readback(self):
        with self._lock:
            if self._poisoned:
                raise RuntimeError("slot update failed; rebuild backend before reuse")
            picks = self.router.route_readback()
            DS41MoE.assert_resident_picks(picks, self.residency)
            return picks

    def validate_routes(self):
        return self.route_readback()
