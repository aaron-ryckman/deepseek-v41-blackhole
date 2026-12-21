# SPDX-License-Identifier: Apache-2.0
"""Serve a non-resident expert without substituting it, so routing is exact.

Each layer is two traces split at the router. C++ reads the true picks between them and goes
straight on when all six are resident. A miss then takes one of three modes:

- ``cpu``: compute the expert on the host from the retained pages with its true weight, add it to
  a per-layer tensor the second trace folds into the expert total, zero that pick on the cards.
  Residency stays as it started.
- ``hybrid``: the same, and the background pager still brings hot experts onto the cards.
- ``wait``: stop, load the expert onto the cards, publish it, then carry on.
"""

from threading import Lock
from time import perf_counter
import os

import numpy as np
import torch

from .cpu_expert import WIDTH, expert_row, start_pool
from .mesh_lock import write_device_regions
from .expert_store import expert_byte_ranges
from .moe_paging import expert_page_segments
from .moe_token_driver import physical_ids
from .stand_in import StandIns
from .zero_stall_native import NativeZeroPlan
from .zero_stall_pager import publish_inactive_rolling

# Pinned workers spin briefly after a job, then sleep. tt-metal pins its per-card dispatch and reader
# threads to the low cores (one per card index, so 0-3 for four cards, per pool). Cores 4-19 are clear of
# them; the Python thread that drives the cards is not pinned. Set DS41_CPU_EXPERT_CORES to move the workers.
CORES = tuple(int(core) for core in os.environ.get("DS41_CPU_EXPERT_CORES", ",".join(map(str, range(4, 20)))).split(","))


def prepare_host_outputs(plan):
    """One zero FP32 row per layer. The host writes it on one card, so the reduce counts it once."""
    import ttnn

    for stage in plan.stages:
        stage["host_output"] = ttnn.from_torch(
            torch.zeros(1, 1, 1, WIDTH),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=plan.drive.mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(plan.drive.mesh),
        )


def row_tile_bytes(values):
    """One row of FP32 values as TILE page bytes: row 0 of each tile, the rest zero."""
    row = np.asarray(values, dtype=np.float32).reshape(-1, 32)
    tiles = np.zeros((row.shape[0], 1024), dtype=np.float32)
    tiles[:, :16], tiles[:, 256:272] = row[:, :16], row[:, 16:]
    return tiles.reshape(-1).view(np.uint8)


class CpuMissPlan(NativeZeroPlan):
    """The lean token as native A, read, admit, B steps, with misses handled in Python."""

    def __init__(self, plan, *, num_command_queues, native_module=None):
        import ttnn

        if num_command_queues != 2:
            raise ValueError("Host-computed misses require two command queues")
        if native_module is None:
            native_module = ttnn._ttnn.tensor
        self.ttnn = ttnn
        self.plan, self.pager = plan, plan.pager
        self.closed = self.poisoned = False
        self._lifecycle = Lock()
        self._verify = lambda: None
        self.capabilities = dict(runner_kind="cpu-miss-steps")
        self.ticket = None
        self.dirty, self.admitted, self.stats = set(), set(), self.fresh_stats()
        self.groups = [group for group in ([plan.initial_group] + plan.source_groups) if group]
        self.out = np.zeros(WIDTH, dtype=np.float32)
        self.scratch = np.zeros(2 * 2304, dtype=np.float32)
        self.zero_row = row_tile_bytes(np.zeros(WIDTH, dtype=np.float32))
        self.card0 = ttnn.MeshCoordinate(0, 0)
        self.cards = [ttnn.MeshCoordinate(0, card) for card in range(4)]
        start_pool(CORES)
        kind = os.environ.get("DS41_STAND_IN")
        self.stand_in = StandIns(kind, os.environ["DS41_STAND_IN_ROOT"], os.environ["DS41_STAND_IN_CHECKPOINT"]) if kind else None
        self.state = native_module.NativeMoEResidency(len(plan.stages))
        self.native = native_module.NativeMoETokenRunner(self.state)
        self.physical = [None] * len(plan.stages)
        mesh = plan.drive.mesh
        self.hosts = []
        for index, group in enumerate(self.groups):
            self.native.append_callback(lambda index=index: self.before_group(index))
            for stage in group:
                layer = stage["layer"]
                picks = stage["route_buffers"]["_picks"]
                stage["route_shard"] = ttnn.get_device_tensors(picks)[0]
                stage["host_picks"] = ttnn.from_torch(
                    torch.full(tuple(picks.shape), 65535, dtype=torch.int32), dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT
                )
                self.state.mutate(layer, lambda stage=stage: physical_ids(stage["block"].ffn.backend))
                self.physical[layer] = set(physical_ids(stage["block"].ffn.backend))
                self.native.append(
                    layer, mesh, stage["trace_a"], stage["trace_b"], stage["route_shard"], stage["host_picks"], 6,
                    lambda picks, layer=layer: self.miss(layer, picks),
                )
        self.native.append_trace(mesh, plan.tail_trace, cq_id=0)
        self.native.append_callback(lambda: self.before_group(len(self.groups)))
        plan.drive._native_zero_plan = self

    @staticmethod
    def fresh_stats():
        return dict(cpu_experts=0, cpu_layers=0, cpu_read_ms=0.0, cpu_compute_ms=0.0, cpu_write_ms=0.0, cpu_load_ms=0.0)

    def sync_physical(self, stage):
        """The native admission set follows what is published, and forgets last token's computed experts."""
        layer = stage["layer"]
        current = set(physical_ids(stage["block"].ffn.backend))
        if current != self.physical[layer] or layer in self.admitted:
            self.state.mutate(layer, lambda: sorted(current))
            self.physical[layer] = current
            self.admitted.discard(layer)

    def before_group(self, index):
        if self.ticket is not None:
            self.pager.complete_segment(self.ticket)
            self.ticket = None
        if index == len(self.groups):
            return
        layers = [stage["layer"] for stage in self.groups[index]]
        started = perf_counter()
        self.ticket = self.pager.reserve_segment(layers, body_layers=layers)
        self.reservation_ms += (perf_counter() - started) * 1000
        for stage in self.groups[index]:
            self.sync_physical(stage)

    def miss(self, layer, picks):
        ttnn = self.ttnn
        stage = self.plan.stages[layer]
        backend = stage["block"].ffn.backend
        resident = self.physical[layer]
        picks = [int(expert) for expert in picks]
        missing = [index for index, expert in enumerate(picks) if expert not in resident]
        if self.plan.cpu_misses == "wait":
            return self.load_now(layer, backend, picks, [picks[index] for index in missing])
        started = perf_counter()
        x = ttnn.to_torch(ttnn.get_device_tensors(stage["host_input"])[0]).float().reshape(-1, WIDTH)[0].numpy()
        weights_buffer = stage["route_buffers"]["_weights"]
        weights = ttnn.to_torch(ttnn.get_device_tensors(weights_buffer)[0]).float().reshape(-1).numpy().copy()
        read_done = perf_counter()
        self.out[:] = 0.0
        ranges = {name: expert_byte_ranges(backend.weight_shapes[name], 0, tile_bytes=backend.weight_tile_bytes[name]) for name in ("w0_w1", "w2")}
        loader = self.pager.loaders[layer]
        for index in missing:
            expert = picks[index]
            if self.stand_in is not None:
                self.stand_in.add(layer, expert, float(weights[index]), x, self.out)
                continue
            pages = loader(expert)
            parts = {
                name: tuple(np.frombuffer(part, dtype=np.uint8) for part in expert_page_segments(pages[name], ranges[name], projection=name, expert=expert))
                for name in ("w0_w1", "w2")
            }
            expert_row(x, float(weights[index]), parts["w0_w1"], parts["w2"], self.out, self.scratch)
        compute_done = perf_counter()
        spare = iter(sorted(resident - set(picks)))
        fixed = list(picks)
        for index in missing:
            fixed[index] = next(spare)
            weights[index] = 0.0
        pick_bytes = np.array(fixed, dtype=np.uint16).view(np.uint8)
        weight_bytes = torch.from_numpy(weights).bfloat16().view(torch.uint16).numpy().view(np.uint8)
        output = row_tile_bytes(self.out)
        write_device_regions(ttnn,
            [stage["host_output"]] + [stage["route_buffers"]["_picks"]] * 4 + [weights_buffer] * 4,
            [output] + [pick_bytes] * 4 + [weight_bytes] * 4,
            [self.card0] + self.cards + self.cards,
            [0] * 9,
            0,
        )
        self.plan.true_overrides[layer] = picks
        self.dirty.add(layer)
        self.admitted.add(layer)
        self.state.mutate(layer, lambda: sorted(resident | set(picks)))
        finished = perf_counter()
        stats = self.stats
        stats["cpu_experts"] += len(missing)
        stats["cpu_layers"] += 1
        stats["cpu_read_ms"] += (read_done - started) * 1000
        stats["cpu_compute_ms"] += (compute_done - read_done) * 1000
        stats["cpu_write_ms"] += (finished - compute_done) * 1000

    def load_now(self, layer, backend, picks, missing):
        """Bring the experts onto the cards before this layer runs. An owner lands one expert at a time."""
        started = perf_counter()
        pager, loader, protected = self.pager, self.pager.loaders[layer], set(picks)

        def retention(owner, slot):
            resident = backend.slot_ids[owner][slot]
            return (-1.0, 0, slot) if resident is None else (pager._heat(layer, resident), pager._ages[layer].get(resident, 0), slot)

        waiting = list(missing)
        while waiting:
            assignments, later, owners = [], [], set()
            for expert in waiting:
                owner = expert // 96
                if owner in owners:
                    later.append(expert)
                    continue
                owners.add(owner)
                assignments.append((owner, backend._zero_inactive_slots[owner], expert, loader(expert)))
            backend.stage_inactive(assignments, cq_id=1)
            replacements = []
            for owner, landing, expert, _ in assignments:
                # This token still needs its own picks, so none of them may be the one evicted.
                slots = [
                    slot
                    for slot in range(len(backend.slot_ids[owner]))
                    if slot != landing and backend.slot_ids[owner][slot] not in protected
                ]
                # Fidelity pins are kept the same way. With the switches off the
                # candidate list is the one above, and the victim is unchanged.
                if pager._fid_pins:
                    kept = [
                        slot
                        for slot in slots
                        if not pager._fid_kept(layer, backend.slot_ids[owner][slot])
                    ]
                    if not kept:
                        raise RuntimeError(
                            "cpu miss load on layer %d owner %d has no unpinned victim" % (layer, owner)
                        )
                    slots = kept
                replacements.append((owner, landing, expert, min(slots, key=lambda slot: retention(owner, slot))))
            backend._zero_segment_active, backend._zero_rolling_publication = False, True
            try:
                publish_inactive_rolling(backend, replacements)
            finally:
                backend._zero_segment_active, backend._zero_rolling_publication = True, False
            with pager._condition:
                pager._maps[layer] = pager._token_maps[layer] = backend.residency
                pager._layer_versions[layer] += 1
                pager._token_versions[layer] = pager._layer_versions[layer]
                pager._published_total += len(replacements)
            waiting = later
        current = set(physical_ids(backend))
        self.state.mutate(layer, lambda: sorted(current))
        self.physical[layer] = current
        self.stats["cpu_experts"] += len(missing)
        self.stats["cpu_layers"] += 1
        self.stats["cpu_load_ms"] += (perf_counter() - started) * 1000

    def replay_live(self, stream):
        if not self._lifecycle.acquire(blocking=False):
            raise RuntimeError("Native program already running")
        try:
            if self.closed or self.poisoned:
                raise RuntimeError("Native program closed or poisoned")
            self.host_ms = self.reservation_ms = 0.0
            self.ticket = None
            self.plan.true_overrides = {}
            self.stats = self.fresh_stats()
            boundary = self.plan.begin_live(stream)
            started = perf_counter()
            # The next layer's pick read fences the previous B, so B needs no fence of its own.
            self.native.run(pipeline_b=True)
            elapsed_ms = (perf_counter() - started) * 1000
            if self.dirty:
                layers = sorted(self.dirty)
                write_device_regions(self.ttnn,
                    [self.plan.stages[layer]["host_output"] for layer in layers],
                    [self.zero_row] * len(layers),
                    [self.card0] * len(layers),
                    [0] * len(layers),
                    0,
                )
                self.dirty = set()
            output, stats = self.plan.finish_live(
                boundary=boundary,
                host_ms=self.host_ms,
                dispatch_ms=elapsed_ms,
                segment_completion_ms=elapsed_ms
                - self.stats["cpu_read_ms"]
                - self.stats["cpu_compute_ms"]
                - self.stats["cpu_write_ms"]
                - self.stats["cpu_load_ms"],
                reservation_ms=self.reservation_ms,
                already_completed=True,
            )
            stats.update(native_runner=True, native_runner_kind="cpu-miss-steps", native_hits=self.native.last_hits, native_miss_callbacks=self.native.last_miss_callbacks, **self.stats)
            return output, stats
        except BaseException as error:
            self.poisoned = True
            self.pager.abort_token(error)
            raise
        finally:
            self._lifecycle.release()
