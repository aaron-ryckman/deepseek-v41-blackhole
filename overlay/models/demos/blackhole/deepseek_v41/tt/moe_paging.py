# SPDX-License-Identifier: Apache-2.0
"""Device-free, fail-closed per-layer expert residency policy.

The writer receives a whole batch of (owner, slot, expert, pages) assignments.
It must finish payload writes before publishing their routing entries and must
invalidate overwritten entries before touching their payloads. Never execute a
trace concurrently with a residency transaction. After any failed device write,
callers must stop replaying captured traces and rebuild verified residency;
direct native trace execution bypasses Python poison checks.
"""

from dataclasses import dataclass
from numbers import Integral
from threading import RLock
from time import perf_counter


@dataclass(frozen=True)
class FrozenBankPage:
    """A canonical expert descriptor over an immutable admitted bank snapshot."""

    snapshot: bytes
    slots: tuple
    slot: int
    banks: int
    run: int
    projection: str

    def segments(self, *, projection, expert):
        if (
            type(self.snapshot) is not bytes
            or type(self.slots) is not tuple
            or not self.slots
            or any(type(v) is not int for v in self.slots)
            or len(set(self.slots)) != len(self.slots)
            or type(self.slot) is not int
            or not 0 <= self.slot < len(self.slots)
            or type(self.banks) is not int
            or self.banks <= 0
            or type(self.run) is not int
            or self.run <= 0
            or self.projection != projection
            or projection not in ("w0_w1", "w2")
            or self.slots[self.slot] != expert
            or len(self.snapshot) != self.banks * len(self.slots) * self.run
        ):
            raise ValueError("Noncanonical immutable expert bank descriptor")
        view = memoryview(self.snapshot)
        return tuple(
            view[(bank * len(self.slots) + self.slot) * self.run : (bank * len(self.slots) + self.slot + 1) * self.run]
            for bank in range(self.banks)
        )


def expert_page_segments(page, ranges, *, projection, expert):
    """Normalize legacy contiguous pages and retained views before any write."""
    sizes = tuple(size for _, size in ranges)
    if type(page) is FrozenBankPage:
        parts = page.segments(projection=projection, expert=expert)
        if len(parts) != len(sizes) or any(len(part) != size for part, size in zip(parts, sizes)):
            raise ValueError("Incorrect expert bank geometry")
        return parts
    view = memoryview(page)
    if not view.c_contiguous or view.nbytes != sum(sizes):
        raise ValueError("incorrect expert page byte count")
    view = view.cast("B")
    cursor, parts = 0, []
    for size in sizes:
        parts.append(view[cursor : cursor + size])
        cursor += size
    return tuple(parts)


def _flatten(values):
    if hasattr(values, "tolist"):
        values = values.tolist()
    if isinstance(values, (list, tuple)):
        for value in values:
            yield from _flatten(value)
    else:
        yield values


class ExpertPager:
    """One instance per layer; preserve required hits and evict other slots by LRU."""

    def __init__(self, residency, loader, apply):
        if len(residency) != 4:
            raise ValueError("expected four expert owners")
        self.residency = [
            [None if isinstance(e, Integral) and not isinstance(e, bool) and e == -1 else e for e in owner]
            for owner in residency
        ]
        seen = set()
        for die, owner in enumerate(self.residency):
            if len(owner) > 96:
                raise ValueError("at most 96 slots per owner")
            for expert in owner:
                if expert is None:
                    continue
                if (
                    not isinstance(expert, Integral)
                    or isinstance(expert, bool)
                    or not 0 <= expert < 384
                    or expert // 96 != die
                    or expert in seen
                ):
                    raise ValueError("invalid or duplicate expert residency")
                seen.add(expert)
        self.loader, self.apply = loader, apply
        self._age = {e: 0 for e in seen}
        self._clock = 0
        self._required = set()
        self._poisoned = False
        self._lock = RLock()

    @property
    def poisoned(self):
        """A failed device transaction forbids replay until verified reconstruction."""
        with self._lock:
            return self._poisoned

    @classmethod
    def from_backend(cls, backend, loader, *, publish_membership=True, transfer=None, refresh_membership=False):
        """Adapt synchronous streaming writes; no device discovery occurs here.

        publish_membership=False is for host-admitted unguarded bodies only. The
        backend rejects guarded combine until refresh_membership completes.
        """

        if refresh_membership and (publish_membership or not callable(getattr(backend, "refresh_membership", None))):
            raise ValueError("Membership refresh requires table-only writes and a refresh-capable backend")
        if transfer not in (None, "cq", "dma"):
            raise ValueError("transfer must be cq or dma")
        if transfer == "dma" and not hasattr(backend, "set_slots"):
            raise ValueError("DMA paging requires a batched backend")

        def apply(assignments):
            if hasattr(backend, "set_slots"):
                options = {"transfer": transfer} if transfer is not None else {}
                if publish_membership:
                    backend.set_slots(assignments, **options)
                else:
                    backend.set_slots(assignments, publish_membership=False, **options)
            else:
                if not publish_membership:
                    raise ValueError("table-only paging requires a batched backend")
                for die, slot, expert, pages in assignments:
                    backend.set_slot(die, slot, expert, pages)

            if refresh_membership:
                backend.refresh_membership()

        return cls(backend.residency, loader, apply)

    def ensure_resident(self, picks):
        """Ensure the entire coherent pick group fits; return (unique misses, ms).

        Read all sources before mutating device state. A write/publication failure
        poisons this policy because the device may have accepted part of a batch.
        Rebuild it from a verified backend state before attempting another replay.
        Captured native traces bypass this guard: callers must stop those too.
        Planning, source reads, submission, and LRU commit are serialized together.
        """
        with self._lock:
            if self._poisoned:
                raise RuntimeError("residency policy poisoned by failed device transaction")
            started = perf_counter()
            required = set()
            for expert in _flatten(picks):
                if not isinstance(expert, Integral) or isinstance(expert, bool) or not 0 <= expert < 384:
                    raise ValueError("picks must be integer expert ids in [0, 384)")
                required.add(int(expert))
            if required.issubset(self._age):
                self._required = set(required)
                validated_at = perf_counter()
                self._clock += 1
                for expert in required:
                    self._age[expert] = self._clock
                finished = perf_counter()
                self.last_timings_ms = {
                    "planning": (validated_at - started) * 1000,
                    "page_lookup": 0.0,
                    "apply": 0.0,
                    "commit": (finished - validated_at) * 1000,
                    "total": (finished - started) * 1000,
                }
                return 0, self.last_timings_ms["total"]
            planned = [owner.copy() for owner in self.residency]
            assignments = []
            for die, owner in enumerate(planned):
                active = {e for e in required if e // 96 == die}
                if len(active) > len(owner):
                    raise ValueError(f"owner {die} active picks exceed slot capacity")
                missing = sorted(active - set(owner))
                available = sorted(
                    (slot for slot, expert in enumerate(owner) if expert not in active),
                    key=lambda slot: (-1 if owner[slot] is None else self._age[owner[slot]], slot),
                )
                for expert, slot in zip(missing, available):
                    owner[slot] = expert
                    assignments.append((die, slot, expert))
            planned_at = perf_counter()
            loaded = [(die, slot, expert, self.loader(expert)) for die, slot, expert in assignments]
            loaded_at = perf_counter()
            if loaded:
                try:
                    self.apply(loaded)
                except BaseException:
                    self._poisoned = True
                    raise
            applied_at = perf_counter()
            self.residency = planned
            self._required = set(required)
            self._clock += 1
            self._age = {e: self._age.get(e, self._clock) for owner in planned for e in owner if e is not None}
            for expert in required:
                self._age[expert] = self._clock
            finished = perf_counter()
            self.last_timings_ms = {
                "planning": (planned_at - started) * 1000,
                "page_lookup": (loaded_at - planned_at) * 1000,
                "apply": (applied_at - loaded_at) * 1000,
                "commit": (finished - applied_at) * 1000,
                "total": (finished - started) * 1000,
            }
            return len(assignments), self.last_timings_ms["total"]


def _expert_page_geometry(metadata, *, ring_size, slot_count):
    """Validate the admitted packed projection and return its bank run size."""
    shape = metadata["shape"]
    if (
        len(shape) != 6
        or shape[:3] != [ring_size, 1, slot_count]
        or any(not isinstance(n, int) or n <= 0 for n in shape)
        or shape[-1] % 32
        or shape[-2] % 32
    ):
        raise ValueError("invalid expert page geometry")
    tile_bytes = metadata.get("tile_bytes", 576)
    if tile_bytes not in (320, 576):
        raise ValueError("unsupported expert tile size")
    return tile_bytes, shape[3] * (shape[4] // 32) * (shape[5] // 32) * tile_bytes


class ExpertPageStore:
    """Read executable ring-layout pages from explicit canonical cache manifests.

    Ordinary tiled projection caches are deliberately not accepted. Each selected
    manifest must match the layer and ring topology of its destination allocation.
    Retained admission reads and hashes each payload once, keeping immutable
    bank-major snapshots. Retained misses never consult the source file. Changed
    files require reopening the snapshot; corruption then fails admission.
    retain_experts opts into bounded host snapshots; omitted keeps guarded
    file-backed descriptors. Validated manifest bytes bind optional local stamps.
    digest_validation measures verification admission including stamp lookup;
    bytes_hashed distinguishes a full SHA pass from a metadata-only cache hit.
    """

    # A stopping server clears this: freeing the retained store takes over 30 seconds
    # and process exit does it anyway, after the mesh has closed.
    release_on_close = True

    def __init__(self, directories, *, layer, ring_size, expected_identity=None, retain_experts=None):
        import hashlib
        import json
        import os
        from .page_verification import verify_source
        from pathlib import Path

        directories = tuple(Path(directory).resolve() for directory in directories)
        self.source_contract = dict(
            layer=layer,
            ring_size=ring_size,
            identity=dict(expected_identity or {}),
            directories=tuple(str(directory) for directory in directories),
        )
        self._experts = {}
        self.weight_formats = {}
        self._snapshots = {}
        self._snapshot_manifests = {}
        self._verified_sources = []
        self._closed = False
        opened_at = perf_counter()
        cache_enabled = os.environ.get("DS41_PAGE_VERIFY_CACHE", "on").lower() != "off"
        seen = set()
        retained = None if retain_experts is None else set(retain_experts)
        full_views = retained == set(range(384))
        self.open_timings_ms = {
            "read": 0.0,
            "digest_validation": 0.0,
            "snapshot_copy": 0.0,
            "cache_hits": 0,
            "bytes_hashed": 0,
            "verified_payloads": 0,
            "open_ms": 0.0,
        }
        try:
            for directory in directories:
                directory = Path(directory)
                manifest_bytes = (directory / "manifest.json").read_bytes()
                manifest = json.loads(manifest_bytes)
                if full_views:
                    self._snapshot_manifests[str(directory)] = manifest_bytes
                identity = manifest["identity"]
                if expected_identity and any(identity.get(key) != value for key, value in expected_identity.items()):
                    raise ValueError("expert cache source identity mismatch")
                if manifest["format_version"] != 1 or identity["layer"] != layer:
                    raise ValueError("expert cache format or layer mismatch")
                if identity["ring_size"] != ring_size:
                    raise ValueError("expert cache ring mismatch")
                slots = identity["slots"]
                entries = {}
                if set(manifest["payloads"]) != {"w0_w1", "w2"}:
                    raise ValueError("expected executable expert projections")
                for name, metadata in manifest["payloads"].items():
                    tile_bytes, run = _expert_page_geometry(metadata, ring_size=ring_size, slot_count=len(slots))
                    if name in self.weight_formats and self.weight_formats[name] != tile_bytes:
                        raise ValueError("inconsistent expert projection formats")
                    self.weight_formats[name] = tile_bytes
                    path = directory / f"{name}.bin"
                    expected = ring_size * len(slots) * run
                    if metadata["bytes"] != expected or path.stat().st_size != expected:
                        raise ValueError("expert cache payload length mismatch")
                    started = perf_counter()
                    source = verify_source(
                        path,
                        expected_size=expected,
                        expected_sha256=metadata["sha256"],
                        identity={
                            "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
                            "expected_identity": expected_identity,
                            "layer": layer,
                            "ring_size": ring_size,
                        },
                        stamp_directory=directory / ".verified" if cache_enabled else None,
                    )
                    self._verified_sources.append(source)
                    self.open_timings_ms["cache_hits"] += int(source.cache_hit)
                    self.open_timings_ms["bytes_hashed"] += source.bytes_hashed
                    self.open_timings_ms["verified_payloads"] += 1
                    self.open_timings_ms["digest_validation"] += (perf_counter() - started) * 1000
                    if retained is None:
                        entries[name] = (source, run, len(slots))
                        continue
                    started = perf_counter()
                    payload = source.read_snapshot(0, expected)
                    self.open_timings_ms["read"] += (perf_counter() - started) * 1000
                    source.close()
                    self._verified_sources.remove(source)
                    started = perf_counter()
                    if full_views:
                        self._snapshots[(str(directory), name)] = payload
                        entries[name] = {
                            expert: FrozenBankPage(payload, tuple(slots), slot, ring_size, run, name)
                            for slot, expert in enumerate(slots)
                        }
                    else:
                        payload_view = memoryview(payload)
                        entries[name] = {
                            expert: b"".join(
                                payload_view[(bank * len(slots) + slot) * run : (bank * len(slots) + slot + 1) * run]
                                for bank in range(ring_size)
                            )
                            for slot, expert in enumerate(slots)
                            if expert in retained
                        }
                        del payload_view
                    self.open_timings_ms["snapshot_copy"] += (perf_counter() - started) * 1000
                    del payload
                for slot, expert in enumerate(slots):
                    if not isinstance(expert, int) or not 0 <= expert < 384 or expert // 96 != identity["die"]:
                        raise ValueError("expert cache owner mismatch")
                    if expert in seen:
                        raise ValueError("ambiguous duplicate cached expert")
                    seen.add(expert)
                    if retained is None:
                        self._experts[expert] = (slot, ring_size, entries)
                    elif expert in retained:
                        self._experts[expert] = {name: pages[expert] for name, pages in entries.items()}

        except BaseException:
            self.close()
            raise
        finally:
            self.open_timings_ms["open_ms"] = (perf_counter() - opened_at) * 1000

    def validate_full_snapshot(self, directories, *, ring_size):
        """Prove complete canonical immutable backing, not merely a retained label."""
        import json
        from pathlib import Path

        if self._closed or set(self._experts) != set(range(384)):
            raise ValueError("Prepared full source must retain all 384 experts")
        expected_keys, covered, roots = set(), set(), set()
        for directory in directories:
            directory = Path(directory).resolve()
            manifest_bytes = (directory / "manifest.json").read_bytes()
            if self._snapshot_manifests.get(str(directory)) != manifest_bytes:
                raise ValueError("Prepared full source manifest differs or file-backed entries supplied")
            manifest = json.loads(manifest_bytes)
            slots = tuple(manifest["identity"]["slots"])
            owner = manifest["identity"]["die"]
            if (
                slots != tuple(range(owner * 96, (owner + 1) * 96))
                or manifest["identity"]["ring_size"] != ring_size
                or set(manifest["payloads"]) != {"w0_w1", "w2"}
            ):
                raise ValueError("Prepared full source has noncanonical owner geometry")
            for name, metadata in manifest["payloads"].items():
                tile_bytes, run = _expert_page_geometry(metadata, ring_size=ring_size, slot_count=len(slots))
                if self.weight_formats.get(name) != tile_bytes:
                    raise ValueError("Prepared full source projection format differs")
                key = (str(directory), name)
                expected_keys.add(key)
                snapshot = self._snapshots.get(key)
                if type(snapshot) is not bytes or len(snapshot) != metadata["bytes"]:
                    raise ValueError("Prepared full source immutable byte count differs")
                if id(snapshot) in roots:
                    raise ValueError("Prepared full source aliases distinct payload roots")
                roots.add(id(snapshot))
                for slot, expert in enumerate(slots):
                    pages = self._experts.get(expert)
                    if type(pages) is not dict or set(pages) != {"w0_w1", "w2"}:
                        raise ValueError("Prepared full source projections differ")
                    page = pages[name]
                    if (
                        type(page) is not FrozenBankPage
                        or page.snapshot is not snapshot
                        or page.slots != slots
                        or page.slot != slot
                        or page.banks != ring_size
                        or page.run != run
                        or page.projection != name
                    ):
                        raise ValueError("Prepared full source byte count or bank coverage differs")
                    page.segments(projection=name, expert=expert)
                    if (expert, name) in covered:
                        raise ValueError("Prepared full source repeats expert bank coverage")
                    covered.add((expert, name))
        if expected_keys != set(self._snapshots) or len(covered) != 384 * 2:
            raise ValueError("Prepared full source snapshot inventory differs")

    def close(self):
        self._closed = True
        if not self.release_on_close:
            return
        failure = None
        for source in self._verified_sources:
            try:
                source.close()
            except BaseException as error:
                if failure is None:
                    failure = error
        self._verified_sources.clear()
        self._experts.clear()
        getattr(self, "_snapshots", {}).clear()
        getattr(self, "_snapshot_manifests", {}).clear()
        if failure is not None:
            raise failure

    def __enter__(self):
        if self._closed:
            raise ValueError("Expert page store is closed")
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        if hasattr(self, "_verified_sources"):
            self.close()

    def __call__(self, expert):
        # Return a fresh dictionary, retaining immutable validated byte objects.
        # Source mutation/replacement after admission cannot change these pages.
        if self._closed:
            raise ValueError("Expert page store is closed")
        entry = self._experts[expert]
        self.last_load_timings_ms = {"page_read": 0.0, "host_copy": 0.0, "digest_validation": 0.0}
        if isinstance(entry, dict):
            return entry.copy()
        slot, banks, entries = entry
        pages = {}
        for name, (source, run, slots) in entries.items():
            parts = []
            started = perf_counter()
            for bank in range(banks):
                parts.append(source.read_at((bank * slots + slot) * run, run))
            self.last_load_timings_ms["page_read"] += (perf_counter() - started) * 1000
            started = perf_counter()
            pages[name] = b"".join(parts)
            self.last_load_timings_ms["host_copy"] += (perf_counter() - started) * 1000
        return pages
