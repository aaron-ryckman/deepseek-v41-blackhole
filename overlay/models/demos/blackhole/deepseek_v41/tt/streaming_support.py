"""Canonical full-store discovery and live streaming MoE construction."""

import hashlib
import json
import time
from pathlib import Path


def w2_bfp2_root(layer):
    """BFP2 down-projection overlay for early layers, or None."""
    import os

    if os.environ.get("QWEN38_DS41_EXPERT_W2") != "bf2" and os.environ.get("DS41_EXPERT_W2") != "bf2":
        return None
    until = int(os.environ.get("QWEN38_DS41_EXPERT_W2_UNTIL") or os.environ.get("DS41_EXPERT_W2_UNTIL") or "36")
    if layer >= until:
        return None
    root = os.environ.get("QWEN38_DS41_EXPERT_W2_ROOT") or os.environ.get("DS41_EXPERT_W2_ROOT")
    if not root:
        raise ValueError("W2 BFP2 overlay needs QWEN38_DS41_EXPERT_W2_ROOT")
    return root


def canonical_page_directories(root, layer, expected_identity, checkpoint):
    """Select exactly one complete 96-expert payload for each owner.

    Legacy partial manifests are ignored. Conflicting complete generations fail
    closed; the page reader additionally verifies every payload's SHA256.
    """
    selected = []
    for owner in range(4):
        matches = []
        for path in sorted((Path(root) / f"layer-{layer:02d}").glob(f"die-{owner}-*/manifest.json")):
            manifest = json.loads(path.read_text())
            identity = manifest.get("identity", {})
            if identity.get("slots") != list(range(owner * 96, (owner + 1) * 96)):
                continue
            if identity.get("layer") != layer or identity.get("die") != owner:
                continue
            if any(identity.get(key) != value for key, value in expected_identity.items()):
                continue
            shards = identity.get("checkpoint_shards")
            if not isinstance(shards, dict) or not shards:
                continue
            valid = True
            for name, metadata in shards.items():
                if Path(name).name != name:
                    raise ValueError("Invalid checkpoint shard name")
                stat = (Path(checkpoint) / name).stat()
                if metadata != dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns):
                    valid = False
                    break
            if valid:
                matches.append(path.parent)
        if len(matches) != 1:
            raise ValueError(
                f"Expected one complete canonical owner payload: layer={layer}, owner={owner}, matches={len(matches)}"
            )
        selected.append(matches[0])
    return selected


def routed_variant_spec(name):
    from ..bench.moe_fidelity import variants

    choices = dict(variants())
    if name not in choices:
        raise ValueError(f"Unknown routed fidelity variant: {name}")
    return dict(choices[name])


def routed_runtime_options(name):
    import ttnn

    return {
        key: (
            getattr(ttnn.MathFidelity, value)
            if key == "math_fidelity"
            else getattr(ttnn, value) if isinstance(value, str) else value
        )
        for key, value in ({"fp32_dest_acc_en": False} if name == "baseline" else routed_variant_spec(name)).items()
    }


# Known default converter whose numerical layout is retained by the current
# bf4 path. This admits existing immutable stores without misidentifying their
# converter as the current source. Packer/layout/checkpoint checks still apply.
_LEGACY_BF4_CONVERTER_SHA256 = "6188ea4cbcc5b8636ae051d1ff9060f83fb2943104b4eabe326032697bfe5a25"


def compatible_converter_identity(root, current, rounding):
    if rounding != "bf4":
        return current
    converters = set()
    for path in Path(root).glob("layer-*/die-*/manifest.json"):
        identity = json.loads(path.read_text()).get("identity", {})
        layer = identity.get("layer")
        owner = identity.get("die")
        if not isinstance(layer, int) or not 0 <= layer < 40 or not isinstance(owner, int) or not 0 <= owner < 4:
            continue
        if path.parent.parent.name != f"layer-{layer:02d}" or not path.parent.name.startswith(f"die-{owner}-"):
            continue
        if identity.get("slots") != list(range(owner * 96, (owner + 1) * 96)):
            continue
        if identity.get("weight_rounding", "bf4") != "bf4":
            raise ValueError("default store contains nondefault weight rounding")
        converters.add(identity.get("converter_sha256"))
    if converters == {_LEGACY_BF4_CONVERTER_SHA256}:
        return _LEGACY_BF4_CONVERTER_SHA256
    if converters and converters != {current}:
        raise ValueError("conflicting or unknown complete default store converters")
    return current


def compatible_encoder_identity(root, current, rounding):
    """Admit only qualified immutable encoder pairs without relabeling them.

    BFP4 outputs of the earlier converters and host encoder are byte identical.
    Their source hashes remain explicit, while all other identity fields retain
    their runtime checks. New formats always require the current encoder pair.
    """
    pairs = set()
    for path in Path(root).glob("layer-*/die-*/manifest.json"):
        identity = json.loads(path.read_text()).get("identity", {})
        layer, owner = identity.get("layer"), identity.get("die")
        if not isinstance(layer, int) or not 0 <= layer < 40 or not isinstance(owner, int) or not 0 <= owner < 4:
            continue
        if path.parent.parent.name != f"layer-{layer:02d}" or not path.parent.name.startswith(f"die-{owner}-"):
            continue
        if identity.get("slots") != list(range(owner * 96, (owner + 1) * 96)):
            continue
        if identity.get("weight_rounding", "bf4") != rounding:
            raise ValueError("page-store root contains different weight rounding")
        pairs.add((identity.get("converter_sha256"), identity.get("packer_sha256")))
    pair = (current["converter_sha256"], current["packer_sha256"])
    if not pairs or pairs == {pair}:
        return current
    legacy_packer = "9d36fd89e6c86ac9c7edc1ae678195425a5a0291a27702a26c001e11615aef28"
    known = set()
    if rounding in ("bf4", "bf4-dither", "bf4-diffuse"):
        known.add(("384df182f15aa21c8798f8360699a25c027df70af979c5533be1f887ec99abdb", legacy_packer))
    if rounding == "bf4":
        known.add((_LEGACY_BF4_CONVERTER_SHA256, legacy_packer))
    if len(pairs) != 1 or not pairs <= known:
        raise ValueError("conflicting or unknown complete page-store encoders")
    converter, packer = next(iter(pairs))
    return {**current, "converter_sha256": converter, "packer_sha256": packer}


def validate_bundled_rounding_helper(root):
    """Require the explicitly selected immutable helper recorded by a rounded store."""
    import os

    root = Path(root)
    marker = json.loads((root / "FULL-STORE-READY").read_text())
    filename, expected = marker.get("helper_file"), marker.get("helper_sha256")
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ValueError("rounded store has invalid bundled helper metadata")
    bundled = root / filename
    configured = os.environ.get("QWEN38_REFERENCE_BFP4_HELPER")
    if not configured or configured in ("0", "off", "none"):
        raise ValueError("rounded store requires its explicit bundled helper")
    selected = Path(configured)
    if selected.resolve() != bundled.resolve() or not bundled.is_file():
        raise ValueError("rounded store requires its explicit bundled helper")
    if not isinstance(expected, str) or hashlib.sha256(bundled.read_bytes()).hexdigest() != expected:
        raise ValueError("rounded store bundled helper hash mismatch")


def source_store_identity(weights, page_store_root):
    """Resolve the packer and runtime layout identity before any worker starts."""
    import ttnn.experimental.moe_compute_utils as utils

    from . import expert_store

    _, packer_hash = expert_store.host_packer(page_store_root)
    identity = dict(
        ring_size=8,
        index_sha256=hashlib.sha256((weights.directory / "model.safetensors.index.json").read_bytes()).hexdigest(),
        converter_sha256=hashlib.sha256(Path(expert_store.__file__).read_bytes()).hexdigest(),
        layout_sha256=hashlib.sha256(Path(utils.__file__).read_bytes()).hexdigest(),
        packer_sha256=packer_hash,
    )
    metadata = Path(page_store_root) / "weight-rounding.json"
    rounding = "bf4"
    if metadata.exists():
        rounding = json.loads(metadata.read_text())["weight_rounding"]
        if rounding not in expert_store.VARIANTS:
            raise ValueError("unknown page-store weight rounding")
        if rounding != "bf4":
            if rounding != "bf2":
                validate_bundled_rounding_helper(page_store_root)
            identity.update(expert_store.rounding_identity(rounding))
    return compatible_encoder_identity(page_store_root, identity, rounding)


PACKAGED_PLAN_SHA256 = "51228aae67cac510540b27b3ad17f7f8f53b70eacd33542ccbb09dd537b585ab"


def load_residency_seed_plan(root, profile, capacity):
    """Load the fixed startup order or rank experts from other prompts' routing traces."""
    capacities = [capacity] * 40 if type(capacity) is int else list(capacity)
    if type(profile) is not str or len(capacities) != 40 or any(
        type(slots) is not int or not 1 <= slots <= 96 for slots in capacities
    ):
        raise ValueError("Seed capacity must be an integer in 1..96, or one per layer")
    root = Path(root).resolve()
    seed_bytes = (root / "seeds.json").read_bytes()
    seeds = json.loads(seed_bytes)
    seed_hash = hashlib.sha256(seed_bytes).hexdigest()
    if isinstance(seeds, list):
        # The packaged list already has the exact slot order for one profile and layout.
        if profile != "code" or capacities != [13] * 36 + [96] * 4:
            raise ValueError("Precomputed plan requires the code profile and 13/96 slot capacity")
        if seed_hash != PACKAGED_PLAN_SHA256:
            raise ValueError("Precomputed startup plan checksum mismatch")
        result, inventory, mode = seeds, [], "precomputed"
    else:
        result, inventory = _rank_residency_seeds(root, seeds, profile, capacities)
        mode = "leave-one-prompt-out-frequency"
    contract = dict(
        mode=mode,
        root=str(root),
        profile=profile,
        excluded_profile=profile,
        capacity=capacity,
        layers=40,
        seed_sha256=seed_hash,
        frequency_inventory=inventory,
        plan_sha256=hashlib.sha256(json.dumps(result, separators=(",", ":")).encode()).hexdigest(),
        ordering="frequency descending then expert ID ascending; reversed for least-to-most recent insertion",
        excluded_profile_rows_used=False,
    )
    return result, contract


def _rank_residency_seeds(root, seeds, profile, capacities):
    from collections import Counter
    import io
    import numpy as np

    if (
        type(seeds) is not dict
        or len(seeds) != 12
        or profile not in seeds
        or any(type(name) is not str or not name or Path(name).name != name for name in seeds)
    ):
        raise ValueError("Seed inventory requires an explicit profile and twelve prompt names")
    original = seeds[profile]
    if (
        type(original) is not list
        or len(original) != 40
        or any(type(layer) is not list or len(layer) != 4 for layer in original)
        or any(
            type(owner) is not list
            or len(owner) != 32
            or len(set(owner)) != 32
            or any(type(e) is not int or not die * 96 <= e < (die + 1) * 96 for e in owner)
            for layer in original
            for die, owner in enumerate(layer)
        )
    ):
        raise ValueError("Seed inventory must contain canonical 40x4x32 owner IDs")
    counts = [Counter() for _ in range(40)]
    inventory = []
    for name in sorted(seeds):
        if name == profile:
            continue
        payload = (root.parent / "picks" / (name + ".npy")).read_bytes()
        trace = np.load(io.BytesIO(payload), allow_pickle=False)
        if (
            trace.ndim != 3
            or trace.shape[1:] != (40, 6)
            or not trace.shape[0]
            or not np.issubdtype(trace.dtype, np.integer)
            or trace.min() < 0
            or trace.max() >= 384
        ):
            raise ValueError("Seed frequency inventory requires integer token/layer/top-six rows")
        for layer in range(40):
            counts[layer].update(map(int, trace[:, layer].flat))
        inventory.append(dict(name=name, sha256=hashlib.sha256(payload).hexdigest(), rows=trace.shape[0]))
    result = []
    for layer in range(40):
        owners = []
        for die in range(4):
            ranked = sorted((e for e in counts[layer] if e // 96 == die), key=lambda e: (-counts[layer][e], e))
            if list(reversed(ranked[:32])) != original[layer][die]:
                raise ValueError("Seed original 32 differs from other-prompt frequency inventory")
            # A layer seeded beyond what the prompts saw takes the unseen experts last.
            ranked += [e for e in range(die * 96, (die + 1) * 96) if e not in counts[layer]]
            owners.append(list(reversed(ranked[: capacities[layer]])))
        result.append(owners)
    return result, inventory


def populate_startup_residency(backend, pager, seeds):
    """Fill verified physical slots before prefill; publish through the normal pager."""
    with pager._lock:
        capacity = len(backend.residency[0])
        if (
            len(seeds) != 4
            or any(len(owner) != capacity for owner in seeds)
            or any(
                len(set(owner)) != capacity
                or any(type(e) is not int or e // 96 != die or not 0 <= e < 384 for e in owner)
                for die, owner in enumerate(seeds)
            )
        ):
            raise ValueError("Startup seed geometry differs from physical owner slots")
        if backend._poisoned or pager._poisoned:
            raise RuntimeError("Cannot seed a poisoned backend")
        assignments = [
            (die, slot, expert, pager.loader(expert))
            for die, owner in enumerate(seeds)
            for slot, expert in enumerate(owner)
            if backend.residency[die][slot] != expert
        ]
        if assignments:
            try:
                pager.apply(assignments)
                if [list(owner) for owner in backend.residency] != seeds:
                    raise RuntimeError("Startup seed publication differs from physical slots")
            except BaseException:
                backend._poisoned = pager._poisoned = True
                backend._startup_seed_failed_pages = assignments
                raise
        pager.residency = [list(owner) for owner in seeds]
        pager._age = {expert: rank for owner in seeds for rank, expert in enumerate(owner, 1)}
        pager._clock, pager._required = capacity, set()
        return dict(
            inserted_pages=len(assignments),
            physical_counts=[len(owner) for owner in seeds],
            selectable_counts_at_startup=[len(owner) for owner in seeds],
            inactive_slots_at_startup=0,
            maximum_selectable_after_reserve=capacity - 1,
            lru_order="least popular seed LRU; most popular seed MRU; prompt prefill updates normally",
        )


def build_streaming_backend(
    weights,
    mesh,
    layer,
    page_store_root,
    *,
    routed_compute_options=None,
    shared_weight_dtype="bf8",
    serving_pieces=False,
    retain_source_pages=False,
    source_cache_bytes=0,
    source_cache_mode="auto",
    prepared_store=None,
    source_identity=None,
    expert_transfer="cq",
    table_publication="ttnn",
    residency_bias=0.0,
    zero_stall=False,
    expert_slots=32,
    startup_seed=None,
    startup_seed_contract=None,
    card_slices=None,
):
    """Allocate configurable slots per owner and attach the fail-closed LRU page policy."""
    import torch

    import ttnn

    from .moe_paging import ExpertPager, ExpertPageStore
    from .moe_streaming import DS41StreamingMoE, W2Bfp2Pages

    from .dma_safety import validate_serving_transfer

    validate_serving_transfer(
        expert_transfer, table_publication, source_cache_mode, source_cache_bytes, retain_source_pages
    )
    if shared_weight_dtype not in ("bf8", "bf16"):
        raise ValueError("Shared weight dtype must be bf8 or bf16")
    if type(expert_slots) is not int or not 1 <= expert_slots <= 96:
        raise ValueError("expert_slots must be in 1..96")
    startup_started = time.perf_counter()
    expected = source_identity if source_identity is not None else source_store_identity(weights, page_store_root)
    directories = canonical_page_directories(page_store_root, layer, expected, weights.directory)
    identity_ms = (time.perf_counter() - startup_started) * 1000
    store_started = time.perf_counter()
    if prepared_store is not None and retain_source_pages:
        if not isinstance(prepared_store, ExpertPageStore) or prepared_store._closed:
            raise ValueError("Prepared full source must own an open retained snapshot")
        contract = dict(
            layer=layer,
            ring_size=8,
            identity=dict(expected),
            directories=tuple(str(Path(directory).resolve()) for directory in directories),
        )
        if prepared_store.source_contract != contract:
            raise ValueError("Prepared full source admission identity or layer differs")
        if set(prepared_store._experts) != set(range(384)):
            raise ValueError("Prepared full source must retain all 384 experts")
    store = (
        prepared_store
        if prepared_store is not None
        else ExpertPageStore(
            directories,
            layer=layer,
            ring_size=8,
            expected_identity=expected,
            retain_experts=range(384) if retain_source_pages else None,
        )
    )
    if retain_source_pages:
        store.validate_full_snapshot(directories, ring_size=8)
    store_ms = (time.perf_counter() - store_started) * 1000
    store_timings = dict(store.open_timings_ms)
    print(
        "Model streaming store admission "
        + json.dumps(
            dict(
                layer=layer,
                elapsed_ms=store_ms,
                open_timings_ms=store_timings,
                retained_all=retain_source_pages,
                weight_rounding=expected.get("weight_rounding", "bf4"),
            )
        ),
        flush=True,
    )
    w2_overlay = w2_bfp2_root(layer)
    if w2_overlay:
        store = W2Bfp2Pages(store, w2_overlay, layer)
    if not retain_source_pages and source_cache_bytes:
        store = BoundedSourcePages(store, source_cache_bytes)
    initial = [[0] + [None] * (expert_slots - 1)] + [[None] * expert_slots for _ in range(3)]
    backend_started = time.perf_counter()
    backend = DS41StreamingMoE(
        mesh,
        layer,
        initial,
        checkpoint=str(weights.directory),
        rows=1,
        cache_root=str(page_store_root),
        weight_rounding=expected.get("weight_rounding", "bf4"),
        local_output=True,
        routed_compute_options=routed_compute_options,
        transfer=expert_transfer,
        table_publication=table_publication,
        dma_pinned_buffers=None,
        capacity=expert_slots,
        w2_overlay=w2_overlay,
    )
    backend_ms = (time.perf_counter() - backend_started) * 1000
    shared_override_started = time.perf_counter()
    if shared_weight_dtype == "bf16" and not getattr(backend, "shared_split", False):
        matrices = []
        for projection in ("w1", "w3", "w2"):
            value = weights.dense(f"layers.{layer}.ffn.shared_experts.{projection}.weight").T.contiguous().bfloat16()
            shards = torch.zeros((4, 1, *value.shape), dtype=torch.bfloat16)
            shards[layer % 4, 0] = value
            matrices.append(
                ttnn.from_torch(
                    shards,
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    device=mesh,
                    mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
                )
            )
        backend.shared = matrices
    shared_override_ms = (time.perf_counter() - shared_override_started) * 1000
    serving_started = time.perf_counter()
    if serving_pieces:
        from .moe_reduce import gather_reduce
        from .moe_router import DS41FusedRouter
        from .moe_shared import InterleavedSharedExpert
        from .moe_weighted_reduce import weighted_reduce

        backend.router = DS41FusedRouter.from_router(backend.router)
        backend.shared_expert = InterleavedSharedExpert(backend, fused_activation=True, projection_dtype="float32")
        backend.routed_reducer = weighted_reduce
        backend.reduce_fn = gather_reduce
    if getattr(backend, "shared_split", False):
        from .moe_shared import SplitSharedExpert

        backend.shared_expert = SplitSharedExpert(backend)
    from .serving_bias import install_serving_bias

    install_serving_bias(
        backend,
        None if residency_bias == 0 and not zero_stall else weights.tensor(f"layers.{layer}.ffn.gate.bias"),
        residency_bias,
        zero_stall=zero_stall,
    )
    serving_ms = (time.perf_counter() - serving_started) * 1000
    backend.variant_metadata = dict(
        routed_compute_options={key: str(value) for key, value in backend.routed_compute_options.items()},
        serving_pieces=serving_pieces,
        source_pages=(
            "all-384-retained"
            if retain_source_pages
            else "bounded-retained-file-fallback" if source_cache_bytes else "full-file-backed"
        ),
        source_cache_bytes_per_layer=source_cache_bytes,
        requested_source_cache_mode=source_cache_mode,
        shared_weight_dtype=shared_weight_dtype,
        expert_transfer=expert_transfer,
        table_publication=table_publication,
        dma_policy="copy-through-staging" if expert_transfer == "dma" else "command-queue",
        dma_pinned_buffers=None,
        capacity=expert_slots,
        foreground_table_publication=(
            "regions-then-ttnn-table+membership-refresh" if table_publication == "regions" else "ttnn+membership"
        ),
    )
    # Copy full collective rows into stable explicitly replicated storage.
    backend.replicated_input = ttnn.from_torch(
        torch.zeros((1, 1, 1, 5120), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    topology = backend.replicated_input.tensor_topology()
    backend.replicated_input_topology = ttnn.TensorTopology(
        topology.distribution_shape(), topology.placements(), topology.mesh_coords()
    )
    pager = ExpertPager.from_backend(
        backend,
        store,
        publish_membership=table_publication != "regions",
        refresh_membership=table_publication == "regions",
    )
    if card_slices is not None and expert_slots < 96:
        from .card_slices import SliceBank

        backend.slice_bank = SliceBank(mesh, layer, card_slices)
        backend.slice_bank.load()
        backend.slice_bank.publish(backend.slot_ids)
        ttnn.synchronize_device(mesh)
    seed_started = time.perf_counter()
    if startup_seed is not None:
        seeded = populate_startup_residency(backend, pager, startup_seed)
        backend.startup_seed_metadata = dict(startup_seed_contract or {}, zero_stall_requested=zero_stall, **seeded)
        backend.variant_metadata["startup_residency"] = backend.startup_seed_metadata
    else:
        backend.startup_seed_metadata = None
    seed_ms = (time.perf_counter() - seed_started) * 1000
    backend.startup_timings_ms = dict(
        identity_and_discovery=identity_ms,
        store_admission=store_ms,
        prepared_store_reused=prepared_store is not None,
        store_open_details=store_timings,
        backend_construction=backend_ms,
        startup_residency=seed_ms,
        optional_bf16_shared_override=shared_override_ms,
        serving_component_setup=serving_ms,
        total=(time.perf_counter() - startup_started) * 1000,
    )
    print(
        "Model streaming backend startup "
        + json.dumps(
            dict(
                layer=layer,
                timings_ms=backend.startup_timings_ms,
                scope="host elapsed; backend construction includes router, slots, seed upload and shared weight dequantization/upload; no added device fences",
            )
        ),
        flush=True,
    )
    return backend, pager


def validate_headroom_bytes(value):
    if type(value) is not int or value <= 0:
        raise ValueError("Source headroom must be a positive integer byte count")
    return value


def retained_store_preflight(
    root,
    *,
    available_bytes=None,
    headroom_bytes=32 * 1024**3,
    fallback_budget_bytes=None,
    mode="auto",
    include_payload_bound=False,
):
    """Check the entire immutable source snapshot once, before retaining any layer."""
    validate_headroom_bytes(headroom_bytes)
    if mode not in ("auto", "bounded", "full"):
        raise ValueError("Source cache mode must be auto, bounded or full")
    total = 0
    largest_payload = 0
    owners = set()
    for path in Path(root).glob("layer-*/die-*/manifest.json"):
        manifest = json.loads(path.read_text())
        identity = manifest.get("identity", {})
        owner, layer = identity.get("die"), identity.get("layer")
        if owner not in range(4) or layer not in range(40):
            continue
        if identity.get("slots") != list(range(owner * 96, (owner + 1) * 96)):
            continue
        if (layer, owner) in owners:
            raise ValueError("Ambiguous complete source snapshot")
        owners.add((layer, owner))
        total += sum(metadata["bytes"] for metadata in manifest["payloads"].values())
        largest_payload = max(largest_payload, *(metadata["bytes"] for metadata in manifest["payloads"].values()))
    if len(owners) != 160:
        raise ValueError("Retained source snapshot requires all 40 layers and four owners")
    if available_bytes is None:
        fields = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines())
        available_bytes = int(fields["MemAvailable"].split()[0]) * 1024
    full = available_bytes >= total + headroom_bytes
    if mode == "full" and not full:
        raise MemoryError(
            f"Insufficient available host memory for complete retained source snapshot: source_bytes={total} available_bytes={available_bytes} headroom_bytes={headroom_bytes} required_bytes={total + headroom_bytes}"
        )
    if mode == "bounded":
        if fallback_budget_bytes is None:
            raise ValueError("Bounded source cache mode requires a byte budget")
        full = False
    result = dict(source_bytes=total, available_bytes=available_bytes, headroom_bytes=headroom_bytes)
    if include_payload_bound:
        result["largest_payload_bytes"] = largest_payload
    if fallback_budget_bytes is None:
        if not full:
            raise MemoryError(
                f"Insufficient available host memory for complete retained source snapshot: source_bytes={total} available_bytes={available_bytes} headroom_bytes={headroom_bytes} required_bytes={total + headroom_bytes}"
            )
        return result
    if not isinstance(fallback_budget_bytes, int) or fallback_budget_bytes < 0:
        raise ValueError("Source cache budget must be a nonnegative byte count")
    if not full and available_bytes < fallback_budget_bytes + headroom_bytes:
        raise MemoryError("Insufficient available host memory for bounded source cache and headroom")
    return dict(
        result,
        source_mode="all-384-retained" if full else "bounded-retained-file-fallback",
        requested_mode=mode,
        cache_budget_bytes=total if full else fallback_budget_bytes,
    )


class BoundedSourcePages:
    """Immutable byte-bounded LRU over a complete identity-verified file store."""

    def __init__(self, loader, budget_bytes):
        from collections import OrderedDict

        if not isinstance(budget_bytes, int) or budget_bytes < 0:
            raise ValueError("Source cache budget must be a nonnegative byte count")
        self.loader, self.budget_bytes = loader, budget_bytes
        self.pages = OrderedDict()
        self.resident_bytes = 0
        self.hits = self.misses = self.evictions = 0
        self.last_load_timings_ms = {}
        self.closed = False

    def close(self):
        if not self.closed:
            self.closed = True
            self.pages.clear()
            self.resident_bytes = 0
            closer = getattr(self.loader, "close", None)
            if closer is not None:
                closer()

    def __call__(self, expert):
        if self.closed:
            raise ValueError("Source page cache is closed")
        if expert in self.pages:
            self.hits += 1
            pages = self.pages.pop(expert)
            self.pages[expert] = pages
            self.last_load_timings_ms = dict(page_read=0.0, host_copy=0.0, digest_validation=0.0)
            return pages.copy()
        self.misses += 1
        loaded = self.loader(expert)
        self.last_load_timings_ms = dict(getattr(self.loader, "last_load_timings_ms", {}))
        pages = {name: bytes(value) for name, value in loaded.items()}
        size = sum(len(value) for value in pages.values())
        if size <= self.budget_bytes:
            while self.resident_bytes + size > self.budget_bytes:
                _, evicted = self.pages.popitem(last=False)
                self.resident_bytes -= sum(len(value) for value in evicted.values())
                self.evictions += 1
            self.pages[expert] = pages
            self.resident_bytes += size
        return pages.copy()


def close_prepared_stores(stores):
    """Release every unique CPU owner after failed model construction."""
    seen = set()
    for store in stores.values():
        if id(store) in seen:
            continue
        seen.add(id(store))
        try:
            store.close()
        except BaseException:
            pass  # Preserve the original construction failure and continue cleanup.
    stores.clear()


def parallel_retained_preflight(root, workers, *, available_bytes=None, headroom_bytes=32 * 1024**3):
    """Bound simultaneous read/join copies inside the existing full-RAM reserve."""
    if type(workers) is not int or not 2 <= workers <= 4:
        raise ValueError("Parallel full snapshots require two to four workers")
    plan = retained_store_preflight(
        root, available_bytes=available_bytes, headroom_bytes=headroom_bytes, mode="full", include_payload_bound=True
    )
    # read_at retains chunk bytes while joining; the final expert bytes are
    # already included in source_bytes. Include a verification read chunk.
    transient = workers * (2 * plan["largest_payload_bytes"] + 1024**2)
    if transient > plan["headroom_bytes"]:
        raise MemoryError("Parallel full snapshot transient copies exceed reserved headroom")
    return dict(plan, workers=workers, transient_bytes=transient)


def prepare_file_source_stores(
    weights, root, n_layers, workers, *, retain_experts=None, available_bytes=None, headroom_bytes=32 * 1024**3
):
    """Verify every payload exactly once using CPU-only bounded file workers."""
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from .moe_paging import ExpertPageStore

    if not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= 16:
        raise ValueError("Source verification workers must be an integer in 1..16")
    validate_headroom_bytes(headroom_bytes)
    if retain_experts is not None:
        retain_experts = frozenset(retain_experts)
        if retain_experts != frozenset(range(384)):
            raise ValueError("Parallel full snapshots require all 384 experts")
        parallel_retained_preflight(root, workers, available_bytes=available_bytes, headroom_bytes=headroom_bytes)
    expected = source_store_identity(weights, root)
    directories = {
        layer: canonical_page_directories(root, layer, expected, weights.directory) for layer in range(n_layers)
    }
    started = time.perf_counter()

    def verify(layer):
        layer_started = time.perf_counter()
        store = ExpertPageStore(
            directories[layer],
            layer=layer,
            ring_size=8,
            expected_identity=expected,
            **({"retain_experts": retain_experts} if retain_experts is not None else {}),
        )
        store.admission_elapsed_ms = (time.perf_counter() - layer_started) * 1000
        return store

    stores = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="source-verify") as executor:
        futures = {executor.submit(verify, layer): layer for layer in range(n_layers)}
        try:
            for future in as_completed(futures):
                stores[futures[future]] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            # Running workers may already own verified file descriptors. Wait
            # for them and close every successful result before propagating.
            for future in futures:
                if future.cancelled():
                    continue
                try:
                    opened = future.result()
                except BaseException:
                    continue
                try:
                    opened.close()
                except BaseException:
                    pass  # Attempt every completed owner and preserve the admission failure.
            raise
    print(
        "Model parallel source admission "
        + json.dumps(
            dict(
                workers=workers,
                layers=n_layers,
                elapsed_ms=(time.perf_counter() - started) * 1000,
                per_layer={
                    layer: dict(elapsed_ms=store.admission_elapsed_ms, open_timings_ms=store.open_timings_ms)
                    for layer, store in sorted(stores.items())
                },
                scope="all manifests validated before device construction; payloads use full SHA or matching stable-file stamps; CPU source workers only; full snapshots explicitly selected",
            )
        ),
        flush=True,
    )
    return expected, stores
