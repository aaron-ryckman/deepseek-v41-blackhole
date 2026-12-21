"""Four-device model construction, persistent decode buffers and trace execution."""

from contextlib import nullcontext

import dataclasses
import json
import os
import time
from pathlib import Path

import torch

from ..config import Config
from ..weights import Weights, load_dump, pcc
from .attention import WindowAttention
from .embedding import Embedding
from .engram import Engram, EngramRowPrefetch, EngramRows
from .head import Head
from .model import Block, DecodeModel, DumpFFN


def _copy_router_outputs(router, destinations):
    """Retain router outputs in preallocated buffers, including six-pick aliases."""
    import ttnn

    topk_aliases_picks = getattr(router, "_topk", None) is router._picks
    for name, destination in destinations.items():
        ttnn.copy(getattr(router, name), destination)
        setattr(router, name, destination)
    if topk_aliases_picks:
        router._topk = router._picks


def logits_metrics(actual, expected):
    actual, expected = actual.float().reshape(-1), expected.float().reshape(-1)
    if actual.shape != expected.shape:
        raise ValueError("Logit shape mismatch")
    finite = bool(torch.isfinite(actual).all() and torch.isfinite(expected).all())
    reference_logp, actual_logp = expected.log_softmax(-1), actual.log_softmax(-1)
    return dict(
        pcc=pcc(actual, expected),
        argmax=int(actual.argmax()),
        reference_argmax=int(expected.argmax()),
        token_equal=bool(actual.argmax() == expected.argmax()),
        reference_to_actual_kld=float((reference_logp.exp() * (reference_logp - actual_logp)).sum()),
        finite=finite,
    )


def layer_metrics(actual, expected, *, layer, row):
    """Diagnostic measures preserve shape checks and expose scale drift too."""
    correlation = pcc(actual, expected)
    difference = actual.float() - expected.float()
    return dict(
        layer=layer,
        row=row,
        pcc=correlation,
        rmse=float(difference.square().mean().sqrt()),
        max_abs_error=float(difference.abs().max()),
        finite=bool(torch.isfinite(actual).all()),
    )


def oracle_residency(dump_directory, n_layers=40):
    """Union every real prefill/decode route, retaining global owner-die ids."""
    resident = [set() for _ in range(n_layers)]
    for phase in ["prefill"] + [f"decode-{i:03d}" for i in range(1, 9)]:
        for layer in range(n_layers):
            dump = load_dump(dump_directory, phase, layer)
            if "gate_picks" not in dump:
                raise ValueError(f"Missing gate picks: phase={phase}, layer={layer}")
            picks = dump["gate_picks"]
            if (
                not isinstance(picks, torch.Tensor)
                or picks.ndim != 2
                or picks.shape[-1] != 6
                or picks.shape[0] < 1
                or picks.dtype not in (torch.int32, torch.int64)
                or bool(torch.any((picks < 0) | (picks >= 384)))
            ):
                raise ValueError(f"Invalid gate picks: phase={phase}, layer={layer}")
            resident[layer].update(picks.flatten().tolist())
    return [tuple(tuple(eid for eid in sorted(ids) if eid // 96 == die) for die in range(4)) for ids in resident]


class MoEFFN:
    """Adapt DS41MoE to Block's callable contract without hiding route misses."""

    def __init__(self, backend):
        self.backend = backend

    def __call__(self, x, *, trace_safe=False):
        try:
            try:
                return self.backend.forward(x, trace_safe=trace_safe)
            except RuntimeError as error:
                contextual = self.route_error_context(error)
                if contextual is not None:
                    raise contextual from error
                raise
        finally:
            # The backend uses this sum only to poison missing-route outputs
            # within forward. Keeping it afterward would pin capture workspace
            # across subsequent traces. Route validation reads router picks.
            self.backend._covered_pick_count = None

    def route_error_context(self, error):
        if str(error).startswith("oracle residency miss:"):
            return RuntimeError(f"MoE layer={self.backend.layer_id}: {error}")
        return None

    def validate_routes(self):
        try:
            return self.backend.validate_routes()
        except RuntimeError as error:
            contextual = self.route_error_context(error)
            if contextual is not None:
                raise contextual from error
            raise


class StreamingFFN(MoEFFN):
    """Two-phase live admission; fixed warm traces validate routes externally."""

    def __init__(self, backend, pager, *, input_quantization=False):
        super().__init__(backend)
        self.input_quantization = input_quantization
        self.pager = pager
        self.last_picks = None
        self.last_stats = {}

    def route_and_admit(self, x):
        """Read live router picks, page them, then explicitly prove residency."""
        started = time.perf_counter()
        weights, picks = self.backend.router.forward(x)
        actual_picks = self.backend.router.route_readback()
        route_ms = (time.perf_counter() - started) * 1000
        misses, page_ms = self.pager.ensure_resident(actual_picks)
        self.last_picks = self.validate_routes()
        self.last_stats = dict(misses=misses, paging_ms=page_ms, route_boundary_ms=route_ms)
        return weights, picks

    def __call__(self, x, *, trace_safe=False):
        import ttnn

        # Preserve each coordinate's full row in a stable replicated destination,
        # allocated before capture. Collective placement metadata can be sharded.
        ttnn.copy(x, self.backend.replicated_input)
        # Generic operation finalization propagates the source placements even
        # for preallocated copy outputs. Restore this destination's full-row
        # contract after copying the identical post-collective coordinate rows.
        self.backend.replicated_input.update_tensor_topology(self.backend.replicated_input_topology)
        x = self.backend.replicated_input
        if trace_safe and not self.input_quantization:
            return super().__call__(x, trace_safe=True)
        try:
            with self.backend._lock:
                weights, picks = self.backend.router.forward(x) if trace_safe else self.route_and_admit(x)
                expert_input = x
                if self.input_quantization:
                    from .attention import quantize_activation

                    # Route the original activation; only W1/W3 expert inputs
                    # share this single block-32 FP8 emulation. Hidden values
                    # and routing coefficient application retain their paths.
                    expert_input = quantize_activation(x)
                routed = self.backend.routed(expert_input, weights, picks)
                shared = self.backend.shared_expert(expert_input)
                return self.backend.combine(ttnn.add(ttnn.typecast(routed, ttnn.float32), shared))
        finally:
            self.backend._covered_pick_count = None


def print_memory_snapshot(mesh, label):
    import ttnn

    view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
    fields = (
        "num_banks",
        "total_bytes_per_bank",
        "total_bytes_allocated_per_bank",
        "total_bytes_free_per_bank",
        "largest_contiguous_bytes_free_per_bank",
    )
    result = {name: int(getattr(view, name)) for name in fields}
    result.update(
        label=label,
        bytes_allocated_per_device=result["num_banks"] * result["total_bytes_allocated_per_bank"],
        bytes_free_per_device=result["num_banks"] * result["total_bytes_free_per_bank"],
    )
    print("Model allocator DRAM " + json.dumps(result), flush=True)
    return result


def build_decode_model(
    checkpoint,
    cache,
    mesh,
    *,
    activation_quantization=False,
    ffn_backend="dump",
    dump_directory=None,
    moe_cache=None,
    oracle_extras=None,
    page_store_root=None,
    live_compressed=False,
    routed_compute_options=None,
    shared_weight_dtype="bf8",
    serving_pieces=False,
    retain_source_pages=None,
    source_cache_bytes=128 * 1024**3,
    source_headroom_bytes=32 * 1024**3,
    ffn_input_quantization=False,
    source_cache_mode="auto",
    source_verify_workers=1,
    hc_backend="fused",
    context_capacity=8192,
    expert_transfer="cq",
    table_publication="ttnn",
    residency_bias=0.0,
    zero_stall=False,
    zero_stall_pager_queue=1,
    cpu_misses=False,
    card_slices=None,
    zero_stall_batch_publication=False,
    zero_stall_publication_mode="boundary",
    device_index_capacity=0,
    device_token_max=False,
    expert_slots=32,
    late_expert_slots=None,
    late_expert_from=36,
    residency_seed_profile=None,
    residency_seed_root=None,
    lock_engram=False,
    engram_lock_mode=None,
    attention_ring=0,
    engram_tables=None,
):
    """Acquire optional lease-owned table pages before constructing the model."""
    arguments = dict(locals())
    arguments.pop("lock_engram")
    arguments.pop("engram_lock_mode")
    if type(lock_engram) is not bool:
        raise ValueError("lock_engram must be boolean")
    if engram_lock_mode is None:
        engram_lock_mode = "required" if lock_engram else "off"
    if engram_lock_mode not in ("off", "auto", "required") or (lock_engram and engram_lock_mode != "required"):
        raise ValueError("Invalid or conflicting Engram lock policy")
    if engram_lock_mode == "off":
        return _build_decode_model_unlocked(**arguments)
    if ffn_backend != "streaming" or source_cache_mode != "full" or retain_source_pages is False or not page_store_root:
        raise ValueError("Engram locking requires explicit full streaming source retention")
    marker = json.loads((Path(page_store_root) / "FULL-STORE-READY").read_text())
    # FP8 tables only fit beside the BF2 store; packed tables are half their size.
    if marker.get("identity", {}).get("weight_rounding") != "bf2" and not engram_tables:
        raise ValueError("Engram locking requires the selected BF2 source store")
    from .streaming_support import retained_store_preflight
    from .engram_memory_lock import (
        EXPECTED_PACKED_ENGRAM_BYTES,
        EngramMemoryLock,
        EngramRamTables,
        LockAdmissionRefused,
    )

    plan = retained_store_preflight(page_store_root, mode="full", headroom_bytes=source_headroom_bytes)
    started = time.perf_counter()
    owner = None
    try:
        if engram_tables:
            owner = EngramRamTables.acquire(
                engram_tables,
                source_bytes=plan["source_bytes"],
                headroom_bytes=source_headroom_bytes,
                expected_bytes=EXPECTED_PACKED_ENGRAM_BYTES,
            )
            arguments["engram_tables"] = owner
        else:
            owner = EngramMemoryLock.acquire(
                checkpoint, source_bytes=plan["source_bytes"], headroom_bytes=source_headroom_bytes
            )
    except LockAdmissionRefused as error:
        if engram_lock_mode != "auto":
            raise
        proof = dict(
            status="UNLOCKED",
            vm_locked_bytes=0,
            remaining_locked_bytes=0,
            rows=[],
            requested_policy=engram_lock_mode,
            reason=error.reason,
            plan=error.plan,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )
    else:
        proof = dict(
            owner.proof,
            requested_policy=engram_lock_mode,
            reason=None,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )
    try:
        drive = _build_decode_model_unlocked(**arguments)
    except BaseException:
        if owner is not None:
            try:
                owner.close()
            except BaseException:
                from .engram_memory_lock import retain_failed_lock

                retain_failed_lock(owner)
                raise
        raise
    drive.engram_memory_lock = owner
    from copy import deepcopy

    drive.engram_lock_proof = deepcopy(proof)
    for reader in getattr(drive, "row_readers", {}).values():
        reader.locked = proof.get("status") == "LOCKED"
    return drive


def _build_decode_model_unlocked(
    checkpoint,
    cache,
    mesh,
    *,
    activation_quantization=False,
    ffn_backend="dump",
    dump_directory=None,
    moe_cache=None,
    oracle_extras=None,
    page_store_root=None,
    live_compressed=False,
    routed_compute_options=None,
    shared_weight_dtype="bf8",
    serving_pieces=False,
    retain_source_pages=None,
    source_cache_bytes=128 * 1024**3,
    source_headroom_bytes=32 * 1024**3,
    ffn_input_quantization=False,
    source_cache_mode="auto",
    source_verify_workers=1,
    hc_backend="fused",
    context_capacity=8192,
    expert_transfer="cq",
    table_publication="ttnn",
    residency_bias=0.0,
    zero_stall=False,
    zero_stall_pager_queue=1,
    cpu_misses=False,
    card_slices=None,
    zero_stall_batch_publication=False,
    zero_stall_publication_mode="boundary",
    device_index_capacity=0,
    device_token_max=False,
    expert_slots=32,
    late_expert_slots=None,
    late_expert_from=36,
    residency_seed_profile=None,
    residency_seed_root=None,
    attention_ring=0,
    engram_tables=None,
):
    """Load all forty device blocks with an explicit dump or oracle-resident MoE backend."""
    from .compressed_attention import CompressedAttention
    from .dma_safety import admit_transfer_runtime, validate_serving_transfer
    from .serving_bias import validate_bias
    from .streaming_support import validate_headroom_bytes

    validate_headroom_bytes(source_headroom_bytes)
    if type(expert_slots) is not int or not 1 <= expert_slots <= 96:
        raise ValueError("expert_slots must be in 1..96")
    slots_by_layer = [
        expert_slots if late_expert_slots is None or layer < late_expert_from else late_expert_slots
        for layer in range(40)
    ]

    if type(zero_stall) is not bool or type(zero_stall_pager_queue) is not int or zero_stall_pager_queue not in (0, 1):
        raise ValueError("Invalid zero-stall mode or pager queue")
    if zero_stall_publication_mode not in ("boundary", "rolling"):
        raise ValueError("Invalid zero-stall publication mode")
    if zero_stall_publication_mode == "rolling" and (not zero_stall or zero_stall_pager_queue != 1):
        raise ValueError("Rolling publication requires zero-stall and command queue one")
    if type(zero_stall_batch_publication) is not bool or (zero_stall_batch_publication and not zero_stall):
        raise ValueError("Batched publication requires zero-stall mode")
    if zero_stall and (
        ffn_backend != "streaming"
        or not live_compressed
        or not serving_pieces
        or hc_backend != "fused"
        or expert_transfer != "cq"
    ):
        raise ValueError("Zero-stall requires live streaming serving pieces, fused HC and CQ transfer")
    residency_bias = validate_bias(residency_bias)
    if residency_bias and ffn_backend != "streaming":
        raise ValueError("Residency bias requires streaming physical expert pages")
    seed_plan, seed_contract = None, None
    if (residency_seed_profile is None) != (residency_seed_root is None):
        raise ValueError("Startup seeding requires both explicit profile and seed root")
    if residency_seed_profile is not None:
        if ffn_backend != "streaming":
            raise ValueError("Startup seeding requires streaming physical expert pages")
        if residency_seed_profile == "expert-policy":
            # A learned expert policy's standing hot set (tt/expert_policy.py), in the same plan and contract shape.
            from .expert_policy import Policy

            seed_plan, seed_contract = Policy.load(residency_seed_root).seed_plan(slots_by_layer)
        else:
            from .streaming_support import load_residency_seed_plan

            seed_plan, seed_contract = load_residency_seed_plan(
                residency_seed_root, residency_seed_profile, slots_by_layer
            )
    import ttnn

    validate_serving_transfer(
        expert_transfer, table_publication, source_cache_mode, source_cache_bytes, retain_source_pages
    )
    admit_transfer_runtime(
        expert_transfer,
        table_publication,
        ttnn._ttnn.tensor,
        Path(cache) / "dma-abort" / f"abort-{os.getpid()}.json",
    )
    dma_capabilities = None
    if expert_transfer == "dma":
        dma_capabilities = ttnn._ttnn.tensor.experimental_direct_dma_capabilities(mesh)
        if len(dma_capabilities) != 4 or any(
            not row["dma_initialized"] or row["dma_buffer_bytes"] <= 0 for row in dma_capabilities
        ):
            raise RuntimeError("DMA staging/completion buffers are unavailable")
    if ffn_backend != "streaming" and (expert_transfer != "cq" or table_publication != "ttnn"):
        raise ValueError("Expert transfer options require streaming MoE")
    if ffn_backend not in ("dump", "moe", "streaming"):
        raise ValueError("FFN backend must be dump, moe or streaming")
    if ffn_backend == "moe" and dump_directory is None:
        raise ValueError("MoE requires complete real dump trajectories for residency")
    from .sequence_capacity import validate_capacity

    validate_capacity(context_capacity)
    weights = Weights(checkpoint, cache)
    config = Config.load(checkpoint)
    if attention_ring:
        config = dataclasses.replace(config, attention_ring=attention_ring)
    if seed_plan is not None and config.n_layers != len(seed_plan):
        raise ValueError("Startup seed layer inventory differs from the model")
    values = json.loads((Path(checkpoint) / "inference/config.json").read_text())
    residency = oracle_residency(dump_directory, config.n_layers) if ffn_backend == "moe" else None
    extras = None
    if oracle_extras is not None:
        if ffn_backend != "moe":
            raise ValueError("Static expert extensions require the MoE backend")
        from .oracle_extensions import load_static_oracle_extras

        extras = load_static_oracle_extras(oracle_extras, residency, weights.identity)
    compressed_state = None
    if live_compressed:
        from .compressed_cache import CompressedState

        compressed_state = CompressedState(weights)
    if ffn_backend == "streaming" and not page_store_root:
        raise ValueError("Streaming MoE requires an explicit canonical page store root")
    if source_cache_mode not in ("auto", "bounded", "full"):
        raise ValueError("Source cache mode must be auto, bounded or full")
    if retain_source_pages is False and source_cache_mode != "auto":
        raise ValueError("Explicit source cache mode conflicts with disabled source retention")
    retain_source_pages = (
        (serving_pieces or source_cache_mode != "auto") if retain_source_pages is None else retain_source_pages
    )
    source_cache_bytes_per_layer = 0
    if ffn_backend == "streaming" and retain_source_pages:
        from .streaming_support import retained_store_preflight

        plan = retained_store_preflight(
            page_store_root,
            fallback_budget_bytes=source_cache_bytes,
            mode=source_cache_mode,
            headroom_bytes=source_headroom_bytes,
        )
        retain_source_pages = plan["source_mode"] == "all-384-retained"
        source_cache_bytes_per_layer = 0 if retain_source_pages else plan["cache_budget_bytes"] // config.n_layers
        print("Model retained source preflight " + json.dumps(plan), flush=True)
    if (
        not isinstance(source_verify_workers, int)
        or isinstance(source_verify_workers, bool)
        or not 1 <= source_verify_workers <= 16
    ):
        raise ValueError("Source verification workers must be an integer in 1..16")
    slice_store = None
    if card_slices is not None:
        from .card_slices import SliceStore

        if not zero_stall or not live_compressed or device_index_capacity <= 0:
            raise ValueError("Card slices run on the zero-stall path with compressed state on the cards")
        slice_store = SliceStore(card_slices)
    prepared_source_identity, prepared_stores = None, {}
    if ffn_backend == "streaming" and source_verify_workers > 1:
        if retain_source_pages and source_cache_mode != "full":
            raise ValueError("Parallel retained admission requires explicit full source cache mode")
        from .streaming_support import prepare_file_source_stores

        prepared_source_identity, prepared_stores = prepare_file_source_stores(
            weights,
            page_store_root,
            config.n_layers,
            source_verify_workers,
            **({"retain_experts": range(384), "headroom_bytes": source_headroom_bytes} if retain_source_pages else {}),
        )
    try:
        blocks = []
        for layer in range(config.n_layers):
            layer_started = time.perf_counter()
            attention_class = CompressedAttention if config.compress_ratios[layer] else WindowAttention
            attention_kwargs = dict(activation_quantization=activation_quantization)
            if config.compress_ratios[layer] and compressed_state is not None:
                attention_kwargs["state"] = compressed_state
            attention = attention_class(weights, mesh, layer, config, **attention_kwargs)
            attention_build_ms = (time.perf_counter() - layer_started) * 1000
            ffn_started = time.perf_counter()
            if ffn_backend == "streaming":
                from .streaming_support import build_streaming_backend

                backend, pager = build_streaming_backend(
                    weights,
                    mesh,
                    layer,
                    page_store_root,
                    routed_compute_options=routed_compute_options,
                    shared_weight_dtype=shared_weight_dtype,
                    serving_pieces=serving_pieces,
                    retain_source_pages=retain_source_pages,
                    source_cache_bytes=source_cache_bytes_per_layer,
                    source_cache_mode=source_cache_mode,
                    prepared_store=prepared_stores.get(layer),
                    source_identity=prepared_source_identity,
                    expert_transfer=expert_transfer,
                    table_publication=table_publication,
                    residency_bias=residency_bias,
                    zero_stall=zero_stall,
                    expert_slots=slots_by_layer[layer],
                    startup_seed=None if seed_plan is None else seed_plan[layer],
                    startup_seed_contract=seed_contract,
                    card_slices=slice_store,
                )
                backend.dma_capabilities = dma_capabilities
                backend.variant_metadata["ffn_input_quantization"] = ffn_input_quantization
                backend.variant_metadata["source_verify_workers"] = source_verify_workers
                ffn = StreamingFFN(backend, pager, input_quantization=ffn_input_quantization)
            elif ffn_backend == "moe":
                from .resident_cache import load_or_build_moe, resident_cache_status

                directory = Path(moe_cache) if moe_cache is not None else Path(cache) / "resident-moe"
                hit = resident_cache_status(weights, layer, residency[layer], directory, rows=1)
                print(f"Model MoE cache layer={layer} hit={hit} loading", flush=True)
                backend = load_or_build_moe(weights, mesh, layer, residency[layer], directory, rows=1)
                if extras is not None and any(extras[layer]):
                    from .oracle_extensions import attach_static_extension

                    backend = attach_static_extension(backend, weights, mesh, extras[layer], directory, rows=1)
                    print(
                        f"Model static extension layer={layer} experts={sum(map(len, extras[layer]))} hit={backend.extension_cache_hit}",
                        flush=True,
                    )
                ffn = MoEFFN(backend)
            else:
                ffn = DumpFFN(mesh, config.dim)
            ffn_build_ms = (time.perf_counter() - ffn_started) * 1000
            block_started = time.perf_counter()
            blocks.append(Block(weights, mesh, layer, config, attention, ffn, hc_backend=hc_backend))
            print(
                "Model layer startup "
                + json.dumps(
                    dict(
                        layer=layer,
                        ffn=ffn_backend,
                        attention_ms=attention_build_ms,
                        ffn_ms=ffn_build_ms,
                        block_assembly_ms=(time.perf_counter() - block_started) * 1000,
                        total_ms=(time.perf_counter() - layer_started) * 1000,
                        scope="host elapsed construction; no added device fences",
                    )
                ),
                flush=True,
            )
            print(f"Model load layer={layer} ffn={ffn_backend} complete", flush=True)
            print_memory_snapshot(mesh, f"layer-{layer:02d}")
        engrams = {layer: Engram(weights, layer, mesh, eps=config.norm_eps) for layer in values["engram_layer_ids"]}
        model = DecodeModel(blocks, Embedding(weights, mesh, config), Head(weights, mesh, config), config, engrams)
        model.prepare_initial_pre(mesh)
        print_memory_snapshot(mesh, "full-model-before-forward")
        if ffn_backend == "streaming":
            import resource

            status = dict(
                line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line
            )
            print(
                "Model host RSS "
                + json.dumps(
                    dict(
                        current_bytes=int(status["VmRSS"].split()[0]) * 1024,
                        peak_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    )
                ),
                flush=True,
            )
        drive = DecodeDrive(model, weights, mesh, values, context_capacity=context_capacity, engram_tables=engram_tables)
        drive.expert_transfer, drive.table_publication = expert_transfer, table_publication
        drive.residency_bias = residency_bias
        drive.zero_stall = zero_stall
        drive.zero_stall_pager_queue = zero_stall_pager_queue
        drive.cpu_misses = cpu_misses
        drive.card_slices = slice_store is not None
        drive.zero_stall_batch_publication = zero_stall_batch_publication
        drive.zero_stall_publication_mode = zero_stall_publication_mode
        drive.startup_residency = (
            None
            if seed_contract is None
            else dict(
                seed_contract,
                resolved_backend_count=len(blocks),
                inserted_pages=sum(block.ffn.backend.startup_seed_metadata["inserted_pages"] for block in blocks),
                physical_counts=[block.ffn.backend.startup_seed_metadata["physical_counts"] for block in blocks],
            )
        )
        drive.preserve_paging_state = zero_stall or seed_plan is not None
        if zero_stall:
            drive.enable_shared_attention_preparation()
        drive.source_cache_bytes = source_cache_bytes
        drive.source_headroom_bytes = source_headroom_bytes
        drive.dma_capabilities = dma_capabilities
        drive.hc_backend = hc_backend
        drive.compressed_state = compressed_state
        drive.live_generation_ready = ffn_backend == "streaming" and compressed_state is not None
        if zero_stall and compressed_state is not None:
            drive.enable_shared_selections()
        if device_index_capacity:
            if not zero_stall or compressed_state is None:
                raise ValueError("Device indexing requires zero-stall live decode")
            from .device_compressed import DeviceCompressedState

            drive.device_compressed = DeviceCompressedState(
                weights, mesh, compressed_state.args, capacity=device_index_capacity
            )
        if device_token_max:
            if not zero_stall:
                raise ValueError("Device token selection requires zero-stall decode")
            from .fused.token_max import token_max_result

            drive.device_token_max = token_max_result(mesh)
        from .serving_bias import capture_paging

        drive._initial_paging = capture_paging(drive)
        return drive
    except BaseException:
        from .streaming_support import close_prepared_stores

        close_prepared_stores(prepared_stores)
        raise


MAX_PASS_ROWS = 64


class DecodeDrive:
    """Prepare fixed device buffers outside a step, then run all forty blocks."""

    device_compressed = None
    device_compressed_live = False
    device_token_max = None

    def __init__(self, model, weights, mesh, values, *, context_capacity=8192, engram_tables=None):
        from .sequence_capacity import validate_capacity

        self.context_capacity = validate_capacity(context_capacity)
        self.model, self.weights, self.mesh, self.values = model, weights, mesh, values
        tables = engram_tables
        if isinstance(engram_tables, (str, Path)):
            from models.demos.blackhole.deepseek_v41.reference.loader import MappedCheckpoint

            tables = MappedCheckpoint(engram_tables)
        self.row_readers = {layer: EngramRows(weights, layer, tables) for layer in model.engrams}
        self.engram_prefetch = EngramRowPrefetch(self.row_readers)
        self.engram_buffers = {}
        self.timings = {}
        self.layer_diagnostics = []
        self.paging_diagnostics = []
        self.compressed_state = None
        self.live_generation_ready = False
        self.hash_state = None
        self.next_position = 0
        self.shared_attention_inputs = None

    def _attention_frequency_policy(self, layer):
        compressed = bool(self.model.config.compress_ratios[layer])
        return (
            self.model.config.rope_head_dim,
            self.context_capacity,
            self.values["original_seq_len"] if compressed else 0,
            self.values["compress_rope_theta"] if compressed else self.values["rope_theta"],
            self.values["rope_factor"],
            self.values["beta_fast"],
            self.values["beta_slow"],
        )

    def enable_shared_attention_preparation(self):
        """Factory-only binding before any model trace captures exist."""
        from .attention import SharedAttentionPreparation

        if self.shared_attention_inputs is None:
            self.shared_attention_inputs = SharedAttentionPreparation(
                [block.attention for block in self.model.blocks],
                [self._attention_frequency_policy(layer) for layer in range(len(self.model.blocks))],
            )
        return dict(self.shared_attention_inputs.group_counts)

    def enable_shared_selections(self):
        """Factory-only binding before any model trace captures exist."""
        from .compressed_attention import share_selections

        if self.compressed_state is None:
            raise ValueError("Shared selections require live compressed state")
        return share_selections([block.attention for block in self.model.blocks], self.compressed_state)

    def close_engram_memory_lock(self):
        """Drain row workers then release the optional factory-owned shard lock."""
        from .engram_memory_lock import close_engram_memory_lock

        close_engram_memory_lock(self)

    def close_engram_prefetch(self):
        """Drain CPU row jobs before releasing checkpoint source ownership."""
        prefetch = getattr(self, "engram_prefetch", None)
        if prefetch is not None:
            prefetch.close()

    def prepare(self, token_id, position, dumps, row=0):
        import ttnn
        from ..reference.loader import upstream_model

        precompute_freqs_cis = upstream_model().precompute_freqs_cis

        config = self.model.config
        stream = self.model.embedding.prepare(token_id)
        for layer, block in enumerate(self.model.blocks):
            dump = dumps[layer]
            if isinstance(block.ffn, DumpFFN):
                block.ffn.prepare({"ffn_output": dump["ffn_output"][:, row : row + 1]})
            compressed = bool(config.compress_ratios[layer])
            frequencies = precompute_freqs_cis(
                config.rope_head_dim,
                max(position + 1, 8192),
                self.values["original_seq_len"] if compressed else 0,
                self.values["compress_rope_theta"] if compressed else self.values["rope_theta"],
                self.values["rope_factor"],
                self.values["beta_fast"],
                self.values["beta_slow"],
            )[position]
            if compressed:
                if self.compressed_state is None:
                    block.attention.prepare(position, frequencies, dump, row=row)
                else:
                    block.attention.prepare(position, frequencies)
            else:
                block.attention.prepare(position, frequencies)
            if layer in self.row_readers:
                ids = dump["engram_hash_ids"][:, row : row + 1]
                uploaded = self.model.engrams[layer].upload_rows(self.row_readers[layer].lookup(ids))
                if layer not in self.engram_buffers:
                    self.engram_buffers[layer] = uploaded
                else:
                    ttnn.copy(uploaded, self.engram_buffers[layer])
        return stream

    def reset_sequence(self):
        import ttnn

        if (getattr(self, "residency_bias", 0) or getattr(self, "preserve_paging_state", False)) and not getattr(
            self, "_restoring_paging", False
        ):
            from .serving_bias import restore_paging

            restore_paging(self, self._initial_paging)

        shared = getattr(self, "shared_attention_inputs", None)
        if shared is not None:
            shared.reset()
            shared.forget_window()
        if self.compressed_state is not None:
            self.compressed_state.reset()
        for block in self.model.blocks:
            attention = block.attention
            if hasattr(attention, "reset_sequence"):
                attention.reset_sequence()
            else:
                host = ttnn.from_torch(
                    torch.zeros(tuple(attention.cache.shape), dtype=torch.bfloat16),
                    dtype=ttnn.bfloat16,
                    layout=ttnn.TILE_LAYOUT,
                    mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                )
                ttnn.copy_host_to_device_tensor(host, attention.cache)
        if self.hash_state is not None:
            self.hash_state.cache.zero_()
        self.next_position = 0
        self.paging_diagnostics = []
        self.layer_diagnostics = []

    def ensure_hash_state(self):
        from transformers import AutoTokenizer

        from ..reference.loader import upstream_model
        from .engram import cached_hash_state

        if self.hash_state is None:
            tokenizer = AutoTokenizer.from_pretrained(str(self.weights.directory), local_files_only=True)
            # Padding rows of a multi-row pass may run past the context limit.
            length = self.context_capacity + MAX_PASS_ROWS
            args = upstream_model().ModelArgs(**dict(self.values, max_batch_size=1, max_seq_len=length))
            self.hash_state = cached_hash_state(args, tokenizer, self.weights.cache_dir / "engram-hash")

    def soft_reset(self):
        """Start a new sequence over retained row plans.

        Old rows stay on the cards behind position masks, and residency stays warm.
        """
        shared = getattr(self, "shared_attention_inputs", None)
        if shared is not None:
            shared.reset()
            shared.forget_window()
        if self.compressed_state is not None:
            self.compressed_state.reset()
        if self.hash_state is not None:
            self.hash_state.cache.zero_()
        self.next_position = 0

    def prepare_live(self, token_id, position):
        """Prepare actual token/hash/RoPE state with no reference dump dependency."""
        preparation_started = time.perf_counter()
        prepare_stats = dict(
            hash_ms=0.0,
            embedding_ms=0.0,
            attention_prepare_ms=0.0,
            engram_lookup_ms=0.0,
            engram_upload_ms=0.0,
            engram_lookup_by_layer_ms={},
            engram_lookup_wait_by_layer_ms={},
        )
        from ..reference.loader import upstream_model
        import ttnn

        if not self.live_generation_ready:
            raise RuntimeError("Live generation requires streaming MoE and real shared compressed state")
        if position != self.next_position:
            raise ValueError("Live tokens must advance contiguously; reset before a new sequence")
        if not 0 <= position < self.context_capacity:
            raise ValueError("Live context capacity exceeded")
        hash_started = time.perf_counter()
        upstream = upstream_model()
        self.ensure_hash_state()
        if position >= self.hash_state.cache.shape[1]:
            raise ValueError("Live hash sequence capacity exceeded")
        hashes = self.hash_state(torch.tensor([[token_id]], dtype=torch.int64), position)
        prepare_stats["hash_ms"] = (time.perf_counter() - hash_started) * 1000
        ids = {layer: hashes[:, :, self.values["engram_layer_ids"].index(layer)] for layer in self.model.engrams}
        shared = getattr(self, "shared_attention_inputs", None)
        if shared is not None:
            prepare_stats["shared_attention_groups"] = dict(shared.group_counts)
        with (
            shared.token(position) if shared is not None else nullcontext(),
            self.engram_prefetch.batch(ids) as pending,
        ):
            started = time.perf_counter()
            stream = self.model.embedding.prepare(token_id)
            prepare_stats["embedding_ms"] = (time.perf_counter() - started) * 1000
            for layer, block in enumerate(self.model.blocks):
                started = time.perf_counter()
                if shared is not None:
                    frequency = shared.frequency(layer, upstream.precompute_freqs_cis)
                else:
                    frequency = upstream.precompute_freqs_cis(*self._attention_frequency_policy(layer))[position]
                block.attention.prepare(position, frequency)
                prepare_stats["attention_prepare_ms"] += (time.perf_counter() - started) * 1000
                if layer in self.model.engrams:
                    rows, lookup_ms, wait_ms = pending.result(layer)
                    prepare_stats["engram_lookup_wait_by_layer_ms"][str(layer)] = wait_ms
                    prepare_stats["engram_lookup_by_layer_ms"][str(layer)] = lookup_ms
                    started = time.perf_counter()
                    self.engram_buffers[layer] = self.model.engrams[layer].upload_rows(
                        rows, output_tensor=self.engram_buffers.get(layer)
                    )
                    prepare_stats["engram_upload_ms"] += (time.perf_counter() - started) * 1000
            prepare_stats.update(pending.stats())
        if self.device_compressed_live:
            started = time.perf_counter()
            self.device_compressed.begin_token(position)
            prepare_stats["device_index_ms"] = (time.perf_counter() - started) * 1000
        prepare_stats["total_ms"] = (time.perf_counter() - preparation_started) * 1000
        self.last_prepare_stats = prepare_stats
        self.next_position += 1
        return stream

    def eager(self, stream, *, measure_layers=False, compare_layers=False, dumps=None, row=0):
        import ttnn

        if compare_layers and dumps is None:
            raise ValueError("Layer diagnostics require reference dumps")
        pre = self.model.initial_pre
        main_taps = []
        for layer, block in enumerate(self.model.blocks):
            started = time.perf_counter()
            if getattr(self, "capture_main_taps", False) and layer >= len(self.model.blocks) - 3:
                main_taps.append(self.read(stream).float().mean(dim=-2))
            if layer in self.model.engrams:
                stream = self.model.engrams[layer](stream, self.engram_buffers[layer])
            stream, pre = block(stream, pre)
            paging = None
            if isinstance(block.ffn, StreamingFFN):
                paging = dict(layer=layer, row=row, **block.ffn.last_stats)
                if dumps is not None:
                    reference = dumps[layer]["gate_picks"][row].flatten().tolist()
                    actual_picks = block.ffn.last_picks.flatten().tolist()
                    paging["pick_overlap"] = len(set(reference) & set(actual_picks)) / len(reference)
                self.paging_diagnostics.append(paging)
            if compare_layers:
                # Explicit eager-only diagnostic readback, outside the Block.
                actual = self.read(stream)
                expected = dumps[layer]["block_output"][:, row : row + 1]
                diagnostic = layer_metrics(actual, expected, layer=layer, row=row)
                if paging is not None:
                    diagnostic.update(paging)
                self.layer_diagnostics.append(diagnostic)
                if row == 0:
                    print("Model layer diagnostic " + json.dumps(diagnostic), flush=True)
            if measure_layers:
                ttnn.synchronize_device(self.mesh)
                name = f"layer-{layer:02d}"
                self.timings[name] = self.timings.get(name, 0.0) + time.perf_counter() - started
        if main_taps:
            self.last_main_taps = torch.cat(main_taps, dim=-1)
        return self.model.head(self.model.blocks[-1].ffn_hc.pre(stream, pre))

    def measure_component_budget(self, stream, expected):
        """Separate synchronized probes; these durations are not additive trace timings."""
        import ttnn

        totals = {}
        host_admission = 0.0

        def timed(name, function):
            started = time.perf_counter()
            result = function()
            ttnn.synchronize_device(self.mesh)
            totals[name] = totals.get(name, 0.0) + (time.perf_counter() - started) * 1000
            return result

        pre = self.model.initial_pre
        for layer, block in enumerate(self.model.blocks):
            if layer in self.model.engrams:
                stream = timed("engram", lambda: self.model.engrams[layer](stream, self.engram_buffers[layer]))
            for stage_name in ("attn", "ffn"):
                hc = block.attn_hc if stage_name == "attn" else block.ffn_hc
                norm = block.attn_norm if stage_name == "attn" else block.ffn_norm
                projection = timed("hc_projection", lambda: hc.project(stream))
                next_pre, post, comb = timed("host_hc_sinkhorn_boundary", lambda: hc.split(projection))
                x = timed(
                    "hc_collapse_and_norm",
                    lambda: ttnn.rms_norm(
                        hc.pre(stream, pre),
                        epsilon=self.model.config.norm_eps,
                        weight=norm,
                        compute_kernel_config=hc.kernel,
                    ),
                )
                if stage_name == "attn":
                    name = "compressed_attention" if self.model.config.compress_ratios[layer] else "window_attention"
                    output = timed(name, lambda: block.attention(x))
                else:
                    output = timed("moe", lambda: block.ffn(x))
                    if isinstance(block.ffn, StreamingFFN):
                        if block.ffn.last_stats["misses"]:
                            raise RuntimeError("Component budget requires warm streaming residency")
                        host_admission += block.ffn.last_stats["route_boundary_ms"] + block.ffn.last_stats["paging_ms"]
                stream = timed("hc_post", lambda: hc.post(output, stream, post, comb))
                pre = next_pre
        collapsed = timed("hc_final_collapse", lambda: self.model.blocks[-1].ffn_hc.pre(stream, pre))
        output = timed("head", lambda: self.model.head(collapsed))
        actual = self.read(output)
        return dict(
            synchronous_component_ms=totals,
            host_moe_admission_ms=host_admission,
            exact_equal_to_eager=bool(torch.equal(actual, expected)),
            pcc_to_eager=pcc(actual, expected),
            scope="separate eager probes synchronized after each component; nonadditive and not the clean trace latency",
            compressed_scope="full compressed attention projections/readout over prepared or frozen rows; excludes new-token compressor/indexer updates and selected-row preparation/uploads",
            host_boundary_scope="HC split is separate; MoE host admission is included in MoE total and must not be added twice",
        )

    def read(self, tensor):
        import ttnn

        return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])


class SplitDecodeTrace:
    """Split HC traces with every persistent tensor allocated before capture.

    Trace workspace may be reused by later traces. Persistent I/O and MoE route
    readback buffers must therefore predate the first trace; host Sinkhorn writes
    directly into these buffers and never allocates device tensors on replay.
    """

    def __init__(self, drive, stream, *, diagnostics=False, count_programs=False):
        import ttnn

        self.drive, self.stages, self.traces = drive, [], []
        self.input_stream = stream
        self.count_programs = count_programs
        self.program_counts_available = count_programs
        self.program_counts = dict(captured_programs=0, replay_copy_programs=0)
        self.diagnostics, self.collect_diagnostics = [], diagnostics
        pre = drive.model.initial_pre
        try:
            # Plan and warm up the complete step before capturing anything.
            for layer, block in enumerate(drive.model.blocks):
                for stage_name in ("attn", "ffn"):
                    hc = block.attn_hc if stage_name == "attn" else block.ffn_hc
                    body = block.attention if stage_name == "attn" else block.ffn
                    norm = block.attn_norm if stage_name == "attn" else block.ffn_norm
                    engram = drive.model.engrams.get(layer) if stage_name == "attn" else None
                    residual = engram(stream, drive.engram_buffers[layer]) if engram else stream
                    projection = hc.project(residual)
                    next_pre, post, comb = hc.split(projection)
                    x = hc.pre(residual, pre)
                    x = ttnn.rms_norm(
                        x, epsilon=drive.model.config.norm_eps, weight=norm, compute_kernel_config=hc.kernel
                    )
                    output = body(x, trace_safe=False) if isinstance(body, MoEFFN) else body(x)
                    output = hc.post(output, residual, post, comb)
                    stage = dict(
                        layer=layer,
                        name=stage_name,
                        input=ttnn.clone(stream),
                        previous=ttnn.clone(pre),
                        hc=hc,
                        body=body,
                        norm=norm,
                        engram=engram,
                        rows=drive.engram_buffers.get(layer),
                        residual=ttnn.clone(residual),
                        projection=ttnn.clone(projection),
                        pre=ttnn.clone(next_pre),
                        post=ttnn.clone(post),
                        comb=ttnn.clone(comb),
                        output=ttnn.clone(output),
                        route_buffers={},
                    )
                    if isinstance(body, MoEFFN):
                        router = body.backend.router
                        stage["route_buffers"] = {
                            name: ttnn.clone(getattr(router, name))
                            for name in ("_picks", "_weights", "_tiled_indices", "_tiled_weights")
                        }
                    if diagnostics:
                        stage["expected_projection"] = drive.read(projection).clone()
                        stage["expected_output"] = drive.read(output).clone()
                    self.stages.append(stage)
                    stream, pre = output, next_pre
            self.head_stream, self.head_pre = ttnn.clone(stream), ttnn.clone(pre)
            self.output = ttnn.clone(drive.model.head(drive.model.blocks[-1].ffn_hc.pre(stream, pre)))
            # Warm every replay copy as well as the captured body. In particular,
            # copying a four-wide FP32 pre mix has a different cache key from
            # clone and from the 24-wide projection copy. A cold factory here
            # would allocate persistent program buffers after traces exist.
            stream, pre = self.input_stream, drive.model.initial_pre
            for stage in self.stages:
                self.counted(
                    lambda stage=stage, stream=stream, pre=pre: (
                        ttnn.copy(stream, stage["input"]),
                        ttnn.copy(pre, stage["previous"]),
                    ),
                    "replay_copy_programs",
                )
                self.project(stage)
                self.split_into(stage)
                self.execute(stage)
                stream, pre = stage["output"], stage["pre"]
            self.counted(
                lambda: (ttnn.copy(stream, self.head_stream), ttnn.copy(pre, self.head_pre)), "replay_copy_programs"
            )
            self.head()
            # All subsequent capture outputs land in already-live persistent I/O.
            for stage in self.stages:
                stage["projection_trace"] = self.capture(lambda stage=stage: self.project(stage))
                stage["body_trace"] = self.capture(lambda stage=stage: self.execute(stage))
                if isinstance(stage["body"], MoEFFN):
                    stage["body"].validate_routes()
                if diagnostics:
                    self.record(stage, "capture-projection", stage["projection"], stage["expected_projection"])
                    self.record(stage, "capture-output", stage["output"], stage["expected_output"])
                if stage["name"] == "ffn":
                    print(f"Trace captured layer={stage['layer']}", flush=True)
            self.head_trace = self.capture(self.head)
        except Exception:
            self.close()
            raise

    def project(self, stage):
        import ttnn

        residual = stage["engram"](stage["input"], stage["rows"]) if stage["engram"] else stage["input"]
        ttnn.copy(residual, stage["residual"])
        ttnn.copy(stage["hc"].project(stage["residual"]), stage["projection"])

    def execute(self, stage):
        import ttnn

        hc, body = stage["hc"], stage["body"]
        x = hc.pre(stage["residual"], stage["previous"])
        x = ttnn.rms_norm(
            x, epsilon=self.drive.model.config.norm_eps, weight=stage["norm"], compute_kernel_config=hc.kernel
        )
        output = body(x, trace_safe=True) if isinstance(body, MoEFFN) else body(x)
        ttnn.copy(hc.post(output, stage["residual"], stage["post"], stage["comb"]), stage["output"])
        if isinstance(body, MoEFFN):
            # Restore retained router fields to their pre-capture buffers, so
            # temporary route tensors cannot become later persistent allocations.
            router = body.backend.router
            _copy_router_outputs(router, stage["route_buffers"])

    def head(self):
        import ttnn

        output = self.drive.model.head(self.drive.model.blocks[-1].ffn_hc.pre(self.head_stream, self.head_pre))
        ttnn.copy(output, self.output)

    def capture(self, function):
        import ttnn

        ttnn.synchronize_device(self.drive.mesh)
        trace_id = ttnn.begin_trace_capture(self.drive.mesh, cq_id=0)
        self.traces.append(trace_id)
        try:
            self.counted(function, "captured_programs")
        finally:
            ttnn.end_trace_capture(self.drive.mesh, trace_id, cq_id=0)
        return trace_id

    def counted(self, function, category):
        """Count native program launches via graph capture."""
        import ttnn

        if not self.count_programs:
            return function()
        ttnn.graph.begin_graph_capture(ttnn.graph.RunMode.NORMAL)
        try:
            result = function()
        finally:
            graph = ttnn.graph.end_graph_capture()
        count = sum(node.get("node_type") == "circular_buffer_deallocate_all" for node in graph)
        if count == 0:
            self.program_counts_available = False
        self.program_counts[category] += count
        return result

    def split_into(self, stage):
        import ttnn

        if getattr(stage["hc"], "hc_backend", "host") == "fused":
            values = stage["hc"].split(stage["projection"])
            for name, value in zip(("pre", "post", "comb"), values):
                ttnn.copy(value, stage[name])
            return
        from .hc import sinkhorn_host

        hc = stage["hc"]
        host = self.drive.read(stage["projection"]).reshape(1, 1, -1)
        values = sinkhorn_host(
            host,
            hc.scale,
            hc.base,
            self.drive.model.config.hc_mult,
            self.drive.model.config.hc_sinkhorn_iters,
            self.drive.model.config.hc_eps,
        )
        for name, value in zip(("pre", "post", "comb"), values):
            while value.ndim < 4:
                value = value.unsqueeze(0)
            host_tensor = ttnn.from_torch(
                value,
                dtype=ttnn.float32,
                layout=ttnn.TILE_LAYOUT,
                mesh_mapper=ttnn.ReplicateTensorToMesh(self.drive.mesh),
            )
            ttnn.copy_host_to_device_tensor(host_tensor, stage[name])

    def replay(self, stream, *, native=False, diagnostics=None):
        import ttnn

        execute_trace = ttnn._ttnn.operations.trace.execute_trace if native else ttnn.execute_trace
        collect_diagnostics = self.collect_diagnostics if diagnostics is None else diagnostics
        pre = self.drive.model.initial_pre
        for stage in self.stages:
            ttnn.copy(stream, stage["input"])
            ttnn.copy(pre, stage["previous"])
            execute_trace(self.drive.mesh, stage["projection_trace"], cq_id=0, blocking=False)
            self.split_into(stage)
            if collect_diagnostics:
                self.record(stage, "replay-projection", stage["projection"], stage["expected_projection"])
            execute_trace(self.drive.mesh, stage["body_trace"], cq_id=0, blocking=False)
            if isinstance(stage["body"], MoEFFN):
                stage["body"].validate_routes()
            if collect_diagnostics:
                self.record(stage, "replay-output", stage["output"], stage["expected_output"])
            stream, pre = stage["output"], stage["pre"]
        ttnn.copy(stream, self.head_stream)
        ttnn.copy(pre, self.head_pre)
        execute_trace(self.drive.mesh, self.head_trace, cq_id=0, blocking=False)
        return self.output

    def persistent_signature(self):
        """Buffer identities must remain fixed across a preverified replay."""
        buffers = [self.head_stream, self.head_pre, self.output, self.input_stream]
        for stage in self.stages:
            buffers.extend(
                stage[name] for name in ("input", "previous", "residual", "projection", "pre", "post", "comb", "output")
            )
            buffers.extend(stage["route_buffers"].values())
            if isinstance(stage["body"], MoEFFN):
                router = stage["body"].backend.router
                buffers.extend(getattr(router, name) for name in stage["route_buffers"])
        return tuple(tensor.buffer_unique_id() for tensor in buffers)

    def measure_preverified_native(self, stream, expected):
        """Verify each trace and its persistent buffers before timing native replay.

        The caller first proves exact public-guarded replay. All trace safety
        checks happen outside timing; fixed-I/O copies, host-only coefficient
        construction/uploads and live MoE route readbacks remain inside. Replay
        creates no device tensors and replaces no persistent tensor references.
        """
        import ttnn
        from ttnn.trace_allocation_config import TRACE_ALLOC_TRACKING
        from ttnn.unsafe_allocation_tracker import UnsafeAllocationTracker

        if not TRACE_ALLOC_TRACKING:
            raise RuntimeError("Native timing requires enabled allocation tracking")
        tracker = UnsafeAllocationTracker(self.drive.mesh)
        verify_started = time.perf_counter()
        for trace_id in self.traces:
            tracker.verify_before_replay(trace_id)
        before_ms = (time.perf_counter() - verify_started) * 1000
        signature = self.persistent_signature()
        programs = self.drive.mesh.num_program_cache_entries()
        started = time.perf_counter()
        output = self.replay(stream, native=True, diagnostics=False)
        ttnn.synchronize_device(self.drive.mesh)
        native_ms = (time.perf_counter() - started) * 1000
        if signature != self.persistent_signature():
            raise RuntimeError("Persistent buffer identities changed during native replay")
        if programs != self.drive.mesh.num_program_cache_entries():
            raise RuntimeError("A cold program factory ran during native replay")
        actual = self.drive.read(output)
        if not torch.equal(actual, expected):
            raise AssertionError("Preverified native replay must equal the guarded/eager logits exactly")
        verify_started = time.perf_counter()
        for trace_id in self.traces:
            tracker.verify_before_replay(trace_id)
        after_ms = (time.perf_counter() - verify_started) * 1000
        return dict(
            preverified_native_replay_ms=native_ms,
            preverified_native_exact_equal=True,
            native_preverification_ms=before_ms,
            native_postverification_ms=after_ms,
            native_traces_verified_before_after=len(self.traces),
            native_persistent_buffers_unchanged=True,
            native_program_cache_unchanged=True,
            native_timing_includes=f"{len(self.traces)} native split-trace launches + fixed-I/O copies + {len(self.stages)} host Sinkhorn boundaries + live MoE route validation + final synchronization",
            native_timing_excludes="all allocation-safety checks + stage diagnostic readbacks + final-logit comparison + artifact writes",
        )

    def record(self, stage, label, tensor, expected):
        actual = self.drive.read(tensor)
        entry = layer_metrics(actual, expected, layer=stage["layer"], row=0)
        entry.update(stage=stage["name"], boundary=label, exact_equal=bool(torch.equal(actual, expected)))
        self.diagnostics.append(entry)

    def diagnostic_summary(self):
        unequal = [entry for entry in self.diagnostics if not entry["exact_equal"]]
        return dict(
            boundaries=len(self.diagnostics),
            unequal=len(unequal),
            first_unequal=unequal[0] if unequal else None,
            worst=sorted(unequal, key=lambda entry: entry["pcc"])[:3],
        )

    def close(self):
        import ttnn

        for trace_id in self.traces:
            ttnn.release_trace(self.drive.mesh, trace_id)
        self.traces = []


class FusedDecodeTrace(SplitDecodeTrace):
    """Fused HC: one attention/router trace and one expert trace per layer."""

    phase_names = ("engram", "attention_hc", "attention", "attention_post", "ffn_hc", "router", "experts", "ffn_post")

    def __init__(self, drive, stream, *, diagnostics=False, count_programs=False, granular=False):
        import ttnn

        if any(
            getattr(hc, "hc_backend", None) != "fused"
            for block in drive.model.blocks
            for hc in (block.attn_hc, block.ffn_hc)
        ):
            raise ValueError("Fused traces require fused HC on every block")
        if not all(isinstance(block.ffn, StreamingFFN) for block in drive.model.blocks):
            raise ValueError("Fused paging traces require streaming MoE")
        if drive.compressed_state is not None and any(
            hasattr(block.attention, "freeze_for_trace") and not block.attention.frozen for block in drive.model.blocks
        ):
            raise ValueError("Live compressed selections must be frozen before fixed-token trace planning")
        self.drive, self.input_stream = drive, stream
        self.stages, self.traces = [], []
        self.count_programs = count_programs
        self.program_counts_available = count_programs
        self.program_counts = dict(captured_programs=0, replay_copy_programs=0)
        self.diagnostics, self.collect_diagnostics = [], diagnostics
        self.granular = granular
        self.last_boundary_stats = []
        try:
            pre = drive.model.initial_pre
            for layer, block in enumerate(drive.model.blocks):
                stage, stream, pre = self.plan_layer(layer, block, stream, pre)
                self.stages.append(stage)
            self.head_stream, self.head_pre = ttnn.clone(stream), ttnn.clone(pre)
            self.output = ttnn.clone(drive.model.head(drive.model.blocks[-1].ffn_hc.pre(stream, pre)))
            # Warm every exact copy and phase key before the first trace exists.
            current, previous = self.input_stream, drive.model.initial_pre
            for stage in self.stages:
                self.counted(
                    lambda stage=stage, current=current, previous=previous: self.copy_inputs(stage, current, previous),
                    "replay_copy_programs",
                )
                self.part_a(stage)
                self.admit(stage, require_warm=True)
                self.part_b(stage)
                current, previous = stage["output"], stage["ffn_pre"]
            self.counted(lambda: self.copy_head(current, previous), "replay_copy_programs")
            self.head()
            for stage in self.stages:
                if granular:
                    stage["phase_traces"] = {}
                    for phase in self.phase_names:
                        stage["phase_traces"][phase] = self.capture(
                            lambda stage=stage, phase=phase: self.phase(stage, phase)
                        )
                        if phase == "router":
                            self.admit(stage, require_warm=True)
                else:
                    stage["a_trace"] = self.capture(lambda stage=stage: self.part_a(stage))
                    self.admit(stage, require_warm=True)
                    stage["b_trace"] = self.capture(lambda stage=stage: self.part_b(stage))
                print(f"Trace fused captured layer={stage['layer']}", flush=True)
            self.head_trace = self.capture(self.head)
        except BaseException:
            self.close()
            raise

    def plan_ffn(self, block, x):
        return block.ffn(x)

    def plan_layer(self, layer, block, stream, previous):
        import ttnn

        stage = dict(
            layer=layer,
            name="fused-layer",
            block=block,
            input=ttnn.clone(stream),
            previous=ttnn.clone(previous),
            engram=self.drive.model.engrams.get(layer),
            rows=self.drive.engram_buffers.get(layer),
        )
        residual = stage["engram"](stream, stage["rows"]) if stage["engram"] else stream
        attn_pre, attn_post, attn_comb = block.attn_hc.mixes(residual)
        attn_x = ttnn.rms_norm(
            block.attn_hc.pre(residual, previous),
            epsilon=self.drive.model.config.norm_eps,
            weight=block.attn_norm,
            compute_kernel_config=block.attn_hc.kernel,
        )
        attn_output = block.attention(attn_x)
        mid = block.attn_hc.post(attn_output, residual, attn_post, attn_comb)
        ffn_pre, ffn_post, ffn_comb = block.ffn_hc.mixes(mid)
        ffn_x = ttnn.rms_norm(
            block.ffn_hc.pre(mid, attn_pre),
            epsilon=self.drive.model.config.norm_eps,
            weight=block.ffn_norm,
            compute_kernel_config=block.ffn_hc.kernel,
        )
        ffn_output = self.plan_ffn(block, ffn_x)
        output = block.ffn_hc.post(ffn_output, mid, ffn_post, ffn_comb)
        for name, value in dict(
            residual=residual,
            attn_pre=attn_pre,
            attn_post=attn_post,
            attn_comb=attn_comb,
            attn_x=attn_x,
            attn_output=attn_output,
            mid=mid,
            ffn_pre=ffn_pre,
            ffn_post=ffn_post,
            ffn_comb=ffn_comb,
            ffn_output=ffn_output,
            output=output,
        ).items():
            stage[name] = ttnn.clone(value)
        router = block.ffn.backend.router
        stage["route_buffers"] = {
            name: ttnn.clone(getattr(router, name))
            for name in ("_picks", "_weights", "_tiled_indices", "_tiled_weights")
        }
        if self.collect_diagnostics:
            stage["expected_output"] = self.drive.read(output).clone()
        return stage, output, ffn_pre

    def copy_inputs(self, stage, stream, previous):
        import ttnn

        ttnn.copy(stream, stage["input"])
        ttnn.copy(previous, stage["previous"])

    def copy_head(self, stream, pre):
        import ttnn

        ttnn.copy(stream, self.head_stream)
        ttnn.copy(pre, self.head_pre)

    def phase(self, stage, name):
        import ttnn

        block = stage["block"]
        if name == "engram":
            value = stage["engram"](stage["input"], stage["rows"]) if stage["engram"] else stage["input"]
            ttnn.copy(value, stage["residual"])
        elif name == "attention_hc":
            values = block.attn_hc.mixes(stage["residual"])
            for key, value in zip(("attn_pre", "attn_post", "attn_comb"), values):
                ttnn.copy(value, stage[key])
            x = block.attn_hc.pre(stage["residual"], stage["previous"])
            ttnn.copy(
                ttnn.rms_norm(
                    x,
                    epsilon=self.drive.model.config.norm_eps,
                    weight=block.attn_norm,
                    compute_kernel_config=block.attn_hc.kernel,
                ),
                stage["attn_x"],
            )
        elif name == "attention":
            ttnn.copy(block.attention(stage["attn_x"]), stage["attn_output"])
        elif name == "attention_post":
            ttnn.copy(
                block.attn_hc.post(stage["attn_output"], stage["residual"], stage["attn_post"], stage["attn_comb"]),
                stage["mid"],
            )
        elif name == "ffn_hc":
            values = block.ffn_hc.mixes(stage["mid"])
            for key, value in zip(("ffn_pre", "ffn_post", "ffn_comb"), values):
                ttnn.copy(value, stage[key])
            x = block.ffn_hc.pre(stage["mid"], stage["attn_pre"])
            x = ttnn.rms_norm(
                x,
                epsilon=self.drive.model.config.norm_eps,
                weight=block.ffn_norm,
                compute_kernel_config=block.ffn_hc.kernel,
            )
            backend = block.ffn.backend
            ttnn.copy(x, backend.replicated_input)
            backend.replicated_input.update_tensor_topology(backend.replicated_input_topology)
        elif name == "router":
            backend = block.ffn.backend
            router = backend.router
            router.forward(backend.replicated_input)
            if not hasattr(router, "_tiled_indices"):
                router.materialize_tiled_outputs()
            _copy_router_outputs(router, stage["route_buffers"])
        elif name == "experts":
            backend = block.ffn.backend
            x = backend.replicated_input
            if block.ffn.input_quantization:
                from .attention import quantize_activation

                x = quantize_activation(x)
            try:
                routed = backend.routed(x, backend.router._weights, backend.router._picks)
                shared = backend.shared_expert(x)
                ttnn.copy(backend.combine(ttnn.add(ttnn.typecast(routed, ttnn.float32), shared)), stage["ffn_output"])
            finally:
                backend._covered_pick_count = None
        elif name == "ffn_post":
            ttnn.copy(
                block.ffn_hc.post(stage["ffn_output"], stage["mid"], stage["ffn_post"], stage["ffn_comb"]),
                stage["output"],
            )
        else:
            raise ValueError("Unknown fused trace phase")

    def part_a(self, stage):
        for phase in self.phase_names[:6]:
            self.phase(stage, phase)

    def part_b(self, stage):
        for phase in self.phase_names[6:]:
            self.phase(stage, phase)

    def admit(self, stage, *, require_warm):
        ffn = stage["block"].ffn
        started = time.perf_counter()
        picks = ffn.backend.router.route_readback()
        misses, paging_ms = ffn.pager.ensure_resident(picks)
        ffn.last_picks = ffn.validate_routes()
        result = dict(
            layer=stage["layer"], misses=misses, paging_ms=paging_ms, boundary_ms=(time.perf_counter() - started) * 1000
        )
        if require_warm and misses:
            raise RuntimeError("Warm fused trace replay encountered actual paging misses")
        return result

    def replay(self, stream, *, require_warm=True, measure_stages=False):
        import ttnn

        totals, rows = {}, []

        def run(name, function):
            if not measure_stages:
                return function()
            started = time.perf_counter()
            result = function()
            ttnn.synchronize_device(self.drive.mesh)
            totals[name] = totals.get(name, 0.0) + (time.perf_counter() - started) * 1000
            return result

        current, previous = stream, self.drive.model.initial_pre
        for stage in self.stages:
            run("input_copies", lambda: self.copy_inputs(stage, current, previous))
            if self.granular:
                for name, trace_id in stage["phase_traces"].items():
                    label = (
                        (
                            "compressed_attention"
                            if self.drive.model.config.compress_ratios[stage["layer"]]
                            else "window_attention"
                        )
                        if name == "attention"
                        else name
                    )
                    if name == "engram" and stage["engram"] is None:
                        label = "residual_copy"
                    run(
                        label,
                        lambda trace_id=trace_id: ttnn.execute_trace(
                            self.drive.mesh, trace_id, cq_id=0, blocking=False
                        ),
                    )
                    if name == "router":
                        rows.append(
                            run("host_route_admission_validation", lambda: self.admit(stage, require_warm=require_warm))
                        )
            else:
                run(
                    "attention_hc_router_A",
                    lambda: ttnn.execute_trace(self.drive.mesh, stage["a_trace"], cq_id=0, blocking=False),
                )
                rows.append(
                    run("host_route_admission_validation", lambda: self.admit(stage, require_warm=require_warm))
                )
                run(
                    "experts_hc_B",
                    lambda: ttnn.execute_trace(self.drive.mesh, stage["b_trace"], cq_id=0, blocking=False),
                )
            if self.collect_diagnostics:
                self.record(stage, "replay-output", stage["output"], stage["expected_output"])
            current, previous = stage["output"], stage["ffn_pre"]
        run("head_input_copies", lambda: self.copy_head(current, previous))
        run("head", lambda: ttnn.execute_trace(self.drive.mesh, self.head_trace, cq_id=0, blocking=False))
        self.last_boundary_stats, self.last_stage_timings = rows, totals
        return self.output
