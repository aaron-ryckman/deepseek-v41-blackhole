"""Expert-major MoE inside one wide traced encoder pass.

Attention and the hyper-connection stay on a captured 32-row program, one
group at a time. The routed MoE for every group of the pass is one captured
program at the admitted width (64 or 128). 256 rows clash L1 and stay refused.

The switch is off unless QWEN38_DS41_PROMPT_EXPERT_MAJOR_TRACED=1, and it does
nothing unless QWEN38_DS41_PROMPT_TRACE_ROWS is 64 or 128. Width 32 keeps the
captured segment byte for byte.
"""

import json

SWITCH = "QWEN38_DS41_PROMPT_EXPERT_MAJOR_TRACED"
MICRO = 32
RANKS = 6
HIDDEN = 5120
ADMITTED = (64, 128)

# The 128-row MoE must fit alongside the resident 32-row plan.
L1_FIT_ROWS = 128
L1_FIT_CB_END = 473088
L1_FIT_ALLOCATOR_CEILING = 490624


def enabled():
    from .fidelity import env_on

    return env_on(SWITCH)


def armed(width=None):
    """True only when the switch is on and the admitted width is 64 or 128."""
    if not enabled():
        return False
    if width is None:
        from .prompt_trace import admitted_rows

        width = admitted_rows()
    return width in ADMITTED


def l1_free_at_fit():
    """Measured free bytes between the 128-row CB end and the lowest L1 buffer."""
    return L1_FIT_ALLOCATOR_CEILING - L1_FIT_CB_END


def layer_steps(groups):
    """One layer: every group's pre, one wide MoE, every group's post."""
    steps = [("pre", group) for group in range(groups)]
    steps.append(("moe", None))
    steps.extend(("post", group) for group in range(groups))
    return tuple(steps)


def pass_steps(layers, groups):
    """Whole encoder pass, then the boundary prefix that appends the last KV source.

    ``layers`` is the encoder-layer count. The boundary's layer index is that
    count, and it is not a reserved body.
    """
    steps = []
    for layer in range(layers):
        steps.extend((kind, layer, group) for kind, group in layer_steps(groups))
    steps.extend(("boundary", layers, group) for group in range(groups))
    return tuple(steps)


def count_experts(rows):
    """Unique expert ids in half 0, summed over layers.

    ``rows`` is the route book shape ``[2][layers][nrows][6]``. Half 0 is the
    true picks. An expert selected on many rows counts once per layer.
    """
    if not rows:
        return 0
    total = 0
    for layer in rows[0]:
        ids = set()
        for row in layer:
            for expert in row:
                ids.add(int(expert))
        total += len(ids)
    return total


def note_expert_major(passes, experts):
    """Count one wide pass. No-op unless stats are on and the pass is armed."""
    from .fidelity import COUNTERS, stats_enabled

    if not stats_enabled() or not armed():
        return
    COUNTERS.add(expert_major_em_traced_passes=int(passes), expert_major_em_experts=int(experts))


def note_expert_major_routes(rows):
    note_expert_major(1, count_experts(rows))


def traced_bounds(groups):
    """Device time of ``groups`` separate 32-row traces, and the host timing bounds.

    Not a measured speed for this path. Expert-major saves weight traffic only.
    """
    from .prompt_trace import FINISH_MS, PREPARE_MS, REPLAY_DEVICE_MS, REPLAY_MS, removed_ms

    low, high = removed_ms(groups)
    return {
        "groups": int(groups),
        "micro_wall_ms": REPLAY_MS,
        "micro_device_ms": REPLAY_DEVICE_MS,
        "wide_device_ms": REPLAY_DEVICE_MS * groups,
        "wide_low_ms_per_32": low,
        "wide_high_ms_per_32": high,
        "finish_ms": FINISH_MS,
        "prepare_ms": PREPARE_MS,
    }


def run_locked(pager, layers, groups, step):
    """Hold one body snapshot across every sub-program of one wide pass.

    ``step(kind, layer, group)`` runs in ``pass_steps`` order. A second
    ``reserve_segment`` of these bodies in the same token still raises.
    """
    rolling = getattr(pager, "publication_mode", "boundary") == "rolling"
    ticket = None
    bodies = list(range(int(layers)))
    try:
        if rolling:
            if not bodies:
                raise RuntimeError("expert-major pass has no encoder bodies")
            ticket = pager.reserve_segment(bodies, body_layers=bodies)
        for kind, layer, group in pass_steps(layers, groups):
            step(kind, layer, group)
    finally:
        if ticket is not None:
            pager.complete_segment(ticket, release_bodies=True)


def snapshot_tensors(plan):
    """Live tensors one group must restore before its next layer.

    Slots, the shared slab, and picked pages. Not ``cards.last`` and not the
    positional KV ring: row 0 of the next group reads the ``last`` this group
    just wrote, and the KV slots accumulate.
    """
    found = []
    seen = set()
    banned = set()
    cards = getattr(plan, "cards", None)
    if cards is not None:
        for value in _walk(getattr(cards, "last", None)):
            banned.add(id(value))

    def add(value):
        for tensor in _walk(value):
            if not hasattr(tensor, "shape"):
                continue
            ident = id(tensor)
            if ident in seen or ident in banned:
                continue
            seen.add(ident)
            found.append(tensor)

    for slot in getattr(plan, "_prompt_slots", ()) or ():
        add(slot.get())
    for name in ("slabs", "selected", "masks", "slab_segments", "narrow_masks"):
        add(getattr(plan, name, None))
    if cards is not None:
        add(getattr(cards, "picked", None))
    return found


def _walk(value):
    if value is None:
        return
    if isinstance(value, dict):
        for item in value.values():
            yield from _walk(item)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _walk(item)
        return
    yield value


def segment_start(plan, layer):
    """Segment index whose first layer is ``layer``, or None."""
    for index, layers in enumerate(getattr(plan, "segment_layers", ()) or ()):
        if layers and layers[0] == layer:
            return index
    return None


def publish_segment_mask(plan, layer):
    """The mask block ``segment`` runs when ``index > 0``, before attention.

    Prefill halves already published the narrow segment inside select, and this
    copies that skip. The block is duplicated so ``segment`` itself stays the
    captured program.
    """
    index = segment_start(plan, layer)
    if not index:
        return
    import ttnn

    source_index = plan.segment_source[index]
    if plan.cards is None or source_index is None:
        return
    source = plan.sources[source_index]
    if plan.per_row:
        if not plan.prefill_half:
            if not plan.direct_narrow_enabled():
                valid = plan.valid_late if plan.skip and source >= plan.encoder_layers else plan.valid
                ttnn.copy(ttnn.concat((valid, plan.selected[source]), dim=-1), plan.masks[source])
                plan._publish_own(source)
        return
    selected = ttnn.repeat(plan.selected[source], (1, plan.rows, 1, 1))
    valid = plan.valid_late if plan.skip and source >= plan.encoder_layers else plan.valid
    ttnn.copy(ttnn.concat((valid, selected), dim=-1), plan.masks[source])


def _row_axis(shape, micro):
    for index, size in enumerate(shape):
        if size == micro:
            return index
    raise RuntimeError(f"tensor shape {shape} has no {micro}-row axis")


def _as_dram(tensor):
    """A DRAM copy. Resident L1 is the 32-row plan plus the MoE trace's own scratch."""
    import ttnn

    cloned = ttnn.clone(tensor)
    if cloned.memory_config() == ttnn.DRAM_MEMORY_CONFIG:
        return cloned
    moved = ttnn.to_memory_config(cloned, ttnn.DRAM_MEMORY_CONFIG)
    if moved is not cloned:
        ttnn.deallocate(cloned)
    return moved


def _own(plan, tensor):
    plan._expert_major_owned.append(tensor)
    return tensor


def allocate(plan):
    """DRAM buffers for the extra programs. Called before ``frozen``."""
    import ttnn

    groups = int(plan.prompt_trace_groups)
    layers = int(plan.encoder_layers)
    if groups < 2 or layers < 1:
        raise RuntimeError("expert-major traced pass needs groups and encoder layers")
    residual = plan.store["residual"]
    previous = plan.store["pre"]
    router = plan.views[0].router
    weights = router._weights
    picks = router._picks if router._picks is not None else router.picks_output
    if weights is None or picks is None or router._true_picks is None:
        raise RuntimeError("expert-major traced pass needs a warmed router")
    plan._expert_major_owned = []
    plan.store["expert_major_streams"] = _as_dram(residual)
    plan.store["expert_major_previous"] = _as_dram(previous)
    plan.store["expert_major_mids"] = _as_dram(residual)
    plan.store["expert_major_following"] = _as_dram(previous)
    plan.store["expert_major_hc_post"] = _as_dram(plan.store["post"])
    plan.store["expert_major_comb"] = _as_dram(plan.store["comb"])
    plan.store["expert_major_x"] = _as_dram(plan.store["x"])
    plan.store["expert_major_weights"] = _as_dram(weights)
    plan.store["expert_major_picks"] = _as_dram(picks)
    plan.store["expert_major_wide_x"] = _wide(plan, plan.store["x"])
    plan.store["expert_major_wide_picks"] = _wide(plan, router.picks_output)
    plan.store["expert_major_wide_scores"] = _wide(plan, weights)
    plan.store["expert_major_wide_output"] = _wide(plan, plan.planes)
    plan._expert_major_streams = [_own(plan, _as_dram(residual)) for _ in range(groups)]
    plan._expert_major_following = [_own(plan, _as_dram(previous)) for _ in range(groups)]
    plan._expert_major_mids = [_own(plan, _as_dram(residual)) for _ in range(groups)]
    plan._expert_major_hc_post = [_own(plan, _as_dram(plan.store["post"])) for _ in range(groups)]
    plan._expert_major_comb = [_own(plan, _as_dram(plan.store["comb"])) for _ in range(groups)]
    plan._expert_major_x = [_own(plan, _as_dram(plan.store["x"])) for _ in range(groups)]
    plan._expert_major_weights = [_own(plan, _as_dram(weights)) for _ in range(groups)]
    plan._expert_major_picks_group = [_own(plan, _as_dram(picks)) for _ in range(groups)]
    plan._expert_major_route_picks = [
        [_own(plan, _as_dram(view.router.picks_output)) for view in plan.views[:layers]] for _ in range(groups)
    ]
    plan._expert_major_route_true = [
        [_own(plan, _as_dram(view.router._true_picks)) for view in plan.views[:layers]] for _ in range(groups)
    ]
    live = snapshot_tensors(plan)
    plan._expert_major_snap_live = live
    plan._expert_major_snap = [[_own(plan, _as_dram(tensor)) for tensor in live] for _ in range(groups)]
    plan._expert_major_ready = True
    plan._expert_major_armed = False
    print(
        json.dumps({"event": "expert_major_allocate", "groups": groups, "layers": layers, "snapshots": len(live)}),
        flush=True,
    )


def _wide(plan, micro_tensor):
    import ttnn

    groups = int(plan.prompt_trace_groups)
    axis = _row_axis(tuple(micro_tensor.shape), plan.rows)
    parts = [_as_dram(micro_tensor) for _ in range(groups)]
    packed = ttnn.concat(parts, dim=axis)
    # Keep the inputs. A concat result can alias them, and freeing an input would drop the wide buffer.
    for part in parts:
        if part is not packed:
            plan._expert_major_owned.append(part)
    if packed.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
        moved = ttnn.to_memory_config(packed, ttnn.DRAM_MEMORY_CONFIG)
        if moved is not packed:
            ttnn.deallocate(packed)
        packed = moved
    return packed


def capture_pass(plan):
    """Capture the split programs and take them off the segment trace list."""
    layers = int(plan.encoder_layers)
    pre, post, moe = [], [], []
    for layer in range(layers):
        pre.append(plan.capture(lambda layer=layer: pre_program(plan, layer)))
        post.append(plan.capture(lambda layer=layer: post_program(plan, layer)))
        moe.append(plan.capture(lambda layer=layer: moe_program(plan, layer)))
    boundary = plan.capture(lambda: boundary_program(plan))
    ids = [*pre, *post, *moe, boundary]
    # Listed before the remove so a failed remove still frees them in close().
    plan._expert_major_trace_ids = list(ids)
    for trace_id in ids:
        plan.traces.remove(trace_id)
    plan._expert_major_pre = pre
    plan._expert_major_post = post
    plan._expert_major_moe = moe
    plan._expert_major_boundary = boundary
    plan._expert_major_armed = True
    plan.expert_major_replay = lambda: replay(plan)
    print(
        json.dumps(
            {
                "event": "expert_major_expert_major_traced",
                "layers": layers,
                "groups": int(plan.prompt_trace_groups),
                "traces": len(ids),
                "width": int(plan.rows) * int(plan.prompt_trace_groups),
            }
        ),
        flush=True,
    )


def pre_program(plan, layer):
    """Prefix, attention, FFN hyper-connection, router. No moe_compute."""
    import ttnn

    if layer == 0:
        streams, previous = plan.embedded_streams(), plan.initial_pre
    else:
        # DRAM stash into the L1 buffers the 32-row plan already keeps.
        ttnn.copy(plan.store["expert_major_streams"], plan.store["residual"])
        ttnn.copy(plan.store["expert_major_previous"], plan.store["pre"])
        streams, previous = plan.store["residual"], plan.store["pre"]
    context = plan.prefix(layer, streams, previous)
    publish_segment_mask(plan, layer)
    mids, following, post, comb, x = plan.attend_to_ffn(context)
    plan.keep("expert_major_mids", mids)
    plan.keep("expert_major_following", following)
    plan.keep("expert_major_hc_post", post)
    plan.keep("expert_major_comb", comb)
    plan.keep("expert_major_x", x)
    ttnn.copy(x, plan.ffn_input)
    plan.ffn_input.update_tensor_topology(plan.ffn_topology)
    weights, picks = plan.views[layer].router.forward(plan.ffn_input)
    plan.keep("expert_major_weights", weights)
    plan.keep("expert_major_picks", picks)


def post_program(plan, layer):
    """32-row reduce, shared expert, and the FFN hyper-connection after the MoE."""
    import ttnn

    view = plan.views[layer]
    backend = plan.model.blocks[layer].ffn.backend
    ttnn.copy(plan.store["expert_major_x"], plan.ffn_input)
    plan.ffn_input.update_tensor_topology(plan.ffn_topology)
    ttnn.copy(plan.store["expert_major_mids"], plan.store["residual"])
    ttnn.copy(plan.store["expert_major_hc_post"], plan.store["post"])
    ttnn.copy(plan.store["expert_major_comb"], plan.store["comb"])
    routed = _reduce_planes(view, view.output, plan.store["expert_major_weights"])
    total = ttnn.add(ttnn.typecast(routed, ttnn.float32), backend.shared_expert(plan.ffn_input))
    reduced = plan.reduce_experts(layer, total, backend)
    streams = plan.finish_ffn(layer, plan.store["residual"], plan.store["post"], plan.store["comb"], reduced)
    plan.keep("expert_major_streams", streams)


def moe_program(plan, layer):
    """One moe_compute over the packed groups. The host packed the wide buffers."""
    backend = plan.model.blocks[layer].ffn.backend
    wide_x = plan.store["expert_major_wide_x"]
    if hasattr(wide_x, "update_tensor_topology"):
        wide_x.update_tensor_topology(plan.ffn_topology)
    rows = int(plan.rows) * int(plan.prompt_trace_groups)
    _wide_moe(
        backend,
        wide_x,
        plan.store["expert_major_wide_picks"],
        plan.store["expert_major_wide_scores"],
        plan.store["expert_major_wide_output"],
        rows,
        slices=bool(getattr(plan, "card_slices", False)),
    )


def boundary_program(plan):
    """The encoder trace's last persist: prefix of the last KV source, no body."""
    import ttnn

    ttnn.copy(plan.store["expert_major_streams"], plan.store["residual"])
    ttnn.copy(plan.store["expert_major_previous"], plan.store["pre"])
    plan.persist(plan.prefix(plan.encoder_layers, plan.store["residual"], plan.store["pre"]))


def _reduce_planes(view, planes, weights):
    reducer = getattr(view, "routed_reducer", None)
    if reducer is not None:
        return reducer(planes, weights)
    import ttnn

    rows = planes.shape[1]
    tiled_scores = ttnn.to_layout(ttnn.reshape(weights, (1, 1, rows, RANKS)), ttnn.TILE_LAYOUT)
    coefficients = ttnn.permute(tiled_scores, (3, 0, 2, 1))
    tiled = ttnn.reshape(ttnn.to_layout(planes, ttnn.TILE_LAYOUT), (RANKS, 1, rows, HIDDEN))
    return ttnn.sum(ttnn.multiply(tiled, coefficients), dim=0, keepdim=True)


def _wide_moe(backend, wide_x, wide_picks, wide_scores, output, rows, *, slices):
    import ttnn
    from ttnn.operations.ccl import MoEActivationFunction

    from .card_slices import slice_only

    sparse = ttnn.reshape(ttnn.to_layout(wide_x, ttnn.ROW_MAJOR_LAYOUT), (1, rows, HIDDEN))
    if sparse.dtype != backend.activation_dtype:
        sparse = ttnn.typecast(sparse, backend.activation_dtype)
    shard = backend.routing_memory.shard_spec
    memory = ttnn.MemoryConfig(
        ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
        ttnn.BufferType.L1,
        ttnn.ShardSpec(shard.grid, [rows, RANKS], ttnn.ShardOrientation.ROW_MAJOR),
    )
    indices = ttnn.to_memory_config(ttnn.reshape(wide_picks, (rows, RANKS)), memory)
    scores = ttnn.to_memory_config(ttnn.reshape(wide_scores, (rows, RANKS)), memory)
    compute_options = _moe_options(backend, sparse, rows)
    skip_full = slice_only() and getattr(backend, "slice_bank", None) is not None
    with backend._lock:
        if backend._poisoned:
            raise RuntimeError("slot update failed; rebuild backend before reuse")
        if not skip_full:
            produced = ttnn.experimental.moe_compute(
                sparse,
                indices,
                scores,
                backend.table,
                backend.buffers["w0_w1"],
                backend.buffers["w2"],
                layer_id=0,
                output_height_shard_dim=backend.height_dim,
                intermediate_size=2304,
                has_bias=False,
                cluster_axis=0,
                topology=None,
                num_links=None,
                mux_core_range_set=None,
                optional_output_tensor=output,
                activation_type=MoEActivationFunction.SILU_CLAMPED,
                local_combine=not backend.local_output,
                packed_slot_mapping=True,
                zero_fill_non_owned_rows=True,
                **_bfp2_kwargs(backend),
                **compute_options,
            )
            for index in (0, 1, 2, 4):
                ttnn.deallocate(produced[index])
        if (slices or skip_full) and getattr(backend, "slice_bank", None) is not None:
            backend.slice_bank.run(
                sparse,
                indices,
                scores,
                output,
                compute_options=backend.routed_compute_options,
                zero_fill=skip_full,
            )


def _bfp2_kwargs(backend):
    if 320 not in backend.weight_tile_bytes.values():
        return {}
    return {
        "w0_w1_bfp2": backend.weight_tile_bytes["w0_w1"] == 320,
        "w2_bfp2": backend.weight_tile_bytes["w2"] == 320,
    }


def _moe_options(backend, sparse, rows):
    """Same helper decisions as ``routed``, at this program's row count.

    Cap-96 and direct-slot only qualify rows 5 and 9. The helpers switch does
    not look at rows, and the served env turns it on.
    """
    import os

    import ttnn

    compute_options = dict(backend.routed_compute_options)
    if backend.capacity == 96 and os.environ.get("QWEN38_DS41_MOE_CAP96") == "1":
        from .moe_cap96 import cap96_helper_enabled

        compute_options = dict(
            compute_options,
            helper_cores=cap96_helper_enabled(
                capacity=backend.capacity,
                rows=rows,
                hidden_size=sparse.shape[-1],
                intermediate_size=2304,
                ring_size=backend.ring_size,
                local_output=backend.local_output,
                bf4_weights=(
                    all(backend.weight_tile_bytes[name] == 576 for name in ("w0_w1", "w2"))
                    and all(backend.buffers[name].dtype == ttnn.bfloat4_b for name in ("w0_w1", "w2"))
                    and not compute_options.get("w0_w1_bfp2", False)
                    and not compute_options.get("w2_bfp2", False)
                ),
                bf16_activations=sparse.dtype == ttnn.bfloat16,
                bf16_intermediates=(compute_options.get("intermediate_dtype") or ttnn.bfloat16) == ttnn.bfloat16,
                fp32_dest_acc_en=compute_options.get("fp32_dest_acc_en", False),
                num_shared_experts=compute_options.get("num_shared_experts_per_device") or 0,
                prefill_rings=compute_options.get("prefill_rings", 0),
                compute_only=compute_options.get("compute_only", False),
            ),
        )
    if os.environ.get("QWEN38_DS41_MOE_HELPERS") == "1":
        from .fidelity import note_paired_moe_helpers_apply
        from .moe_helpers import effective_bfp2, formats_match, paired_helpers_enabled

        w01_bfp2, w2_bfp2 = effective_bfp2(backend.weight_tile_bytes, compute_options)
        if paired_helpers_enabled(
            hidden_size=sparse.shape[-1],
            intermediate_size=2304,
            ring_size=backend.ring_size,
            local_output=backend.local_output,
            formats_match=formats_match(
                w0_w1_dtype=backend.buffers["w0_w1"].dtype,
                w2_dtype=backend.buffers["w2"].dtype,
                w0_w1_tile_bytes=backend.weight_tile_bytes["w0_w1"],
                w2_tile_bytes=backend.weight_tile_bytes["w2"],
                w0_w1_bfp2=w01_bfp2,
                w2_bfp2=w2_bfp2,
                bf4_dtype=ttnn.bfloat4_b,
            ),
            bf16_activations=sparse.dtype == ttnn.bfloat16,
            bf16_intermediates=(compute_options.get("intermediate_dtype") or ttnn.bfloat16) == ttnn.bfloat16,
            fp32_dest_acc_en=compute_options.get("fp32_dest_acc_en", False),
            has_bias=bool(compute_options.get("has_bias", False)),
            num_shared_experts=compute_options.get("num_shared_experts_per_device") or 0,
            prefill_rings=compute_options.get("prefill_rings", 0),
            compute_only=compute_options.get("compute_only", False),
        ):
            compute_options = dict(compute_options, helper_cores=True)
            note_paired_moe_helpers_apply()
    if backend.capacity == 96 and os.environ.get("QWEN38_DS41_MOE_DIRECT_SLOT") == "1":
        from .moe_startup import moe_startup_options

        compute_options = dict(
            compute_options,
            **moe_startup_options(
                capacity=backend.capacity,
                rows=rows,
                hidden_size=sparse.shape[-1],
                intermediate_size=2304,
                ring_size=backend.ring_size,
                local_output=backend.local_output,
                bf4_w01=(
                    backend.weight_tile_bytes["w0_w1"] == 576
                    and backend.buffers["w0_w1"].dtype == ttnn.bfloat4_b
                    and not compute_options.get("w0_w1_bfp2", False)
                ),
                bf4_w2=(
                    backend.weight_tile_bytes["w2"] == 576
                    and backend.buffers["w2"].dtype == ttnn.bfloat4_b
                    and not compute_options.get("w2_bfp2", False)
                ),
                bf2_w2=compute_options.get("w2_bfp2", False),
                bf16_activations=sparse.dtype == ttnn.bfloat16,
                bf16_intermediates=(compute_options.get("intermediate_dtype") or ttnn.bfloat16) == ttnn.bfloat16,
                fp32_dest_acc_en=compute_options.get("fp32_dest_acc_en", False),
                num_shared_experts=compute_options.get("num_shared_experts_per_device") or 0,
                prefill_rings=compute_options.get("prefill_rings", 0),
                compute_only=compute_options.get("compute_only", False),
                helper_cores=compute_options.get("helper_cores", False),
            ),
        )
    return compute_options


def replay(plan):
    """Run one armed wide pass. The caller already began the pager token."""
    import ttnn
    from time import perf_counter

    groups = int(plan.prompt_trace_groups)
    layers = int(plan.encoder_layers)
    walls = []
    plan._expert_major_pass = True
    try:
        def step(kind, layer, group):
            started = perf_counter()
            if kind == "pre":
                _replay_pre(plan, layer, group)
            elif kind == "moe":
                _replay_moe(plan, layer, groups)
            elif kind == "post":
                _replay_post(plan, layer, group)
            elif kind == "boundary":
                _replay_boundary(plan, group)
            else:
                raise RuntimeError(f"unknown expert-major step {kind}")
            walls.append(int((perf_counter() - started) * 1e9))

        run_locked(plan.pager, layers, groups, step)
        _assemble_routes(plan, groups, layers)
        plan.apply_prompt_lengths()
        plan.budget["expert_major_em_traced"] = 1
        return (len(walls), walls, len(walls), 0, 0)
    except BaseException:
        plan._expert_major_pass = False
        raise


def _copy(src, dest):
    import ttnn

    ttnn.copy(src, dest)


def _replay_pre(plan, layer, group):
    import ttnn

    if layer == 0:
        plan.install_prompt_group(group)
    else:
        _restore_snapshot(plan, group)
        _copy(plan._expert_major_streams[group], plan.store["expert_major_streams"])
        _copy(plan._expert_major_following[group], plan.store["expert_major_previous"])
    ttnn.execute_trace(plan.mesh, plan._expert_major_pre[layer], cq_id=0, blocking=True)
    _save_snapshot(plan, group)
    _copy(plan.store["expert_major_mids"], plan._expert_major_mids[group])
    _copy(plan.store["expert_major_following"], plan._expert_major_following[group])
    _copy(plan.store["expert_major_hc_post"], plan._expert_major_hc_post[group])
    _copy(plan.store["expert_major_comb"], plan._expert_major_comb[group])
    _copy(plan.store["expert_major_x"], plan._expert_major_x[group])
    _copy(plan.store["expert_major_weights"], plan._expert_major_weights[group])
    _copy(plan.store["expert_major_picks"], plan._expert_major_picks_group[group])
    router = plan.views[layer].router
    _copy(router.picks_output, plan._expert_major_route_picks[group][layer])
    _copy(router._true_picks, plan._expert_major_route_true[group][layer])


def _replay_moe(plan, layer, groups):
    import ttnn

    _pack(plan, [plan._expert_major_x[group] for group in range(groups)], plan.store["expert_major_wide_x"])
    _pack(plan, [plan._expert_major_picks_group[group] for group in range(groups)], plan.store["expert_major_wide_picks"])
    _pack(plan, [plan._expert_major_weights[group] for group in range(groups)], plan.store["expert_major_wide_scores"])
    wide_x = plan.store["expert_major_wide_x"]
    if hasattr(wide_x, "update_tensor_topology"):
        wide_x.update_tensor_topology(plan.ffn_topology)
    ttnn.execute_trace(plan.mesh, plan._expert_major_moe[layer], cq_id=0, blocking=True)


def _replay_post(plan, layer, group):
    import ttnn

    micro = plan.rows
    start = group * micro
    block = ttnn.clone(plan.store["expert_major_wide_output"][:, start : start + micro, :])
    _copy(block, plan.planes)
    ttnn.deallocate(block)
    _copy(plan._expert_major_mids[group], plan.store["expert_major_mids"])
    _copy(plan._expert_major_hc_post[group], plan.store["expert_major_hc_post"])
    _copy(plan._expert_major_comb[group], plan.store["expert_major_comb"])
    _copy(plan._expert_major_x[group], plan.store["expert_major_x"])
    _copy(plan._expert_major_weights[group], plan.store["expert_major_weights"])
    ttnn.execute_trace(plan.mesh, plan._expert_major_post[layer], cq_id=0, blocking=True)
    _copy(plan.store["expert_major_streams"], plan._expert_major_streams[group])


def _replay_boundary(plan, group):
    import ttnn

    _restore_snapshot(plan, group)
    _copy(plan._expert_major_streams[group], plan.store["expert_major_streams"])
    _copy(plan._expert_major_following[group], plan.store["expert_major_previous"])
    ttnn.execute_trace(plan.mesh, plan._expert_major_boundary, cq_id=0, blocking=True)


def _pack(plan, parts, dest):
    import ttnn

    axis = _row_axis(tuple(parts[0].shape), plan.rows)
    packed = ttnn.concat(list(parts), dim=axis)
    ttnn.copy(packed, dest)
    ttnn.deallocate(packed)


def _save_snapshot(plan, group):
    for live, saved in zip(plan._expert_major_snap_live, plan._expert_major_snap[group]):
        _copy(live, saved)


def _restore_snapshot(plan, group):
    for live, saved in zip(plan._expert_major_snap_live, plan._expert_major_snap[group]):
        _copy(saved, live)


def _assemble_routes(plan, groups, layers):
    import ttnn

    for group in range(groups):
        parts = [plan._expert_major_route_picks[group][layer] for layer in range(layers)]
        parts += [plan._expert_major_route_true[group][layer] for layer in range(layers)]
        merged = ttnn.concat(parts, dim=0)
        ttnn.copy(merged, plan._prompt_route_stash[group])
        ttnn.deallocate(merged)


def release(plan):
    """Free programs that were taken off ``plan.traces``, and the DRAM stashes."""
    import ttnn

    failure = None
    traces = getattr(plan, "traces", ()) or ()
    for trace_id in list(getattr(plan, "_expert_major_trace_ids", ()) or ()):
        if trace_id in traces:
            continue
        try:
            ttnn.release_trace(plan.mesh, trace_id)
        except BaseException as error:
            failure = failure or error
    plan._expert_major_trace_ids = []
    for tensor in list(getattr(plan, "_expert_major_owned", ()) or ()):
        try:
            ttnn.deallocate(tensor)
        except BaseException as error:
            failure = failure or error
    plan._expert_major_owned = []
    if failure is not None:
        raise failure
