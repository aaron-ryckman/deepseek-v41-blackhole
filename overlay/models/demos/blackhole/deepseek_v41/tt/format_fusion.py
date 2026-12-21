# SPDX-License-Identifier: Apache-2.0
"""Opt-in producer formats that preserve the existing decode payloads."""
import os

SWITCH = "QWEN38_DS41_FMT_FUSE"
ROWS = (5, 9)


def enabled(environ=None):
    if (os.environ if environ is None else environ).get(SWITCH, "0") != "1":
        return False
    from .fused.kernel_variants import kernel_variants_enabled

    return kernel_variants_enabled()


def prepare_routing_shadows(view):
    """Allocate separate per-router native-MoE landing buffers before capture."""
    if not enabled() or view.rows not in ROWS or getattr(view.router, "_top_k", 6) != 6:
        return False
    from .moe_router import DS41FusedRouter
    if not isinstance(view.router, DS41FusedRouter):
        return False
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

    shadows = tuple(fp.allocate((view.rows, 6), dtype, ttnn.ROW_MAJOR_LAYOUT,
        view.mesh, view.routing_memory) for dtype in (ttnn.bfloat16, ttnn.uint16))
    for tensor in shadows:
        fp.stamp_topology(tensor, view.router.picks_output)
        if tensor.memory_config() != view.routing_memory or tensor.device() != view.mesh or not tensor.is_allocated():
            raise ValueError("Routing publication must use the backend's allocated drain layout")
    view.router._fmt_route_shadows = shadows
    view.router._fmt_route_memory = view.routing_memory
    view.router._fmt_route_sources = None
    return True


def publication_kwargs(router):
    shadows = getattr(router, "_fmt_route_shadows", None)
    return {"routing_outputs": shadows} if enabled() and shadows is not None else {}


def remember_primary(router, outputs):
    if enabled() and getattr(router, "_fmt_route_shadows", None) is not None:
        router._fmt_route_sources = (outputs[0], outputs[1])


def routing_inputs(router, weights, picks, routing_memory):
    """Use shadows only for the exact primary values that published them."""
    if not enabled():
        return None
    sources = getattr(router, "_fmt_route_sources", None)
    shadows = getattr(router, "_fmt_route_shadows", None)
    if sources is None or shadows is None or weights is not sources[0] or picks is not sources[1]:
        return None
    if getattr(router, "_fmt_route_memory", None) != routing_memory:
        raise ValueError("Routing publication layout changed after capture preparation")
    for tensor in shadows:
        if tensor.memory_config() != routing_memory or not tensor.is_allocated():
            raise ValueError("Routing publication destination changed after preparation")
    return shadows


def hc_input_shard_enabled(pre, streams):
    if not enabled() or int(streams.shape[1]) not in ROWS:
        return False
    from .fused import hc_fast
    return pre is hc_fast.hc_pre_rows


def plan_metadata(plan):
    """Emit one configuration receipt per enabled row plan, before trace capture."""
    if not enabled() or plan.prefill or plan.rows not in ROWS:
        return None
    routers = sum(getattr(view.router, "_fmt_route_shadows", None) is not None for view in plan.views)
    own = sum(bool(plan.config.compress_ratios[layer]) for layer in range(plan.layers))
    return dict(rows=plan.rows, routers=routers, routing_copies_avoided=2 * routers,
        hc_input_reshards_avoided=2 * plan.layers, own_transposes_avoided=own,
        count_class="source configuration; preflight checks actual native operation deltas")
