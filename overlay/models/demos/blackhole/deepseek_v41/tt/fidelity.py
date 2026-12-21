# SPDX-License-Identifier: Apache-2.0
"""Per-request fidelity counters. Default off: callers read the env at use, not at import.

Rank weights stand in for gate mass until a gate readback is on. Host bookkeeping only;
this module does not import torch or the device runtime.
"""

from __future__ import annotations

import os
from threading import Lock

# Mean normalized gate weight by pick rank in early layers. Device weights sum to the
# route scale (1.5); these are already normalized and sum to 1.
RANK_WEIGHTS = (0.2809, 0.2003, 0.1588, 0.1342, 0.1183, 0.1075)

_FID_PREFIX = "QWEN38_DS41_FID_"
_QKPV_NATIVE = "QWEN38_DS41_QKPV_NATIVE_N4"

# Counts are ints. Mass and milliseconds are floats, so a delta keeps the type.
_COUNT_FIELDS = (
    "passes",
    "committed_rows",
    # A pass that proposed nothing, and an injection that put the draft cursor
    # back on the target. Both stay visible with FID_STATS so a one-row stretch
    # is either zero proposals or a resync, not a silent acceptance of 0.
    "draft_proposals_zero_passes",
    "draft_position_resyncs",
    "early_picks",
    "slice_picks",
    "slice_picks_r1",
    "zero_picks",
    "wait_count",
    "wait_timeouts",
    "wait_pages",
    "priority_requests",
    "bypass_requests",
    "exact_replays",
    "exact_loaded",
    "exact_left",
    "exact_rows",
    "exact_flips",
    "exact_committed_flips",
    "sample_replays",
    "esc_windows",
    "esc_passes",
    "esc_tokens",
    "esc_closed",
    "esc_close_triggers",
    "esc_close_flips",
    "esc_close_served_closes",
    "loads_completed",
    "background_enqueued_total",
    "published_total",
    "counter_errors",
    # Idle prefetch. Always present so a stats snapshot shows them; they stay
    # zero while QWEN38_DS41_FID_PREFETCH is off.
    "prefetch_enqueued",
    "prefetch_issued",
    "prefetch_hits",
    "prefetch_wasted",
    "prefetch_dropped",
    # Pinned-expert picks. Hidden from snapshots unless a pin switch is on,
    # so a stats-only request keeps the default field list.
    "pin_full",
    "pin_slice",
    "pin_prompt_full",
    "pin_prompt_slice",
    # Optional kernel counters appear while the matching switch is on, so a stats-only
    # request keeps the default field list.
    "decode_fmt",
    "decode_hc_share",
    "decode_cap96",
    "decode_direct",
    "decode_route_cache",
    "decode_inline",
    "decode_prompt_finish",
    # Early prompt writes and decode host roles.
    "dispatch_prompt_write_early",
    "dispatch_host_roles_decode",
    # Slice read configuration and Engram lookup.
    "memory_slice_rings",
    "memory_slice_rings_apply",
    "memory_slice_rings_refuse",
    "memory_engram_hash_last",
    "memory_engram_hash_reuse",
    "memory_engram_hash_resubmit",
    "memory_engram_advise",
    "memory_engram_advise_batch",
    "memory_engram_advise_fallback",
    # Paired helpers. Hidden unless that switch is on.
    "paired_moe_helpers",
    "paired_moe_helpers_apply",
    # Mesh locks and native route booking.
    "submission_mesh_lock_split",
    "submission_mesh_lock_split_wait",
    "submission_route_book_native",
    "submission_route_book_native_apply",
    # Device draft handoff. Hidden unless that switch is on.
    "draft_handoff_passes",
    "draft_handoff_fallbacks",
    # Fused HC pre + RMSNorm. Hidden unless that switch is on.
    "hc_norm_fuse_passes",
    "hc_norm_fuse_apply",
    "hc_norm_fuse_fallback",
    # Striped top-k and HC post pages. Hidden unless that switch is on.
    "kernel_stripe_passes",
    "kernel_stripe_apply",
    "kernel_stripe_fallback",
    "kernel_post_apply",
    "kernel_post_fallback",
    # Engram device gate. Hidden unless that switch is on.
    "kernel_gate_passes",
    "kernel_gate_apply",
    "kernel_gate_fallback",
    # Wider traced prompt passes. Hidden unless the admitted width is past 32.
    "wide_prompt_passes",
    "wide_prompt_rows",
    # Expert-major MoE inside a wide traced pass. Hidden unless that
    # switch is on and the admitted width is 64 or 128.
    "expert_major_em_traced_passes",
    "expert_major_em_experts",
    # Prompt-lookup drafts. Hidden unless QWEN38_DS41_LOOKUP_DRAFT=1, so a
    # stats-only snapshot keeps the default field list.
    "lookup_drafts_proposed",
    "lookup_drafts_accepted",
    "lookup_rows_used",
    # Hidden-state blend. Hidden from snapshots unless FID_EVICT=hidden,
    # so other flags keep the default response fields.
    "evict_hidden_calls",
    "evict_hidden_victims",
    "evict_hidden_fallbacks",
    # Live router-input offers. Same visibility as the other hidden counters.
    "evict_hidden_offers",
    # Topic-shift warm-up. Hidden unless FID_SHIFT=1. shift_last_token is the
    # index of the latest alarm, not a count that request deltas should subtract.
    "shift_detected",
    "shift_enqueued",
    "shift_no_prefetch",
    "shift_last_token",
    # Runaway-guard counts. Hidden unless QWEN38_DS41_GUARD=1, so a stats-only
    # snapshot keeps the field list this block had without the guard.
    "guard_checks",
    "guard_fires",
    "guard_fire_think_tokens",
    "guard_suppressed_by_loop",
    "guard_source",
    # Guard-act counts. Hidden unless QWEN38_DS41_GUARD_ACT=1, so a guard-only
    # snapshot keeps the field list this block had without the act path.
    "guard_act_forced_calls",
    "guard_loop_breaks",
    # DSML sampling mask and resample. Hidden unless constrain or resample is on,
    # so a stats-only snapshot keeps the default field list.
    "dsml_constrained_tokens",
    "dsml_mask_rejects",
    "dsml_resamples",
    "dsml_parse_failures",
    # Router-ahead prefetch. Hidden unless idle prefetch and the router switch
    # are both on, so an idle-only snapshot keeps the default field list.
    "prefetch_router_ids",
    "prefetch_hits_router",
    # Decode side-channel copies. One per token when the hidden projection and
    # the router ids share a buffer. Hidden unless one of those switches is on.
    "fid_side_reads",
    # Tool calls whose mis-closed DSML parameter tags were rewritten before
    # parsing. Hidden unless that switch is on, so a stats-only snapshot keeps
    # the default field list.
    "dsml_repairs",
    # Longest-common-prefix resume. Hidden unless QWEN38_DS41_SESSION_LCP=1,
    # so a stats-only snapshot keeps the default field list.
    "session_lcp_rollbacks",
    "session_lcp_tokens_kept",
    "session_full_resets",
    # Parked conversations. Hidden unless QWEN38_DS41_SESSION_SLOTS is a
    # positive count, so a stats-only snapshot keeps the default field list.
    # session_park_bytes is the bytes held after the request, not a sum.
    "session_parks",
    "session_restores",
    "session_restore_tokens",
    "session_park_bytes",
    # Sparse prefix marks. Hidden unless the stride is at least 2.
    # The kept and bytes fields are gauges: held after the request, not a sum.
    "prefix_marks_stride_kept",
    "prefix_marks_bytes",
    "session_lcp_stride_resumes",
    "session_lcp_stride_tokens",
    # Prefill tap dump. Hidden unless QWEN38_DS41_TAP_DUMP is set.
    "prefill_tap_tokens",
    "prefill_tap_bytes",
    "prefill_tap_passes",
    "prefill_tap_budget_stops",
)
_MASS_FIELDS = (
    "early_mass",
    "slice_mass",
    "zero_mass",
    "wait_ms",
    "exact_ms",
    "evict_hidden_ms",
    # Last runaway score. A gauge: callers assign it, they do not add to it.
    "guard_score_last",
    "evict_hidden_readback_ms",
    "prefetch_router_ms",
)
_FIELDS = _COUNT_FIELDS + _MASS_FIELDS
_FIELD_SET = set(_FIELDS)
# Shown on a request only while the close-rank trigger is selected. Count mode,
# the default, keeps the fidelity dict byte-identical to the fields above these.
_CLOSE_FIELDS = ("esc_close_triggers", "esc_close_flips", "esc_close_served_closes")
_CLOSE_SET = set(_CLOSE_FIELDS)
# Shown only while a pin switch is on. Count mode with pins off stays byte-identical.
_PIN_FIELDS = ("pin_full", "pin_slice", "pin_prompt_full", "pin_prompt_slice")
_PIN_SET = set(_PIN_FIELDS)
# Count one pass per enabled kernel option.
_DECODE_FIELDS = (
    ("decode_fmt", "QWEN38_DS41_FMT_FUSE"),
    ("decode_hc_share", "QWEN38_DS41_HC_WEIGHT_SHARE"),
    ("decode_cap96", "QWEN38_DS41_MOE_CAP96"),
    ("decode_direct", "QWEN38_DS41_MOE_DIRECT_SLOT"),
    ("decode_route_cache", "QWEN38_DS41_ROUTE_BOOK_CACHE"),
    ("decode_inline", "QWEN38_DS41_ENGRAM_INLINE_DISPATCH"),
    ("decode_prompt_finish", "QWEN38_DS41_PROMPT_FINISH"),
)
# Count one pass per enabled host scheduling option.
_DISPATCH_FIELDS = (
    ("dispatch_prompt_write_early", "QWEN38_DS41_PROMPT_WRITE_EARLY"),
    ("dispatch_host_roles_decode", "QWEN38_DS41_HOST_ROLES_DECODE"),
)
# Several fields share one switch. All stay hidden until that switch is 1.
_MEMORY_FIELDS = (
    ("memory_slice_rings", "QWEN38_DS41_SLICE_RINGS"),
    ("memory_slice_rings_apply", "QWEN38_DS41_SLICE_RINGS"),
    ("memory_slice_rings_refuse", "QWEN38_DS41_SLICE_RINGS"),
    ("memory_engram_hash_last", "QWEN38_DS41_ENGRAM_HASH_LAST"),
    ("memory_engram_hash_reuse", "QWEN38_DS41_ENGRAM_HASH_LAST"),
    ("memory_engram_hash_resubmit", "QWEN38_DS41_ENGRAM_HASH_LAST"),
    ("memory_engram_advise", "QWEN38_DS41_ENGRAM_ADVISE"),
    ("memory_engram_advise_batch", "QWEN38_DS41_ENGRAM_ADVISE"),
    ("memory_engram_advise_fallback", "QWEN38_DS41_ENGRAM_ADVISE"),
)
# Once per decode pass. Other fields count individual applications or refusals.
_MEMORY_PASS_FIELDS = (
    ("memory_slice_rings", "QWEN38_DS41_SLICE_RINGS"),
    ("memory_engram_hash_last", "QWEN38_DS41_ENGRAM_HASH_LAST"),
    ("memory_engram_advise", "QWEN38_DS41_ENGRAM_ADVISE"),
)
# Both fields share one switch and stay hidden until it is 1.
_PAIRED_FIELDS = (
    ("paired_moe_helpers", "QWEN38_DS41_MOE_HELPERS"),
    ("paired_moe_helpers_apply", "QWEN38_DS41_MOE_HELPERS"),
)
# Once per decode pass. The apply field counts a full call that set the keyword.
_PAIRED_PASS_FIELDS = (("paired_moe_helpers", "QWEN38_DS41_MOE_HELPERS"),)
# Repaired tool calls. Hidden unless the repair switch is on.
_DSML_FIELDS = (("dsml_repairs", "QWEN38_DS41_DSML_REPAIR"),)
# Both fields share one switch and stay hidden until it is 1.
_SUBMISSION_FIELDS = (
    ("submission_mesh_lock_split", "QWEN38_DS41_MESH_LOCK_SPLIT"),
    ("submission_mesh_lock_split_wait", "QWEN38_DS41_MESH_LOCK_SPLIT"),
    ("submission_route_book_native", "QWEN38_DS41_ROUTE_BOOK_NATIVE"),
    ("submission_route_book_native_apply", "QWEN38_DS41_ROUTE_BOOK_NATIVE"),
)
# Once per decode pass. Apply fields count the call that took the native path.
_SUBMISSION_PASS_FIELDS = (
    ("submission_mesh_lock_split", "QWEN38_DS41_MESH_LOCK_SPLIT"),
    ("submission_route_book_native", "QWEN38_DS41_ROUTE_BOOK_NATIVE"),
)
# Both fields share one switch and stay hidden until it is 1.
_DRAFT_FIELDS = (
    ("draft_handoff_passes", "QWEN38_DS41_DRAFT_DEVICE_HANDOFF"),
    ("draft_handoff_fallbacks", "QWEN38_DS41_DRAFT_DEVICE_HANDOFF"),
)
# All three stay hidden until the fuse switch is 1.
_HC_NORM_FIELDS = (
    ("hc_norm_fuse_passes", "QWEN38_DS41_HC_PRE_NORM_FUSE"),
    ("hc_norm_fuse_apply", "QWEN38_DS41_HC_PRE_NORM_FUSE"),
    ("hc_norm_fuse_fallback", "QWEN38_DS41_HC_PRE_NORM_FUSE"),
)
# Once per decode pass. Apply and fallback count the hc_pre_norm call itself.
_HC_NORM_PASS_FIELDS = (("hc_norm_fuse_passes", "QWEN38_DS41_HC_PRE_NORM_FUSE"),)
# Striped top-k and HC post share one switch. The Engram gate has its own.
# Each field stays hidden until its switch is 1.
_KERNEL_FIELDS = (
    ("kernel_stripe_passes", "QWEN38_DS41_TOPK_ROW_STRIPES"),
    ("kernel_stripe_apply", "QWEN38_DS41_TOPK_ROW_STRIPES"),
    ("kernel_stripe_fallback", "QWEN38_DS41_TOPK_ROW_STRIPES"),
    ("kernel_post_apply", "QWEN38_DS41_TOPK_ROW_STRIPES"),
    ("kernel_post_fallback", "QWEN38_DS41_TOPK_ROW_STRIPES"),
    ("kernel_gate_passes", "QWEN38_DS41_ENGRAM_DEVICE_GATE"),
    ("kernel_gate_apply", "QWEN38_DS41_ENGRAM_DEVICE_GATE"),
    ("kernel_gate_fallback", "QWEN38_DS41_ENGRAM_DEVICE_GATE"),
)
# Once per decode pass. Apply and fallback count the call that took or refused the kernel.
_KERNEL_PASS_FIELDS = (
    ("kernel_stripe_passes", "QWEN38_DS41_TOPK_ROW_STRIPES"),
    ("kernel_gate_passes", "QWEN38_DS41_ENGRAM_DEVICE_GATE"),
)
# Both fields stay hidden until the admitted width is past 32.
_WIDE_FIELDS = (
    ("wide_prompt_passes", "QWEN38_DS41_PROMPT_TRACE_ROWS"),
    ("wide_prompt_rows", "QWEN38_DS41_PROMPT_TRACE_ROWS"),
)
# Hidden until the expert-major switch is on at width 64 or 128.
_EXPERT_MAJOR_FIELDS = (
    ("expert_major_em_traced_passes", "QWEN38_DS41_PROMPT_EXPERT_MAJOR_TRACED"),
    ("expert_major_em_experts", "QWEN38_DS41_PROMPT_EXPERT_MAJOR_TRACED"),
)
# Prompt lookup. Hidden until QWEN38_DS41_LOOKUP_DRAFT=1.
_LOOKUP_FIELDS = (
    ("lookup_drafts_proposed", "QWEN38_DS41_LOOKUP_DRAFT"),
    ("lookup_drafts_accepted", "QWEN38_DS41_LOOKUP_DRAFT"),
    ("lookup_rows_used", "QWEN38_DS41_LOOKUP_DRAFT"),
)
# Session resume. All three stay hidden until the switch is 1.
_LCP_FIELDS = (
    ("session_lcp_rollbacks", "QWEN38_DS41_SESSION_LCP"),
    ("session_lcp_tokens_kept", "QWEN38_DS41_SESSION_LCP"),
    ("session_full_resets", "QWEN38_DS41_SESSION_LCP"),
)
# Parked sessions. Hidden until QWEN38_DS41_SESSION_SLOTS is a positive count.
_PARK_FIELDS = (
    "session_parks",
    "session_restores",
    "session_restore_tokens",
    "session_park_bytes",
)
# Sparse long-range prefix marks. Hidden until the stride is at least 2.
_STRIDE_FIELDS = (
    "prefix_marks_stride_kept",
    "prefix_marks_bytes",
    "session_lcp_stride_resumes",
    "session_lcp_stride_tokens",
)
_STRIDE_SET = set(_STRIDE_FIELDS)
# Prefill tap dump. Hidden until QWEN38_DS41_TAP_DUMP is a non-empty path.
_PREFILL_FIELDS = (
    "prefill_tap_tokens",
    "prefill_tap_bytes",
    "prefill_tap_passes",
    "prefill_tap_budget_stops",
)
_PREFILL_SET = set(_PREFILL_FIELDS)
# Gather workers can advise the same request together. The pass notes stay on the token thread.
_MEMORY_LOCK = Lock()
_HIDDEN_FIELDS = (
    "evict_hidden_calls",
    "evict_hidden_victims",
    "evict_hidden_fallbacks",
    "evict_hidden_offers",
    "evict_hidden_ms",
    "evict_hidden_readback_ms",
)
_HIDDEN_SET = set(_HIDDEN_FIELDS)
# Shown only while topic-shift warm-up is on. Other flags keep the default field list.
_SHIFT_FIELDS = ("shift_detected", "shift_enqueued", "shift_no_prefetch", "shift_last_token")
_SHIFT_SET = set(_SHIFT_FIELDS)
# Shown only while the runaway guard is on. Off keeps the default fidelity dict.
_GUARD_FIELDS = (
    "guard_checks",
    "guard_fires",
    "guard_fire_think_tokens",
    "guard_suppressed_by_loop",
    "guard_source",
    "guard_score_last",
)
_GUARD_SET = set(_GUARD_FIELDS)
# Shown only while a guard fire must end in a tool call. Guard-only keeps the default fields.
_GUARD_ACT_FIELDS = ("guard_act_forced_calls", "guard_loop_breaks")
_GUARD_ACT_SET = set(_GUARD_ACT_FIELDS)
# Shown only while router-ahead prefetch is on. Idle history keeps the default fields.
_ROUTER_FIELDS = ("prefetch_router_ids", "prefetch_hits_router", "prefetch_router_ms")
_ROUTER_SET = set(_ROUTER_FIELDS)
# Shown when either per-layer side channel can read. Both off keeps the default fields.
_SIDE_FIELDS = ("fid_side_reads",)
_SIDE_SET = set(_SIDE_FIELDS)
# Shown only while DSML constrain or resample is on. Off keeps the default field list.
_DSML_SAMPLE_FIELDS = (
    "dsml_constrained_tokens",
    "dsml_mask_rejects",
    "dsml_resamples",
    "dsml_parse_failures",
)
_DSML_SAMPLE_SET = set(_DSML_SAMPLE_FIELDS)
# ``</think>``. Natural closes are this id at rank 1; near-closes sit at rank ≤ 3.
CLOSE_TOKEN = 128822

# These experts produce large, nearly fixed vectors at the beginning of a
# sequence. Keep their full weights resident because a slice error in those
# early rows would persist in the KV cache for all subsequent tokens.
SINK_EXPERTS = (
    (20, 180),
    (21, 320),
    (22, 121),
    (23, 268),
    (24, 339),
    (25, 244),
    (26, 170),
    (27, 223),
    (28, 7),
    (29, 243),
    (30, 50),
    (31, 370),
    (33, 332),
    (34, 344),
    (35, 316),
    (35, 364),
)


def env_on(name, default=False):
    """True when the variable is ``1``. Unset or blank uses ``default``.

    A present value other than ``1`` is off, including when the default is on.
    """
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return bool(default)
    return raw == "1"


def env_float(name, default=0.0):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def env_int(name, default=0):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def prefix_stride_enabled():
    """True when ``QWEN38_DS41_PREFIX_MARK_STRIDE`` is an integer of at least 2.

    Unset, blank, and a value below 2 stay off. A value that is not an integer
    stays off, so a typo cannot publish the stride counters.
    """
    raw = os.environ.get("QWEN38_DS41_PREFIX_MARK_STRIDE")
    if raw is None or raw.strip() == "":
        return False
    try:
        return int(raw) >= 2
    except ValueError:
        return False


_TAP_DUMP = "QWEN38_DS41_TAP_DUMP"
_TAP_DUMP_BYTES = "QWEN38_DS41_TAP_DUMP_BYTES"
_TAP_DUMP_DEFAULT_BYTES = 8 * 1024 * 1024 * 1024


def tap_dump_enabled():
    """True when ``QWEN38_DS41_TAP_DUMP`` is a non-empty directory path.

    Unset and blank stay off. Any other string is on, including a path the
    process cannot write: the dump then raises so the request fails.
    """
    raw = os.environ.get(_TAP_DUMP)
    return raw is not None and raw.strip() != ""


def tap_dump_byte_budget():
    """Uncompressed payload cap. Unset or non-positive uses 8 GiB."""
    raw = env_int(_TAP_DUMP_BYTES, 0)
    if raw <= 0:
        return _TAP_DUMP_DEFAULT_BYTES
    return raw


def env_str(name, default=""):
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw


def stats_enabled():
    """Counters are on when asked, or when any other fidelity flag is on.

    Gate readback implies counters: the weights are read so they can be counted.
    ``FID_EVICT`` defaults off for ``""`` and ``off``. Sampling is on only for a
    positive interval. Read on each call so a test can patch the environment.
    """
    if env_on("QWEN38_DS41_FID_STATS") or env_on("QWEN38_DS41_FID_GATES"):
        return True
    if os.environ.get("QWEN38_DS41_FID_EVICT", "") not in ("", "off"):
        return True
    if env_on("QWEN38_DS41_FID_PRIORITY") or env_on("QWEN38_DS41_FID_ESCALATE"):
        return True
    if env_str("QWEN38_DS41_FID_PREFETCH", "off") == "idle":
        return True
    if pins_enabled():
        return True
    if close_trigger() != "count":
        return True
    if env_on("QWEN38_DS41_FID_SHIFT"):
        return True
    if guard_enabled():
        return True
    return env_int("QWEN38_DS41_FID_SAMPLE_EVERY", 0) > 0


def parse_pin_list(text):
    """Parse ``L:E,L:E`` into ``(layer, expert)`` pairs. Blank pieces are skipped.

    A bad piece raises. Layers are 0..39 and experts are 0..383, matching the
    served model. Constructors read this; the module does not.
    """
    pins = []
    for raw in str(text).split(","):
        piece = raw.strip()
        if not piece:
            continue
        if piece.count(":") != 1:
            raise ValueError("QWEN38_DS41_FID_PIN entries are layer:expert, not %r" % (piece,))
        layer_text, expert_text = piece.split(":")
        try:
            layer = int(layer_text.strip())
            expert = int(expert_text.strip())
        except ValueError:
            raise ValueError("QWEN38_DS41_FID_PIN entries are layer:expert, not %r" % (piece,)) from None
        if layer < 0 or layer >= 40 or expert < 0 or expert >= 384:
            raise ValueError(
                "QWEN38_DS41_FID_PIN entry %r is outside layer 0..39 and expert 0..383" % (piece,)
            )
        pins.append((layer, expert))
    return tuple(pins)


def pins_enabled():
    """True when the sink list or an explicit pin list is requested."""
    if env_on("QWEN38_DS41_FID_PIN_SINKS"):
        return True
    raw = env_str("QWEN38_DS41_FID_PIN", "").strip().strip(",")
    return bool(raw)


def resolved_pins():
    """Union of the sink list and ``QWEN38_DS41_FID_PIN``, read now.

    Empty when both switches are off. Order is the sink list, then the explicit
    list, with duplicates dropped. Constructors cache this on the pager.
    """
    chosen = []
    if env_on("QWEN38_DS41_FID_PIN_SINKS"):
        chosen.extend(SINK_EXPERTS)
    extra = env_str("QWEN38_DS41_FID_PIN", "").strip()
    if extra:
        chosen.extend(parse_pin_list(extra))
    seen = set()
    ordered = []
    for pair in chosen:
        if pair in seen:
            continue
        seen.add(pair)
        ordered.append(pair)
    return tuple(ordered)


def sink_pin_owners():
    """``(layer, owner)`` to the sink experts that live there. Owner is ``expert // 96``."""
    grouped = {}
    for layer, expert in SINK_EXPERTS:
        grouped.setdefault((layer, expert // 96), []).append(expert)
    return grouped


def replaceable_after_pin(capacity, pinned):
    """Active seats the pager can still replace.

    One physical slot per owner is the landing page and is not active. Each pin
    keeps one of the remaining seats and is never a victim.
    """
    if type(capacity) is not int or type(pinned) is not int or capacity < 1 or pinned < 0:
        raise ValueError("capacity and pinned must be non-negative integers")
    active = capacity - 1
    if pinned > active:
        raise ValueError("pinned experts do not fit beside the landing slot")
    return active - pinned


def guard_enabled():
    """True only when ``QWEN38_DS41_GUARD`` is ``1``. Default off.

    Not listed in ``active_flags``: that dict is the fidelity env exactly, and
    the guard reports itself through ``guard_source``.
    """
    return env_on("QWEN38_DS41_GUARD")


def guard_act_enabled():
    """True only when ``QWEN38_DS41_GUARD_ACT`` is ``1``. Default off.

    The guard's score and fire stay on ``QWEN38_DS41_GUARD``. This switch makes
    a fire end in a tool call, and stops a reply that starts repeating.
    """
    return env_on("QWEN38_DS41_GUARD_ACT")


def dsml_sample_enabled():
    """True when tool-call syntax is masked or a bad block is drawn again.

    Neither switch turns the rest of the fidelity counters on by itself.
    """
    return env_on("QWEN38_DS41_DSML_CONSTRAIN") or env_on("QWEN38_DS41_DSML_RESAMPLE")


def close_trigger():
    """``count`` (the default window), ``close`` (near-close rank), or ``both``.

    Anything else, including unset, is ``count`` so a typo cannot turn the new path on.
    """
    raw = env_str("QWEN38_DS41_FID_ESC_TRIGGER", "count")
    if raw in ("close", "both"):
        return raw
    return "count"


def hidden_evict_enabled():
    """True when the victim rule is the hidden/route blend."""
    return env_str("QWEN38_DS41_FID_EVICT", "off") == "hidden"


def hidden_live_enabled():
    """Device projection of this token's router input. Default off.

    Requires the hidden victim rule as well. Live alone does not change a
    route-mode or heat-mode trace, and hidden mode without it stays the v1 prior.
    """
    return hidden_evict_enabled() and env_on("QWEN38_DS41_FID_EVICT_HIDDEN_LIVE")
def router_prefetch_enabled():
    """True when idle prefetch should also score the next layer's gate on device.

    The router switch alone does nothing. History prefetch stays the idle path.
    """
    return env_str("QWEN38_DS41_FID_PREFETCH", "off") == "idle" and env_on("QWEN38_DS41_FID_PREFETCH_ROUTER")


def _wide_admitted():
    """True when encoder passes are captured wider than the 32-row kernel."""
    from .prompt_trace import admitted_rows

    return admitted_rows() > 32


def _expert_major_armed():
    """True when the wide pass runs the expert-major MoE program."""
    from .prompt_expert_major_traced import armed

    return armed()


def visible_fields():
    """Counter names a snapshot publishes.

    Close fields appear only for that trigger. Pin fields appear only while a
    pin switch is on, and the hidden-eviction counters only while that mode is
    selected, so other flags keep the default response fields.
    """
    names = _FIELDS
    if close_trigger() == "count":
        names = tuple(name for name in names if name not in _CLOSE_SET)
    if not pins_enabled():
        names = tuple(name for name in names if name not in _PIN_SET)
    hidden_decode = {name for name, switch in _DECODE_FIELDS if not env_on(switch)}
    if hidden_decode:
        names = tuple(name for name in names if name not in hidden_decode)
    hidden_dispatch = {name for name, switch in _DISPATCH_FIELDS if not env_on(switch)}
    if hidden_dispatch:
        names = tuple(name for name in names if name not in hidden_dispatch)
    hidden_memory = {name for name, switch in _MEMORY_FIELDS if not env_on(switch)}
    if hidden_memory:
        names = tuple(name for name in names if name not in hidden_memory)
    hidden_paired = {name for name, switch in _PAIRED_FIELDS if not env_on(switch)}
    if hidden_paired:
        names = tuple(name for name in names if name not in hidden_paired)
    hidden_dsml = {name for name, switch in _DSML_FIELDS if not env_on(switch)}
    if hidden_dsml:
        names = tuple(name for name in names if name not in hidden_dsml)
    hidden_submission = {name for name, switch in _SUBMISSION_FIELDS if not env_on(switch)}
    if hidden_submission:
        names = tuple(name for name in names if name not in hidden_submission)
    hidden_draft = {name for name, switch in _DRAFT_FIELDS if not env_on(switch)}
    if hidden_draft:
        names = tuple(name for name in names if name not in hidden_draft)
    hidden_hc_norm = {name for name, switch in _HC_NORM_FIELDS if not env_on(switch)}
    if hidden_hc_norm:
        names = tuple(name for name in names if name not in hidden_hc_norm)
    hidden_kernel = {name for name, switch in _KERNEL_FIELDS if not env_on(switch)}
    if hidden_kernel:
        names = tuple(name for name in names if name not in hidden_kernel)
    if not _wide_admitted():
        hidden_wide = {name for name, _switch in _WIDE_FIELDS}
        names = tuple(name for name in names if name not in hidden_wide)
    if not _expert_major_armed():
        hidden_expert_major = {name for name, _switch in _EXPERT_MAJOR_FIELDS}
        names = tuple(name for name in names if name not in hidden_expert_major)
    hidden_lookup = {name for name, switch in _LOOKUP_FIELDS if not env_on(switch)}
    if hidden_lookup:
        names = tuple(name for name in names if name not in hidden_lookup)
    hidden_lcp = {name for name, switch in _LCP_FIELDS if not env_on(switch)}
    if hidden_lcp:
        names = tuple(name for name in names if name not in hidden_lcp)
    if env_int("QWEN38_DS41_SESSION_SLOTS", 0) <= 0:
        names = tuple(name for name in names if name not in _PARK_FIELDS)
    if not prefix_stride_enabled():
        names = tuple(name for name in names if name not in _STRIDE_SET)
    if not tap_dump_enabled():
        names = tuple(name for name in names if name not in _PREFILL_SET)
    if not hidden_evict_enabled():
        names = tuple(name for name in names if name not in _HIDDEN_SET)
    if not env_on("QWEN38_DS41_FID_SHIFT"):
        names = tuple(name for name in names if name not in _SHIFT_SET)
    if not guard_enabled():
        names = tuple(name for name in names if name not in _GUARD_SET)
    if not guard_act_enabled():
        names = tuple(name for name in names if name not in _GUARD_ACT_SET)
    if not router_prefetch_enabled():
        names = tuple(name for name in names if name not in _ROUTER_SET)
    if not hidden_live_enabled() and not router_prefetch_enabled():
        names = tuple(name for name in names if name not in _SIDE_SET)
    if not dsml_sample_enabled():
        names = tuple(name for name in names if name not in _DSML_SAMPLE_SET)
    return names


def _as_list(values):
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "tolist"):
        values = values.tolist()
    return list(values)


def close_rank(values, ids, token=CLOSE_TOKEN):
    """1-based rank of ``token`` in a score/id pool, or None if the id is absent.

    A higher score ranks first. An equal score yields to the lower id, matching
    the device argmax. Each id keeps its best finite score, so a repeated id
    counts once. A top-8-per-core pool contains every global rank ≤ 8, so a
    missing id has rank > 8 and this returns None.
    """
    scores = _as_list(values)
    names = [int(item) for item in _as_list(ids)]
    width = min(len(scores), len(names))
    token = int(token)
    best = {}
    for index in range(width):
        value = float(scores[index])
        if value != value:
            continue
        name = names[index]
        current = best.get(name)
        if current is None or value > current:
            best[name] = value
    mine = best.get(token)
    if mine is None:
        return None
    better = 0
    for name, value in best.items():
        if name == token:
            continue
        if value > mine or (value == mine and name < token):
            better += 1
    return better + 1


def close_rank_dense(row, token=CLOSE_TOKEN):
    """Rank of ``token`` in one full logit row. The index is the token id."""
    scores = _as_list(row)
    token = int(token)
    if token < 0 or token >= len(scores):
        return None
    return close_rank(scores, range(len(scores)), token)


def gates_enabled():
    """True when the pass should read gate weights back from the device."""
    return env_on("QWEN38_DS41_FID_GATES")


def pick_weight(weights, layer, row, rank):
    """Normalized gate weight for one pick, or the rank table when weights are absent.

    A zero row sum falls back to the rank table so a bad read does not raise inside
    token end. The rank table is already normalized.
    """
    if rank < 0 or rank >= len(RANK_WEIGHTS):
        raise IndexError(rank)
    if not weights:
        return RANK_WEIGHTS[rank]
    values = weights[layer][row]
    total = 0.0
    for value in values:
        total += value
    if total == 0.0:
        return RANK_WEIGHTS[rank]
    return values[rank] / total


def active_flags():
    """FID variables that are set, plus the attention-precision switch (empty if unset)."""
    flags = {key: os.environ[key] for key in os.environ if key.startswith(_FID_PREFIX)}
    flags[_QKPV_NATIVE] = os.environ.get(_QKPV_NATIVE, "")
    if env_on("QWEN38_DS41_DSML_CONSTRAIN"):
        flags["QWEN38_DS41_DSML_CONSTRAIN"] = "1"
    if env_on("QWEN38_DS41_DSML_RESAMPLE"):
        flags["QWEN38_DS41_DSML_RESAMPLE"] = "1"
    for _name, switch in _DECODE_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    for _name, switch in _DISPATCH_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    for _name, switch in _MEMORY_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    for _name, switch in _PAIRED_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    for _name, switch in _DSML_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    for _name, switch in _SUBMISSION_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    for _name, switch in _DRAFT_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    for _name, switch in _HC_NORM_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    for _name, switch in _KERNEL_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    if _wide_admitted():
        flags["QWEN38_DS41_PROMPT_TRACE_ROWS"] = os.environ.get("QWEN38_DS41_PROMPT_TRACE_ROWS", "")
    if _expert_major_armed():
        flags["QWEN38_DS41_PROMPT_EXPERT_MAJOR_TRACED"] = "1"
    for _name, switch in _LOOKUP_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    for _name, switch in _LCP_FIELDS:
        if env_on(switch):
            flags[switch] = "1"
    slots = os.environ.get("QWEN38_DS41_SESSION_SLOTS")
    if slots is not None and slots != "" and slots != "0":
        flags["QWEN38_DS41_SESSION_SLOTS"] = slots
    if prefix_stride_enabled():
        flags["QWEN38_DS41_PREFIX_MARK_STRIDE"] = os.environ.get("QWEN38_DS41_PREFIX_MARK_STRIDE", "")
        gigabytes = os.environ.get("QWEN38_DS41_PREFIX_MARK_GB")
        if gigabytes is not None and gigabytes != "":
            flags["QWEN38_DS41_PREFIX_MARK_GB"] = gigabytes
    if tap_dump_enabled():
        flags[_TAP_DUMP] = os.environ.get(_TAP_DUMP, "").strip()
        flags[_TAP_DUMP_BYTES] = str(tap_dump_byte_budget())
    return dict(sorted(flags.items()))


def note_decode_pass():
    """Count one decode pass for each enabled kernel option.

    The number says the switch was live for the pass. It does not say the
    kernel took its fast path on every call. No work when stats are off, and
    no new snapshot fields when every switch is off.
    """
    if not stats_enabled():
        return
    fields = {name: 1 for name, switch in _DECODE_FIELDS if env_on(switch) and name != "decode_prompt_finish"}
    if fields:
        COUNTERS.add(**fields)


def note_decode_prompt_finish():
    """Count one prompt pass that prepared the prompt-finish tables."""
    if stats_enabled() and env_on("QWEN38_DS41_PROMPT_FINISH"):
        COUNTERS.add(decode_prompt_finish=1)


def note_prompt_write_early():
    """Count one prompt pass that left the pager hold down after replay."""
    if stats_enabled() and env_on("QWEN38_DS41_PROMPT_WRITE_EARLY"):
        COUNTERS.add(dispatch_prompt_write_early=1)


def note_host_roles_decode():
    """Count one decode pass with decode-only host roles switched on.

    The number says the switch was live. It does not say a thread was pinned.
    """
    if stats_enabled() and env_on("QWEN38_DS41_HOST_ROLES_DECODE"):
        COUNTERS.add(dispatch_host_roles_decode=1)


def note_memory_pass():
    """Count one decode pass for each enabled slice and Engram option.

    The number says the switch was live. It does not say the fast path ran.
    """
    if not stats_enabled():
        return
    fields = {name: 1 for name, switch in _MEMORY_PASS_FIELDS if env_on(switch)}
    if fields:
        COUNTERS.add(**fields)


def note_paired_pass():
    """Count one decode pass while paired helpers are switched on.

    The number says the switch was live. It does not say a full call used a helper.
    """
    if not stats_enabled():
        return
    fields = {name: 1 for name, switch in _PAIRED_PASS_FIELDS if env_on(switch)}
    if fields:
        COUNTERS.add(**fields)


def note_paired_moe_helpers_apply():
    """One full routed call passed helper_cores=True for paired workers."""
    if stats_enabled() and env_on("QWEN38_DS41_MOE_HELPERS"):
        COUNTERS.add(paired_moe_helpers_apply=1)


def dsml_repair_enabled():
    """True when mis-closed DSML parameter tags are rewritten before parsing."""
    return env_on("QWEN38_DS41_DSML_REPAIR")


def note_dsml_repairs(count):
    """Count tool calls whose repaired parameter markup parsed.

    No work when stats are off or the switch is off. The off path does not
    touch the counters.
    """
    if not count or not stats_enabled() or not dsml_repair_enabled():
        return
    COUNTERS.add(dsml_repairs=int(count))
def note_submission_pass():
    """Count one decode pass for each enabled mesh or route option.

    The number says the switch was live. It does not say the native call ran.
    """
    if not stats_enabled():
        return
    fields = {name: 1 for name, switch in _SUBMISSION_PASS_FIELDS if env_on(switch)}
    if fields:
        COUNTERS.add(**fields)


def note_hc_norm_pass():
    """Count one decode pass while fused HC pre + RMSNorm is switched on.

    The number says the switch was live. It does not say a call took the fused kernel.
    """
    if not stats_enabled():
        return
    fields = {name: 1 for name, switch in _HC_NORM_PASS_FIELDS if env_on(switch)}
    if fields:
        COUNTERS.add(**fields)


def note_hc_norm_fuse_apply():
    """One hc_pre_norm call launched the fused kernel."""
    if stats_enabled() and env_on("QWEN38_DS41_HC_PRE_NORM_FUSE"):
        COUNTERS.add(hc_norm_fuse_apply=1)


def note_hc_norm_fuse_fallback():
    """The fuse switch was on, and this call kept the default shard or unfused path."""
    if stats_enabled() and env_on("QWEN38_DS41_HC_PRE_NORM_FUSE"):
        COUNTERS.add(hc_norm_fuse_fallback=1)


def note_kernel_pass():
    """Count one decode pass for each enabled stripe or gate option.

    The number says the switch was live. It does not say a call took the new kernel.
    """
    if not stats_enabled():
        return
    fields = {name: 1 for name, switch in _KERNEL_PASS_FIELDS if env_on(switch)}
    if fields:
        COUNTERS.add(**fields)


def note_kernel_stripe_apply():
    """One top-k call launched the stripe search and the merge."""
    if stats_enabled() and env_on("QWEN38_DS41_TOPK_ROW_STRIPES"):
        COUNTERS.add(kernel_stripe_apply=1)


def note_kernel_stripe_fallback():
    """The stripe switch was on, and this call kept the default top-k."""
    if stats_enabled() and env_on("QWEN38_DS41_TOPK_ROW_STRIPES"):
        COUNTERS.add(kernel_stripe_fallback=1)


def note_kernel_post_apply():
    """One HC post call launched the page program."""
    if stats_enabled() and env_on("QWEN38_DS41_TOPK_ROW_STRIPES"):
        COUNTERS.add(kernel_post_apply=1)


def note_kernel_post_fallback():
    """The stripe switch was on, and this HC post kept the default row program."""
    if stats_enabled() and env_on("QWEN38_DS41_TOPK_ROW_STRIPES"):
        COUNTERS.add(kernel_post_fallback=1)


def note_kernel_gate_apply():
    """One Engram call launched the fused gate."""
    if stats_enabled() and env_on("QWEN38_DS41_ENGRAM_DEVICE_GATE"):
        COUNTERS.add(kernel_gate_apply=1)


def note_kernel_gate_fallback():
    """The gate switch was on, and this call kept the default norm and sigmoid chain."""
    if stats_enabled() and env_on("QWEN38_DS41_ENGRAM_DEVICE_GATE"):
        COUNTERS.add(kernel_gate_fallback=1)


def note_mesh_lock_split_wait():
    """One region write asked the native queue to wait outside the mesh API mutex."""
    if stats_enabled() and env_on("QWEN38_DS41_MESH_LOCK_SPLIT"):
        COUNTERS.add(submission_mesh_lock_split_wait=1)


def note_route_book_native_apply():
    """One route book published stand-ins from the native helper on this call."""
    if stats_enabled() and env_on("QWEN38_DS41_ROUTE_BOOK_NATIVE"):
        COUNTERS.add(submission_route_book_native_apply=1)


def _note_memory(switch, **fields):
    if stats_enabled() and env_on(switch):
        COUNTERS.add(**fields)


def note_slice_rings_apply():
    """One slice-bank call set prefill_rings to 2."""
    _note_memory("QWEN38_DS41_SLICE_RINGS", memory_slice_rings_apply=1)


def note_slice_rings_refuse():
    """One slice-bank call left rings unset to avoid incompatible kernel options."""
    _note_memory("QWEN38_DS41_SLICE_RINGS", memory_slice_rings_refuse=1)


def note_engram_hash_reuse():
    """prepare_host kept the lookup started on the last Markov iteration."""
    _note_memory("QWEN38_DS41_ENGRAM_HASH_LAST", memory_engram_hash_reuse=1)


def note_engram_hash_resubmit():
    """A redraft, suffix, or shorter list drained the early lookup."""
    _note_memory("QWEN38_DS41_ENGRAM_HASH_LAST", memory_engram_hash_resubmit=1)


def note_engram_advise_batch():
    """One uncached lookup advised both tables in one call. Safe from a gather worker."""
    if not stats_enabled() or not env_on("QWEN38_DS41_ENGRAM_ADVISE"):
        return
    with _MEMORY_LOCK:
        COUNTERS.memory_engram_advise_batch += 1


def note_engram_advise_fallback():
    """The native advise symbol was missing, so the per-row loop ran."""
    if not stats_enabled() or not env_on("QWEN38_DS41_ENGRAM_ADVISE"):
        return
    with _MEMORY_LOCK:
        COUNTERS.memory_engram_advise_fallback += 1


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _ratio(numerator, denominator):
    if not _is_number(denominator) or denominator == 0:
        return None
    return numerator / denominator


class FidelityCounters:
    """Additive counters for one process. A request log stores the delta of two snapshots."""

    def __init__(self):
        for name in _COUNT_FIELDS:
            setattr(self, name, 0)
        for name in _MASS_FIELDS:
            setattr(self, name, 0.0)

    def add(self, **fields):
        for name, amount in fields.items():
            if name not in _FIELD_SET:
                raise KeyError(name)
            setattr(self, name, getattr(self, name) + amount)
        return self

    def as_dict(self):
        return {name: getattr(self, name) for name in visible_fields()}

    def observe_rows(self, true_rows, selected_rows, weights=None, late=None):
        """Count one committed pass. Rows are ``[layer][row][picks]``.

        The row count is the pass width in tokens, added once, not once per layer.
        A repeated expert in a row counts once, at its first rank. Early layers
        (``late[layer]`` false) add slice mass for a pick the card did not run.
        Late layers only count a missing pick, which ran as a zero.
        """
        if not true_rows:
            return self
        self.committed_rows += len(true_rows[0])
        for layer, (trues, selections) in enumerate(zip(true_rows, selected_rows)):
            is_late = bool(late[layer]) if late is not None else False
            for row_index, (true, selected) in enumerate(zip(trues, selections)):
                chosen = set(selected)
                seen = set()
                for rank, expert in enumerate(true):
                    if expert in seen:
                        continue
                    seen.add(expert)
                    weight = pick_weight(weights, layer, row_index, rank)
                    missed = expert not in chosen
                    if is_late:
                        if missed:
                            self.zero_picks += 1
                            self.zero_mass += weight
                        continue
                    self.early_picks += 1
                    self.early_mass += weight
                    if missed:
                        self.slice_picks += 1
                        self.slice_mass += weight
                        if rank == 0:
                            self.slice_picks_r1 += 1
        return self


def delta(before, after):
    """Subtract two snapshots and add the ratios a request log shows.

    A zero denominator yields None rather than raising. ``flags`` is the env at
    the time of the call, not a difference.
    """
    if before is None or after is None:
        return None
    keys = list(visible_fields())
    seen = set(keys)
    for key in list(before) + list(after):
        if key in seen:
            continue
        if _is_number(before.get(key)) or _is_number(after.get(key)):
            keys.append(key)
            seen.add(key)
    out = {}
    for key in keys:
        left = before.get(key, 0)
        right = after.get(key, 0)
        if not _is_number(left):
            left = 0
        if not _is_number(right):
            right = 0
        diff = right - left
        if type(left) is int and type(right) is int:
            diff = int(diff)
        # A gauge. A request that did not alarm shows 0; one that did shows the token.
        if key == "shift_last_token":
            diff = int(right) if right != left else 0
        out[key] = diff
    out["slice_mass_frac"] = _ratio(out.get("slice_mass", 0), out.get("early_mass", 0))
    out["slice_picks_per_token"] = _ratio(out.get("slice_picks", 0), out.get("committed_rows", 0))
    out["slice_mass_per_token"] = _ratio(out.get("slice_mass", 0), out.get("committed_rows", 0))
    out["loads_per_token"] = _ratio(out.get("loads_completed", 0), out.get("committed_rows", 0))
    out["exact_flip_rate"] = _ratio(out.get("exact_flips", 0), out.get("exact_rows", 0))
    out["wait_ms_per_pass"] = _ratio(out.get("wait_ms", 0), out.get("passes", 0))
    out["flags"] = active_flags()
    return out


def dup_fraction(tokens, n=16):
    """Share of repeated n-grams in the last 256 tokens.

    ``1 - unique/total`` over the sliding n-grams. Fewer than ``2n`` tokens has
    no repeat to measure, so the fraction is 0.
    """
    if n < 1 or not tokens:
        return 0.0
    window = tokens[-256:]
    if len(window) < 2 * n:
        return 0.0
    total = len(window) - n + 1
    seen = set()
    for start in range(total):
        seen.add(tuple(window[start : start + n]))
    return 1.0 - (len(seen) / total)


class EscalationPolicy:
    """Open a full-fidelity window on a long reasoning run that is not a loop.

    The switches are read here, not at import. ``begin`` clears one request.
    ``update`` returns ``"open"``, ``"close"``, or None. Seconds accumulate from
    the open timestamp to each later ``now`` until the window closes.
    """

    def __init__(self):
        self.after = env_int("QWEN38_DS41_FID_ESC_AFTER", 3072)
        self.window = env_int("QWEN38_DS41_FID_ESC_WINDOW", 256)
        self.every = env_int("QWEN38_DS41_FID_ESC_EVERY", 2048)
        self.max_windows = env_int("QWEN38_DS41_FID_ESC_MAX_WINDOWS", 3)
        self.max_seconds = env_float("QWEN38_DS41_FID_ESC_MAX_S", 300.0)
        self.ranks = env_int("QWEN38_DS41_FID_ESC_RANKS", 6)
        self.load_seconds = env_float("QWEN38_DS41_FID_ESC_LOAD_S", 1.0)
        self.loop_dup = env_float("QWEN38_DS41_FID_ESC_LOOP_DUP", 0.5)
        self.priority = env_on("QWEN38_DS41_FID_ESC_PRIORITY", True)
        self.wait_ms = env_float("QWEN38_DS41_FID_ESC_WAIT_MS", 8.0)
        self._active = False
        self._windows = 0
        self.opened_at_tokens = None
        self.seconds_used = 0.0
        self.next_at = self.after
        self._opened_at = None
        self.closed = 0
        self.closed_by_thinking = False

    @property
    def active(self):
        return self._active

    @property
    def windows(self):
        return self._windows

    def begin(self, thinking):
        # Recorded for the request. Each tick still decides from thinking_open.
        self.request_thinking = bool(thinking)
        self._active = False
        self._windows = 0
        self.opened_at_tokens = None
        self.seconds_used = 0.0
        self.next_at = self.after
        self._opened_at = None
        self.closed = 0
        self.closed_by_thinking = False
        return None

    def update(self, thinking_open, reasoning_tokens, recent_tokens, now):
        self.closed_by_thinking = False
        if self._active:
            if self._opened_at is not None and now is not None:
                self.seconds_used += max(0.0, float(now) - float(self._opened_at))
            self._opened_at = now
            thinking_closed = not thinking_open
            window_done = reasoning_tokens >= self.opened_at_tokens + self.window
            budget_done = self.seconds_used >= self.max_seconds
            if thinking_closed or window_done or budget_done:
                self._active = False
                self._opened_at = None
                self.opened_at_tokens = None
                self.next_at = reasoning_tokens + self.every
                if thinking_closed:
                    self.closed += 1
                    self.closed_by_thinking = True
                return "close"
            return None
        if not thinking_open or reasoning_tokens < self.next_at:
            return None
        if self._windows >= self.max_windows or self.seconds_used >= self.max_seconds:
            return None
        if dup_fraction(recent_tokens) > self.loop_dup:
            return None
        self._active = True
        self._windows += 1
        self.opened_at_tokens = reasoning_tokens
        self._opened_at = now
        return "open"


COUNTERS = FidelityCounters()
_ERROR_LOGGED = False


def note_dsml(**fields):
    """Count DSML mask and resample events. No work when stats or both switches are off."""
    if not stats_enabled() or not dsml_sample_enabled():
        return
    try:
        COUNTERS.add(**fields)
    except Exception:
        note_counter_error("dsml")


def note_counter_error(where):
    """Count a bookkeeping failure and print one line the first time. Never raises."""
    global _ERROR_LOGGED
    try:
        COUNTERS.add(counter_errors=1)
    except Exception:
        return
    if _ERROR_LOGGED:
        return
    _ERROR_LOGGED = True
    print('{"event": "fid_error", "where": "%s"}' % where, flush=True)
