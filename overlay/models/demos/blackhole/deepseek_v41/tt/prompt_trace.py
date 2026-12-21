"""Wider traced encoder passes. The captured program stays 32 rows.

A wide pass is several 32-row micros inside one prepare, one replay, and one
finish. Kernels stay at 32 rows. A 256-row pass exceeds available L1 space.
"""

import json
import os
from types import SimpleNamespace

SWITCH = "QWEN38_DS41_PROMPT_TRACE_ROWS"
KERNEL_ROWS = 32
# 64 and 128 reuse the captured 32-row trace. 256 is the L1 clash.
ADMITTED = (64, 128)
L1_CLASH_ROWS = 256
# Mean timings for the traced 32-row encoder without grouping.
FINISH_MS = 7.9
PREPARE_MS = 29.2
REPLAY_MS = 58.8
REPLAY_DEVICE_MS = 53.0
REPLAY_GAP_MS = REPLAY_MS - REPLAY_DEVICE_MS
# Allocation for one 32-row prefill trace.
PREFILL_TRACE_DELTA = 2_531_328
DRAM_FREE_PER_BANK = 179_699_072
TRACE_REGION_BYTES = 134_217_728

_logged = False


def admitted_rows():
    """Rows in one encoder pass. Unset, blank, and every refused value stay at 32."""
    raw = os.environ.get(SWITCH)
    if raw is None or raw.strip() == "":
        return KERNEL_ROWS
    from .fidelity import env_int

    try:
        value = env_int(SWITCH, 0)
    except ValueError:
        return KERNEL_ROWS
    if value not in ADMITTED:
        return KERNEL_ROWS
    groups = value // KERNEL_ROWS
    if not staging_fits(groups):
        return KERNEL_ROWS
    return value


def groups_for(width=None):
    width = admitted_rows() if width is None else width
    if width <= KERNEL_ROWS:
        return 1
    return width // KERNEL_ROWS


def staging_fits(groups):
    """Extra DRAM for the staged copies, against measured free bytes."""
    if groups <= 1:
        return True
    extra = (groups - 1) * PREFILL_TRACE_DELTA
    return extra < DRAM_FREE_PER_BANK and extra < TRACE_REGION_BYTES


def local_commit_row(consumed, micro):
    """Row index inside the 32-row buffer that holds the last committed token.

    ``cards.commit`` stores ``consumed - 1``. A wide pass's last token sits at
    the end of the last micro, not at ``consumed - 1``.
    """
    if consumed <= micro:
        return consumed
    return ((consumed - 1) % micro) + 1


def removed_ms(groups):
    """Milliseconds saved per 32 rows when ``groups`` micros share one pass.

    The low number is one finish call per extra group. Route bytes are still
    read inside that single finish. The high number adds one prepare call per
    extra group. Prepare's host-to-device bytes still move, so the high number
    is an upper bound, not a measured save.
    """
    if groups <= 1:
        return (0.0, 0.0)
    extra = groups - 1
    low = FINISH_MS * extra / groups
    high = (FINISH_MS + PREPARE_MS) * extra / groups
    return (low, high)


def group_steps(groups):
    """Replay order. One group is the captured segment alone."""
    if groups <= 1:
        return ("segment",)
    steps = []
    for group in range(groups):
        steps.append(("copy", group))
        steps.append("segment")
        steps.append(("stash", group))
    return tuple(steps)


def run_group_steps(groups, copy_group, segment, stash):
    done = []
    for step in group_steps(groups):
        if step == "segment":
            segment()
            done.append(step)
            continue
        kind, group = step
        (copy_group if kind == "copy" else stash)(group)
        done.append(step)
    return tuple(done)


def concat_route_halves(parts):
    """Stack per-group route reads on the row axis. Each part is [2][layers][rows][6]."""
    layers = len(parts[0][0])
    merged = []
    for half in range(2):
        merged.append(
            [[item for part in parts for item in part[half][layer]] for layer in range(layers)]
        )
    return merged


def pass_spans(n, keep, micro, wide, *, position=0, retries=False, minimum=1024):
    """Chunk a prompt the way ``_prefill_rows`` does.

    ``wide == micro`` matches the default loop, including a 1-row chunk from an odd
    position when retries are on. A wider pass is used only for a whole encoder
    span that starts on a wide boundary. The tail, and any misaligned remainder,
    stays on the micro trace.
    """
    from ..server.device_engine import skipped_rows

    width = wide if wide > micro else micro
    skipped = skipped_rows(n, keep, width, minimum=minimum)
    spans = []
    start = 0
    pos = position
    while start < n:
        odd = bool(retries) and pos % 2 == 1
        if odd:
            take, pad = 1, micro
        elif wide > micro and start < skipped and start % wide == 0 and (skipped - start) >= wide:
            take, pad = wide, wide
        else:
            take, pad = min(micro, n - start), micro
        end = start + take
        spans.append(SimpleNamespace(start=start, take=take, pad=pad, encoder=end <= skipped, end=end, ahead=None))
        start = end
        pos += take
    for index, span in enumerate(spans):
        if span.end >= n:
            continue
        if span.pad == micro or index + 1 >= len(spans):
            span.ahead = (micro, micro)
        else:
            nxt = spans[index + 1]
            span.ahead = (nxt.pad, nxt.pad)
    return skipped, spans


def note_prompt_trace(rows):
    """Count one wide encoder pass. No-op when stats are off or the width is 32."""
    from .fidelity import COUNTERS, stats_enabled

    if not stats_enabled() or admitted_rows() <= KERNEL_ROWS:
        return
    COUNTERS.add(wide_prompt_passes=1, wide_prompt_rows=int(rows))


def log_admission(width, groups):
    global _logged
    if _logged or groups <= 1:
        return
    _logged = True
    print(
        json.dumps({"event": "prompt_trace_rows", "rows": int(width), "groups": int(groups), "micro": KERNEL_ROWS}),
        flush=True,
    )
