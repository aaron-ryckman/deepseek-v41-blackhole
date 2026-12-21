# SPDX-License-Identifier: Apache-2.0
"""Opt-in Python serving roles; native dispatch affinity stays runtime-owned."""

from contextlib import contextmanager
from functools import wraps
import json
import os
from pathlib import Path
from threading import Lock, get_native_id

from .fidelity import env_on

DISPATCH_CPUS = {4, 12, 20, 28}
_layout = None
_indices = {}
_logged = set()
_lock = Lock()
_decode_depth = 0


def decode_roles_on():
    """Decode-only pins. Full HOST_ROLES keeps the request-lifetime pins instead."""
    return env_on("QWEN38_DS41_HOST_ROLES_DECODE") and not env_on("QWEN38_DS41_HOST_ROLES")


def _cpu_list(text):
    result = set()
    for part in text.strip().split(","):
        ends = [int(value) for value in part.split("-")]
        result.update(range(ends[0], ends[-1] + 1))
    return result


def read_topology(allowed):
    result = {}
    for cpu in allowed | DISPATCH_CPUS:
        root = Path("/sys/devices/system/cpu") / f"cpu{cpu}"
        result[cpu] = dict(
            siblings=_cpu_list((root / "topology/thread_siblings_list").read_text()),
            l3=frozenset(_cpu_list((root / "cache/index3/shared_cpu_list").read_text())),
        )
    return result


def plan_roles(allowed, topology, dispatch):
    reserved = {topology[cpu]["l3"] for cpu in dispatch if cpu in topology}
    groups, seen = {}, set()
    for cpu in sorted(allowed):
        info = topology[cpu]
        core = min(info["siblings"])
        if core in seen or info["l3"] in reserved or info["siblings"] & dispatch:
            continue
        seen.add(core)
        groups.setdefault(info["l3"], []).append(cpu)
    ordered = [values for _, values in sorted(groups.items(), key=lambda item: min(item[0]))]
    if len(ordered) < 4 or sum(map(len, ordered)) < 5:
        raise ValueError("role affinity needs five physical cores in four non-dispatch L3 groups")
    chosen = [values[0] for values in ordered[:4]]
    remaining = [cpu for values in ordered[2:] + ordered[:2] for cpu in values if cpu not in chosen]
    return dict(token=[chosen[0]], pager=[chosen[1]], engram=chosen[2:4], prepare=[remaining[0]])


def configure_layout():
    """Plan role CPUs. Does not change torch threads or the caller's mask."""
    global _layout
    allowed = set(os.sched_getaffinity(0))
    error = None
    try:
        _layout = plan_roles(allowed, read_topology(allowed), DISPATCH_CPUS)
    except (OSError, ValueError, KeyError) as failure:
        _layout = {}
        error = str(failure)
    if decode_roles_on():
        print(
            json.dumps(dict(event="host_roles_decode", roles=_layout, affinity_error=error)),
            flush=True,
        )
    return allowed, error


def configure(torch):
    allowed, error = configure_layout()
    torch.set_num_threads(1)
    print(
        json.dumps(
            dict(
                event="host_roles",
                roles=_layout,
                dispatch_reserved=sorted(DISPATCH_CPUS),
                main_affinity=sorted(allowed),
                torch_threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads(),
                affinity_error=error,
            )
        ),
        flush=True,
    )


def pin_current(role):
    if not _layout or role not in _layout:
        return
    with _lock:
        choices = _layout[role]
        index = _indices.get(role, 0)
        _indices[role] = index + 1
        cpu = choices[index % len(choices)]
    os.sched_setaffinity(0, {cpu})
    effective = sorted(os.sched_getaffinity(0))
    tid = get_native_id()
    with _lock:
        first = (tid, role) not in _logged
        _logged.add((tid, role))
    if first:
        print(
            json.dumps(dict(event="host_role_thread", role=role, tid=tid, requested=[cpu], effective=effective)),
            flush=True,
        )
    if effective != [cpu]:
        raise RuntimeError("host role affinity differs from the configured placement")


def worker_kwargs(role):
    if os.environ.get("QWEN38_DS41_HOST_ROLES") != "1":
        return {}
    return dict(initializer=lambda: pin_current(role))


@contextmanager
def role_scope(role):
    if os.environ.get("QWEN38_DS41_HOST_ROLES") != "1" or not _layout:
        yield
        return
    previous = os.sched_getaffinity(0)
    try:
        pin_current(role)
        yield
    finally:
        os.sched_setaffinity(0, previous)


def token_call(call):
    @wraps(call)
    def wrapped(*args, **kwargs):
        with role_scope("token"):
            return call(*args, **kwargs)

    return wrapped


@contextmanager
def decode_window():
    """Mark one decode pass and pin this thread for that pass only.

    Off, ``0``, and full HOST_ROLES yield with no syscall. Prompt code must
    not enter. Torch thread count is left alone.
    """
    if not decode_roles_on():
        yield
        return
    global _decode_depth
    _decode_depth += 1
    previous = None
    try:
        if _layout and "token" in _layout:
            previous = os.sched_getaffinity(0)
            try:
                pin_current("token")
            except BaseException:
                os.sched_setaffinity(0, previous)
                previous = None
                raise
        yield
    finally:
        _decode_depth -= 1
        if previous is not None:
            os.sched_setaffinity(0, previous)


def pager_pin_if_decode():
    """Pin the pager for one work item while a decode pass is open.

    Returns the mask to restore, or None when this item should stay unpinned.
    A pin miss restores and returns None so the write still runs.
    """
    if not decode_roles_on() or _decode_depth <= 0 or not _layout or "pager" not in _layout:
        return None
    previous = os.sched_getaffinity(0)
    try:
        pin_current("pager")
    except BaseException:
        os.sched_setaffinity(0, previous)
        return None
    return previous


def restore_affinity(previous):
    if previous is not None:
        os.sched_setaffinity(0, previous)
