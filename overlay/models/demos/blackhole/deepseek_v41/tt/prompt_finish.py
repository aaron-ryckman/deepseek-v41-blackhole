# SPDX-License-Identifier: Apache-2.0
"""CPU-only preparation of exact prompt route books from reserved versions."""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from time import perf_counter_ns
from zlib import crc32

from .host_roles import worker_kwargs
from .zero_stall_trace import (
    prepare_residency,
    resident_rows,
    resident_rows_prepared,
    route_faults,
    route_faults_prepared,
)


def read_control():
    primary = os.environ.get("QWEN38_DS41_PROMPT_FINISH")
    if primary is None:
        return None
    if primary not in ("0", "1"):
        raise ValueError("QWEN38_DS41_PROMPT_FINISH requires 0 or 1")
    enabled = primary == "1"
    control = dict(arm="B" if enabled else "A", enabled=enabled, check=False)
    path = os.environ.get("QWEN38_DS41_PROMPT_FINISH_CONTROL")
    if path:
        control = json.loads(Path(path).read_text())
    if (
        type(control) is not dict
        or set(control) != {"arm", "enabled", "check"}
        or type(control["arm"]) is not str
        or not control["arm"]
        or type(control["enabled"]) is not bool
        or type(control["check"]) is not bool
    ):
        raise ValueError("prompt finish control requires arm string and enabled/check booleans")
    return control


def _build(maps, epoch):
    started = perf_counter_ns()
    tables = prepare_residency(maps)
    return epoch, tables, started, perf_counter_ns()


def _differences(left, right, path=()):
    if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
        for index in range(max(len(left), len(right))):
            if index >= len(left) or index >= len(right):
                yield path + (index,), -1, -1
            else:
                yield from _differences(left[index], right[index], path + (index,))
    elif left != right:
        yield path, left, right


def _digest(value):
    return crc32(json.dumps(value, separators=(",", ":")).encode())


class PromptFinish:
    """One owner consumes each pass epoch; the worker holds only private tuples."""

    def __init__(self):
        self.executor = self.future = self.maps = None
        self.epoch = 0
        self.closed = False
        self._logged = None

    def prepare(self, control, *, position, encoder, layers, budget):
        if self.closed:
            raise RuntimeError("prompt finish preparation is closed")
        self.abort()
        self.epoch += 1
        self.control, self.layers = dict(control), layers
        arm = crc32(control["arm"].encode())
        budget.update(
            prompt_finish_arm=arm,
            prompt_finish_enabled=int(control["enabled"]),
            prompt_finish_check=int(control["check"]),
            prompt_finish_encoder=int(encoder),
            prompt_finish_layers=layers,
            prompt_finish_epoch=self.epoch,
        )
        for key in (
            "ready_ns",
            "completed_ns",
            "submit_ns",
            "worker_start_ns",
            "worker_end_ns",
            "submit_ms",
            "worker_ms",
            "wait_ms",
            "book_ms",
            "audit_ms",
            "tables",
            "overlap_ms",
            "worker_errors",
            "check_count",
            "check_mismatches",
            "baseline_crc",
            "prepared_crc",
        ):
            budget["prompt_finish_" + key] = 0
        for key in ("component", "layer", "row", "column", "baseline", "prepared"):
            budget["prompt_finish_mismatch_" + key] = -1
        label = control["arm"], control["enabled"], control["check"]
        if label != self._logged:
            print("PROMPT_FINISH " + json.dumps(dict(control, arm_id=arm, position=position)), flush=True)
            self._logged = label

    @property
    def needs_tables(self):
        return self.control["enabled"] or self.control["check"]

    def start(self, maps, budget):
        budget["prompt_finish_ready_ns"] = perf_counter_ns()
        if not self.needs_tables:
            return
        if self.future is not None or maps is None or len(maps) != self.layers:
            raise RuntimeError("prompt finish requires one complete reserved-map epoch")
        # Copy only the version metadata; a later publication cannot change this task input.
        started = budget["prompt_finish_ready_ns"]
        self.maps = tuple(tuple(tuple(owner) for owner in mapping) for mapping in maps)
        if self.executor is None:
            self.executor = ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="prompt-finish", **worker_kwargs("prepare")
            )
        budget["prompt_finish_submit_ns"] = perf_counter_ns()
        self.future = self.executor.submit(_build, self.maps, self.epoch)
        budget["prompt_finish_submit_ms"] = (perf_counter_ns() - started) / 1e6

    def completed(self, budget):
        budget["prompt_finish_completed_ns"] = perf_counter_ns()

    def book(self, rows, maps, check_routes, budget):
        tables = None
        if self.needs_tables:
            started = perf_counter_ns()
            future, self.future = self.future, None
            try:
                if future is None:
                    raise RuntimeError("prompt finish final-segment preparation was not submitted")
                epoch, tables, begin, end = future.result()
                if epoch != self.epoch:
                    raise RuntimeError("prompt finish preparation epoch differs")
            except BaseException:
                budget["prompt_finish_worker_errors"] += 1
                raise
            finally:
                budget["prompt_finish_wait_ms"] = (perf_counter_ns() - started) / 1e6
            budget.update(
                prompt_finish_worker_start_ns=begin,
                prompt_finish_worker_end_ns=end,
                prompt_finish_worker_ms=(end - begin) / 1e6,
                prompt_finish_tables=len(tables),
                prompt_finish_overlap_ms=max(
                    0, min(end, budget["prompt_finish_completed_ns"]) - max(begin, budget["prompt_finish_ready_ns"])
                )
                / 1e6,
            )
        started = perf_counter_ns()
        raw, true = rows
        from .fidelity import env_on

        if env_on("QWEN38_DS41_ROUTE_BOOK_NATIVE") and not self.control["check"]:
            from .route_book import book_resident_routes

            source = self.maps if self.control["enabled"] else maps
            selected, found = book_resident_routes(raw, true if check_routes else None, source)
        elif self.control["enabled"]:
            found = route_faults_prepared(true, tables) if check_routes else []
            selected = [resident_rows_prepared(layer, table) for layer, table in zip(raw, tables)]
        else:
            found = route_faults(true, maps) if check_routes else []
            selected = [resident_rows(layer, mapping) for layer, mapping in zip(raw, maps)]
        budget["prompt_finish_book_ms"] = (perf_counter_ns() - started) / 1e6
        if self.control["check"]:
            started = perf_counter_ns()
            if self.control["enabled"]:
                baseline = [
                    raw,
                    true,
                    [resident_rows(layer, mapping) for layer, mapping in zip(raw, self.maps)],
                    route_faults(true, self.maps),
                ]
                prepared = [raw, true, selected, found if check_routes else route_faults_prepared(true, tables)]
            else:
                baseline = [raw, true, selected, found if check_routes else route_faults(true, self.maps)]
                prepared = [
                    raw,
                    true,
                    [resident_rows_prepared(layer, table) for layer, table in zip(raw, tables)],
                    route_faults_prepared(true, tables),
                ]
            differences = list(_differences(baseline, prepared))
            budget.update(
                prompt_finish_check_count=1,
                prompt_finish_check_mismatches=len(differences),
                prompt_finish_baseline_crc=_digest(baseline),
                prompt_finish_prepared_crc=_digest(prepared),
            )
            if differences:
                path, old, new = differences[0]
                for key, value in zip(("component", "layer", "row", "column"), path):
                    budget["prompt_finish_mismatch_" + key] = value
                budget["prompt_finish_mismatch_baseline"] = old
                budget["prompt_finish_mismatch_prepared"] = new
            budget["prompt_finish_audit_ms"] = (perf_counter_ns() - started) / 1e6
        self.maps = None
        return selected, found

    def abort(self):
        future, self.future = self.future, None
        if future is not None:
            future.cancel()
        self.maps = None

    def close(self):
        self.abort()
        self.closed = True
        if self.executor is not None:
            self.executor.shutdown(wait=True, cancel_futures=True)
            self.executor = None
