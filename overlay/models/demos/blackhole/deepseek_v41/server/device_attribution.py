"""Opt-in per-pass profiler readout, outside the existing decode timing window."""
from __future__ import annotations

from collections import Counter
import csv
import functools
import importlib
import inspect
import json
import math
import os
from pathlib import Path
import re
import time
import threading

_configuration = None
_generic_launches = None


class PromptQuotaReached(RuntimeError):
    """Intentional diagnostic stop before another complete prefill pass begins."""


def configure():
    """Translate container-visible switches before importing the native runtime."""
    global _configuration
    mode = os.environ.get("QWEN38_DS41_ATTR")
    if not mode:
        _configuration = None
        return None
    if mode not in ("control", "control-gap", "profile"):
        raise ValueError("QWEN38_DS41_ATTR must be control, control-gap or profile")
    target = os.environ.get("QWEN38_DS41_ATTR_OUT")
    if not target:
        raise ValueError("QWEN38_DS41_ATTR_OUT is required for attribution")
    programs = int(os.environ.get("QWEN38_DS41_ATTR_PROGRAMS", "8192"))
    keep = int(os.environ.get("QWEN38_DS41_ATTR_KEEP_PER_ROWS", "2"))
    skip = int(os.environ.get("QWEN38_DS41_ATTR_SKIP_PER_ROWS", "0"))
    quota = int(os.environ.get("QWEN38_DS41_ATTR_PASSES_PER_REQUEST", "0"))
    gap_ms = float(os.environ.get("QWEN38_DS41_ATTR_GAP_MS", "13500")) if mode == "control-gap" else 0.0
    if not math.isfinite(gap_ms) or gap_ms < 0:
        raise ValueError("QWEN38_DS41_ATTR_GAP_MS must be finite and nonnegative")
    switches = {}
    for name in ("COHORT_ROWS", "SKIP_CSV", "SKIP_TRACY", "PROMPT", "PROMPT_ONLY"):
        value = os.environ.get("QWEN38_DS41_ATTR_" + name, "0")
        if value not in ("0", "1"):
            raise ValueError("attribution " + name + " must be 0 or 1")
        switches[name] = value
    prompt_keep = int(os.environ.get("QWEN38_DS41_ATTR_PROMPT_KEEP_PER_TYPE", "2"))
    prompt_skip = int(os.environ.get("QWEN38_DS41_ATTR_PROMPT_SKIP_PER_TYPE", "3"))
    prompt_limit = int(os.environ.get("QWEN38_DS41_ATTR_PROMPT_FULL_LIMIT", "0"))
    prompt_encoder_gap = float(os.environ.get("QWEN38_DS41_ATTR_PROMPT_ENCODER_GAP_MS", str(gap_ms)))
    prompt_full_gap = float(os.environ.get("QWEN38_DS41_ATTR_PROMPT_FULL_GAP_MS", str(gap_ms)))
    if any(not math.isfinite(value) or value < 0 for value in (prompt_encoder_gap, prompt_full_gap)):
        raise ValueError("prompt attribution gaps must be finite and nonnegative")
    if prompt_keep < 0 or prompt_skip < 0 or prompt_limit < 0:
        raise ValueError("prompt attribution retention must be nonnegative")
    if switches["PROMPT_ONLY"] == "1" and switches["PROMPT"] != "1":
        raise ValueError("PROMPT_ONLY requires PROMPT=1")
    if switches["PROMPT_ONLY"] == "1":
        quota = 0
    if prompt_limit and not (switches["PROMPT"] == switches["PROMPT_ONLY"] == "1"):
        raise ValueError("PROMPT_FULL_LIMIT requires PROMPT=1 and PROMPT_ONLY=1")
    if programs < 1000 or keep < 0 or skip < 0 or quota < 0:
        raise ValueError("attribution requires at least 1000 program slots and nonnegative retention")
    if quota and switches["COHORT_ROWS"] != "1":
        raise ValueError("diagnostic pass quota requires fixed row cohorts")
    out = Path(target)
    settings = {
        "TT_METAL_DEVICE_PROFILER": "1" if mode == "profile" else "0",
        "TTNN_OP_PROFILER": "1",
        "TT_METAL_TRACE_PROFILER": "0",
        "TT_METAL_PROFILER_TRACE_TRACKING": "1",
        "TT_METAL_PROFILER_SYNC": "0",
        "TT_METAL_PROFILER_MID_RUN_DUMP": "1",
        "TT_METAL_PROFILER_CPP_POST_PROCESS": "1",
        "TT_METAL_PROFILER_ACCUMULATE": "0",
        "TT_METAL_PROFILER_SUM": "0",
        "TT_METAL_DEVICE_PROFILER_DISPATCH": "0",
        "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT": str(programs),
        "TT_METAL_PROFILER_DIR": str(out / "profiler"),
        "TT_METAL_LOGS_PATH": str(out / "metal-logs"),
        "TT_METAL_PROFILER_DISABLE_DUMP_TO_FILES": switches["SKIP_CSV"],
        "TT_METAL_PROFILER_DISABLE_PUSH_TO_TRACY": switches["SKIP_TRACY"],
    }
    os.environ.update(settings)
    _configuration = dict(out=out, mode=mode, keep_per_rows=keep, settings=settings,
                          gap_ms=gap_ms, cohort_rows=switches["COHORT_ROWS"] == "1",
                          skip_per_rows=skip, passes_per_request=quota,
                          prompt_enabled=switches["PROMPT"] == "1", prompt_only=switches["PROMPT_ONLY"] == "1",
                          prompt_keep=prompt_keep, prompt_skip=prompt_skip, prompt_limit=prompt_limit,
                          prompt_encoder_gap=prompt_encoder_gap, prompt_full_gap=prompt_full_gap)
    return _configuration


def install(engine):
    """Attach after capture/startup; imports and reads remain disabled when unset."""
    if _configuration is None:
        return None
    base = getattr(engine, "base", engine)
    drive = getattr(base, "drive", None)
    if drive is None or not hasattr(engine, "verifier"):
        raise ValueError("device attribution requires the speculative device engine")
    recorder = Recorder(_configuration["out"], _configuration["mode"],
                        keep_per_rows=_configuration["keep_per_rows"], gap_ms=_configuration["gap_ms"],
                        cohort_rows=_configuration["cohort_rows"], skip_per_rows=_configuration["skip_per_rows"],
                        passes_per_request=_configuration["passes_per_request"],
                        prompt_only=_configuration["prompt_only"])
    recorder.mesh = drive.mesh
    recorder.generic_launches = _generic_launches
    if _generic_launches is not None:
        _generic_launches.flush()
    engine._device_attribution = drive._device_attribution = recorder
    if _configuration["prompt_enabled"]:
        prompt = PromptRecorder(_configuration["out"], _configuration["mode"],
                                keep_per_type=_configuration["prompt_keep"], skip_per_type=_configuration["prompt_skip"],
                                full_limit=_configuration["prompt_limit"],
                                encoder_gap_ms=_configuration["prompt_encoder_gap"], full_gap_ms=_configuration["prompt_full_gap"])
        prompt.mesh, prompt.generic_launches = drive.mesh, _generic_launches
        recorder.prompt_recorder = drive._prompt_attribution = prompt
        prompt.emit("config", mode=prompt.mode, prompt_enabled=True, prompt_only=recorder.prompt_only,
                    skip_per_type=prompt.skip_per_type, keep_per_type=prompt.keep_per_type,
                    settings=_configuration["settings"], clock="perf_counter_ns",
                    full_limit=prompt.full_limit, encoder_gap_ms=prompt.encoder_gap_ms, full_gap_ms=prompt.full_gap_ms,
                    timestamp_conversion="existing prefill perf_counter seconds rounded to ns",
                    trace_bounds="native-ready lower bound and next callback completion upper bound")
    recorder.emit("config", mode=recorder.mode, clock="perf_counter_ns",
                  settings=_configuration["settings"], keep_per_rows=recorder.keep_per_rows,
                  control_gap_ms=recorder.gap_ms, cohort_rows=recorder.cohort_rows,
                  skip_per_rows=recorder.skip_per_rows, passes_per_request=recorder.passes_per_request,
                  native_op_name_registry="TTNN_OP_PROFILER enabled for every diagnostic arm before capture",
                  timestamp_conversion="existing perf_counter seconds rounded to ns",
                  clock_alignment="use raw CSV chip frequency and host sandwich constraints; no shared card clock assumed")
    return recorder


def prepare_runtime():
    """Install the narrowly gated GenericOp observer before model capture."""
    global _generic_launches
    if _configuration is None or _generic_launches is not None:
        return
    ttnn = importlib.import_module("ttnn")
    decorators = importlib.import_module("ttnn.decorators")
    _generic_launches = GenericLaunchMap(_configuration["out"])
    _generic_launches.install(ttnn,decorators)


def _model_path(value):
    text = str(value).replace("\\", "/")
    prefix = "models/demos/blackhole/"
    if "\n" in text or prefix not in text:
        return None
    return prefix + text.split(prefix,1)[1]


class GenericLaunchMap:
    """Observe exact launch IDs; ambiguous ranges never become name mappings."""
    def __init__(self,out):
        self.out = Path(out)
        self.by_base = {}
        self.records = []
        self.local = threading.local()
        self.lock = threading.Lock()

    def evidence(self,args,kwargs):
        descriptor = args[1] if len(args)>1 else kwargs.get("program_descriptor",kwargs.get("mesh_program_descriptor"))
        kernels = []
        descriptors = [descriptor] if hasattr(descriptor,"kernels") else []
        if descriptor is not None and not descriptors:
            try:
                descriptors = [entry[1] for entry in descriptor]
            except TypeError:
                pass
        for program in descriptors:
            for kernel in getattr(program,"kernels",()):
                source = _model_path(getattr(kernel,"kernel_source",""))
                if source and source.endswith((".cpp",".hpp",".h")):
                    kernels.append(source)
        callers,meta = [],None
        frame = inspect.currentframe()
        try:
            frame = frame.f_back
            while frame is not None:
                source = _model_path(frame.f_code.co_filename)
                if frame.f_code.co_name == "run_program":
                    value = frame.f_locals.get("meta")
                    if value is not None and hasattr(value,"kernel"):
                        meta = {key:getattr(value,key) for key in ("kernel","variant","rows","cores") if hasattr(value,key)}
                if source and source.startswith("models/demos/blackhole/deepseek_v41/tt/"):
                    entry = dict(source=source,function=frame.f_code.co_name)
                    layer = frame.f_locals.get("layer")
                    if type(layer) is int and 0<=layer<40:entry["layer"]=layer
                    callers.append(entry)
                    if len(callers)>=3:break
                frame = frame.f_back
        finally:
            del frame
        label = str(meta["kernel"]) if meta else None
        if label is None and callers:
            first = callers[0]
            label = first["source"].split("deepseek_v41/tt/",1)[1].replace("/",".").removesuffix(".py") + "." + first["function"]
        if label is None and kernels:
            label = kernels[0].split("/tt/",1)[-1].replace("/",".")
        return dict(name="ds41.generic."+label if label else None,kernel_sources=sorted(set(kernels)),
                    callers=callers,declared_meta=meta)

    def install(self,ttnn,decorators):
        capture = self
        for cls in dict.fromkeys((decorators.FastOperation,decorators.Operation)):
            original = cls.__call__
            def wrapper(operation,*args,_original=original,**kwargs):
                name = getattr(operation,"python_fully_qualified_name","")
                if not name.endswith(".generic_op") or getattr(capture.local,"inside",False):
                    return _original(operation,*args,**kwargs)
                if not capture.lock.acquire(blocking=False):
                    capture.records.append(dict(event="generic_unmapped",reason="concurrent_generic_launch"))
                    return _original(operation,*args,**kwargs)
                capture.local.inside = True
                try:
                    evidence = capture.evidence(args,kwargs)
                    first = int(ttnn._ttnn.get_device_operation_id())
                    result = _original(operation,*args,**kwargs)
                    end = int(ttnn._ttnn.get_device_operation_id())
                    trace = getattr(capture.local,"trace",None)
                    if end != first+1:
                        capture.records.append(dict(event="generic_unmapped",reason="ambiguous_device_id_range",
                                                    first_id=first,end_id=end,trace_id=trace))
                    elif evidence["name"] is None:
                        capture.records.append(dict(event="generic_unmapped",reason="missing_model_source_evidence",
                                                    first_id=first,end_id=end,trace_id=trace))
                    else:
                        entry = dict(evidence,base_runtime_id=first,trace_id=trace,source="exact_generic_launch_id")
                        capture.by_base[first] = entry
                        capture.records.append(dict(event="generic_launch",**entry))
                    return result
                finally:
                    capture.local.inside = False
                    capture.lock.release()
            cls.__call__ = functools.wraps(original)(wrapper)
        begin,end = ttnn.begin_trace_capture,ttnn.end_trace_capture
        @functools.wraps(begin)
        def begin_capture(*args,**kwargs):
            result = begin(*args,**kwargs)
            capture.local.trace = trace_id(result)
            return result
        @functools.wraps(end)
        def end_capture(*args,**kwargs):
            try:
                return end(*args,**kwargs)
            finally:
                capture.local.trace = None
        ttnn.begin_trace_capture,ttnn.end_trace_capture = begin_capture,end_capture

    def for_program(self,chip,runtime):
        # Matches EncodePerDeviceProgramID in the native profiler, including fallback bit.
        if runtime >> 31 or (runtime & 1023) != chip:
            return None
        return self.by_base.get(runtime >> 10)

    def flush(self):
        if not self.records:
            return
        self.out.mkdir(parents=True,exist_ok=True)
        with (self.out/"generic-op-map.jsonl").open("a") as stream:
            for record in self.records:stream.write(json.dumps(record,separators=(",",":"))+"\n")
        self.records.clear()


def trace_id(trace):
    if isinstance(trace, int):
        return trace
    match = re.fullmatch(r"MeshTraceId\((\d+)\)", str(trace))
    if match is None:
        raise ValueError("unsupported trace handle representation")
    return int(match.group(1))


def _ns(seconds):
    return round(seconds * 1_000_000_000)


def _hold_gil_pause(seconds):
    """Match the blocking binding's GIL ownership without a CPU spin."""
    import ctypes
    import errno

    class Timespec(ctypes.Structure):
        _fields_ = [("tv_sec",ctypes.c_long),("tv_nsec",ctypes.c_long)]

    total = round(seconds * 1_000_000_000)
    request = Timespec(total // 1_000_000_000,total % 1_000_000_000)
    remaining = Timespec()
    library = ctypes.PyDLL(None,use_errno=True)
    pause = library.nanosleep
    pause.argtypes = (ctypes.POINTER(Timespec),ctypes.POINTER(Timespec))
    pause.restype = ctypes.c_int
    while pause(ctypes.byref(request),ctypes.byref(remaining)):
        code = ctypes.get_errno()
        if code != errno.EINTR:
            raise OSError(code,"diagnostic control-gap nanosleep failed")
        request.tv_sec,request.tv_nsec = remaining.tv_sec,remaining.tv_nsec


class Recorder:
    def __init__(self, out, mode, *, keep_per_rows, gap_ms=0.0, cohort_rows=False, skip_per_rows=0, passes_per_request=0,
                 prompt_only=False):
        self.out, self.mode = Path(out), mode
        self.keep_per_rows = keep_per_rows
        self.gap_ms = gap_ms if mode == "control-gap" else 0.0
        self.cohort_rows = cohort_rows
        self.original_policy = None
        self.skip_per_rows = skip_per_rows
        self.passes_per_request = passes_per_request
        self.prompt_only = prompt_only
        self.prompt_recorder = None
        self.request_id = 0
        self.request_passes = 0
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "raw").mkdir(exist_ok=True)
        self.path = self.out / "attribution.jsonl"
        self.mesh = None
        self.sequence = 0
        self.active = None
        self.kept = Counter()
        self.seen_rows = Counter()
        self._cpp_offset = 0
        self._cpp_fields = None
        self._op_names = {}
        self.generic_launches = None

    def emit(self, event, **fields):
        with self.path.open("a") as stream:
            stream.write(json.dumps(dict(event=event, **fields), separators=(",", ":")) + "\n")

    def begin_request(self):
        if self.prompt_recorder is not None:
            self.prompt_recorder.begin_request()
        if self.prompt_only:
            return
        self.request_id += 1
        self.request_passes = 0
        self.emit("request_begin", request_id=self.request_id, passes_per_request=self.passes_per_request,
                  start_ns=time.perf_counter_ns())

    def request_limit_reached(self):
        return not self.prompt_only and self.passes_per_request > 0 and self.request_passes >= self.passes_per_request

    def stopped_at_request_limit(self):
        self.emit("request_quota",request_id=self.request_id,passes=self.request_passes,
                  reason="diagnostic_pass_quota",finish_reason="length",end_ns=time.perf_counter_ns())

    def _raw(self, label, keep):
        raw = self.out / "profiler" / ".logs" / "profile_log_device.csv"
        if not raw.exists():
            return dict(present=False, retained=False, bytes=0)
        size = raw.stat().st_size
        if keep:
            destination = self.out / "raw" / (label + ".csv")
            if destination.exists():
                raise FileExistsError("attribution raw sample already exists")
            raw.rename(destination)
            return dict(present=True, retained=True, bytes=size, path=str(destination.relative_to(self.out)))
        raw.unlink()
        return dict(present=True, retained=False, bytes=size)

    def _native_names(self):
        """Read exact per-device runtime IDs from the native profiler's report."""
        report = self.out / "profiler" / ".logs" / "cpp_device_perf_report.csv"
        if not report.exists():
            return self._op_names
        if report.stat().st_size < self._cpp_offset:
            self._cpp_offset, self._cpp_fields = 0, None
        with report.open(newline="") as stream:
            stream.seek(self._cpp_offset)
            reader = csv.DictReader(stream, fieldnames=self._cpp_fields)
            if self._cpp_fields is None:
                self._cpp_fields = reader.fieldnames
                if not {"GLOBAL CALL COUNT", "DEVICE ID", "OP NAME"} <= set(self._cpp_fields or ()):
                    raise ValueError("native profiler report is missing exact runtime/name columns")
            for row in reader:
                name = (row["OP NAME"] or "").strip()
                if not name:
                    continue
                chip, runtime = int(row["DEVICE ID"]), int(row["GLOBAL CALL COUNT"])
                key = str(chip) + ":" + str(runtime)
                entry = self._op_names.setdefault(key, dict(name=name, source="native_cpp_report", observations=0, trace_ids=[]))
                if entry["name"] != name:
                    raise ValueError("native runtime ID has conflicting operation names")
                entry["observations"] += 1
                trace = (row.get("METAL TRACE ID") or "").strip()
                if trace and int(trace) not in entry["trace_ids"]:
                    entry["trace_ids"].append(int(trace))
            self._cpp_offset = stream.tell()
        temporary = self.out / "op-map.tmp"
        temporary.write_text(json.dumps(self._op_names, separators=(",", ":")))
        temporary.replace(self.out / "op-map.json")
        return self._op_names

    def _read(self, label, *, keep=False):
        if self.mode != "profile":
            return dict(enabled=False, programs=[])
        begin = time.perf_counter_ns()
        self.emit("read_begin", label=label, pass_id=self.sequence, start_ns=begin)
        print("ATTR_READ_BEGIN " + json.dumps(dict(label=label, pass_id=self.sequence, start_ns=begin)), flush=True)
        try:
            ttnn = importlib.import_module("ttnn")
            native_begin = time.perf_counter_ns()
            ttnn.ReadDeviceProfiler(self.mesh)
            native_end = time.perf_counter_ns()
            getter = getattr(ttnn.profiler, "get_latest_programs_perf_data", None)
            if getter is None:
                getter = ttnn._ttnn.profiler.get_latest_programs_perf_data
            latest = getter()
            getter_end = time.perf_counter_ns()
            programs = []
            for chip, values in latest.items():
                for program in values:
                    uid = program.program_execution_uid
                    analyses = {}
                    for name in ("DEVICE KERNEL DURATION [ns]", "DEVICE FW DURATION [ns]"):
                        item = program.program_analyses_results.get(name)
                        if item is not None and 0 <= item.start_timestamp < item.end_timestamp:
                            analyses[name] = dict(start_cycle=int(item.start_timestamp),
                                                  end_cycle=int(item.end_timestamp), duration_ns=float(item.duration))
                    programs.append(dict(chip=int(chip), runtime_id=int(uid.runtime_id),
                                         trace_id=int(uid.trace_id), trace_counter=int(uid.trace_id_counter),
                                         core_count=int(program.core_count), analyses=analyses))
            serialized = time.perf_counter_ns()
            names = self._native_names()
            combined_names = dict(names)
            named = 0
            generic_named = 0
            for program in programs:
                key = str(program["chip"]) + ":" + str(program["runtime_id"])
                entry = names.get(key)
                if entry is not None:
                    program["op_name"] = entry["name"]
                    program["op_name_source"] = entry["source"]
                    named += 1
                generic = self.generic_launches.for_program(program["chip"],program["runtime_id"]) if self.generic_launches is not None else None
                if generic is not None:
                    program["native_op_name"] = program.get("op_name")
                    program["op_name"] = generic["name"]
                    program["op_name_source"] = generic["source"]
                    program["op_evidence"] = generic
                    combined_names[key] = dict(name=generic["name"],source=generic["source"],evidence=generic)
                    generic_named += 1
            if self.generic_launches is not None:
                self.generic_launches.flush()
            if generic_named:
                temporary = self.out/"op-map.tmp"
                temporary.write_text(json.dumps(combined_names,separators=(",",":")))
                temporary.replace(self.out/"op-map.json")
            names_end = time.perf_counter_ns()
            raw = self._raw(label, keep)
            end = time.perf_counter_ns()
            print("ATTR_READ_END " + json.dumps(dict(label=label, pass_id=self.sequence, end_ns=end,
                  programs=len(programs), raw_bytes=raw["bytes"])), flush=True)
            return dict(enabled=True, start_ns=begin, end_ns=end, elapsed_ns=end-begin,
                        programs=programs, raw=raw, named_programs=named, generic_named_programs=generic_named,
                        component_ns=dict(native_read_cpp_csv=native_end-native_begin,
                            getter=getter_end-native_end, python_program_serialization=serialized-getter_end,
                            exact_name_report_join=names_end-serialized, raw_rotation=end-names_end),
                        native_timing_limitation="read/decode, C++ analysis, CSV and Tracy share one native binding; not separately timed")
        except BaseException as error:
            self.emit("read_error", label=label, pass_id=self.sequence,
                      start_ns=begin, end_ns=time.perf_counter_ns(), error=repr(error))
            raise

    def _row_policy(self, engine, max_tokens):
        if not self.cohort_rows:
            return None
        if self.original_policy is None:
            self.original_policy = {key:getattr(engine,key) for key in ("redraft","redraft_min","redraft_last","stop_costs")}
        for key,value in self.original_policy.items():
            setattr(engine,key,value)
        if getattr(engine,"device_drafts",None) != 4 or getattr(engine,"suffix",None) != 0 or self.original_policy["redraft"] != 4:
            raise ValueError("fixed row cohorts require the stack-2 four plus four draft policy without suffix")
        document = json.loads((self.out / "control.json").read_text())
        desired = document.get("desired_rows") if isinstance(document,dict) else None
        if type(desired) is not int or desired not in (5,9):
            raise ValueError("control.json desired_rows must be 5 or 9")
        if desired == 5:
            engine.redraft = 0
        else:
            engine.redraft_min = engine.redraft_last = 0.0
            engine.stop_costs = None
        return dict(desired_rows=desired, original=dict(self.original_policy),
                    effective={key:getattr(engine,key) for key in self.original_policy},
                    remaining_tokens=max_tokens, full_width_eligible=max_tokens is None or max_tokens >= desired,
                    intervention="redraft policy only; no fabricated proposals or row padding")

    def begin_pass(self, engine, plan, position, *, max_tokens=None):
        """Drain work outside the ledger pass before its original start timestamp."""
        if self.prompt_only:
            return
        self.sequence += 1
        engine._attr_pass_id = self.sequence
        policy = self._row_policy(engine,max_tokens)
        baseline = self._read("baseline-" + str(self.sequence))
        self.active = dict(pass_id=self.sequence, position=int(position),
                           initial_rows=getattr(plan, "rows", None), submissions=[], fused=[], row_policy=policy)
        self.emit("pass_begin", pass_id=self.sequence, request_id=self.request_id, position=int(position),
                  initial_rows=getattr(plan, "rows", None), baseline=baseline,
                  row_policy=policy,end_ns=time.perf_counter_ns())

    def execute_trace(self, ttnn, mesh, trace, *, cq_id, blocking):
        if self.prompt_only and self.active is None:
            return ttnn.execute_trace(mesh, trace, cq_id=cq_id, blocking=blocking)
        before = time.perf_counter_ns()
        result = ttnn.execute_trace(mesh, trace, cq_id=cq_id, blocking=blocking)
        after = time.perf_counter_ns()
        if self.active is not None:
            self.active["submissions"].append(dict(trace_id=trace_id(trace), cq_id=cq_id,
                                                    start_ns=before, end_ns=after))
        return result

    def fused(self, plan, specs, started, stopped):
        if self.active is None:
            return
        self.active["fused"].append(dict(start_ns=_ns(started), end_ns=_ns(stopped),
                                         rows=getattr(plan, "rows", None), prefill=bool(getattr(plan, "prefill", False)),
                                         traces=[trace_id(spec["trace"]) for spec in specs]))

    def finish_pass(self, engine, plan, started, drafted, verified, finished):
        if self.prompt_only:
            return
        if self.active is None:
            raise RuntimeError("attribution pass finished without begin")
        state = self.active
        rows = getattr(plan, "rows", None)
        keep = rows in (5, 9) and self.seen_rows[rows] >= self.skip_per_rows and self.kept[rows] < self.keep_per_rows
        overhead_started = time.perf_counter_ns()
        try:
            readout = self._read("pass-" + str(state["pass_id"]) + "-rows-" + str(rows), keep=keep)
            gap = None
            if self.mode == "control-gap":
                gap_start = time.perf_counter_ns()
                _hold_gil_pause(self.gap_ms / 1000)
                gap_end = time.perf_counter_ns()
                gap = dict(requested_ms=self.gap_ms,start_ns=gap_start,end_ns=gap_end,elapsed_ns=gap_end-gap_start,
                           gil_mode="held_via_PyDLL_nanosleep")
            if keep and readout.get("raw", {}).get("retained"):
                self.kept[rows] += 1
            self.seen_rows[rows] += 1
            self.request_passes += 1
            for index, window in enumerate(state["fused"]):
                self.emit("fused", pass_id=state["pass_id"], request_id=self.request_id, index=index, **window)
            self.emit("pass", pass_id=state["pass_id"], request_id=self.request_id, request_pass=self.request_passes,
                      row_sample_index=self.seen_rows[rows], skip_per_rows=self.skip_per_rows,
                      position=state["position"], rows=rows,
                      prefill=bool(getattr(plan, "prefill", False)), plan_traces=[trace_id(t) for t in getattr(plan, "traces", ())],
                      start_ns=_ns(started), drafted_ns=_ns(drafted), verified_ns=_ns(verified), finished_ns=_ns(finished),
                      submissions=state["submissions"], fused_count=len(state["fused"]), readout=readout,
                      control_gap=gap, row_policy=state["row_policy"],
                      post_pass_started_ns=overhead_started, post_pass_end_ns=time.perf_counter_ns())
        finally:
            self.active = None


class PromptRecorder(Recorder):
    """Attribute real prefill calls independently of decode counters and output."""

    def __init__(self, out, mode, *, keep_per_type, skip_per_type, full_limit=0, encoder_gap_ms=0.0, full_gap_ms=0.0):
        super().__init__(out, mode, keep_per_rows=0)
        self.path = self.out / "prompt-attribution.jsonl"
        self.keep_per_type, self.skip_per_type = keep_per_type, skip_per_type
        self.full_limit = full_limit
        self.encoder_gap_ms = encoder_gap_ms if mode == "control-gap" else 0.0
        self.full_gap_ms = full_gap_ms if mode == "control-gap" else 0.0

    def check_prompt_quota(self, position):
        completed = self.seen_rows["prompt_full"]
        if self.full_limit and completed >= self.full_limit:
            self.emit("prompt_quota", kind="prompt_full", reason="diagnostic_prompt_full_limit",
                      full_limit=self.full_limit, completed_full_passes=completed, request_id=self.request_id,
                      prompt_pass_id=self.sequence, next_position=int(position), end_ns=time.perf_counter_ns())
            raise PromptQuotaReached("diagnostic prompt full-pass quota reached")

    def emit(self, event, **fields):
        fields.setdefault("record_kind", "prompt")
        if self.active is not None:
            fields.setdefault("kind", self.active["kind"])
        super().emit(event, **fields)

    def begin_prompt(self, plan, engine, consumed, position, *, encoder, read, read_ahead=False):
        if self.active is not None:
            raise RuntimeError("prompt attribution already active")
        self.sequence += 1
        specs = getattr(engine, "specs", ())
        bodies = sorted({layer for spec in specs for layer in spec.get("bodies", ())})
        touched = sorted({layer for spec in specs for layer in spec.get("touched", ())})
        self.active = dict(pass_id=self.sequence, prompt_pass_id=self.sequence, request_id=self.request_id,
                           kind="prompt_encoder" if encoder else "prompt_full", position=int(position),
                           rows=int(plan.rows), valid_rows=int(consumed), read=bool(read), read_ahead=bool(read_ahead),
                           encoder=bool(encoder), layer_ids=bodies, body_layers=bodies, touched_layers=touched,
                           layer_count=len(bodies),
                           plan_traces=[trace_id(spec["trace"]) for spec in specs],
                           submissions=[], fused=[], attempts=[], native_windows=[], pending_native={})
        try:
            baseline = self._read("prompt-baseline-" + str(self.sequence))
            fields = {key:value for key,value in self.active.items() if key != "pending_native"}
            self.emit("prompt_begin", **fields, baseline=baseline, end_ns=time.perf_counter_ns())
        except BaseException as error:
            self.abort_prompt(error)
            raise

    def native_ready(self, engine, index):
        if self.active is None:
            return
        self.active["pending_native"][(id(engine), index)] = time.perf_counter_ns()

    def native_completed(self, engine, index):
        if self.active is None:
            return
        end = time.perf_counter_ns()
        previous = index - 1
        start = self.active["pending_native"].pop((id(engine), previous), None)
        if index > 0 and start is None:
            raise RuntimeError("prompt trace completion has no ready bound")
        if start is not None:
            self.active["submissions"].append(dict(trace_id=trace_id(engine.specs[previous]["trace"]),
                start_ns=start, end_ns=end, bound_kind="native_ready_to_completed",
                attempt=len(self.active["attempts"]), cq_id=0))

    def prompt_attempt(self, attempt, prepared, replayed, stats):
        if self.active is not None:
            self.active["attempts"].append(dict(attempt=attempt, start_ns=_ns(prepared), end_ns=_ns(replayed),
                native_trace_wall_ns=stats.get("native_trace_wall_ns"),
                native_trace_replays=stats.get("native_trace_replays")))

    def native_window(self, engine, started, stopped):
        if self.active is not None:
            self.active["native_windows"].append(dict(start_ns=_ns(started), end_ns=_ns(stopped),
                attempt=len(self.active["attempts"]),
                traces=[trace_id(spec["trace"]) for spec in engine.specs[engine.native_from:]],
                native_from=engine.native_from, bound_kind="existing_native_run_window"))

    def finish_prompt(self, plan, started, prepared, replayed, finished):
        if self.active is None:
            raise RuntimeError("prompt attribution finished without begin")
        state = self.active
        kind = state["kind"]
        keep = self.seen_rows[kind] >= self.skip_per_type and self.kept[kind] < self.keep_per_type
        overhead = time.perf_counter_ns()
        try:
            if state["pending_native"]:
                raise RuntimeError("prompt trace completion bounds missing")
            readout = self._read("prompt-" + str(self.sequence) + "-" + kind, keep=keep)
            gap = None
            if self.mode == "control-gap":
                requested = self.encoder_gap_ms if kind == "prompt_encoder" else self.full_gap_ms
                gap_start = time.perf_counter_ns()
                _hold_gil_pause(requested / 1000)
                gap_end = time.perf_counter_ns()
                gap = dict(requested_ms=requested, start_ns=gap_start, end_ns=gap_end,
                           elapsed_ns=gap_end-gap_start, gil_mode="held_via_PyDLL_nanosleep")
            if readout.get("raw", {}).get("retained"):
                self.kept[kind] += 1
            self.seen_rows[kind] += 1
            self.request_passes += 1
            fields = {key:value for key,value in state.items() if key != "pending_native"}
            self.emit("prompt_pass", **fields, type_sample_index=self.seen_rows[kind],
                skip_per_type=self.skip_per_type, keep_per_type=self.keep_per_type,
                request_prompt_pass=self.request_passes, retry_count=max(0, len(state["attempts"])-1),
                expected_trace_executions=len(state["plan_traces"])*len(state["attempts"]),
                trace_bounds_complete=len(state["submissions"]) == len(state["plan_traces"])*len(state["attempts"]),
                start_ns=_ns(started), prepared_ns=_ns(prepared), replayed_ns=_ns(replayed), finished_ns=_ns(finished),
                readout=readout, control_gap=gap, post_pass_started_ns=overhead, post_pass_end_ns=time.perf_counter_ns())
        except BaseException as error:
            self.abort_prompt(error)
            raise
        finally:
            self.active = None

    def abort_prompt(self, error):
        if self.active is None:
            return
        state = self.active
        try:
            self.emit("prompt_error", prompt_pass_id=state["prompt_pass_id"], pass_id=state["pass_id"],
                      request_id=self.request_id, valid_rows=state["valid_rows"], error=repr(error),
                      end_ns=time.perf_counter_ns())
        finally:
            self.active = None
