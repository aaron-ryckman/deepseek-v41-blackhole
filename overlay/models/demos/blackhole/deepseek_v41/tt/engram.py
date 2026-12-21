"""Exact host n-gram lookup with a device-only Engram projection and gate.

Hashing and sparse table upload happen before the captured device body. The
initial correctness path replicates projection weights on every mesh device.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from threading import Condition, Lock
from time import perf_counter

import torch

from models.demos.blackhole.deepseek_v41.reference.loader import dequantize_weight, upstream_model
from .host_roles import worker_kwargs
from .host_overlap import BoundedHostCache

def cached_hash_state(args, tokenizer, cache_dir):
    """Use the upstream hash algorithm with a tokenizer-content-addressed map."""
    upstream_model()
    import engram

    fingerprint = hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest()
    path = Path(cache_dir) / f"token-map-{fingerprint}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        saved = torch.load(path, weights_only=True)
        lookup, size = saved["lookup"], saved["size"]
    else:
        lookup, size = engram.build_compressed_token_map(tokenizer)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        torch.save(dict(lookup=lookup, size=size), temporary)
        temporary.replace(path)
    if len(lookup) != len(tokenizer) or size != args.engram_compressed_vocab_size:
        raise ValueError("Compressed token map does not match the checkpoint configuration")
    # Build the upstream state without mutating the module-global normalizer.
    layout = engram.EngramLayout.from_args(args)
    state = engram.NgramHashState.__new__(engram.NgramHashState)
    torch.nn.Module.__init__(state)
    state.layout = layout
    state.pad_id = lookup[args.engram_pad_id]
    primes = torch.tensor(layout.primes, dtype=torch.int64)
    flat = primes.flatten(1)
    offsets = torch.cat((torch.zeros((flat.shape[0], 1), dtype=torch.int64), flat[:, :-1].cumsum(-1)), -1)
    for name, value in dict(
        primes=primes,
        offsets=offsets,
        multipliers=engram.compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, size),
        token_map=torch.tensor(lookup, dtype=torch.int64),
        cache=torch.empty(args.max_batch_size, args.max_seq_len, dtype=torch.int64),
    ).items():
        state.register_buffer(name, value, persistent=False)
    return state


# Packed tables hold two E2M1 values per byte, low nibble first: one pair for each byte value.
E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
E2M1_PAIRS = torch.stack((E2M1.repeat(16), E2M1.repeat_interleave(16)), -1)
MADV_WILLNEED = 3
# PyDLL keeps the GIL: a CDLL call hands it to the pager thread and waits a full slice to get it back, 96 times a token.
_libc = ctypes.PyDLL(None, use_errno=True)
_libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
PAGE_BYTES = os.sysconf("SC_PAGESIZE")


def schedule_rows(base, row_bytes, rows):
    """Queue the pages of these table rows so their faults overlap in the kernel."""
    for row in rows:
        start = base + row * row_bytes
        page = start & -PAGE_BYTES
        _libc.madvise(page, start + row_bytes - page, MADV_WILLNEED)


_GATHER_LIB = None


def _gather_lib():
    """One native call copies every row and releases the GIL, so the two layers overlap."""
    global _GATHER_LIB
    if _GATHER_LIB is None:
        path = Path(__file__).with_name("engram_gather.so")
        if not path.is_file():
            raise RuntimeError(f"Engram gather library is missing: {path.name}")
        lib = ctypes.CDLL(str(path))
        lib.engram_gather.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_void_p,
            ctypes.c_uint64,
        )
        lib.engram_gather.restype = None
        _GATHER_LIB = lib
    return _GATHER_LIB


def _advisory_lib():
    """Load the advisory function on demand. CDLL releases the GIL for this call."""
    lib = _gather_lib()
    try:
        advise = lib.engram_advise
    except AttributeError as error:
        raise RuntimeError("Stale Engram helper: use a fresh serving tree to build engram_gather.so") from error
    advise.argtypes = (
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_uint64,
    )
    advise.restype = ctypes.c_uint64
    return lib


def schedule_rows_batched(weight, scale, rows):
    """Advise both immutable contiguous tables in one native, GIL-free batch."""
    if not rows:
        return 0
    index = torch.tensor(rows, dtype=torch.int64)
    return _advisory_lib().engram_advise(
        ctypes.c_void_p(weight.data_ptr()),
        ctypes.c_uint64(weight.shape[-1] * weight.element_size()),
        ctypes.c_void_p(scale.data_ptr()),
        ctypes.c_uint64(scale.shape[-1] * scale.element_size()),
        ctypes.c_void_p(index.data_ptr()),
        ctypes.c_uint64(len(rows)),
        ctypes.c_uint64(PAGE_BYTES),
    )


def gather_rows(tensor, rows):
    """Copy chosen rows from the mapped table. index_select on it costs more than the bytes."""
    width = tensor.shape[-1]
    if not rows:
        return tensor.new_empty((0, width))
    row_bytes = width * tensor.element_size()
    out = torch.empty((len(rows), width), dtype=tensor.dtype)
    index = torch.tensor(rows, dtype=torch.int64)
    _gather_lib().engram_gather(
        ctypes.c_void_p(tensor.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_uint64(row_bytes),
        ctypes.c_void_p(index.data_ptr()),
        ctypes.c_uint64(len(rows)),
    )
    return out


def advise_random(tensor):
    """Rows are hashed, so each page fault's readahead is wasted drive time."""
    address, size = tensor.data_ptr(), tensor.numel() * tensor.element_size()
    start = address & ~(mmap.PAGESIZE - 1)
    ctypes.CDLL(None).madvise(ctypes.c_void_p(start), ctypes.c_size_t(size + address - start), mmap.MADV_RANDOM)


_GATHER_LOGGED = False


class EngramRows:
    """Read only selected rows from the mmapped table and row scales.

    Tables are FP8, or packed 4-bit when ``tables`` names a checkpoint holding them.
    An unlocked table misses the page cache on most rows, so each lookup first
    asks the kernel for all of its pages at once instead of faulting them in turn.
    """

    locked = False

    def __init__(self, checkpoint, layer_id, tables=None):
        self.checkpoint = tables if tables is not None else checkpoint
        self.prefix = f"layers.{layer_id}.engram."
        self.weight = self.checkpoint.tensor(self.prefix + "embed.weight")
        self.scale = self.checkpoint.tensor(self.prefix + "embed.scale")
        self.packed = self.weight.dtype == torch.uint8
        elements = self.weight.shape[1] * (2 if self.packed else 1)
        if self.weight.shape[0] != self.scale.shape[0] or elements % self.scale.shape[1]:
            raise ValueError("Invalid Engram row scale shape")
        advise_random(self.weight)
        advise_random(self.scale)
        self.reuse = os.environ.get("QWEN38_DS41_ENGRAM_REUSE") == "1"
        self.reuse_cache = BoundedHostCache(8 * 1024 * 1024, max_entries=1024) if self.reuse else None
        self.reuse_lock = Lock() if self.reuse else None
        self.reuse_stats = (
            dict(
                calls=0,
                context_hits=0,
                context_misses=0,
                context_duplicates=0,
                table_rows=0,
                table_duplicates=0,
                native_advice_calls=0,
                advice_failures=0,
            )
            if self.reuse
            else None
        )
        self._reuse_logged = False
        contiguous = self.weight.is_contiguous() and self.scale.is_contiguous()
        # One native advise for the uncached gather. Reuse stays off; a missing symbol falls back later.
        self.one_shot_advice = (
            os.environ.get("QWEN38_DS41_ENGRAM_ADVISE") == "1"
            and not self.reuse
            and not self.locked
            and contiguous
        )
        self.batch_advice = self.reuse and not self.locked and contiguous
        if self.batch_advice:
            _advisory_lib()
        if self.reuse:
            print(
                json.dumps(
                    dict(
                        event="engram_reuse",
                        layer=layer_id,
                        key="full_ordered_hash_tuple",
                        bytes_per_reader=self.reuse_cache.limit,
                        max_entries=self.reuse_cache.max_entries,
                        native_advice=self.batch_advice,
                    )
                ),
                flush=True,
            )
        # index_select on the full mapped table costs more than the row bytes.
        self.gather = (
            (os.environ.get("QWEN38_DS41_ENGRAM_GATHER") == "1" or self.reuse)
            and not self.locked
            and self.weight.is_contiguous()
            and self.scale.is_contiguous()
        )
        if self.gather:
            _gather_lib()
            global _GATHER_LOGGED
            if not _GATHER_LOGGED:
                print('{"event": "engram_gather", "copy": "native"}', flush=True)
                _GATHER_LOGGED = True

    def lookup(self, ids):
        if ids.device.type != "cpu" or ids.dtype != torch.int64:
            raise ValueError("Engram ids must be host int64")
        if ids.numel() and (ids.min() < 0 or ids.max() >= self.weight.shape[0]):
            raise IndexError("Engram hash outside table")
        if getattr(self, "reuse", False) and ids.numel():
            with self.reuse_lock:
                return self._lookup_reused(ids)
        return self._lookup_uncached(ids)

    def _advise_batched(self, chosen):
        """Advise weight and scale once. A stale helper keeps the default per-row loop."""
        try:
            failures = schedule_rows_batched(self.weight, self.scale, chosen)
        except RuntimeError as error:
            # Reuse still raises on a stale helper. Only the one-shot switch falls back.
            if not getattr(self, "one_shot_advice", False) or "Stale Engram helper" not in str(error):
                raise
            from .fidelity import note_engram_advise_fallback

            note_engram_advise_fallback()
            schedule_rows(self.weight.data_ptr(), self.weight[0].numel() * self.weight.element_size(), chosen)
            schedule_rows(self.scale.data_ptr(), self.scale[0].numel() * self.scale.element_size(), chosen)
            return
        stats = getattr(self, "reuse_stats", None)
        if stats is not None:
            stats["advice_failures"] += failures
            stats["native_advice_calls"] += 1
        if getattr(self, "one_shot_advice", False):
            from .fidelity import note_engram_advise_batch

            note_engram_advise_batch()

    def _lookup_reused(self, ids):
        # Hashing still runs for every speculative/replayed position. Its complete
        # ordered output, scoped to this reader's immutable tables, determines all
        # looked-up bits. Token identity and accepted-prefix length are insufficient.
        contexts = [tuple(row) for row in ids.reshape(-1, ids.shape[-1] if ids.ndim else 1).tolist()]
        unique = list(dict.fromkeys(contexts))
        cache, stats = self.reuse_cache, self.reuse_stats
        resolved, missing = {}, []
        for key in unique:
            if key in cache.entries:
                resolved[key] = cache.get(key, 0, lambda: None)
            else:
                missing.append(key)
        stats["calls"] += 1
        stats["context_hits"] += len(resolved)
        stats["context_misses"] += len(missing)
        stats["context_duplicates"] += len(contexts) - len(unique)
        if missing:
            # Also dedupe shared physical table rows across distinct contexts.
            rows = list(dict.fromkeys(row for key in missing for row in key))
            values = self._lookup_uncached(torch.tensor(rows, dtype=torch.int64))
            stats["table_rows"] += len(rows)
            stats["table_duplicates"] += sum(map(len, missing)) - len(rows)
            row_index = {row: index for index, row in enumerate(rows)}
            for key in missing:
                index = torch.tensor([row_index[row] for row in key], dtype=torch.int64)
                charge = len(key) * values.shape[-1] * values.element_size() + 512 + len(key) * 40
                # index_select owns exactly this entry's payload, never a view into
                # the larger miss batch. Existing hits remain pinned in resolved
                # while inserting misses can evict them from the bounded LRU.
                resolved[key] = cache.get(key, charge, lambda index=index: values.index_select(0, index))
        result = torch.stack([resolved[key] for key in contexts]).reshape(
            *ids.shape, self.weight.shape[-1] * (2 if self.packed else 1)
        )
        reused = stats["context_hits"] + stats["context_duplicates"] + stats["table_duplicates"] > 0
        if stats["calls"] == 1 or stats["calls"] % 256 == 0 or (reused and not self._reuse_logged):
            print(
                json.dumps(
                    dict(
                        event="engram_reuse_stats",
                        layer=self.prefix,
                        locked=bool(self.locked),
                        **stats,
                        cache_bytes=cache.bytes,
                        cache_entries=len(cache.entries),
                        evictions=cache.evictions,
                    )
                ),
                flush=True,
            )
        self._reuse_logged |= reused
        return result

    def _lookup_uncached(self, ids):
        flat = ids.reshape(-1)
        # FP8 index_select is unsupported on some host torch builds: gather raw bytes.
        chosen = flat.tolist() if not self.locked else None
        if chosen is not None and (getattr(self, "batch_advice", False) or getattr(self, "one_shot_advice", False)):
            if chosen:
                self._advise_batched(chosen)
        elif chosen is not None:
            schedule_rows(self.weight.data_ptr(), self.weight[0].numel() * self.weight.element_size(), chosen)
            schedule_rows(self.scale.data_ptr(), self.scale[0].numel() * self.scale.element_size(), chosen)
        # The model factory can install a memory lock after this reader was
        # constructed. Enabled reuse must honor that current state on misses.
        if self.gather and not (getattr(self, "reuse", False) and self.locked):
            weight = gather_rows(self.weight, chosen)
            scale = gather_rows(self.scale, chosen)
            if self.packed:
                rows = E2M1_PAIRS[weight.long()].flatten(-2)
            else:
                rows = weight.float()
            scales = scale.float()
        elif self.packed:
            rows = E2M1_PAIRS[self.weight.index_select(0, flat).long()].flatten(-2)
            scales = self.scale.index_select(0, flat).float()
        else:
            rows = self.weight.view(torch.uint8).index_select(0, flat).view(self.weight.dtype).float()
            scales = self.scale.index_select(0, flat).float()
        width = rows.shape[-1] // scales.shape[-1]
        return (rows * scales.repeat_interleave(width, -1)).bfloat16().reshape(*ids.shape, rows.shape[-1])


def _lookup_rows(reader, ids):
    started = perf_counter()
    rows = reader.lookup(ids)
    return rows, started, perf_counter()


def _interval_union(intervals):
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return merged


class _EngramRowBatch:
    def __init__(self, futures):
        self.futures, self.waits = futures, []

    def result(self, layer):
        started = perf_counter()
        try:
            rows, begin, end = self.futures[layer].result()
        finally:
            finished = perf_counter()
            self.waits.append((started, finished))
        return rows, (end - begin) * 1000, (finished - started) * 1000

    def stats(self):
        work = [(begin, end) for _, begin, end in (future.result() for future in self.futures.values())]
        union = _interval_union(work)
        wait = _interval_union(self.waits)
        wall = sum(end - begin for begin, end in union)
        waiting_work = sum(max(0.0, min(end, stop) - max(begin, start)) for begin, end in union for start, stop in wait)
        return dict(
            # Sum of actual job wall durations, even when jobs overlap each other.
            engram_lookup_ms=sum(end - begin for begin, end in work) * 1000,
            engram_lookup_parallel_wall_ms=wall * 1000,
            engram_lookup_wait_ms=sum(end - begin for begin, end in self.waits) * 1000,
            # Time any lookup runs while the calling thread is not awaiting rows.
            engram_lookup_overlap_ms=max(0.0, wall - waiting_work) * 1000,
            engram_prefetch_jobs=len(self.futures),
            engram_prefetch_workers=2,
        )


class EngramRowPrefetch:
    """Bounded CPU-only current-token jobs; every batch drains before returning."""

    def __init__(self, readers):
        self.readers = readers
        self._executor = None
        self._lock = Condition()
        self._active = self._closed = False

    @contextmanager
    def batch(self, ids):
        with self._lock:
            if self._closed:
                raise RuntimeError("Engram prefetch is closed")
            if self._active:
                raise RuntimeError("Engram prefetch batch already active")
            self._active = True
        futures = {}
        try:
            # Snapshot all views before workers start. No worker can observe a
            # later hash-buffer mutation or access a device upload API.
            if any(value.device.type != "cpu" or value.dtype != torch.int64 for value in ids.values()):
                raise ValueError("Engram prefetch ids must be host int64")
            snapshots = {layer: value.detach().clone() for layer, value in ids.items()}
            if snapshots and self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=2, thread_name_prefix="engram-row", **worker_kwargs("engram")
                )
            for layer, snapshot in snapshots.items():
                futures[layer] = self._executor.submit(_lookup_rows, self.readers[layer], snapshot)
            yield _EngramRowBatch(futures)
        finally:
            import sys

            propagating = sys.exc_info()[0] is not None
            failure = None
            for future in futures.values():
                while True:
                    try:
                        future.result()
                        break
                    except BaseException as error:
                        failure = failure or error
                        if future.done():
                            break
            with self._lock:
                self._active = False
                self._lock.notify_all()
            if failure is not None and not propagating:
                raise failure

    def close(self):
        with self._lock:
            self._closed = True
            self._lock.wait_for(lambda: not self._active)
            executor = self._executor
        if executor is not None:
            executor.shutdown(wait=True)

    def __del__(self):
        self.close()


class Engram:
    """Replicated device body, accepting uploaded rows and four residual copies."""

    def __init__(self, checkpoint, layer_id, mesh_device, *, eps=1e-20):
        import ttnn

        self.mesh_device, self.eps = mesh_device, eps
        prefix = f"layers.{layer_id}.engram."
        weight = checkpoint.tensor(prefix + "wkv.weight")
        if weight.element_size() == 1:
            weight = dequantize_weight(weight, checkpoint.tensor(prefix + "wkv.scale"))
        self.dim = checkpoint.tensor(prefix + "q_weight").shape[-1]
        self.copies = checkpoint.tensor(prefix + "q_weight").shape[-2]
        self.projection = self.upload(weight.T.contiguous().bfloat16())
        self.gate_weight = self.upload(
            (checkpoint.tensor(prefix + "q_weight").float() * checkpoint.tensor(prefix + "k_weight").float()).reshape(
                1, 1, self.copies, self.dim
            )
        )

    def upload(self, tensor):
        import ttnn

        return ttnn.from_torch(
            tensor,
            device=self.mesh_device,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )

    def upload_rows(self, rows, *, output_tensor=None):
        """Upload before capture, or refresh a persistent trace input in place."""
        import ttnn

        if rows.ndim != 4:
            raise ValueError("Engram rows must have shape [batch, sequence, hash columns, head width]")
        rows = rows.flatten(-2).unsqueeze(-2)
        if output_tensor is None:
            return self.upload(rows)
        source = ttnn.from_torch(
            rows,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh_device),
        )
        if tuple(source.shape) != tuple(output_tensor.shape):
            raise ValueError("Persistent Engram input shape changed")
        ttnn.copy_host_to_device_tensor(source, output_tensor)
        return output_tensor

    def __call__(self, x, uploaded_rows, token_mask=None):
        import ttnn

        kv = ttnn.matmul(uploaded_rows, self.projection)
        shape = tuple(x.shape)
        key = ttnn.reshape(kv[..., : self.copies * self.dim], shape)
        value = kv[..., self.copies * self.dim :]
        h = ttnn.typecast(x, ttnn.float32)
        key = ttnn.typecast(key, ttnn.float32)
        rstd = ttnn.multiply(
            ttnn.rsqrt(ttnn.add(ttnn.mean(ttnn.square(h), dim=-1, keepdim=True), self.eps)),
            ttnn.rsqrt(ttnn.add(ttnn.mean(ttnn.square(key), dim=-1, keepdim=True), self.eps)),
        )
        dot = ttnn.multiply(
            ttnn.multiply(ttnn.sum(ttnn.multiply(ttnn.multiply(h, self.gate_weight), key), dim=-1, keepdim=True), rstd),
            self.dim**-0.5,
        )
        magnitude = ttnn.sqrt(ttnn.maximum(ttnn.abs(dot), 1e-6))
        signed = ttnn.where(ttnn.ge(dot, 0), magnitude, ttnn.neg(magnitude))
        gate = ttnn.sigmoid(signed)
        if token_mask is not None:
            gate = ttnn.multiply(gate, token_mask)
        return ttnn.typecast(ttnn.add(h, ttnn.multiply(gate, value)), x.dtype)
