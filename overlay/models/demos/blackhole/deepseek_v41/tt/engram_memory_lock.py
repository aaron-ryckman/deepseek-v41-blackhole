"""Explicit lease-owned immutable Engram shard locking; no automatic activation."""

import ctypes
import errno
import hashlib
import json
import os
import resource
from pathlib import Path

EXPECTED_ENGRAM_BYTES = 203073077576
EXPECTED_PACKED_ENGRAM_BYTES = 104766153352
_FAILED_LOCK_OWNERS = []


class LockAdmissionRefused(MemoryError):
    """Admission refusal; acquire exposes it only after complete rollback."""

    def __init__(self, reason, plan=None):
        super().__init__(reason)
        self.reason, self.plan = reason, plan


def retain_failed_lock(owner):
    """Keep uncertain mappings reachable until explicit cleanup or process exit."""
    if not any(value is owner for value in _FAILED_LOCK_OWNERS):
        _FAILED_LOCK_OWNERS.append(owner)


def files_from_index(checkpoint):
    checkpoint = Path(checkpoint).resolve(strict=True)
    index = (checkpoint / "model.safetensors.index.json").read_bytes()
    mapping = json.loads(index)["weight_map"]
    names = sorted(
        {v for k, v in mapping.items() if k.endswith(".engram.embed.weight") or k.endswith(".engram.embed.scale")}
    )
    if len(names) != 2 or any(Path(n).name != n for n in names):
        raise ValueError("expected exactly two canonical Engram table shards")
    paths = [checkpoint / name for name in names]
    if any(not p.is_file() or p.is_symlink() for p in paths):
        raise ValueError("Engram shard must be a regular file")
    return paths, hashlib.sha256(index).hexdigest()


def plan_memory(paths, source_bytes, headroom_bytes, available_bytes, soft_limit, page_size):
    if any(type(v) is not int or v <= 0 for v in (source_bytes, headroom_bytes, available_bytes, page_size)):
        raise ValueError("Memory inventory quantities must be positive integers")
    sizes = [p.stat().st_size for p in paths]
    if len(sizes) != 2 or any(n <= 0 for n in sizes) or min(source_bytes, headroom_bytes, available_bytes) <= 0:
        raise ValueError("invalid combined memory inventory")
    rounded = sum((n + page_size - 1) // page_size * page_size for n in sizes)
    required = source_bytes + rounded + headroom_bytes
    return dict(
        engram_bytes=sum(sizes),
        locked_page_bytes=rounded,
        source_bytes=source_bytes,
        headroom_bytes=headroom_bytes,
        required_bytes=required,
        available_bytes=available_bytes,
        memory_admitted=available_bytes >= required,
        memlock_soft_limit=soft_limit,
        memlock_admitted=soft_limit == resource.RLIM_INFINITY or soft_limit >= rounded,
    )


class LinuxCalls:
    def __init__(self):
        self.lib = ctypes.CDLL(None, use_errno=True)
        self.lib.mmap.restype = ctypes.c_void_p
        self.lib.mmap.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_long,
        ]
        for name in ("mlock", "munlock", "munmap"):
            f = getattr(self.lib, name)
            f.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
            f.restype = ctypes.c_int
        self.lib.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
        self.lib.mincore.restype = ctypes.c_int

    def check(self, code):
        if code != 0:
            raise OSError(ctypes.get_errno(), os.strerror(ctypes.get_errno()))

    def mmap(self, fd, size):
        address = self.lib.mmap(None, size, 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
        if address == ctypes.c_void_p(-1).value:
            raise OSError(ctypes.get_errno(), "read-only mmap failed")
        return address

    def mlock(self, address, size):
        self.check(self.lib.mlock(address, size))

    def munlock(self, address, size):
        self.check(self.lib.munlock(address, size))

    def munmap(self, address, size):
        self.check(self.lib.munmap(address, size))

    def resident_pages(self, address, size, page_size):
        pages = (size + page_size - 1) // page_size
        resident = 0
        for offset in range(0, pages, 32768):
            count = min(32768, pages - offset)
            vector = (ctypes.c_ubyte * count)()
            self.check(
                self.lib.mincore(
                    address + offset * page_size, min(count * page_size, size - offset * page_size), vector
                )
            )
            resident += sum(bool(value & 1) for value in vector)
        return resident, pages


class MemoryLocker:
    def __init__(self, calls):
        self.calls = calls
        self.regions = []

    def lock(self, paths):
        for path in paths:
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                before = os.fstat(fd)
                address = self.calls.mmap(fd, before.st_size)
            except BaseException:
                os.close(fd)
                raise
            region = (fd, address, before.st_size, path, before)
            self.regions.append(region)
            try:
                self.calls.mlock(address, before.st_size)
            except OSError as error:
                if error.errno == errno.ENOMEM:
                    raise LockAdmissionRefused("mlock-enomem") from error
                raise
            after = os.fstat(fd)
            current = path.stat()
            fields = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
            if fields(before) != fields(after) or fields(before) != fields(current):
                raise ValueError("Engram source changed during lock")

    def proof(self, page_size):
        rows = []
        fields = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        for fd, address, size, path, stat in self.regions:
            if fields(os.fstat(fd)) != fields(stat) or fields(path.stat()) != fields(stat):
                raise ValueError("Engram source changed during locking")
            resident, pages = self.calls.resident_pages(address, size, page_size)
            if resident != pages:
                raise ValueError("Engram lock not fully resident")
            rows.append(
                dict(
                    file=path.name,
                    bytes=size,
                    pages=pages,
                    resident_pages=resident,
                    device=stat.st_dev,
                    inode=stat.st_ino,
                    mtime_ns=stat.st_mtime_ns,
                    ctime_ns=stat.st_ctime_ns,
                )
            )
        return rows

    def close(self):
        errors, retained = [], []
        for region in reversed(self.regions):
            fd, address, size, path, stat = region
            try:
                self.calls.munlock(address, size)
            except BaseException as error:
                errors.append(repr(error))
            try:
                self.calls.munmap(address, size)
            except BaseException as error:
                errors.append(repr(error))
                retained.append(region)
                continue
            try:
                os.close(fd)
            except BaseException as error:
                errors.append(repr(error))
        self.regions = list(reversed(retained))
        return errors


def vm_locked_bytes():
    return (
        int(
            next(
                line.split()[1]
                for line in Path("/proc/self/status").read_text().splitlines()
                if line.startswith("VmLck:")
            )
        )
        * 1024
    )


class EngramMemoryLock:
    """Factory-owned pages. Caller must drain all row workers before close."""

    def __init__(self, locker, baseline, proof):
        self.locker, self.baseline, self.proof = locker, baseline, proof
        self.closed = False

    @classmethod
    def acquire(cls, checkpoint, *, source_bytes, headroom_bytes, expected_bytes=None):
        if os.environ.get("DS41_HW_LEASE") != "1":
            raise RuntimeError("Engram locking requires an owned hardware lease")
        paths, index_sha = files_from_index(checkpoint)
        if sum(path.stat().st_size for path in paths) != (expected_bytes or EXPECTED_ENGRAM_BYTES):
            raise ValueError("Engram shard byte inventory differs from supported checkpoint")
        page_size = os.sysconf("SC_PAGE_SIZE")
        available = (
            int(
                next(
                    line.split()[1]
                    for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemAvailable:")
                )
            )
            * 1024
        )
        plan = plan_memory(
            paths, source_bytes, headroom_bytes, available, resource.getrlimit(resource.RLIMIT_MEMLOCK)[0], page_size
        )
        if not plan["memory_admitted"] or not plan["memlock_admitted"]:
            raise LockAdmissionRefused("insufficient-memory" if not plan["memory_admitted"] else "memlock-limit", plan)
        baseline = vm_locked_bytes()
        locker = MemoryLocker(LinuxCalls())
        try:
            locker.lock(paths)
            rows = locker.proof(page_size)
            locked = vm_locked_bytes() - baseline
            if locked != plan["locked_page_bytes"]:
                raise RuntimeError("Engram VmLck differs from whole-shard page inventory")
            return cls(
                locker,
                baseline,
                dict(status="LOCKED", index_sha256=index_sha, vm_locked_bytes=locked, rows=rows, plan=plan),
            )
        except BaseException as error:
            errors = locker.close()
            if errors or vm_locked_bytes() != baseline:
                retain_failed_lock(locker)
                raise RuntimeError("Failed Engram acquisition did not fully release pages")
            if isinstance(error, LockAdmissionRefused):
                error.plan = plan
            raise

    def close(self):
        if self.closed:
            return
        errors = self.locker.close()
        remaining = vm_locked_bytes() - self.baseline
        if errors or remaining:
            self.proof.update(status="CLEANUP_FAILED", remaining_locked_bytes=remaining, errors=errors)
            retain_failed_lock(self)
            raise RuntimeError("Engram page unlock did not fully complete")
        self.closed = True
        self.proof.update(status="CLOSED", remaining_locked_bytes=0)


class EngramRamTables:
    """Packed tables read into locked anonymous memory, addressed like a checkpoint.

    Anonymous memory avoids depending on the file page cache under memory pressure.
    Drain row workers before close. The mapping stays until process exit so a
    late reader cannot fault.
    """

    def __init__(self, tensors, address, size, baseline, proof):
        self.tensors, self.address, self.size, self.baseline, self.proof = tensors, address, size, baseline, proof
        self.closed = False

    def tensor(self, name):
        return self.tensors[name]

    @classmethod
    def acquire(cls, checkpoint, *, source_bytes, headroom_bytes, expected_bytes):
        if os.environ.get("DS41_HW_LEASE") != "1":
            raise RuntimeError("Engram locking requires an owned hardware lease")
        import torch

        paths, index_sha = files_from_index(checkpoint)
        if sum(path.stat().st_size for path in paths) != expected_bytes:
            raise ValueError("Engram shard byte inventory differs from supported checkpoint")
        page_size = os.sysconf("SC_PAGE_SIZE")
        meminfo = Path("/proc/meminfo").read_text().splitlines()
        available = int(next(line.split()[1] for line in meminfo if line.startswith("MemAvailable:"))) * 1024
        plan = plan_memory(
            paths, source_bytes, headroom_bytes, available, resource.getrlimit(resource.RLIMIT_MEMLOCK)[0], page_size
        )
        if not plan["memory_admitted"] or not plan["memlock_admitted"]:
            raise LockAdmissionRefused("insufficient-memory" if not plan["memory_admitted"] else "memlock-limit", plan)
        layout = []
        for path in paths:
            with path.open("rb") as handle:
                header_bytes = int.from_bytes(handle.read(8), "little")
                header = json.loads(handle.read(header_bytes))
            for name, entry in header.items():
                if name.endswith((".engram.embed.weight", ".engram.embed.scale")):
                    start, end = entry["data_offsets"]
                    layout.append((path, name, entry, 8 + header_bytes + start, end - start))
        size = sum(item[4] for item in layout)
        size = (size + 2 * 1024**2 - 1) // (2 * 1024**2) * (2 * 1024**2)
        calls = LinuxCalls()
        baseline = vm_locked_bytes()
        calls.lib.mmap.restype = ctypes.c_void_p
        address = calls.lib.mmap(None, size, 3, 0x22, -1, 0)  # PROT_READ|WRITE, MAP_PRIVATE|ANONYMOUS
        if address in (None, ctypes.c_void_p(-1).value):
            raise OSError(ctypes.get_errno(), "anonymous mmap failed")
        calls.lib.madvise(ctypes.c_void_p(address), ctypes.c_size_t(size), 14)  # MADV_HUGEPAGE
        calls.mlock(address, size)
        tensors, cursor = {}, 0
        kinds = dict(U8=torch.uint8, F8_E8M0=torch.float8_e8m0fnu)
        for path, name, entry, offset, length in layout:
            view = memoryview((ctypes.c_ubyte * length).from_address(address + cursor)).cast("B")
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                done = 0
                while done < length:
                    chunk = min(64 * 1024**2, length - done)
                    count = os.preadv(fd, [view[done : done + chunk]], offset + done)
                    if count <= 0:
                        raise IOError(f"short read of {path.name}")
                    os.posix_fadvise(fd, offset + done, count, os.POSIX_FADV_DONTNEED)
                    done += count
            finally:
                os.close(fd)
            flat = torch.frombuffer(view, dtype=torch.uint8)
            tensors[name] = flat.view(kinds[entry["dtype"]]).reshape(entry["shape"])
            cursor += length
        locked = vm_locked_bytes() - baseline
        resident, pages = calls.resident_pages(address, size, page_size)
        if locked != size or resident != pages:
            raise RuntimeError("Engram tables are not fully locked in memory")
        proof = dict(status="LOCKED", index_sha256=index_sha, vm_locked_bytes=locked, rows=[dict(pages=pages, resident_pages=resident)], plan=plan)
        return cls(tensors, address, size, baseline, proof)

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.proof.update(status="CLOSED", remaining_locked_bytes=vm_locked_bytes() - self.baseline)


def close_engram_memory_lock(drive):
    """Drain row readers before releasing locked pages; retain owner on failure."""
    owner = getattr(drive, "engram_memory_lock", None)
    if owner is None:
        return
    drain = getattr(drive, "close_engram_prefetch", None)
    if drain is not None:
        drain()
    owner.close()
    from copy import deepcopy

    drive.engram_lock_final_proof = deepcopy(getattr(owner, "proof", None))
    drive.engram_memory_lock = None
