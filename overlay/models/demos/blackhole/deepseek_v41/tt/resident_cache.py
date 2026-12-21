"""Atomic native-tensor cache for immutable, oracle-resident MoE parameters.

Only complete layer generations are published. Runtime routing and route checks
remain the original DS41MoE methods; no executable Python object is serialized.
"""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import uuid

SCHEMA = 1


def _descriptor(weights, layer, residency, rows):
    if not isinstance(layer, int) or not 0 <= layer < 40 or not isinstance(rows, int) or not 1 <= rows <= 32:
        raise ValueError("Expected a backbone layer and rows in 1..32")
    if len(residency) != 4:
        raise ValueError("Expected four residency owner lists")
    owners = [list(local) for local in residency]
    for die, ids in enumerate(owners):
        if len(set(ids)) != len(ids) or any(type(e) is not int or not 0 <= e < 384 or e // 96 != die for e in ids):
            raise ValueError("Residency ids must be unique and belong to their owner die")
    identity = str(weights.identity)
    if not identity:
        raise ValueError("Checkpoint identity is required")
    # Covers DS41MoE, DS41Router and the imports their implementations depend on.
    source_hash = hashlib.sha256(Path(__file__).with_name("moe.py").read_bytes()).hexdigest()
    root = Path(__file__).resolve().parents[1]
    dependencies = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("weights.py", "reference/loader.py", "reference/fast_kernels.py")
    }
    # Read the native helper selection without importing the reference runtime.
    # Its path is never stored in metadata; identical binary content is equivalent.
    helper = os.environ.get("QWEN38_REFERENCE_DEQUANT_HELPER")
    if helper is None:
        # Match the native decoder's default without importing its runtime.
        cache_root = Path(os.environ.get("CACHE_ROOT") or Path.home() / ".cache" / "ds41")
        helper = str(cache_root / "reference" / "libdequant_cpu.so")
    helper_path = Path(helper) if helper else None
    dependencies["native_fp4_helper"] = (
        hashlib.sha256(helper_path.read_bytes()).hexdigest() if helper_path and helper_path.is_file() else "unavailable"
    )
    return dict(
        schema=SCHEMA,
        checkpoint=identity,
        source=source_hash,
        dependencies=dependencies,
        layer=layer,
        rows=rows,
        residency=owners,
        format="ttnn-native-mesh-1x4",
    )


def _directory(cache_dir, descriptor):
    key = hashlib.sha256(json.dumps(descriptor, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return Path(cache_dir) / f"layer-{descriptor['layer']:03d}" / key


def _names(descriptor):
    slots = max(map(len, descriptor["residency"]), default=0)
    return tuple(
        [f"expert-{slot:03d}-{projection}.tensorbin" for slot in range(slots) for projection in ("w1", "w3", "w2")]
        + [f"shared-{projection}.tensorbin" for projection in ("w1", "w3", "w2")]
        + ["membership.tensorbin"]
    )


def _manifest(directory, descriptor):
    try:
        value = json.loads((directory / "manifest.json").read_text())
        if value.get("descriptor") != descriptor or set(value.get("files", {})) != set(_names(descriptor)):
            return None
        for name in _names(descriptor):
            path = directory / name
            size = value["files"][name]
            if (
                type(size) is not int
                or size <= 8
                or path.is_symlink()
                or not path.is_file()
                or path.stat().st_size != size
            ):
                return None
        return value
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def resident_cache_status(weights, layer, residency, cache_dir, rows=1):
    """Check complete metadata and every expected file without opening a device."""
    descriptor = _descriptor(weights, layer, residency, rows)
    return _manifest(_directory(cache_dir, descriptor), descriptor) is not None


@contextmanager
def _layer_lock(directory):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with (directory.parent / f"{directory.name}.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _publish(backend, directory, descriptor):
    import ttnn

    staging = directory.parent / f".{directory.name}.tmp-{uuid.uuid4().hex}"
    staging.mkdir()
    try:
        tensors = {}
        for slot, (_, matrices) in enumerate(backend.experts):
            for projection, tensor in zip(("w1", "w3", "w2"), matrices):
                tensors[f"expert-{slot:03d}-{projection}.tensorbin"] = tensor
        tensors.update(
            {f"shared-{projection}.tensorbin": tensor for projection, tensor in zip(("w1", "w3", "w2"), backend.shared)}
        )
        tensors["membership.tensorbin"] = backend._resident_membership
        if set(tensors) != set(_names(descriptor)):
            raise RuntimeError("Resident parameter structure changed")
        sizes = {}
        for name, tensor in tensors.items():
            path = staging / name
            ttnn.dump_tensor(str(path), tensor)
            with path.open("rb") as handle:
                os.fsync(handle.fileno())
            sizes[name] = path.stat().st_size
        # Last write marks this generation complete; directory publication is atomic.
        with (staging / "manifest.json").open("w") as handle:
            json.dump(dict(descriptor=descriptor, files=sizes), handle, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        _fsync_dir(staging)
        if directory.exists():
            shutil.rmtree(directory)
        staging.rename(directory)
        _fsync_dir(directory.parent)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _fsync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _hydrate(weights, mesh, descriptor, directory):
    import torch
    import ttnn
    from .moe import DS41MoE, DS41Router

    backend = DS41MoE.__new__(DS41MoE)
    backend.mesh, backend.layer_id, backend.rows = mesh, descriptor["layer"], descriptor["rows"]
    backend.residency = tuple(tuple(ids) for ids in descriptor["residency"])
    prefix = f"layers.{backend.layer_id}.ffn.gate"
    backend.router = DS41Router(
        mesh, weights.tensor(prefix + ".weight"), weights.tensor(prefix + ".bias"), rows=backend.rows
    )
    backend.compute_config = backend.router.compute_config
    backend.native_decoded_projections = 0
    backend.experts = []
    for slot, ids in enumerate(DS41MoE._slot_ids(backend.residency)):
        local_ids = ttnn.from_torch(
            torch.tensor(ids, dtype=torch.float32).reshape(4, 1, 1, 1),
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        )
        matrices = tuple(
            ttnn.load_tensor(str(directory / f"expert-{slot:03d}-{p}.tensorbin"), device=mesh)
            for p in ("w1", "w3", "w2")
        )
        backend.experts.append((local_ids, matrices))
    backend.shared = tuple(
        ttnn.load_tensor(str(directory / f"shared-{p}.tensorbin"), device=mesh) for p in ("w1", "w3", "w2")
    )
    backend._resident_membership = ttnn.load_tensor(str(directory / "membership.tensorbin"), device=mesh)
    return backend


def load_or_build_moe(weights, mesh, layer, residency, cache_dir, rows=1):
    """Load complete native parameter tensors, or build/publish one layer.

    Caller holds the hardware wrapper lock. Invalid or interrupted generations
    are never hydrated. Native deserialization failures rebuild the whole layer.
    """
    from .moe import DS41MoE

    if mesh.get_num_devices() != 4 or tuple(mesh.shape) != (1, 4):
        raise ValueError("Expected a 1x4 four-device mesh")
    descriptor = _descriptor(weights, layer, residency, rows)
    directory = _directory(cache_dir, descriptor)
    with _layer_lock(directory):
        if _manifest(directory, descriptor) is not None:
            try:
                backend = _hydrate(weights, mesh, descriptor, directory)
            except (RuntimeError, ValueError):
                # Native flatbuffer validation rejects corrupt content before use.
                pass
            else:
                backend.cache_hit = True
                return backend
        backend = DS41MoE(mesh, layer, residency, checkpoint=weights.directory, rows=rows)
        _publish(backend, directory, descriptor)
        backend.cache_hit = False
        return backend
