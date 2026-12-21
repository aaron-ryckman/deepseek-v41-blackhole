"""Atomic token-boundary continuation state, separate from model weights."""

import hashlib
import json
import os
from pathlib import Path
import uuid


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def _clone(value):
    if hasattr(value, "detach"):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _clone(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_clone(item) for item in value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError("Unsupported sequence checkpoint value")


def capture_drive(drive):
    """Read every replicated raw cache shard, rejecting unequal replicas."""
    import torch
    import ttnn

    ttnn.synchronize_device(drive.mesh)
    rings = []
    for block in drive.model.blocks:
        shards = [ttnn.to_torch(shard).cpu() for shard in ttnn.get_device_tensors(block.attention.cache)]
        if not shards or any(not torch.equal(shards[0], shard) for shard in shards[1:]):
            raise ValueError("Raw attention cache replicas differ; checkpoint refused")
        rings.append(shards[0].clone())
    from .serving_bias import capture_paging

    state = drive.compressed_state
    compressed = dict(
        compressors={
            layer: dict(kv_state=owner.kv_state, score_state=owner.score_state, next_position=owner.next_position)
            for layer, owner in state.compressors.items()
        },
        # Reset retains storage; checkpoints describe logical rows, not allocation history.
        kv={layer: cache.view() if cache.length else None for layer, cache in state.kv.items()},
        keys={
            layer: owner.key_store.view() if owner.key_store.length else None for layer, owner in state.indexers.items()
        },
        **{
            name: getattr(state, name)
            for name in (
                "next_positions",
                "source_positions",
                "index_positions",
                "selections",
                "candidates",
                "candidate_position",
                "last_ids",
            )
        },
    )
    return _clone(
        dict(
            **(
                {"paging": capture_paging(drive)}
                if (getattr(drive, "residency_bias", 0) or getattr(drive, "preserve_paging_state", False))
                else {}
            ),
            next_position=drive.next_position,
            hash_cache=drive.hash_state.cache[:, : drive.next_position] if drive.hash_state is not None else None,
            rings=rings,
            compressed=compressed,
            replica_count=len(shards),
        )
    )


def restore_drive(drive, saved):
    """Restore only a complete step; next prepare regenerates transient buffers."""
    import torch
    import ttnn
    from transformers import AutoTokenizer
    from ..reference.loader import upstream_model
    from .engram import cached_hash_state
    from .indexer import HostCompressor

    if len(saved["rings"]) != len(drive.model.blocks):
        raise ValueError("Checkpoint backbone layer count differs")
    position = saved["next_position"]
    if not 0 <= position <= getattr(drive, "context_capacity", 8192):
        raise ValueError("Checkpoint sequence exceeds context capacity")
    drive._restoring_paging = True
    try:
        drive.reset_sequence()
    finally:
        drive._restoring_paging = False
    for block, ring in zip(drive.model.blocks, saved["rings"]):
        if tuple(ring.shape) != tuple(block.attention.cache.shape) or ring.dtype != torch.bfloat16:
            raise ValueError("Checkpoint raw attention shape or dtype differs")
        block.attention.copy_host(ring, block.attention.cache)
    state, compressed = drive.compressed_state, saved["compressed"]
    state._ensure_frequencies(max(position, 1))
    for layer, values in compressed["compressors"].items():
        owner = HostCompressor.from_weights(
            drive.weights, layer, state.args.compress_ratios[layer], state.args.norm_eps
        )
        for name, value in values.items():
            setattr(owner, name, _clone(value))
        state.compressors[layer] = owner
    for layer, rows in compressed["kv"].items():
        if rows is not None:
            state.kv[layer].append(rows)
    for layer, rows in compressed["keys"].items():
        owner = state._indexer(layer)
        if rows is not None:
            owner.keys = owner.key_store.append(rows)
    for name in (
        "next_positions",
        "source_positions",
        "index_positions",
        "selections",
        "candidates",
        "candidate_position",
        "last_ids",
    ):
        setattr(state, name, _clone(compressed[name]))
    if saved["hash_cache"] is not None:
        upstream = upstream_model()
        tokenizer = AutoTokenizer.from_pretrained(str(drive.weights.directory), local_files_only=True)
        args = upstream.ModelArgs(
            **dict(drive.values, max_batch_size=1, max_seq_len=getattr(drive, "context_capacity", 8192))
        )
        drive.hash_state = cached_hash_state(args, tokenizer, drive.weights.cache_dir / "engram-hash")
        if tuple(saved["hash_cache"].shape) != (1, position):
            raise ValueError("Checkpoint hash history differs from its position")
        drive.hash_state.cache[:, :position].copy_(saved["hash_cache"])
    elif position:
        raise ValueError("Checkpoint omitted nonempty hash history")
    from .serving_bias import restore_paging

    restore_paging(drive, saved.get("paging"))
    drive.next_position = position
    ttnn.synchronize_device(drive.mesh)


def write_checkpoint(directory, contract, generation, model):
    """Publish metadata last; a crash cannot replace the prior durable snapshot."""
    import torch

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    payload = directory / (uuid.uuid4().hex + ".pt")
    with payload.open("xb") as handle:
        torch.save(dict(generation=_clone(generation), model=_clone(model)), handle)
        handle.flush()
        os.fsync(handle.fileno())
    metadata = dict(
        version=1, contract=contract, payload=payload.name, sha256=digest(payload), next_position=model["next_position"]
    )
    temporary = directory / (uuid.uuid4().hex + ".json.tmp")
    with temporary.open("x") as handle:
        json.dump(metadata, handle, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, directory / "latest.json")
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return metadata


def read_checkpoint(directory, contract):
    import torch

    directory = Path(directory)
    metadata = json.loads((directory / "latest.json").read_text())
    if metadata.get("version") != 1 or metadata.get("contract") != contract:
        raise ValueError("Sequence checkpoint provenance differs")
    name = metadata.get("payload", "")
    if Path(name).name != name or not name.endswith(".pt"):
        raise ValueError("Unsafe sequence checkpoint payload name")
    payload = directory / name
    if digest(payload) != metadata["sha256"]:
        raise ValueError("Sequence checkpoint payload digest differs")
    state = torch.load(payload, map_location="cpu", weights_only=True)
    if state["model"]["next_position"] != metadata["next_position"]:
        raise ValueError("Sequence checkpoint position differs")
    return state, metadata
