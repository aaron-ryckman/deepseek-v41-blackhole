"""Explicit static resident-expert extensions, prepared before model execution.

Base reference residency and its caches remain intact. Extra IDs come only from
an explicit checkpoint-bound artifact; runtime misses never expand residency.
"""

import json
from pathlib import Path


def load_static_oracle_extras(path, base_residency, checkpoint_identity):
    data = json.loads(Path(path).read_text())
    if type(data.get("schema")) is not int or data["schema"] != 1:
        raise ValueError("Unsupported static oracle extras schema")
    if data.get("checkpoint_identity") != checkpoint_identity:
        raise ValueError("Static oracle extras checkpoint mismatch")
    layers = data.get("layers")
    if not isinstance(layers, dict) or set(layers) != {str(layer) for layer in range(len(base_residency))}:
        raise ValueError("Static oracle extras must name every layer exactly once")
    result = []
    for layer, base in enumerate(base_residency):
        ids = layers[str(layer)]
        if (
            not isinstance(ids, list)
            or any(type(eid) is not int or not 0 <= eid < 384 for eid in ids)
            or len(set(ids)) != len(ids)
        ):
            raise ValueError(f"Invalid static oracle extras: layer={layer}")
        if set(ids).intersection(eid for owner in base for eid in owner):
            raise ValueError(f"Static oracle extras overlap base residency: layer={layer}")
        result.append(tuple(tuple(eid for eid in sorted(ids) if eid // 96 == die) for die in range(4)))
    return result


def attach_static_extension(backend, weights, mesh, extra_residency, cache_dir, *, rows=1):
    """Append only extra expert slots; retain the base router and shared expert."""
    import torch
    import ttnn
    from .resident_cache import load_or_build_moe

    base_ids = {eid for owner in backend.residency for eid in owner}
    extra_ids = {eid for owner in extra_residency for eid in owner}
    if base_ids.intersection(extra_ids):
        raise ValueError("Static expert extension duplicates base experts")
    if not extra_ids:
        return backend
    extension = load_or_build_moe(
        weights, mesh, backend.layer_id, extra_residency, Path(cache_dir) / "extensions", rows=rows
    )
    union = tuple(tuple(sorted(set(base) | set(extra))) for base, extra in zip(backend.residency, extra_residency))
    membership = torch.zeros(1, 1, rows, 512)
    membership[..., sorted(base_ids | extra_ids)] = 1.0
    membership_tensor = ttnn.from_torch(
        membership,
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh),
    )
    # Share the added matrix/local-ID tensors only. The extension's duplicate
    # router, shared expert and membership are released with the temporary object.
    backend.experts.extend(extension.experts)
    backend.residency = union
    backend._resident_membership = membership_tensor
    backend.extension_cache_hit = extension.cache_hit
    backend.static_extra_expert_count = len(extra_ids)
    return backend
