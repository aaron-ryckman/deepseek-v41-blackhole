"""Memory-mapped checkpoint views and dense TTNN cache conversion."""

from pathlib import Path
import hashlib
import json
import torch
from safetensors import safe_open


def runtime_name(name):
    name = name.removeprefix("model.").replace("self_attn", "attn")
    if not name.startswith("vision."):
        name = name.replace("mlp", "ffn")
    return name.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")


def decode_weight(weight, scale=None):
    if scale is None:
        return weight.float()
    if weight.dtype in (torch.int8, torch.uint8, torch.float4_e2m1fn_x2):
        raw = weight.view(torch.uint8)
        table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
        decoded = torch.stack((table[(raw & 15).long()], table[(raw >> 4).long()]), -1).flatten(-2)
        if scale.shape != (decoded.shape[0], decoded.shape[1] // 32):
            raise ValueError("FP4 scales must have one value per row and 32 columns")
        return decoded * scale.float().repeat_interleave(32, -1)
    if weight.ndim != 2 or scale.ndim != 2 or any(a % b for a, b in zip(weight.shape, scale.shape)):
        raise ValueError("FP8 weight and scale block geometry do not match")
    return weight.float() * scale.float().repeat_interleave(weight.shape[0] // scale.shape[0], 0).repeat_interleave(
        weight.shape[1] // scale.shape[1], 1
    )


def tp_slice(name, tensor, rank, tp=4):
    if not 0 <= rank < tp:
        raise ValueError("Invalid tensor-parallel rank")
    key = name.split(".")[-1] if name.endswith("attn_sink") else name.split(".")[-2]
    axis = {"embed": 0, "head": 0, "wq_b": 0, "wo_a": 0, "wo_b": 1, "attn_sink": 0, "weights_proj": 0}.get(key)
    if axis is None:
        return tensor
    if tensor.shape[axis] % tp:
        raise ValueError(f"{name} is not divisible by tensor parallel width")
    width = tensor.shape[axis] // tp
    return tensor.narrow(axis, rank * width, width)


class Weights:
    def __init__(self, checkpoint, cache_dir=None):
        self.directory = Path(checkpoint)
        index_path = self.directory / "model.safetensors.index.json"
        index_bytes = index_path.read_bytes()
        index = json.loads(index_bytes)["weight_map"]
        self.names = {runtime_name(k): (k, v) for k, v in index.items()}
        self.handles = {}
        # Namespace caches by index and shard metadata to avoid silently using another checkpoint.
        identity = hashlib.sha256(index_bytes)
        for shard in sorted(set(index.values())):
            stat = (self.directory / shard).stat()
            identity.update(f"{shard}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        self.identity = identity.hexdigest()[:20]
        self.cache_dir = Path(cache_dir) if cache_dir else None

    def tensor(self, name):
        source, shard = self.names[name]
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(self.directory / shard), framework="pt", device="cpu")
        return self.handles[shard].get_tensor(source)

    def dense(self, name, rank=None):
        value = self.tensor(name)
        scale_name = name.removesuffix("weight") + "scale"
        value = decode_weight(value, self.tensor(scale_name) if scale_name in self.names else None)
        if name.endswith("wo_a.weight"):
            value = value.bfloat16().float()
        return tp_slice(name, value, rank) if rank is not None else value

    def device(self, name, mesh, *, transpose=False, dtype=None):
        import ttnn

        source = self.tensor(name)
        dtype = dtype or (
            ttnn.bfloat16 if source.dtype == torch.bfloat16 or name.endswith("wo_a.weight") else ttnn.bfloat8_b
        )
        value = self.dense(name)
        if transpose:
            value = value.T.contiguous()
        while value.ndim < 4:
            value = value.unsqueeze(0)
        key = name.split(".")[-1] if name.endswith("attn_sink") else name.split(".")[-2]
        axis = {"wq_b": 0, "wo_a": 0, "wo_b": 1, "head": 0, "embed": 0, "weights_proj": 0}.get(key)
        if axis is not None:
            if transpose:
                axis = 1 - axis
            axis += 2
            mapper = ttnn.ShardTensorToMesh(mesh, dim=axis)
        else:
            mapper = ttnn.ReplicateTensorToMesh(mesh)
        cache = None
        if self.cache_dir:
            directory = self.cache_dir / self.identity
            directory.mkdir(parents=True, exist_ok=True)
            cache = str(directory / f"{name}.transpose{int(transpose)}.{dtype}.bin")
        return ttnn.as_tensor(
            value,
            dtype=dtype,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=mapper,
            cache_file_name=cache,
        )


def pcc(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"PCC shape mismatch: {actual.shape} != {expected.shape}")
    a, b = actual.double().flatten(), expected.double().flatten()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all() or a.numel() == 0:
        return 0.0
    if torch.equal(a, b):
        return 1.0
    a, b = a - a.mean(), b - b.mean()
    denominator = a.norm() * b.norm()
    return (a @ b / denominator).item() if denominator else 0.0


def load_dump(directory, phase, layer):
    return torch.load(Path(directory) / phase / f"layer-{layer:03d}.pt", map_location="cpu", weights_only=True)
