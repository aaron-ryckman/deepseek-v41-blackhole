# SPDX-License-Identifier: Apache-2.0
# Purpose: Pack a single owner's routed experts into bank-major card pages for one layer.
# Usage: python -m models.demos.blackhole.deepseek_v41.tt.expert_store --checkpoint DIR --cache-root DIR
#        --layer N --die N --experts ID [ID ...] [--weight-rounding bf4-dither]
#        QWEN38_REFERENCE_BFP4_HELPER selects the rounding library under CACHE_ROOT.
#        Prints progress and a JSON manifest. Exits 0 on success and nonzero on error.
"""Device-free checkpoint conversion to bank-major, individually writable BFP4 pages.

Artifacts contain raw tile payloads, not tensorbin headers. The manifest records
local shapes and slot ids so a consumer can allocate the matching DRAM shards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import torch

TILE_BYTES = 576
VARIANTS = ("bf4", "bf4-dither", "bf4-diffuse", "bf2", "bf2-w2", "bf2-w13")


def projection_formats(variant):
    if variant not in VARIANTS:
        raise ValueError("unknown expert weight rounding")
    return {
        "w0_w1": 320 if variant in ("bf2", "bf2-w13") else 576,
        "w2": 320 if variant in ("bf2", "bf2-w2") else 576,
    }


def bfp2_roundtrip(weight):
    """SSE-optimal dyadic values in groups of sixteen output channels.

    Threshold ties choose zero and equal SSE chooses the smaller exponent.
    These are prequantized before layout changes, so the standard BFP2 encoder
    preserves their values exactly.
    """
    import ctypes

    if weight.ndim != 2 or weight.device.type != "cpu":
        raise ValueError("BFP2 weights must be a CPU N-by-K matrix")
    source = (Path(__file__).parent.parent / "tools/bfp2_cpu.cpp").resolve()
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    binary = Path(tempfile.gettempdir()) / f"ds41-bfp2-{digest}.so"
    if not binary.exists():
        with tempfile.TemporaryDirectory(prefix=".ds41-bfp2-", dir=binary.parent) as directory:
            temporary = Path(directory) / "transform.so"
            subprocess.run(
                ["c++", "-O3", "-std=c++17", "-fopenmp", "-shared", "-fPIC", str(source), "-o", str(temporary)], check=True
            )
            os.replace(temporary, binary)
    library = ctypes.CDLL(str(binary))
    function = library.bfp2_roundtrip
    function.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int]
    function.restype = ctypes.c_int
    weight = weight.float().contiguous()
    output = torch.empty_like(weight)
    status = function(weight.data_ptr(), output.data_ptr(), *weight.shape, min(torch.get_num_threads(), 2))
    if status == 2:
        raise ValueError("BFP2 weights must be finite")
    if status:
        raise RuntimeError(f"BFP2 helper failed: {status}")
    return output


def rounding_identity(variant):
    """Bind nondefault rounding to its sources and selected native implementation."""
    if variant == "bf4":
        return {}
    if variant not in VARIANTS:
        raise ValueError("unknown expert weight rounding")
    if variant.startswith("bf2"):
        source = Path(__file__).parent.parent / "tools/bfp2_cpu.cpp"
        metadata = {"weight_rounding": variant, "bfp2_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        if variant != "bf2":
            metadata["bfp4_rounding"] = rounding_identity("bf4-dither")
        return metadata
    from ..reference import bfp4

    digest = hashlib.sha256()
    source = Path(bfp4.__file__)
    for path in (source, source.with_name("bfp4_cpu.cpp")):
        digest.update(path.read_bytes())
    configured = os.environ.get("QWEN38_REFERENCE_BFP4_HELPER")
    helper = Path(configured) if configured else (
        Path(os.environ.get("CACHE_ROOT") or Path.home() / ".cache" / "ds41") / "reference" / "libbfp4_cpu.so"
    )
    if configured not in ("0", "off", "none") and helper.is_file():
        digest.update(helper.read_bytes())
    return {"weight_rounding": variant, "rounding_sha256": digest.hexdigest()}


def expert_byte_ranges(shape, slot, *, tile_bytes=TILE_BYTES):
    """Byte offsets in one die's bank-major payload (one contiguous run per bank)."""
    if len(shape) != 6:
        raise ValueError("expected (banks, layers, slots, blocks, rows, cols)")
    if tile_bytes not in (320, 576):
        raise ValueError("unsupported expert tile size")
    banks, layers, slots, blocks, rows, cols = shape
    if layers != 1 or not 0 <= slot < slots or rows % 32 or cols % 32:
        raise ValueError("invalid single-layer slot geometry")
    run = blocks * (rows // 32) * (cols // 32) * tile_bytes
    return tuple(((bank * slots + slot) * run, run) for bank in range(banks))


def prepare_expert(w1, w2, w3, *, ring_size=8, weight_rounding="bf4"):
    """Transpose checkpoint [out,in] matrices into moe_compute's executable layout."""
    from ttnn.experimental.moe_compute_utils import (
        _shard_tiles,
        _w2_shard_tiles,
        prepare_w0_w1_tensor_for_moe_compute,
        prepare_w2_tensor_for_moe_compute,
    )

    if weight_rounding not in VARIANTS:
        raise ValueError("unknown expert weight rounding")
    if weight_rounding != "bf4":
        from ..reference.bfp4 import roundtrip

        formats = projection_formats(weight_rounding)

        def transform(weight, projection):
            if formats[projection] == 320:
                return bfp2_roundtrip(weight)
            rounding = "bf4-dither" if weight_rounding.startswith("bf2") else weight_rounding
            return roundtrip(weight, rounding)

        w1, w2, w3 = (
            transform(weight, projection) for weight, projection in ((w1, "w0_w1"), (w2, "w2"), (w3, "w0_w1"))
        )
    n, k = w1.shape
    if w3.shape != w1.shape or w2.shape != (k, n):
        raise ValueError("inconsistent expert projection shapes")
    shard_map = [_shard_tiles(n // 32, i, ring_size) for i in range(ring_size)]
    groups = ((k // 32 + ring_size - 1) // ring_size + 3) // 4
    down_map = []
    for i in range(ring_size):
        tiles = _w2_shard_tiles(k // 32, i, n // 32, ring_size)
        down_map.append((tiles - (groups - 1) * 4, groups * 4 - tiles))
    return {
        "w0_w1": prepare_w0_w1_tensor_for_moe_compute(
            w1.T.contiguous().bfloat16().reshape(1, 1, k, n),
            w3.T.contiguous().bfloat16().reshape(1, 1, k, n),
            1,
            1,
            k,
            n,
            shard_map,
        ),
        "w2": prepare_w2_tensor_for_moe_compute(
            w2.T.contiguous().bfloat16().reshape(1, 1, n, k),
            1,
            1,
            n,
            k,
            down_map,
            shard_map,
        ),
    }


def host_packer(cache_root):
    """Build the standalone encoder; no Metal context or device discovery."""
    repo = Path(__file__).resolve().parents[5]
    source = repo / "models/demos/blackhole/deepseek_v41/tools/bf4_host_packer.cpp"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    binary = Path(cache_root) / f"packer-{digest[:16]}"
    binary.parent.mkdir(parents=True, exist_ok=True)
    if not binary.exists():
        temporary = binary.with_suffix(f".tmp-{os.getpid()}")
        subprocess.run(["c++", "-O3", "-std=c++17", "-pthread", str(source), "-o", str(temporary)], check=True)
        os.replace(temporary, binary)
    return binary, digest


def pack_tensor(tensor, packer, *, tile_bytes=TILE_BYTES):
    if tile_bytes not in (320, 576):
        raise ValueError("unsupported expert tile size")
    tensor = tensor.contiguous().bfloat16()
    columns = tensor.shape[-1]
    result = subprocess.run(
        [str(packer), "--rows", str(tensor.numel() // columns), "--cols", str(columns)]
        + (["--bits", "2"] if tile_bytes == 320 else []),
        input=tensor.view(torch.uint16).numpy().tobytes(),
        capture_output=True,
        check=True,
        env={**os.environ, "QWEN38_BF4_PACKER_THREADS": "2"},
    )
    expected = tensor.numel() // 1024 * tile_bytes
    if len(result.stdout) != expected:
        raise RuntimeError("packer returned an incorrect byte count")
    return result.stdout


def pack_owner(checkpoint, root, layer, die, expert_ids, *, ring_size=8, weight_rounding="bf4"):
    """Publish an immutable owner payload and manifest, staging one expert at a time."""
    from models.demos.blackhole.deepseek_v41.reference.loader import MappedCheckpoint, dequantize_weight

    if not 0 <= layer < 40 or not 0 <= die < 4 or not expert_ids:
        raise ValueError("invalid layer, owner, or empty residency")
    if len(set(expert_ids)) != len(expert_ids) or any(e // 96 != die or not 0 <= e < 384 for e in expert_ids):
        raise ValueError("expert ids must be unique and belong to the requested owner")
    if weight_rounding not in VARIANTS:
        raise ValueError("unknown expert weight rounding")
    started = time.perf_counter()
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    rounding_metadata = root / "weight-rounding.json"
    if weight_rounding != "bf4":
        temporary_metadata = root / f".rounding-{os.getpid()}.json"
        temporary_metadata.write_text(json.dumps({"weight_rounding": weight_rounding}))
        try:
            os.link(temporary_metadata, rounding_metadata)
        except FileExistsError:
            pass
        finally:
            temporary_metadata.unlink()
    if rounding_metadata.exists() and json.loads(rounding_metadata.read_text())["weight_rounding"] != weight_rounding:
        raise ValueError("page-store root uses different weight rounding")
    packer, packer_digest = host_packer(root)
    mapped = MappedCheckpoint(checkpoint)
    converter = Path(__file__)
    import ttnn.experimental.moe_compute_utils as utils

    identity = {
        "layer": layer,
        "die": die,
        "slots": list(expert_ids),
        "ring_size": ring_size,
        "packer_sha256": packer_digest,
        "layout_sha256": hashlib.sha256(Path(utils.__file__).read_bytes()).hexdigest(),
        "converter_sha256": hashlib.sha256(converter.read_bytes()).hexdigest(),
        "index_sha256": hashlib.sha256((Path(checkpoint) / "model.safetensors.index.json").read_bytes()).hexdigest(),
        "checkpoint_shards": {},
    }
    if weight_rounding != "bf4":
        identity.update(rounding_identity(weight_rounding))
    # Bind each mmap source's metadata; manifests are diagnostics, not a cryptographic checkpoint admission.
    for e in expert_ids:
        for name in ("w1", "w2", "w3"):
            for suffix in ("weight", "scale"):
                _, shard = mapped.names[f"layers.{layer}.ffn.experts.{e}.{name}.{suffix}"]
                stat = (Path(checkpoint) / shard).stat()
                identity["checkpoint_shards"][shard] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    destination = root / f"layer-{layer:02d}" / f"die-{die}-{key}"
    if destination.exists():
        manifest = json.loads((destination / "manifest.json").read_text())
        for name, entry in manifest["payloads"].items():
            if hashlib.sha256((destination / f"{name}.bin").read_bytes()).hexdigest() != entry["sha256"]:
                raise RuntimeError("cached expert payload digest mismatch")
        return manifest
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".packing-", dir=destination.parent) as temporary:
        stage = Path(temporary)
        files, shapes = {}, {}
        try:
            for slot, expert in enumerate(expert_ids):
                weights = []
                for name in ("w1", "w2", "w3"):
                    prefix = f"layers.{layer}.ffn.experts.{expert}.{name}"
                    weight = dequantize_weight(mapped.tensor(prefix + ".weight"), mapped.tensor(prefix + ".scale"))
                    weights.append(weight if weight_rounding.startswith("bf2") else weight.bfloat16())
                for name, tensor in prepare_expert(
                    *weights, ring_size=ring_size, weight_rounding=weight_rounding
                ).items():
                    shape = list(tensor.shape)
                    shape[2] = len(expert_ids)
                    shapes[name] = shape
                    tile_bytes = projection_formats(weight_rounding)[name]
                    payload = pack_tensor(tensor, packer, tile_bytes=tile_bytes)
                    if name not in files:
                        files[name] = (stage / f"{name}.bin").open("w+b")
                        files[name].truncate(len(payload) * len(expert_ids))
                    part = len(payload) // ring_size
                    for bank, (offset, size) in enumerate(expert_byte_ranges(shape, slot, tile_bytes=tile_bytes)):
                        assert size == part
                        files[name].seek(offset)
                        files[name].write(payload[bank * part : (bank + 1) * part])
                print(
                    json.dumps(
                        {
                            "layer": layer,
                            "die": die,
                            "slot": slot,
                            "expert": expert,
                            "elapsed_seconds": time.perf_counter() - started,
                        }
                    ),
                    flush=True,
                )
        finally:
            for stream in files.values():
                stream.flush()
                os.fsync(stream.fileno())
                stream.close()
        payloads = {
            name: {
                "shape": shape,
                **(
                    {"tile_bytes": projection_formats(weight_rounding)[name]}
                    if weight_rounding.startswith("bf2")
                    else {}
                ),
                "bytes": (stage / f"{name}.bin").stat().st_size,
                "sha256": hashlib.sha256((stage / f"{name}.bin").read_bytes()).hexdigest(),
            }
            for name, shape in shapes.items()
        }
        manifest = {
            "format_version": 1,
            "identity": identity,
            "payloads": payloads,
            "elapsed_seconds": time.perf_counter() - started,
        }
        (stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(stage, destination)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--die", type=int, required=True)
    parser.add_argument("--experts", type=int, nargs="+", required=True)
    parser.add_argument("--weight-rounding", choices=VARIANTS, default="bf4")
    args = parser.parse_args()
    torch.set_num_threads(2)
    print(
        json.dumps(
            pack_owner(
                args.checkpoint,
                args.cache_root,
                args.layer,
                args.die,
                args.experts,
                weight_rounding=args.weight_rounding,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
