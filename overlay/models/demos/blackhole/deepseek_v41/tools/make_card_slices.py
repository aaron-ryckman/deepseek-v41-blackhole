# SPDX-License-Identifier: Apache-2.0
# Purpose: Pack selected expert channels by layer and owner.
# Usage:   Use scripts/prepare-weights.sh for a complete serving store. The standalone
#          command below prints layer progress and exits nonzero on failure.
"""Write every expert's slice as card tiles, per layer and owner. Runs on the CPU; no cards.

make_card_slices.py --root DIR --channels DIR --checkpoint DIR [--layers 0 1 ...] [--rank 256] [--workers 8]
A layer already complete is skipped, so a stopped run resumes.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def pack_layer(args):
    root, channels, checkpoint, rank, layer, limit, rounding = args
    import numpy as np
    import torch

    from models.demos.blackhole.deepseek_v41.tt.card_slices import BANKS, FILES, OWNERS, PER_OWNER, pack_slice
    from models.demos.blackhole.deepseek_v41.tt.expert_store import host_packer
    from models.demos.blackhole.deepseek_v41.tt.stand_in import StandIns

    torch.set_num_threads(1)
    os.environ["QWEN38_BF4_PACKER_THREADS"] = "1"
    started = time.perf_counter()
    directory = Path(root) / f"layer-{layer:02d}"
    done = directory / "done.json"
    if done.exists():
        return layer, json.loads(done.read_text())["shapes"], 0.0
    directory.mkdir(parents=True, exist_ok=True)
    packer, _ = host_packer(Path(root) / "packer")
    stand_ins = StandIns("slice", channels, checkpoint, rank=rank, cached=1)
    shapes, files = {}, {}
    for owner in range(OWNERS):
        for slot in range(limit):
            for name, (payload, shape) in pack_slice(stand_ins, layer, owner * PER_OWNER + slot, packer, rounding=rounding).items():
                full = list(shape)
                full[2] = PER_OWNER
                shapes[name] = full
                part = len(payload) // BANKS
                if (owner, name) not in files:
                    files[owner, name] = np.memmap(directory / f"die-{owner}-{name}.bin", mode="w+", dtype=np.uint8, shape=(len(payload) * PER_OWNER,))
                out = files[owner, name]
                raw = np.frombuffer(payload, dtype=np.uint8)
                for bank in range(BANKS):
                    start = (bank * PER_OWNER + slot) * part
                    out[start : start + part] = raw[bank * part : (bank + 1) * part]
    for out in files.values():
        out.flush()
    done.write_text(json.dumps(dict(shapes=shapes, seconds=time.perf_counter() - started)))
    return layer, shapes, time.perf_counter() - started


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True)
    parser.add_argument("--channels", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(40)))
    parser.add_argument("--rank", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--rounding", default="bf4-dither")
    parser.add_argument("--limit", type=int, default=96, help="experts per owner, for a quick trial")
    args = parser.parse_args()
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    jobs = [(str(root), args.channels, args.checkpoint, args.rank, layer, args.limit, args.rounding) for layer in args.layers]
    shapes = None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for layer, shapes, seconds in pool.map(pack_layer, jobs):
            print(json.dumps(dict(layer=layer, seconds=round(seconds, 1))), flush=True)
    from models.demos.blackhole.deepseek_v41.tt.expert_store import projection_formats

    manifest = dict(rank=args.rank, shapes=shapes, rounding=args.rounding, tile_bytes=projection_formats(args.rounding))
    (root / "manifest.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
