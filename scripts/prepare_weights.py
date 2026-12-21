# SPDX-License-Identifier: Apache-2.0
# Purpose: Build and validate the checkpoint-specific files consumed by the four-card server.
# Usage:   scripts/prepare-weights.sh [--download] [--recalibrate] supplies paths and the environment.
#          Prints conversion progress and verified file sizes. Exits nonzero on incomplete inputs.
"""CPU preparation for DeepSeek-V4.1-Flash-1017."""

import argparse
import fcntl
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
REFERENCE = Path("models/demos/blackhole/deepseek_v41/reference")
DATA = Path(__file__).resolve().parents[1] / "data"
CHANNELS_SHA256 = "1fba0d201fd27d7a56515379000af3cd033dfadc5aff9481c8e7aedefed158b6"
# SHA-256 of the raw 32-byte payload digests in layer, owner, gate/up then down order.
PAGE_DIGESTS_SHA256 = "69f3a384c10717e7de4b5d355e85bfdf0a02366b0b7158ed48a8ebed5763f577"
CAPACITIES = [13] * 36 + [96] * 4
COMPLETE = ".ds41-complete.json"

# Bank, layer, slot, block, padded rows, columns. TTNN's eight-bank packing
# uses 28-tile blocks and separate padding for gate/up and down projections.
FULL_SHAPES = {"w0_w1": [8, 1, 96, 104, 224, 128], "w2": [8, 1, 96, 5, 2464, 128]}
DRAFT_SHAPES = {name: [8, 1, 1, *shape[3:]] for name, shape in FULL_SHAPES.items()}
SLICE_SHAPES = {"w0_w1": [8, 1, 96, 12, 224, 128], "w2": [8, 1, 96, 5, 448, 128]}
SLICE_TILES = {"w0_w1": 576, "w2": 320}

# Alternative calibration text. The seed for each profile excludes its own prompt.
# All prompts contribute to scoring the hidden channels retained in each slice.
PROMPTS = {
    "code": (
        "Write a streaming Python iterator that groups adjacent equal values without reading ahead "
        "more than one item. Show examples with an empty input, a generator and repeated tuples. "
        "Discuss how the consumer can stop early without retaining the full input."
    ),
    "story": (
        "The lighthouse keeper noticed that the foghorn echoed twice, even on windless mornings. "
        "At low tide the sound came from the sand below the cliffs. A small wooden door had appeared "
        "in the rock. Continue the story in a quiet voice, recording what changed at each tide."
    ),
    "arithmetic": (
        "A bakery has 84 rye rolls, 126 oat rolls and 210 seeded rolls. Pack as many identical baskets "
        "as possible with no leftovers. Then change the quantities to 54, 108 and 135. Show two "
        "different ways to compute the answer and explain the role of the greatest common divisor."
    ),
    "translation": (
        "Translate these weather reports into English, preserving changes in tense and units. "
        "Le vent vient du nord, la mer est calme, mais un orage est prévu demain matin. "
        "山里的积雪正在慢慢融化，河水涨了三厘米。 El domingo lloverá en la costa y nevará en el interior."
    ),
    "sorting": (
        "Consider the sequence [31, 4, 15, 92, 6, 53, 58, 97, 93, 23, 84, 62, 6, 43, 38, 32]. "
        "Trace the passes of a stable merge sort. Indicate how you distinguish equal values, "
        "and count the comparisons on each pass. Draw the final merge as a table."
    ),
    "database": (
        "A table observations(site, sensor, minute, value) contains duplicate readings. Explain how "
        "SELECT site, count(DISTINCT sensor) FROM observations WHERE value IS NOT NULL GROUP BY site "
        "treats them. Produce a query for the most recent valid value at each site and sensor."
    ),
    "music": (
        "Explain to a beginning pianist how to count three beats against two. Start with six equal "
        "subdivisions, mark each hand's accents, and describe what the combined rhythm feels like. "
        "Write a short practice exercise using C, D, E, F, G, A and B."
    ),
    "science": (
        "Two jars contain equal volumes of water, one at room temperature and one just above freezing. "
        "A spoonful of salt is added to each and stirred at the same rate. Explain how to distinguish "
        "the rate of dissolution from equilibrium solubility and identify three experimental controls."
    ),
    "editing": (
        "Rewrite the following for a museum visitor in fewer than thirty words. Preserve the timeline "
        "and use active verbs. The initial excavation of the eastern courtyard was undertaken in spring. "
        "After a period of unusually heavy rain, fragments of a second mosaic were uncovered by the team."
    ),
    "planning": (
        "Plan a two-day walk linking a lake, a forest, a pass and a meadow. The lake to forest trail is "
        "7 km with 250 m of ascent. The pass is 5 km farther and 600 m higher. The descent to the meadow "
        "takes two hours. Leave time for lunch and a possible delay at the creek."
    ),
    "schema": (
        'Convert these records into JSON and describe a schema that allows a missing color. '
        'Item A / length 2.4 / blue / quantity 11. Item B / length 0.75 / quantity 3. '
        'Item C / length 10 / green / quantity 9. Use numeric fields and preserve the order.'
    ),
    "geometry": (
        "A rectangular garden has corners (0,0), (12,0), (12,8), (0,8). A path of uniform width "
        "runs just inside the perimeter and covers half of the area. Derive a quadratic for the width, "
        "check both roots, and explain the geometric reason that only one can fit."
    ),
}


def publish(path, data):
    """Publish one complete artifact and report whether this process created it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        staged.write_bytes(data)
        try:
            os.link(staged, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"Conflicting file {path}. Use fresh output directories.") from None
            return False
        return True


def save_array(path, array):
    data = io.BytesIO()
    np.save(data, array, allow_pickle=False)
    publish(path, data.getvalue())


def bind_inputs(root, identity, *, complete, check_only=False):
    """Bind resumable outputs to their inputs. Imported complete artifacts undergo format checks."""
    root.mkdir(parents=True, exist_ok=True)
    receipt = root / ".ds41-inputs.json"
    data = json.dumps(identity, sort_keys=True).encode()
    if receipt.exists():
        if receipt.read_bytes() != data:
            raise ValueError(f"Conflicting file {receipt}. Use fresh output directories.")
        return
    if any(root.iterdir()):
        if complete:
            print(f"Checking existing artifacts in {root}. Confirm they belong to this checkpoint.")
            return
        raise ValueError(f"Unknown partial output in {root}. Use a fresh directory.")
    if not check_only:
        publish(receipt, data)


def checkpoint_identity(checkpoint, download):
    if download:
        from huggingface_hub import snapshot_download

        checkpoint.mkdir(parents=True, exist_ok=True)
        flag = checkpoint / ".ds41-download"
        if not flag.exists() and any(checkpoint.iterdir()):
            raise ValueError("CHECKPOINT already contains files. Omit --download or use an empty directory.")
        publish(flag, f"{MODEL}@{REVISION}".encode())
        print(f"Fetching {MODEL} at {REVISION}")
        snapshot_download(repo_id=MODEL, revision=REVISION, local_dir=checkpoint, token=False, max_workers=2)

    index = checkpoint / "model.safetensors.index.json"
    for path in (index, checkpoint / "config.json", checkpoint / "inference/config.json", checkpoint / "encoding/encoding.py"):
        if not path.is_file():
            raise ValueError(f"Missing {path}. Set CHECKPOINT or use --download.")
    config = (checkpoint / "inference/config.json").read_bytes()
    shape = json.loads(config)
    expected = dict(
        dim=5120, moe_inter_dim=2304, n_layers=40, n_routed_experts=384, n_activated_experts=6,
        n_mtp_layers=3, dspark_n_routed_experts=128, dspark_n_activated_experts=3,
        dspark_block_size=5, dspark_target_layer_ids=[37, 38, 39],
    )
    if any(shape.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Expected the {MODEL} inference configuration")
    raw = index.read_bytes()
    digest = hashlib.sha256(raw + config)
    shards = sorted(set(json.loads(raw)["weight_map"].values()))
    if not shards:
        raise ValueError("Empty checkpoint index")
    for shard in shards:
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("Expected a flat safetensors checkpoint")
        path = checkpoint / shard
        if not path.is_file():
            raise ValueError(f"Missing checkpoint shard {shard}")
        info = path.stat()
        digest.update(json.dumps([shard, info.st_size, info.st_mtime_ns]).encode())
    return digest.hexdigest()


def build_helper(source, destination):
    if destination.exists():
        return
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        output = Path(tmp) / destination.name
        subprocess.run(
            ["g++", "-O3", "-std=c++17", "-fPIC", "-shared", "-fopenmp", str(REFERENCE / source), "-o", str(output)],
            check=True,
        )
        os.link(output, destination)


def seed_inventory(traces):
    """Rank observed expert IDs by frequency, breaking ties by lower ID, then reverse for insertion."""
    if len(traces) != 12 or "code" not in traces:
        raise ValueError("Need twelve calibration prompts including code")
    counts = {}
    for name, trace in traces.items():
        if (
            trace.ndim != 3 or trace.shape[1:] != (40, 6) or not trace.size
            or not np.issubdtype(trace.dtype, np.integer) or trace.min() < 0 or trace.max() >= 384
        ):
            raise ValueError(f"Invalid expert picks for {name}")
        layers = trace.astype(np.int64, copy=False).transpose(1, 0, 2)
        counts[name] = np.stack([np.bincount(layer.ravel(), minlength=384) for layer in layers])
    total = sum(counts.values())
    seeds = {}
    for held_out, own in counts.items():
        frequencies = (total - own).reshape(40, 4, 96)
        coverage = np.count_nonzero(frequencies, axis=-1)
        if np.any(coverage < 32):
            # The reader requires twelve names but only consumes the requested profile.
            if held_out != "code":
                seeds[held_out] = None
                continue
            layer, owner = np.argwhere(coverage < 32)[0]
            raise ValueError(
                f"Insufficient distinct routes in layer {layer}, owner {owner} "
                f"({coverage[layer, owner]} of 32). Supply longer and more varied prompts in "
                "$CACHE_ROOT/calibration.json, especially outside the held-out code prompt. "
                "For previously bound outputs, use a fresh CACHE_ROOT, SLICES and RESIDENCY_ROOT. "
                "Keep DEV_HOME, CHECKPOINT, PAGE_STORE and DRAFTS set to their previous paths."
            )
        ranked = np.argsort(-frequencies, axis=-1, kind="stable")[:, :, :32]
        seeds[held_out] = (ranked[:, :, ::-1] + 96 * np.arange(4)[:, None]).tolist()
    return seeds


def capture(checkpoint, prompts, cache):
    """Record the CPU reference gate's actual inputs and top-six picks on each prompt."""
    import torch
    from models.demos.blackhole.deepseek_v41.reference.deepseek.encoding import encode_messages
    from models.demos.blackhole.deepseek_v41.reference.loader import load_reference

    helper = cache / "libdequant_cpu.so"
    build_helper("dequant_cpu.cpp", helper)
    os.environ["QWEN38_REFERENCE_DEQUANT_HELPER"] = str(helper)
    previous_dtype = torch.get_default_dtype()
    model, tokenizer, _ = load_reference(checkpoint, max_seq_len=2048)
    # load_reference puts the reference kernels on the import path used by the upstream model.
    import fast_kernels
    import kernel

    fast_kernels.register_model(model)
    kernel.set_mode("fast")
    inputs = [[] for _ in model.layers]
    routes = {}

    def record(layer):
        def hook(module, args, out):
            inputs[layer].append(args[0].detach().clone())
            routes[layer] = out[1].detach().clone()
        return hook

    handles = [layer.ffn.gate.register_forward_hook(record(i)) for i, layer in enumerate(model.layers)]
    traces = {}
    try:
        for name, prompt in prompts.items():
            print(f"Calibrating {name}")
            encoded = encode_messages([{"role": "user", "content": prompt}], thinking_mode="chat")
            tokens = tokenizer.encode(encoded)
            if not 1 <= len(tokens) <= model.max_seq_len:
                raise ValueError(f"Calibration prompt {name} must encode to 1..2048 tokens")
            routes.clear()
            model(torch.tensor([tokens], dtype=torch.long), 0)
            traces[name] = torch.stack([routes[i] for i in range(40)], dim=1).numpy()
    finally:
        for handle in handles:
            handle.remove()
        kernel.set_mode("strict")
        torch.set_default_dtype(previous_dtype)
    return inputs, traces


def channel_table(mapped, layer, x, picks):
    """Score only the slice channels from make_stand_ins, avoiding its unused linear regressions."""
    import torch
    from models.demos.blackhole.deepseek_v41.tools.make_stand_ins import hidden_of, load_expert

    gate = mapped.tensor(f"layers.{layer}.ffn.gate.weight").float()
    bias = mapped.tensor(f"layers.{layer}.ffn.gate.bias").float()
    scores = torch.nn.functional.softplus(x @ gate.T).sqrt() + bias
    table = np.empty((384, 256), dtype=np.uint16)
    for expert in range(384):
        rows = (picks == expert).any(1).nonzero().flatten()
        if len(rows) < 8:
            rows = scores[:, expert].argsort(descending=True)[:100]
        w1, w2, w3 = load_expert(mapped, layer, expert)
        strength = hidden_of(x[rows], w1, w3).square().mean(0) * w2.square().sum(0)
        table[expert] = strength.argsort(descending=True)[:256].numpy()
    return table


def validate_channels(path):
    table = np.load(path, allow_pickle=False)
    if (
        table.shape != (384, 256) or not np.issubdtype(table.dtype, np.integer)
        or table.min() < 0 or table.max() >= 2304 or np.any(np.diff(np.sort(table, axis=1), axis=1) == 0)
    ):
        raise ValueError(f"Expected 256 distinct hidden channels per expert in {path}")


def packaged_inputs():
    """Check the two numeric inputs before a download or any conversion work."""
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import PACKAGED_PLAN_SHA256

    def checked(name, expected):
        raw = (DATA / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"Bundled {name} checksum mismatch. Restore the original package data.")
        return raw

    channels = checked("channels-r256.npy", CHANNELS_SHA256)
    plan = checked("startup-code.json", PACKAGED_PLAN_SHA256)
    tables = np.load(io.BytesIO(channels), allow_pickle=False)
    if tables.shape != (40, 384, 256) or tables.dtype != np.dtype("<u2"):
        raise ValueError("Unexpected bundled channel table format")
    return tables, plan


def install_inputs(residency, channels, identity, tables, plan):
    """Restore the packer's per-layer files in the exact order used to build the slices."""
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import load_residency_seed_plan

    for root in (residency, channels):
        bind_inputs(root, identity, complete=False, check_only=True)
    for root in (residency, channels):
        bind_inputs(root, identity, complete=False)
    publish(residency / "seeds.json", plan)
    load_residency_seed_plan(residency, "code", CAPACITIES)
    for layer, table in enumerate(tables):
        save_array(channels / f"channels-L{layer:02d}.npy", table)
    print("Verified bundled channel IDs and startup order for all 40 layers")


def read_prompts(cache):
    custom = cache / "calibration.json"
    prompts = json.loads(custom.read_text()) if custom.exists() else PROMPTS
    if (
        not isinstance(prompts, dict) or len(prompts) != 12 or "code" not in prompts
        or any(
            not re.fullmatch(r"[\w-]+", key) or not isinstance(value, str) or not value.strip()
            for key, value in prompts.items()
        )
    ):
        raise ValueError("calibration.json must contain twelve named prompt strings including code")
    return prompts


def calibrate(checkpoint, cache, residency, channels, prompts, identity, need_slices):
    import torch
    from models.demos.blackhole.deepseek_v41.reference.loader import MappedCheckpoint
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import load_residency_seed_plan

    seeds = residency / "seeds.json"
    bind_inputs(residency, identity, complete=seeds.is_file(), check_only=True)
    if seeds.is_file():
        _, contract = load_residency_seed_plan(residency, "code", CAPACITIES)
        if contract["mode"] == "precomputed":
            raise ValueError("Recalibration requires a fresh RESIDENCY_ROOT and sibling picks directory.")
    tables = [channels / f"channels-L{i:02d}.npy" for i in range(40)] if need_slices else []
    if tables:
        bind_inputs(channels, identity, complete=all(p.is_file() for p in tables), check_only=True)
        for path in tables:
            if path.exists():
                validate_channels(path)
    missing = {i: path for i, path in enumerate(tables) if not path.exists()}
    if seeds.is_file() and not missing:
        return

    with tempfile.TemporaryDirectory(dir=cache) as tmp:
        inputs, traces = capture(checkpoint, prompts, Path(tmp))
    if not seeds.is_file():
        inventory = seed_inventory(traces)
        bind_inputs(residency, identity, complete=False)
        for name, trace in traces.items():
            save_array(residency.parent / "picks" / f"{name}.npy", trace)
        publish(seeds, json.dumps(inventory).encode())
        load_residency_seed_plan(residency, "code", CAPACITIES)
    if missing:
        bind_inputs(channels, identity, complete=False)
        mapped = MappedCheckpoint(checkpoint)
        picks = torch.from_numpy(np.concatenate(list(traces.values())))
        for layer, path in missing.items():
            print(f"Selecting 256 channels per expert in layer {layer}")
            x = torch.cat(inputs[layer]).float()
            save_array(path, channel_table(mapped, layer, x, picks[:, layer, :]))
            validate_channels(path)


def full_store(checkpoint, root):
    from models.demos.blackhole.deepseek_v41.tt.expert_store import pack_owner
    from models.demos.blackhole.deepseek_v41.tt.moe_paging import ExpertPageStore
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import (
        canonical_page_directories,
        retained_store_preflight,
        source_store_identity,
    )

    marker = root / "FULL-STORE-READY"
    helper = root / "libbfp4_cpu.so"
    weights = SimpleNamespace(directory=checkpoint)
    if marker.exists():
        expected = source_store_identity(weights, root)
    else:
        build_helper("bfp4_cpu.cpp", helper)
        for layer in range(40):
            for owner in range(4):
                experts = list(range(96 * owner, 96 * (owner + 1)))
                manifest = pack_owner(checkpoint, root, layer, owner, experts, weight_rounding="bf4-dither")
        # These fields vary per owner. canonical_page_directories checks them individually.
        expected = {
            k: v for k, v in manifest["identity"].items()
            if k not in {"layer", "die", "slots", "checkpoint_shards"}
        }
    if expected.get("weight_rounding") != "bf4-dither":
        raise ValueError("Expected a bf4-dither full store")

    # Check for partial or duplicate generations, then verify payloads without retaining them in RAM.
    summary = retained_store_preflight(root, headroom_bytes=12 * 1024**3, fallback_budget_bytes=0)
    page_digests = hashlib.sha256()
    for layer in range(40):
        print(f"Verifying full expert pages in layer {layer}")
        directories = canonical_page_directories(root, layer, expected, checkpoint)
        for directory in directories:
            payloads = json.loads((directory / "manifest.json").read_text())["payloads"]
            for name, expected_shape in FULL_SHAPES.items():
                entry = payloads[name]
                if entry.get("tile_bytes", 576) != 576:
                    raise ValueError("Full expert pages require 4-bit tiles")
                check_payload(directory / f"{name}.bin", entry["shape"], expected_shape, 576)
                page_digests.update(bytes.fromhex(entry["sha256"]))
        with ExpertPageStore(directories, layer=layer, ring_size=8, expected_identity=expected):
            pass
    if not marker.exists():
        record = dict(
            identity=expected, helper_file=helper.name,
            helper_sha256=hashlib.sha256(helper.read_bytes()).hexdigest(),
        )
        created = publish(marker, json.dumps(record).encode())
        try:
            if source_store_identity(weights, root) != expected:
                raise ValueError("Server and converter disagree on the page store identity")
        except BaseException:
            if created:
                marker.unlink()
            raise
    print(f"Verified {summary['source_bytes']:,} bytes of full expert pages")
    if page_digests.hexdigest() == PAGE_DIGESTS_SHA256:
        print("All 320 full-page payload checksums match the measured store.")
    else:
        print(f"Warning: full-page checksums differ from the measured store ({page_digests.hexdigest()}).")


def check_payload(path, shape, expected_shape, tile_bytes):
    if shape != expected_shape or any(type(x) is not int for x in shape):
        raise ValueError(f"Invalid geometry for {path}")
    size = math.prod(expected_shape) // 1024 * tile_bytes
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Expected {size} bytes in {path}")
    return size


def pending_slices(root):
    """A short trial can also have a done.json and full-sized files. Require our own receipts."""
    missing = []
    for layer in range(40):
        folder = root / f"layer-{layer:02d}"
        if not folder.exists():
            missing.append(layer)
        elif not (folder / COMPLETE).is_file():
            raise ValueError(f"Unverified slice layer {layer}. Use a fresh SLICES directory.")
    if missing and ((root / "manifest.json").exists() or (root / COMPLETE).exists()):
        raise ValueError("Incomplete slice store. Use a fresh SLICES directory.")
    return missing


def slice_receipt(folder, layer, identity):
    shapes = json.loads((folder / "done.json").read_text())["shapes"]
    digest = hashlib.sha256()
    total = 0
    for owner in range(4):
        for name, size in SLICE_TILES.items():
            path = folder / f"die-{owner}-{name}.bin"
            total += check_payload(path, shapes[name], SLICE_SHAPES[name], size)
            with path.open("rb") as payload:
                for chunk in iter(lambda: payload.read(1024 * 1024), b""):
                    digest.update(chunk)
    receipt = dict(inputs=identity, layer=layer, experts_per_owner=96, payload_sha256=digest.hexdigest())
    return total, json.dumps(receipt, sort_keys=True).encode()


def card_slices(checkpoint, channels, root, identity):
    from models.demos.blackhole.deepseek_v41.tools.make_card_slices import pack_layer

    missing = pending_slices(root)
    bind_inputs(root, identity, complete=False)
    total = 0
    records = hashlib.sha256()
    # The tool reuses any done.json. Give each conversion a fresh staging directory,
    # then publish its 96-slot result and checksum together in one directory rename.
    with tempfile.TemporaryDirectory(dir=root) as staging:
        for layer in range(40):
            target = root / f"layer-{layer:02d}"
            if layer in missing:
                print(f"Packing card slices in layer {layer}")
                pack_layer((staging, channels, checkpoint, 256, layer, 96, "bf2-w2"))
                staged = Path(staging) / target.name
                size, record = slice_receipt(staged, layer, identity)
                publish(staged / COMPLETE, record)
                staged.rename(target)
            else:
                size, record = slice_receipt(target, layer, identity)
                if (target / COMPLETE).read_bytes() != record:
                    raise ValueError(f"Slice checksum or inputs changed in layer {layer}. Use fresh SLICES.")
            total += size
            records.update(record)
    manifest = dict(rank=256, shapes=SLICE_SHAPES, rounding="bf2-w2", tile_bytes=SLICE_TILES)
    publish(root / "manifest.json", json.dumps(manifest, indent=1).encode())
    publish(root / COMPLETE, json.dumps(dict(layers=40, records_sha256=records.hexdigest())).encode())
    print(f"Verified {total:,} bytes of slice files")


def draft_banks(checkpoint, root, source):
    from models.demos.blackhole.deepseek_v41.tt.dspark_device import prepare_pages

    shapes = prepare_pages(checkpoint, root)
    total = sum(
        check_payload(root / f"mtp-{stage}/expert-{expert}-{name}.bin", shapes[stage][name], geometry, 576)
        for stage in range(3) for expert in range(128) for name, geometry in DRAFT_SHAPES.items()
    )
    publish(root / COMPLETE, json.dumps(dict(checkpoint=source, stages=3, experts_per_stage=128)).encode())
    print(f"Verified {total:,} bytes of draft files")


def prepare(cache, download, recalibrate=False):
    import torch

    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
    checkpoint = Path(os.environ["CHECKPOINT"])
    pages = Path(os.environ["PAGE_STORE"])
    slices = Path(os.environ["SLICES"])
    drafts = Path(os.environ["DRAFTS"])
    residency = Path(os.environ["RESIDENCY_ROOT"])
    channels = cache / "channels"
    if len({checkpoint, pages, slices, drafts, residency, channels, residency.parent / "picks"}) != 7:
        raise ValueError("Checkpoint and output directories must be distinct")

    if recalibrate:
        prompts = read_prompts(cache)
        calibration = dict(prompts=hashlib.sha256(json.dumps(prompts).encode()).hexdigest())
    else:
        tables, plan = packaged_inputs()
        calibration = dict(channels_sha256=CHANNELS_SHA256, plan_sha256=hashlib.sha256(plan).hexdigest())
    source = checkpoint_identity(checkpoint, download)
    calibration["checkpoint"] = source
    bind_inputs(pages, dict(checkpoint=source), complete=(pages / "FULL-STORE-READY").is_file())
    need_slices = bool(pending_slices(slices))
    bind_inputs(slices, calibration, complete=False, check_only=True)
    have_drafts = all((drafts / f"mtp-{stage}/shapes.json").is_file() for stage in range(3)) and all(
        (drafts / f"mtp-{stage}/expert-{expert}-{name}.bin").is_file()
        for stage in range(3) for expert in range(128) for name in ("w0_w1", "w2")
    )
    bind_inputs(drafts, dict(checkpoint=source), complete=have_drafts)
    if recalibrate:
        calibrate(checkpoint, cache, residency, channels, prompts, calibration, need_slices)
    else:
        install_inputs(residency, channels, calibration, tables, plan)
    full_store(checkpoint, pages)
    draft_banks(checkpoint, drafts, source)
    card_slices(checkpoint, channels, slices, calibration)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download the public checkpoint")
    parser.add_argument("--recalibrate", action="store_true", help="Recompute channels and startup order on CPU")
    args = parser.parse_args()
    cache = Path(os.environ["CACHE_ROOT"])
    with (cache / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(cache, args.download, args.recalibrate)
    print("Weight preparation complete.")


if __name__ == "__main__":
    main()
