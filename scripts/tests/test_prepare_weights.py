# SPDX-License-Identifier: Apache-2.0
"""Test preparation against the server's seed reader without a checkpoint or accelerator."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts import prepare_weights as prep


@pytest.fixture(autouse=True)
def overlay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "overlay"))


def test_frequency_seeds_obey_server_order_and_exclusion(tmp_path):
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import load_residency_seed_plan

    # Equal counts except for six experts favored only in the held-out prompt.
    base = np.broadcast_to(np.arange(384).reshape(64, 1, 6), (64, 40, 6))
    traces = {name: base for name in prep.PROMPTS}
    traces["code"] = np.concatenate([base, base[15:16]])
    inventory = prep.seed_inventory(traces)
    for name, trace in traces.items():
        prep.save_array(tmp_path / "picks" / f"{name}.npy", trace)
    root = tmp_path / "residency"
    prep.publish(root / "seeds.json", json.dumps(inventory).encode())
    plan, contract = load_residency_seed_plan(root, "code", prep.CAPACITIES)
    assert len(contract["frequency_inventory"]) == 11
    assert plan[35][0] == list(reversed(range(13)))
    assert plan[36][3] == list(reversed(range(288, 384)))
    other, _ = load_residency_seed_plan(root, "music", prep.CAPACITIES)
    assert other[0][0][-6:] == list(reversed(range(90, 96)))


def test_default_preparation_uses_original_channels_and_plan(tmp_path, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.stand_in import StandIns
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import load_residency_seed_plan

    for name in ("CHECKPOINT", "PAGE_STORE", "SLICES", "DRAFTS", "RESIDENCY_ROOT"):
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(prep, "checkpoint_identity", lambda *_: "test-checkpoint")
    monkeypatch.setattr(prep, "capture", lambda *_: pytest.fail("unexpected calibration"))
    monkeypatch.setattr(prep, "full_store", lambda *_: None)
    monkeypatch.setattr(prep, "draft_banks", lambda *_: None)
    calls = []

    def verify_inputs(checkpoint, channels, slices, identity):
        tables = np.load(prep.DATA / "channels-r256.npy", allow_pickle=False)
        assert tables.shape == (40, 384, 256) and tables.dtype == np.dtype("<u2")
        assert identity["channels_sha256"] == prep.CHANNELS_SHA256
        reader = StandIns("drop", channels, checkpoint)
        for layer, expected in enumerate(tables):
            prep.validate_channels(channels / f"channels-L{layer:02d}.npy")
            np.testing.assert_array_equal(reader.table("channels", layer), expected)
        plan, contract = load_residency_seed_plan(tmp_path / "RESIDENCY_ROOT", "code", prep.CAPACITIES)
        assert contract["plan_sha256"] == identity["plan_sha256"]
        assert plan == json.loads((prep.DATA / "startup-code.json").read_bytes())
        prep.bind_inputs(slices, identity, complete=False)
        calls.append(identity)

    monkeypatch.setattr(prep, "card_slices", verify_inputs)
    # An override file belongs only to --recalibrate.
    (tmp_path / "calibration.json").write_text("invalid")
    prep.prepare(tmp_path, download=False)
    missing = tmp_path / "channels/channels-L37.npy"
    missing.unlink()
    prep.prepare(tmp_path, download=False)
    assert len(calls) == 2 and calls[0] == calls[1]
    missing.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Conflicting file"):
        prep.prepare(tmp_path, download=False)
    assert missing.read_bytes() == b"changed"
    (tmp_path / "calibration.json").write_text(json.dumps(prep.PROMPTS))
    with pytest.raises(ValueError, match="Conflicting file"):
        prep.prepare(tmp_path, download=False, recalibrate=True)


@pytest.mark.parametrize("name", ["channels-r256.npy", "startup-code.json"])
def test_changed_bundled_inputs_rejected_before_checkpoint_access(tmp_path, monkeypatch, name):
    for item in ("channels-r256.npy", "startup-code.json"):
        (tmp_path / item).write_bytes((prep.DATA / item).read_bytes())
    monkeypatch.setattr(prep, "DATA", tmp_path)
    with (tmp_path / name).open("ab") as out:
        out.write(b"extra")
    with pytest.raises(ValueError, match="checksum"):
        prep.packaged_inputs()


def test_recalibration_does_not_require_packaged_data(tmp_path, monkeypatch):
    for name in ("CHECKPOINT", "PAGE_STORE", "SLICES", "DRAFTS", "RESIDENCY_ROOT"):
        monkeypatch.setenv(name, str(tmp_path / name))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setattr(prep, "DATA", tmp_path / "absent")
    monkeypatch.setattr(prep, "checkpoint_identity", lambda *_: "test-checkpoint")
    calls = []
    for name in ("calibrate", "full_store", "draft_banks", "card_slices"):
        monkeypatch.setattr(prep, name, lambda *args: calls.append(args))
    custom = dict(prep.PROMPTS, code="A different prompt.")
    (tmp_path / "calibration.json").write_text(json.dumps(custom))
    prep.prepare(tmp_path, download=False, recalibrate=True)
    assert len(calls) == 4
    assert calls[0][4] == custom and calls[0][6] is True
    assert "prompts" in calls[0][5] and calls[0][5] == calls[-1][-1]


def test_invalid_or_sparse_routes_are_never_padded():
    traces = {name: np.zeros((1, 40, 6), dtype=np.int64) for name in prep.PROMPTS}
    with pytest.raises(ValueError, match="Insufficient distinct routes"):
        prep.seed_inventory(traces)
    traces["code"][0, 0, 0] = 384
    with pytest.raises(ValueError, match="Invalid expert picks"):
        prep.seed_inventory(traces)


def test_only_served_profile_requires_full_coverage():
    traces = {name: np.zeros((1, 40, 6), dtype=np.int64) for name in prep.PROMPTS}
    traces["story"] = np.broadcast_to(np.arange(384).reshape(64, 1, 6), (64, 40, 6))
    seeds = prep.seed_inventory(traces)
    assert seeds["story"] is None
    assert len(seeds["code"][0][0]) == 32


def test_coverage_failure_allows_new_prompts_in_same_directory(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    traces = {name: np.zeros((1, 40, 6), dtype=np.int64) for name in prep.PROMPTS}
    monkeypatch.setattr(prep, "capture", lambda *args: ([], traces))
    residency = tmp_path / "residency"
    channels = tmp_path / "channels"
    args = (tmp_path, tmp_path, residency, channels, prep.PROMPTS)
    with pytest.raises(ValueError, match="Insufficient distinct routes"):
        prep.calibrate(*args, {"prompts": "one"}, need_slices=True)
    assert not list(residency.iterdir()) and not list(channels.iterdir())
    traces["story"] = np.broadcast_to(np.arange(384).reshape(64, 1, 6), (64, 40, 6))
    prep.calibrate(*args, {"prompts": "two"}, need_slices=False)
    assert (residency / "seeds.json").is_file()


def test_resuming_requires_same_inputs_and_preserves_files(tmp_path):
    prep.bind_inputs(tmp_path, {"checkpoint": "one"}, complete=False)
    target = tmp_path / "partial.bin"
    assert prep.publish(target, b"first")
    assert not prep.publish(target, b"first")
    prep.bind_inputs(tmp_path, {"checkpoint": "one"}, complete=False)
    with pytest.raises(ValueError, match="Conflicting file"):
        prep.bind_inputs(tmp_path, {"checkpoint": "two"}, complete=True)
    with pytest.raises(ValueError, match="Conflicting file"):
        prep.publish(target, b"second")
    assert target.read_bytes() == b"first"


def test_incomplete_unrecognized_directories_are_preserved(tmp_path):
    target = tmp_path / "payload"
    target.write_bytes(b"old")
    with pytest.raises(ValueError, match="Unknown partial output"):
        prep.bind_inputs(tmp_path, {}, complete=False)
    prep.bind_inputs(tmp_path, {}, complete=True)
    assert list(tmp_path.iterdir()) == [target]
    assert target.read_bytes() == b"old"


def test_channel_table_bounds_and_duplicates(tmp_path):
    path = tmp_path / "channels.npy"
    table = np.tile(np.arange(256, dtype=np.uint16), (384, 1))
    np.save(path, table)
    prep.validate_channels(path)
    for invalid in (2304, 1):
        table[0, 0] = invalid
        np.save(path, table)
        with pytest.raises(ValueError, match="distinct hidden channels"):
            prep.validate_channels(path)


def test_channel_selection_uses_routed_rows_and_rare_expert_fallback():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    # The last two channels respond to disjoint row sets. Expert 0 sees
    # eight first-coordinate rows. The rare expert prefers the other 100.
    x = torch.zeros(108, 2)
    x[:8, 0] = 1
    x[8:, 1] = 1
    picks = torch.arange(2, 8).repeat(108, 1)
    picks[:8, 0] = 0
    picks[0, 1] = 1
    gate = torch.zeros(384, 2)
    gate[:, 1] = 1
    up = torch.ones(257, 2)
    up[255, 1] = 0
    up[256, 0] = 0

    class SyntheticWeights:
        def tensor(self, name):
            if name.endswith("gate.weight"):
                return gate
            if name.endswith("gate.bias"):
                return torch.zeros(384)
            if name.endswith(".scale"):
                return torch.ones(1, 1)
            return torch.ones(2, 257) if ".w2." in name else up

    result = prep.channel_table(SyntheticWeights(), 0, x, picks)
    assert result.dtype == np.uint16 and result.shape == (384, 256)
    assert set(result[0]) == set(range(256))
    assert set(result[1]) == set(range(255)) | {256}


def test_all_bank_types_reject_misleading_shapes(tmp_path):
    path = tmp_path / "payload.bin"
    for bank in (prep.SLICE_SHAPES, prep.DRAFT_SHAPES, prep.FULL_SHAPES):
        for expected in bank.values():
            # Even equal byte counts cannot make the wrong padding/strides usable.
            wrong = [*expected[:4], expected[5], expected[4]]
            with pytest.raises(ValueError, match="geometry"):
                prep.check_payload(path, wrong, expected, 576)
    shape = [8, 1, 1, 1, 32, 32]
    for size in (320, 576):
        path.write_bytes(bytes(8 * size))
        assert prep.check_payload(path, shape, shape, size) == 8 * size
        with pytest.raises(ValueError, match="geometry"):
            prep.check_payload(path, shape, prep.DRAFT_SHAPES["w2"], size)
        path.write_bytes(bytes(8 * size - 1))
        with pytest.raises(ValueError, match="Expected"):
            prep.check_payload(path, shape, shape, size)


def test_page_comparison_uses_validated_payloads_in_owner_order(tmp_path, monkeypatch, capsys):
    from models.demos.blackhole.deepseek_v41.tt import streaming_support as streaming

    # Use a single tile per slot and link the same two payloads across all 160 owners.
    shape = [8, 1, 96, 1, 32, 32]
    monkeypatch.setattr(prep, "FULL_SHAPES", {name: shape for name in ("w0_w1", "w2")})
    monkeypatch.setenv("DS41_PAGE_VERIFY_CACHE", "off")
    preflight = streaming.retained_store_preflight
    monkeypatch.setattr(streaming, "retained_store_preflight", lambda *a, **kw: preflight(*a, available_bytes=2**40, **kw))
    shared = dict(ring_size=8, weight_rounding="bf4-dither")
    monkeypatch.setattr(streaming, "source_store_identity", lambda *_: shared)
    (tmp_path / "FULL-STORE-READY").write_text("{}")
    paths = [tmp_path / f"test-{n}.bin" for n in range(2)]
    for n, path in enumerate(paths):
        path.write_bytes(bytes([n]) * (8 * 96 * 576))
    hashes = [hashlib.sha256(path.read_bytes()).digest() for path in paths]
    stat = paths[0].stat()
    shard = {paths[0].name: dict(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)}
    expected = hashlib.sha256()
    for layer in range(40):
        for owner in range(4):
            folder = tmp_path / f"layer-{layer:02d}" / f"die-{owner}-test"
            folder.mkdir(parents=True)
            slots = list(range(owner * 96, (owner + 1) * 96))
            identity = dict(**shared, layer=layer, die=owner, slots=slots, checkpoint_shards=shard)
            payloads = {}
            for idx, name in enumerate(("w0_w1", "w2")):
                n = (layer + owner + idx) % 2
                (folder / f"{name}.bin").hardlink_to(paths[n])
                payloads[name] = dict(bytes=stat.st_size, shape=shape, sha256=hashes[n].hex())
                expected.update(hashes[n])
            record = dict(format_version=1, identity=identity, payloads=payloads)
            (folder / "manifest.json").write_text(json.dumps(record))
    monkeypatch.setattr(prep, "PAGE_DIGESTS_SHA256", expected.hexdigest())
    prep.full_store(tmp_path, tmp_path)
    assert "320 full-page payload checksums match" in capsys.readouterr().out
    monkeypatch.setattr(prep, "PAGE_DIGESTS_SHA256", "0" * 64)
    prep.full_store(tmp_path, tmp_path)
    assert "checksums differ" in capsys.readouterr().out


def test_full_size_trial_slice_without_receipt_is_rejected(tmp_path):
    # The original tool preallocates 96 slots and writes done.json even for --limit 1.
    layer = tmp_path / "layer-00"
    layer.mkdir()
    (layer / "done.json").write_text(json.dumps(dict(shapes=prep.SLICE_SHAPES)))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(rank=256, shapes=prep.SLICE_SHAPES)))
    with pytest.raises(ValueError, match="Unverified slice layer"):
        prep.card_slices(tmp_path, tmp_path, tmp_path, {})
    assert not (tmp_path / prep.COMPLETE).exists()


def test_slice_interruption_resume_and_corruption_detection(tmp_path, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tools import make_card_slices
    from models.demos.blackhole.deepseek_v41.tt.card_slices import SliceStore

    # Keep actual publication and hashing logic, reducing only the fixture's payload size.
    shapes = {key: [8, 1, 1, 1, 32, 32] for key in prep.SLICE_SHAPES}
    monkeypatch.setattr(prep, "SLICE_SHAPES", shapes)
    calls = []

    def pack_layer(args):
        staging, _, _, rank, layer, limit, rounding = args
        assert (rank, limit, rounding) == (256, 96, "bf2-w2")
        calls.append(layer)
        folder = Path(staging) / f"layer-{layer:02d}"
        folder.mkdir()
        (folder / "done.json").write_text(json.dumps(dict(shapes=shapes)))
        if calls == [0, 1]:
            raise InterruptedError
        for owner in range(4):
            for key, size in prep.SLICE_TILES.items():
                (folder / f"die-{owner}-{key}.bin").write_bytes(bytes(8 * size))

    monkeypatch.setattr(make_card_slices, "pack_layer", pack_layer)
    args = (tmp_path, tmp_path, tmp_path, {"checkpoint": "same"})
    with pytest.raises(InterruptedError):
        prep.card_slices(*args)
    assert (tmp_path / "layer-00" / prep.COMPLETE).is_file()
    assert not (tmp_path / "layer-01").exists()
    assert not (tmp_path / prep.COMPLETE).exists()
    prep.card_slices(*args)
    assert calls == [0, 1, *range(1, 40)]
    assert (tmp_path / prep.COMPLETE).is_file()
    store = SliceStore(tmp_path)
    assert store.rank == 256 and store.tile_bytes == {"w0_w1": 576, "w2": 320}
    assert store.pages(39, 3, "w2").size == 8 * 320
    with (tmp_path / "layer-00/die-0-w2.bin").open("r+b") as payload:
        payload.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        prep.card_slices(*args)


def test_incomplete_drafts_cannot_publish_marker(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from models.demos.blackhole.deepseek_v41.tt import dspark_device

    # A stage's shapes.json appears after its first expert and is insufficient on its own.
    shapes = {stage: prep.DRAFT_SHAPES for stage in range(3)}
    monkeypatch.setattr(dspark_device, "prepare_pages", lambda *args: shapes)
    for stage, geometry in shapes.items():
        prep.publish(tmp_path / f"mtp-{stage}/shapes.json", json.dumps(geometry).encode())
    with pytest.raises(ValueError, match="Expected"):
        prep.draft_banks(tmp_path, tmp_path, "checkpoint")
    assert not (tmp_path / prep.COMPLETE).exists()


def test_custom_prompt_names_cannot_write_outside_inventory(tmp_path):
    prompts = dict(prep.PROMPTS)
    prompts["../escape"] = prompts.pop("sorting")
    (tmp_path / "calibration.json").write_text(json.dumps(prompts))
    with pytest.raises(ValueError, match="twelve named prompt strings"):
        prep.read_prompts(tmp_path)


def test_checkpoint_identity_tracks_shards_and_checks_configuration(tmp_path):
    config = dict(
        dim=5120, moe_inter_dim=2304, n_layers=40, n_routed_experts=384, n_activated_experts=6,
        n_mtp_layers=3, dspark_n_routed_experts=128, dspark_n_activated_experts=3,
        dspark_block_size=5, dspark_target_layer_ids=[37, 38, 39],
    )
    prep.publish(tmp_path / "config.json", b"{}")
    prep.publish(tmp_path / "encoding/encoding.py", b"")
    inference = tmp_path / "inference/config.json"
    prep.publish(inference, json.dumps(config).encode())
    shard = tmp_path / "weights.safetensors"
    index = {"weight_map": {"layer": shard.name}}
    prep.publish(tmp_path / "model.safetensors.index.json", json.dumps(index).encode())
    with pytest.raises(ValueError, match="Missing checkpoint shard"):
        prep.checkpoint_identity(tmp_path, download=False)
    shard.write_bytes(b"first")
    identity = prep.checkpoint_identity(tmp_path, download=False)
    shard.write_bytes(b"second")
    assert prep.checkpoint_identity(tmp_path, download=False) != identity
    inference.write_text(json.dumps(dict(config, n_layers=1)))
    with pytest.raises(ValueError, match="inference configuration"):
        prep.checkpoint_identity(tmp_path, download=False)


def test_download_is_pinned_and_resumes_only_its_own_directory(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace

    requests = []

    def interrupted(**kwargs):
        requests.append(kwargs)
        raise InterruptedError

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=interrupted))
    checkpoint = tmp_path / "checkpoint"
    for _ in range(2):
        with pytest.raises(InterruptedError):
            prep.checkpoint_identity(checkpoint, download=True)
    assert requests == [
        dict(repo_id=prep.MODEL, revision=prep.REVISION, local_dir=checkpoint, token=False, max_workers=2)
    ] * 2
    assert len(prep.REVISION) == 40
    with pytest.raises(ValueError, match="already contains files"):
        prep.checkpoint_identity(tmp_path, download=True)
    monkeypatch.setattr(prep, "REVISION", "different-revision")
    with pytest.raises(ValueError, match="Conflicting"):
        prep.checkpoint_identity(checkpoint, download=True)
    assert len(requests) == 2
