"""Immutable bank ownership and exact vectored page normalization."""

from dataclasses import replace

import pytest

from models.demos.blackhole.deepseek_v41.tt.moe_paging import FrozenBankPage, expert_page_segments, ExpertPageStore
from models.demos.blackhole.deepseek_v41.tests.test_page_store_verification import fixture


def test_exact_bank_views_preserve_bytes_owner_and_legacy_bytes():
    root = b"a" * 576 + b"b" * 576 + b"c" * 576 + b"d" * 576
    page = FrozenBankPage(root, (3, 7), 1, 2, 576, "w2")
    ranges = [(0, 576), (4096, 576)]
    views = expert_page_segments(page, ranges, projection="w2", expert=7)
    assert [bytes(v) for v in views] == [b"b" * 576, b"d" * 576]
    assert all(v.obj is root and v.readonly for v in views)
    assert [bytes(v) for v in expert_page_segments(b"b" * 576 + b"d" * 576, ranges, projection="w2", expert=7)] == [
        bytes(v) for v in views
    ]
    for bad in (
        replace(page, snapshot=bytearray(root)),
        replace(page, slot=2),
        replace(page, run=575),
        replace(page, projection="w0_w1"),
    ):
        with pytest.raises(ValueError):
            expert_page_segments(bad, ranges, projection="w2", expert=7)
    with pytest.raises(ValueError):
        expert_page_segments(page, ranges, projection="w2", expert=3)


def test_full_only_snapshot_views_remain_immutable_after_file_change_and_close(tmp_path):
    directory, _, payload = fixture(tmp_path)
    full = ExpertPageStore([directory], layer=5, ring_size=2, retain_experts=range(384))
    page = full(7)["w2"]
    assert type(page) is FrozenBankPage
    views = expert_page_segments(page, [(0, 576), (1000, 576)], projection="w2", expert=7)
    (directory / "w2.bin").write_bytes(b"!" * len(payload))
    full.close()
    full.close()
    assert full._experts == {} and full._snapshots == {} and full._verified_sources == []
    assert [bytes(v) for v in views] == [b"b" * 576, b"d" * 576]
    with pytest.raises(ValueError, match="closed"):
        full(7)


def test_partial_retention_keeps_contiguous_bytes(tmp_path):
    directory, _, _ = fixture(tmp_path)
    with ExpertPageStore([directory], layer=5, ring_size=2, retain_experts={7}) as partial:
        assert type(partial(7)["w2"]) is bytes
        assert partial._snapshots == {}


def test_full_prepared_proof_rejects_foreign_mutable_and_noncanonical_coverage(tmp_path):
    from models.demos.blackhole.deepseek_v41.tests.test_parallel_retained import fixture as full_fixture

    full_fixture(tmp_path)
    directories = sorted((tmp_path / "layer-00").glob("die-*"))
    with ExpertPageStore(directories, layer=0, ring_size=8, retain_experts=range(384)) as store:
        store.validate_full_snapshot(directories, ring_size=8)
        page = store._experts[0]["w2"]
        for bad in (
            replace(page, slot=1),
            replace(page, projection="w0_w1"),
            replace(page, snapshot=memoryview(bytearray(page.snapshot)).toreadonly()),
            replace(page, snapshot=bytes(bytearray(page.snapshot))),
        ):
            store._experts[0]["w2"] = bad
            with pytest.raises(ValueError, match="coverage"):
                store.validate_full_snapshot(directories, ring_size=8)
        store._experts[0]["w2"] = page
        store._snapshots["extra", "w2"] = b"foreign"
        with pytest.raises(ValueError, match="inventory"):
            store.validate_full_snapshot(directories, ring_size=8)


def test_failed_full_admission_releases_prior_immutable_roots(tmp_path, monkeypatch):
    import json

    directory, manifest, _ = fixture(tmp_path)
    manifest["payloads"]["w2"] = dict(manifest["payloads"]["w2"], sha256="0" * 64)
    (directory / "manifest.json").write_text(json.dumps(manifest))
    released = []
    original = ExpertPageStore.close

    def close(store):
        before = len(store._snapshots)
        original(store)
        released.append((before, len(store._snapshots), len(store._verified_sources)))

    monkeypatch.setattr(ExpertPageStore, "close", close)
    with pytest.raises(ValueError, match="digest"):
        ExpertPageStore([directory], layer=5, ring_size=2, retain_experts=range(384))
    assert (1, 0, 0) in released


@pytest.mark.parametrize("formats", [(320, 320), (320, 576), (576, 320), (576, 576)])
def test_full_snapshot_proof_uses_independent_projection_formats(tmp_path, formats):
    import hashlib
    import json

    directories = []
    for owner in range(4):
        directory = tmp_path / f"owner-{owner}"
        directory.mkdir()
        slots = list(range(owner * 96, (owner + 1) * 96))
        payloads = {}
        for name, tile_bytes in zip(("w0_w1", "w2"), formats):
            payload = bytes([owner + 1]) * (8 * 96 * tile_bytes)
            (directory / f"{name}.bin").write_bytes(payload)
            payloads[name] = dict(
                shape=[8, 1, 96, 1, 32, 32],
                tile_bytes=tile_bytes,
                bytes=len(payload),
                sha256=hashlib.sha256(payload).hexdigest(),
            )
        (directory / "manifest.json").write_text(
            json.dumps(
                dict(format_version=1, identity=dict(layer=0, die=owner, ring_size=8, slots=slots), payloads=payloads)
            )
        )
        directories.append(directory)
    with ExpertPageStore(directories, layer=0, ring_size=8, retain_experts=range(384)) as store:
        store.validate_full_snapshot(directories, ring_size=8)
        for name, tile_bytes in zip(("w0_w1", "w2"), formats):
            page = store(95)[name]
            assert page.run == tile_bytes
            assert [
                bytes(part)
                for part in expert_page_segments(
                    page, [(bank * 8192, tile_bytes) for bank in range(8)], projection=name, expert=95
                )
            ] == [bytes([1]) * tile_bytes] * 8
            store._experts[95][name] = replace(page, run=576 if tile_bytes == 320 else 320)
            with pytest.raises(ValueError, match="coverage"):
                store.validate_full_snapshot(directories, ring_size=8)
            store._experts[95][name] = page
