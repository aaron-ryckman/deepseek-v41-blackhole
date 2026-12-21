"""Host-only invariants for resumable native MoE parameter generations."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt import resident_cache as cache


@pytest.fixture
def weights():
    return SimpleNamespace(identity="checkpoint-test")


@pytest.fixture
def residency():
    return ((0, 1), (96,), (), (288,))


def publish_fake(directory, descriptor):
    directory.mkdir(parents=True)
    sizes = {}
    for name in cache._names(descriptor):
        data = (name + " fake native tensor payload").encode()
        (directory / name).write_bytes(data)
        sizes[name] = len(data)
    (directory / "manifest.json").write_text(json.dumps(dict(descriptor=descriptor, files=sizes)))


def test_namespace_binds_all_parameter_contract_inputs(weights, residency, tmp_path):
    descriptor = cache._descriptor(weights, 5, residency, 1)
    directory = cache._directory(tmp_path, descriptor)
    changed = [
        cache._descriptor(SimpleNamespace(identity="other-checkpoint"), 5, residency, 1),
        cache._descriptor(weights, 6, residency, 1),
        cache._descriptor(weights, 5, residency, 2),
        cache._descriptor(weights, 5, ((1, 0), (96,), (), (288,)), 1),
    ]
    for altered in changed:
        assert cache._directory(tmp_path, altered) != directory
    source = Path(cache.__file__).with_name("moe.py").read_bytes()
    assert descriptor["source"] == hashlib.sha256(source).hexdigest()
    altered = deepcopy(descriptor)
    altered["source"] = "changed-implementation"
    assert cache._directory(tmp_path, altered) != directory


def test_only_complete_matching_generations_are_available(weights, residency, tmp_path):
    descriptor = cache._descriptor(weights, 5, residency, 1)
    directory = cache._directory(tmp_path, descriptor)
    assert not cache.resident_cache_status(weights, 5, residency, tmp_path)
    publish_fake(directory, descriptor)
    assert cache.resident_cache_status(weights, 5, residency, tmp_path)
    manifest = directory / "manifest.json"
    value = json.loads(manifest.read_text())
    value["descriptor"]["rows"] = 2
    manifest.write_text(json.dumps(value))
    assert not cache.resident_cache_status(weights, 5, residency, tmp_path)


@pytest.mark.parametrize("damage", ["missing", "truncated", "missing-metadata", "extra-metadata", "symlink"])
def test_interrupted_or_wrong_file_sets_fail_closed(weights, residency, tmp_path, damage):
    descriptor = cache._descriptor(weights, 5, residency, 1)
    directory = cache._directory(tmp_path, descriptor)
    publish_fake(directory, descriptor)
    target = directory / cache._names(descriptor)[0]
    if damage == "missing":
        target.unlink()
    elif damage == "truncated":
        target.write_bytes(b"partial")
    elif damage == "missing-metadata":
        (directory / "manifest.json").unlink()
    elif damage == "extra-metadata":
        path = directory / "manifest.json"
        value = json.loads(path.read_text())
        value["files"]["unexpected.tensorbin"] = 12
        path.write_text(json.dumps(value))
    else:
        data = target.read_bytes()
        target.unlink()
        outside = tmp_path / "other.tensorbin"
        outside.write_bytes(data)
        target.symlink_to(outside)
    assert not cache.resident_cache_status(weights, 5, residency, tmp_path)


def test_unpublished_staging_generation_is_not_available(weights, residency, tmp_path):
    descriptor = cache._descriptor(weights, 5, residency, 1)
    directory = cache._directory(tmp_path, descriptor)
    publish_fake(directory.parent / ("." + directory.name + ".tmp-interrupted"), descriptor)
    assert not cache.resident_cache_status(weights, 5, residency, tmp_path)


@pytest.mark.parametrize("residency", [((0, 0), (), (), ()), ((96,), (), (), ()), ((), (), ())])
def test_invalid_residency_cannot_become_a_cache_key(weights, residency, tmp_path):
    with pytest.raises(ValueError):
        cache.resident_cache_status(weights, 5, residency, tmp_path)


def test_native_decoder_binary_content_binds_cache_key(weights, residency, tmp_path, monkeypatch):
    helper = tmp_path / "decoder.so"
    monkeypatch.setenv("QWEN38_REFERENCE_DEQUANT_HELPER", str(helper))
    helper.write_bytes(b"decoder-version-a")
    first = cache._descriptor(weights, 5, residency, 1)
    helper.write_bytes(b"decoder-version-b")
    second = cache._descriptor(weights, 5, residency, 1)
    assert first["dependencies"]["native_fp4_helper"] != second["dependencies"]["native_fp4_helper"]
    assert cache._directory(tmp_path, first) != cache._directory(tmp_path, second)
    helper.unlink()
    unavailable = cache._descriptor(weights, 5, residency, 1)
    assert unavailable["dependencies"]["native_fp4_helper"] == "unavailable"
    assert cache._directory(tmp_path, unavailable) != cache._directory(tmp_path, second)


def test_cache_rejects_incompatible_mesh_before_loading_parameters(weights, residency, tmp_path):
    mesh = SimpleNamespace(shape=(2, 2), get_num_devices=lambda: 4)
    with pytest.raises(ValueError, match="1x4"):
        cache.load_or_build_moe(weights, mesh, 5, residency, tmp_path)
