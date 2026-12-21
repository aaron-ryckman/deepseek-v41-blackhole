# SPDX-License-Identifier: Apache-2.0
"""Device-free expert page layout and checkpoint conversion checks."""

import pytest

from models.demos.blackhole.deepseek_v41.tt.expert_store import expert_byte_ranges


def test_ranges_address_only_one_slot():
    shape = (8, 1, 3, 5, 224, 128)
    run = 5 * 7 * 4 * 576
    ranges = expert_byte_ranges(shape, 1)
    assert ranges == tuple(((bank * 3 + 1) * run, run) for bank in range(8))
    assert sum(size for _, size in ranges) == 8 * run
    with pytest.raises(ValueError, match="invalid single-layer slot geometry"):
        expert_byte_ranges(shape, 3)


def test_legacy_default_converter_admission_is_explicit(tmp_path):
    import json

    from models.demos.blackhole.deepseek_v41.tt.streaming_support import (
        _LEGACY_BF4_CONVERTER_SHA256,
        compatible_converter_identity,
    )

    directory = tmp_path / "layer-00" / "die-0-test"
    directory.mkdir(parents=True)
    manifest = directory / "manifest.json"
    identity = {"layer": 0, "die": 0, "slots": list(range(96)), "converter_sha256": _LEGACY_BF4_CONVERTER_SHA256}
    manifest.write_text(json.dumps({"identity": identity}))
    partial = tmp_path / "layer-00" / "die-0-partial"
    partial.mkdir()
    (partial / "manifest.json").write_text(
        json.dumps({"identity": {**identity, "slots": [0, 1], "converter_sha256": "other"}})
    )
    assert compatible_converter_identity(tmp_path, "current", "bf4") == _LEGACY_BF4_CONVERTER_SHA256
    assert compatible_converter_identity(tmp_path, "current", "bf4-dither") == "current"
    manifest.write_text(json.dumps({"identity": {**identity, "converter_sha256": "unknown"}}))
    import pytest

    with pytest.raises(ValueError, match="unknown complete"):
        compatible_converter_identity(tmp_path, "current", "bf4")


def test_rounded_store_requires_explicit_hash_bound_bundled_helper(tmp_path, monkeypatch):
    import hashlib
    import json
    import pytest
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import validate_bundled_rounding_helper

    helper = tmp_path / "helper.so"
    helper.write_bytes(b"qualified helper")
    marker = dict(helper_file="helper.so", helper_sha256=hashlib.sha256(helper.read_bytes()).hexdigest())
    (tmp_path / "FULL-STORE-READY").write_text(json.dumps(marker))
    for configured in (None, "off", str(tmp_path / "missing.so")):
        if configured is None:
            monkeypatch.delenv("QWEN38_REFERENCE_BFP4_HELPER", raising=False)
        else:
            monkeypatch.setenv("QWEN38_REFERENCE_BFP4_HELPER", configured)
        with pytest.raises(ValueError, match="explicit bundled"):
            validate_bundled_rounding_helper(tmp_path)
    monkeypatch.setenv("QWEN38_REFERENCE_BFP4_HELPER", str(helper))
    validate_bundled_rounding_helper(tmp_path)
    helper.write_bytes(b"changed helper")
    with pytest.raises(ValueError, match="hash mismatch"):
        validate_bundled_rounding_helper(tmp_path)
