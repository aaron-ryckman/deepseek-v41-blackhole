# SPDX-License-Identifier: Apache-2.0
"""Page-store geometry and encoder checks for independent expert formats."""

import hashlib
import json


from models.demos.blackhole.deepseek_v41.tt.expert_store import expert_byte_ranges
from models.demos.blackhole.deepseek_v41.tt.moe_paging import ExpertPageStore


def test_bfp2_ranges_and_store(tmp_path):
    shape = [2, 1, 2, 1, 32, 32]
    assert expert_byte_ranges(shape, 1, tile_bytes=320) == ((320, 320), (960, 320))
    payloads = {}
    for name, size in (("w0_w1", 320), ("w2", 576)):
        payload = b"a" * size + b"b" * size + b"c" * size + b"d" * size
        (tmp_path / f"{name}.bin").write_bytes(payload)
        payloads[name] = dict(
            shape=shape, tile_bytes=size, bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest()
        )
    manifest = dict(format_version=1, identity=dict(layer=5, die=0, ring_size=2, slots=[3, 7]), payloads=payloads)
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    with ExpertPageStore([tmp_path], layer=5, ring_size=2) as store:
        assert store(7) == {"w0_w1": b"b" * 320 + b"d" * 320, "w2": b"b" * 576 + b"d" * 576}


def test_legacy_encoder_pair_admission_preserves_explicit_identity(tmp_path):
    import pytest
    from models.demos.blackhole.deepseek_v41.tt.streaming_support import compatible_encoder_identity

    path = tmp_path / "layer-05" / "die-0-cache"
    path.mkdir(parents=True)
    current = dict(converter_sha256="new-converter", packer_sha256="new-packer", layout_sha256="layout")
    old = dict(
        layer=5,
        die=0,
        slots=list(range(96)),
        weight_rounding="bf4-dither",
        converter_sha256="384df182f15aa21c8798f8360699a25c027df70af979c5533be1f887ec99abdb",
        packer_sha256="9d36fd89e6c86ac9c7edc1ae678195425a5a0291a27702a26c001e11615aef28",
    )
    manifest = path / "manifest.json"
    manifest.write_text(json.dumps(dict(identity=old)))
    result = compatible_encoder_identity(tmp_path, current, "bf4-dither")
    assert result == {**current, "converter_sha256": old["converter_sha256"], "packer_sha256": old["packer_sha256"]}
    with pytest.raises(ValueError, match="rounding"):
        compatible_encoder_identity(tmp_path, current, "bf2")
    manifest.write_text(json.dumps(dict(identity={**old, "packer_sha256": "unqualified"})))
    with pytest.raises(ValueError, match="unknown"):
        compatible_encoder_identity(tmp_path, current, "bf4-dither")
