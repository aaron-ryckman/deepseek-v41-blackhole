# SPDX-License-Identifier: Apache-2.0
from models.demos.blackhole.deepseek_v41.tt.weight_storage import raw_weight_geometry


def test_bfp2_geometry_preserves_bank_slot_and_payload_bytes():
    shape = (8, 1, 58, 104, 224, 128)
    raw, shard = raw_weight_geometry(shape, 320)
    assert raw == (8, 1, 58, 104, 7, 1280)
    assert shard == (58 * 104 * 7, 1280)
    assert 8 * shard[0] * shard[1] == 8 * 58 * 104 * 7 * 4 * 320


def test_down_geometry_uses_full_padding():
    raw, shard = raw_weight_geometry((8, 1, 58, 5, 2464, 128), 320)
    assert raw == (8, 1, 58, 5, 77, 1280)
    assert shard == (58 * 5 * 77, 1280)
