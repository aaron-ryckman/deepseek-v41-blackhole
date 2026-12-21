import pytest

from models.demos.blackhole.deepseek_v41.tt.sequence_capacity import sequence_memory_bytes, validate_capacity


def test_context_accepts_checkpoint_ceiling_and_refuses_invalid_values():
    assert validate_capacity(1048576) == 1048576
    assert validate_capacity(65536, limit=65536) == 65536
    for value in (0, -1, True, 1.5, 1048577):
        with pytest.raises(ValueError):
            validate_capacity(value)
    with pytest.raises(ValueError):
        validate_capacity(65537, limit=65536)


def test_context_memory_accounts_for_three_rope_tables_and_geometric_stores():
    full = sequence_memory_bytes(1048576, history=1048576)
    assert full["total"] == 3976 * 1048576
    assert full["upstream_rope"] == 512 * 1048576
    assert full["live_rope"] == 256 * 1048576
    assert full["hash"] == 8 * 1048576
    empty = sequence_memory_bytes(65536, history=0)
    assert empty["kv_and_keys"] == 0
    assert empty["total"] < sequence_memory_bytes(65536, history=33)["total"]
    assert sequence_memory_bytes(65536, history=33)["kv_and_keys"] == 3200 * 64
    with pytest.raises(ValueError):
        sequence_memory_bytes(32, history=33)
