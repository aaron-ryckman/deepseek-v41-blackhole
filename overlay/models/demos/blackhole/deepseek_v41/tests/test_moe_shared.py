# SPDX-License-Identifier: Apache-2.0
"""CPU validation for bounded shared-expert forms."""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt.moe_shared import InterleavedSharedExpert, divisor


@pytest.mark.parametrize("rows", [0, 33])
def test_shared_rejects_unsupported_rows(rows):
    with pytest.raises(ValueError, match="requires 1..32 rows"):
        InterleavedSharedExpert(SimpleNamespace(rows=rows))


def test_shared_rejects_unknown_projection_dtype():
    with pytest.raises(ValueError, match="projection_dtype"):
        InterleavedSharedExpert(SimpleNamespace(rows=1), projection_dtype="float16")


@pytest.mark.parametrize("tiles,cap,expected", [(160, 8, 8), (72, 8, 8), (3, 4, 3), (5, 4, 1)])
def test_matmul_block_divides_k(tiles, cap, expected):
    block = divisor(tiles, cap)
    assert block == expected
    assert tiles % block == 0
