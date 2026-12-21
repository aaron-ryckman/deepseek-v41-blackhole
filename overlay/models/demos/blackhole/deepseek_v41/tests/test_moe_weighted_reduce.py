# SPDX-License-Identifier: Apache-2.0
import pytest
from models.demos.blackhole.deepseek_v41.tt.moe_weighted_reduce import validate_geometry


@pytest.mark.parametrize("rows", range(1, 33))
def test_admitted(rows):
    assert validate_geometry((6, rows, 5120), (rows, 1, 1, 6)) == rows


@pytest.mark.parametrize(
    "planes,weights",
    [
        ((6, 0, 5120), (0, 1, 1, 6)),
        ((6, 33, 5120), (33, 1, 1, 6)),
        ((6, 2, 5120), (1, 1, 1, 6)),
        ((10, 32, 5120), (32, 1, 1, 6)),
        ((6, 32, 2560), (32, 1, 1, 6)),
        ((6, 32, 5120), (1, 1, 32, 6)),
    ],
)
def test_rejects_geometry(planes, weights):
    with pytest.raises(ValueError):
        validate_geometry(planes, weights)
