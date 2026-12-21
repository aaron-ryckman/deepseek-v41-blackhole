# SPDX-License-Identifier: Apache-2.0
"""Each arithmetic variant changes exactly one option."""

from models.demos.blackhole.deepseek_v41.bench.moe_fidelity import variants


def test_each_variant_changes_one_arithmetic_control():
    baseline, *alternatives = variants()
    assert baseline == ("baseline", {})
    assert len(alternatives) == 5
    assert all(len(options) == 1 for _, options in alternatives)
    assert len({name for name, _ in alternatives}) == len(alternatives)
