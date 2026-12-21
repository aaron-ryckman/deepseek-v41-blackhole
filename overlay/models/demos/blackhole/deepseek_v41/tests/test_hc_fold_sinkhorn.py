# SPDX-License-Identifier: Apache-2.0
"""Check HC fold arithmetic and the transpose used by the Sinkhorn kernel."""

from pathlib import Path


def test_legacy_sum_rms_and_sinkhorn_sources_are_retained():
    root = Path(__file__).resolve().parents[1] / "tt/fused"
    compute = (root / "hc_fold_sinkhorn/kernels/compute.cpp").read_text()
    assert '#include "../../hc_bands/kernels/fold_compute.cpp"' in compute
    assert '#include "../../hc_sinkhorn/kernels/compute.cpp"' in compute
    assert compute.index("hc_fold_stage();") < compute.index("MATH((hc_sinkhorn_begin(consts)))")
    assert "hc_sinkhorn_stage();" not in compute
    assert "reconfig_data_format(CB_WORK, CB_WORK);" in compute
    assert "pack_reconfig_data_format(CB_OUT);" in compute
    old = (root / "hc_bands/kernels/fold_writer.cpp").read_text()
    new = (root / "hc_fold_sinkhorn/kernels/writer.cpp").read_text()
    # Compare the actual math block, including the volatile normalized-store boundary.
    first = "        const float mean ="
    last = "        words[tile_word(row, 24)] = 0.0f;"
    assert old[old.index(first) : old.index(last) + len(last)] == new[new.index(first) : new.index(last) + len(last)]
    sinkhorn = (root / "hc_sinkhorn/kernels/compute.cpp").read_text()
    assert "iteration < 20" in sinkhorn
    assert "constexpr float HC_EPS = 1e-6f;" in sinkhorn


def test_feature_transpose_and_output_columns_cover_all_live_values():
    def standard(r, c):
        return (r >> 4) * 512 + (c >> 4) * 256 + (r & 15) * 16 + (c & 15)

    def feature(f, r):
        return (f >> 3) * 256 + (4 * ((f & 7) >> 1) + (r & 3)) * 16 + 2 * (r >> 2) + (f & 1)

    values = {(r, f): 32 * r + f + 1 for r in range(32) for f in range(24)}
    work = [0] * 1024
    assert len({feature(f, r) for r, f in values}) == len(values)
    for (r, f), value in values.items():
        work[feature(f, r)] = value
    for first, count in ((0, 4), (4, 4), (8, 16)):
        output = [0] * 1024
        for r in range(32):
            for f in range(count):
                output[standard(r, f)] = work[feature(first + f, r)]
        for r in range(32):
            assert [output[standard(r, f)] for f in range(count)] == [values[r, first + f] for f in range(count)]
            assert all(output[standard(r, f)] == 0 for f in range(count, 32))
