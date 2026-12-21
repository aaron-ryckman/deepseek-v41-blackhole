# SPDX-License-Identifier: Apache-2.0
"""The six candidate experts keep distinct resident stand-ins."""

from models.demos.blackhole.deepseek_v41.tt.zero_stall_trace import resident_stand_ins


def test_stand_ins_stay_six_distinct_residents():
    mapping = [[0, 1, 2, 3], [96, 97, 98, None], [192, None, None, None], [288, None, None, None]]
    picks = [0, 5, 96, 200, 300, 1]
    fixed = resident_stand_ins(picks, mapping)
    assert len(set(fixed)) == 6 and fixed[0] == 0 and fixed[2] == 96 and fixed[5] == 1
    assert set(fixed) <= {expert for owner in mapping for expert in owner if expert is not None}
