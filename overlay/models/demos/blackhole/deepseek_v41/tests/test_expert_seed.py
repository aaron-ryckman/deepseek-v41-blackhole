"""Load startup residency from an expert policy directory (``--residency-seed-profile expert-policy``)."""

import numpy as np

from models.demos.blackhole.deepseek_v41.tt import expert_policy as ep


def test_policy_seed_fills_each_owner_with_its_highest_scores_most_recent_last(tmp_path):
    score = np.zeros((40, 384), np.float32)
    for owner in range(4):
        score[:, owner * 96 + 20 : owner * 96 + 34] = np.arange(14, dtype=np.float32) + 1
    policy = ep.Policy(ep.features(score[None]), score[None], [1.0], np.zeros((40, 384), np.float32), dict(modes="seed"))
    policy.save(tmp_path / "seed")
    plan, contract = ep.Policy.load(tmp_path / "seed").seed_plan([14] * 36 + [96] * 4)
    assert plan[3][2] == [2 * 96 + 20 + i for i in range(14)]  # ascending score: the best is inserted last
    assert len(plan[39][0]) == 96 and contract["mode"] == "expert-policy"
