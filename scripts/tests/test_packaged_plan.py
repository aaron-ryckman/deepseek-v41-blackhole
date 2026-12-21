# SPDX-License-Identifier: Apache-2.0
"""Verify the fixed startup order without a checkpoint or routing traces."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess

import pytest

from models.demos.blackhole.deepseek_v41.tt.streaming_support import load_residency_seed_plan


CAPACITIES = [13] * 36 + [96] * 4


@pytest.fixture
def seed_file(tmp_path):
    packaged = Path(__file__).resolve().parents[2] / "data" / "startup-code.json"
    path = tmp_path / "seeds.json"
    path.write_bytes(packaged.read_bytes())
    return path


def test_precomputed_plan_preserves_all_slots_and_insertion_order(seed_file):
    plan, contract = load_residency_seed_plan(seed_file.parent, "code", CAPACITIES)
    assert plan == json.loads(seed_file.read_bytes())
    assert len(plan) == 40
    for layer, capacity in zip(plan, CAPACITIES):
        assert len(layer) == 4
        for owner, ids in enumerate(layer):
            assert len(ids) == len(set(ids)) == capacity
            assert all(type(i) is int and 0 <= i < 384 and i // 96 == owner for i in ids)
    assert plan[0][0][:5] == [2, 85, 88, 76, 4]
    assert plan[39][3][-5:] == [329, 306, 288, 291, 358]
    assert contract["mode"] == "precomputed"
    assert contract["profile"] == contract["excluded_profile"] == "code"
    assert contract["frequency_inventory"] == []
    assert contract["excluded_profile_rows_used"] is False
    assert contract["seed_sha256"] == contract["plan_sha256"] == hashlib.sha256(seed_file.read_bytes()).hexdigest()


def test_precomputed_plan_rejects_changed_bytes_and_other_presets(seed_file):
    with pytest.raises(ValueError, match="profile"):
        load_residency_seed_plan(seed_file.parent, "story", CAPACITIES)
    with pytest.raises(ValueError, match="capacity"):
        load_residency_seed_plan(seed_file.parent, "code", [13] * 35 + [96] * 5)
    original = seed_file.read_bytes()
    for invalid in (original + b"\n", original.replace(b"[2,85,", b"[85,2,", 1)):
        seed_file.write_bytes(invalid)
        with pytest.raises(ValueError, match="checksum"):
            load_residency_seed_plan(seed_file.parent, "code", CAPACITIES)


def test_launch_mounts_traces_only_for_prompt_inventories(tmp_path):
    scripts = Path(__file__).resolve().parents[1]
    residency = tmp_path / "cache root" / "residency"
    residency.mkdir(parents=True)
    picks = residency.parent / "picks"
    seed = residency / "seeds.json"
    env = dict(HOME=str(tmp_path), PATH=os.environ["PATH"], RESIDENCY_ROOT=str(residency))

    def dry_run():
        command = ["bash", str(scripts / "serve.sh"), "--dry-run"]
        return shlex.split(subprocess.check_output(command, text=True, env=env))

    seed.write_bytes((scripts.parent / "data" / "startup-code.json").read_bytes())
    fixed = dry_run()
    assert f"{picks}:{picks}:ro" not in fixed and not picks.exists()
    assert f"{residency}:{residency}:ro" in fixed
    seed.write_text(json.dumps({"code": []}))
    traced = dry_run()
    assert f"{picks}:{picks}:ro" in traced
    assert fixed[fixed.index("--model"):] == traced[traced.index("--model"):]
