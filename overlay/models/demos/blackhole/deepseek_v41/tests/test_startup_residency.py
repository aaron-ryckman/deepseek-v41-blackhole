"""Prompt-excluded frequency seeding and startup physical/LRU publication."""

import hashlib, json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from threading import RLock
import numpy as np
import pytest
from models.demos.blackhole.deepseek_v41.tt.streaming_support import (
    load_residency_seed_plan,
    populate_startup_residency,
)


def inventory(tmp_path):
    root = tmp_path / "residency"
    root.mkdir()
    picks = tmp_path / "picks"
    picks.mkdir()
    names = ["heldout"] + [f"case{i}" for i in range(11)]
    trace = np.broadcast_to(np.arange(384, dtype=np.int64)[:, None, None], (384, 40, 6)).copy()
    seed = [[[owner * 96 + 31 - i for i in range(32)] for owner in range(4)] for _ in range(40)]
    for name in names:
        np.save(picks / f"{name}.npy", trace)
    (root / "seeds.json").write_text(json.dumps({name: seed for name in names}))
    return root


def test_existing32_and_frequency58_extension_exclude_target_and_bind_inventory(tmp_path):
    root = inventory(tmp_path)
    plan32, proof32 = load_residency_seed_plan(root, "heldout", 32)
    assert plan32[0][0] == list(reversed(range(32)))
    plan58, proof58 = load_residency_seed_plan(root, "heldout", 58)
    assert plan58[39][3] == list(reversed(range(288, 346)))
    assert len(proof58["frequency_inventory"]) == 11 and proof58["excluded_profile"] == "heldout"
    assert all(x["name"] != "heldout" for x in proof58["frequency_inventory"])
    assert proof32["seed_sha256"] == hashlib.sha256((root / "seeds.json").read_bytes()).hexdigest()
    np.save(root.parent / "picks/heldout.npy", np.full((1, 40, 6), 383, dtype=np.int64))
    assert load_residency_seed_plan(root, "heldout", 58) == (plan58, proof58)


def test_seed_mismatch_and_insufficient_observations_refuse_before_backend(tmp_path):
    root = inventory(tmp_path)
    seed = json.loads((root / "seeds.json").read_text())
    seed["heldout"][0][0][0] = 95
    (root / "seeds.json").write_text(json.dumps(seed))
    with pytest.raises(ValueError, match="32"):
        load_residency_seed_plan(root, "heldout", 58)
    for p in (root.parent / "picks").glob("case*.npy"):
        np.save(p, np.zeros((1, 40, 6), dtype=np.int64))
    with pytest.raises(ValueError):
        load_residency_seed_plan(root, "heldout", 58)


def test_population_reads_all_before_writes_publishes_fullslots_and_seed_lru():
    seeds = [list(reversed(range(owner * 96, owner * 96 + 58))) for owner in range(4)]
    backend = NS(residency=[[0] + [None] * 57] + [[None] * 58 for _ in range(3)], _poisoned=False)
    events = []
    pager = NS(_lock=RLock(), _poisoned=False, loader=lambda e: (events.append(("load", e)) or {"id": e}))

    def apply(rows):
        assert len(events) == 232 and all(x[0] == "load" for x in events)
        events.append(("apply", len(rows)))
        for owner, slot, expert, pages in rows:
            backend.residency[owner][slot] = expert

    pager.apply = apply
    result = populate_startup_residency(backend, pager, seeds)
    assert backend.residency == seeds and pager.residency == seeds
    assert pager._clock == 58 and pager._required == set()
    assert all(pager._age[owner[0]] == 1 and pager._age[owner[-1]] == 58 for owner in seeds)
    assert result["inserted_pages"] == 232 and result["physical_counts"] == [58] * 4
    assert result["maximum_selectable_after_reserve"] == 57


def test_population_load_failure_cannot_publish_partial_seed():
    backend = NS(residency=[[0] + [None] * 31] + [[None] * 32 for _ in range(3)], _poisoned=False)

    def loader(e):
        if e == 31:
            raise OSError("source failure")
        return {"id": e}

    pager = NS(_lock=RLock(), _poisoned=False, loader=loader, apply=lambda rows: pytest.fail("partial publication"))
    seeds = [list(reversed(range(owner * 96, owner * 96 + 32))) for owner in range(4)]
    with pytest.raises(OSError):
        populate_startup_residency(backend, pager, seeds)
    assert backend.residency[0][0] == 0 and not backend._poisoned


def test_publication_failure_poison_retains_loaded_pages_without_lru_commit():
    backend = NS(residency=[[0] + [None] * 31] + [[None] * 32 for _ in range(3)], _poisoned=False)

    def fail(rows):
        raise RuntimeError("publication failure")

    pager = NS(_lock=RLock(), _poisoned=False, loader=lambda e: {"id": e}, apply=fail)
    seeds = [list(reversed(range(owner * 96, owner * 96 + 32))) for owner in range(4)]
    with pytest.raises(RuntimeError, match="publication"):
        populate_startup_residency(backend, pager, seeds)
    assert backend._poisoned and pager._poisoned and len(backend._startup_seed_failed_pages) == 128
    assert not hasattr(pager, "_age")


def test_factory_rejects_half_configured_profile_before_any_device_admission(tmp_path, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.drive import build_decode_model
    from models.demos.blackhole.deepseek_v41.tt import dma_safety

    monkeypatch.setattr(
        dma_safety,
        "admit_transfer_runtime",
        lambda *a: pytest.fail("device/runtime admission before invalid seed input"),
    )
    for kwargs in (dict(residency_seed_profile="heldout"), dict(residency_seed_root=tmp_path)):
        with pytest.raises(ValueError, match="both explicit"):
            build_decode_model(None, None, None, ffn_backend="streaming", **kwargs)


def test_selected_seed_layers_must_match_model_before_any_device_construction(tmp_path, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import drive, dma_safety, streaming_support

    monkeypatch.setitem(sys.modules, "ttnn", NS(_ttnn=NS(tensor=None)))
    monkeypatch.setattr(dma_safety, "admit_transfer_runtime", lambda *a: None)
    monkeypatch.setattr(streaming_support, "load_residency_seed_plan", lambda *a: ([None] * 40, {}))
    monkeypatch.setattr(drive, "Weights", lambda *a: NS())
    monkeypatch.setattr(drive.Config, "load", lambda *a: NS(n_layers=39))
    with pytest.raises(ValueError, match="layer inventory"):
        drive.build_decode_model(
            tmp_path,
            tmp_path,
            None,
            ffn_backend="streaming",
            residency_seed_profile="heldout",
            residency_seed_root=tmp_path,
        )


@pytest.mark.parametrize(
    "options",
    [
        dict(zero_stall_publication_mode="unknown"),
        dict(zero_stall_publication_mode=None),
        dict(zero_stall_publication_mode="rolling"),
        dict(zero_stall_publication_mode="rolling", zero_stall=True, zero_stall_pager_queue=0),
    ],
)
def test_factory_publication_mode_rejects_invalid_or_unsafe_selection(options):
    from models.demos.blackhole.deepseek_v41.tt.drive import build_decode_model

    with pytest.raises(ValueError, match="publication|Rolling"):
        build_decode_model(None, None, None, **options)


def test_factory_accepts_rolling_only_after_zero_and_queue_one_validation(tmp_path, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import drive, dma_safety

    class Admitted(Exception):
        pass

    monkeypatch.setitem(sys.modules, "ttnn", NS(_ttnn=NS(tensor=None)))
    monkeypatch.setattr(dma_safety, "admit_transfer_runtime", lambda *a: (_ for _ in ()).throw(Admitted()))
    with pytest.raises(Admitted):
        drive.build_decode_model(
            tmp_path,
            tmp_path,
            None,
            ffn_backend="streaming",
            live_compressed=True,
            serving_pieces=True,
            zero_stall=True,
            zero_stall_pager_queue=1,
            zero_stall_publication_mode="rolling",
        )
