"""Explicit source-memory margin, without reading model payloads."""

import argparse
import json
import sys
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt import streaming_support as support


def manifests(root):
    for layer in range(40):
        for owner in range(4):
            path = root / f"layer-{layer:02d}" / f"die-{owner}-fixture"
            path.mkdir(parents=True)
            (path / "manifest.json").write_text(
                json.dumps(
                    dict(
                        identity=dict(layer=layer, die=owner, slots=list(range(owner * 96, (owner + 1) * 96))),
                        payloads=dict(w0_w1=dict(bytes=1288175616), w2=dict(bytes=681246720)),
                    )
                )
            )


def test_explicit_twelve_gib_admits_full_without_lowering_transient_guard(tmp_path):
    manifests(tmp_path)
    available = 331703754752
    with pytest.raises(MemoryError):
        support.retained_store_preflight(tmp_path, available_bytes=available, mode="full")
    plan = support.parallel_retained_preflight(tmp_path, 4, available_bytes=available, headroom_bytes=12 * 1024**3)
    assert plan["source_bytes"] == 315107573760 and plan["headroom_bytes"] == 12 * 1024**3
    assert plan["transient_bytes"] < plan["headroom_bytes"]
    with pytest.raises(MemoryError, match="transient"):
        support.parallel_retained_preflight(tmp_path, 4, available_bytes=500 * 1024**3, headroom_bytes=8 * 1024**3)
    full = support.retained_store_preflight(
        tmp_path,
        available_bytes=available,
        headroom_bytes=12 * 1024**3,
        mode="full",
        fallback_budget_bytes=128 * 1024**3,
    )
    assert full["source_mode"] == "all-384-retained"


def test_headroom_strict_positive_integer_and_shared_option_engagement():
    from models.demos.blackhole.deepseek_v41.tools.run_live_pins import add_model_options, model_options

    for invalid in (True, False, 0, -1, 1.5, "12"):
        with pytest.raises(ValueError, match="positive integer"):
            support.validate_headroom_bytes(invalid)
    parser = argparse.ArgumentParser()
    add_model_options(parser)
    assert model_options(parser.parse_args([]))["source_headroom_bytes"] == 32 * 1024**3
    assert (
        model_options(parser.parse_args(["--source-headroom-bytes", "12884901888"]))["source_headroom_bytes"]
        == 12 * 1024**3
    )


def test_prepared_full_rechecks_selected_margin_before_identity_or_workers(monkeypatch):
    seen = []

    class Stop(Exception):
        pass

    monkeypatch.setattr(support, "parallel_retained_preflight", lambda *args, **kwargs: seen.append(kwargs))
    monkeypatch.setattr(support, "source_store_identity", lambda *args: (_ for _ in ()).throw(Stop()))
    with pytest.raises(Stop):
        support.prepare_file_source_stores(None, "root", 40, 4, retain_experts=range(384), headroom_bytes=12 * 1024**3)
    assert seen == [dict(available_bytes=None, headroom_bytes=12 * 1024**3)]


def test_factory_forwards_margin_to_first_ram_check_before_device_construction(tmp_path, monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt import drive

    # Command-queue admission needs no native methods. Fail on any device call.
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(_ttnn=SimpleNamespace(tensor=None)))
    (tmp_path / "inference").mkdir()
    (tmp_path / "inference/config.json").write_text("{}")
    monkeypatch.setattr(drive, "Weights", lambda *a: SimpleNamespace(directory=tmp_path))
    monkeypatch.setattr(drive.Config, "load", lambda *a: SimpleNamespace(n_layers=40))
    seen = []

    class Stop(Exception):
        pass

    def preflight(*args, **kwargs):
        seen.append(kwargs)
        raise Stop()

    monkeypatch.setattr(support, "retained_store_preflight", preflight)
    with pytest.raises(Stop):
        drive.build_decode_model(
            tmp_path,
            tmp_path,
            None,
            ffn_backend="streaming",
            page_store_root=tmp_path,
            retain_source_pages=True,
            source_cache_mode="full",
            source_headroom_bytes=12 * 1024**3,
        )
    assert seen[0]["headroom_bytes"] == 12 * 1024**3
