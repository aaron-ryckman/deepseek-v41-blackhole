"""Validate transfer policy before native admission."""

import argparse

import pytest

from models.demos.blackhole.deepseek_v41.tools.run_live_pins import add_model_options, model_options
from models.demos.blackhole.deepseek_v41.tt.dma_safety import validate_transfer_policy


def test_parser_default_and_regions_control_dma_treatment():
    parser = argparse.ArgumentParser()
    add_model_options(parser)
    assert model_options(parser.parse_args([]))["expert_transfer"] == "cq"
    for transfer in ("cq", "dma"):
        values = model_options(parser.parse_args(["--expert-transfer", transfer, "--table-publication", "regions"]))
        assert values["expert_transfer"] == transfer and values["table_publication"] == "regions"
        validate_transfer_policy(transfer, "regions")
    for transfer, publication in (("unknown", "ttnn"), ("cq", "unknown")):
        with pytest.raises(ValueError):
            validate_transfer_policy(transfer, publication)


def test_dma_serving_rejects_unbounded_or_oversized_source_before_native_admission():
    from models.demos.blackhole.deepseek_v41.tt.dma_safety import validate_serving_transfer

    for mode, budget, retain in (
        ("auto", 128 * 1024**3, None),
        ("full", 128 * 1024**3, True),
        ("bounded", 0, False),
        ("bounded", 129 * 1024**3, False),
        ("bounded", 128 * 1024**3, True),
    ):
        with pytest.raises(ValueError, match="explicit bounded"):
            validate_serving_transfer("dma", "regions", mode, budget, retain)
    validate_serving_transfer("dma", "regions", "bounded", 128 * 1024**3, False)
    validate_serving_transfer("cq", "ttnn", "auto", 128 * 1024**3, None)


def test_missing_dma_capability_fails_before_report_open(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from models.demos.blackhole.deepseek_v41.tt import dma_safety

    monkeypatch.setattr(dma_safety, "configure_dma_abort_report", lambda *a: pytest.fail("report opened"))
    with pytest.raises(RuntimeError, match="qualified native"):
        dma_safety.admit_transfer_runtime("dma", "regions", SimpleNamespace(), tmp_path / "abort")
