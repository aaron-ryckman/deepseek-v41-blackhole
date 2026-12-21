"""Public zero-stall selection remains explicit and preserves exact mode."""

import argparse

import pytest

from models.demos.blackhole.deepseek_v41.tools.run_live_pins import add_model_options, model_options


def test_zero_stall_is_opt_in_and_queue_is_explicit():
    parser = argparse.ArgumentParser()
    add_model_options(parser)
    exact = model_options(parser.parse_args(["--bias", "0"]))
    assert exact["zero_stall"] is False
    assert exact["residency_bias"] == 0
    assert exact["zero_stall_publication_mode"] == "boundary"
    rolling = model_options(parser.parse_args(["--zero-stall"]))
    assert rolling["zero_stall_publication_mode"] == "rolling" and rolling["zero_stall_pager_queue"] == 1
    with pytest.raises(ValueError, match="Rolling publication requires zero-stall mode and CQ1"):
        model_options(parser.parse_args(["--zero-stall", "--zero-stall-pager-queue", "0"]))
    selected = model_options(
        parser.parse_args(["--zero-stall", "--zero-stall-publication-mode", "boundary", "--zero-stall-pager-queue", "0"])
    )
    assert selected["zero_stall"] is True
    assert selected["zero_stall_publication_mode"] == "boundary"
    assert selected["zero_stall_pager_queue"] == 0
    with pytest.raises(SystemExit):
        parser.parse_args(["--zero-stall-pager-queue", "2"])


def test_batch_publication_requires_explicit_zero_stall():
    parser = argparse.ArgumentParser()
    add_model_options(parser)
    assert model_options(parser.parse_args([]))["zero_stall_batch_publication"] is False
    selected = model_options(parser.parse_args(["--zero-stall", "--zero-stall-batch-publication"]))
    assert selected["zero_stall_batch_publication"] is True
    with pytest.raises(ValueError, match="requires zero-stall"):
        model_options(parser.parse_args(["--zero-stall-batch-publication"]))
