"""Literal-content defaults, environment overrides and argument parsing."""

import pytest

from .template import literal_content_enabled

# The five strings a source file can hold. Their added-vocabulary ids are the
# control tokens the whole-string encode would emit inside that file.


def test_literal_content_flag_and_parser(monkeypatch):
    from .main import parser

    monkeypatch.delenv("QWEN38_DS41_LITERAL_CONTENT", raising=False)
    assert literal_content_enabled(None) is True
    assert literal_content_enabled("") is True
    assert literal_content_enabled("on") is True
    assert literal_content_enabled("off") is False
    assert literal_content_enabled(True) is True
    assert literal_content_enabled(False) is False
    with pytest.raises(ValueError):
        literal_content_enabled("maybe")
    monkeypatch.setenv("QWEN38_DS41_LITERAL_CONTENT", "off")
    assert literal_content_enabled(None) is False
    assert literal_content_enabled("on") is True
    monkeypatch.setenv("QWEN38_DS41_LITERAL_CONTENT", "on")
    assert literal_content_enabled("off") is False
    monkeypatch.setenv("QWEN38_DS41_LITERAL_CONTENT", "maybe")
    with pytest.raises(ValueError):
        literal_content_enabled(None)

    base = ["--checkpoint", "checkpoint", "--cache-root", "cache"]
    assert parser().parse_args(base).literal_content is None
    assert parser().parse_args(base + ["--literal-content", "off"]).literal_content == "off"
    assert parser().parse_args(base + ["--literal-content", "on"]).literal_content == "on"
    with pytest.raises(SystemExit):
        parser().parse_args(base + ["--literal-content", "maybe"])
