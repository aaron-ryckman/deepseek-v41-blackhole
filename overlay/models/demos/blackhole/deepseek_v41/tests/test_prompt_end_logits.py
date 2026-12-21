"""Host-only prompt-end recording contracts; no device or weight loads."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.deepseek_v41.server.speculative_engine import DSparkDeviceEngine


def test_recording_keeps_the_last_consumed_row_and_chains_the_existing_log():
    logged = []
    plan = object()
    base = SimpleNamespace(trace=SimpleNamespace(_prefill_plan=lambda: plan))
    base.prefill_log = lambda *entry: logged.append(entry)
    original = base.prefill_log

    def prefill(tokens, *, on_event):
        assert tokens == [1, 2, 3]
        assert on_event == "callback"
        base.prefill_log(0, 2, {"pass": 1})
        base.prefill_log(2, 1, {"pass": 2})
        base.prefill_log(3, 0, {"end": True})

    base.prefill = prefill
    owner = SimpleNamespace(base=base)
    DSparkDeviceEngine._prefill_recording(owner, [1, 2, 3], "callback")
    assert owner._end_row == (plan, 0)
    assert base.prefill_log is original
    assert logged == [(0, 2, {"pass": 1}), (2, 1, {"pass": 2}), (3, 0, {"end": True})]


def test_recording_restores_existing_log_on_failure():
    def fail(*args, **kwargs):
        raise ValueError("cancel")

    prior = object()
    base = SimpleNamespace(prefill_log=prior, prefill=fail)
    with pytest.raises(ValueError, match="cancel"):
        DSparkDeviceEngine._prefill_recording(SimpleNamespace(base=base), [1], None)
    assert base.prefill_log is prior


def test_prompt_end_writes_only_the_requested_row_as_raw_float32(tmp_path, capsys):
    logits = torch.arange(80, dtype=torch.float32).reshape(2, 40)
    owner = SimpleNamespace(
        _end_row=(SimpleNamespace(row_logits=lambda: logits), 1),
        _end_count=0,
        end_logits_dir=tmp_path,
        base=SimpleNamespace(position=7, prediction=39),
        vocab_size=40,
    )
    DSparkDeviceEngine._save_end_logits(owner)
    path, = tmp_path.glob("*.f32")
    assert path.read_bytes() == logits[1].numpy().astype("<f4").tobytes()
    assert np.fromfile(path, dtype="<f4").shape == (40,)
    assert owner._end_row is None and owner._end_count == 1
    assert '"position": 7' in capsys.readouterr().out
