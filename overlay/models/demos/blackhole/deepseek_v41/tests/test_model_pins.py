"""Generation feed, reset, reference fidelity and durable-result contracts."""

import json
import math

import pytest

from models.demos.blackhole.deepseek_v41.tt.generate import (
    LiveGenerationRunner,
    Pin,
    compare_tokens,
    load_pins,
    reference_kld,
    verify_reference_logits,
)


class FakeDrive:
    live_generation_ready = True

    def __init__(self, function=None):
        self.sequences = []
        self.function = function or (
            lambda token, position: [4.0 if index == {8: 2, 2: 3, 3: 0}.get(token, 0) else 0.0 for index in range(4)]
        )

    def reset_sequence(self):
        self.sequences.append([])

    def prepare_live(self, token, position):
        assert position == len(self.sequences[-1])
        self.sequences[-1].append((token, position))
        return token, position

    def eager(self, stream):
        return self.function(*stream)

    def read(self, logits):
        return logits


def reference(name, step):
    return [0.0, 4.0, 0.0, 0.0]


def test_free_run_feeds_own_argmax_after_divergence_and_stops_kld_context():
    drive = FakeDrive()
    result = LiveGenerationRunner(drive, reference_logits=reference).run(Pin("case", (9, 8), (1, 1, 1), "digest"))
    assert drive.sequences == [[(9, 0), (8, 1), (2, 2), (3, 3)]]
    assert result["generated_ids"] == [2, 3, 0]
    assert result["first_divergence_index"] == 0
    assert result["top1_agreement"] == 0
    assert result["kld_steps"] == 1
    assert result["steps"][0]["kld_context"] == "matching-free-run-prefix"
    assert result["steps"][1]["kld_unavailable_reason"] == "free-run-context-diverged"
    assert result["dumps_used"] is False


def test_teacher_forcing_feeds_reference_and_compares_all_steps_despite_model_eos():
    drive = FakeDrive()
    result = LiveGenerationRunner(drive, eos_token_id=0, reference_logits=reference).run(
        Pin("case", (9, 8), (1, 1, 1), "digest"), mode="teacher-forced"
    )
    assert drive.sequences == [[(9, 0), (8, 1), (1, 2), (1, 3)]]
    assert result["predicted_ids"] == [2, 0, 0]
    assert result["kld_steps"] == 3
    assert all(row["kld_context"] == "teacher-forced" for row in result["steps"])


def test_each_prompt_resets_sequence_and_prefill_positions():
    drive = FakeDrive()
    runner = LiveGenerationRunner(drive)
    pin = Pin("case", (9, 8), (1, 1), "digest")
    runner.run(pin)
    runner.run(pin)
    assert len(drive.sequences) == 2
    assert drive.sequences[0] == drive.sequences[1]


def test_eos_policy_distinguishes_early_stop_from_unmeasured_boundary():
    early = FakeDrive(lambda token, position: [0, 0, 0, 5])
    result = LiveGenerationRunner(early, eos_token_id=3).run(Pin("case", (8,), (1, 2), "digest", eos_step=2))
    assert result["generated_ids"] == []
    assert result["actual_eos_step"] == 0
    assert result["first_divergence_index"] == 0
    assert result["termination_equal"] is False
    boundary = FakeDrive(lambda token, position: [0, 5, 0, 0])
    result = LiveGenerationRunner(boundary, eos_token_id=3).run(Pin("case", (8,), (1,), "digest", eos_step=1))
    assert result["generated_ids"] == [1]
    assert result["termination_equal"] is None
    assert result["reference_eos_prediction_evaluated"] is False
    assert result["full_reference_content_horizon"] is True


def test_kld_is_full_distribution_reference_to_actual_and_shift_invariant():
    expected = 0.5 * math.log(4 / 3)
    assert reference_kld([math.log(3), 0], [0, 0]) == pytest.approx(expected)
    assert reference_kld([1000 + math.log(3), 1000], [0, 0]) == pytest.approx(expected)
    with pytest.raises(ValueError, match="vocabulary"):
        reference_kld([1, 2], [1, 2, 3])
    with pytest.raises(ValueError):
        reference_kld([math.inf, 2], [1, 2])


def test_generation_rejects_scaffolding_and_nonfinite_model_output():
    drive = FakeDrive()
    drive.live_generation_ready = False
    with pytest.raises(RuntimeError, match="live compressed"):
        LiveGenerationRunner(drive)
    bad = FakeDrive(lambda token, position: [math.inf, 0])
    with pytest.raises(ValueError, match="finite"):
        LiveGenerationRunner(bad).run(Pin("case", (8,), (1,), "digest"))


def test_progress_preserves_previous_prediction_when_later_step_fails():
    events = []

    def fail_later(token, position):
        if position == 1:
            raise RuntimeError("model step failed")
        return [0, 0, 4, 0]

    drive = FakeDrive(fail_later)
    with pytest.raises(RuntimeError, match="step failed"):
        LiveGenerationRunner(drive, progress=events.append).run(Pin("case", (8,), (1, 1), "digest"))
    decoded = [event for event in events if event["phase"] == "decode"]
    assert len(decoded) == 1 and decoded[0]["argmax"] == 2


def test_pin_loader_checks_summary_alignment_and_full_logit_fidelity(tmp_path):
    pins = tmp_path / "pins"
    pins.mkdir()
    data = dict(
        name="case", prompt_token_ids=[8], token_ids=[1], logits_top5=[dict(ids=[1, 0, 2], values=[4.0, 0.0, -1.0])]
    )
    (pins / "case.json").write_text(json.dumps(data))
    summary = tmp_path / "reference.json"
    source = dict(
        metadata=dict(kernels="fast", weight_transform="exact"),
        prompts=[dict(name="case", prompt_ids=[8], generated_ids=[1], first_eos_step=1)],
    )
    summary.write_text(json.dumps(source))
    cases, metadata = load_pins(pins, summary)
    assert cases[0].eos_step == 1
    assert metadata["checkpoint_identity"] is None
    verify_reference_logits(cases[0], 0, [0, 4, -1])
    with pytest.raises(ValueError, match="precision contract"):
        verify_reference_logits(cases[0], 0, [0, 5, -1])
    source["prompts"][0]["generated_ids"] = [2]
    summary.write_text(json.dumps(source))
    with pytest.raises(ValueError, match="streams differ"):
        load_pins(pins, summary)


def test_truncated_or_extra_generation_is_visible_even_with_matching_prefix():
    short = compare_tokens([1], [1, 2])
    assert short["top1_agreement"] == 0.5 and short["first_divergence_index"] == 1
    extra = compare_tokens([1, 2, 3], [1, 2])
    assert extra["top1_agreement"] == 1 and extra["exact_sequence"] is False
    assert extra["first_divergence_index"] == 2


def test_split_generation_restores_recurrent_state_without_replaying_prefix(tmp_path):
    import copy
    from models.demos.blackhole.deepseek_v41.tt.generate import GenerationPaused
    from models.demos.blackhole.deepseek_v41.tt.generation_state import read_checkpoint, write_checkpoint

    class StatefulDrive(FakeDrive):
        def reset_sequence(self):
            super().reset_sequence()
            self.accumulator = 7
            self.next_position = 0
            self.partial = []

        def eager(self, stream):
            token, position = stream
            self.accumulator = (self.accumulator * 3 + token + position) % 17
            self.partial.append(self.accumulator)
            self.next_position += 1
            chosen = self.accumulator % 4
            return [float(index == chosen) for index in range(4)]

    pin = Pin("split", (8, 6, 9), (1, 1, 1, 1), "digest")
    expected_drive = StatefulDrive()
    expected = LiveGenerationRunner(expected_drive).run(pin)
    drive, continuation = StatefulDrive(), None
    seen = []
    for _ in range(10):
        start = getattr(drive, "next_position", 0)

        def save(generation):
            model = dict(
                next_position=drive.next_position,
                accumulator=drive.accumulator,
                partial=copy.deepcopy(drive.partial),
                sequence=copy.deepcopy(drive.sequences[-1]),
            )
            write_checkpoint(tmp_path, {"identity": "test"}, generation, model)

        try:
            result = LiveGenerationRunner(drive).run(
                pin, continuation=continuation, pause=lambda: drive.next_position > start, checkpoint=save
            )
            break
        except GenerationPaused:
            saved, _ = read_checkpoint(tmp_path, {"identity": "test"})
            seen.append(saved["model"]["next_position"])
            continuation = saved["generation"]
            drive = StatefulDrive()
            drive.reset_sequence()
            drive.next_position = saved["model"]["next_position"]
            drive.accumulator = saved["model"]["accumulator"]
            drive.partial = saved["model"]["partial"]
            drive.sequences[-1] = saved["model"]["sequence"]
    else:
        pytest.fail("Continuation made no completion progress")
    assert seen == list(range(1, 7))
    assert result["predicted_ids"] == expected["predicted_ids"]
    assert result["steps"] == expected["steps"]
    assert drive.partial == expected_drive.partial
    assert drive.sequences[-1] == expected_drive.sequences[-1]


def test_sequence_checkpoint_rejects_corruption_and_provenance_mismatch(tmp_path):
    from models.demos.blackhole.deepseek_v41.tt.generation_state import read_checkpoint, write_checkpoint
    import torch

    metadata = write_checkpoint(
        tmp_path,
        {"version": "one"},
        {"logits": torch.arange(7)},
        {"next_position": 3, "partial": torch.tensor([1.25, -2.5])},
    )
    with pytest.raises(ValueError, match="provenance"):
        read_checkpoint(tmp_path, {"version": "two"})
    payload = tmp_path / metadata["payload"]
    payload.write_bytes(payload.read_bytes()[:-9])
    with pytest.raises(ValueError, match="digest"):
        read_checkpoint(tmp_path, {"version": "one"})
