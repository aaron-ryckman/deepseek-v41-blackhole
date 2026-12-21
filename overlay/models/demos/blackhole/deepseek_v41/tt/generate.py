"""Greedy and teacher-forced evaluation over a resettable, dump-free live drive."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import time


@dataclass(frozen=True)
class Pin:
    name: str
    prompt_ids: tuple
    reference_ids: tuple
    sha256: str
    eos_step: int | None = None
    reference_top5: tuple = ()


def load_pins(directory, summary=None):
    """Validate exported token pins against their optional full reference run."""
    directory = Path(directory)
    source = json.loads(Path(summary).read_text()) if summary else None
    cases = {case["name"]: case for case in source["prompts"]} if source else {}
    pins = []
    for path in sorted(directory.glob("*.json")):
        raw = path.read_bytes()
        data = json.loads(raw)
        name = data["name"]
        if name != path.stem or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            raise ValueError("Pin name must match its safe artifact filename")
        prompt, tokens = data["prompt_token_ids"], data["token_ids"]
        if not isinstance(prompt, list) or not prompt or not isinstance(tokens, list):
            raise ValueError("Pins require a nonempty prompt and generated token list")
        if any(type(token) is not int or token < 0 for token in prompt + tokens):
            raise ValueError("Pin token IDs must be nonnegative integers")
        top = data["logits_top5"]
        if len(top) != len(tokens):
            raise ValueError("Pin top-five rows must align with generated IDs")
        for token, row in zip(tokens, top):
            if not row["ids"] or row["ids"][0] != token or len(row["ids"]) != len(row["values"]):
                raise ValueError("Reference greedy token differs from its top-five row")
            if not all(math.isfinite(value) for value in row["values"]):
                raise ValueError("Nonfinite reference top-five logit")
        eos_step = None
        if source:
            case = cases[name]
            if case["prompt_ids"] != prompt or case["generated_ids"] != tokens:
                raise ValueError("Reference summary and pin token streams differ")
            eos_step = case.get("first_eos_step")
            if eos_step is not None and eos_step != len(tokens):
                raise ValueError("Reference EOS must follow the exported content tokens")
        pins.append(
            Pin(
                name,
                tuple(prompt),
                tuple(tokens),
                hashlib.sha256(raw).hexdigest(),
                eos_step,
                tuple((tuple(row["ids"]), tuple(row["values"])) for row in top),
            )
        )
    if not pins:
        raise ValueError("No token pins found")
    if len({pin.name for pin in pins}) != len(pins):
        raise ValueError("Duplicate pin name")
    metadata = source.get("metadata", {}) if source else {}
    return pins, {key: metadata.get(key) for key in ("kernels", "weight_transform", "checkpoint_identity")}


def _vector(logits):
    if hasattr(logits, "detach"):
        if math.prod(tuple(logits.shape)[:-1]) != 1:
            raise ValueError("Expected exactly one vocabulary row")
        result = logits.detach().float().reshape(-1)
        if not bool(result.isfinite().all()) or not result.numel():
            raise ValueError("Live generation refuses nonfinite or empty logits")
        return result
    result = logits
    while isinstance(result, (tuple, list)) and len(result) == 1 and isinstance(result[0], (tuple, list)):
        result = result[0]
    if (
        not isinstance(result, (tuple, list))
        or not result
        or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in result)
    ):
        raise ValueError("Expected finite vocabulary logits")
    return result


def argmax(logits):
    values = _vector(logits)
    return int(values.argmax()) if hasattr(values, "argmax") else max(range(len(values)), key=values.__getitem__)


def reference_kld(actual, reference):
    """Full-vocabulary D_KL(reference || actual); top-five logits are insufficient."""
    actual, reference = _vector(actual), _vector(reference)
    if len(actual) != len(reference):
        raise ValueError("Reference and live vocabulary sizes differ")
    if hasattr(actual, "log_softmax"):
        import torch

        actual = actual.double()
        reference = torch.as_tensor(reference, dtype=torch.float64)
        lp, lq = reference.log_softmax(-1), actual.log_softmax(-1)
        return float((lp.exp() * (lp - lq)).sum())

    def logsumexp(values):
        maximum = max(values)
        return maximum + math.log(sum(math.exp(value - maximum) for value in values))

    pz, qz = logsumexp(reference), logsumexp(actual)
    return sum(math.exp(p - pz) * ((p - pz) - (q - qz)) for p, q in zip(reference, actual))


def verify_reference_logits(pin, step, reference):
    """Reject a full-vector source with a different precision/reference contract."""
    if step >= len(pin.reference_top5):
        return
    values = _vector(reference)
    ids, expected = pin.reference_top5[step]
    if hasattr(values, "topk"):
        found, order = values.topk(len(ids))
        found, order = found.tolist(), order.tolist()
    else:
        order = sorted(range(len(values)), key=values.__getitem__, reverse=True)[: len(ids)]
        found = [values[index] for index in order]
    if tuple(order) != ids or any(not math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-4) for a, b in zip(found, expected)):
        raise ValueError("Full reference logits differ from the pin's top-five precision contract")


class FullReferenceLogits:
    def __init__(self, directory):
        self.directory = Path(directory)

    def __call__(self, name, step):
        path = self.directory / name / f"step-{step:03d}.pt"
        if not path.is_file():
            return None
        import torch

        return torch.load(path, map_location="cpu", weights_only=True)


def compare_tokens(actual, expected):
    divergence = next((index for index, (a, b) in enumerate(zip(actual, expected)) if a != b), None)
    if divergence is None and len(actual) != len(expected):
        divergence = min(len(actual), len(expected))
    matches = sum(a == b for a, b in zip(actual, expected))
    return dict(
        first_divergence_index=divergence,
        top1_matches=matches,
        reference_tokens=len(expected),
        top1_agreement=matches / len(expected) if expected else None,
        exact_sequence=tuple(actual) == tuple(expected),
        generated_tokens=len(actual),
    )


class GenerationPaused(Exception):
    """A complete model step has a durable continuation snapshot."""


class LiveGenerationRunner:
    """One-row prefill and greedy decode; no reference tensors enter the drive."""

    def __init__(self, drive, *, eos_token_id=None, reference_logits=None, progress=None):
        if getattr(drive, "live_generation_ready", False) is not True:
            raise RuntimeError("Pins require streaming MoE and a real live compressed state")
        for name in ("reset_sequence", "prepare_live", "eager", "read"):
            if not callable(getattr(drive, name, None)):
                raise TypeError(f"Live drive lacks {name}")
        self.drive, self.eos = drive, eos_token_id
        self.reference_logits, self.progress = reference_logits, progress

    def _step(self, token, position, read=True):
        stream = self.drive.prepare_live(token, position)
        output = self.drive.eager(stream)
        return self.drive.read(output) if read else None

    def run(self, pin, *, max_new_tokens=None, mode="free-run", continuation=None, pause=None, checkpoint=None):
        max_new_tokens = len(pin.reference_ids) if max_new_tokens is None else max_new_tokens
        if mode not in ("free-run", "teacher-forced") or max_new_tokens < 1:
            raise ValueError("Expected a generation mode and positive token limit")
        state = continuation
        if state is None:
            self.drive.reset_sequence()
            state = dict(
                prefill_cursor=0,
                logits=None,
                generated=[],
                predictions=[],
                rows=[],
                prefix_aligned=True,
                eos_step=None,
                pending_token=None,
                prefill_seconds=0.0,
                decode_seconds=0.0,
            )
        state = dict(state)
        generated, predictions, rows = state["generated"], state["predictions"], state["rows"]
        prefix_aligned, eos_step = state["prefix_aligned"], state["eos_step"]
        logits = state["logits"]
        started = time.perf_counter()
        budget = max_new_tokens
        if mode == "teacher-forced":
            budget = min(budget, len(pin.reference_ids) + (pin.eos_step is not None))
        prefill_seconds, decode_seconds = state["prefill_seconds"], state["decode_seconds"]

        def boundary():
            if pause is not None and pause():
                if checkpoint is None:
                    raise ValueError("A pause requires a durable checkpoint callback")
                state.update(
                    logits=logits,
                    prefix_aligned=prefix_aligned,
                    eos_step=eos_step,
                    prefill_seconds=prefill_seconds,
                    decode_seconds=decode_seconds,
                )
                checkpoint(state)
                raise GenerationPaused("Token-boundary continuation saved")

        for position in range(state["prefill_cursor"], len(pin.prompt_ids)):
            step_started = time.perf_counter()
            logits = self._step(pin.prompt_ids[position], position, read=True)
            prefill_seconds += time.perf_counter() - step_started
            state["prefill_cursor"] = position + 1
            if self.progress:
                self.progress(dict(name=pin.name, mode=mode, phase="prefill", position=position))
            boundary()
        while len(predictions) < budget:
            if state["pending_token"] is not None:
                step_started = time.perf_counter()
                logits = self._step(state["pending_token"], len(pin.prompt_ids) + len(predictions) - 1)
                state["pending_token"] = None
                decode_seconds += time.perf_counter() - step_started
                boundary()
            step = len(predictions)
            token = argmax(logits)
            expected = (
                pin.reference_ids[step] if step < len(pin.reference_ids) else self.eos if pin.eos_step == step else None
            )
            row = dict(
                step=step,
                argmax=token,
                reference_argmax=expected,
                token_equal=token == expected if expected is not None else None,
                reference_to_actual_kld=None,
                kld_context=None,
            )
            if mode == "teacher-forced" or prefix_aligned:
                reference = self.reference_logits(pin.name, step) if self.reference_logits else None
                if reference is not None and expected is not None:
                    if argmax(reference) != expected:
                        raise ValueError("Full reference logits do not match pinned greedy token")
                    verify_reference_logits(pin, step, reference)
                    row["reference_to_actual_kld"] = reference_kld(logits, reference)
                    row["kld_context"] = "teacher-forced" if mode == "teacher-forced" else "matching-free-run-prefix"
                else:
                    row["kld_unavailable_reason"] = "full-reference-logits-unavailable"
            else:
                row["kld_unavailable_reason"] = "free-run-context-diverged"
            rows.append(row)
            predictions.append(token)
            if self.progress:
                self.progress(dict(name=pin.name, mode=mode, phase="decode", **row))
            if mode == "free-run" and self.eos is not None and token == self.eos:
                eos_step = step
                break
            generated.append(token)
            prefix_aligned = prefix_aligned and token == expected
            if step + 1 == budget:
                break
            state["pending_token"] = pin.reference_ids[step] if mode == "teacher-forced" else token
        content = predictions[: min(len(pin.reference_ids), max_new_tokens)] if mode == "teacher-forced" else generated
        expected_content = pin.reference_ids[:max_new_tokens]
        metrics = compare_tokens(content, expected_content)
        klds = [row["reference_to_actual_kld"] for row in rows if row["reference_to_actual_kld"] is not None]
        return dict(
            name=pin.name,
            pin_sha256=pin.sha256,
            mode=mode,
            generated_ids=generated,
            predicted_ids=predictions,
            steps=rows,
            **metrics,
            prompt_tokens=len(pin.prompt_ids),
            prediction_steps=len(predictions),
            reference_eos_step=pin.eos_step,
            actual_eos_step=eos_step,
            termination_equal=(
                (eos_step == pin.eos_step)
                if mode == "free-run"
                and (eos_step is not None or pin.eos_step is None or max_new_tokens > pin.eos_step)
                else None
            ),
            full_reference_content_horizon=max_new_tokens >= len(pin.reference_ids),
            reference_eos_prediction_evaluated=(
                pin.eos_step is not None and (max_new_tokens > pin.eos_step or eos_step is not None)
            ),
            mean_reference_to_actual_kld=sum(klds) / len(klds) if klds else None,
            kld_steps=len(klds),
            prefill_seconds=prefill_seconds,
            decode_seconds=decode_seconds,
            total_seconds=prefill_seconds + decode_seconds,
            prefill_style="one-row-decode",
            ffn="streaming-live-paging",
            compressed_state="live-host-from-device",
            dumps_used=False,
        )
