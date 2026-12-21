# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Request validation and response counters from the tt-metal chat server.

Keep the CPU portion of ttnn/sampling.py and tools/qwen38_sampling_step.py
independent of Qwen device kernels. DeepSeek uses the request generator
and parameters with its own candidate sampler and speculative decoder.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from numbers import Real
from typing import TYPE_CHECKING, Any, Callable, Mapping

import torch

if TYPE_CHECKING:
    from ..ttnn.sampling import Qwen38CandidateSample


# Bounds from the pinned tt-metal ttnn/embedding.py.
VOCAB_SIZE = 248_320
SAMPLING_CANDIDATES_PER_DEVICE = 32
MAX_SEED = (1 << 63) - 1
# The candidate row's per-shard k; a request's top_k above it is refused (never a silent fallback).
CANDIDATE_TOP_K_LIMIT = SAMPLING_CANDIDATES_PER_DEVICE
MAX_TOP_LOGPROBS = 20


class Qwen38SamplingProfile(str, Enum):
    """Inspectable parameter source for one sampling request."""

    THINKING = "thinking"
    NON_THINKING = "non_thinking"
    GREEDY = "greedy"
    CUSTOM = "custom"


@dataclass(frozen=True)
class Qwen38SamplingParameters:
    """One deterministic host-sampling policy.

    Use :meth:`official_thinking` or :meth:`official_non_thinking` for the
    released model-card defaults.  ``custom`` is explicit so a caller cannot
    accidentally report modified parameters as an official profile.
    """

    temperature: float
    top_p: float
    top_k: int
    presence_penalty: float
    seed: int
    profile: Qwen38SamplingProfile = Qwen38SamplingProfile.CUSTOM
    min_p: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0

    def __post_init__(self) -> None:
        temperature = _finite_real(self.temperature, label="temperature")
        top_p = _finite_real(self.top_p, label="top_p")
        presence_penalty = _finite_real(self.presence_penalty, label="presence_penalty")
        min_p = _finite_real(self.min_p, label="min_p")
        frequency_penalty = _finite_real(self.frequency_penalty, label="frequency_penalty")
        repetition_penalty = _finite_real(self.repetition_penalty, label="repetition_penalty")
        if temperature < 0:
            raise ValueError(f"temperature must be nonnegative, got {temperature}")
        if not 0 < top_p <= 1:
            raise ValueError(f"top_p must be in (0,1], got {top_p}")
        if isinstance(self.top_k, bool) or not isinstance(self.top_k, int) or not 0 <= self.top_k <= VOCAB_SIZE:
            raise ValueError(f"top_k must be an integer in [0,{VOCAB_SIZE}], got {self.top_k!r}")
        if not -2 <= presence_penalty <= 2:
            raise ValueError(f"presence_penalty must be in [-2,2], got {presence_penalty}")
        if not 0 <= min_p <= 1:
            raise ValueError(f"min_p must be in [0,1], got {min_p}")
        if not -2 <= frequency_penalty <= 2:
            raise ValueError(f"frequency_penalty must be in [-2,2], got {frequency_penalty}")
        if repetition_penalty <= 0:
            raise ValueError(f"repetition_penalty must be positive, got {repetition_penalty}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or not 0 <= self.seed <= MAX_SEED:
            raise ValueError(f"seed must be an integer in [0,{MAX_SEED}], got {self.seed!r}")
        if not isinstance(self.profile, Qwen38SamplingProfile):
            raise TypeError("profile must be a Qwen38SamplingProfile")
        object.__setattr__(self, "temperature", temperature)
        object.__setattr__(self, "top_p", top_p)
        object.__setattr__(self, "presence_penalty", presence_penalty)
        object.__setattr__(self, "min_p", min_p)
        object.__setattr__(self, "frequency_penalty", frequency_penalty)
        object.__setattr__(self, "repetition_penalty", repetition_penalty)

        expected: tuple[float, float, int, float] | None
        if self.profile is Qwen38SamplingProfile.THINKING:
            expected = (1.0, 0.95, 20, 0.0)
        elif self.profile is Qwen38SamplingProfile.NON_THINKING:
            expected = (0.7, 0.8, 20, 1.5)
        elif self.profile is Qwen38SamplingProfile.GREEDY:
            expected = (0.0, 1.0, 0, 0.0)
        else:
            expected = None
        actual = (temperature, top_p, self.top_k, presence_penalty)
        if expected is not None and (
            actual != expected or (min_p, frequency_penalty, repetition_penalty) != (0.0, 0.0, 1.0)
        ):
            raise ValueError(
                f"{self.profile.value} profile requires {expected} and no min_p/frequency/repetition, got {actual}"
            )

    @property
    def penalizes(self) -> bool:
        return self.presence_penalty != 0 or self.frequency_penalty != 0 or self.repetition_penalty != 1

    @property
    def raises_logits(self) -> bool:
        """A penalty that can lift a token: the candidate guard cannot bound unread tokens then."""

        return self.presence_penalty < 0 or self.frequency_penalty < 0 or self.repetition_penalty < 1

    @classmethod
    def official_thinking(cls, *, seed: int) -> "Qwen38SamplingParameters":
        return cls(
            temperature=1.0,
            top_p=0.95,
            top_k=20,
            presence_penalty=0.0,
            seed=seed,
            profile=Qwen38SamplingProfile.THINKING,
        )

    @classmethod
    def official_non_thinking(cls, *, seed: int) -> "Qwen38SamplingParameters":
        return cls(
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            presence_penalty=1.5,
            seed=seed,
            profile=Qwen38SamplingProfile.NON_THINKING,
        )

    @classmethod
    def greedy(cls) -> "Qwen38SamplingParameters":
        return cls(
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            presence_penalty=0.0,
            seed=0,
            profile=Qwen38SamplingProfile.GREEDY,
        )


def _finite_real(value: Real, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{label} must be a finite real number, got {value!r}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return result


_MASK64 = (1 << 64) - 1
UNIFORM_BITS = 24  # u = n * 2**-24: exact in fp32, the draw the device sampler consumes


class UniformStream:
    """splitmix64 per request: ``state += gamma; z = mix(state); u = (z >> 40) * 2**-24`` (exact in fp32).

    The draw of the device sampler (``ttnn/device_sampler.py``), written to the device once per step; given to the
    host samplers in place of a ``torch.Generator`` it makes a host fallback step continue the same sequence.
    Reproducible from any language: ten lines of 64-bit integer arithmetic.
    """

    def __init__(self, seed: int) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= _MASK64:
            raise ValueError(f"seed must be an integer in [0, 2**64), got {seed!r}")
        self.seed = seed
        self.state = seed
        self.draws = 0

    def initial_seed(self) -> int:
        return self.seed

    def next_bits(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & _MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
        z ^= z >> 31
        self.draws += 1
        return z >> (64 - UNIFORM_BITS)

    def next_uniform(self) -> float:
        """The next draw in [0, 1) as a float fp32 holds exactly."""

        return self.next_bits() / float(1 << UNIFORM_BITS)


SAMPLING_REQUEST_FIELDS = (
    "temperature",
    "greedy",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "seed",
    "logprobs",
    "top_logprobs",
    "n",
)
_PROFILE_FIELDS = (
    "temperature",
    "top_p",
    "top_k",
    "presence_penalty",
    "min_p",
    "frequency_penalty",
    "repetition_penalty",
)


class Qwen38SamplingRequestError(ValueError):
    """A sampling field the server refuses with 400; the message starts with the field's name."""


def parameters_from_request(
    document: Mapping[str, Any], *, enable_thinking: bool, seed: int
) -> Qwen38SamplingParameters | None:
    """The request's sampling fields as one validated policy (the table in the module docstring); ``None`` = greedy.

    A request naming no sampling field, ``temperature 0`` and ``greedy: true`` take the greedy
    loop (``None``), so the default request is the bitwise greedy stream on a sampling server
    too; ``greedy`` with a positive temperature is a contradiction and refused.
    """

    def number(name: str, default: Real, *, integer: bool = False) -> Real:
        value = document.get(name)
        if value is None:
            return default
        if isinstance(value, bool) or not isinstance(value, Real) or (integer and not isinstance(value, int)):
            kind = "an integer" if integer else "a number"
            raise Qwen38SamplingRequestError(f"{name} must be {kind}, got {value!r}")
        return value

    if number("n", 1, integer=True) != 1:
        raise Qwen38SamplingRequestError("n must be 1: the server runs one traced chain")
    greedy = document.get("greedy", False)
    if type(greedy) is not bool:
        raise Qwen38SamplingRequestError(f"greedy must be a boolean, got {greedy!r}")
    temperature = number("temperature", None)
    if temperature is not None and temperature < 0:
        raise Qwen38SamplingRequestError(f"temperature must be nonnegative, got {temperature}")
    if greedy and temperature:
        raise Qwen38SamplingRequestError(f"greedy is true but temperature is {temperature}: greedy needs 0 or none")
    if greedy or (temperature is not None and temperature == 0):
        return None
    if all(document.get(name) is None for name in (*_PROFILE_FIELDS, "seed")):
        return None  # nothing asked for sampling: the greedy loop, whatever the server captured
    request_seed = number("seed", seed, integer=True)
    if not 0 <= request_seed <= MAX_SEED:
        raise Qwen38SamplingRequestError(f"seed must be in [0,{MAX_SEED}], got {request_seed}")
    profile = (
        Qwen38SamplingParameters.official_thinking(seed=request_seed)
        if enable_thinking
        else Qwen38SamplingParameters.official_non_thinking(seed=request_seed)
    )
    if temperature is None:
        if all(document.get(name) is None for name in _PROFILE_FIELDS):
            return profile  # a seed alone: the card profile, seeded
        defaults = {name: getattr(profile, name) for name in _PROFILE_FIELDS}
    else:
        defaults = {
            "temperature": temperature,
            "top_p": 1.0,
            "top_k": 20,
            "presence_penalty": 0.0,
            "min_p": 0.0,
            "frequency_penalty": 0.0,
            "repetition_penalty": 1.0,
        }
    fields = {name: number(name, default, integer=name == "top_k") for name, default in defaults.items()}
    if fields["top_k"] > CANDIDATE_TOP_K_LIMIT:
        raise Qwen38SamplingRequestError(f"top_k must be at most {CANDIDATE_TOP_K_LIMIT}, got {fields['top_k']}")
    try:
        return Qwen38SamplingParameters(seed=request_seed, **fields)
    except (TypeError, ValueError) as error:
        raise Qwen38SamplingRequestError(str(error)) from error


def logprobs_from_request(document: Mapping[str, Any]) -> tuple[bool, int]:
    """``(logprobs, top_logprobs)``: OpenAI's boolean and the 0..20 alternatives count."""

    logprobs = document.get("logprobs", False)
    if type(logprobs) is not bool:
        raise Qwen38SamplingRequestError("logprobs must be a boolean")
    top = document.get("top_logprobs", 0)
    if top is None:
        top = 0
    if isinstance(top, bool) or type(top) is not int or not 0 <= top <= MAX_TOP_LOGPROBS:
        raise Qwen38SamplingRequestError(f"top_logprobs must be an integer in [0,{MAX_TOP_LOGPROBS}], got {top!r}")
    if top and not logprobs:
        raise Qwen38SamplingRequestError("top_logprobs requires logprobs: true")
    return logprobs, top


def logprobs_content_item(
    sample: Qwen38CandidateSample | None, token_id: int, decode: Callable[[int], str]
) -> dict[str, Any]:
    """One ``choices[].logprobs.content[]`` item (OpenAI shape); a forced token (no sample) carries ``logprob`` null."""

    def item(token: int, logprob: float | None) -> dict[str, Any]:
        text = decode(token)
        return {"token": text, "logprob": logprob, "bytes": list(text.encode("utf-8"))}

    if sample is None:
        return {**item(token_id, None), "top_logprobs": []}
    document = item(sample.token_id, sample.logprob)
    document["top_logprobs"] = [item(token, logprob) for token, logprob in sample.top_logprobs]
    return document


@dataclass
class Qwen38SamplingStepClocks:
    """Per-token instants of the sampled loop (``clock_ns``) and its counters, for the period arm of the discriminator."""

    row_available_ns: list[int] = field(default_factory=list)  # the blocking row read returned
    token_available_ns: list[int] = field(default_factory=list)  # the host chose x_t
    head_enqueued_ns: list[int] = field(default_factory=list)
    tail_enqueued_ns: list[int] = field(default_factory=list)
    fallbacks: int = 0  # steps sampled over the full vocabulary (top_k 0, a boosting penalty, the guard)
    candidate_misses: int = 0  # sampled tokens outside the read candidate row (only a fallback can produce one)


ACCEPTANCE_HISTOGRAM_BINS = 10


@dataclass
class Qwen38SampledDraftingStats:
    """The pass loop's counters of one sampled request: passes decided on the host, drafts accepted, draws consumed,
    rows sampled over the full vocabulary (the candidate guard failed), tokens drawn from a rejection's residual,
    and the acceptance probabilities ``p_j(d_{j+1})`` of every row drawn on (the per-row log the measurement reads)."""

    passes: int = 0
    accepted_drafts: int = 0
    draws: int = 0
    fallbacks: int = 0
    resampled: int = 0
    guard_deviations: int = 0  # device-decided rows whose kept minimum did not clear the shard floor
    acceptance_probabilities: list[float] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        probabilities = self.acceptance_probabilities
        histogram = [0] * ACCEPTANCE_HISTOGRAM_BINS
        for probability in probabilities:
            histogram[min(int(probability * ACCEPTANCE_HISTOGRAM_BINS), ACCEPTANCE_HISTOGRAM_BINS - 1)] += 1
        return {
            "passes": self.passes,
            "accepted_drafts": self.accepted_drafts,
            "tokens_per_pass": None
            if not self.passes
            else round((self.passes + self.accepted_drafts) / self.passes, 4),
            "draws": self.draws,
            "fallbacks": self.fallbacks,
            "resampled": self.resampled,
            "guard_deviations": self.guard_deviations,
            "rows_drawn": len(probabilities),
            "acceptance_probability_mean": None
            if not probabilities
            else round(sum(probabilities) / len(probabilities), 4),
            "acceptance_probability_histogram": histogram,  # equal bins over [0, 1]; the last one holds 1.0
        }


@dataclass
class Qwen38SamplingRequest:
    """One sampled request: its policy, the generator its seed starts, the alternatives it wants, what it produced.

    ``samples`` is index-aligned with the completion's token ids; a token the thinking
    budget forced has no sample (``None``), and so has a token the MTP pass loop emitted.
    ``mtp_drafting`` is the pass loop's verdict on the request (``drafted``, or the refusal
    reason) once the session decided it; ``mtp`` its counters.
    """

    parameters: Qwen38SamplingParameters
    top_logprobs: int = 0
    logprobs: bool = False
    generator: torch.Generator = field(init=False, repr=False)
    samples: list[Qwen38CandidateSample | None] = field(default_factory=list)
    clocks: Qwen38SamplingStepClocks = field(default_factory=Qwen38SamplingStepClocks)
    # The device path (``generate_sampled_on_device``): its splitmix64 stream, the draws written (the ledger), how
    # many first tokens the host had to rewrite (a continuation whose row the previous request's policy chose).
    stream: UniformStream = field(init=False, repr=False)
    uniforms: list[float] = field(default_factory=list)
    first_token_rewrites: int = 0
    verified_steps: int = 0
    mtp_drafting: str | None = None
    mtp: Qwen38SampledDraftingStats = field(default_factory=Qwen38SampledDraftingStats)
    mtp_arithmetic: str | None = None  # the pass decisions' law realisation: host-fp32 or device-theta
    prompt_tokens: int = 0  # the device loop's history starts after these (set at its entry)

    def __post_init__(self) -> None:
        if not isinstance(self.parameters, Qwen38SamplingParameters) or self.parameters.temperature == 0:
            raise ValueError("a sampling request needs Qwen38SamplingParameters with temperature > 0")
        if isinstance(self.top_logprobs, bool) or type(self.top_logprobs) is not int:
            raise TypeError(f"top_logprobs must be an integer, got {self.top_logprobs!r}")
        if type(self.logprobs) is not bool:
            raise TypeError(f"logprobs must be a bool, got {self.logprobs!r}")
        self.generator = torch.Generator(device="cpu").manual_seed(self.parameters.seed)
        self.stream = UniformStream(self.parameters.seed)

    def as_dict(self) -> dict[str, Any]:
        """The response's ``qwen38.sampling`` object: the policy, its seed and the loop's counters."""

        return {
            **parameters_as_dict(self.parameters),
            "fallbacks": self.clocks.fallbacks,
            "candidate_misses": self.clocks.candidate_misses,
            # The reported logprobs are normalised over the read candidates, not the vocabulary (the row's mass).
            "logprobs_normalizer": "candidate_row",
            "device_path": bool(self.uniforms),
            "draws": len(self.uniforms),
            "first_token_rewrites": self.first_token_rewrites,
            "verified_steps": self.verified_steps,
            "mtp_drafting": self.mtp_drafting,
            "mtp_acceptance_arithmetic": self.mtp_arithmetic,
            "mtp": None if self.mtp_drafting != "drafted" else self.mtp.as_dict(),
        }


def parameters_as_dict(p: Qwen38SamplingParameters) -> dict[str, Any]:
    return {
        "profile": p.profile.value,
        "temperature": p.temperature,
        "top_p": p.top_p,
        "top_k": p.top_k,
        "min_p": p.min_p,
        "presence_penalty": p.presence_penalty,
        "frequency_penalty": p.frequency_penalty,
        "repetition_penalty": p.repetition_penalty,
        "seed": p.seed,
    }
