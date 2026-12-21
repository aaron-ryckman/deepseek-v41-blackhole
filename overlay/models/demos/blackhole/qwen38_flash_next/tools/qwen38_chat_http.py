# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Shared, model-profile-aware HTTP handlers from the tt-metal chat server.

The upstream Qwen entry point remains independent. A profile supplies the
model ID, sampling defaults, thinking budget, stop IDs and reply assembler.
"""

from __future__ import annotations

import collections
import http.server
import itertools
import json
import secrets
import select
import socket
import threading
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Sequence
from urllib.parse import unquote, urlsplit

import ttnn
from models.demos.blackhole.qwen38_flash_next import mrope, vision_splice
from models.demos.blackhole.qwen38_flash_next.chat import EOS_TOKEN_IDS
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_protocol as protocol
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_sampling as sampling_step
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vision_inputs as vision_inputs
from models.demos.blackhole.qwen38_flash_next.tools.evidence_records import append_phase_record, utc_now
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_protocol import Qwen38ChatRequestRejected
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_lane_scheduler import (
    Qwen38LaneScheduler,
    Qwen38LaneSchedulerBusy,
    Qwen38LaneTicket,
)

if TYPE_CHECKING:
    from .qwen38_chat_session import Qwen38ChatSession

# The shared request contract from qwen38_chat_session. The model profile
# supplies its own session, so HTTP does not need the Qwen device model.
CHUNK_PREFILL_MIN_ROWS = 16
MAX_TOKENS_BOUND = 262_144  # largest RESIDENT_QSA_CACHE_CAPACITIES entry at the pinned revision
PREFILL_MODES = ("chunked", "teacher_forced")


class Qwen38ChatChainError(RuntimeError):
    """The device chain disagrees with its host mirror; the model owner cannot be trusted afterwards."""


def template_decoder(template: Any) -> Callable[[list[int]], str]:
    return lambda ids: template.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


MODEL_ID = "Qwen/Qwen3.8-Flash-Next"
MAX_REQUEST_BYTES = 16 << 20
ENABLE_THINKING_DEFAULT = True
REASONING_EFFORT_DEFAULT = "medium"
# A request without max_tokens gets the remaining context (context limit less the prompt) and an explicit one is
# bounded by it: the session's require_budget, once the prompt is rendered.  /health and /v1/models say so.
MAX_TOKENS_RULE = {"default_max_tokens": "remaining context", "max_tokens_limit": "remaining context"}
QUEUE_LIMIT = 4
QUEUE_POLL_SECONDS = 0.5  # a queued request looks at its client's socket this often: a hang-up gives up its place
RETRY_AFTER_SECONDS = 5
HEARTBEAT_SECONDS = 30.0
# A socket write that makes no progress for this long (a streaming reader that stopped reading) raises, so the device
# loop ends the request as "disconnected" instead of blocking in sendall with the device held.
SOCKET_TIMEOUT_SECONDS = 60.0
# The stop signal waits this long for the request in flight to end at its next poll and release the device before
# the chain is released; the launchers' timeout --kill-after is 60 s.
DRAIN_SECONDS = 30.0
ALLOWED_METHODS = "GET, HEAD, OPTIONS, POST"
# The template flags a client may send under chat_template_kwargs (the vLLM/SGLang convention the model card uses).
TEMPLATE_KWARGS = ("enable_thinking", "reasoning_effort", "preserve_thinking")
# Every field parse_chat_request reads; any other top-level key is logged as ignored.
KNOWN_REQUEST_FIELDS = frozenset(
    (
        "model",
        "messages",
        "tools",
        "tool_choice",
        "stream",
        "stream_options",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "response_format",
        "parallel_tool_calls",
        "logit_bias",
        "user",
        "chat_template_kwargs",
        "enable_thinking",
        "reasoning_effort",
        "thinking_budget",
        "ignore_eos",
        "prefill_mode",
        "mtp_drafts",
    )
    + sampling_step.SAMPLING_REQUEST_FIELDS
)
# A request's seed when it sends none: 63 random bits, echoed in the response.
SEED_BITS = 63
MTP_DRAFTS_PER_REQUEST_VARIABLE = "QWEN38_MTP_DRAFTS_PER_REQUEST"


class Qwen38ChatServerStop(RuntimeError):
    """SIGTERM or SIGINT: the launcher's timeout or the user; a clean shutdown."""


def _log(event: str, **fields: Any) -> None:
    print(json.dumps({"utc": utc_now(), "event": event, **fields}, sort_keys=True), flush=True)


def parse_chat_request(
    document: Any,
    *,
    seed: int | None = None,
    sampling_available: bool = True,
    mtp_drafts_admitted: Sequence[int] = (),
    model_profile: Any = None,
) -> dict[str, Any]:
    """The fields the server honours, validated with actual-vs-expected messages (one completion; the sampling
    fields per ``qwen38_sampling_step``, ``extra_body`` merged under the top level, JSON null an absent field,
    ``chat_template_kwargs`` the thinking flags' other spelling).  ``seed`` is the server's draw for a request that
    sends none.  A greedy-only server (``sampling_available`` false) refuses explicit sampling fields and runs a
    request without them greedily.  A field the server cannot honour (structured output, logit_bias, serial tool
    calls) is refused, never dropped.  Raises ``ValueError`` subclasses carrying ``param`` and ``code``."""

    if not isinstance(document, Mapping):
        raise Qwen38ChatRequestRejected(f"request body must be a JSON object, got {type(document).__name__}")
    extra = document.get("extra_body")
    if extra is not None:
        if not isinstance(extra, Mapping):
            raise Qwen38ChatRequestRejected(
                f"extra_body must be an object, got {type(extra).__name__}", param="extra_body"
            )
        document = {**extra, **{key: value for key, value in document.items() if key != "extra_body"}}
    document = {key: value for key, value in document.items() if value is not None}
    if model_profile is not None:
        document = model_profile.normalize_request(document)
    template_kwargs = document.get("chat_template_kwargs", {})
    if not isinstance(template_kwargs, Mapping):
        raise Qwen38ChatRequestRejected(
            f"chat_template_kwargs must be an object, got {type(template_kwargs).__name__}",
            param="chat_template_kwargs",
        )
    for key, value in template_kwargs.items():
        if key not in TEMPLATE_KWARGS:
            raise Qwen38ChatRequestRejected(
                f"chat_template_kwargs.{key} is not a template flag of this server (the flags are {TEMPLATE_KWARGS})",
                param=f"chat_template_kwargs.{key}",
            )
        if key == "preserve_thinking" and value is not True:
            raise Qwen38ChatRequestRejected(
                f"chat_template_kwargs.preserve_thinking must be true (the server keeps the reasoning), got {value!r}",
                param="chat_template_kwargs.preserve_thinking",
            )
        if key in document and document[key] != value:
            raise Qwen38ChatRequestRejected(
                f"chat_template_kwargs.{key} {value!r} contradicts {key} {document[key]!r}",
                param=f"chat_template_kwargs.{key}",
            )
    document = {**{key: template_kwargs[key] for key in TEMPLATE_KWARGS[:2] if key in template_kwargs}, **document}
    # The user messages' image_url parts (data: URLs; video refused by the protocol), decoded here so a bad image
    # is a 400 naming its part; the tower runs on the device thread later, the grid decides the prompt's pads.
    image_parts: list[protocol.Qwen38ImagePart] = []
    messages = protocol.normalize_messages(document.get("messages"), images=image_parts)
    images: list[vision_inputs.Qwen38DecodedImage] = []
    for part in image_parts:
        where = f"messages[{part.message_index}].content[{part.part_index}].image_url"
        try:
            images.append(vision_inputs.decode_image(part.data, part.detail))
        except vision_inputs.Qwen38ImageError as error:
            raise Qwen38ChatRequestRejected(f"{where}: {error}", param=where, code="invalid_image") from error
    tool_choice = document.get("tool_choice", "auto")
    if tool_choice not in protocol.TOOL_CHOICES:
        raise Qwen38ChatRequestRejected(
            f"tool_choice must be one of {protocol.TOOL_CHOICES} (greedy server), got {tool_choice!r}",
            param="tool_choice",
        )
    tools = protocol.validate_tools(document.get("tools")) if tool_choice == "auto" else []
    stream = document.get("stream", False)
    if type(stream) is not bool:
        raise Qwen38ChatRequestRejected(f"stream must be a boolean, got {stream!r}", param="stream")
    stream_options = document.get("stream_options", {})
    if not isinstance(stream_options, Mapping) or set(stream_options) - {"include_usage"}:
        raise Qwen38ChatRequestRejected(
            f"stream_options may only hold include_usage (usage rides on the final chunk), got {stream_options!r}",
            param="stream_options",
        )
    response_format = document.get("response_format", {"type": "text"})
    kind = response_format.get("type") if isinstance(response_format, Mapping) else response_format
    if kind != "text":
        raise Qwen38ChatRequestRejected(
            f"response_format.type must be 'text' (this server has no constrained decoding), got {kind!r}",
            param="response_format",
        )
    mtp_drafts = document.get("mtp_drafts")
    if mtp_drafts is not None:
        # The chain a request drafts with (extra_body.mtp_drafts): one of the draft counts this server captured at
        # open (QWEN38_MTP_DRAFTS_PER_REQUEST=1: the --mtp chain and the pair's other member); anything else is
        # refused with the admitted list, and a one-chain server refuses the field rather than dropping it.
        admitted = tuple(mtp_drafts_admitted)
        if not admitted:
            raise Qwen38ChatRequestRejected(
                f"mtp_drafts is not admitted by this server (one drafting chain; {MTP_DRAFTS_PER_REQUEST_VARIABLE}=1 "
                f"opens the pair): drop it, got {mtp_drafts!r}",
                param="mtp_drafts",
            )
        if isinstance(mtp_drafts, bool) or type(mtp_drafts) is not int or mtp_drafts not in admitted:
            raise Qwen38ChatRequestRejected(
                f"mtp_drafts must be one of {list(admitted)} (the chains this server captured), got {mtp_drafts!r}",
                param="mtp_drafts",
            )
    if document.get("logit_bias", {}) != {}:
        raise Qwen38ChatRequestRejected(
            f"logit_bias is not applied by this server: drop it, got {document.get('logit_bias')!r}", param="logit_bias"
        )
    if document.get("parallel_tool_calls", True) is not True:
        raise Qwen38ChatRequestRejected(
            f"parallel_tool_calls must be true (every call the model emits is returned), "
            f"got {document.get('parallel_tool_calls')!r}",
            param="parallel_tool_calls",
        )
    if not isinstance(document.get("user", ""), str):
        raise Qwen38ChatRequestRejected(f"user must be a string, got {document.get('user')!r}", param="user")
    if document.get("n", 1) != 1:
        raise Qwen38ChatRequestRejected(f"n must be 1 (one greedy completion), got {document.get('n')!r}", param="n")
    # None (neither name sent) stays None: the session resolves the remaining context once the prompt is known.
    max_tokens = document.get("max_tokens", document.get("max_completion_tokens"))
    if max_tokens is not None and (type(max_tokens) is not int or not 1 <= max_tokens <= MAX_TOKENS_BOUND):
        raise Qwen38ChatRequestRejected(
            f"max_tokens must be an integer in [1, {MAX_TOKENS_BOUND}] when given, got {max_tokens!r}",
            param="max_tokens",
        )
    enable_thinking = document.get("enable_thinking", ENABLE_THINKING_DEFAULT)
    if type(enable_thinking) is not bool:
        raise Qwen38ChatRequestRejected(
            f"enable_thinking must be a boolean, got {enable_thinking!r}", param="enable_thinking"
        )
    reasoning_effort = (protocol.effort_level if model_profile is None else model_profile.effort_level)(
        document.get("reasoning_effort", REASONING_EFFORT_DEFAULT)
    )
    requested_budget = document.get("thinking_budget")
    if requested_budget is not None and (type(requested_budget) is not int or requested_budget < 0):
        raise Qwen38ChatRequestRejected(
            f"thinking_budget must be a non-negative integer, got {requested_budget!r}", param="thinking_budget"
        )
    ignore_eos = document.get("ignore_eos", False)
    if type(ignore_eos) is not bool:
        raise Qwen38ChatRequestRejected(f"ignore_eos must be a boolean, got {ignore_eos!r}", param="ignore_eos")
    prefill_mode = document.get("prefill_mode")
    if prefill_mode is not None and prefill_mode not in PREFILL_MODES:
        raise Qwen38ChatRequestRejected(
            f"prefill_mode must be one of {PREFILL_MODES} when given, got {prefill_mode!r}", param="prefill_mode"
        )
    try:
        sampling = sampling_step.parameters_from_request(
            document, enable_thinking=enable_thinking, seed=secrets.randbits(SEED_BITS) if seed is None else seed
        )
        logprobs, top_logprobs = sampling_step.logprobs_from_request(document)
    except sampling_step.Qwen38SamplingRequestError as error:
        raise Qwen38ChatRequestRejected(str(error), param=str(error).split(" ", 1)[0]) from error
    if logprobs and sampling is None:
        raise Qwen38ChatRequestRejected(
            "logprobs need a sampled request (temperature > 0): the greedy loop reads no candidate row",
            param="logprobs",
        )
    if sampling is not None and not sampling_available:
        explicit = [
            name
            for name in sampling_step.SAMPLING_REQUEST_FIELDS
            if name not in ("n", "greedy") and document.get(name) is not None
        ]
        if explicit:
            raise Qwen38ChatRequestRejected(
                f"sampling is unavailable on this server (greedy only): drop {explicit} or send temperature 0",
                param=explicit[0],
            )
        sampling = None
    return {
        "messages": messages,
        "raw_messages": document.get("messages"),
        "images": images,
        "tools": tools,
        "stream": stream,
        "max_tokens": max_tokens,
        "enable_thinking": enable_thinking,
        "reasoning_effort": reasoning_effort,
        "thinking_budget": requested_budget,
        "stop": protocol.validate_stop(document.get("stop")),
        "ignore_eos": ignore_eos,
        "prefill_mode": prefill_mode,
        "mtp_drafts": mtp_drafts,
        "sampling": sampling,
        "logprobs": logprobs,
        "top_logprobs": top_logprobs,
        "ignored": sorted(set(document) - KNOWN_REQUEST_FIELDS),
    }


def _usage(prompt_tokens: int, completion_tokens: int, queue_wait: float) -> dict[str, Any]:
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "queue_wait_seconds": round(queue_wait, 4),
    }


def _timings(usage: Mapping[str, Any], extension: Mapping[str, Any]) -> dict[str, Any]:
    """llama.cpp's ``timings`` object beside ``usage`` (the fields its SPEED-Bench client reads,
    ``tools/server/bench/speed-bench``), from the response's own numbers: the prompt's tokens and prefill time, the
    reply's tokens and decode time (first to last token, as llama.cpp measures its generation), the rates as
    llama.cpp forms them (tokens / time), the drafts proposed (every pass drafts ``k``) and accepted.  Additive;
    ``qwen38`` keeps the server's own forms (``tokens_per_second`` is (tokens - 1) / decode seconds)."""

    prompt_n = int(usage.get("prompt_tokens") or 0)
    cached_n = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    prompt_n -= cached_n
    predicted_n = int(usage.get("completion_tokens") or 0)
    prompt_ms = 1000.0 * float(extension.get("prefill_seconds") or 0.0)
    predicted_ms = 1000.0 * float(extension.get("decode_seconds") or 0.0)
    mtp = extension.get("mtp") or {}
    lanes = extension.get("lanes") or {}
    passes = int(mtp.get("passes") or 0)
    accepted = mtp.get("accepted_drafts")
    if accepted is None and passes and lanes.get("committed_tokens") is not None:
        accepted = int(lanes["committed_tokens"]) - passes  # the lanes record: committed = one per pass + accepted
    return {
        "prompt_n": prompt_n,
        "prompt_ms": round(prompt_ms, 3),
        "prompt_per_token_ms": None if not prompt_n else round(prompt_ms / prompt_n, 3),
        "prompt_per_second": None if prompt_ms <= 0 else round(1000.0 * prompt_n / prompt_ms, 3),
        "predicted_n": predicted_n,
        "predicted_ms": round(predicted_ms, 3),
        "predicted_per_token_ms": None if not predicted_n else round(predicted_ms / predicted_n, 3),
        "predicted_per_second": None if predicted_ms <= 0 else round(1000.0 * predicted_n / predicted_ms, 3),
        "draft_n": passes * int(mtp.get("k") or 0),
        "draft_n_accepted": int(accepted or 0),
    }


def _extension(
    completion: Any,
    assembler: protocol.Qwen38ReplyAssembler,
    *,
    queue_wait: float,
    think_budget: int | None,
    sampling: sampling_step.Qwen38SamplingRequest | None,
    think_end_id: int = protocol.THINK_END_ID,
) -> dict[str, Any]:
    """The ``qwen38`` object of a response (and the ledger's per-request fields).  ``decode_loop`` records which
    loop produced the tokens: ``greedy`` (the TAIL's argmax, bitwise the reference; a request without sampling
    fields on any server) or ``sampled`` (the candidate-row sampler).  ``served_reasoning_tokens`` is the reasoning
    of earlier turns held in the device prompt beyond the client's history: always 0, the prompt is the reference
    render; kept as a field."""

    return {
        **completion.as_dict(),
        "finish": completion.finish_reason,
        "queue_wait_seconds": round(queue_wait, 4),
        "decode_loop": "greedy" if sampling is None else "sampled",
        "served_reasoning_tokens": 0,
        "sampling": None if sampling is None else sampling.as_dict(),
        "seed": None if sampling is None else sampling.parameters.seed,
        "reasoning_tokens": assembler.reasoning_tokens,
        "thinking_forced": think_end_id in completion.token_ids
        and think_budget is not None
        and assembler.reasoning_tokens >= think_budget,
        "stop_string_hit": assembler.stop_hit,
        "tool_calls": len(assembler.calls),
        "tool_parse_errors": assembler.parse_errors,
        "truncated_tool_call": assembler.truncated_tool_call,
    }


def _completion_id() -> str:
    return f"chatcmpl-{secrets.token_hex(8)}"


def _vmrss_kib() -> int | None:
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])
    except (OSError, ValueError, IndexError):
        pass
    return None


# OpenAI finish_reason from the session's reason and the assembled reply.
def _finish_reason(session_finish: str, assembler: protocol.Qwen38ReplyAssembler) -> str:
    if assembler.stop_hit:
        return "stop"
    if assembler.calls:
        return "tool_calls"
    return {"deadline": "length", "shutdown": "length", "disconnected": "stop"}.get(session_finish, session_finish)


class Qwen38ServerBusy(RuntimeError):
    """The bounded request queue is full: HTTP 503 with Retry-After."""


class Qwen38ClientGone(RuntimeError):
    """The client hung up while its request waited for the device: the ticket is dropped, nothing is generated."""


def _vision_health(residency: Any) -> dict[str, Any]:
    """The ``/health.vision`` form: the residency decision and the buckets (READY carries the whole record)."""

    summary = residency.vision_summary()
    return {
        key: summary[key]
        for key in ("resident", "shortfall", "shortfall_bytes_per_bank", "buckets", "resident_bytes_per_bank")
    }


class Qwen38ChatHTTPServer(http.server.ThreadingHTTPServer):
    """Threaded accept, parse and validate; one device at a time through a bounded FIFO turnstile.

    A request that fails validation is answered at once even while the device
    is busy; a valid one waits its turn behind at most ``queue_limit`` others
    (``queue_wait_seconds`` is reported) or is refused with 503 above the bound.
    A queued request whose client hangs up gives up its place.
    """

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        session: Qwen38ChatSession | None,
        *,
        ledger: Path,
        queue_limit: int = QUEUE_LIMIT,
        request_deadline_seconds: float | None = None,
        heartbeat_seconds: float = HEARTBEAT_SECONDS,
        socket_timeout_seconds: float = SOCKET_TIMEOUT_SECONDS,
        stall_seconds: float | None = None,
        system_fingerprint: str | None = None,
        dram_after_captures: Mapping[str, Any] | None = None,
        mtp_drafts_admitted: Sequence[int] = (),
        listen: bool = True,
        lanes: Qwen38LaneScheduler | None = None,
        model_profile: Any = None,
    ) -> None:
        # The address is bound here, so a taken port or a host the address family cannot carry fails at once (main
        # constructs the server before the mesh opens, with the session attached after the captures); connections
        # are accepted only from server_activate (``listen`` false: main's, right before serve_forever).
        self.address_family = socket.AF_INET6 if ":" in address[0] else socket.AF_INET
        super().__init__(address, Qwen38ChatHandler, bind_and_activate=False)
        try:
            self.server_bind()
            if listen:
                self.server_activate()
        except BaseException:
            self.server_close()
            raise
        self.session = session
        self.model_profile = model_profile
        self.model_id = MODEL_ID if model_profile is None else model_profile.model_id
        self.thinking_token_caps = protocol.THINKING_TOKEN_CAPS if model_profile is None else {}
        self.answer_reserve_tokens = protocol.ANSWER_RESERVE_TOKENS if model_profile is None else 0
        self.stop_ids = EOS_TOKEN_IDS if model_profile is None else model_profile.stop_ids
        self.reply_assembler = protocol.Qwen38ReplyAssembler if model_profile is None else model_profile.reply_assembler
        self.vision = None  # the tower's residency (ttnn.vision_residency), attached after the chain's warm hook
        self.ledger = ledger
        self.queue_limit = queue_limit
        self.request_deadline_seconds = request_deadline_seconds
        self.heartbeat_seconds = heartbeat_seconds
        self.socket_timeout_seconds = socket_timeout_seconds
        # A request whose device made no progress (no should_stop poll: a step, a prefill event) for this long is a
        # wedge, not a long prompt: the server ends as fatal so the launcher restarts it.  None: no watchdog.
        self.stall_seconds = stall_seconds
        self.progress: dict[str, Any] | None = None  # the request holding the device: start, last poll, polls
        self.system_fingerprint = system_fingerprint  # source head + runtime .so: what a seed reproduces against
        self.mtp_drafts_admitted = tuple(mtp_drafts_admitted)  # the chains a request may pick (extra_body.mtp_drafts)
        # The mesh allocator read after the traces were captured (hardware_profiles.symmetric_mesh_dram_memory: one observation
        # that applies to every card): free_bytes_per_bank is the build's headroom, reported as read, never updated.
        self.dram_after_captures = dram_after_captures
        self.created = int(time.time())  # /v1/models created: when this server came up
        # ``--lanes B``: the scheduler over the lane chain replaces the turnstile (its driver thread owns the device;
        # handler threads submit tickets and read their queues); None is the single-stream server.
        self.lanes = lanes
        self.lanes_thread: threading.Thread | None = None
        self.turnstile = threading.Condition()
        self.waiting: collections.deque[int] = collections.deque()
        self.tickets = itertools.count()
        self.busy = False
        self.stopping = False  # the stop signal came: new and queued requests get 503, the in-flight one ends
        self.last_prefill_ms_per_token: float | None = None
        self.fatal: BaseException | None = None

    def vision_refusal(self, images: Sequence[Any]) -> str | None:
        """Why an image request cannot be served now (None = it can): a process whose tower is not resident (the
        admission's shortfall), or an image above the largest prewarmed row bucket.  The HTTP 400 text.  The lanes
        server serves images like the single stream (the tower runs inside the lane admission)."""

        if self.vision is None:
            return "the vision tower is not resident in this process"
        for image in images:
            grid = image.grid
            reason = self.vision.refusal_reason(grid.t * grid.h * grid.w)
            if reason is not None:
                return reason
        return None

    def vision_prompt_for(
        self, prompt_ids: Sequence[int], positions: Any, images: Sequence[Any]
    ) -> tuple[Any, dict[str, Any]]:
        """On the device thread: every image through the resident tower in its row bucket (the processor's pixel
        patches, the merged feature rows in prompt order) and the splice's prompt object; the request's record."""

        import torch

        rows: list[torch.Tensor] = []
        per_image: list[dict[str, Any]] = []
        started = time.perf_counter()
        for image in images:
            patches = vision_inputs.pixel_patches(image)
            grid_thw = torch.tensor([list(image.grid.as_tuple())], dtype=torch.long)
            image_started = time.perf_counter()
            output = self.vision.run_image_in_bucket(patches, grid_thw)
            features = self.vision.tower.features_to_torch(output).to(torch.bfloat16)
            ttnn.deallocate(output.features)
            rows.append(features)
            per_image.append(
                {
                    "width": image.width,
                    "height": image.height,
                    "detail": image.detail,
                    "grid_thw": list(image.grid.as_tuple()),
                    "patches": output.patches,
                    "rows": output.rows,
                    "tokens": output.tokens,
                    "tower_seconds": round(time.perf_counter() - image_started, 4),
                    "device_seconds": round(output.timing["device_s"], 4),
                }
            )
        prompt = vision_splice.Qwen38VisionPrompt(
            positions,
            torch.cat(rows),
            digest=vision_inputs.request_digest(images),
            image_digests=vision_inputs.image_digests(images),
        )
        prompt.validate_prompt(prompt_ids)
        record = {
            "images": per_image,
            "image_tokens": sum(row["tokens"] for row in per_image),
            "tower_seconds": round(time.perf_counter() - started, 4),
            "rope_delta": positions.delta,
            "digest": prompt.digest,
        }
        _log(
            "vision_request", **{key: value for key, value in record.items() if key != "images"}, images=len(per_image)
        )
        return prompt, record

    @property
    def queue_depth(self) -> int:
        return len(self.waiting) if self.lanes is None else self.lanes.waiting_count

    @property
    def device_busy(self) -> bool:
        """A request holds the device: the turnstile's, or any lane active."""

        return self.busy if self.lanes is None else self.lanes.active_count > 0

    def current_request(self) -> dict[str, Any] | None:
        """The request holding the device: when it started and how long since the device last completed a step
        (should_stop is polled after every one), so a long prefill can be told from a wedge."""

        progress = self.progress
        if progress is None:
            return None
        now = time.perf_counter()
        return {
            "id": progress["id"],
            "started_utc": progress["started_utc"],
            "elapsed_seconds": round(now - progress["started"], 3),
            "seconds_since_progress": round(now - progress["last_progress"], 3),
            "polls": progress["polls"],
        }

    def enqueue(self) -> int:
        """A place in the FIFO (the ticket), or ``Qwen38ServerBusy`` when ``queue_limit`` requests already wait or
        the server is stopping."""

        with self.turnstile:
            if self.stopping:
                raise Qwen38ServerBusy("the server is stopping")
            if len(self.waiting) >= self.queue_limit:
                raise Qwen38ServerBusy(f"{len(self.waiting)} requests are queued, the limit is {self.queue_limit}")
            ticket = next(self.tickets)
            self.waiting.append(ticket)
            return ticket

    def await_turn(self, ticket: int, abandoned: Callable[[], bool]) -> float:
        """Wait for the device in arrival order; returns the seconds waited.  ``abandoned`` is asked every
        ``QUEUE_POLL_SECONDS`` whether the client is still there: a hang-up drops the ticket (``Qwen38ClientGone``);
        a stop while waiting drops it with ``Qwen38ServerBusy``."""

        started = time.perf_counter()
        with self.turnstile:
            while not self.turnstile.wait_for(
                lambda: self.stopping or (not self.busy and self.waiting[0] == ticket), timeout=QUEUE_POLL_SECONDS
            ):
                if abandoned():
                    self.waiting.remove(ticket)
                    self.turnstile.notify_all()
                    raise Qwen38ClientGone(
                        f"the client hung up after {time.perf_counter() - started:.1f} s in the queue"
                    )
            if self.stopping:
                self.waiting.remove(ticket)
                self.turnstile.notify_all()
                raise Qwen38ServerBusy("the server is stopping")
            self.waiting.popleft()
            self.busy = True
            return time.perf_counter() - started

    def drain(self, seconds: float) -> bool:
        """The stop: no more connections (the listening socket closes), queued requests are refused, the request in
        flight ends at its next poll with finish ``shutdown``; waits up to ``seconds`` for the device to be released
        and says whether it was (False: the chain's ownership is uncertain)."""

        with self.turnstile:
            self.stopping = True
            self.turnstile.notify_all()
        self.server_close()
        if self.lanes is not None:
            # The lanes: the driver ends every active lane's request with ``shutdown`` at its next pass boundary and
            # leaves its loop; the device is free once the thread has ended.
            self.lanes.stop()
            if self.lanes_thread is not None:
                self.lanes_thread.join(timeout=seconds)
                return not self.lanes_thread.is_alive() and self.lanes.fatal is None
            return True
        with self.turnstile:
            return self.turnstile.wait_for(lambda: not self.busy, timeout=seconds)

    def withdraw(self, ticket: int) -> None:
        """A queued request that will not be served after all gives up its place."""

        with self.turnstile:
            self.waiting.remove(ticket)
            self.turnstile.notify_all()

    def release_device(self) -> None:
        with self.turnstile:
            self.busy = False
            self.turnstile.notify_all()

    def service_actions(self) -> None:
        # Called once per serve_forever iteration: a device failure inside a
        # request ends the process (a poisoned model owner cannot serve).
        if self.fatal is not None:
            raise self.fatal


class _ClientWire:
    """One request's writes to its client, one at a time (the device loop's chunks and the heartbeat's keepalives).
    The first failed write is kept: a hang-up (BrokenPipeError) or a reader that stopped draining (TimeoutError);
    later writes raise it again at once instead of waiting on the socket."""

    def __init__(self, handler: http.server.BaseHTTPRequestHandler) -> None:
        self.handler = handler
        self.lock = threading.Lock()
        self.streaming = False  # the SSE head went out: errors ride the stream, keepalives are due
        self.error: OSError | None = None

    def write(self, payload: bytes) -> None:
        with self.lock:
            if self.error is not None:
                raise self.error
            try:
                self.handler.wfile.write(payload)
                self.handler.wfile.flush()
            except OSError as error:
                self.error = error
                raise

    def event(self, document: Mapping[str, Any]) -> None:
        self.write(b"data: " + json.dumps(document).encode("utf-8") + b"\n\n")


class Qwen38ChatHandler(http.server.BaseHTTPRequestHandler):
    server_version = "qwen38-chat/2"
    protocol_version = "HTTP/1.0"
    server: Qwen38ChatHTTPServer

    def setup(self) -> None:
        # Every read and write on the connection is bounded (StreamRequestHandler applies ``timeout`` to the socket):
        # a reader that stopped draining raises TimeoutError, an OSError, and the request ends as "disconnected".
        self.timeout = self.server.socket_timeout_seconds
        self.error_body: dict[str, Any] | None = None  # the error document this connection answered, for the http event
        super().setup()

    def log_message(self, format: str, *args: Any) -> None:
        # The stdlib's request line and status; a refusal's body (its message, code and param) beside them, so the
        # log says WHY a 400 or 503 was answered, not only that it was (an operator reading a client's failure
        # otherwise has the status alone: the client keeps the body).
        fields = {} if self.error_body is None else {"error": self.error_body}
        _log("http", client=self.address_string(), line=format % args, **fields)

    def _peer_closed(self) -> bool:
        """The client hung up: its socket is readable with nothing left to read (FIN) or reset.  A client that sent
        its request and waits for the reply sends nothing more, so anything readable is the close."""

        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return bool(readable) and self.connection.recv(1, socket.MSG_PEEK) == b""
        except OSError:
            return True

    def _send_json(self, status: int, document: Mapping[str, Any], **headers: str) -> None:
        body = json.dumps(document).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        for name, value in headers.items():
            self.send_header(name.replace("_", "-"), value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        # The stdlib's own refusals (a method without a handler, a malformed request line) in the JSON error shape,
        # naming the methods served, instead of its HTML page.
        self.close_connection = True
        self._send_error_json(
            code,
            message or self.responses.get(code, ("", ""))[0],
            "invalid_request_error" if code < 500 or code == 501 else "server_error",  # 501: a method not served
            Allow=ALLOWED_METHODS,
        )

    def do_OPTIONS(self) -> None:
        # The methods served; no CORS headers (a browser page on another origin needs a deployment decision).
        self.send_response(204)
        self.send_header("Allow", ALLOWED_METHODS)
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()

    def do_HEAD(self) -> None:
        self.do_GET()  # the same status and headers; _send_json writes no body for HEAD

    def _send_error_json(
        self, status: int, message: str, kind: str, *, code: str | None = None, param: str | None = None, **headers: str
    ) -> None:
        self.error_body = {"message": message, "type": kind, "param": param, "code": code or kind}
        self._send_json(status, {"error": self.error_body}, **headers)

    def _model_document(self, session: Qwen38ChatSession) -> dict[str, Any]:
        """The model object of ``/v1/models`` (its one entry) and of ``/v1/models/<id>``: OpenAI clients read the
        context length from the object by id, so both routes serve the same document."""

        return {
            "id": self.server.model_id,
            "object": "model",
            "created": self.server.created,
            "owned_by": "tenstorrent",
            "context_length": session.context_limit,
            "max_model_len": session.context_limit,
            "limits": {
                **MAX_TOKENS_RULE,
                "thinking_token_caps": self.server.thinking_token_caps,
                "answer_reserve_tokens": self.server.answer_reserve_tokens,
            },
        }

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        session = self.server.session
        if path == "/v1/models":
            self._send_json(200, {"object": "list", "data": [self._model_document(session)]})
        elif path.startswith("/v1/models/"):
            # The model by id (the id's slash literal or percent-encoded); another id is 404 in the OpenAI shape.
            wanted = unquote(path[len("/v1/models/") :])
            if wanted == self.server.model_id:
                self._send_json(200, self._model_document(session))
            else:
                self._send_error_json(
                    404,
                    f"no such model: {wanted!r} (this server serves {self.server.model_id})",
                    "invalid_request_error",
                    code="model_not_found",
                    param="model",
                )
        elif path == "/health":
            self._send_json(
                200,
                {
                    "status": "stopping" if self.server.stopping else "ready",
                    "model": self.server.model_id,
                    "busy": self.server.device_busy,
                    "queue_depth": self.server.queue_depth,
                    "lanes": None if self.server.lanes is None else self.server.lanes.status(),
                    "vision": None if self.server.vision is None else _vision_health(self.server.vision),
                    "current_request": self.server.current_request(),
                    "committed_tokens": len(session.committed),
                    "requests_served": session.requests_served,
                    "last_tokens_per_second": session.last_tokens_per_second,
                    "last_prefill_ms_per_token": self.server.last_prefill_ms_per_token,
                    "context_limit": session.context_limit,
                    "prefill_mode": session.prefill_mode,
                    "chunk_trace_available": session.chunk_trace_available,
                    "limits": {
                        "context_length": session.context_limit,
                        **MAX_TOKENS_RULE,
                        "max_tokens_bound": MAX_TOKENS_BOUND,
                        "stop_strings": protocol.MAX_STOP_STRINGS,
                        "queue_depth": self.server.queue_limit,
                        "request_deadline_seconds": self.server.request_deadline_seconds,
                        "socket_timeout_seconds": self.server.socket_timeout_seconds,
                        "stall_seconds": self.server.stall_seconds,
                        "request_bytes": MAX_REQUEST_BYTES,
                    },
                    "defaults": {
                        "enable_thinking": ENABLE_THINKING_DEFAULT,
                        "reasoning_effort": REASONING_EFFORT_DEFAULT,
                        "system_prompt": None,  # the client's messages render as sent; none is added
                        "thinking_token_caps": self.server.thinking_token_caps,
                        "answer_reserve_tokens": self.server.answer_reserve_tokens,
                    },
                    "supports": ["tools", "streaming", "reasoning_content", "stop", "thinking_budget", "ignore_eos"]
                    + (["sampling", "seed", "logprobs"] if session.sampling is not None else []),
                    "sampling": (
                        "greedy"
                        if session.sampling is None
                        else (
                            "candidate_row_device_sampler"
                            if getattr(session.sampling, "sampler", None) is not None
                            else "candidate_row_host_sampler"
                        )
                    ),
                    # logprobs are relative to the read candidates (above the vocabulary's by -log of the row's mass).
                    "logprobs_normalizer": None if session.sampling is None else "candidate_row",
                    "mtp": None if session.mtp is None else session.mtp.summary(),
                    # the chains captured at open by draft count (one entry without QWEN38_MTP_DRAFTS_PER_REQUEST)
                    "mtp_chains": {
                        str(drafts): chain_mtp.summary() for drafts, chain_mtp in sorted(session.mtp_chains.items())
                    },
                    "sampling_defaults": {
                        "thinking": sampling_step.parameters_as_dict(
                            sampling_step.Qwen38SamplingParameters.official_thinking(seed=0)
                        )
                        | {"seed": "random"},
                        "non_thinking": sampling_step.parameters_as_dict(
                            sampling_step.Qwen38SamplingParameters.official_non_thinking(seed=0)
                        )
                        | {"seed": "random"},
                        "top_k_limit": sampling_step.CANDIDATE_TOP_K_LIMIT,
                        "top_logprobs_limit": sampling_step.MAX_TOP_LOGPROBS,
                    },
                    "system_fingerprint": self.server.system_fingerprint,
                    "host_vmrss_kib": _vmrss_kib(),
                    "program_cache_entries": getattr(session.chain, "program_cache_entries", None),
                    "dram_after_captures": self.server.dram_after_captures,
                },
            )
        else:
            self._send_error_json(404, f"no such path: {path}", "not_found")

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        if path != "/v1/chat/completions":
            self._send_error_json(404, f"no such path: {path}", "not_found")
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:  # absent (a chunked body is not read), or not a number int accepts
            length = -1
        if not 0 <= length <= MAX_REQUEST_BYTES:
            self._send_error_json(
                400,
                f"Content-Length must be a number up to {MAX_REQUEST_BYTES}, got {self.headers.get('Content-Length')!r}",
                "invalid_request_error",
            )
            return
        session = self.server.session
        try:
            request = parse_chat_request(
                json.loads(self.rfile.read(int(length)).decode("utf-8")),
                sampling_available=session.sampling is not None,
                mtp_drafts_admitted=self.server.mtp_drafts_admitted,
                model_profile=self.server.model_profile,
            )
            # The reference render is the device prompt (usage.prompt_tokens is the client's own count); it validates
            # the whole request and resolves the budget (the remaining context when max_tokens is absent) before any
            # queueing.  The thinking budget is carved out of that.
            if request.get("images"):
                # An image request needs the resident tower (refused with the reason otherwise: text keeps serving)
                # and renders with the images' grids: one <|image_pad|> per merged token, the 3-axis rotary positions.
                refusal = self.server.vision_refusal(request["images"])
                if refusal is not None:
                    raise Qwen38ChatRequestRejected(refusal, param="messages", code="vision_unavailable")
                prompt_ids = protocol.render_prompt(
                    session.template.tokenizer,
                    request["raw_messages"],
                    request["tools"],
                    enable_thinking=request["enable_thinking"],
                    reasoning_effort=request["reasoning_effort"],
                    images=[],
                    image_grids=[image.grid for image in request["images"]],
                )
                request["vision_positions"] = mrope.mrope_positions(
                    prompt_ids, [image.grid for image in request["images"]]
                )
                # What the device section requires of an image prompt, checked here so a shape it cannot take is a
                # 400 and never a device-thread failure: the chunked prefill (image pads never take 1-row steps), a
                # prompt long enough for the chunk trace from position 0, a text tail after the last image.
                if session.prefill_mode != "chunked":
                    raise Qwen38ChatRequestRejected(
                        "image prompts need the chunked prefill mode (their pads never take 1-row steps)",
                        param="messages",
                        code="vision_unavailable",
                    )
                if len(prompt_ids) - 1 < CHUNK_PREFILL_MIN_ROWS:
                    raise Qwen38ChatRequestRejected("image prompt too short for the chunked prefill", param="messages")
                if not request["vision_positions"].tail_is_plain(len(prompt_ids)):
                    raise Qwen38ChatRequestRejected(
                        "an image ends within the last index block of the prompt: the prompt must end with text "
                        "after its last image (the chat template's assistant header does)",
                        param="messages",
                    )
            else:
                prompt_ids = session.render(
                    request["messages"],
                    tools=request["tools"],
                    enable_thinking=request["enable_thinking"],
                    reasoning_effort=request["reasoning_effort"],
                )
            max_tokens = session.require_budget(len(prompt_ids), request["max_tokens"])
        except (ValueError, UnicodeDecodeError) as error:
            code = getattr(error, "code", None)
            if code is None:
                code = "context_length_exceeded" if str(error).startswith("context_length_exceeded") else "bad_request"
            self._send_error_json(
                400, str(error), "invalid_request_error", code=code, param=getattr(error, "param", None)
            )
            return
        except Exception as error:  # noqa: BLE001  a validation defect: answered, not a dropped connection
            _log(
                "request_validation_failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc()
            )
            self._send_error_json(500, f"{type(error).__name__}: {error}", "server_error")
            return
        if request["ignored"]:
            _log("ignored_request_fields", fields=request["ignored"])
        request = {
            **request,
            "max_tokens_requested": request["max_tokens"],
            "max_tokens": max_tokens,
            "think_budget": (
                (
                    protocol.thinking_budget
                    if self.server.model_profile is None
                    else self.server.model_profile.thinking_budget
                )(request["reasoning_effort"], max_tokens, request["thinking_budget"])
                if request["enable_thinking"]
                else None
            ),
        }
        received_utc = utc_now()
        request_id = _completion_id()
        created = int(time.time())
        wire = _ClientWire(self)
        if self.server.lanes is not None:
            self._serve_lanes(session, request, prompt_ids, request_id, received_utc, created, wire)
            return
        try:
            ticket = self.server.enqueue()
        except Qwen38ServerBusy as error:
            self._send_error_json(503, str(error), "server_busy", Retry_After=str(RETRY_AFTER_SECONDS))
            return
        assembler = self.server.reply_assembler(
            template_decoder(session.template),
            thinking_open=request["enable_thinking"],
            stop_strings=request["stop"],
            tools=request["tools"],
        )
        heartbeat_stop = threading.Event()
        heartbeats = [0]
        started = time.perf_counter()

        def chunk(choice: dict[str, Any], **extra: Any) -> dict[str, Any]:
            return {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.server.model_id,
                "system_fingerprint": self.server.system_fingerprint,
                "choices": [{"index": 0, **choice}],
                **extra,
            }

        # Every heartbeat_seconds: a progress log line, and on an open stream an SSE comment so a proxy or client
        # idle timeout does not cut a long queue wait or prefill (nothing else is written before the first token).
        # With --stall-seconds, a device turn whose last poll is older than that ends the server (fatal): a wedged
        # device call never returns to the poll, and a long prefill polls every few chunks.
        def heartbeat() -> None:
            while not heartbeat_stop.wait(self.server.heartbeat_seconds):
                heartbeats[0] += 1
                progress = self.server.current_request()
                silent = (
                    None if progress is None or progress["id"] != request_id else progress["seconds_since_progress"]
                )
                _log(
                    "heartbeat",
                    request_id=request_id,
                    elapsed_seconds=round(time.perf_counter() - started, 3),
                    committed_tokens=len(session.committed),
                    emitted_tokens=assembler.tokens,
                    # The assembler only moves when a token is streamed. A held
                    # reply keeps that at zero until the attempt is kept, so the
                    # session count is the one that matches a streamed reply.
                    reasoning_tokens=getattr(session, "reasoning_tokens", assembler.reasoning_tokens),
                    tool_calls=len(assembler.calls),
                    seconds_since_progress=silent,
                    host_vmrss_kib=_vmrss_kib(),
                )
                stall = self.server.stall_seconds
                if stall is not None and silent is not None and silent > stall and self.server.fatal is None:
                    self.server.fatal = Qwen38ChatChainError(
                        f"request {request_id} made no progress for {silent:.1f} s (--stall-seconds {stall})"
                    )
                    _log("stalled", request_id=request_id, seconds_since_progress=silent, stall_seconds=stall)
                if wire.streaming and wire.error is None:
                    try:
                        wire.write(b": keepalive\n\n")
                    except (OSError, ValueError):  # the wire remembers; should_stop sees the peer closed
                        pass

        try:
            if request["stream"]:
                # The stream opens before the queue wait: the client sees the head and the role chunk at once, then
                # keepalives while it waits and while the prompt prefills.
                try:
                    self._send_stream_head()
                    wire.streaming = True
                    wire.event(chunk({"delta": {"role": "assistant", "content": ""}, "finish_reason": None}))
                except OSError as error:
                    self.server.withdraw(ticket)
                    _log(
                        "client_disconnected",
                        request_id=request_id,
                        phase="queued",
                        error=f"{type(error).__name__}: {error}",
                    )
                    return
            threading.Thread(target=heartbeat, name=f"heartbeat-{request_id}", daemon=True).start()
            try:
                queue_wait = self.server.await_turn(ticket, self._peer_closed)
            except Qwen38ClientGone as error:
                _log("client_disconnected", request_id=request_id, phase="queued", error=str(error))
                return
            except Qwen38ServerBusy as error:  # the stop came while this request waited
                self._answer_error(wire, 503, str(error), "server_busy", Retry_After=str(RETRY_AFTER_SECONDS))
                return
            self._serve(
                session, request, prompt_ids, request_id, received_utc, wire, chunk, assembler, heartbeats, queue_wait
            )
        finally:
            heartbeat_stop.set()

    def _serve(
        self,
        session: Qwen38ChatSession,
        request: dict[str, Any],
        prompt_ids: list[int],
        request_id: str,
        received_utc: str,
        wire: _ClientWire,
        chunk: Callable[..., dict[str, Any]],
        assembler: protocol.Qwen38ReplyAssembler,
        heartbeats: list[int],
        queue_wait: float,
    ) -> None:
        """The device turn: the run over the reference render (the session continues its committed prefix where
        the render extends it and resets otherwise), the reply, the ledger.  The device is released before anything
        is written to the client."""

        started = time.perf_counter()
        deadline = self.server.request_deadline_seconds
        progress = {
            "id": request_id,
            "started_utc": utc_now(),
            "started": started,
            "last_progress": started,
            "polls": 0,
        }
        self.server.progress = progress

        # Polled between steps and at the prefill's event syncs (so each poll is a device step completed: the
        # progress record, /health current_request and the stall watchdog read it): the stop string, the stop
        # signal, the deadline, and the client's socket (a hang-up ends the request as "disconnected" whether or not
        # anything was being streamed to it).
        def should_stop() -> str | None:
            progress["last_progress"] = time.perf_counter()
            progress["polls"] += 1
            if assembler.stop_hit:
                return "stop"
            if self.server.stopping:
                return "shutdown"
            if deadline is not None and time.perf_counter() - started > deadline:
                return "deadline"
            if wire.error is not None or self._peer_closed():
                return "disconnected"
            return None

        sampling = (
            None
            if request["sampling"] is None
            else sampling_step.Qwen38SamplingRequest(
                request["sampling"], top_logprobs=request["top_logprobs"], logprobs=bool(request["logprobs"])
            )
        )
        extension_of = lambda completion: _extension(  # noqa: E731
            completion,
            assembler,
            queue_wait=queue_wait,
            think_budget=request["think_budget"],
            sampling=sampling,
            think_end_id=(
                protocol.THINK_END_ID if self.server.model_profile is None else self.server.model_profile.think_end_id
            ),
        )
        # One logprobs item per token the client sees (the sampled loop appends its sample before yielding).
        decode_one = lambda token_id: template_decoder(session.template)([token_id])  # noqa: E731
        logprobs_of = lambda token_id: sampling_step.logprobs_content_item(  # noqa: E731
            sampling.samples[-1], token_id, decode_one
        )
        logprob_items: list[dict[str, Any]] = []

        def on_token(token_id: int) -> None:
            if request["logprobs"]:
                logprob_items.append(logprobs_of(token_id))
            assembler.push(token_id)

        # Streaming: one chunk per assembled piece (reasoning_content, content, or a completed tool call), flushed
        # per token; with logprobs every token's item rides on its first chunk (an empty delta when the assembler
        # held the text back).  A write that fails (the client went away, or stopped reading: TimeoutError) raises
        # OSError out of on_token and the session ends the request as "disconnected".
        def on_token_streaming(token_id: int) -> None:
            deltas = assembler.push(token_id)
            if request["logprobs"]:
                deltas = deltas or [{}]
                wire.event(
                    chunk({"delta": deltas[0], "logprobs": {"content": [logprobs_of(token_id)]}, "finish_reason": None})
                )
                deltas = deltas[1:]
            for delta in deltas:
                wire.event(chunk({"delta": delta, "finish_reason": None}))

        failure: BaseException | None = None
        vision_record: dict[str, Any] | None = None
        try:
            vision_inputs_kw: dict[str, Any] = {}
            if request.get("images"):
                # The tower on this (device) thread: one forward per image in its row bucket, the feature rows for
                # the splice; then the prompt through the chain with its 3-axis positions.
                vision_prompt, vision_record = self.server.vision_prompt_for(
                    prompt_ids, request["vision_positions"], request["images"]
                )
                vision_inputs_kw = {"vision": vision_prompt}
            completion = session.complete(
                prompt_ids,
                request["max_tokens"],
                on_token=on_token_streaming if request["stream"] else on_token,
                stop_ids=() if request["ignore_eos"] else self.server.stop_ids,
                think_budget=request["think_budget"],
                should_stop=should_stop,
                prefill_mode=request["prefill_mode"],
                sampling=sampling,
                mtp_drafts=request["mtp_drafts"],
                **vision_inputs_kw,
            )
            final_deltas = assembler.finish()
        except Exception as error:  # noqa: BLE001  the device loop failed: report, then end the server
            failure = error
            _log(
                "request_failed",
                request_id=request_id,
                error=f"{type(error).__name__}: {error}",
                traceback=traceback.format_exc(),
            )
            if session.poisoned:
                self.server.fatal = error
        finally:
            self.server.progress = None
            self.server.release_device()
        if failure is not None:
            self._answer_error(wire, 500, f"{type(failure).__name__}: {failure}", "server_error")
            return
        finish_reason = _finish_reason(completion.finish_reason, assembler)
        if completion.prefill_tokens:
            self.server.last_prefill_ms_per_token = round(
                1e3 * completion.prefill_seconds / completion.prefill_tokens, 3
            )
        extension = extension_of(completion)
        if vision_record is not None:  # an image request: the images, their tokens and the tower's time
            extension["vision"] = vision_record
        # The evidence (the ledger line, the log line) cannot cost the reply: a full disk or a lost evidence directory
        # loses the record, never the answer the device already produced.
        try:
            append_phase_record(
                self.server.ledger,
                {
                    "phase": "chat-request",
                    "request_id": request_id,
                    "received_utc": received_utc,
                    "stream": request["stream"],
                    "prompt_tokens": completion.prompt_tokens,
                    "completion_tokens": len(completion.token_ids),
                    "max_tokens": request["max_tokens"],
                    "max_tokens_requested": request["max_tokens_requested"],
                    "finish_reason": finish_reason,
                    "text_characters": sum(len(piece) for piece in assembler.content),
                    "reasoning_characters": sum(len(piece) for piece in assembler.reasoning),
                    "enable_thinking": request["enable_thinking"],
                    "reasoning_effort": request["reasoning_effort"],
                    "think_budget": request["think_budget"],
                    "tools_offered": len(request["tools"]),
                    "ignore_eos": request["ignore_eos"],
                    "logprobs": request["logprobs"],
                    "deadline_seconds": deadline,
                    "heartbeats": heartbeats[0],
                    "host_vmrss_kib": _vmrss_kib(),
                    "program_cache_entries": getattr(session.chain, "program_cache_entries", None),
                    **extension,
                    "position_after": completion.position,
                },
            )
            _log(
                "request",
                request_id=request_id,
                prompt_tokens=completion.prompt_tokens,
                completion_tokens=len(completion.token_ids),
                finish_reason=finish_reason,
                **extension,
            )
        except OSError as error:
            try:
                _log("evidence_write_failed", request_id=request_id, error=f"{type(error).__name__}: {error}")
            except OSError:
                pass
        usage = _usage(completion.prompt_tokens, len(completion.token_ids), queue_wait)
        if self.server.model_profile is not None:
            usage["prompt_tokens_details"] = {"cached_tokens": completion.prefix_reused}
        if completion.finish_reason == "disconnected":
            _log(
                "client_disconnected",
                request_id=request_id,
                phase="streaming" if request["stream"] else "generating",
                completion_tokens=len(completion.token_ids),
                error=None if wire.error is None else f"{type(wire.error).__name__}: {wire.error}",
            )
        else:
            try:
                if request["stream"]:
                    for delta in final_deltas:
                        wire.event(chunk({"delta": delta, "finish_reason": None}))
                    wire.event(
                        chunk(
                            {"delta": {}, "finish_reason": finish_reason},
                            usage=usage,
                            qwen38=extension,
                            timings=_timings(usage, extension),
                        )
                    )
                    wire.write(b"data: [DONE]\n\n")
                else:
                    choice: dict[str, Any] = {
                        "index": 0,
                        "message": assembler.message(),
                        "finish_reason": finish_reason,
                    }
                    if request["logprobs"]:
                        choice["logprobs"] = {"content": logprob_items}
                    self._send_json(
                        200,
                        {
                            "id": request_id,
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": self.server.model_id,
                            "system_fingerprint": self.server.system_fingerprint,
                            "choices": [choice],
                            "usage": usage,
                            "qwen38": extension,
                            "timings": _timings(usage, extension),
                        },
                    )
            except OSError as error:
                _log(
                    "client_disconnected",
                    request_id=request_id,
                    phase="reply",
                    error=f"{type(error).__name__}: {error}",
                )

    def _serve_lanes(
        self,
        session: Qwen38ChatSession,
        request: dict[str, Any],
        prompt_ids: list[int],
        request_id: str,
        received_utc: str,
        created: int,
        wire: _ClientWire,
    ) -> None:
        """The request on the lanes server: a ticket in the scheduler's FIFO (503 with Retry-After beyond its limit),
        the stream head and keepalives while it waits and while its prompt prefills, then its tokens from the ticket's
        queue as the driver thread delivers them pass by pass; a stop string, the deadline or a hang-up end it at the
        next pass boundary (the ticket's cancel).  No device call on this thread."""

        scheduler = self.server.lanes
        ticket = Qwen38LaneTicket(
            request_id=request_id,
            prompt_ids=list(prompt_ids),
            max_tokens=request["max_tokens"],
            stop_ids=() if request["ignore_eos"] else tuple(self.server.stop_ids),
            think_budget=request["think_budget"],
            # An image prompt's decoded images and rotary positions: the driver thread runs the tower inside the
            # admission (the "tower" segment) and prefills with the feature rows; the lane takes the prompt's shift.
            images=list(request.get("images") or ()),
            vision_positions=request.get("vision_positions"),
        )
        try:
            scheduler.submit(ticket)
        except Qwen38LaneSchedulerBusy as error:
            self._send_error_json(503, str(error), "server_busy", Retry_After=str(RETRY_AFTER_SECONDS))
            return
        assembler = self.server.reply_assembler(
            template_decoder(session.template),
            thinking_open=request["enable_thinking"],
            stop_strings=request["stop"],
            tools=request["tools"],
        )
        started = time.perf_counter()
        deadline = self.server.request_deadline_seconds
        heartbeat_stop = threading.Event()
        heartbeats = [0]

        def chunk(choice: dict[str, Any], **extra: Any) -> dict[str, Any]:
            return {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.server.model_id,
                "system_fingerprint": self.server.system_fingerprint,
                "choices": [{"index": 0, **choice}],
                **extra,
            }

        def heartbeat() -> None:
            while not heartbeat_stop.wait(self.server.heartbeat_seconds):
                heartbeats[0] += 1
                status = scheduler.status()
                silent = status["seconds_since_progress"] if (ticket.lane is not None or status["active"]) else None
                _log(
                    "heartbeat",
                    request_id=request_id,
                    elapsed_seconds=round(time.perf_counter() - started, 3),
                    lane=ticket.lane,
                    committed_tokens=ticket.committed,
                    emitted_tokens=assembler.tokens,
                    reasoning_tokens=assembler.reasoning_tokens,
                    tool_calls=len(assembler.calls),
                    seconds_since_progress=silent,
                    lanes_active=status["active"],
                    lanes_waiting=status["waiting"],
                    host_vmrss_kib=_vmrss_kib(),
                )
                stall = self.server.stall_seconds
                if stall is not None and silent is not None and silent > stall and self.server.fatal is None:
                    self.server.fatal = Qwen38ChatChainError(
                        f"the lanes made no progress for {silent:.1f} s with request {request_id} in them (--stall-seconds {stall})"
                    )
                    _log("stalled", request_id=request_id, seconds_since_progress=silent, stall_seconds=stall)
                if wire.streaming and wire.error is None:
                    try:
                        wire.write(b": keepalive\n\n")
                    except (OSError, ValueError):
                        pass

        def poll() -> None:
            # Between deliveries: the client's socket, the deadline, the stop signal (the driver ends every lane with
            # ``shutdown`` itself); a cancel reaches the driver at the next pass boundary.
            if ticket.cancelled is not None:
                return
            if wire.error is not None or self._peer_closed():
                ticket.cancel("disconnected")
            elif deadline is not None and time.perf_counter() - started > deadline:
                ticket.cancel("deadline")

        first_token_at: float | None = None
        last_token_at: float | None = None
        consumed = 0  # tokens the reply took (up to the one that completed a stop string)
        try:
            if request["stream"]:
                try:
                    self._send_stream_head()
                    wire.streaming = True
                    wire.event(chunk({"delta": {"role": "assistant", "content": ""}, "finish_reason": None}))
                except OSError as error:
                    if scheduler.withdraw(ticket):
                        _log(
                            "client_disconnected",
                            request_id=request_id,
                            phase="queued",
                            error=f"{type(error).__name__}: {error}",
                        )
                        return
                    ticket.cancel("disconnected")
            threading.Thread(target=heartbeat, name=f"heartbeat-{request_id}", daemon=True).start()
            for token_id, _finish in ticket.items(poll_seconds=QUEUE_POLL_SECONDS, on_idle=poll):
                last_token_at = time.perf_counter()
                if first_token_at is None:
                    first_token_at = last_token_at
                if ticket.cancelled is not None:
                    continue
                consumed += 1  # the EOS counts as the single stream counts it (a consumed token, no text)
                if token_id in ticket.stop_ids:
                    continue
                try:
                    if request["stream"]:
                        for delta in assembler.push(token_id):
                            wire.event(chunk({"delta": delta, "finish_reason": None}))
                    else:
                        assembler.push(token_id)
                except OSError:
                    ticket.cancel("disconnected")
                    continue
                if assembler.stop_hit:
                    ticket.cancel("stop")
                poll()
        finally:
            heartbeat_stop.set()
        finish = ticket.finish or "error"
        if finish == "error" and scheduler.fatal is not None:
            self.server.fatal = scheduler.fatal
        if finish == "error":
            self._answer_error(wire, 500, f"the lanes ended request {request_id} with an error", "server_error")
            return
        final_deltas = assembler.finish()
        finish_reason = _finish_reason(finish, assembler)
        decode_seconds = 0.0 if first_token_at is None or last_token_at is None else last_token_at - first_token_at
        tokens_per_second = (consumed - 1) / decode_seconds if consumed >= 2 and decode_seconds > 0 else None
        admitted = ticket.admitted_at if ticket.admitted_at is not None else started
        extension = {
            "finish": finish,
            "queue_wait_seconds": round(ticket.queue_wait, 4),
            "decode_loop": "greedy",
            "served_reasoning_tokens": 0,
            "sampling": None,
            "seed": None,
            "reasoning_tokens": assembler.reasoning_tokens,
            "thinking_forced": ticket.stream is not None and ticket.stream.forced_think_ends > 0,
            "stop_string_hit": assembler.stop_hit,
            "tool_calls": len(assembler.calls),
            "tool_parse_errors": assembler.parse_errors,
            "truncated_tool_call": assembler.truncated_tool_call,
            "prefix_reused": 0,
            "reset": True,
            # The snapshot vocabulary of the single stream's ledger: a lane admission is a fresh prefill of the prompt
            # from position 0 (the chunk driver, or the teacher-forced form of a short prompt) and leaves no snapshot.
            "snapshot_schedule": "chunked",
            "snapshot_captured": False,
            "prefill_tokens": len(prompt_ids),
            "prefill_seconds": round(ticket.admission_segments.get("prefill", 0.0), 4),
            "prefill_mode": ticket.prefill.get("mode"),
            "prefill_forced_tokens": ticket.prefill.get("forced_tokens"),
            "prefill_chunks": ticket.prefill.get("chunks"),
            "prefill_long_chunks": ticket.prefill.get("long_chunks"),
            "prefill_slabs": ticket.prefill.get("slabs"),
            "ttft_seconds": None if first_token_at is None else round(first_token_at - ticket.submitted, 4),
            "decode_seconds": round(decode_seconds, 4),
            "tokens_per_second": None if tokens_per_second is None else round(tokens_per_second, 3),
            "position": ticket.position,
            "mtp": {
                "k": scheduler.drafts,
                "passes": ticket.passes,
                "tokens_per_pass": None if not ticket.passes else round(ticket.committed / ticket.passes, 3),
            },
            **({} if ticket.vision is None else {"vision": ticket.vision}),
            "lanes": {
                "lane": ticket.lane,
                "admission_seconds": round(ticket.admission_seconds, 4),
                "admission_wall_seconds": round(ticket.admission_wall_seconds, 4),
                "admission": {name: round(value, 4) for name, value in ticket.admission_segments.items()},
                "interleaved_passes": ticket.interleaved_passes,
                "stalled_seconds": round(ticket.stalled_seconds, 4),
                "passes": ticket.passes,
                "committed_tokens": ticket.committed,
                "finish_detail": ticket.finish_detail,
                "forced_think_ends": 0 if ticket.stream is None else ticket.stream.forced_think_ends,
                "forced_think_end_inside_pass": 0 if ticket.stream is None else ticket.stream.forced_inside,
                "forced_think_end_on_last_token": 0 if ticket.stream is None else ticket.stream.forced_last,
                "admitted_after_seconds": round(admitted - ticket.submitted, 4),
            },
        }
        usage = _usage(len(prompt_ids), consumed, ticket.queue_wait)
        try:
            append_phase_record(
                self.server.ledger,
                {
                    "phase": "chat-request",
                    "request_id": request_id,
                    "received_utc": received_utc,
                    "stream": request["stream"],
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": consumed,
                    "max_tokens": request["max_tokens"],
                    "max_tokens_requested": request["max_tokens_requested"],
                    "finish_reason": finish_reason,
                    "text_characters": sum(len(piece) for piece in assembler.content),
                    "reasoning_characters": sum(len(piece) for piece in assembler.reasoning),
                    "enable_thinking": request["enable_thinking"],
                    "reasoning_effort": request["reasoning_effort"],
                    "think_budget": request["think_budget"],
                    "tools_offered": len(request["tools"]),
                    "ignore_eos": request["ignore_eos"],
                    "logprobs": False,
                    "deadline_seconds": deadline,
                    "heartbeats": heartbeats[0],
                    "host_vmrss_kib": _vmrss_kib(),
                    "program_cache_entries": getattr(session.chain, "program_cache_entries", None),
                    **extension,
                    "position_after": ticket.position,
                },
            )
            _log(
                "request",
                request_id=request_id,
                prompt_tokens=len(prompt_ids),
                completion_tokens=consumed,
                finish_reason=finish_reason,
                lane=ticket.lane,
                queue_wait_seconds=extension["queue_wait_seconds"],
                tokens_per_second=extension["tokens_per_second"],
                stalled_seconds=extension["lanes"]["stalled_seconds"],
            )
        except OSError as error:
            try:
                _log("evidence_write_failed", request_id=request_id, error=f"{type(error).__name__}: {error}")
            except OSError:
                pass
        if finish == "disconnected" or wire.error is not None:
            _log(
                "client_disconnected",
                request_id=request_id,
                phase="streaming" if request["stream"] else "generating",
                completion_tokens=consumed,
            )
            return
        try:
            if request["stream"]:
                for delta in final_deltas:
                    wire.event(chunk({"delta": delta, "finish_reason": None}))
                wire.event(
                    chunk(
                        {"delta": {}, "finish_reason": finish_reason},
                        usage=usage,
                        qwen38=extension,
                        timings=_timings(usage, extension),
                    )
                )
                wire.write(b"data: [DONE]\n\n")
            else:
                self._send_json(
                    200,
                    {
                        "id": request_id,
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": self.server.model_id,
                        "system_fingerprint": self.server.system_fingerprint,
                        "choices": [{"index": 0, "message": assembler.message(), "finish_reason": finish_reason}],
                        "usage": usage,
                        "qwen38": extension,
                        "timings": _timings(usage, extension),
                    },
                )
        except OSError as error:
            _log("client_disconnected", request_id=request_id, phase="reply", error=f"{type(error).__name__}: {error}")

    def _answer_error(
        self, wire: _ClientWire, status: int, message: str, kind: str, *, code: str | None = None, **headers: str
    ) -> None:
        """An error after the request was admitted: HTTP ``status`` before the stream opened, an SSE error event
        (then ``[DONE]``) once it has."""

        try:
            if wire.streaming:
                wire.event({"error": {"message": message, "type": kind, "param": None, "code": code or kind}})
                wire.write(b"data: [DONE]\n\n")
            else:
                self._send_error_json(status, message, kind, code=code, **headers)
        except OSError:
            pass

    def _send_stream_head(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
