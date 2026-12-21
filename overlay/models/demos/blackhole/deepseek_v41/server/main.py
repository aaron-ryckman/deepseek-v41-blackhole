# SPDX-License-Identifier: Apache-2.0
# Purpose: Host the DeepSeek chat session and report readiness and per-request timing.
# Usage:   scripts/serve.sh [CONTEXT] supplies the four-card preset. Use --help on
#          this module for engine options. Logs JSON events and exits nonzero on errors.
"""DeepSeek session hosted by the shared chat HTTP server."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from dataclasses import dataclass
from pathlib import Path
import signal
import sys
import time

from ..tt.host_dispatch import configure as configure_host_dispatch

_host_dispatch_receipt = configure_host_dispatch()
if _host_dispatch_receipt is not None:
    print("HOST_INLINE_DISPATCH " + json.dumps(_host_dispatch_receipt, sort_keys=True), flush=True)

from . import device_attribution

# The shared HTTP module imports ttnn, whose runtime options may initialize then.
device_attribution.configure()

from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_http import (
    DRAIN_SECONDS,
    Qwen38ChatHTTPServer,
    Qwen38ChatServerStop,
)
from .engines import ReferenceEngine, StubEngine
from .protocol import DS41ReplyAssembler, bind_reply_assembler, marker_ids_enabled
from .session import DS41ChatSession
from .template import DeepSeekTemplate


device_closed = False


@dataclass(frozen=True)
class ModelProfile:
    model_id: str
    stop_ids: tuple[int, ...]
    think_end_id: int
    reply_assembler: type = DS41ReplyAssembler
    # (temperature, top_p) or (temperature, top_p, min_p) for a request that names no temperature.
    # None: such a request decodes greedily. A pair leaves min_p at 0, which is off.
    default_sampling: tuple[float, ...] | None = None

    def normalize_request(self, document):
        document = dict(document)
        thinking = document.pop("thinking", None)
        if thinking is not None:
            if not isinstance(thinking, dict) or thinking.get("type") not in ("enabled", "disabled"):
                raise ValueError("thinking.type must be enabled or disabled")
            enabled = thinking["type"] == "enabled"
            flags = document.get("chat_template_kwargs", {})
            if not isinstance(flags, dict):
                raise ValueError("chat_template_kwargs must be an object")
            if document.get("enable_thinking", enabled) != enabled or flags.get("enable_thinking", enabled) != enabled:
                raise ValueError("thinking contradicts enable_thinking")
            document["enable_thinking"] = enabled
        return self.sampling_fields(document)

    def sampling_fields(self, document):
        """DeepSeek's sampling defaults where the request names none; an explicit temperature 0 or greedy stays greedy.

        Greedy decoding loops in long reasoning (the same line until max_tokens), so the default samples as the model
        card recommends. top_k absent means no top-k (the shared parser would otherwise take 20).
        """
        if self.default_sampling is None:
            return document
        if document.get("logprobs") or document.get("top_logprobs"):
            raise ValueError("logprobs are not served by this DeepSeek server")
        if document.get("temperature") is None and document.get("greedy") is not True:
            temperature, top_p = self.default_sampling[0], self.default_sampling[1]
            min_p = self.default_sampling[2] if len(self.default_sampling) > 2 else 0.0
            document["temperature"] = temperature
            document.setdefault("top_p", top_p)
            document.setdefault("min_p", min_p)
        if document.get("temperature") and document.get("top_k") is None:
            document["top_k"] = 0
        return document

    @staticmethod
    def effort_level(value):
        from .template import EFFORTS

        if isinstance(value, str) and value in EFFORTS:
            return value
        if type(value) is int and 1 <= value <= 100:
            return value
        raise ValueError("reasoning_effort must be a supported level or an integer in 1..100")

    @staticmethod
    def thinking_budget(level, max_tokens, requested=None):
        # DS41's numeric effort conditions the prompt. Only an explicit token cap
        # forces a closing marker; an absent cap leaves the checkpoint in control.
        return requested


def make_profile(template, default_sampling=None, marker_ids=None):
    return ModelProfile(
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        (template.tokenizer.eos_token_id,),
        template.think_end_id,
        reply_assembler=bind_reply_assembler(template.raw_tokenizer, marker_ids_enabled(marker_ids)),
        default_sampling=default_sampling,
    )


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--model", choices=("ds41",), default="ds41")
    result.add_argument("--checkpoint", type=Path, required=True)
    result.add_argument("--cache-root", type=Path, required=True)
    result.add_argument("--allocated-context", type=int, default=8192)
    result.add_argument("--host", default="localhost")
    result.add_argument("--port", type=int, default=8031)
    result.add_argument("--engine", choices=("reference", "stub", "device"), default="reference")
    result.add_argument("--stub-text", default="Ready.")
    result.add_argument("--mtp", action="store_true", help="Enable DSpark speculative decoding")
    result.add_argument("--mtp-drafts", type=int, choices=range(1, 17), default=5)
    result.add_argument("--mtp-experts", choices=("host", "device"), default="host")
    result.add_argument("--mtp-cache", type=Path)
    result.add_argument("--mtp-shadow", type=Path, help="Plain decode; log drafter proposals to this JSON file")
    result.add_argument("--mtp-log", type=Path, help="Per-pass timing and acceptance JSON file")
    result.add_argument("--mtp-margin", type=float, default=0.0, help="Accept drafts this close to the best logit")
    result.add_argument(
        "--mtp-plans",
        type=int,
        nargs="*",
        default=(),
        help="Decode plan row counts. The largest is captured; the rest are shorter plans of the same rings",
    )
    result.add_argument(
        "--mtp-stop-costs",
        type=float,
        nargs=2,
        metavar=("PASS_MS", "ROW_MS"),
        help="Choose each pass's plan by tokens expected per ms: PASS_MS at one row, plus ROW_MS for each row more",
    )
    result.add_argument(
        "--mtp-keep",
        type=int,
        default=8,
        help="Logits kept per draft-scan core before the Markov re-rank. 8 is the baseline; 32 lets story words through",
    )
    result.add_argument(
        "--mtp-suffix",
        type=int,
        default=0,
        help="N-gram drafts copied on the host after the device block, verified in the same pass",
    )
    result.add_argument(
        "--mtp-redraft",
        type=int,
        default=0,
        help="Second device draft from the last drafted token, verified in the same pass",
    )
    result.add_argument(
        "--mtp-redraft-min",
        type=float,
        default=0.0,
        help="Skip the second draft unless the first wave's running survival is at least this",
    )
    result.add_argument(
        "--mtp-redraft-last",
        type=float,
        default=0.0,
        help="Skip the second draft unless the last first-wave token's keep-probability is at least this",
    )
    result.add_argument(
        "--sampling",
        choices=("on", "off"),
        default="on",
        help="on: decode plans scan each row's candidates and requests may sample (temperature, top_p, top_k, min_p, seed); "
        "off: greedy only, sampling fields are refused",
    )
    result.add_argument(
        "--default-temperature",
        type=float,
        default=1.0,
        help="Temperature for a request that names none (DeepSeek's recommended 1.0); 0 keeps such requests greedy",
    )
    result.add_argument("--default-top-p", type=float, default=1.0, help="top_p for a request that names no temperature")
    result.add_argument(
        "--default-min-p",
        type=float,
        default=0.0,
        help="min_p for a request that names no temperature (0 is off). Keeps tokens with p >= min_p * p(top)",
    )
    result.add_argument(
        "--greedy-markup",
        choices=("on", "off"),
        default="off",
        help="on: a sampled request decodes greedily inside tool-call markup (from <｜DSML｜ to </｜DSML｜ calls>)",
    )
    result.add_argument(
        "--exact-on-doubt",
        choices=("on", "off"),
        default="off",
        help="on: replay a decode pass on the true experts when a loop is starting. "
        "A positive margin or top probability also replays an uncertain pass",
    )
    result.add_argument(
        "--exact-decode",
        choices=("on", "off"),
        default="off",
        help="on: every decode pass loads its missing experts and replays. Slow reference, and the exact-model check",
    )
    result.add_argument(
        "--exact-margin",
        type=float,
        default=0.0,
        help="Also replay when the top two reported logits differ by less than this. 0 leaves that trigger off",
    )
    result.add_argument(
        "--exact-top-prob",
        type=float,
        default=0.0,
        help="Also replay when the top reported token's pool probability is below this. 0 leaves that trigger off",
    )
    result.add_argument(
        "--exact-ngram", type=int, default=8, help="Loop signal: this n-gram already occurred in the recent reply"
    )
    result.add_argument(
        "--exact-miss-ranks",
        type=int,
        default=6,
        help="Load only this many leading true picks per layer and row when they were sliced. "
        "Picks are in gate-weight order, so 2 is rank 1-2. 6 loads every miss",
    )
    result.add_argument(
        "--exact-load-seconds",
        type=float,
        default=30.0,
        help="Seconds to spend loading the true experts before replaying a pass",
    )
    result.add_argument(
        "--prompt-end-logits",
        type=Path,
        help="Directory: save each request's last prompt row's full logits as raw float32 (needs --keep-row-logits)",
    )
    result.add_argument("--prefill-rows", type=int, default=0, help="Run prompts in passes of this many rows")
    result.add_argument("--prefill-log", type=Path, help="Per-pass prefill timing, one JSON line per pass")
    result.add_argument("--keep-row-logits", action="store_true", help="Keep row logits for the quality yardstick")
    result.add_argument(
        "--prefill-keep-rows",
        type=int,
        default=0,
        help="Run only the last N prompt rows past the last KV source; 2668 keeps the tail exact, 0 runs every row",
    )
    result.add_argument(
        "--prefill-read-ahead", action="store_true", help="Read each prompt pass's Engram rows while the pass before it runs"
    )
    result.add_argument(
        "--route-check",
        action="store_true",
        help="With card slices, check each row pass's routes against the token's map and print any fault",
    )
    result.add_argument(
        "--prefill-dense",
        action="store_true",
        help="Keep prompt streams as [1,4,R,D], so HC runs on whole tile bands; coefficients lose their low bits",
    )
    result.add_argument(
        "--decode-dense",
        action="store_true",
        help="Decode rows use the same tile-band HC as a dense prompt; coefficients lose their low bits",
    )
    result.add_argument(
        "--row-select",
        choices=("shared", "per-row"),
        default=None,
        help="Decode verify selection. shared: row 0 picks for every row. per-row: each row picks its own. "
        "Unset uses QWEN38_DS41_ROW_SELECT or DS41_ROW_SELECT, else shared. Prompt passes use --prefill-select.",
    )
    result.add_argument(
        "--prefill-select",
        choices=("shared", "per-row"),
        default=None,
        help="Prompt-pass selection. shared: row 0 picks for every row. per-row: each row picks its own. "
        "Unset uses QWEN38_DS41_PREFILL_SELECT or DS41_PREFILL_SELECT, else shared. "
        "Use shared to select the same rows for every prompt token.",
    )
    result.add_argument(
        "--literal-content",
        choices=("on", "off"),
        default=None,
        help="How client and tool text is tokenized. on: added-vocabulary strings in that text stay ordinary "
        "characters, while the template's own markers stay control tokens. With off, encode the whole string. "
        "Unset uses QWEN38_DS41_LITERAL_CONTENT, else on. An explicit on or off wins over the environment.",
    )
    result.add_argument(
        "--marker-ids",
        choices=("on", "off"),
        default=None,
        help="How reply phase markers are recognized. on: a phase change is the control token. Reasoning ends "
        "on the </think> id, a tool call opens where the calls grammar's ｜DSML｜ is the control token, and the "
        "reply closes on the end-of-sentence id. Ordinary-token spellings of those strings stay text. off: "
        "match the decoded strings. Unset uses QWEN38_DS41_MARKER_IDS, else on. An explicit on or off wins.",
    )
    result.add_argument(
        "--prefill-retries",
        type=int,
        default=0,
        help="Read a prompt pass again up to this many times while it runs through too many stand-in experts",
    )
    result.add_argument(
        "--prefill-retry-misses", type=int, default=30, help="Read a pass again above this many substitutions a row"
    )
    result.add_argument(
        "--prefill-retry-settle", type=float, default=3.0, help="Seconds of pager time before reading a pass again"
    )
    result.add_argument(
        "--prefill-settle-seconds", type=float, default=2.0, help="Page in the prompt's last picks before decode starts"
    )
    result.add_argument(
        "--cold-blocking-tokens",
        type=int,
        default=0,
        help="Run this many answer tokens of a cold turn with true routing and blocking loads",
    )
    result.add_argument("--decode-mode", choices=("eager", "traced", "native"), default="traced")
    result.add_argument("--trace-region-bytes", type=int, default=512 * 1024**2)
    result.add_argument("--threads", type=int, default=16)
    result.add_argument("--queue-limit", type=int, default=4)
    result.add_argument("--request-deadline-seconds", type=float)
    result.add_argument("--stall-seconds", type=float, default=300)
    result.add_argument("--page-store-root", type=Path)
    result.add_argument("--activation-quantization", action="store_true")
    from ..tools.run_live_pins import add_model_options

    add_model_options(result)
    result.set_defaults(
        bias=0.005, serving_pieces=True, routed_fp32="on", source_cache_mode="bounded", source_verify_workers=4
    )
    return result


def build_engine(args, template):
    """The device engine the server serves, for the server and for tools that must match it."""
    from .device_engine import build_device_engine

    suffix = args.mtp_suffix if args.mtp and args.mtp_shadow is None else 0
    redraft = args.mtp_redraft if args.mtp and args.mtp_shadow is None else 0
    args.mtp_rows = args.mtp_drafts + redraft + suffix + 1 if args.mtp and args.mtp_shadow is None else None
    plans = tuple(sorted({int(plan) for plan in (args.mtp_plans or ())}))
    if plans and args.mtp_rows:
        if min(plans) < 1:
            raise ValueError("Decode plans are row counts")
        args.mtp_rows = max((args.mtp_rows, *plans))
        args.mtp_short_rows = tuple(plan for plan in plans if plan < args.mtp_rows)
    else:
        args.mtp_short_rows = ()
    engine = build_device_engine(args, vocab_size=len(template.raw_tokenizer))
    engine.blocking_tokens = args.cold_blocking_tokens
    if args.mtp:
        engine.drive.capture_main_taps = True
        from ..tt.dspark import DSparkDrafter
        from .speculative_engine import DSparkDeviceEngine, LiveRowVerifier, draft_trace_holds

        if args.mtp_experts != "device":
            import torch

            # The host drafter's kernels honor this. The container does not inherit OMP_NUM_THREADS.
            torch.set_num_threads(1 if os.environ.get("QWEN38_DS41_HOST_ROLES") == "1" else min(8, args.threads))
        drafter = DSparkDrafter.from_checkpoint(args.checkpoint, max_seq_len=args.allocated_context + 8)
        print(f"DRAFT_EXPERTS {args.mtp_experts} prefill_rows {args.prefill_rows or 0}", flush=True)
        if args.mtp_experts == "device":
            from ..tt.dspark_device import DSparkExperts
            from ..tt.dspark_trace import DRAFT_ROWS, DeviceDraft

            # Before the experts load. A wider call crashes on the first decode.
            draft_trace_holds(args.mtp_drafts, redraft, DRAFT_ROWS)
            drive = engine.drive
            experts = DSparkExperts(
                drive.mesh,
                args.checkpoint,
                cache_root=args.mtp_cache or args.cache_root / "dspark-bfp4",
                prepare=False,
            )
            drive.device_draft = DeviceDraft(
                drive.weights, drive.mesh, drive.model.config, experts, keep=args.mtp_keep
            )
            if os.environ.get("QWEN38_DS41_DEVICE_MARKOV") == "1":
                drive.device_draft.markov_rank = int(drafter.model.mtp[-1].markov_head.head.weight.shape[1])
            drafter.device = drive.device_draft
            drafter.embedding_table = drive.model.embedding.table
        if args.mtp_shadow is not None:
            from .speculative_engine import DSparkShadowEngine

            engine = DSparkShadowEngine(engine, drafter, drafts=args.mtp_drafts, path=args.mtp_shadow)
        else:
            engine = DSparkDeviceEngine(
                engine,
                drafter,
                LiveRowVerifier(engine, args.mtp_rows, args.mtp_short_rows),
                drafts=args.mtp_drafts,
                suffix=suffix,
                redraft=redraft,
                redraft_min=args.mtp_redraft_min,
                redraft_last=args.mtp_redraft_last,
                log_path=args.mtp_log,
                margin=args.mtp_margin,
                stop_costs=tuple(args.mtp_stop_costs) if args.mtp_stop_costs else None,
            )
            engine.sampling_ready = args.sampling == "on"
            engine.exact_on_doubt = getattr(args, "exact_on_doubt", "off") == "on"
            engine.exact_decode = getattr(args, "exact_decode", "off") == "on"
            engine.exact_margin = float(getattr(args, "exact_margin", 0.0))
            engine.exact_top_prob = float(getattr(args, "exact_top_prob", 0.0))
            engine.exact_ngram = int(getattr(args, "exact_ngram", 8))
            engine.exact_load_seconds = float(getattr(args, "exact_load_seconds", 30.0))
            engine.exact_miss_ranks = int(getattr(args, "exact_miss_ranks", 6))
            engine.end_logits_dir = getattr(args, "prompt_end_logits", None)
            if engine.exact_on_doubt or engine.exact_decode:
                # A positive margin reads the pool, including on a greedy request.
                # The loop signals use the argmax the greedy scan already returns.
                if engine.exact_margin > 0 or engine.exact_top_prob > 0:
                    engine.base.drive.device_token_top = True
                trace = getattr(engine.base, "trace", None)
                if trace is not None:
                    trace.exact_active = True
            if args.prefill_rows:
                # Both plans stay captured across requests, so ready means warm.
                # Zero-stall activation is inside this capture; exact bias has to follow it.
                engine.verifier.prepare(0)
                engine._ensure_exact_bias()
    return engine


def main(argv=None):
    global device_closed
    args = parser().parse_args(argv)
    startup_started = time.perf_counter()
    if args.allocated_context <= 0 or args.threads <= 0 or args.queue_limit < 0:
        raise SystemExit("context and threads must be positive; queue limit must be nonnegative")
    if not 1 <= args.mtp_keep <= 32:
        raise SystemExit("mtp-keep must be in 1..32")
    if not 0 <= args.mtp_suffix <= 8:
        raise SystemExit("mtp-suffix must be in 0..8")
    if not 0 <= args.mtp_redraft <= 5:
        raise SystemExit("mtp-redraft must be in 0..5")
    if not 0.0 <= args.mtp_redraft_min <= 1.0:
        raise SystemExit("mtp-redraft-min must be in 0..1")
    if not 0.0 <= args.mtp_redraft_last <= 1.0:
        raise SystemExit("mtp-redraft-last must be in 0..1")
    if not 0.0 <= args.default_min_p <= 1.0:
        raise SystemExit("default-min-p must be in 0..1")
    if (
        args.exact_margin < 0
        or not 0.0 <= args.exact_top_prob <= 1.0
        or args.exact_ngram < 1
        or args.exact_load_seconds <= 0
        or not 1 <= args.exact_miss_ranks <= 6
    ):
        raise SystemExit(
            "exact thresholds must be a nonnegative margin, a probability in 0..1, a positive n-gram, "
            "a positive load time, and miss ranks in 1..6"
        )
    if args.prompt_end_logits is not None and not (
        args.engine == "device" and args.mtp and args.prefill_rows and args.mtp_shadow is None
    ):
        raise SystemExit("prompt-end logits run on the device row plans with DSpark")
    if args.prompt_end_logits is not None and not args.keep_row_logits:
        raise SystemExit("prompt-end logits read the row logits: add --keep-row-logits")
    engine = server = session = None
    drained = True

    def stop(signum, frame):
        raise Qwen38ChatServerStop(f"signal {signum}")

    previous = {number: signal.signal(number, stop) for number in (signal.SIGTERM, signal.SIGINT)}
    try:
        if args.mtp and args.engine != "device":
            raise ValueError("DSpark requires the device engine")
        if args.prefill_rows and (not args.mtp or args.mtp_experts != "device" or args.mtp_shadow is not None):
            raise ValueError("Row prefill runs with DSpark row decode on the cards")
        if args.prefill_rows and args.cold_blocking_tokens:
            raise ValueError("Blocking tokens release the captured row plans")
        if args.prefill_rows % 32 and args.prefill_rows > 32:
            raise ValueError("Prefill rows past 32 must fill whole tile bands")
        template = DeepSeekTemplate(args.checkpoint, literal_content=args.literal_content)
        if args.engine == "device":
            device_attribution.prepare_runtime()
            engine = build_engine(args, template)
            device_attribution.install(engine)
        elif args.engine == "reference":
            engine = ReferenceEngine(args.checkpoint, capacity=args.allocated_context, threads=args.threads)
        else:
            engine = StubEngine(
                template.tokenizer.encode(args.stub_text, add_special_tokens=False) + [template.tokenizer.eos_token_id],
                capacity=args.allocated_context,
            )
        # Row plans have no host path to fall back on, so a longer request is refused up front.
        limit = args.allocated_context
        if args.prefill_rows and args.device_index_capacity:
            limit = min(limit, args.device_index_capacity)
        session = DS41ChatSession(template, engine, context_limit=limit)
        session.greedy_markup = args.greedy_markup == "on"
        session.prompt_end = args.prompt_end_logits is not None
        if args.prompt_end_logits is not None:
            args.prompt_end_logits.mkdir(parents=True, exist_ok=True)
        if args.engine == "device" and os.environ.get("QWEN38_DS41_HOST_ROLES") == "1":
            from ..tt.host_roles import token_call

            session.complete = token_call(session.complete)
        default_sampling = None
        if session.sampling is not None and args.default_temperature > 0:
            default_sampling = (args.default_temperature, args.default_top_p, args.default_min_p)
        args.cache_root.mkdir(parents=True, exist_ok=True)
        server = Qwen38ChatHTTPServer(
            (args.host, args.port),
            session,
            ledger=args.cache_root / "server-requests.jsonl",
            model_profile=make_profile(template, default_sampling, marker_ids=args.marker_ids),
            queue_limit=args.queue_limit,
            request_deadline_seconds=args.request_deadline_seconds,
            stall_seconds=args.stall_seconds or None,
        )
        ready = dict(
            startup_seconds=time.perf_counter() - startup_started,
            event="ready",
            model=server.model_id,
            port=server.server_port,
            engine=args.engine,
            context_limit=session.context_limit,
            sampling=dict(
                available=session.sampling is not None, default=default_sampling, greedy_markup=session.greedy_markup
            ),
        )
        if args.engine == "device":
            from ..tools.run_live_pins import model_options

            ready["device_options"] = dict(
                model_options(args), activation_quantization=args.activation_quantization, decode_mode=args.decode_mode
            )
            ready["device_options"].update(getattr(engine, "device_options", {}))
        print(json.dumps(ready), flush=True)
        server.serve_forever(poll_interval=0.25)
    except Qwen38ChatServerStop:
        pass
    finally:
        try:
            if server is not None:
                drained = server.drain(DRAIN_SECONDS)
            # Failed drain means another thread may still own native work.
            # Do not race a mesh close against that owner; the guarded process
            # lifecycle must terminate the failed serving instance.
            if drained and engine is not None:
                close = getattr(engine, "close", None)
                if close is not None:
                    close()
                    if args.engine == "device":
                        device_closed = True
                        print(
                            json.dumps(
                                dict(
                                    event="closed",
                                    engine="device",
                                    engram_lock_final=getattr(
                                        getattr(engine, "drive", None), "engram_lock_final_proof", None
                                    ),
                                )
                            ),
                            flush=True,
                        )
        finally:
            for number, handler in previous.items():
                signal.signal(number, handler)
    return int(bool(not drained or (session and session.poisoned) or (server and server.fatal)))


if __name__ == "__main__":
    status = main()
    if device_closed:
        # UMD closes in C++ teardown at process exit. Python finalization would
        # first spend about 30 s freeing the retained page store, long enough
        # for docker stop to kill the process before that teardown runs, which
        # leaves the cards needing a reset. The serving threads are drained, so
        # go straight to libc exit. PyDLL keeps the GIL so nothing else runs.
        sys.stdout.flush()
        sys.stderr.flush()
        ctypes.PyDLL(None).exit(status)
    raise SystemExit(status)
