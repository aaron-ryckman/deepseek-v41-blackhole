#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Purpose: Send fresh synthetic ledger prompts with a planted code and report client timing and recall.
# Usage:   python3 bench/openai-prefill-needle.py --base http://localhost:8031 --model NAME
#          [--sizes 16000,64000,128000,240000] [--depth 0.9] [--max-tokens 64]
#          [--timeout 3600] [--temperature 0] [--no-thinking]
#          Prints one TSV row per size. A tilde marks an estimate from word count when usage is missing.
#          For recall, use --no-thinking (enable_thinking=false) or raise --max-tokens.
#          Only visible answer text counts. Ignore the result if reasoning used the entire budget.
#          Exit 0 after the series, including ERROR rows. Invalid arguments exit nonzero.
#          For buffered replies, use tt-model-request-log.py to measure server throughput.
import argparse
import json
import random
import string
import sys
import time
import urllib.request

WORDS_PER_LINE = 13
TOKENS_PER_WORD = 1.64  # measured on the DeepSeek V4.1 tokenizer with this ledger text (2,463 tokens for 1,500 words)


def build_prompt(target_tokens, depth, rng):
    code = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(8))
    seed = rng.getrandbits(64)
    n_lines = max(1, int(target_tokens / TOKENS_PER_WORD / WORDS_PER_LINE))
    plant_at = int(n_lines * depth)
    lines = [f"Session {seed:016x}. The following is an archive ledger."]
    for i in range(n_lines):
        if i == plant_at:
            lines.append(f"The archive code is {code}.")
        lines.append(f"Entry {i}: shelf {rng.randrange(1, 900)} holds ledger {rng.randrange(1000, 99999)} from row {rng.randrange(1, 60)} in hall {rng.randrange(1, 12)}.")
    lines.append("Question: what is the archive code? Reply with the code only.")
    words = sum(len(l.split()) for l in lines)
    return "\n".join(lines), code, words


def run(base, model, prompt, max_tokens, timeout, temperature, no_thinking=False):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    if no_thinking:
        body["enable_thinking"] = False
    if temperature is not None:
        body["temperature"] = temperature
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    first = None
    last = None
    text, n_chunks, usage = [], 0, None
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            d = json.loads(data)
            if d.get("usage"):
                usage = d["usage"]
            for ch in d.get("choices") or []:
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    if first is None:
                        first = time.time()
                    last = time.time()
                    n_chunks += 1
                    text.append(delta.get("content") or "")
    return first and first - t0, last, first, n_chunks, usage, "".join(text)


def main():
    ap = argparse.ArgumentParser(
        description="Send synthetic ledger prompts. Buffered replies distort client timing. Use the server log for throughput."
    )
    ap.add_argument("--base", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sizes", default="16000,64000,128000,240000")
    ap.add_argument("--depth", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=64,
                    help="Output budget (default 64). Raise it for retrieval if reasoning leaves no visible answer.")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--no-thinking", action="store_true",
                    help="Send enable_thinking=false for retrieval. Only visible answers count for recall.")
    a = ap.parse_args()
    rng = random.Random()
    print("target_tokens\tprompt_tokens\tttft_s\tprefill_tok_s\tgen_tokens\tdecode_tok_s\tcorrect\tanswer_head", flush=True)
    for size in [int(x) for x in a.sizes.split(",") if x.strip()]:
        prompt, code, words = build_prompt(size, a.depth, rng)
        try:
            ttft, last, first, n, usage, answer = run(a.base, a.model, prompt, a.max_tokens, a.timeout, a.temperature, a.no_thinking)
        except Exception as e:  # report and go on to the next size
            print(f"{size}\t-\t-\t-\t-\t-\tERROR\t{type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        pt = usage.get("prompt_tokens") if usage else None
        gen = usage.get("completion_tokens") if usage else n
        if ttft:
            rate = f"{pt / ttft:.1f}" if pt else f"~{words * TOKENS_PER_WORD / ttft:.1f}"
        else:
            rate = "-"
        dec = f"{(gen - 1) / (last - first):.1f}" if (gen and gen > 1 and last and first and last > first) else "-"
        ok = code in answer
        head = answer.strip().replace("\n", " ")[:60]
        print(f"{size}\t{pt if pt else '-'}\t{ttft and round(ttft, 1)}\t{rate}\t{gen}\t{dec}\t{ok}\t{head}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
