#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Purpose: Replay chat completion requests and time the stream as it arrives at the client.
# Usage:   python3 bench/openai-request-replay-speed.py --base http://localhost:8031 REQUEST.json [REQUEST.json ...]
#          [--repeat N] [--max-tokens N] [--timeout S] [--show-text N]
#          Reads a JSON request body per file and turns on streaming with usage counts.
#          Prints TSV with first-token time, output count, delivery rates, finish reason and a text sample.
#          The first 300 tokens are estimated from the character count of each chunk (marked with a tilde).
#          Exit 0 after the series, including ERROR rows. Invalid arguments or unreadable input exit nonzero.
#          For buffered replies, use tt-model-request-log.py to measure server throughput.
import argparse
import json
import os
import sys
import time
import urllib.request


def replay(base, body, timeout):
    body = dict(body)
    body["stream"] = True
    body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(base.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    chunks = []  # (time, chars)
    text, usage, finish = [], None, None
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
                if ch.get("finish_reason"):
                    finish = ch["finish_reason"]
                delta = ch.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    chunks.append((time.time(), len(piece)))
                    text.append(piece)
    return t0, chunks, usage, finish, "".join(text)


def main():
    ap = argparse.ArgumentParser(
        description="Replay chat requests. Buffered replies distort client timing. Use the server log for throughput."
    )
    ap.add_argument("--base", required=True)
    ap.add_argument("requests", nargs="+")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--show-text", type=int, default=60)
    a = ap.parse_args()
    print("name\trun\tttft_s\tgen_tokens\tdecode_tok_s\tfirst300_tok_s\tfinish\ttext_head", flush=True)
    for path in a.requests:
        body = json.load(open(path))
        if a.max_tokens:
            body["max_tokens"] = a.max_tokens
        name = os.path.basename(path)
        for run in range(1, a.repeat + 1):
            try:
                t0, chunks, usage, finish, text = replay(a.base, body, a.timeout)
            except Exception as e:  # report and go on
                print(f"{name}\t{run}\t-\t-\t-\t-\tERROR\t{type(e).__name__}: {str(e)[:120]}", flush=True)
                continue
            if not chunks:
                print(f"{name}\t{run}\t-\t0\t-\t-\t{finish}\t(no text)", flush=True)
                continue
            ttft = chunks[0][0] - t0
            gen = (usage or {}).get("completion_tokens") or len(chunks)
            span = chunks[-1][0] - chunks[0][0]
            dec = f"{(gen - 1) / span:.1f}" if gen > 1 and span > 0 else "-"
            total_chars = sum(c for _, c in chunks) or 1
            f300 = "-"
            if gen > 300:
                cum = 0
                for t, c in chunks:
                    cum += c
                    if gen * cum / total_chars >= 300:
                        if t > chunks[0][0]:
                            f300 = f"~{299 / (t - chunks[0][0]):.1f}"
                        break
            head = text.strip().replace("\n", " ")[:a.show_text]
            print(f"{name}\t{run}\t{ttft:.2f}\t{gen}\t{dec}\t{f300}\t{finish}\t{head}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
