#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Purpose: Read server-side prompt and generation timings, including when replies are buffered.
# Usage:   python3 bench/tt-model-request-log.py [SERVER_LOG] [--since UTC_TIMESTAMP]
#          Reads SERVER_LOG, then DS41_SERVER_LOG as a fallback, defaulting to server.log.
#          Prints TSV with token counts, prefill and decode times and rates, first-token latency,
#          draft acceptance and finish reason. Filter by an inclusive ISO 8601 UTC timestamp.
#          Exit 0 if any request matched, 1 for no matches or an unreadable log, 2 for invalid arguments.
import argparse
import json
import os
import sys


def main():
    ap = argparse.ArgumentParser(
        description="Summarize JSON request events using server timers. The default log is DS41_SERVER_LOG or server.log."
    )
    ap.add_argument("log", nargs="?", default=os.environ.get("DS41_SERVER_LOG", "server.log"))
    ap.add_argument("--since", default="")
    a = ap.parse_args()
    rows = 0
    print("utc\tprompt_tokens\treused\tprefill_s\tprefill_tok_s\tttft_s\tgen_tokens\tdecode_s\tdecode_tok_s\taccept\tfinish")
    with open(a.log, errors="replace") as f:
        for line in f:
            if '"event": "request"' not in line:
                continue
            try:
                d = json.loads(line[line.index("{"):])
            except (ValueError, json.JSONDecodeError):
                continue
            if d.get("event") != "request" or d.get("utc", "") < a.since:
                continue
            pt = d.get("prompt_tokens") or 0
            pre_tok = d.get("prefill_tokens") or 0
            pre_s = d.get("prefill_seconds") or 0
            pre_rate = f"{pre_tok / pre_s:.1f}" if pre_tok and pre_s else "-"
            gen = d.get("completion_tokens") or 0
            dec_s = d.get("decode_seconds") or 0
            dec_rate = d.get("tokens_per_second")
            dec_rate = f"{dec_rate:.1f}" if isinstance(dec_rate, (int, float)) else (f"{gen / dec_s:.1f}" if dec_s else "-")
            mtp = d.get("mtp") or {}
            acc = mtp.get("acceptance_rate")
            acc = f"{acc:.2f}" if isinstance(acc, (int, float)) else "-"
            ttft = d.get("ttft_seconds")
            ttft = f"{ttft:.2f}" if isinstance(ttft, (int, float)) else "-"
            print(f"{d.get('utc', '-')}\t{pt}\t{d.get('prefix_reused', 0)}\t{pre_s:.2f}\t{pre_rate}\t{ttft}\t{gen}\t{dec_s:.2f}\t{dec_rate}\t{acc}\t{d.get('finish_reason') or d.get('finish')}")
            rows += 1
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
