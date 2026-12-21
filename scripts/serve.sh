#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Purpose: Serve the four-card DeepSeek-V4.1-Flash preset on loopback in the foreground.
# Usage:   scripts/serve.sh [--dry-run] [CONTEXT]. PORT defaults to 8031 and CTX to 262144.
#          Writes server logs to the terminal. Returns the container exit code or an error.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

DRY_RUN=0
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    echo 'Usage: scripts/serve.sh [--dry-run] [CONTEXT]'
    echo 'Reserve all four cards before starting. This server binds to localhost only.'
    echo 'Set CTX (default 262144) and PORT (default 8031). CONTEXT overrides CTX.'
    echo 'Set DEVICE_GID to the numeric group ID required for card access, if any.'
    exit 0
fi
if [[ ${1:-} == --dry-run ]]; then DRY_RUN=1; shift; fi
if (( $# > 1 )); then echo 'Usage: scripts/serve.sh [--dry-run] [CONTEXT]' >&2; exit 2; fi
CTX=${1:-${CTX:-262144}}
PORT=${PORT:-8031}
if [[ ! $CTX =~ ^[1-9][0-9]{0,5}$ ]] || (( CTX > 262144 )); then
    echo 'Context must be an integer in 1..262144' >&2
    exit 2
fi
if [[ ! $PORT =~ ^[1-9][0-9]{0,4}$ ]] || (( PORT > 65535 )); then
    echo 'Invalid port' >&2
    exit 2
fi

device_group=()
if [[ -n ${DEVICE_GID:-} ]]; then
    if [[ ! $DEVICE_GID =~ ^[0-9]{1,10}$ ]] || (( 10#$DEVICE_GID >= 4294967295 )); then
        echo 'DEVICE_GID must be a valid numeric group ID.' >&2
        exit 2
    fi
    device_group=(--group-add "$DEVICE_GID")
fi

if (( ! DRY_RUN )); then
    for file in build/lib/{_ttnn,_ttnncpp,libtt_metal}.so ttnn/ttnn/_ttnn.so python_env/bin/python \
            tt_metal/soc_descriptors/blackhole_140_arch.yaml "$MODEL_DIR"/tt/{engram_gather,fid_evict_scan}.so; do
        require_file "$TT_METAL_HOME/$file" "Run scripts/build.sh first."
    done
    # Share the weight converter's lock. The container name excludes a second
    # server on the same Docker daemon, even with a different cache root.
    [[ -d "$CACHE_ROOT" ]] || { echo "Missing $CACHE_ROOT. Run scripts/prepare-weights.sh first." >&2; exit 1; }
    exec 9>>"$CACHE_ROOT/.prepare.lock"
    flock -n 9 || { echo 'Another process holds the cache lock' >&2; exit 1; }
    for file in "$CHECKPOINT"/{config.json,inference/config.json,encoding/encoding.py,model.safetensors.index.json} \
            "$PAGE_STORE"/{FULL-STORE-READY,weight-rounding.json,libbfp4_cpu.so} \
            "$SLICES/manifest.json" "$SLICES/.ds41-complete.json" \
            "$DRAFTS/.ds41-complete.json" "$DRAFTS"/mtp-{0,1,2}/shapes.json "$RESIDENCY_ROOT/seeds.json"; do
        require_file "$file" "Run scripts/prepare-weights.sh first."
    done
fi

# The bundled order is a JSON array. Only a per-prompt inventory needs separate
# routing traces. The model checks the exact order or validates all traces.
if [[ -f "$RESIDENCY_ROOT/seeds.json" ]]; then
    seed_kind=$(python3 -c 'import json, sys; print(type(json.load(sys.stdin)).__name__)' < "$RESIDENCY_ROOT/seeds.json")
    if [[ "$seed_kind" == list ]]; then
        PICKS_ROOT=
    elif [[ "$seed_kind" != dict ]]; then
        echo 'Invalid startup order. Run scripts/prepare-weights.sh first.' >&2
        exit 1
    elif (( ! DRY_RUN )) && [[ ! -d "$PICKS_ROOT" ]]; then
        echo "Missing routing traces in $PICKS_ROOT" >&2
        exit 1
    fi
elif (( DRY_RUN )); then
    PICKS_ROOT=
fi

# Pass only the preset switches. Host-side tuning variables would change the model.
serve_options=(
    --name ds41-blackhole --network host --stop-timeout 60
    "${device_group[@]}"
    --ulimit memlock=203073081344:203073081344 --cap-add SYS_NICE
    --device /dev/tenstorrent -v /dev/hugepages-1G:/dev/hugepages-1G
    -e DS41_HW_LEASE=1 -e DS41_DEVICE_LEASE=1 -e TT_VISIBLE_DEVICES=0,1,2,3
    -e DS41_HC_STAGES=fused -e "QWEN38_REFERENCE_BFP4_HELPER=$PAGE_STORE/libbfp4_cpu.so"
    -e QWEN38_DS41_ATTENTION_GRID=8x8
    -e QWEN38_DS41_HC_FAST=1
    -e QWEN38_DS41_HOST_PIPE=1
    -e QWEN38_DS41_SEGMENT_FUSE=1
    -e QWEN38_DS41_PAGER_GAP=1
    -e QWEN38_DS41_HEAT_CACHE=1
    -e QWEN38_DS41_ROW_HEADS=1
    -e QWEN38_DS41_RING_PLACE=1
    -e QWEN38_DS41_SHARED_SPLIT=1
    -e QWEN38_DS41_ATTN_LINEARS=1
    -e QWEN38_DS41_ENGRAM_GATHER=1
    -e QWEN38_DS41_WRITE_CACHE=1
    -e QWEN38_DS41_MARKOV_RESIDENT=1
    -e QWEN38_DS41_MARKOV_DIRECT=1
    -e QWEN38_DS41_FINISH_PIPE=1
    -e QWEN38_DS41_ROUTE_PIPE=1
    -e QWEN38_DS41_ENGRAM_PUSH=1
    -e QWEN38_DS41_LOOKUP_PIPE=1
    -e QWEN38_DS41_DRAFT_BUF=1
    -e QWEN38_DS41_TOPK_LIVE=1
    -e QWEN38_DS41_DRAFT_HEAD_BF8=1
    -e QWEN38_DS41_PAGER_SPARE=1
    -e QWEN38_DS41_BATCH_ROW_LENGTHS=1
    -e QWEN38_DS41_HC_BAND_FAST_SINKHORN=1
    -e QWEN38_DS41_INDEX_LIVE_BANDS=1
    -e QWEN38_DS41_HC_BAND_FOLD_SHARDS=8
    -e QWEN38_DS41_TOPK_ROWS=1
    -e QWEN38_DS41_PROMPT_PREP_PIPE=1
    -e QWEN38_DS41_NARROW_PUBLISH=1
    -e QWEN38_DS41_SOFTMAX_FUSE=1
    -e QWEN38_DS41_ENGRAM_DEADLINES=1
    -e QWEN38_DS41_BOUNDED_WRITES=1
    -e QWEN38_DS41_DEVICE_METADATA=1
    -e QWEN38_DS41_SHARED_PACKED_FUSE=1
    -e QWEN38_DS41_SELECT_CORES=80
    -e QWEN38_ATTN_SOFTMAX_WIDTH_SHARDS=8
    -e QWEN38_ROPE_ROW_STRIPES=4
    -e QWEN38_ROPE_STACK2=1
    -e QWEN38_DS41_HC_ROW_GROUPS=3
    -e QWEN38_DS41_HC_SINKHORN_ROW_PARALLEL=1
    -e QWEN38_DS41_INDEX_SELECTOR=1
    -e QWEN38_DS41_ATTN_RMS_OFFSET=1
    -e QWEN38_DS41_WOB_PARTS=1
    -e QWEN38_DS41_MOE_GATHER_PERSIST=1
    -e QWEN38_DS41_COMPRESSOR_BLOCK40=1
    -e QWEN38_DS41_HC_PROMPT_FOLD_SHARDS=32
    -e QWEN38_DS41_HC_PROMPT_SINKHORN_ROWS=1
    -e QWEN38_DS41_QKPV_JIT_N4=1
    -e QWEN38_DS41_FID_STATS=1
    -e QWEN38_DS41_FID_GATES=1
    -e QWEN38_DS41_FID_ESC_TRIGGER=close
    -e QWEN38_DS41_FID_ESC_CLOSE_RANK=3
    -e QWEN38_DS41_FID_ESC_RANKS=6
    -e QWEN38_DS41_FID_PIN_SINKS=1
    -e QWEN38_DS41_FID_EVICT=adaptive
    -e QWEN38_DS41_GUARD=1
    -e QWEN38_DS41_GUARD_MIN_TOKENS=4096
    -e QWEN38_DS41_GUARD_EVERY=64
    -e QWEN38_DS41_GUARD_PATIENCE=4
    -e QWEN38_DS41_GUARD_ACT=1
    -e QWEN38_DS41_QKPV_NATIVE_N4=1
    -e QWEN38_DS41_FMT_FUSE=1
    -e QWEN38_DS41_HC_WEIGHT_SHARE=1
    -e QWEN38_DS41_ROUTE_BOOK_CACHE=1
    -e QWEN38_DS41_ENGRAM_INLINE_DISPATCH=1
    -e QWEN38_DS41_MOE_CAP96=1
    -e QWEN38_DS41_MOE_DIRECT_SLOT=1
    -e QWEN38_DS41_PROMPT_WRITE_EARLY=1
    -e QWEN38_DS41_HOST_ROLES_DECODE=1
    -e QWEN38_DS41_ENGRAM_HASH_LAST=1
    -e QWEN38_DS41_ENGRAM_ADVISE=1
    -e QWEN38_DS41_MOE_HELPERS=1
    -e QWEN38_DS41_DSML_REPAIR=1
    -e QWEN38_DS41_DSML_CONSTRAIN=1
    -e QWEN38_DS41_DSML_RESAMPLE=1
    -e QWEN38_DS41_DSML_RESAMPLE_MAX=2
    -e QWEN38_DS41_MESH_LOCK_SPLIT=1
    -e QWEN38_DS41_ROUTE_BOOK_NATIVE=1
    -e QWEN38_DS41_SESSION_LCP=1
    -e QWEN38_DS41_SESSION_SLOTS=3
    -e QWEN38_DS41_DRAFT_DEVICE_HANDOFF=1
    -e QWEN38_DS41_PREFIX_MARK_STRIDE=4096
    -e QWEN38_DS41_PREFIX_MARK_GB=1
)

# Smaller allocations still use the same device index capacity and row plans.
run_container serve env -u DS41_SOFTMAX_NOMAX -u QWEN38_DS41_SOFTMAX_NOMAX -u QWEN38_DS41_ENGRAM_EARLY \
    "$TT_METAL_HOME/python_env/bin/python" -m models.demos.blackhole.deepseek_v41.server.main \
    --model ds41 --engine device --checkpoint "$CHECKPOINT" --cache-root "$CACHE_ROOT" \
    --page-store-root "$PAGE_STORE" --allocated-context "$CTX" --threads 8 --decode-mode native \
    --expert-slots 13 --late-expert-slots 96 --late-expert-from 36 \
    --source-cache-mode full --retain-source-pages on --source-verify-workers 4 --source-headroom-bytes 12884901888 \
    --serving-pieces --routed-fp32 on --bias 0.005 \
    --residency-seed-profile code --residency-seed-root "$RESIDENCY_ROOT" --engram-lock-mode off \
    --host localhost --port "$PORT" --zero-stall --zero-stall-batch-publication --zero-stall-pager-queue 1 \
    --zero-stall-publication-mode rolling --device-index-capacity 262144 --device-token-max \
    --trace-region-bytes 134217728 --mtp --mtp-experts device --mtp-cache "$DRAFTS" --mtp-drafts 4 \
    --card-slices "$SLICES" --prefill-rows 32 --prefill-keep-rows 2668 --prefill-read-ahead --prefill-dense \
    --route-check --mtp-redraft 4 --mtp-redraft-min 0.5 --mtp-plans 5 9 --greedy-markup off \
    --default-min-p 0.05 --row-select per-row --prefill-select per-row
