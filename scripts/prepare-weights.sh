#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Purpose: Convert the public Flash checkpoint into the CPU page store, card slices,
#          draft banks and startup routing profile. No accelerator is needed.
# Usage:   prepare-weights.sh [--download] [--recalibrate] [--dry-run]. Set paths as in common.sh.
#          PREP_THREADS controls CPU math threads (default 2). Prints progress.
#          Exits 0 on success, 2 for invalid arguments and nonzero on conversion errors.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

DRY_RUN=0
recalibrate=0
calibration='bundled channels-r256.npy and startup-code.json'
args=()
for arg in "$@"; do
    case "$arg" in
        --download) args+=(--download) ;;
        --recalibrate)
            recalibrate=1
            args+=(--recalibrate)
            calibration='recalculate channels and startup plan with 12 CPU reference prompts' ;;
        --dry-run) DRY_RUN=1 ;;
        -h|--help)
            cat <<'HELP'
Usage: scripts/prepare-weights.sh [--download] [--recalibrate] [--dry-run]

By default use the local CHECKPOINT. Pass --download to fetch the public
DeepSeek-V4.1-Flash-1017 snapshot into a fresh CHECKPOINT or resume a download.
The default uses the bundled channel table and startup plan. Pass --recalibrate
to regenerate both with the CPU reference. Only this mode reads custom prompts
from CACHE_ROOT/calibration.json, a JSON object of 12 named prompts including code.

Use a fresh SLICES directory or resume a conversion started by this script.
Trial slice stores cannot be reused. Completed layers are verified on restart.
Use fresh output directories when changing the checkpoint, mode or prompts.
Use --dry-run to print the plan and container command without executing either.
HELP
            exit 0 ;;
        *) printf 'Unknown option %s. Use --help for usage.\n' "$arg" >&2; exit 2 ;;
    esac
done

threads=${PREP_THREADS:-2}
if [[ ! $threads =~ ^[1-9][0-9]*$ ]]; then
    echo 'PREP_THREADS must be a positive integer.' >&2
    exit 2
fi
if (( ! recalibrate && ! DRY_RUN )); then
    package_data="${DS41_SCRIPTS%/*}/data"
    for file in channels-r256.npy startup-code.json; do
        require_file "$package_data/$file" "Restore the bundled inputs or use --recalibrate."
    done
fi

printf 'Checkpoint       %s\n' "$CHECKPOINT"
printf 'Calibration      %s\n' "$calibration"
printf 'Startup profile  %s/seeds.json (code)\n' "$RESIDENCY_ROOT"
printf 'Expert channels  %s/channels (rank 256)\n' "$CACHE_ROOT"
printf 'Full pages       %s (bf4-dither, 40 layers, 4 owners, 96 experts each)\n' "$PAGE_STORE"
printf 'Card slices      %s (bf2-w2, 4-bit gate/up, 2-bit down)\n' "$SLICES"
printf 'Draft banks      %s (3 stages, 128 experts each)\n' "$DRAFTS"
if (( DRY_RUN )); then
    echo 'By default, use the bundled channels and startup plan. Use --recalibrate to regenerate both.'
    echo 'Use fresh output directories when changing the checkpoint, mode or prompts.'
fi
run_in_dev env OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads" OPENBLAS_NUM_THREADS=1 \
    QWEN38_REFERENCE_BFP4_HELPER="$PAGE_STORE/libbfp4_cpu.so" \
    python3 -u "$DS41_SCRIPTS/prepare_weights.py" "${args[@]}"
