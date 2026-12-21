#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Purpose: Exercise the applied model and weight conversion code on the CPU.
# Usage:   scripts/test.sh [--dry-run] [--local]. Uses the development image by
#          default. With --local, PYTHON selects the host interpreter (default python3).
#          Prints the pytest summary and returns its status.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

DRY_RUN=0
local_run=0
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --local) local_run=1 ;;
        --help|-h)
            echo 'Usage: scripts/test.sh [--dry-run] [--local]'
            echo 'Set TT_METAL_HOME to the patched tree. Use --local with a CPU Python environment.'
            exit 0 ;;
        *) echo "Unknown option $arg" >&2; exit 2 ;;
    esac
done

# Bypass the upstream hardware fixtures. The server tests exercise protocol
# and session methods directly, with no HTTP listener or model weights.
interpreter="$TT_METAL_HOME/python_env/bin/python"
if (( local_run )); then interpreter=${PYTHON:-python3}; fi
# Build the optional reference helpers in scratch so the numerical tests
# exercise their native implementations even before weight preparation.
runner=$(cat <<'PY'
import os
from pathlib import Path
import sys
import tempfile

import pytest
from scripts.prepare_weights import build_helper

with tempfile.TemporaryDirectory(prefix="ds41-cpu-") as scratch:
    for name in ("bfp4", "dequant"):
        helper = Path(scratch) / f"lib{name}_cpu.so"
        build_helper(f"{name}_cpu.cpp", helper)
        os.environ[f"QWEN38_REFERENCE_{name.upper()}_HELPER"] = str(helper)
    os.environ["QWEN38_REFERENCE_DEQUANT_FUSION_HELPER"] = os.environ["QWEN38_REFERENCE_DEQUANT_HELPER"]
    sys.exit(pytest.main(sys.argv[1:]))
PY
)
suite=(env PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=-1
    "PYTHONPATH=$TT_METAL_HOME:${DS41_SCRIPTS%/*}"
    "$interpreter" -c "$runner" --noconftest --rootdir=. --import-mode=importlib
    -c /dev/null -p no:cacheprovider -q --tb=short
    "$MODEL_DIR/tests" "$MODEL_DIR/reference/tests" "$MODEL_DIR/server" "$DS41_SCRIPTS/tests")
if (( local_run )); then
    if (( DRY_RUN )); then
        printf 'cd %q && ' "$TT_METAL_HOME"
        print_command "${suite[@]}"
    else
        cd "$TT_METAL_HOME"
        exec "${suite[@]}"
    fi
else
    run_container test "${suite[@]}"
fi
