#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Purpose: Build tt-metal, TTNN, the Python environment and the host helpers without devices.
# Usage:   scripts/build.sh [--dry-run] [--rebuild-venv]. Override IMAGE, TT_METAL_HOME, DEV_HOME or
#          CMAKE_BUILD_PARALLEL_LEVEL. Prints build output and exits nonzero on failure.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"

DRY_RUN=0
venv_args=()
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY_RUN=1 ;;
        --rebuild-venv) venv_args=(--force) ;;
        --help|-h)
            echo 'Usage: scripts/build.sh [--dry-run] [--rebuild-venv]'
            echo 'Use a dedicated clone with the overlay applied. The upstream Python installer sets up a Git pre-commit hook.'
            echo 'Set CMAKE_BUILD_PARALLEL_LEVEL to limit build parallelism (default 4).'
            echo "--rebuild-venv replaces the clone's python_env, including any local changes, without prompting."
            exit 0 ;;
        *) echo 'Usage: scripts/build.sh [--dry-run] [--rebuild-venv]' >&2; exit 2 ;;
    esac
done
CMAKE_BUILD_PARALLEL_LEVEL=${CMAKE_BUILD_PARALLEL_LEVEL:-4}
if [[ ! $CMAKE_BUILD_PARALLEL_LEVEL =~ ^[1-9][0-9]*$ ]]; then
    echo 'CMAKE_BUILD_PARALLEL_LEVEL must be a positive integer' >&2
    exit 2
fi

# Send only the dependency installer and its inputs to the image builder.
context=(tar -cf - -C "$DS41_SCRIPTS" Dockerfile -C "$TT_METAL_HOME"
    install_dependencies.sh tt_metal/sfpi-info.sh tt_metal/sfpi-version)
image_build=(docker build --build-arg "DEV_UID=$(id -u)" -t "$IMAGE" -)
if (( DRY_RUN )); then
    printf '%q ' "${context[@]}"
    printf '| '
    print_command "${image_build[@]}"
else
    if [[ ! -d "$TT_METAL_HOME/.git" ]]; then
        echo 'Use a dedicated tt-metal clone so the container can initialize submodules.' >&2
        exit 1
    fi
    require_file "$TT_METAL_HOME/ttnn/cpp/ttnn-nanobind/ds41_route_book.cpp" "Apply the overlay first."
    require_file "$TT_METAL_HOME/$MODEL_DIR/tt/engram_gather.c" "Apply the overlay first."
    require_file "$TT_METAL_HOME/$MODEL_DIR/tt/fid_evict_scan.c" "Apply the overlay first."
    "${context[@]}" | "${image_build[@]}"
fi

run_container build bash -euo pipefail -c "$(cat <<'BUILD'
git submodule update --init tt_metal/third_party/umd tt_metal/third_party/tracy tt_metal/third_party/tt-cluster-descriptors
nice -n 10 ./build_metal.sh --release
# Only --rebuild-venv supplies arguments to the upstream installer.
if (( $# )) || [[ ! -x python_env/bin/python ]]; then
    ./create_venv.sh "$@"
else
    echo 'Reusing python_env. If setup was interrupted, scripts/build.sh --rebuild-venv replaces it.'
fi
(
    cd models/demos/blackhole/deepseek_v41/tt
    cc -O3 -march=x86-64-v3 -shared -fPIC -o engram_gather.so.tmp engram_gather.c -lpthread
    cc -O3 -march=x86-64-v3 -shared -fPIC -o fid_evict_scan.so.tmp fid_evict_scan.c -lm
    mv engram_gather.so.tmp engram_gather.so
    mv fid_evict_scan.so.tmp fid_evict_scan.so
)
export PYTHONPATH="$TT_METAL_HOME:$TT_METAL_HOME/ttnn"
export LD_LIBRARY_PATH="$TT_METAL_HOME/build/lib"
python_env/bin/python - <<'PY'
from PIL import Image
from safetensors import safe_open
from sympy import isprime
from torch import float4_e2m1fn_x2, float8_e8m0fnu
from transformers import AutoTokenizer
import ttnn
from ttnn.experimental import moe_compute_utils
for symbol in ("NativeMoEResidency", "NativeMoETokenRunner",
               "experimental_book_resident_routes", "experimental_write_device_regions"):
    getattr(ttnn._ttnn.tensor, symbol)
print("Python dependencies and native TTNN bindings loaded.")
PY
BUILD
)" ds41-build "${venv_args[@]}"
