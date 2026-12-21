#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Purpose: Share paths and container mounts across build, conversion and inference.
# Usage:   Source this file from a launcher. Set DRY_RUN=1 to print commands without running them.

DS41_SCRIPTS=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
TT_METAL_HOME=${TT_METAL_HOME:-"$HOME/tt-metal"}
CACHE_ROOT=${CACHE_ROOT:-"$HOME/.cache/ds41"}
CHECKPOINT=${CHECKPOINT:-"$CACHE_ROOT/DeepSeek-V4.1-Flash-1017"}
PAGE_STORE=${PAGE_STORE:-"$CACHE_ROOT/bf4-dither"}
SLICES=${SLICES:-"$CACHE_ROOT/r256-w2b2"}
DRAFTS=${DRAFTS:-"$CACHE_ROOT/dspark-bfp4"}
RESIDENCY_ROOT=${RESIDENCY_ROOT:-"$CACHE_ROOT/reference/residency"}
DEV_HOME=${DEV_HOME:-"$CACHE_ROOT/dev-home"}
IMAGE=${IMAGE:-ds41-dev:22.04}

# Keep host and container paths identical, even when a cache is on another disk.
for var in TT_METAL_HOME CACHE_ROOT CHECKPOINT PAGE_STORE SLICES DRAFTS RESIDENCY_ROOT DEV_HOME DS41_SCRIPTS; do
    value=$(realpath -m -- "${!var}")
    if [[ "$value" == / || "$value" == *:* || "$value" == *$'\n'* ]]; then
        echo "Invalid mount path for $var" >&2
        exit 2
    fi
    printf -v "$var" '%s' "$value"
done
unset var value
PICKS_ROOT=${RESIDENCY_ROOT%/*}/picks
MODEL_DIR=models/demos/blackhole/deepseek_v41

require_file() {
    if [[ ! -f "$1" ]]; then
        printf 'Missing %s. %s\n' "$1" "$2" >&2
        exit 1
    fi
}

# Print shell-quoted argv so dry runs also show environment values and mount modes.
print_command() {
    printf '%q ' "$@"
    printf '\n'
}

run_container() {
    local mode=$1
    shift
    local container_home=$DEV_HOME
    if [[ "$mode" == test ]]; then container_home=/tmp; fi
    local -a cmd=(docker run --rm --init --user "$(id -u):$(id -g)"
        --workdir "$TT_METAL_HOME" -e "HOME=$container_home" -e "TT_METAL_HOME=$TT_METAL_HOME")
    local -a writable=("$TT_METAL_HOME" "$DEV_HOME") readonly_dirs=()
    local package_data="${DS41_SCRIPTS%/*}/data"
    local dir name
    if [[ "$mode" == build ]]; then
        cmd+=(-e "CMAKE_BUILD_PARALLEL_LEVEL=$CMAKE_BUILD_PARALLEL_LEVEL")
    elif [[ "$mode" == test ]]; then
        writable=()
        # The virtual environment may link to a Python runtime under DEV_HOME.
        readonly_dirs+=("$TT_METAL_HOME" "$DEV_HOME" "$DS41_SCRIPTS" "$package_data")
        cmd+=(--network none -e "LD_LIBRARY_PATH=$TT_METAL_HOME/build/lib")
    else
        writable+=("$CACHE_ROOT")
        cmd+=(-e "CACHE_ROOT=$CACHE_ROOT" -e "TT_METAL_RUNTIME_ROOT=$TT_METAL_HOME"
            -e "PYTHONPATH=$TT_METAL_HOME:$TT_METAL_HOME/ttnn"
            -e "LD_LIBRARY_PATH=$TT_METAL_HOME/build/lib"
            -e PYTHONDONTWRITEBYTECODE=1)
        if [[ "$mode" == prepare ]]; then
            writable+=("$CHECKPOINT" "$PAGE_STORE" "$SLICES" "$DRAFTS" "$RESIDENCY_ROOT" "$PICKS_ROOT")
            readonly_dirs+=("$DS41_SCRIPTS")
            # Recalibration can also run in a checkout without the optional data directory.
            if [[ -d "$package_data" ]]; then readonly_dirs+=("$package_data"); fi
            for name in CHECKPOINT PAGE_STORE SLICES DRAFTS RESIDENCY_ROOT DS41_SCRIPTS; do
                cmd+=(-e "$name=${!name}")
            done
            cmd+=(-e "VIRTUAL_ENV=$TT_METAL_HOME/python_env"
                -e "PATH=$TT_METAL_HOME/python_env/bin:/usr/local/bin:/usr/bin:/bin")
        elif [[ "$mode" == serve ]]; then
            writable+=("$PAGE_STORE")
            readonly_dirs+=("$CHECKPOINT" "$SLICES" "$DRAFTS" "$RESIDENCY_ROOT")
            if [[ -n "$PICKS_ROOT" ]]; then readonly_dirs+=("$PICKS_ROOT"); fi
            cmd+=("${serve_options[@]}")
        else
            echo "Unknown container mode: $mode" >&2
            exit 2
        fi
    fi

    if [[ ${DRY_RUN:-0} != 1 ]]; then
        require_file "$TT_METAL_HOME/$MODEL_DIR/server/main.py" "Apply the overlay first."
        if [[ "$mode" == prepare || "$mode" == test ]]; then
            require_file "$TT_METAL_HOME/python_env/bin/python" "Run scripts/build.sh first."
        fi
        if [[ "$mode" == test && ! -d "$package_data" ]]; then
            echo "Missing package directory $package_data" >&2
            exit 1
        fi
        if (( ${#writable[@]} )) && [[ "$mode" != serve ]]; then
            mkdir -p -- "${writable[@]}"
        fi
    fi
    local -A mounted=()
    for dir in "${writable[@]}"; do
        [[ -z ${mounted[$dir]:-} ]] || continue
        cmd+=(-v "$dir:$dir")
        mounted[$dir]=rw
    done
    for dir in "${readonly_dirs[@]}"; do
        if [[ ${mounted[$dir]:-} == rw ]]; then
            echo "Use a separate path for the read-only mount $dir" >&2
            exit 2
        fi
        [[ -z ${mounted[$dir]:-} ]] || continue
        cmd+=(-v "$dir:$dir:ro")
        mounted[$dir]=ro
    done
    cmd+=("$IMAGE" "$@")
    if [[ ${DRY_RUN:-0} == 1 ]]; then
        print_command "${cmd[@]}"
    elif [[ "$mode" == serve ]]; then
        exec "${cmd[@]}"
    else
        "${cmd[@]}"
    fi
}

# Weight preparation uses the built Python environment and never requests a device.
run_in_dev() {
    run_container prepare "$@"
}
