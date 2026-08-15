#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: $0 <mill19|urbanscene3d|matrixcity|china-pagoda> <dataset> <output> [extra train.py arguments...]"
}

if [[ $# -lt 3 ]]; then
    usage >&2
    exit 2
fi

profile="$1"
dataset_path="$2"
output_path="$3"
shift 3

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
common_config="$repo_root/configs/paper/common.txt"
profile_config="$repo_root/configs/paper/$profile.txt"

if [[ ! -f "$profile_config" ]]; then
    echo "Error: unknown paper profile '$profile'." >&2
    usage >&2
    exit 2
fi
if [[ ! -d "$dataset_path" ]]; then
    echo "Error: dataset directory does not exist: $dataset_path" >&2
    exit 2
fi

read_config() {
    local config_path="$1"
    sed -e '/^[[:space:]]*#/d' -e '/^[[:space:]]*$/d' "$config_path"
}

mapfile -t common_args < <(read_config "$common_config")
mapfile -t profile_args < <(read_config "$profile_config")

gpu_count="${HICOGS_GPUS:-4}"
if [[ "$gpu_count" -ne 4 ]]; then
    echo "Warning: the paper reproduction setting uses 4 GPUs; requested $gpu_count." >&2
fi

mkdir -p "$output_path"
cd "$repo_root"
command=(
    torchrun --standalone --nnodes=1 --nproc-per-node="$gpu_count" train.py
    --source_path "$dataset_path"
    --model_path "$output_path"
    "${common_args[@]}"
    "${profile_args[@]}"
    "$@"
)

if [[ "${HICOGS_DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${command[@]}"
    printf '\n'
    exit 0
fi

"${command[@]}"
