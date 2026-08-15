#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "Usage: $0 <dataset> <trained-model> [extra render.py arguments...]" >&2
    exit 2
fi

dataset_path="$1"
model_path="$2"
shift 2

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

python render.py \
    --source_path "$dataset_path" \
    --model_path "$model_path" \
    --iteration 30000 \
    --skip_train \
    --eval \
    "$@"
python metrics.py --model_paths "$model_path" --mode test
