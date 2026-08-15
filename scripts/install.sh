#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "Error: nvcc was not found. Install a CUDA 12.x toolkit before building." >&2
    exit 1
fi

python scripts/check_environment.py --skip-extensions --allow-no-gpu
if [[ -z "${TORCH_CUDA_ARCH_LIST:-}" ]] && ! python -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)'; then
    export TORCH_CUDA_ARCH_LIST="${HICOGS_CUDA_ARCH_LIST:-8.9}"
    echo "TORCH_CUDA_ARCH_LIST was unset; building for compute capability $TORCH_CUDA_ARCH_LIST."
fi
python -m pip install --no-build-isolation -e submodules/diff-gaussian-rasterization
python -m pip install --no-build-isolation -e submodules/simple-knn
python scripts/check_environment.py --allow-no-gpu

echo "HiCo-GS CUDA extensions installed successfully."
