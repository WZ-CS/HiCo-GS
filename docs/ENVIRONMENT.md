# Reference environment

The paper experiments used the local Conda environment `citygs-x` with:

| Component | Version |
|---|---|
| OS used for development | Ubuntu 20.04 |
| Python | 3.8.20 |
| PyTorch | 2.1.0+cu121 |
| torchvision / torchaudio | 0.16.0+cu121 / 2.1.0+cu121 |
| torch-scatter | 2.1.2+pt21cu121 |
| CUDA runtime reported by PyTorch | 12.1 |
| CUDA toolkit used on the reference machine | 12.0 |
| GCC | 9.4.0 |
| GPUs | 4 x NVIDIA RTX 4090 |

The exact direct Python dependencies are pinned in `requirements.txt`. A recent
CUDA 12.x toolkit with `nvcc` is required to compile the two included native
extensions. The toolkit does not need to have the same minor version as the
CUDA runtime embedded in the PyTorch wheel, but incompatible compiler/toolkit
combinations may require local adjustment.

The installer defaults to CUDA compute capability `8.9` (RTX 4090) when PyTorch
cannot detect a visible GPU during compilation. For another GPU, set
`HICOGS_CUDA_ARCH_LIST` (or PyTorch's standard `TORCH_CUDA_ARCH_LIST`) before
running the installer.

## Installation

```bash
conda env create -f environment.yml
conda activate hicogs
./scripts/install.sh
```

`pytorch3d==0.3.0` matches the experiment environment. If no compatible wheel
is available for your platform, install that release from its official source
before running `scripts/install.sh`.

Validate an existing environment with:

```bash
python scripts/check_environment.py
```

For documentation or CI hosts without an NVIDIA device, use
`--allow-no-gpu`; this verifies imports but does not establish that training
works.
