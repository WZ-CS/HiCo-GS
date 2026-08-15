#!/usr/bin/env python3
"""Validate the core HiCo-GS runtime and compiled CUDA extensions."""

import argparse
import importlib
from importlib import metadata
import platform
import sys


REQUIRED_MODULES = (
    "cv2",
    "einops",
    "jaxtyping",
    "kornia",
    "numpy",
    "open3d",
    "PIL",
    "plyfile",
    "psutil",
    "pytorch3d",
    "scipy",
    "torch_scatter",
    "torchvision",
    "tqdm",
)
EXTENSION_MODULES = ("diff_gaussian_rasterization", "simple_knn._C")
REFERENCE_VERSIONS = {
    "torch": "2.1.0+cu121",
    "torchvision": "0.16.0+cu121",
    "torch-scatter": "2.1.2+pt21cu121",
    "numpy": "1.24.1",
    "open3d": "0.11.0",
    "pytorch3d": "0.3.0",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-extensions", action="store_true")
    parser.add_argument("--allow-no-gpu", action="store_true")
    args = parser.parse_args()

    print(f"Python: {platform.python_version()}")
    if sys.version_info[:2] != (3, 8):
        print("Error: the reference environment requires Python 3.8.", file=sys.stderr)
        return 1

    try:
        import torch
    except ImportError as error:
        print(f"Error: unable to import PyTorch: {error}", file=sys.stderr)
        return 1

    print(f"PyTorch: {torch.__version__} (CUDA runtime {torch.version.cuda})")
    failures = []
    modules = REQUIRED_MODULES
    if not args.skip_extensions:
        modules += EXTENSION_MODULES
    for module_name in modules:
        try:
            importlib.import_module(module_name)
        except Exception as error:  # Import failures can originate in native modules.
            failures.append(f"{module_name}: {error}")

    for distribution_name, expected_version in REFERENCE_VERSIONS.items():
        try:
            installed_version = metadata.version(distribution_name)
        except metadata.PackageNotFoundError:
            failures.append(f"{distribution_name}: package metadata not found")
            continue
        if installed_version != expected_version:
            failures.append(
                f"{distribution_name}: expected {expected_version}, found {installed_version}"
            )

    if failures:
        print("Error: dependency checks failed:", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        return 1

    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name(0)}")
    elif args.allow_no_gpu:
        print("Warning: no CUDA device is currently available; GPU execution was not tested.")
    else:
        print("Error: no CUDA device is available.", file=sys.stderr)
        return 1

    print("Environment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
