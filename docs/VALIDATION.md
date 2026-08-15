# Release validation

Validation recorded on 2026-08-15 against the local `citygs-x` reference
environment.

## Passed

- Dependency and version check: Python 3.8.20, PyTorch 2.1.0+cu121,
  torchvision 0.16.0+cu121, torch-scatter 2.1.2+pt21cu121, NumPy 1.24.1,
  Open3D 0.11.0, and PyTorch3D 0.3.0.
- Offline Conda/libmamba dry-run for `environment.yml`.
- Clean out-of-tree builds of `diff-gaussian-rasterization` and `simple-knn`
  for CUDA compute capability 8.9.
- Import of both newly built native modules; rasterizer block geometry reported
  as `(16, 16, 256)`.
- Dependency-free source-release integrity scan and Python AST parsing.
- 16 CPU unit tests covering paper CLI defaults/profiles, safe saved-config
  loading, checkpoint shard validation, camera-sampler restoration, DNGC losses,
  and deterministic metric input handling.
- Help smoke tests for training, rendering, mesh extraction, image metrics,
  geometry F1, multi-view preprocessing, and depth-scale alignment.
- Dry-run expansion of all four paper training profiles.
- Source/release hash equality for the supplied CLCA function body. The release
  guard for `--disable_clca` sits outside that function.

## Hardware-blocked checks

The validation host could not connect to its NVIDIA driver, so
`torch.cuda.is_available()` was false. Consequently, an end-to-end training
step, distributed checkpoint round trip on four GPUs, final rendering, and mesh
extraction could not be executed during packaging. Native CUDA compilation and
dynamic module loading succeeded, but those are not substitutes for the
hardware tests above.

Run the following on the target 4 x RTX 4090 machine before tagging the first
public release:

```bash
python scripts/check_environment.py
./scripts/train.sh mill19 /path/to/a/small/validated/scene /path/to/smoke-output \
  --iterations 8 --test_iterations 8 --save_iterations 8 \
  --checkpoint_iterations 4
```

Then resume the checkpoint with the same four-process world size and render the
saved iteration. Do not compare the short smoke run's quality with paper
metrics.
