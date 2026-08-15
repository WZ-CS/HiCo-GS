# Contributing

Thank you for helping improve HiCo-GS. Bug reports, reproducibility reports,
documentation fixes, and focused pull requests are welcome.

## Before opening an issue

1. Confirm that the problem occurs with the pinned reference environment.
2. Run `python scripts/check_environment.py` and include its output.
3. Search existing issues for the same dataset, GPU, or CUDA combination.
4. Remove private dataset paths, credentials, and large binary artifacts.

For training failures, include the complete command, `args.json`, GPU model,
driver/CUDA versions, world size, and the shortest relevant log excerpt. For
quality discrepancies, also include the dataset scene, split, checkpoint
iteration, and metric JSON.

## Pull requests

- Keep changes narrowly scoped and explain their effect on reproducibility.
- Preserve existing attribution and the non-commercial research license.
- Do not commit datasets, checkpoints, generated PLY files, logs, native build
  products, or personal absolute paths.
- Add or update tests when changing configuration, loss, checkpoint, or data
  loading behavior.
- Run the checks below before submitting:

```bash
python scripts/check_release.py
python -m unittest discover -s tests -v
bash -n scripts/*.sh
```

Algorithmic changes should report the affected paper configuration and results.
Formatting-only rewrites of inherited CUDA/distributed code are discouraged
because they make provenance and regression review harder.
