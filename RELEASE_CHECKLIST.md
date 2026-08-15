# Public release checklist

## Completed in this release candidate

- [x] Isolated fresh repository content; no original Git history.
- [x] Training outputs, datasets, checkpoints, caches, compiled binaries, and
      personal absolute paths excluded.
- [x] Paper defaults fixed at 30k iterations, batch size 4, four GPUs, and five
      offsets per anchor.
- [x] CLCA implementation preserved from the supplied workspace.
- [x] Pinned environment, clean CUDA builds, scripts, tests, CI, documentation,
      citation, license, and third-party notices.
- [x] Fresh local Git repository with no remote configured.

## Required before the first GitHub push/tag

- [ ] Run the GPU smoke/round-trip procedure in `docs/VALIDATION.md`.
- [ ] Supply the new HiCo-GS GitHub repository URL and update `CITATION.cff` if
      desired.
- [ ] Add the arXiv identifier/link when public.
- [ ] Decide the first release version and replace `Unreleased` in
      `CHANGELOG.md`.

## Later assets

- [ ] Publish pretrained checkpoints with checksums and model cards.
- [ ] Publish processed benchmark data and China-Pagoda with checksums, terms,
      split manifests, and data documentation.
