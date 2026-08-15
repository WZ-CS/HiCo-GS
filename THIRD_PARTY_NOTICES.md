# Third-party notices

HiCo-GS is implemented on top of
[CityGS-X](https://github.com/gyy456/CityGS-X), whose implementation builds on
the Gaussian Splatting ecosystem. Source files retain their original copyright
and attribution notices.

The repository contains or derives code from the following projects:

- [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
  including the rasterizer, simple KNN extension, evaluation utilities, and the
  non-commercial research license reproduced in `LICENSE.md`.
- [CityGS-X](https://github.com/gyy456/CityGS-X), the direct codebase on which
  HiCo-GS was implemented.
- [Grendel-GS](https://github.com/nyu-systems/Grendel-GS), for distributed
  Gaussian Splatting infrastructure inherited through CityGS-X.
- [Octree-GS](https://github.com/city-super/Octree-GS), for the
  level-of-detail anchor representation inherited through CityGS-X.
- [PGSR](https://github.com/zju3dv/PGSR), for geometry-related rendering ideas
  inherited through CityGS-X.
- [PlenOctrees](https://github.com/sxyu/plenoctree), whose spherical harmonic
  code in `utils/sh_utils.py` retains its BSD-style notice.
- [GLM](https://github.com/g-truc/glm), vendored under the rasterizer's
  `third_party` directory and available under its MIT-compatible terms.
- [stb](https://github.com/nothings/stb), whose image writer header includes
  its own MIT/public-domain dual-license notice.
- [LPIPS](https://github.com/richzhang/PerceptualSimilarity), whose pretrained
  weights are downloaded on first metric evaluation under its own terms.

External Python packages are not redistributed by this repository and remain
subject to their respective licenses.
