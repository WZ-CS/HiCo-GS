# Data preparation

Processed datasets and the China-Pagoda benchmark will be released separately.
Until those downloads are available, HiCo-GS expects COLMAP cameras, a sparse
point cloud, RGB images, 16-bit inverse-depth maps, and optional validity masks.

## Mill19, UrbanScene3D, and China-Pagoda

```text
SCENE_ROOT/
├── sparse/0/
│   ├── cameras.bin
│   ├── images.bin
│   ├── points3D.bin
│   └── depth_params.json
├── train/
│   ├── rgbs/
│   ├── depths/
│   └── mask/
└── val/
    └── rgbs/
```

Image stems must match across `rgbs`, `depths`, and `mask`. RGB images may use
JPEG or PNG; inverse-depth and mask files must be PNG. A training image is
assigned to the validation split when a same-named image exists under
`val/rgbs`.

For real captures, monocular inverse depth can be generated with
[Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2). Save
grayscale predictions as unsigned 16-bit PNGs under `train/depths`, then align
them to COLMAP's sparse geometry:

```bash
python utils/make_depth_scale.py \
  --base_dir /path/to/SCENE_ROOT \
  --depths_dir /path/to/SCENE_ROOT/train/depths
```

This writes `sparse/0/depth_params.json`. Masks are optional; absent masks do
not disable DNGC, but absent depth maps disable depth-supervision terms for the
corresponding views.

## MatrixCity

Follow the public MatrixCity/CityGaussian-V2 preprocessing convention:

```text
MatrixCity/
├── train/block_all/
│   ├── sparse/0/
│   ├── images/
│   ├── depth/
│   └── mask/
└── test/block_all_test/
    ├── sparse/0/
    └── images/
```

The training source path should include the literal `MatrixCity` and `train`
components because the inherited loader uses them to select the synthetic depth
layout and locate the paired test path.

## Dataset integrity

Before a long run, verify that:

1. COLMAP image names resolve to files in the selected image directory.
2. Depth maps are single-channel 16-bit PNGs at the intended training scale.
3. `depth_params.json` contains `scale` and `offset` for matching image stems.
4. The validation/test split is non-empty.
