#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact george.drettakis@inria.fr
#

from argparse import ArgumentParser
import json
from pathlib import Path

from PIL import Image
import torch
from torchvision import transforms
import torchvision.transforms.functional as tf
from tqdm import tqdm

from lpipsPyTorch.modules.lpips import LPIPS
from utils.image_utils import psnr
from utils.loss_utils import ssim


def read_images(renders_dir: Path, gt_dir: Path, resize_factor: float):
    """Load matching rendered/ground-truth images in deterministic order."""
    if resize_factor <= 0:
        raise ValueError("resize_factor must be positive")
    if not renders_dir.is_dir() or not gt_dir.is_dir():
        raise FileNotFoundError(
            f"Expected render and ground-truth directories: {renders_dir}, {gt_dir}"
        )

    image_names = sorted(
        path.name
        for path in renders_dir.iterdir()
        if path.is_file() and (gt_dir / path.name).is_file()
    )
    if not image_names:
        raise RuntimeError(f"No matching evaluation images found in {renders_dir}")

    renders = []
    ground_truth = []
    print("Reading images from", renders_dir)
    for name in image_names:
        with Image.open(renders_dir / name) as render_file:
            render = render_file.convert("RGB")
        with Image.open(gt_dir / name) as gt_file:
            gt = gt_file.convert("RGB")

        if resize_factor != 1.0:
            size = (
                max(1, round(render.height / resize_factor)),
                max(1, round(render.width / resize_factor)),
            )
            resize = transforms.Resize(
                size, interpolation=transforms.InterpolationMode.BILINEAR
            )
            render = resize(render)
            gt = resize(gt)

        renders.append(tf.to_tensor(render).unsqueeze(0)[:, :3])
        ground_truth.append(tf.to_tensor(gt).unsqueeze(0)[:, :3])
    return renders, ground_truth, image_names


def evaluate(model_paths, mode: str, resize_factor: float):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating on {device}")
    lpips_model = LPIPS(net_type="vgg", version="0.1").to(device).eval()

    for scene_name in model_paths:
        scene_dir = Path(scene_name)
        test_dir = scene_dir / mode
        if not test_dir.is_dir():
            raise FileNotFoundError(f"Evaluation directory does not exist: {test_dir}")

        print("Scene:", scene_dir)
        scene_results = {}
        scene_per_view = {}
        method_dirs = sorted(path for path in test_dir.iterdir() if path.is_dir())
        for method_dir in method_dirs:
            print("Method:", method_dir.name)
            renders, ground_truth, image_names = read_images(
                method_dir / "renders", method_dir / "gt", resize_factor
            )

            ssims = []
            psnrs = []
            lpipss = []
            with torch.no_grad():
                for render, gt in tqdm(
                    zip(renders, ground_truth),
                    total=len(renders),
                    desc="Metric evaluation",
                ):
                    render = render.to(device)
                    gt = gt.to(device)
                    ssims.append(ssim(render, gt).item())
                    psnrs.append(psnr(render, gt).item())
                    lpipss.append(lpips_model(render, gt).item())

            values = {
                "SSIM": float(torch.tensor(ssims).mean()),
                "PSNR": float(torch.tensor(psnrs).mean()),
                "LPIPS": float(torch.tensor(lpipss).mean()),
            }
            scene_results[method_dir.name] = values
            scene_per_view[method_dir.name] = {
                "SSIM": dict(zip(image_names, ssims)),
                "PSNR": dict(zip(image_names, psnrs)),
                "LPIPS": dict(zip(image_names, lpipss)),
            }
            print(
                f"  SSIM: {values['SSIM']:.7f}\n"
                f"  PSNR: {values['PSNR']:.7f}\n"
                f"  LPIPS: {values['LPIPS']:.7f}\n"
            )

        with (scene_dir / f"results_{mode}.json").open("w", encoding="utf-8") as output:
            json.dump(scene_results, output, indent=2)
        with (scene_dir / f"per_view_{mode}.json").open("w", encoding="utf-8") as output:
            json.dump(scene_per_view, output, indent=2)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate rendered HiCo-GS images")
    parser.add_argument("--model_paths", "-m", required=True, nargs="+")
    parser.add_argument("--mode", choices=("train", "test"), default="test")
    parser.add_argument(
        "--resize_factor",
        type=float,
        default=1.2,
        help="Downsampling factor used by the paper evaluation (default: 1.2)",
    )
    cli_args = parser.parse_args()
    evaluate(cli_args.model_paths, cli_args.mode, cli_args.resize_factor)
