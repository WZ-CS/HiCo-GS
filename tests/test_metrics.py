import tempfile
import unittest
from pathlib import Path

from PIL import Image

from metrics import read_images


class MetricInputTests(unittest.TestCase):
    def test_matching_images_are_sorted_and_resized(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            renders = root / "renders"
            ground_truth = root / "gt"
            renders.mkdir()
            ground_truth.mkdir()
            for name in ("b.png", "a.png"):
                Image.new("RGB", (10, 8), color=(32, 64, 128)).save(renders / name)
                Image.new("RGB", (10, 8), color=(32, 64, 128)).save(ground_truth / name)

            render_tensors, gt_tensors, names = read_images(
                renders, ground_truth, resize_factor=2.0
            )

            self.assertEqual(names, ["a.png", "b.png"])
            self.assertEqual(tuple(render_tensors[0].shape), (1, 3, 4, 5))
            self.assertEqual(tuple(gt_tensors[0].shape), (1, 3, 4, 5))

    def test_resize_factor_must_be_positive(self):
        with self.assertRaises(ValueError):
            read_images(Path("renders"), Path("gt"), resize_factor=0)


if __name__ == "__main__":
    unittest.main()
