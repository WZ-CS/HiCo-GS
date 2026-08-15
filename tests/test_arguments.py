import unittest
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
import tempfile

from arguments import (
    AuxiliaryParams,
    DistributionParams,
    ModelParams,
    OptimizationParams,
    _parse_legacy_namespace,
    get_combined_args,
)
from train import build_parser


class ArgumentTests(unittest.TestCase):
    def test_paper_defaults(self):
        parser = ArgumentParser()
        AuxiliaryParams(parser)
        ModelParams(parser)
        OptimizationParams(parser)
        DistributionParams(parser)
        args = parser.parse_args([])
        self.assertEqual(args.iterations, 30_000)
        self.assertEqual(args.bsz, 4)
        self.assertEqual(args.n_offsets, 5)
        self.assertEqual(args.feat_dim, 32)
        self.assertEqual(args.fork, 2)

    def test_legacy_namespace_is_literal_only(self):
        self.assertEqual(
            _parse_legacy_namespace("Namespace(iterations=30000, bsz=4)"),
            {"iterations": 30_000, "bsz": 4},
        )
        with self.assertRaises(ValueError):
            _parse_legacy_namespace('__import__("os").system("false")')

    def test_sentinel_lists_use_none_defaults(self):
        parser = ArgumentParser()
        AuxiliaryParams(parser, sentinel=True)
        args = parser.parse_args([])
        self.assertIsNone(args.test_iterations)
        self.assertIsNone(args.save_iterations)

    def test_all_paper_profiles_are_accepted_by_training_cli(self):
        config_root = Path(__file__).resolve().parents[1] / "configs" / "paper"

        def tokens(path):
            return [
                line.strip()
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]

        common = tokens(config_root / "common.txt")
        for profile in ("mill19", "urbanscene3d", "matrixcity", "china-pagoda"):
            parser, _, _, _, _ = build_parser()
            args = parser.parse_args(common + tokens(config_root / f"{profile}.txt"))
            self.assertEqual(args.iterations, 30_000)
            self.assertEqual(args.bsz, 4)
            self.assertEqual(args.n_offsets, 5)

    def test_json_model_config_and_explicit_cli_override(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            model_path = Path(temporary_dir)
            (model_path / "args.json").write_text(
                json.dumps({
                    "model_path": str(model_path),
                    "source_path": "/portable/dataset",
                    "n_offsets": 5,
                    "bsz": 4,
                    "disable_clca": False,
                }),
                encoding="utf-8",
            )
            parser = ArgumentParser()
            ModelParams(parser, sentinel=True)
            DistributionParams(parser, sentinel=True)
            old_argv = sys.argv
            try:
                sys.argv = ["render.py", "--model_path", str(model_path), "--n_offsets", "7"]
                args = get_combined_args(parser)
            finally:
                sys.argv = old_argv

            self.assertEqual(args.source_path, "/portable/dataset")
            self.assertEqual(args.bsz, 4)
            self.assertEqual(args.n_offsets, 7)


if __name__ == "__main__":
    unittest.main()
