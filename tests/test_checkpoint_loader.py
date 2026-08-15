import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import utils.general_utils as general_utils


class DummyGroup:
    def __init__(self, size, rank=0):
        self._size = size
        self._rank = rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


class CheckpointLoaderTests(unittest.TestCase):
    def setUp(self):
        self.old_group = general_utils.DEFAULT_GROUP
        self.old_local_rank = general_utils.LOCAL_RANK
        general_utils.LOCAL_RANK = 0

    def tearDown(self):
        general_utils.DEFAULT_GROUP = self.old_group
        general_utils.LOCAL_RANK = self.old_local_rank

    def test_world_size_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            Path(temporary_dir, "chkpnt_ws=1_rk=0.pth").touch()
            general_utils.DEFAULT_GROUP = DummyGroup(size=2)
            with self.assertRaisesRegex(ValueError, "world size mismatch"):
                general_utils.load_checkpoint(SimpleNamespace(start_checkpoint=temporary_dir))

    def test_versioned_checkpoint_is_unpacked(self):
        with tempfile.TemporaryDirectory() as temporary_dir:
            checkpoint_path = Path(temporary_dir, "chkpnt_ws=1_rk=0.pth")
            checkpoint_path.touch()
            general_utils.DEFAULT_GROUP = DummyGroup(size=1)
            payload = {
                "format": "hicogs-training-checkpoint",
                "version": 1,
                "model": {"format": "hicogs-anchor-checkpoint"},
                "iteration": 10001,
                "dataset": {"camera_size": 4},
            }
            with mock.patch.object(general_utils.torch, "load", return_value=payload) as loader:
                model, iteration, dataset = general_utils.load_checkpoint(
                    SimpleNamespace(start_checkpoint=temporary_dir)
                )

            loader.assert_called_once_with(str(checkpoint_path), map_location="cuda:0")
            self.assertEqual(model["format"], "hicogs-anchor-checkpoint")
            self.assertEqual(iteration, 10001)
            self.assertEqual(dataset["camera_size"], 4)


if __name__ == "__main__":
    unittest.main()
