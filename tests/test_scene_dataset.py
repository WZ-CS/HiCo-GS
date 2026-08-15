import unittest

from scene import SceneDataset


class DummyCamera:
    def __init__(self, uid):
        self.uid = uid
        self.original_image_backup = object()


class SceneDatasetStateTests(unittest.TestCase):
    def test_sampling_state_round_trip(self):
        cameras = [DummyCamera(index) for index in range(4)]
        source = SceneDataset(cameras)
        source.cur_epoch_cameras = [3, 1]
        source.cur_iteration = 7
        source.iteration_loss = [0.2, 0.1]
        source.epoch_loss = [0.3]

        restored = SceneDataset(cameras)
        restored.load_state_dict(source.state_dict())

        self.assertEqual(restored.cur_epoch_cameras, [3, 1])
        self.assertEqual(restored.cur_iteration, 7)
        self.assertEqual(restored.iteration_loss, [0.2, 0.1])
        self.assertEqual(restored.epoch_loss, [0.3])

    def test_dataset_size_mismatch_is_rejected(self):
        source = SceneDataset([DummyCamera(0), DummyCamera(1)])
        target = SceneDataset([DummyCamera(0)])
        with self.assertRaises(ValueError):
            target.load_state_dict(source.state_dict())


if __name__ == "__main__":
    unittest.main()
