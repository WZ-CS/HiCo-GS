import unittest

import torch

from utils.geo_regularization import (
    compute_batched_geo_loss,
    compute_edge_aware_smooth_loss,
    compute_normal_consistency_loss,
    geometric_regularization,
)


class GeometricRegularizationTests(unittest.TestCase):
    def setUp(self):
        self.normal = torch.zeros(3, 4, 5)
        self.normal[2] = 1.0
        self.image = torch.zeros(3, 4, 5)
        self.distance = torch.ones(1, 4, 5)
        self.alpha = torch.ones(1, 4, 5)

    def test_identical_constant_maps_have_zero_loss(self):
        total, components = geometric_regularization(
            self.normal,
            self.normal.clone(),
            self.distance,
            self.image,
            self.alpha,
        )
        self.assertEqual(set(components), {
            "loss_normal_consistency",
            "loss_normal_smooth",
            "loss_dist_smooth",
            "loss_geo_total",
        })
        self.assertTrue(torch.allclose(total, torch.tensor(0.0)))

    def test_alpha_masks_normal_consistency(self):
        opposite = -self.normal
        loss = compute_normal_consistency_loss(
            self.normal, opposite, torch.zeros_like(self.alpha)
        )
        self.assertTrue(torch.allclose(loss, torch.tensor(0.0)))

    def test_rgb_edges_reduce_smoothness_penalty(self):
        target = self.distance.clone()
        target[:, :, 3:] = 2.0
        no_edge = compute_edge_aware_smooth_loss(target, self.image)
        edge_image = self.image.clone()
        edge_image[:, :, 3:] = 1.0
        with_edge = compute_edge_aware_smooth_loss(target, edge_image)
        self.assertLess(with_edge, no_edge)

    def test_batched_loss_respects_start_iteration(self):
        result = compute_batched_geo_loss([], [], [], iteration=9, geo_loss_from_iter=10)
        self.assertIsNone(result)

    def test_batched_loss_runs_on_input_device(self):
        result = compute_batched_geo_loss(
            [self.image],
            [{
                "rendered_normal": self.normal,
                "depth_normal": self.normal.clone(),
                "rendered_distance": self.distance,
                "rendered_alpha": self.alpha,
            }],
            [None],
            iteration=10,
            geo_loss_from_iter=0,
            geo_loss_warmup_iters=10,
        )
        self.assertIsNotNone(result)
        self.assertEqual(result.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
