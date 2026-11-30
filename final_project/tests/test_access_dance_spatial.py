"""Tests for actual axial geometry, trainable convolution and masking."""
from pathlib import Path
import math
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import access_dance_05_spatial as spatial


class SpatialTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def features(self):
        x = torch.zeros(2, 5, 9, 8)
        x[..., 0] = torch.linspace(-0.8, 0.8, 9)
        x[..., 1] = torch.linspace(0.8, -0.8, 9)
        x[..., 6:] = 1
        return x.reshape(2, 5, 72), torch.tensor([5, 3])

    def config(self, x, lengths):
        return spatial.fit_grid(x.numpy(), lengths.numpy())

    def test_hex_matches_direct_neighbour_reference_including_padding(self):
        layer = spatial.HexConv2d(2, 3).double()
        x = torch.randn(2, 2, 4, 5, dtype=torch.float64)
        expected = torch.zeros(2, 3, 4, 5, dtype=torch.float64)
        for b in range(2):
            for o in range(3):
                for r in range(4):
                    for q in range(5):
                        expected[b, o, r, q] = layer.bias[o]
                        for c in range(2):
                            for k, (dq, dr) in enumerate(spatial.HEX_OFFSETS):
                                if 0 <= r+dr < 4 and 0 <= q+dq < 5:
                                    expected[b, o, r, q] += x[b, c, r+dr, q+dq] * layer.weight[o, c, k]
        torch.testing.assert_close(layer(x), expected, atol=1e-12, rtol=1e-12)

    def test_exactly_seven_trainable_weights_and_excluded_corners(self):
        layer = spatial.HexConv2d(1, 1)
        self.assertEqual(tuple(layer.weight.shape), (1, 1, 7))
        self.assertEqual(sum(p.numel() for p in layer.parameters()), 8)
        with torch.no_grad():
            layer.weight.fill_(1)
            layer.bias.zero_()
        for dq, dr in ((-1, -1), (1, 1)):
            x = torch.zeros(1, 1, 3, 3)
            x[0, 0, 1+dr, 1+dq] = 1
            self.assertEqual(float(layer(x)[0, 0, 1, 1].detach()), 0)

    def test_hex_synthetic_learning_updates_all_seven_offsets(self):
        layer = spatial.HexConv2d(1, 1)
        target = spatial.HexConv2d(1, 1)
        with torch.no_grad():
            target.weight.copy_(torch.tensor([[[0.25, -0.15, 0.3, 0.07, -0.09, 0.18, 0.05]]]))
            target.bias.fill_(0.11)
        x = torch.randn(3, 1, 8, 8)
        y = target(x).detach()
        optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)
        initial = float(((layer(x)-y)**2).mean().detach())
        for step in range(80):
            optimizer.zero_grad()
            loss = ((layer(x)-y)**2).mean()
            loss.backward()
            if step == 0:
                self.assertTrue(torch.all(layer.weight.grad.abs() > 1e-8))
            optimizer.step()
        self.assertLess(float(((layer(x)-y)**2).mean().detach()), initial * 1e-5)

    def test_hex_neighbours_have_equal_physical_distance_and_equal_area(self):
        pitch = 0.5
        spacing = pitch * math.sqrt(2 / math.sqrt(3))
        offsets = torch.tensor(spatial.HEX_OFFSETS[1:], dtype=torch.float64)
        xy = spacing * torch.stack((offsets[:, 0]+offsets[:, 1]/2, math.sqrt(3)*offsets[:, 1]/2), dim=1)
        torch.testing.assert_close(xy.norm(dim=1), torch.full((6,), spacing, dtype=torch.float64))
        self.assertAlmostEqual(spacing**2 * math.sqrt(3)/2, pitch**2)
        torch.testing.assert_close(spatial.cell_coordinates(xy, pitch, "hex"), offsets.long())

    def test_invalid_joints_do_not_create_ghost_cells(self):
        x, lengths = self.features()
        config = self.config(x, lengths)
        for geometry in ("square", "hex"):
            model = spatial.SpatialGRU(72, 8, 4, geometry, config)
            invalid = x.reshape(2, 5, 9, 8).clone()
            invalid[..., 7] = 0
            grid, _, valid = model.rasterize(invalid.reshape_as(x))
            self.assertEqual(float(grid.abs().sum()), 0)
            self.assertFalse(bool(valid.any()))

    def test_collisions_are_averaged_not_overwritten(self):
        x, lengths = self.features()
        config = self.config(x, lengths)
        collided = x.reshape(2, 5, 9, 8).clone()
        collided[..., :2] = 0
        for geometry in ("square", "hex"):
            model = spatial.SpatialGRU(72, 8, 4, geometry, config)
            grid, indices, _ = model.rasterize(collided.reshape_as(x))
            occupied = grid.flatten(2)[0, :, indices[0, 0]]
            torch.testing.assert_close(occupied[8:], torch.full((9,), 1/9))
            self.assertAlmostEqual(float(occupied[7]), 1)

    def test_spatial_gru_ignores_extra_time_padding(self):
        x, lengths = self.features()
        config = self.config(x, lengths)
        for geometry in ("square", "hex"):
            model = spatial.SpatialGRU(72, 8, 4, geometry, config).eval()
            extended = torch.cat((x, torch.randn(2, 4, 72) * 100), dim=1)
            extended[1, 3:] = 50
            with torch.no_grad():
                torch.testing.assert_close(model(x, lengths), model(extended, lengths), rtol=1e-6, atol=1e-6)

    def test_square_and_hex_temporal_initialization_is_identical(self):
        x, lengths = self.features()
        config = self.config(x, lengths)
        torch.manual_seed(42)
        square = spatial.SpatialGRU(72, 32, 4, "square", config)
        torch.manual_seed(42)
        hexagon = spatial.SpatialGRU(72, 32, 4, "hex", config)
        torch.manual_seed(42)
        baseline = spatial.baseline.SegmentGRU(72, 32, 4)
        for key, value in square.gru.state_dict().items():
            torch.testing.assert_close(value, hexagon.gru.state_dict()[key], rtol=0, atol=0)
            torch.testing.assert_close(value, baseline.gru.state_dict()[key], rtol=0, atol=0)

    def test_out_of_domain_joints_are_counted(self):
        x, lengths = self.features()
        config = self.config(x[:1], lengths[:1])
        x[1] = x[0]
        points = x[1].reshape(5, 9, 8)
        points[..., 0] = 100
        data = dict(features=x.numpy(), lengths=np.array([5, 5]), split=np.array(["train", "validation"]))
        report = spatial.grid_diagnostics(data, config)
        self.assertEqual(report["train"]["omitted_outside_domain"], 0)
        self.assertEqual(report["validation"]["omitted_outside_domain"], 45)


if __name__ == "__main__":
    unittest.main()
