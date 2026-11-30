"""Local receptive field equivalence, unbounded coverage and real Z slicing."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import access_dance_06_depth as depth


class DepthTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def features(self):
        x = torch.zeros(2, 4, 9, 8)
        x[..., 0] = torch.linspace(-0.8, 0.8, 9)
        x[..., 1] = torch.linspace(0.5, -0.5, 9)
        x[..., 2] = torch.linspace(-0.5, 0.5, 9)
        x[..., 6:] = 1
        return x.reshape(2, 4, 72), torch.tensor([4, 2])

    def model(self, kind):
        return depth.make_model(kind, dict(input_size=72, hidden_size=8, num_classes=4), depth.lattice_config())

    def test_local_square_and_hex_equal_old_dense_when_nothing_is_excluded(self):
        x, lengths = self.features()
        old_grid = depth.spatial.fit_grid(x.numpy(), lengths.numpy())
        for kind, geometry in (("square_cnn_gru", "square"), ("hex7_gru", "hex")):
            old = depth.spatial.SpatialGRU(72, 8, 4, geometry, old_grid).eval()
            new = self.model(kind).eval()
            new.load_state_dict(old.state_dict())
            actual, expected = new(x, lengths), old(x, lengths)
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
            actual.sum().backward()
            expected.sum().backward()
            old_parameters = dict(old.named_parameters())
            for name, parameter in new.named_parameters():
                torch.testing.assert_close(parameter.grad, old_parameters[name].grad, rtol=1e-4, atol=1e-6)

    def test_far_xyz_retained_without_large_global_allocation(self):
        x, lengths = self.features()
        points = x.reshape(2, 4, 9, 8)
        points[..., 0] += 10000
        points[..., 1] -= 10000
        points[..., 2] += 5000
        for kind in depth.KINDS[1:]:
            model = self.model(kind)
            tiles, frames, _, centers = model.rasterize_local(x, lengths)
            self.assertEqual(len(frames), (4+2)*9)
            self.assertEqual(tiles[0].numel(), 17*(125 if kind=="hex_depth_gru" else 25))
            self.assertGreater(int(centers[:, 0].abs().min()), 1000)
            if kind=="hex_depth_gru":
                self.assertGreater(int(centers[:, 2].min()), 1000)

    def test_same_xy_different_z_is_stored_in_different_slices(self):
        x = torch.zeros(1, 1, 9, 8)
        x[0, 0, :2, 6:] = 1
        x[0, 0, 1, 2] = 1.0
        model = self.model("hex_depth_gru")
        tiles, frames, joints, centers = model.rasterize_local(x.reshape(1, 1, 72), torch.tensor([1]))
        self.assertEqual(len(frames), 2)
        self.assertEqual(centers[:, 2].tolist(), [0, 2])
        self.assertEqual(float(tiles[0, 8, 2, 2, 2]), 1)
        self.assertEqual(float(tiles[0, 9, 4, 2, 2]), 1)
        self.assertEqual(float(tiles[0, 9, 2, 2, 2]), 0)

    def test_same_xyz_collision_averages_identity_channels(self):
        x = torch.zeros(1, 1, 9, 8)
        x[0, 0, :2, 6:] = 1
        tiles, _, _, _ = self.model("hex_depth_gru").rasterize_local(x.reshape(1, 1, 72), torch.tensor([1]))
        self.assertEqual(float(tiles[0, 8, 2, 2, 2]), 0.5)
        self.assertEqual(float(tiles[0, 9, 2, 2, 2]), 0.5)

    def test_hex_layer_is_shared_across_depth_slices(self):
        model = self.model("hex_depth_gru")
        tiles = torch.randn(2, 17, 5, 5, 5)
        expected = torch.stack([model.conv1(tiles[:, :, z]) for z in range(5)], dim=2)
        torch.testing.assert_close(model.within_slices(tiles, model.conv1), expected)
        self.assertEqual(tuple(model.conv1.weight.shape), (8, 17, 7))
        self.assertEqual(tuple(model.depth1.weight.shape), (8, 8, 3, 1, 1))

    def test_all_three_depth_offsets_receive_gradients_in_both_blocks(self):
        model = self.model("hex_depth_gru")
        with torch.no_grad():
            for layer in (model.conv1, model.conv2, model.depth1, model.depth2):
                layer.weight.zero_()
                layer.bias.zero_()
            model.conv1.weight[0, 0, 0] = 1
            model.conv2.weight[0, 0, 0] = 1
            model.depth1.weight[0, 0, :, 0, 0] = 0.5
            model.depth2.weight[0, 0, :, 0, 0] = 0.5
        tiles = torch.ones(1, 17, 5, 5, 5)
        output = model.encode_tiles(tiles).sum()
        output.backward()
        for layer in (model.depth1, model.depth2):
            gradients = layer.weight.grad.flatten(2).abs().amax(dim=(0, 1))
            self.assertTrue(bool((gradients > 0).all()))
        changed = tiles.clone()
        changed[:, :, 1] = 0
        self.assertNotEqual(float(model.encode_tiles(changed).sum().detach()), float(output.detach()))

    def test_padded_frames_never_create_queries_or_change_predictions(self):
        x, lengths = self.features()
        for kind in depth.KINDS[1:]:
            model = self.model(kind).eval()
            extended = torch.cat((x, torch.ones(2, 3, 72)*999), dim=1)
            extended[1, 2:] = 500
            tiles, _, _, _ = model.rasterize_local(extended, lengths)
            self.assertEqual(len(tiles), (4+2)*9)
            with torch.no_grad():
                torch.testing.assert_close(model(x, lengths), model(extended, lengths), rtol=1e-6, atol=1e-6)

    def test_another_samples_position_cannot_change_a_prediction(self):
        x, lengths = self.features()
        far = x.clone()
        far[1].reshape(4, 9, 8)[..., :3] += 999
        for kind in depth.KINDS[1:]:
            model = self.model(kind).eval()
            with torch.no_grad():
                alone = model(x[:1], lengths[:1])
                paired = model(far, lengths)[:1]
                torch.testing.assert_close(alone, paired, rtol=1e-6, atol=1e-6)

    def test_invalid_joints_do_not_create_tiles_and_empty_sequence_is_finite(self):
        x, lengths = self.features()
        x.reshape(2, 4, 9, 8)[..., 7] = 0
        for kind in depth.KINDS[1:]:
            model = self.model(kind).eval()
            tiles, _, _, _ = model.rasterize_local(x, lengths)
            self.assertEqual(len(tiles), 0)
            with torch.no_grad():
                self.assertTrue(bool(torch.isfinite(model(x, lengths)).all()))

    def test_depth_adds_only_two_fusion_layers_to_hex(self):
        torch.manual_seed(42)
        plain = self.model("hex7_gru")
        torch.manual_seed(42)
        sliced = self.model("hex_depth_gru")
        for key, value in plain.state_dict().items():
            torch.testing.assert_close(value, sliced.state_dict()[key], rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in sliced.parameters())-sum(p.numel() for p in plain.parameters()), 400)


if __name__=="__main__":
    unittest.main()
