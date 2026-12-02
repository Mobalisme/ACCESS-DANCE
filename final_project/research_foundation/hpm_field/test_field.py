import unittest

import torch

from field import FieldPose, KINDS, linear_cell_moment, transfer_mass


class FieldTests(unittest.TestCase):
    def test_transport_conserves_and_moves_uphill(self):
        p = torch.tensor([[[0.8, 0.2]]], requires_grad=True)
        neighbors = torch.tensor([[1], [0]])
        mask = torch.ones_like(neighbors, dtype=torch.bool)
        energy = torch.tensor([[[0.0, 3.0]]], requires_grad=True)
        moved = transfer_mass(p, energy, neighbors, mask)
        self.assertGreater(moved[0, 0, 1].item(), 0.2)
        torch.testing.assert_close(moved.sum(-1), p.sum(-1))
        moved[0, 0, 1].backward()
        self.assertGreater(energy.grad.abs().sum().item(), 0)
        torch.testing.assert_close(transfer_mass(p, energy, neighbors, ~mask), p)

    def test_linear_density_centroid_matches_quadrature(self):
        u = (torch.arange(2000, dtype=torch.float64) + 0.5) / 1000 - 1
        for slope in (-0.95, 0, 0.65):
            numerical = ((0.3 + 0.2 * u) * (1 + slope * u)).mean()
            self.assertAlmostEqual(float(numerical), linear_cell_moment(0.3, 0.2, slope), places=7)

    def test_matched_models_valid_neighbors_and_gradients(self):
        sizes = []
        for kind in KINDS:
            torch.manual_seed(17)
            model = FieldPose(kind)
            sizes.append(sum(p.numel() for p in model.parameters()))
            self.assertEqual(len(model.centers), 256)
            displacement = model.centers[model.neighbors] - model.centers[:, None]
            lengths = displacement.norm(dim=-1)[model.mask]
            self.assertLess((lengths.max() - lengths.min()).item(), 1e-5)
            xy, mass, atoms = model(torch.rand(2, 3, 128, 128))
            torch.testing.assert_close(mass.sum(-1), torch.ones(2, 8))
            self.assertTrue((mass >= 0).all() and (atoms.abs() <= 1).all())
            xy.square().mean().backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                for p in model.parameters()))
            self.assertGreater(model.local.weight.grad.norm().item(), 0)
        self.assertEqual(len(set(sizes)), 1)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
