"""Numerical tests of topology, gradients and stage-to-stage data flow."""
import unittest

import torch
from torch.nn import functional as F

from hpm_data import synthetic_sequences
from hpm_model import CellConvolution, HPMNet, SpatialGrid


torch.set_num_threads(1)


class HexagonalKernelTest(unittest.TestCase):
    def test_seven_taps_and_boundary(self):
        grid = SpatialGrid("hex", radius=2)
        k = CellConvolution(grid, 1, 1)
        q, r = grid.qr.T
        center = torch.where((q == 0) & (r == 0))[0].item()
        boundary = 0
        around = grid.centers[grid.neighbors[center, 1:]] - grid.centers[center]
        self.assertEqual(len(torch.unique(grid.neighbors[center])), 7)
        torch.testing.assert_close(around.norm(dim=-1), around.norm(dim=-1)[0].expand(6))
        x = torch.arange(len(q), dtype=torch.float32).reshape(1, -1, 1) / 25
        valid = torch.ones(1, len(q), dtype=torch.bool)
        with torch.no_grad():
            k.weight[:, 0, 0] = torch.arange(1, 8) / 10
            k.bias[:] = .1
        actual = k(x, valid)
        for idx in (center, boundary):
            expected = .1 + sum(x[0, src, 0] * k.weight[tap, 0, 0]
                                for tap, src in enumerate(grid.neighbors[idx]) if grid.neighbor_mask[idx, tap])
            torch.testing.assert_close(actual[0, idx, 0], F.gelu(expected))
        self.assertFalse(grid.neighbor_mask[boundary].all())
        missing = valid.clone()
        missing[0, center] = False
        self.assertEqual(k(x, missing)[0, center, 0], 0.)
        optimizer = torch.optim.SGD(k.parameters(), lr=.10)
        before = k.weight.detach().clone()
        actual.square().mean().backward()
        norm = k.weight.grad.norm().item()
        optimizer.step()
        delta = (before - k.weight).norm().item()
        self.assertGreater(min(norm, delta), 0.)
        print(f"Hex input {list(x.shape)} weight {list(k.weight.shape)} output {list(actual.shape)}")
        print(f"Hex gradient L2 {norm:.6f}; SGD weight delta L2 {delta:.6f}")

    def test_square_matches_pytorch_conv2d(self):
        grid = SpatialGrid("square", radius=2)
        k = CellConvolution(grid, 2, 3)
        x = torch.randn(2, 25, 2)
        valid = torch.ones(2, 25, dtype=torch.bool)
        actual = k(x, valid).reshape(2,5,5,3).permute(0,3,1,2)
        ref = F.conv2d(x.reshape(2,5,5,2).permute(0,3,1,2),
                       k.weight.reshape(3,3,2,3).permute(3,2,0,1), k.bias, padding=1)
        torch.testing.assert_close(actual, F.gelu(ref))

    def test_full_chain_gradients_and_interventions(self):
        torch.manual_seed(319)
        data = synthetic_sequences(2,319,"train")
        model = HPMNet("G")
        optimizer = torch.optim.SGD(model.parameters(), lr=.04)
        first = model(data, inspect=True)
        budget = first["particles"]["budget"]
        self.assertGreater(len(budget.unique()), 1)
        self.assertTrue(torch.equal(first["particles"]["mask"].sum(-1), budget))
        torch.testing.assert_close(first["particle_weight"].sum(-1), torch.ones_like(budget, dtype=torch.float32))
        weight = first["relation_weight"]
        for edge, lag in enumerate(first["relation_edges"][:, 2]):
            if lag < 0:
                self.assertFalse(weight[:, 0, edge].any())
            if lag > 0:
                self.assertFalse(weight[:, -1, edge].any())
        loss = F.smooth_l1_loss(first["pose"],data["target"]) + F.cross_entropy(first["action"],data["label"])
        loss.backward()
        parameters = [model.spatial.weight, model.particles.offset.weight, model.molecular.relation[0].weight,
                      model.temporal.weight_hh_l0]
        before = [p.detach().clone() for p in parameters]
        for p in parameters:
            self.assertGreater(p.grad.norm().item(),0.)
        optimizer.step()
        for p,value in zip(parameters,before):
            self.assertGreater((p-value).norm().item(),0.)
        with torch.no_grad():
            baseline = model(data, inspect=True)
            model.spatial.weight[1, 0, 0] += 1.0
            changed = model(data, inspect=True)
        metrics = {"feature_map": (baseline["feature_map"] - changed["feature_map"]).abs().max().item(),
                   "particle_xyz": (baseline["particles"]["xyz"] - changed["particles"]["xyz"]).abs().max().item(),
                   "molecular_score": (baseline["molecular_score"] - changed["molecular_score"]).abs().max().item(),
                   "refined_xyz": (baseline["pose"] - changed["pose"]).abs().max().item(),
                   "class_logits": (baseline["action"] - changed["action"]).abs().max().item()}
        for name,value in metrics.items():
            self.assertGreater(value, 1e-7, name)
        # Vary the learned relation parameters independently while keeping the proposals fixed.
        with torch.no_grad():
            model.molecular.relation[-1].bias.add_(1.)
            relational = model(data, inspect=True)
        torch.testing.assert_close(relational["particles"]["xyz"], changed["particles"]["xyz"])
        self.assertGreater((relational["pose"]-changed["pose"]).abs().max().item(),1e-7)
        print("Gradient L2:", [round(p.grad.norm().item(),8) for p in parameters])
        print("Intervention max absolute deltas:", metrics)


if __name__ == "__main__":
    unittest.main(verbosity=2)
