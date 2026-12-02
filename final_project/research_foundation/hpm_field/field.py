"""Image-conditioned joint fields in normalized crop coordinates [-1, 1]."""
import math

import torch
import torch.nn.functional as F
from torch import nn


KINDS = ("square", "hexagonal", "particle", "molecular", "continuous")
JOINTS = [f"{side}_{name}" for name in ("shoulder", "elbow", "wrist", "hip")
          for side in ("left", "right")]
BONDS = ((0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (0, 6), (1, 7), (6, 7))


def lattice(kind, side=16):
    if kind == "square":
        axis = (torch.arange(side) + 0.5) * 2 / side - 1
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        return torch.stack((x, y), -1).reshape(-1, 2)
    # A square aperture on a triangular Bravais lattice. A small fixed phase
    # resolves boundary ties. Isotropic scaling preserves six equal bond lengths.
    row, col = torch.meshgrid(torch.arange(-side, side + 1),
                              torch.arange(-side, side + 1), indexing="ij")
    xy = torch.stack((col + 0.5 * row.remainder(2) + 0.21,
                      (row + 0.33) * math.sqrt(3) / 2), -1).flatten(0, 1)
    radius = xy.abs().amax(-1)
    points = xy[radius.argsort(stable=True)[:side**2]]
    return points * ((1 - 1 / side) / points.abs().max())


def bond_lengths(target, valid):
    """Train-split median projected lengths, using only labeled endpoints."""
    values = []
    for a, b in BONDS:
        keep = (valid[:, a] > 0) & (valid[:, b] > 0)
        if not keep.any():
            raise ValueError(f"No training pair for {JOINTS[a]} and {JOINTS[b]}")
        values.append((target[keep, a] - target[keep, b]).norm(dim=-1).median())
    return torch.stack(values)


def transfer_mass(mass, energy, neighbors, mask):
    """Move mass along valid uphill edges; every outgoing unit is deposited once."""
    gain = (energy[..., neighbors] - energy.unsqueeze(-1)).clamp_min(0)
    rates = gain * mask
    outgoing = 0.5 * mass.unsqueeze(-1) * rates / (1 + rates.sum(-1, keepdim=True))
    destinations = neighbors.flatten().expand(*mass.shape[:-1], -1)
    return (mass - outgoing.sum(-1)).scatter_add(-1, destinations, outgoing.flatten(-2))


def linear_cell_moment(center, radius, slope):
    """Exact first moment of a normalized product of two linear 1D densities.

    On each axis u in [-1,1], density (1 + slope*u)/2 has mean slope/3.
    The output is the conditional centroid in crop coordinates.
    """
    return center + radius * slope / 3


class FieldPose(nn.Module):
    def __init__(self, kind, lengths=None):
        super().__init__()
        if kind not in KINDS:
            raise ValueError(kind)
        self.kind = kind
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 5, stride=2, padding=2), nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU())
        self.context = nn.Sequential(nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                                     nn.Linear(24 * 16, 128), nn.SiLU(), nn.Linear(128, 8 * 8 * 8))
        self.local = nn.Conv2d(24, len(JOINTS), 1)
        centers = lattice(kind)
        distances = torch.cdist(centers, centers)
        distances.fill_diagonal_(float("inf"))
        degree = 4 if kind == "square" else 6
        dist, neighbors = distances.topk(degree, largest=False)
        self.register_buffer("centers", centers)
        self.register_buffer("neighbors", neighbors)
        self.register_buffer("mask", dist < dist[:, :1] * 1.05)
        self.register_buffer("lengths", torch.ones(len(BONDS)) if lengths is None else lengths.clone())

    def bond_energy(self, atoms, mass):
        mean = (atoms * mass.unsqueeze(-1)).sum(-2)
        energy = torch.zeros_like(mass)
        degree = torch.zeros_like(self.lengths)
        for k, (a, b) in enumerate(BONDS):
            for src, dst in ((a, b), (b, a)):
                distance = (atoms[:, src] - mean[:, dst, None]).norm(dim=-1)
                energy[:, src] -= (distance - self.lengths[k]).abs() / 0.12
                degree[src] += 1
        return energy / degree[None, :, None]

    def forward(self, rgb):
        features = self.encoder(F.avg_pool2d(rgb, 2))
        context = self.context(features).reshape(len(rgb), 8, 8, 8)
        logits = self.local(features) + F.interpolate(context, size=features.shape[-2:],
                                                       mode="bilinear", align_corners=True)
        values = F.grid_sample(logits, self.centers.expand(len(rgb), 1, -1, -1),
                               align_corners=True, padding_mode="border").squeeze(2)
        mass = values.softmax(-1)
        atoms = self.centers.expand(*mass.shape, 2)
        if self.kind in ("particle", "molecular", "continuous"):
            difference = values[..., self.neighbors] - values.unsqueeze(-1)
            vote = difference.masked_fill(~self.mask, -torch.inf).softmax(-1)
            vectors = self.centers[self.neighbors] - self.centers[:, None]
            # Drift toward local RGB evidence by at most half a lattice pitch.
            drift = (vote.unsqueeze(-1) * vectors).sum(-2)
            atoms = atoms + 0.5 * drift
        if self.kind in ("molecular", "continuous"):
            energy = self.bond_energy(atoms, mass)
            mass = transfer_mass(mass, energy, self.neighbors, self.mask)
        if self.kind == "continuous":
            # Each transported point becomes a finite-area kernel. Overlapping
            # kernels form a normalized continuous-domain mixture. Edge supports
            # shrink to stay inside the crop. Slopes follow local logit contrast.
            radius = (1 - atoms.abs()).clamp(0, 0.125)
            slope = (difference.tanh().unsqueeze(-1) * vectors * self.mask[..., None]).sum(-2)
            slope = (slope / 0.24).tanh()
            atoms = linear_cell_moment(atoms, radius, slope)
        return (atoms * mass.unsqueeze(-1)).sum(-2), mass, atoms
