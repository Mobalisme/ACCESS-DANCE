"""Learned spatial, particle, relational, and temporal operators for HPM-Net."""
import math

import torch
from torch import nn
from torch.nn import functional as F


JOINTS = (11, 12, 13, 14, 15, 16, 23, 24)
J = len(JOINTS)
PARENT = (6, 7, 0, 1, 2, 3, 7, 6)
EDGES = ((0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (0, 6), (1, 7), (6, 7))
LABELS = ("Forward Reach", "Arm Cross", "Arm Circle", "Arm Wave", "Torso Twist", "Side Lean")
VARIANTS = {"A": "MLP", "B": "Square", "C": "Hex", "D": "Hex + Particle",
            "E": "Particle + Molecular", "F": "Square + Particle + Molecular",
            "G": "Hex + Particle + Molecular"}


class SpatialGrid(nn.Module):
    """Finite, equal-cell-area crop of a Cartesian or axial tiling."""

    def __init__(self, kind, radius=5, pitch=.42):
        super().__init__()
        self.kind = kind
        lattice = [(q, r) for r in range(-radius, radius + 1)
                   for q in range(-radius, radius + 1)]
        ids = {key: i for i, key in enumerate(lattice)}
        qr = torch.tensor(lattice)
        q, r = qr.float().T
        if kind == "hex":
            spacing = pitch * math.sqrt(2 / math.sqrt(3))
            centers = torch.stack((spacing * (q + r / 2), spacing * math.sqrt(3) / 2 * r), -1)
            offsets = [(0, 0), (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)]
        else:
            centers = pitch * qr.float()
            offsets = [(dq, dr) for dr in (-1, 0, 1) for dq in (-1, 0, 1)]
        index = torch.tensor([[ids.get((q+dq, r+dr), -1) for dq, dr in offsets]
                              for q, r in lattice])
        self.register_buffer("qr", qr)
        self.register_buffer("centers", centers)
        self.register_buffer("neighbors", index.clamp_min(0))
        self.register_buffer("neighbor_mask", index >= 0)

    def cell(self, xy):
        distances = (xy.unsqueeze(-2) - self.centers).square().sum(-1)
        return distances.argmin(-1)

    def rasterize(self, pixels, rgb, uv, pose, visibility):
        """Apply the same nearest-center aggregation to identical samples on either grid."""
        b, t, n, _ = pixels.shape
        cells = len(self.centers)
        pixel_cell, joint_cell = self.cell(pixels), self.cell(uv)
        img = rgb.new_zeros(b, t, cells, 3)
        img.scatter_add_(-2, pixel_cell.unsqueeze(-1).expand_as(rgb), rgb)
        density = rgb.new_zeros(b, t, cells, 1)
        density.scatter_add_(-2, pixel_cell.unsqueeze(-1), torch.ones_like(rgb[..., :1]))
        motion = torch.stack((visibility, visibility * pose[..., 2], torch.ones_like(visibility)), -1)
        marks = rgb.new_zeros(b, t, cells, 3)
        marks.scatter_add_(-2, joint_cell.unsqueeze(-1).expand_as(motion), motion)
        coverage = (density[..., 0] > 0) | (marks[..., 2] > 0)
        x = torch.cat((img / density.clamp_min(1), marks), -1)
        return x, coverage, joint_cell


class CellConvolution(nn.Module):
    """Cross-correlation W[k, input, output] with explicit topology and zero padding."""

    def __init__(self, grid, in_features, out_features):
        super().__init__()
        self.grid = grid
        slots = grid.neighbors.shape[-1]
        self.weight = nn.Parameter(torch.empty(slots, in_features, out_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        bound = 1 / math.sqrt(in_features * slots)
        nn.init.uniform_(self.weight, -bound, bound)

    def forward(self, x, valid):
        neighbors = self.grid.neighbors
        mask = self.grid.neighbor_mask & valid[..., neighbors]
        gathered = x[..., neighbors, :] * mask.unsqueeze(-1)
        out = torch.einsum("...cki,kio->...co", gathered, self.weight) + self.bias
        return F.gelu(out) * valid.unsqueeze(-1)


class AdaptiveParticles(nn.Module):
    """Learn slice scores and 3D subcell positions with a per-joint candidate budget."""

    def __init__(self, width, slices=7):
        super().__init__()
        self.register_buffer("slices", torch.linspace(-1.05, 1.05, slices))
        self.register_buffer("joint_code", torch.eye(J))
        self.proposal = nn.Sequential(nn.Linear(width + J + 5, width), nn.GELU(), nn.Linear(width, width))
        self.logit = nn.Linear(width, 1)
        self.offset = nn.Linear(width, 3)

    def forward(self, pose, context, confidence, cell):
        b, t, j, h = context.shape
        k = len(self.slices)
        clock = torch.linspace(-1, 1, t, device=pose.device).view(1, t, 1, 1, 1)
        depth = self.slices.view(1, 1, 1, k, 1)
        joint = self.joint_code.view(1, 1, j, 1, j)
        velocity_z = torch.diff(pose[..., 2], dim=1, prepend=pose[:, :1, :, 2])
        x = torch.cat((context.unsqueeze(-2).expand(-1, -1, -1, k, -1),
                       joint.expand(b, t, j, k, -1), clock.expand(b, -1, j, k, -1),
                       depth.expand(b, t, j, -1, -1),
                       confidence[..., None, None].expand(-1, -1, -1, k, -1),
                       pose[..., 2, None, None].expand(-1, -1, -1, k, -1),
                       velocity_z[..., None, None].expand(-1, -1, -1, k, -1)), -1)
        feat = self.proposal(x)
        logits = self.logit(feat).squeeze(-1)
        weights = logits.softmax(-1)
        entropy = -(weights * weights.clamp_min(1e-8).log()).sum(-1) / math.log(k)
        uncertainty = .55 * (1 - confidence) + .30 * entropy + .15 * (velocity_z.abs() / .4).clamp(max=1)
        budget = torch.where(uncertainty > .58, 7, torch.where(uncertainty > .40, 5, 3))
        budget = budget.clamp(max=k)
        order = logits.argsort(dim=-1, descending=True, stable=True)
        mask = order.argsort(dim=-1) < budget.unsqueeze(-1)
        delta = self.offset(feat).tanh() * pose.new_tensor([.09, .09, .15])
        xyz = pose.unsqueeze(-2) + delta + depth * pose.new_tensor([0., 0., 1.])
        return {"xyz": xyz, "feature": feat, "logits": logits, "mask": mask,
                "budget": budget, "cell": cell, "time": clock, "slices": self.slices}


class MolecularConvolution(nn.Module):
    """Pairwise candidate messages over anatomical, temporal and symmetry edges."""

    def __init__(self, width):
        super().__init__()
        connections = [(target, source, 0, 0) for a, b in EDGES for target, source in [(a, b), (b, a)]]
        connections += [(a, a, shift, 1) for a in range(J) for shift in (-1, 1)]
        connections += [(a, a ^ 1, 0, 2) for a in (4, 5)]
        self.register_buffer("edges", torch.tensor(connections))
        self.register_buffer("parent", torch.tensor(PARENT))
        self.relation = nn.Sequential(nn.Linear(17, width), nn.GELU(), nn.Linear(width, 1))
        self.message = nn.Linear(width, width)
        self.update = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, particles, initial):
        xyz, feat, mask = (particles[key] for key in ("xyz", "feature", "mask"))
        ti, si, shifts, types = self.edges.T
        b, t, j, k, _ = xyz.shape
        time = torch.arange(t, device=xyz.device).unsqueeze(1) + shifts
        source_t = time.clamp(0, t - 1)
        dst = xyz[:, :, ti].unsqueeze(-2)
        src = xyz[:, source_t, si].unsqueeze(-3)
        relative = src - dst
        distance = relative.norm(dim=-1, keepdim=True)
        direction = relative / distance.clamp_min(1e-6)
        prior = initial[:, :, self.parent[ti], None, None, :]
        angle_cos = (F.normalize(prior - dst, dim=-1, eps=1e-6) * direction).sum(-1, keepdim=True)
        velocity = torch.diff(initial, dim=1, prepend=initial[:, :1])
        velocity_delta = velocity[:, source_t, si] - velocity[:, :, ti]
        velocity_delta = velocity_delta[:, :, :, None, None].expand(-1, -1, -1, k, k, -1)
        prior_weight = particles["logits"].masked_fill(~mask, -1e4).softmax(-1)
        mean = (xyz * prior_weight[..., None]).sum(-2)
        spread = ((xyz - mean.unsqueeze(-2)).square().sum(-1) * prior_weight).sum(-1)
        dist_to_cloud = (dst - mean[:, source_t, si, None, None, :]).norm(dim=-1, keepdim=True)
        dist_to_cloud = dist_to_cloud.expand(-1, -1, -1, -1, k, -1)
        neighbor_spread = spread[:, source_t, si, None, None, None].expand(-1, -1, -1, k, k, -1)
        identity = F.one_hot(types, 3).to(xyz.dtype).view(1, 1, -1, 1, 1, 3)
        lag = shifts.view(1, 1, -1, 1, 1, 1).expand(b, t, -1, k, k, -1).to(xyz.dtype)
        relation = torch.cat((relative, distance, direction, angle_cos, velocity_delta,
                              dist_to_cloud, neighbor_spread, identity.expand(b,t,-1,k,k,-1), lag), -1)
        affinity = self.relation(relation).squeeze(-1)
        logits = affinity + prior_weight[:, source_t, si, None].clamp_min(1e-8).log()
        valid_time = (time >= 0) & (time < t)
        valid = mask[:, source_t, si, None] & mask[:, :, ti, :, None] & valid_time[None,:,:,None,None]
        weights = logits.masked_fill(~valid, -1e4).softmax(-1) * affinity.sigmoid() * valid
        msg = torch.einsum("bteks,btesh->btekh", weights, self.message(feat[:, source_t, si]))
        combined = feat.new_zeros(b, t, j, k, feat.shape[-1]).index_add(2, ti, msg)
        degree = feat.new_zeros(t, j).index_add(1, ti, valid_time.to(feat.dtype))
        context = combined / degree.clamp_min(1)[None,:, :,None,None]
        score = self.update(torch.cat((feat, context), -1)).squeeze(-1)
        return score, context, weights


class HPMNet(nn.Module):
    def __init__(self, variant="G", width=16, classes=len(LABELS)):
        super().__init__()
        self.variant = variant
        self.grid = SpatialGrid("square" if variant in ("B", "F") else "hex")
        self.spatial = CellConvolution(self.grid, 6, width) if variant in "BCDFG" else None
        self.point = nn.Sequential(nn.Linear(6, width), nn.GELU()) if variant == "E" else None
        self.particles = AdaptiveParticles(width) if variant in "DEFG" else None
        self.molecular = MolecularConvolution(width) if variant in "EFG" else None
        self.refinement = nn.Linear(width, 3) if self.particles is None and variant != "A" else None
        if variant == "A":
            # Professor's Flatten → 128 → 64 → classes, with the original 30×99 input width.
            self.action = nn.Sequential(nn.Flatten(), nn.Linear(30 * 99, 128), nn.ReLU(),
                                        nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, classes))
        else:
            self.temporal = nn.GRU(J * (6 + width) + width, 32, batch_first=True)
            self.action = nn.Linear(32, classes)

    def forward(self, batch, inspect=False):
        pose, uv, conf = (batch[key] for key in ("pose", "uv", "confidence"))
        if self.variant == "A":
            full_pose = pose.new_zeros(*pose.shape[:2], 33, 3)
            full_pose[:, :, JOINTS] = pose
            frames = F.interpolate(full_pose.flatten(-2).transpose(1, 2), size=30, mode="linear",
                                   align_corners=True).transpose(1, 2)
            return {"pose": pose, "action": self.action(frames)}

        x, valid, cell = self.grid.rasterize(batch["pixels"], batch["rgb"], uv, pose, conf)
        feature_map = self.spatial(x, valid) if self.spatial is not None else self.point(x) * valid[...,None]
        b, t, j = cell.shape
        context = feature_map.gather(2, cell.unsqueeze(-1).expand(b, t, j, feature_map.shape[-1]))
        ret = {}
        if self.particles is None:
            refined = pose + self.refinement(context).tanh()
        else:
            particles = self.particles(pose, context, conf, cell)
            logits, features = particles["logits"], particles["feature"]
            if self.molecular is not None:
                relational_score, messages, weights = self.molecular(particles, pose)
                logits, features = logits + relational_score, features + messages
                if inspect:
                    ret["relation_weight"] = weights
                    ret["relation_edges"] = self.molecular.edges
                    ret["molecular_score"] = relational_score
            probability = logits.masked_fill(~particles["mask"], -1e4).softmax(-1)
            refined = (probability.unsqueeze(-1) * particles["xyz"]).sum(-2)
            context = (probability.unsqueeze(-1) * features).sum(-2)
            if inspect:
                ret.update({"particles": particles, "particle_weight": probability})
        velocity = torch.diff(refined, dim=1, prepend=refined[:, :1])
        pooled = feature_map.sum(-2) / valid.sum(-1, keepdim=True).clamp_min(1)
        seq, _ = self.temporal(torch.cat((torch.cat((refined, velocity, context), -1).flatten(-2),
                                          pooled), -1))
        if inspect:
            ret.update({"raster": x, "feature_map": feature_map, "valid_cell": valid, "joint_cell": cell,
                        "cell_xy": self.grid.centers, "cell_qr": self.grid.qr})
        return {"pose": refined, "action": self.action(seq[:, -1]), **ret}
