"""Compact V2. Each stream keeps its own representation through fusion."""
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

# The previous experiment remains in the adjacent project folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hpm_v4"))
from experiment import STEPS, PoseGrid, motion, relationship
from hpm_model import EDGES, J, JOINTS


STREAM_WIDTH = 12
STRATEGIES = ("uniform", "motion", "uncertainty", "directional", "multiple")
EDGE_NAMES = ("spatial", "anatomical", "temporal")


def masked_softmax(logits, mask):
    return logits.masked_fill(~mask, -1e4).softmax(-1) * mask


class CandidateBank(nn.Module):
    """Predict a differentiable distribution over seven anchored hypotheses."""

    def __init__(self, strategy):
        super().__init__()
        if strategy not in STRATEGIES:
            raise ValueError(strategy)
        self.strategy = strategy
        self.register_buffer("depth_grid", torch.linspace(-1.05, 1.05, 7))
        self.register_buffer("uniform_axis", torch.tensor([
            [0., 0., 0.], [1., 0., 0.], [-1., 0., 0.], [0., 1., 0.], [0., -1., 0.],
            [0., 0., 1.], [0., 0., -1.],
        ]))
        self.register_buffer("joint_id", torch.arange(J))
        self.register_buffer("joint_code", torch.eye(J))
        self.scorer = nn.Sequential(nn.Linear(31, 16), nn.GELU(),
                                    nn.Linear(16, 12), nn.GELU(), nn.Linear(12, 4))

    def forward(self, xyz, conf, context=None, cell=None):
        present = conf > 0
        velocity = motion(xyz, conf)
        jerk = torch.diff(velocity, dim=1, prepend=velocity[:, :1])
        previous = torch.cat([present[:, :1], present[:, :-1]], dim=1)
        jerk = jerk * (present & previous)[..., None]
        offsets = self.depth_grid.view(1, 1, 1, 7, 1)
        direction_z = xyz.new_tensor([0., 0., 1.])
        if self.strategy == "uniform":
            candidate = xyz[..., None, :] + .65 * self.uniform_axis
        elif self.strategy == "motion":
            speed = velocity.norm(dim=-1, keepdim=True)
            direction = velocity / speed.clamp_min(1e-5)
            direction = torch.where(speed > .05, direction, direction_z)
            candidate = xyz[..., None, :] + offsets * direction[..., None, :]
        elif self.strategy == "uncertainty":
            # Acceleration magnitude is a spread heuristic, not a depth probability.
            scale = (.65 + jerk.norm(dim=-1)).clamp(max=1.5)[..., None, None]
            candidate = xyz[..., None, :] + offsets * scale * direction_z
        elif self.strategy == "directional":
            xy_direction = F.normalize(velocity[..., :2], dim=-1, eps=1e-5)
            axis = torch.cat([.16 * xy_direction, torch.ones_like(velocity[..., :1])], -1)
            candidate = xyz[..., None, :] + offsets * axis[..., None, :]
        else:
            z = xyz[..., 2]
            radial = torch.stack([z, z-.45, z+.45, -z, -z-.3, -z+.3, torch.zeros_like(z)], -1)
            candidate = torch.cat([xyz[..., None, :2].expand(-1, -1, -1, 7, -1),
                                   radial[..., None]], -1)
        b, t, j, k, _ = candidate.shape
        valid_time = present.any(-1)
        tick = (valid_time.cumsum(1) - 1) / (valid_time.sum(1, keepdim=True) - 1).clamp_min(1)
        clock = (2*tick - 1).view(b, t, 1, 1, 1)
        torso = relationship(xyz, conf)[..., :6][:, :, None, None, :]
        code = self.joint_code.view(1, 1, j, 1, J)
        original = torch.cat([xyz, velocity, jerk, conf[..., None]], -1)
        descriptors = torch.cat([
            original[..., None, :].expand(-1, -1, -1, k, -1),
            candidate, candidate - xyz[..., None, :],
            clock.expand(b, -1, j, k, -1), code.expand(b, t, -1, k, -1),
            torso.expand(-1, -1, j, k, -1),
        ], -1)
        learned = self.scorer(descriptors)
        delta = learned[..., :3].tanh() * xyz.new_tensor([.04, .04, .12])
        logits = learned[..., 3]
        mask = present[..., None].expand_as(logits)
        weight = masked_softmax(logits, mask)
        refined = ((candidate+delta) * weight[..., None]).sum(-2)
        return dict(xyz=candidate+delta, source_xyz=xyz, source_features=original, logits=logits,
                    probability=weight, valid=mask, refined=refined, time=clock, joint_id=self.joint_id,
                    cell_id=cell, cell_features=context)


class TypedRelations(nn.Module):
    """Separate relation functions and attention for spatial, skeletal and time edges."""

    def __init__(self, edge_names):
        super().__init__()
        self.edge_names = tuple(edge_names)
        anatomy = torch.zeros(J, J, dtype=torch.bool)
        for i, j in EDGES:
            anatomy[i, j] = anatomy[j, i] = True
        self.register_buffer("anatomy", anatomy)
        self.register_buffer("distinct", ~torch.eye(J, dtype=torch.bool))
        self.scorers = nn.ModuleDict({name: nn.Linear(STREAM_WIDTH + 8, 1) for name in edge_names})
        self.values = nn.ModuleDict({name: nn.Linear(STREAM_WIDTH + 8, STREAM_WIDTH)
                                     for name in edge_names})
        self.mix = nn.Parameter(torch.zeros(len(edge_names)))
        self.norm = nn.LayerNorm(STREAM_WIDTH)

    def message(self, kind, source, target_pos, src_pos, target_vel, src_vel, mask):
        delta = src_pos - target_pos
        length = delta.norm(dim=-1, keepdim=True)
        features = torch.cat([source, delta, length,
                              (src_vel - target_vel)[..., :3],
                              (length > 0).to(length.dtype)], -1)
        weight = masked_softmax(self.scorers[kind](features).squeeze(-1), mask)
        return (weight[..., None] * F.gelu(self.values[kind](features))).sum(-2), weight

    def forward(self, x, xyz, conf):
        present = conf > 0
        v = motion(xyz, conf)
        values, audit = [], {}
        for kind in self.edge_names:
            if kind == "temporal":
                zeros = torch.zeros_like
                def neighbors(a):
                    return torch.stack([torch.cat([zeros(a[:, :1]), a[:, :-1]], 1),
                                        torch.cat([a[:, 1:], zeros(a[:, :1])], 1)], -2)

                src, pos, vel = neighbors(x), neighbors(xyz), neighbors(v)
                mask = (neighbors(conf[..., None]).squeeze(-1) > 0) & present[..., None]
            else:
                src, pos, vel = (a.unsqueeze(-3).expand(-1, -1, J, -1, -1) for a in (x, xyz, v))
                mask = present.unsqueeze(-1) & present.unsqueeze(-2)
                if kind == "anatomical":
                    mask = mask & self.anatomy
                else:
                    distances = (pos - xyz[..., None, :]).square().sum(-1)
                    valid = mask & self.distinct
                    rank = distances.masked_fill(~valid, 1e4).argsort(-1).argsort(-1)
                    mask = valid & (rank < 2)
            value, audit[kind] = self.message(kind, src, xyz[..., None, :], pos,
                                              v[..., None, :], vel, mask)
            values.append(value)
        weights = self.mix.softmax(0)
        update = sum(w * v for w, v in zip(weights, values))
        return self.norm(x + update) * present[..., None], audit, weights


class SpatialStream(nn.Module):
    def __init__(self, strategy, edges):
        super().__init__()
        self.grid = PoseGrid("hex", True)
        self.bank = CandidateBank(strategy) if strategy else None
        self.edge = TypedRelations(edges) if edges else None
        self.register_buffer("identity", torch.eye(J))
        self.project = nn.Linear(8 + 7 + 3 + 3 + J, STREAM_WIDTH)
        self.aggregate = nn.Sequential(nn.Linear(STREAM_WIDTH*J, STREAM_WIDTH), nn.GELU(),
                                       nn.LayerNorm(STREAM_WIDTH))

    def forward(self, xyz, velocity, conf, inspect=False):
        context, _, cell, features, occupancy = self.grid(xyz, velocity, conf)
        offset = xyz[..., :2] - self.grid.grid.centers[cell]
        index = (xyz[..., 2, None] - self.grid.z_centers).abs().argmin(-1)
        z_offset = xyz[..., 2] - self.grid.z_centers[index]
        residual = torch.cat([offset, z_offset[..., None]], -1)
        candidates = self.bank(xyz, conf, context, cell) if self.bank is not None else None
        refined = candidates["refined"] if candidates is not None else xyz
        original = torch.cat([xyz, velocity, conf[..., None]], -1)
        identity = self.identity.expand(*xyz.shape[:2], -1, -1)
        valid = (conf > 0)[..., None]
        node = F.gelu(self.project(torch.cat([context, original, residual,
                                                refined - xyz, identity], -1))) * valid
        before = node
        edge_weights, edge_mix = {}, None
        if self.edge is not None:
            node, edge_weights, edge_mix = self.edge(node, refined, conf)
        pooled = self.aggregate(node.flatten(-2))
        trace = dict(candidates=candidates, hex_feature=features, hex_occupied=occupancy,
                     depth_centers=self.grid.z_centers, cell_centers=self.grid.grid.centers,
                     cell_id=cell, depth_index=index, xy_z_residual=residual, cell_context=context,
                     edge_weight=edge_weights, edge_mix=edge_mix, node_before=before, node_after=node,
                     refined=refined) if inspect else {}
        return pooled, refined, trace


class HPMV2(nn.Module):
    def __init__(self, strategy="directional", edges=EDGE_NAMES, fusion="concat",
                 streams="ABC", temporal=False, ordered=False):
        super().__init__()
        self.streams, self.fusion_kind = streams, fusion
        self.a = nn.Sequential(nn.Linear(56, STREAM_WIDTH), nn.GELU(),
                               nn.LayerNorm(STREAM_WIDTH)) if "A" in streams else None
        self.b = SpatialStream(strategy, edges) if "B" in streams else None
        self.c = nn.Sequential(nn.Linear(18, STREAM_WIDTH), nn.GELU(),
                               nn.LayerNorm(STREAM_WIDTH)) if "C" in streams else None
        if fusion == "gated":
            self.gate_logits = nn.Parameter(torch.zeros(len(streams)))
        if fusion == "adaptive":
            self.gate = nn.Linear(STREAM_WIDTH * len(streams), len(streams))
        width = STREAM_WIDTH * len(streams) if fusion == "concat" else STREAM_WIDTH
        self.temporal = nn.GRUCell(width, 16) if temporal else None
        self.ordered = nn.Sequential(nn.Linear(width * STEPS, 32), nn.GELU()) if ordered else None
        self.classify = nn.Linear(16 if temporal else 32 if ordered else width, 12)

    def forward(self, sequence, _p30=None, inspect=False, time_mask=None):
        pose, conf = sequence[:, :, JOINTS, :3], sequence[:, :, JOINTS, 3]
        if time_mask is not None:
            conf = conf * time_mask[..., None]
        pose = pose * (conf > 0)[..., None]
        valid = (conf > 0).any(-1)
        velocity = motion(pose, conf)
        paths, trace, refined = [], {}, pose
        if self.a is not None:
            paths.append(self.a(torch.cat([pose, velocity, conf[..., None]], -1).flatten(-2)))
        if self.b is not None:
            hidden, refined, trace = self.b(pose, velocity, conf, inspect)
            paths.append(hidden)
        if self.c is not None:
            paths.append(self.c(relationship(pose, conf)))
        branches = torch.stack(paths, -2) * valid[..., None, None]
        weights = None
        if self.fusion_kind == "concat":
            sequence = branches.flatten(-2)
        else:
            if self.fusion_kind == "adaptive":
                weights = self.gate(branches.flatten(-2)).softmax(-1)
            elif self.fusion_kind == "gated":
                weights = self.gate_logits.softmax(-1).expand(*valid.shape, -1)
            else:
                coefficients = [1., .5, .5] if self.fusion_kind == "residual" else [1/len(paths)]*len(paths)
                weights = pose.new_tensor(coefficients).expand(*valid.shape, -1)
            sequence = (branches * weights[..., None]).sum(-2)
        if self.ordered is not None:
            if sequence.shape[1] != STEPS:
                raise ValueError(f"Ordered readout requires {STEPS} resampled frames")
            embedding = self.ordered(sequence.flatten(1))
        elif self.temporal is None:
            embedding = (sequence * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        else:
            embedding = sequence.new_zeros(sequence.shape[0], self.temporal.hidden_size)
            for step in range(sequence.shape[1]):
                proposal = self.temporal(sequence[:, step], embedding)
                embedding = torch.where(valid[:, step, None], proposal, embedding)
        if inspect:
            trace.update(branches=branches, fusion_weight=weights, input_xyz=pose,
                         confidence=conf, refined=refined, valid=valid, fused=sequence)
        return self.classify(embedding), trace
