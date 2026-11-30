"""Run pose-only HPM ablations on the fixed ACCESS DANCE v3 annotation split."""
import argparse
import csv
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from hpm_model import JOINTS, SpatialGrid, CellConvolution, AdaptiveParticles, MolecularConvolution

CONFIGS = {
    "A_baseline_mlp": (None, False, False, False, False),
    "B_motion_mlp": (None, False, False, False, False),
    "C_relationship_mlp": (None, False, False, False, False),
    "D_square_cnn": ("square", False, False, False, False),
    "E_hex_cnn": ("hex", False, False, False, False),
    "E2_hex_slicing": ("hex", True, False, False, False),
    "F_hex_particle": ("hex", True, True, False, False),
    "G_square_particle_molecular": ("square", True, True, True, False),
    "H_hex_particle_molecular": ("hex", True, True, True, False),
    "I_hpm_gru": ("hex", True, True, True, True),
    "J_hpm_geometry_residual": ("hex", True, True, True, True),
}
STEPS = 6
WIDTH = 8
MIRROR = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15,
          18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31]
AUDIT_LABELS = {"Forward Reach", "Arm Cross", "Side Lean"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_raw(project, raw):
    path = project / "scripts/access_dance_04_gru.py"
    spec = importlib.util.spec_from_file_location("original_gru", path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    return original.read_raw(raw)


def source_data(project):
    raw = project / "analysis/raw_keypoints.npz"
    frames, xyz, visibility = load_raw(project, raw)
    v3 = project / "research_foundation/motion_labels_v3"
    labels = read(project / "research_foundation/motion_labels_v2/label_definitions.csv")
    if [row["study_id"] for row in labels] != [f"{i:02d}" for i in range(12)]:
        raise ValueError("Study IDs and the 12-class head must agree")
    entries = [row for row in read(v3 / "segments.csv") if row["evaluation_status"] == "evaluate"]
    if len(entries) != 49:
        raise ValueError("Expected the frozen 49 evaluation windows")
    for entry in entries:
        if labels[int(entry["study_id"])]["label_name"] != entry["study_label"]:
            raise ValueError("Segment and label definition disagree")
    return raw, v3, labels, entries, frames, xyz, visibility


def sample(frames, xyz, visibility, entries):
    sequences, p30, clocks = [], [], []
    for entry in entries:
        start, stop = int(entry["start_frame"]), int(entry["stop_frame_exclusive"])
        take = (frames >= start) & (frames < stop)
        pos = np.full((stop-start, 33, 3), np.nan)
        conf = np.zeros((stop-start, 33))
        pos[frames[take]-start], conf[frames[take]-start] = xyz[take], visibility[take]
        conf = np.clip(np.nan_to_num(conf), 0, 1)
        valid = (conf >= .5) & np.isfinite(pos).all(-1)
        shoulder = valid[:, [11, 12]].all(1)
        widths = np.linalg.norm(pos[:, 11] - pos[:, 12], axis=-1)
        good = shoulder & np.isfinite(widths) & (widths > 1e-6)
        if not good.any():
            raise ValueError(f"No normalization anchors: {entry['segment_id']}")
        center = np.nan_to_num(pos[:, [11, 12]].mean(1))
        normalize = (pos - center[:, None]) / np.median(widths[good])
        valid &= good[:, None]
        normalize[~valid] = 0
        packed = np.concatenate([normalize, (conf * valid)[..., None]], -1)
        i6 = np.rint(np.linspace(0, stop-start-1, STEPS)).astype(int)
        i30 = np.rint(np.linspace(0, stop-start-1, 30)).astype(int)
        sequences.append(packed[i6])
        p30.append(packed[i30])
        clocks.append(i6 + start)
    return (
        torch.as_tensor(np.asarray(sequences), dtype=torch.float32),
        torch.as_tensor(np.asarray(p30), dtype=torch.float32),
        np.asarray(clocks),
    )


def reflect(x):
    out = x[:, :, MIRROR].clone()
    out[..., 0] *= -1
    return out


def motion(pose, confidence):
    delta = torch.diff(pose, dim=1, prepend=pose[:, :1])
    prev = torch.cat([confidence[:, :1], confidence[:, :-1]], 1)
    return delta * ((confidence > 0) & (prev > 0))[..., None]


def relationship(pose, conf):
    def direction(a, b):
        return (pose[:, :, a] - pose[:, :, b]) * ((conf[:, :, a] * conf[:, :, b]) > 0)[..., None]

    shoulders = (pose[:, :, 0] + pose[:, :, 1]) / 2
    hips = (pose[:, :, 6] + pose[:, :, 7]) / 2
    torso = (shoulders - hips) * (conf[:, :, [0, 1, 6, 7]] > 0).all(-1)[..., None]
    wrists = direction(4, 5)
    arm = [direction(4, 0), direction(5, 1)]
    angle = [
        F.cosine_similarity(direction(wrist, elbow), direction(shoulder, elbow), dim=-1)[..., None]
        for shoulder, elbow, wrist in [(0, 2, 4), (1, 3, 5)]
    ]
    return torch.cat([torso, direction(0, 1), wrists, wrists.norm(dim=-1, keepdim=True),
                      *arm, *angle], -1)


class PoseGrid(nn.Module):
    def __init__(self, kind, slicing):
        super().__init__()
        self.grid = SpatialGrid(kind, radius=2, pitch=1.05)
        self.conv = CellConvolution(self.grid, 8, WIDTH)
        self.slicing = slicing
        self.register_buffer("z_centers", torch.linspace(-2., 2., 5) if slicing else torch.zeros(1))
        if slicing:
            self.mix = nn.Conv1d(WIDTH, WIDTH, 3, padding=1)

    def forward(self, pose, velocity, conf):
        b, t, j, _ = pose.shape
        c, d = len(self.grid.centers), len(self.z_centers)
        cell = self.grid.cell(pose[..., :2])
        plane = (pose[..., 2, None] - self.z_centers).abs().argmin(-1)
        indices = plane * c + cell
        present = conf > 0
        marks = torch.cat([pose, velocity, conf[..., None], present[..., None]], -1)
        volume = pose.new_zeros(b, t, d*c, marks.shape[-1])
        volume.scatter_add_(2, indices[..., None].expand_as(marks), marks)
        count = volume[..., -1:]
        masks = (count[..., 0] > 0).reshape(b, t, d, c)
        raster = (volume / count.clamp_min(1)).reshape(b, t, d, c, -1)
        encoded = self.conv(raster, masks)
        if self.slicing:
            tracks = encoded.permute(0, 1, 3, 4, 2).reshape(b*t*c, WIDTH, d)
            encoded = F.gelu(self.mix(tracks)).reshape(b, t, c, WIDTH, d).permute(0, 1, 4, 2, 3)
            encoded = encoded * masks[..., None]
        context = encoded.reshape(b, t, d*c, WIDTH).gather(
            2, indices[..., None].expand(b, t, j, WIDTH)
        ) * present[..., None]
        pooled = encoded.sum((2, 3)) / masks.sum((2, 3)).clamp_min(1)[..., None]
        return context, pooled, cell, encoded, masks


class Classifier(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        kind, slicing, particle, molecular, temporal = CONFIGS[name]
        self.grid = PoseGrid(kind, slicing) if kind else None
        self.particles = AdaptiveParticles(WIDTH) if particle else None
        self.molecular = MolecularConvolution(WIDTH) if molecular else None
        if name.startswith("A_"):
            # Match the course MLP layer sizes and 30 x 99 input.
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(30*99, 128), nn.ReLU(),
                                      nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 12))
        elif name.startswith(("B_", "C_")):
            width = 8*7 + (18 if name.startswith("C_") else 0)
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(STEPS*width, 64), nn.GELU(),
                                      nn.Linear(64, 12))
        else:
            width = 8*(6+WIDTH) + WIDTH
            if name.startswith("J_"):
                # Keep unrefined measurement relationships available to the readout.
                self.geometry_skip = nn.Linear(8*7 + 18, 32)
                self.refinement_gate = nn.Parameter(torch.tensor(-1.5))
            self.gru = nn.GRU(width, 32, batch_first=True) if temporal else None
            self.head = nn.Sequential(nn.Linear(32 if temporal else width, 32),
                                      nn.GELU(), nn.Linear(32, 12))

    def forward(self, sequence, p30, inspect=False):
        if self.name.startswith("A_"):
            return self.head(p30[..., :3]), {}
        pose, confidence = sequence[:, :, JOINTS, :3], sequence[:, :, JOINTS, 3]
        velocity = motion(pose, confidence)
        stats = torch.cat([pose, velocity, confidence[..., None]], -1).flatten(-2)
        if self.grid is None:
            if self.name.startswith("C_"):
                stats = torch.cat([stats, relationship(pose, confidence)], -1)
            return self.head(stats), {}

        context, pooled, cell, encoded, occupancy = self.grid(pose, velocity, confidence)
        trace = {}
        refined = pose
        if self.particles is not None:
            proposals = self.particles(pose, context, confidence, cell)
            proposals["mask"] = proposals["mask"] & (confidence > 0)[..., None]
            weights, latent = proposals["logits"], proposals["feature"]
            if self.molecular is not None:
                score, messages, affinities = self.molecular(proposals, pose)
                weights, latent = weights + score, latent + messages
                if inspect:
                    trace.update(relation_weight=affinities, relation_edges=self.molecular.edges,
                                 molecular_score=score)
            probability = weights.masked_fill(~proposals["mask"], -1e4).softmax(-1) * proposals["mask"]
            refined = (probability[..., None] * proposals["xyz"]).sum(-2)
            context = (probability[..., None] * latent).sum(-2)
            if inspect:
                trace.update(particle_xyz=proposals["xyz"], particle_weight=probability,
                             particle_mask=proposals["mask"], particle_budget=proposals["budget"],
                             particle_slices=proposals["slices"])
        present = (confidence > 0)[..., None]
        if self.name.startswith("J_"):
            refined = torch.lerp(pose, refined, self.refinement_gate.sigmoid())
        refined = refined * present
        context = context * present
        sequence = torch.cat([torch.cat([refined, motion(refined, confidence), context], -1).flatten(-2),
                              pooled], -1)
        embedding = self.gru(sequence)[1][-1] if self.gru is not None else sequence.mean(1)
        if self.name.startswith("J_"):
            stable = torch.cat([stats, relationship(pose, confidence)], -1)
            embedding = embedding + self.geometry_skip(stable).mean(1)
        if inspect:
            trace.update(input_xyz=pose, confidence=confidence, refined_xyz=refined, feature_map=encoded,
                         occupied=occupancy, cell_xy=self.grid.grid.centers,
                         cell_qr=self.grid.grid.qr, depth_centers=self.grid.z_centers)
        return self.head(embedding), trace


def metrics(actual, predicted):
    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    matrix = np.zeros((12, 12), dtype=int)
    np.add.at(matrix, (actual, predicted), 1)
    classes = []
    for i, tp in enumerate(matrix.diagonal()):
        n, guess = int(matrix[i].sum()), int(matrix[:, i].sum())
        classes.append(dict(study_id=f"{i:02d}", support=n,
                            precision=float(tp / guess) if guess else (0. if n else None),
                            recall=float(tp / n) if n else None,
                            f1=float(2 * tp / (n + guess)) if n else None))
    return dict(correct=int((actual == predicted).sum()), total=len(actual),
                accuracy=float((actual == predicted).mean()),
                macro_f1=float(np.mean([r["f1"] for r in classes if r["support"]])),
                confusion_true_rows=matrix.tolist(), per_class=classes)


def suppression(active):
    blocked = torch.ones(12, dtype=torch.bool)
    blocked[active] = False
    return blocked


def train_fold(name, short, long, y, train, test, augment, epochs, seed):
    torch.manual_seed(seed)
    model = Classifier(name)
    start = {key: val.detach().clone() for key, val in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.01)
    train_x, train_base, train_y = short[train], long[train], y[train]
    if augment:
        mirrored_x, mirrored_base = reflect(train_x), reflect(train_base)
    active = train_y.unique()
    if set(active.tolist()) != set(y.unique().tolist()):
        raise ValueError("At least one eligible class is absent from this training fold")
    blocked = suppression(active)
    balance = torch.bincount(train_y, minlength=12).clamp_min(1).float().rsqrt()
    audited = ("grid.conv", "grid.mix", "particles.offset", "particles.logit",
               "molecular.relation", "molecular.message", "gru")
    gradient_peak = {}
    for epoch in range(epochs):
        x, baseline = train_x, train_base
        if augment:
            # Alternation gives equal passes and optimizer updates in both arms.
            flip = ((torch.arange(len(train_y)) + epoch) % 2 == 1)[:, None, None, None]
            x = torch.where(flip, mirrored_x, train_x)
            baseline = torch.where(flip, mirrored_base, train_base)
        for ix in torch.randperm(len(train_y)).split(10):
            optimizer.zero_grad()
            logits, _ = model(x[ix], baseline[ix])
            loss = F.cross_entropy(logits.masked_fill(blocked, -1e4), train_y[ix], weight=balance)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss in {name}")
            loss.backward()
            for path in audited:
                if path in gradient_peak and gradient_peak[path] > 0:
                    continue
                grads = [float(param.grad.detach().abs().max()) for key, param in model.named_parameters()
                         if key.startswith(path + ".") and param.grad is not None]
                if grads:
                    gradient_peak[path] = max(grads)
            nn.utils.clip_grad_norm_(model.parameters(), 5.)
            optimizer.step()
    evidence = {}
    for key, param in model.named_parameters():
        module = next((a for a in audited
                       if key.startswith(a + ".")), None)
        if module:
            evidence[module] = max(evidence.get(module, 0.), float((param.detach()-start[key]).abs().max()))
    if any(not np.isfinite(change) or change <= 0 or gradient_peak.get(module, 0.) <= 0
           for module, change in evidence.items()):
        raise ValueError(f"Trainable module did not change in {name}: {evidence}")
    assert all(np.isfinite(v) for v in gradient_peak.values())
    with torch.no_grad():
        if len(test):
            logits, _ = model(short[test], long[test])
            pred = logits.masked_fill(blocked, -1e4).argmax(-1)
        else:
            pred = torch.empty(0, dtype=torch.long)
    return model, pred, dict(parameter_change=evidence, nonzero_gradient=gradient_peak)


def main(project, out, epochs, seed, models, conditions):
    torch.set_num_threads(1)
    raw, v3, labels, entries, frames, xyz, visibility = source_data(project)
    short, long, frame_ids = sample(frames, xyz, visibility, entries)
    actual = torch.tensor([int(entry["study_id"]) for entry in entries])
    names = [row["label_name"] for row in labels]
    groups = np.array([entry["choreography_group"] for entry in entries])
    all_metrics, predictions, atlas, module_changes = {}, [], [], {}
    for name in models:
        for condition in conditions:
            key = f"{name}__{condition}"
            guesses = torch.full_like(actual, -1)
            updates = []
            for group in sorted(set(groups)):
                train = np.flatnonzero(groups != group)
                test = np.flatnonzero(groups == group)
                if any(int(entries[a]["start_frame"]) < int(entries[b]["stop_frame_exclusive"])
                       and int(entries[b]["start_frame"]) < int(entries[a]["stop_frame_exclusive"])
                       for a in train for b in test):
                    raise ValueError(f"Overlapping train/validation intervals in {group}")
                model, pred, changes = train_fold(name, short, long, actual, train, test,
                                                   condition == "mirror", epochs, seed)
                guesses[test] = pred
                updates.append(changes)
                for i, value in zip(test, pred.tolist()):
                    entry = entries[i]
                    predictions.append(dict(run=key, group=group, segment_id=entry["segment_id"],
                                            actual=entry["study_label"], predicted=names[value],
                                            correct=int(value == actual[i])))
                    if name == "I_hpm_gru" and condition == "plain" and entry["study_label"] in AUDIT_LABELS:
                        with torch.no_grad():
                            logits, trace = model(short[i:i+1], long[i:i+1], inspect=True)
                        stem = f"trace_{entry['segment_id']}"
                        np.savez_compressed(out / f"{stem}.npz", frame_ids=frame_ids[i],
                                            logits=logits.numpy()[0],
                                            **{k: v.detach().numpy() for k, v in trace.items()})
                        atlas.append(dict(segment_id=entry["segment_id"], group=group,
                                          actual=entry["study_label"], predicted=names[value],
                                          trace=f"{stem}.npz", frame_ids=frame_ids[i].tolist()))
            assert (guesses >= 0).all()
            all_metrics[key] = metrics(actual.numpy(), guesses.numpy())
            module_changes[key] = updates
            print(key, all_metrics[key]["correct"], " / ", len(actual), flush=True)
    if "I_hpm_gru" in models and "plain" in conditions:
        model, _, _ = train_fold("I_hpm_gru", short, long, actual, np.arange(len(actual)),
                                np.empty(0, dtype=int), False, epochs, seed)
        torch.save(dict(model="I_hpm_gru", state=model.state_dict(), labels=names,
                        trained_ids=actual.unique().tolist(), train_recording="recording_001",
                        development_video_sha256=digest(project / "data/raw_videos/seated_choreo.mp4"),
                        raw_pose_sha256=digest(raw)), out / "hpm_frozen.pt")
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "class_metrics.csv", [dict(run=key, label=names[i], **values)
              for key, run in all_metrics.items() for i, values in enumerate(run["per_class"])])
    (out / "results.json").write_text(json.dumps(dict(
        labels=names, source_segments_sha256=digest(v3 / "segments.csv"), raw_pose_sha256=digest(raw),
        prototype_sha256=digest(Path(__file__).with_name("hpm_model.py")),
        folds=sorted(set(groups)), protocol="same recording, leave one choreography group out",
        epochs=epochs, seed=seed, segment_count=len(actual), unsupported_study_ids=[5, 7, 11],
        independent_result=None, runs=all_metrics, max_abs_parameter_change_by_fold=module_changes,
        traces=atlas,
    ), indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--epochs", type=int, default=14)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--models", nargs="+", choices=CONFIGS, default=list(CONFIGS))
    cli.add_argument("--conditions", nargs="+", choices=["plain", "mirror"], default=["plain", "mirror"])
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    main(args.project, args.output, args.epochs, args.seed, args.models, args.conditions)
