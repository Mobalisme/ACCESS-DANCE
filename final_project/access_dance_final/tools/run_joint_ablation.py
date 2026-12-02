"""Run a matched feature addition study on the frozen 49 development windows."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


BLOCKS = {
    "angle": ("elbow_cosine",),
    "extension": ("extension_ratio",),
    "directions": ("upper_unit_body", "forearm_unit_body"),
    "position": ("elbow_body_sw", "elbow_axis_distance_sw"),
    "angular_velocity": ("elbow_velocity_deg_s",),
}
VARIANTS = {
    "A": (),
    "B": ("angle",),
    "C": ("angle", "extension"),
    "D": ("angle", "extension", "directions"),
    "E": ("angle", "extension", "directions", "position"),
    "F": ("angle", "extension", "directions", "position", "angular_velocity"),
    "C_check": ("extension",),
}
PARENT = {"B": "A", "C": "B", "D": "C", "E": "D", "F": "E", "C_check": "A"}
V3_REFS = {"baseline": "C_relationship_mlp", "angle_removed": "without_elbow_angles"}
BATCH = 10
LR = .004


def geometry(entries, frame_ids, xyz, visibility, clocks, fps, mirror, analyze):
    blocks = {key: [] for key in BLOCKS}
    for entry, steps in zip(entries, clocks):
        start, end = int(entry["start_frame"]), int(entry["stop_frame_exclusive"])
        keep = (frame_ids >= start) & (frame_ids < end)
        world = np.full((end-start, 33, 4), np.nan)
        world[frame_ids[keep]-start, :, :3] = xyz[keep]
        world[frame_ids[keep]-start, :, 3] = visibility[keep]
        if mirror is not None:
            world = world[:, mirror].copy()
            world[:, :, 0] *= -1
        # Derive angular velocity on the native clip frames, inside each interval.
        all_features = analyze(world, np.full_like(world, np.nan), np.arange(start, end)/fps,
                               np.zeros(len(world), dtype=int))
        idx = steps - start
        for key, fields in BLOCKS.items():
            values = [all_features[side][field][idx].reshape(len(idx), -1)
                      for side in ("left", "right") for field in fields]
            blocks[key].append(np.concatenate(values, axis=-1))
    return {key: np.stack(value) for key, value in blocks.items()}


def scale_block(original, reflected, train):
    combined = np.concatenate((original[train], reflected[train]), axis=0)
    valid = np.isfinite(combined)
    count = valid.sum(axis=(0, 1))
    denom = np.maximum(1, count)
    mean = np.where(valid, combined, 0).sum(axis=(0, 1)) / denom
    variance = (np.where(valid, combined - mean, 0) ** 2).sum(axis=(0, 1)) / denom
    scale = np.where(variance > 1e-12, np.sqrt(variance), 1)
    def standardize(values):
        return np.where(np.isfinite(values), (values - mean) / scale, 0)
    return standardize(original), standardize(reflected)


def feature_tensors(base, reflected, pair, train, variant):
    inputs, flipped = [base], [reflected]
    for name, (normal, mirror) in pair.items():
        if name in VARIANTS[variant]:
            a, b = scale_block(normal, mirror, train)
        else:
            a, b = np.zeros_like(normal), np.zeros_like(mirror)
        inputs.append(a)
        flipped.append(b)
    return tuple(torch.tensor(np.concatenate(blocks, axis=-1), dtype=torch.float32) for blocks in (inputs, flipped))


def fit(x, reflected, y, train, test, epochs, seed, suppression):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Flatten(), nn.Linear(x.shape[1]*x.shape[2], 64), nn.GELU(), nn.Linear(64, 12))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.01)
    labels = y[train]
    mask = suppression(labels.unique())
    weights = torch.bincount(labels, minlength=12).clamp_min(1).float().rsqrt()
    train_x, flipped = x[train], reflected[train]
    for epoch in range(epochs):
        flip = ((torch.arange(len(labels))+epoch)%2==1)[:, None, None]
        augmented = torch.where(flip, flipped, train_x)
        for b in torch.randperm(len(labels)).split(BATCH):
            logits = model(augmented[b]).masked_fill(mask, -1e4)
            loss = F.cross_entropy(logits, labels[b], weight=weights)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            optimizer.step()
    model.eval()
    with torch.no_grad():
        pred = model(x[test]).masked_fill(mask, -1e4).argmax(-1).numpy()
    return pred


def run(project, out, seeds):
    root = project / "research_foundation"
    sys.path.insert(0, str(project / "access_dance_final/tools"))
    sys.path.insert(0, str(root / "hpm_v4"))
    from experiment import JOINTS, MIRROR, digest, metrics, reflect, sample, source_data, suppression, write_csv
    from joint_geometry import analyze

    archived_file = root / "hpm_v3/run/real_results.json"
    old = json.loads(archived_file.read_text(encoding="utf-8"))
    raw, v3, definitions, entries, frames, xyz, visibility = source_data(project)
    segments = v3 / "segments.csv"
    if digest(segments) != old["window_sha256"] or digest(raw) != old["pose_sha256"]:
        raise ValueError("The raw pose or annotations differ from the frozen V3 experiment.")
    groups = np.array([entry["choreography_group"] for entry in entries])
    folds = sorted(set(groups))
    if (folds != old["folds"]
            or {r["video_id"] for r in entries} != {"clip_001"}
            or {r["recording_group_id"] for r in entries} != {"recording_001"}):
        raise ValueError("Expected the original single recording and frozen choreography splits.")
    ids = [r["segment_id"] for r in entries]
    if len(set(ids)) != 49:
        raise ValueError("Expected 49 unique development windows.")
    # Only the frozen seated clip pose and segment table are loaded. No user pilot files are consulted.
    fps = float(json.loads((project / "analysis/source.json").read_text(encoding="utf-8"))["fps"])
    short, _, clocks = sample(frames, xyz, visibility, entries)
    target = torch.tensor([int(r["study_id"]) for r in entries], dtype=torch.long)
    labels = [r["label_name"] for r in definitions]
    base = short[:, :, JOINTS].flatten(-2).numpy()
    reversed_base = reflect(short)[:, :, JOINTS].flatten(-2).numpy()
    actual_geom = geometry(entries, frames, xyz, visibility, clocks, fps, None, analyze)
    flipped_geom = geometry(entries, frames, xyz, visibility, clocks, fps, MIRROR, analyze)
    pairs = {key: (actual_geom[key], flipped_geom[key]) for key in BLOCKS}
    width = base.shape[-1] + sum(a.shape[-1] for a in actual_geom.values())
    epochs = int(old["train_epochs"])
    torch.set_num_threads(1)
    np.testing.assert_allclose(actual_geom["angle"][..., 0], flipped_geom["angle"][..., 1], equal_nan=True)

    by_seed, predictions, per_class, fold_manifest, changes = [], [], [], [], []
    all_scores = {}
    for seed in seeds:
        print(f"Seed {seed} · {len(folds)} folds × {len(VARIANTS)} comparisons", flush=True)
        out_of_fold = {key: np.full(len(entries), -1, dtype=int) for key in VARIANTS}
        for fold in folds:
            train = np.flatnonzero(groups != fold)
            test = np.flatnonzero(groups == fold)
            if set(target[train].tolist()) != set(target.tolist()):
                raise ValueError(f"An evaluated class is absent from the training fold: {fold}")
            if seed == seeds[0]:
                fold_manifest.extend(dict(fold=fold, segment_id=ids[i], split="test" if groups[i] == fold else "train",
                                          video_id=entries[i]["video_id"], study_id=entries[i]["study_id"])
                                     for i in range(len(entries)))
            for model in VARIANTS:
                data, mirror = feature_tensors(base, reversed_base, pairs, train, model)
                out_of_fold[model][test] = fit(data, mirror, target, train, test, epochs, seed, suppression)
        for model, pred in out_of_fold.items():
            if (pred < 0).any():
                raise ValueError("Some development windows did not receive a held-out prediction.")
            score = metrics(target.numpy(), pred)
            all_scores[f"{seed}:{model}"] = score
            by_seed.append(dict(seed=seed, model=model, **{k: score[k] for k in ("correct", "total", "accuracy", "macro_f1")}))
            for i, guess in enumerate(pred):
                true = target[i].item()
                predictions.append(dict(seed=seed, model=model, segment_id=ids[i], fold=groups[i],
                                        actual=labels[true], prediction=labels[guess], correct=int(guess == true)))
            if seed == seeds[0]:
                per_class.extend(dict(model=model, label=labels[int(row["study_id"])], **row) for row in score["per_class"])
        for model, parent in {**PARENT, "F_vs_A": "A"}.items():
            before = out_of_fold[parent] == target.numpy()
            later = out_of_fold["F" if model == "F_vs_A" else model] == target.numpy()
            changes.append(dict(seed=seed, model=model, versus=parent, fixed=int((~before & later).sum()),
                                regressed=int((before & ~later).sum())))

    summary = []
    for key, blocks in VARIANTS.items():
        scores = [all_scores[f"{seed}:{key}"] for seed in seeds]
        acc, f1 = [s["accuracy"] for s in scores], [s["macro_f1"] for s in scores]
        parent = PARENT.get(key)
        first = all_scores[f"{seeds[0]}:{parent}"] if parent else None
        summary.append(dict(model=key, added_on=parent or "", enabled_features="|".join(blocks),
                            correct_first_seed=scores[0]["correct"], total=len(entries),
                            accuracy_first_seed=acc[0], macro_f1_first_seed=f1[0],
                            accuracy_delta_pp_first_seed=100*(acc[0]-first["accuracy"]) if first else None,
                            macro_f1_delta_first_seed=f1[0]-first["macro_f1"] if first else None,
                            accuracy_mean=float(np.mean(acc)), accuracy_std=float(np.std(acc)),
                            macro_f1_mean=float(np.mean(f1)), macro_f1_std=float(np.std(f1))))
    out.mkdir(parents=True, exist_ok=False)
    for name, table in (("summary", summary), ("per_seed", by_seed), ("predictions", predictions),
                        ("per_class_first_seed", per_class), ("split_manifest", fold_manifest), ("paired_changes", changes)):
        write_csv(out / f"{name}.csv", table)
    record = dict(protocol="Frozen V3 49-window leave-one-choreography-group-out; single seated recording",
                  video_ids=["clip_001"], recording_ids=["recording_001"], mirror_pilot_used=False,
                  pose_sha256=digest(raw), segment_sha256=digest(segments), fps=fps, seeds=seeds, epochs=epochs,
                  batch_size=BATCH, learning_rate=LR, optimizer="AdamW", weight_decay=.01,
                  parameters=(short.shape[1]*width+1)*64 + (64+1)*12,
                  augmentation="train only: alternating real clip left-right reflection; no external clips",
                  n_folds=len(folds), fold_test_sizes=dict(Counter(groups)),
                  feature_valid_fraction={k: float(np.isfinite(a).mean()) for k, a in actual_geom.items()},
                  archived_relationship={k: {m: old["runs"][ref][m] for m in ("correct", "total", "accuracy", "macro_f1")}
                                         for k, ref in V3_REFS.items()},
                  scores=all_scores)
    (out / "results.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(row["model"], f'{row["correct_first_seed"]}/{row["total"]}',
              f'{row["accuracy_first_seed"]:.1%}', f'{row["macro_f1_first_seed"]:.3f}',
              f'{len(seeds)}-seed mean {row["accuracy_mean"]:.1%} / {row["macro_f1_mean"]:.3f}')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--out", type=Path, required=True, help="A new experiment directory.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7, 19, 73, 2026])
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Seeds must be unique.")
    run(args.project, args.out, args.seeds)
