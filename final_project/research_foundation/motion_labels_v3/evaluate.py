"""Build the review dataset and evaluate fixed classifiers by choreography block."""

import argparse
import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path, delimiter=","):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, delimiter=delimiter))


def write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reflect(xyz):
    mirrored = xyz[:, [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9]].copy()
    mirrored[:, :, 0] *= -1
    return mirrored


def anatomical(track, hand):
    xyz = track[:, :, :3].astype(float)
    xyz[track[:, :, 7] == 0] = np.nan
    return np.concatenate([xyz, hand], axis=1)


def geometry(xyz):
    blocks = []
    for shoulder, elbow, wrist, finger in [(1, 3, 5, 9), (2, 4, 6, 10)]:
        upper = xyz[:, elbow] - xyz[:, shoulder]
        forearm = xyz[:, wrist] - xyz[:, elbow]
        arm = xyz[:, wrist] - xyz[:, shoulder]
        hand = xyz[:, finger] - xyz[:, wrist]
        extension = np.linalg.norm(arm, axis=1)
        bend = (upper * forearm).sum(axis=1) / np.maximum(
            np.linalg.norm(upper, axis=1) * np.linalg.norm(forearm, axis=1), 1e-6
        )
        blocks.extend([upper, arm, hand, extension, bend])
    shoulder_axis = xyz[:, 1] - xyz[:, 2]
    torso = (xyz[:, 1] + xyz[:, 2] - xyz[:, 7] - xyz[:, 8]) / 2
    wrists = xyz[:, 5] - xyz[:, 6]
    elbows = xyz[:, 3] - xyz[:, 4]
    blocks.extend([shoulder_axis, torso, wrists, np.linalg.norm(wrists, axis=1), elbows])
    return np.column_stack(blocks)


def temporal_bins(xyz, n_bins):
    channels = geometry(xyz)
    # Split into equal fractions of the action. Missing values stay missing when
    # an entire time bin is hidden; the training fold supplies the fill values.
    means = []
    for interval in np.array_split(channels, n_bins):
        values = []
        for column in interval.T:
            observed = column[np.isfinite(column)]
            values.append(np.median(observed) if len(observed) else np.nan)
        means.append(np.array(values))
    return np.stack(means)


def temporal_summary(xyz):
    means = temporal_bins(xyz, 4)
    return np.concatenate([means.ravel(), means[-1] - means[0]])


class TemporalClassifier(nn.Module):
    def __init__(self, input_size, class_count):
        super().__init__()
        self.temporal = nn.GRU(input_size, 24, batch_first=True)
        self.output = nn.Linear(24, class_count)

    def forward(self, sequence):
        _, state = self.temporal(sequence)
        return self.output(state[-1])


def classify_sequences(train, labels, validation, classes):
    flat = train.reshape(-1, train.shape[-1])
    keep = np.isfinite(flat).sum(axis=0) >= 2
    center = np.nanmedian(flat[:, keep], axis=0)
    scale = np.maximum(np.nanstd(flat[:, keep], axis=0), 0.15)

    def normalize(sequences):
        sequences = sequences[:, :, keep]
        presence = np.isfinite(sequences)
        values = np.clip(np.nan_to_num((sequences - center) / scale), -6, 6)
        return torch.from_numpy(np.concatenate([values, presence], axis=-1)).float()

    train_tensor, val_tensor = normalize(train), normalize(validation)
    local_labels = np.searchsorted(classes, labels)
    target = torch.from_numpy(local_labels).long()
    class_weights = torch.from_numpy(1 / np.bincount(local_labels)).float()
    votes = []
    # Fixed seeds and epochs. Held-out scores never select an epoch or seed.
    for seed in (42, 43, 44):
        torch.manual_seed(seed)
        model = TemporalClassifier(train_tensor.shape[-1], len(classes))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.015)
        loss_function = nn.CrossEntropyLoss(weight=class_weights)
        for _ in range(90):
            optimizer.zero_grad()
            loss_function(model(train_tensor), target).backward()
            optimizer.step()
        with torch.inference_mode():
            votes.append(model(val_tensor).softmax(1).numpy())
    return np.asarray(classes)[np.mean(votes, axis=0).argmax(axis=1)]


def get_hand_positions(original, start, stop):
    frames, raw, visibility = original
    selected = (frames >= start) & (frames < stop)
    poses = raw[selected]
    hand = np.full((stop - start, 2, 3), np.nan)
    for col, idx in enumerate((19, 20)):
        confidence = visibility[selected]
        ok = (confidence[:, idx] >= 0.5) & (confidence[:, [11, 12]].min(axis=1) >= 0.5)
        ok &= (confidence[:, (15, 16)[col]] >= 0.5)
        hand[frames[selected][ok] - start, col] = (
            poses[ok, idx] - poses[ok][:, [11, 12]].mean(axis=1)
        )
    return hand


def run(project, out):
    extension = project / "research_foundation/motion_labels_v2"
    old_labels = read(extension / "label_definitions.csv")
    definitions = {row["study_id"]: row["label_name"] for row in old_labels}
    features = load_module("gru_features", project / "scripts/access_dance_04_gru.py")
    movement = load_module("motion_model", project / "research_foundation/motion_accuracy_v1/compare_motion.py")
    source = json.loads((project / "analysis/source.json").read_text(encoding="utf-8-sig"))
    original = features.read_raw(project / "analysis/raw_keypoints.npz")
    fps = float(source["fps"])
    frames = {int(row["clip_frame"]): row["decoder_timestamp_ms"]
              for row in read(project / "source_frame_map.csv")}
    manual = read(out / "annotations.tsv", "\t")
    rows, descriptions, sequences = [], [], []
    pose_file = out / "reextracted_pose.npz"
    recovered = None
    if pose_file.exists():
        with np.load(pose_file, allow_pickle=False) as data:
            recovered = [(data["frames"], data[key][:, :, :3], data[key][:, :, 3])
                         for key in ("plane", "world")]
    for n, row in enumerate(manual, 1):
        start, stop = int(row["start"]), int(row["stop"])
        if not 0 <= start < stop < source["container_frames"]:
            raise ValueError(f"Invalid annotation {row}")
        track_flat, quality = features.make_features(*original, start, stop, fps, 0.5)
        track = track_flat.reshape(-1, 9, 8)
        hand = get_hand_positions(original, start, stop) / quality["shoulder_width_m"]
        xyz = anatomical(track, hand)
        # A minimal signal check uses the same pose visibility rule as feature extraction.
        status = row["use"]
        if status == "evaluate" and quality["reliable_shoulder_frames"] < (stop - start) / 2:
            status = "low_pose_coverage"
        rows.append(dict(
            segment_id=f"V3_{n:02d}", video_id="clip_001", recording_group_id="recording_001",
            choreography_group=row["group"], study_id=row["id"], study_label=definitions[row["id"]],
            start_frame=start, stop_frame_exclusive=stop, clip_start_s=f"{start / fps:.3f}",
            clip_stop_s=f"{stop / fps:.3f}", recording_start_s=f"{float(frames[start]) / 1000:.3f}",
            recording_stop_s=f"{float(frames[stop]) / 1000:.3f}", phase=row["phase"],
            composite=row["composite"], evaluation_status=status, wrist_visibility_fraction=round(
                quality["usable_wrist_fraction"], 3), video_evidence=row["evidence"],
        ))
        summary = [
            movement.describe(track, "motion_summary"),
            temporal_summary(xyz),
            temporal_summary(reflect(xyz)),
        ]
        sequences.append((temporal_bins(xyz, 6), temporal_bins(reflect(xyz), 6)))
        if recovered is not None:
            stats = []
            for pose in recovered:
                try:
                    track_new, pose_quality = features.make_features(*pose, start, stop, fps, 0.5)
                    hand_new = get_hand_positions(pose, start, stop) / pose_quality["shoulder_width_m"]
                    joints = anatomical(track_new.reshape(-1, 9, 8), hand_new)
                    stats.append((temporal_summary(joints), temporal_summary(reflect(joints)),
                                  pose_quality["usable_wrist_fraction"]))
                except ValueError:
                    stats.append((np.full_like(summary[1], np.nan), np.full_like(summary[2], np.nan), None))
            planar, world = stats
            rows[-1]["reextracted_wrist_visibility_fraction"] = (
                round(planar[2], 3) if planar[2] is not None else ""
            )
            summary.extend([planar[0], planar[1], np.concatenate([planar[0], world[0]]),
                            np.concatenate([planar[1], world[1]])])
        descriptions.append(summary)

    active = [i for i, row in enumerate(rows) if row["evaluation_status"] == "evaluate"]
    for j, a in enumerate(active):
        for b in active[j + 1:]:
            if rows[a]["stop_frame_exclusive"] > rows[b]["start_frame"]:
                raise ValueError(f"Overlapping or unsorted evaluation rows: {a}, {b}")
            if (rows[a]["choreography_group"] != rows[b]["choreography_group"]
                    and rows[b]["start_frame"] - rows[a]["stop_frame_exclusive"] < round(2 * fps)):
                raise ValueError(f"Insufficient separation between different groups: {a}, {b}")
    per_label_groups = {key: {rows[i]["choreography_group"] for i in active if rows[i]["study_id"] == key}
                        for key in definitions}
    covered = sorted(key for key, groups in per_label_groups.items() if len(groups) >= 2)
    active = [i for i in active if rows[i]["study_id"] in covered]
    y = np.array([int(rows[i]["study_id"]) for i in active])
    groups = np.array([rows[i]["choreography_group"] for i in active])
    values = [np.stack([descriptions[i][j] for i in active]) for j in range(len(descriptions[0]))]
    compact, temporal, mirrored = values[:3]
    variants = [
        ("motion_summary_nearest", compact, "nearest", None),
        ("anatomical_temporal_nearest", temporal, "nearest", None),
        ("anatomical_temporal_ridge", temporal, "ridge", None),
        ("anatomical_temporal_mirror_ridge", temporal, "ridge", mirrored),
    ]
    if recovered is not None:
        variants.extend([
            ("reextracted_2d_mirror_ridge", values[3], "ridge", values[4]),
            ("reextracted_2d_3d_mirror_ridge", values[5], "ridge", values[6]),
        ])
    sequence_normal, sequence_mirrored = (
        np.stack([sequences[i][j] for i in active]) for j in range(2)
    )
    variants.append(("anatomical_sequence_mirror_gru", sequence_normal, "gru", sequence_mirrored))
    torch.set_num_threads(1)
    all_predictions, all_scores = [], {}
    for name, vectors, classifier, reflected_features in variants:
        predicted = np.full(len(active), -1)
        for group in sorted(set(groups)):
            train = groups != group
            val = np.flatnonzero(~train)
            if set(y[train]) != set(y):
                raise ValueError(f"A label is absent from training without group {group}")
            train_x, train_y = vectors[train], y[train]
            if reflected_features is not None:
                train_x = np.concatenate([train_x, reflected_features[train]])
                train_y = np.tile(train_y, 2)
            if classifier == "gru":
                fold_predictions = classify_sequences(train_x, train_y, vectors[val], sorted(set(y)))
            else:
                fold_predictions = [movement.predict(train_x, train_y, vectors[k], classifier) for k in val]
            for k, prediction in zip(val, fold_predictions):
                predicted[k] = prediction
                row = rows[active[k]]
                all_predictions.append(dict(
                    method=name, group=group, segment_id=row["segment_id"],
                    label=row["study_label"], predicted=definitions[f"{prediction:02d}"],
                    correct=int(prediction == y[k])
                ))
        label_indices = [int(key) for key in covered]
        score = movement.scores(np.searchsorted(label_indices, y),
                                np.searchsorted(label_indices, predicted), len(covered))
        score["by_label"] = {
            definitions[key]: dict(correct=int(np.sum((y == int(key)) & (predicted == y))),
                                   total=int(np.sum(y == int(key))))
            for key in covered
        }
        score["by_group"] = {
            group: dict(correct=int(np.sum((groups == group) & (predicted == y))),
                        total=int(np.sum(groups == group)))
            for group in sorted(set(groups))
        }
        all_scores[name] = score
    coverage = [dict(
        study_id=key, label=label, evaluated_samples=sum(rows[i]["study_id"] == key for i in active),
        distinct_evaluation_groups=len(per_label_groups[key]),
        review_only_samples=sum(row["study_id"] == key and row["evaluation_status"] != "evaluate" for row in rows)
    ) for key, label in definitions.items()]
    report = dict(
        protocol="Leave one contiguous choreography block out; same single recording and performer",
        eligible_label_count=len(covered), evaluated_segments=len(active), folds=len(set(groups)),
        registered_labels=len(definitions), full_12_label_accuracy=None, independent_recording_test=False,
        label_order=[definitions[key] for key in covered], coverage=coverage,
        audit_counts=dict(Counter(row["evaluation_status"] for row in rows)), results=all_scores,
    )
    if recovered is not None:
        report["active_frames_reextracted"] = len(recovered[0][0])
        report["mean_segment_wrist_visibility"] = {
            column: float(np.mean([float(rows[i][column] or 0) for i in active]))
            for column in ["wrist_visibility_fraction", "reextracted_wrist_visibility_fraction"]
        }
    write(out / "segments.csv", rows)
    write(out / "predictions.csv", all_predictions)
    (out / "results.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "label_order": report["label_order"], "coverage": coverage, "counts": report["audit_counts"],
        "scores": {key: [value["correct"], value["total"], value["accuracy"], value["macro_f1"]]
                   for key, value in all_scores.items()},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.project, args.output)
