"""ACCESS DANCE: annotated 3D poses -> variable-length GRU baseline.

Run with the existing mnist environment (NumPy + PyTorch; no MediaPipe import).
  python access_dance_04_gru.py run --project PROJECT_ROOT
  python access_dance_04_gru.py predict --dataset RUN_DIR --checkpoint RUN_DIR/checkpoint.pt --out predictions.csv

This is an offline, annotated-segment classifier, not continuous action detection
or HPM-Net. With one source video the validation set is an internal diagnostic;
it is also used for checkpoint selection, so it is NOT an independent test set.
No instructor scripts are imported or modified.
"""
import argparse
import copy
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import sys
from uuid import uuid4

import numpy as np
try:
    import torch
    from torch import nn
    from torch.nn.utils.rnn import pack_padded_sequence
except ImportError as error:
    raise SystemExit("PyTorch is required. Use miniconda3/envs/mnist/python.exe; ai_ml_final has no PyTorch.") from error


JOINTS = (0, 11, 12, 13, 14, 15, 16, 23, 24)
CHANNELS = ("x", "y", "z", "vx", "vy", "vz", "visibility", "valid")
SCHEMA = "access_dance_segment_gru_v1"
LIMITATIONS = [
    "Only manually annotated intervals are classified; unlabelled frames are not background labels.",
    "Latest segment of each class is held out; frames do not overlap, but nearby gestures from the same video are correlated.",
    "Validation is used for early stopping/checkpoint selection and is not an independent test set.",
    "One source video cannot measure generalization to new people, cameras, recordings or disability groups.",
    "MediaPipe coordinates and visibility are estimates; no measured 3D ground truth is provided.",
    "Segment shoulder-width normalization uses the whole interval; this implementation is offline.",
    "Softmax scores are not calibrated probabilities of correctness.",
]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_raw(path):
    with np.load(path, allow_pickle=False) as archive:
        rows = archive["data"]
    if rows.ndim != 2 or rows.shape[1] != 6 or len(rows) == 0 or len(rows) % 33:
        raise ValueError("Raw NPZ must contain complete 33-joint frames with six columns.")
    if not np.isfinite(rows[:, :2]).all() or np.any(rows[:, :2] != np.floor(rows[:, :2])):
        raise ValueError("Frame and landmark IDs must be finite integers.")
    ordered = rows[np.lexsort((rows[:, 1], rows[:, 0]))].reshape(-1, 33, 6)
    frames = ordered[:, 0, 0].astype(np.int64)
    if (np.any(frames < 0) or np.any(np.diff(frames) <= 0)
            or np.any(ordered[:, :, 0] != frames[:, None])
            or np.any(ordered[:, :, 1] != np.arange(33))):
        raise ValueError("Duplicate or incomplete frame/landmark IDs.")
    return frames, ordered[:, :, 2:5].copy(), ordered[:, :, 5].copy()


def read_segments(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    required = {"clip_id", "source_id", "manual_label", "clip_start_frame_inclusive", "clip_end_frame_exclusive"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("Segments CSV is empty or lacks required annotation columns.")
    seen = set()
    for row in rows:
        if not row["clip_id"].strip() or row["clip_id"] in seen:
            raise ValueError("Segment IDs must be nonempty and unique.")
        seen.add(row["clip_id"])
        if not row["manual_label"].strip() or not row["source_id"].strip():
            raise ValueError("Every training segment needs a source ID and manual label.")
        row["start"] = int(row["clip_start_frame_inclusive"])
        row["stop"] = int(row["clip_end_frame_exclusive"])
        if row["start"] < 0 or row["stop"] <= row["start"] or row["stop"] - row["start"] < 2:
            raise ValueError(f"Invalid or too short interval: {row['clip_id']}")
    if len({row["source_id"] for row in rows}) != 1:
        raise ValueError("This adapter accepts one raw video at a time. Do not mix source IDs.")
    rows.sort(key=lambda row: (row["start"], row["stop"], row["clip_id"]))
    for left, right in zip(rows, rows[1:]):
        if left["stop"] > right["start"]:
            raise ValueError(f"Overlapping annotations: {left['clip_id']}, {right['clip_id']}")
    return rows


def split_segments(rows, classes):
    """Split original intervals, never overlapping sliding windows."""
    split = np.full(len(rows), "train", dtype="<U10")
    for label in classes:
        indices = [i for i, row in enumerate(rows) if row["manual_label"] == label]
        if len(indices) < 2:
            raise ValueError(f"Class {label!r} needs at least two annotated intervals.")
        latest = max(indices, key=lambda i: (rows[i]["start"], rows[i]["clip_id"]))
        split[latest] = "validation"
    for a, left in enumerate(rows):
        for b, right in enumerate(rows):
            if split[a] != split[b] and left["source_id"] == right["source_id"]:
                if max(left["start"], right["start"]) < min(left["stop"], right["stop"]):
                    raise ValueError("Training and validation intervals share frames.")
    return split


def make_features(frames, raw, visibility, start, stop, fps, threshold):
    """Keep [start, stop), including missing source frames; never bridge gaps."""
    if not np.isfinite(fps) or fps <= 0 or not 0 <= threshold <= 1:
        raise ValueError("Positive FPS and visibility threshold in [0,1] are required.")
    wanted = np.arange(start, stop, dtype=np.int64)
    sequence = np.full((len(wanted), 33, 3), np.nan, dtype=np.float64)
    confidence = np.zeros((len(wanted), 33), dtype=np.float64)
    take = (frames >= start) & (frames < stop)
    if not take.any():
        raise ValueError(f"No detected frame in interval [{start}, {stop}).")
    local = frames[take] - start
    sequence[local] = raw[take]
    confidence[local] = np.clip(np.nan_to_num(visibility[take], nan=0, posinf=0, neginf=0), 0, 1)
    valid = np.isfinite(sequence).all(axis=-1) & (confidence >= threshold)
    width = np.linalg.norm(sequence[:, 11] - sequence[:, 12], axis=1)
    anchor_ok = valid[:, [11, 12]].all(axis=1) & np.isfinite(width) & (width > 1e-8)
    if not anchor_ok.any():
        raise ValueError(f"No reliable shoulder pair in interval [{start}, {stop}).")
    # Per-sample geometric normalization; no validation statistics fit the model.
    scale = float(np.median(width[anchor_ok]))
    center = np.nan_to_num(sequence[:, [11, 12]].mean(axis=1))
    usable = valid[:, JOINTS] & anchor_ok[:, None]
    position = np.zeros((len(wanted), len(JOINTS), 3), dtype=np.float32)
    normalized = (sequence[:, JOINTS] - center[:, None]) / scale
    position[usable] = normalized[usable].astype(np.float32)
    velocity = np.zeros_like(position)
    pair_ok = usable[1:] & usable[:-1]
    difference = np.diff(position, axis=0) * fps
    velocity[1:][pair_ok] = difference[pair_ok]
    confidence_selected = confidence[:, JOINTS].astype(np.float32)
    features = np.concatenate((position, velocity, confidence_selected[:, :, None],
                               usable[:, :, None].astype(np.float32)), axis=-1).reshape(len(wanted), -1)
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite model features.")
    quality = dict(shoulder_width_m=scale, detected_frames=int(take.sum()),
                   reliable_shoulder_frames=int(anchor_ok.sum()),
                   usable_joint_fraction=float(usable.mean()),
                   usable_wrist_fraction=float(usable[:, [JOINTS.index(15), JOINTS.index(16)]].mean()))
    return features, quality


def build_dataset(project, out, threshold=0.5):
    project, out = Path(project).resolve(), Path(out).resolve()
    if out.exists():
        raise ValueError(f"Choose a new output directory; refusing to replace {out}")
    raw_path, labels_path = project / "analysis/raw_keypoints.npz", project / "reviewed_segments.csv"
    info_path = project / "analysis/source.json"
    info = read_json(info_path)
    fps = float(info["fps"])
    frames, raw, visibility = read_raw(raw_path)
    rows = read_segments(labels_path)
    classes = sorted({row["manual_label"] for row in rows})
    splits = split_segments(rows, classes)
    container_frames = info.get("container_frames")
    if container_frames is not None and any(row["stop"] > int(container_frames) for row in rows):
        raise ValueError("Annotation extends beyond the source video frame count.")
    tracks, records = [], []
    for row, split in zip(rows, splits):
        features, quality = make_features(frames, raw, visibility, row["start"], row["stop"], fps, threshold)
        tracks.append(features)
        records.append(dict(clip_id=row["clip_id"], source_id=row["source_id"],
                            label=row["manual_label"], label_id=classes.index(row["manual_label"]),
                            start_frame=row["start"], stop_frame_exclusive=row["stop"],
                            recording_start_s=row.get("recording_start_s"),
                            recording_stop_s_exclusive=row.get("recording_end_s_exclusive"),
                            length=len(features), split=str(split), quality=quality))
    lengths = np.array([len(track) for track in tracks], dtype=np.int64)
    x = np.zeros((len(tracks), int(lengths.max()), tracks[0].shape[1]), dtype=np.float32)
    for i, track in enumerate(tracks):
        x[i, :len(track)] = track
    y = np.array([record["label_id"] for record in records], dtype=np.int64)
    manifest = dict(schema=SCHEMA, feature_config=dict(joints=list(JOINTS), channels=list(CHANNELS),
                    visibility_threshold=threshold, normalization="per-segment median shoulder width; per-frame shoulder origin",
                    velocity="shoulder widths per second; zero across invalid/missing pairs"),
                    source=info, source_ids=sorted({r["source_id"] for r in rows}),
                    provenance={"raw": {"path": str(raw_path), "sha256": sha256(raw_path)},
                                "annotations": {"path": str(labels_path), "sha256": sha256(labels_path)},
                                "source_metadata": {"path": str(info_path), "sha256": sha256(info_path)}},
                    classes=classes, segments=records, input_size=x.shape[-1],
                    split_policy="latest annotated segment of each class -> validation; no shared frames",
                    independent_test_set=False, limitations=LIMITATIONS)
    out.mkdir(parents=True)
    np.savez_compressed(out / "dataset.npz", features=x, labels=y, lengths=lengths, split=splits,
                        clip_ids=np.array([r["clip_id"] for r in records]))
    manifest["dataset_sha256"] = sha256(out / "dataset.npz")
    write_json(out / "dataset.json", manifest)
    print(f"Dataset: {len(rows)} intervals, {len(classes)} classes, lengths {lengths.min()}..{lengths.max()}")
    print(f"Split: {(splits == 'train').sum()} train / {(splits == 'validation').sum()} internal validation")
    return out


def load_dataset(directory):
    directory = Path(directory)
    manifest = read_json(directory / "dataset.json")
    if manifest["schema"] != SCHEMA or sha256(directory / "dataset.npz") != manifest["dataset_sha256"]:
        raise ValueError("Dataset schema or checksum mismatch; rebuild the dataset.")
    with np.load(directory / "dataset.npz", allow_pickle=False) as z:
        data = {key: z[key].copy() for key in z.files}
    x, lengths, labels = data["features"], data["lengths"], data["labels"]
    n = len(manifest["segments"])
    if (x.ndim != 3 or x.shape[0] != n or x.shape[2] != manifest["input_size"]
            or lengths.shape != (n,) or labels.shape != (n,) or not np.isfinite(x).all()
            or np.any(lengths < 1) or np.any(lengths > x.shape[1])
            or np.any(labels < 0) or np.any(labels >= len(manifest["classes"]))):
        raise ValueError("Invalid dataset tensor shapes or labels.")
    for i, segment in enumerate(manifest["segments"]):
        if (str(data["clip_ids"][i]) != segment["clip_id"] or int(labels[i]) != segment["label_id"]
                or str(data["split"][i]) != segment["split"] or int(lengths[i]) != segment["length"]
                or manifest["classes"][int(labels[i])] != segment["label"]):
            raise ValueError("Dataset and annotation manifest disagree.")
    if not set(data["split"].tolist()).issubset({"train", "validation"}):
        raise ValueError("Unknown dataset partition.")
    return data, manifest


def training_statistics(features, lengths):
    tokens = np.concatenate([track[:int(length)] for track, length in zip(features, lengths)], axis=0)
    return tokens.mean(axis=0).astype(np.float32), np.maximum(tokens.std(axis=0), 0.1).astype(np.float32)


class SegmentGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_classes):
        super().__init__()
        self.register_buffer("feature_mean", torch.zeros(input_size))
        self.register_buffer("feature_scale", torch.ones(input_size))
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, features, lengths):
        normalized = (features - self.feature_mean) / self.feature_scale
        packed = pack_padded_sequence(normalized, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, hidden = self.gru(packed)
        return self.classifier(hidden[-1])


def metrics(labels, logits, classes):
    predicted = np.asarray(logits).argmax(axis=1)
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    np.add.at(matrix, (labels, predicted), 1)
    per_class = {}
    for i, name in enumerate(classes):
        tp, support, predictions = int(matrix[i, i]), int(matrix[i].sum()), int(matrix[:, i].sum())
        precision = tp / predictions if predictions else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[name] = dict(support=support, precision=precision, recall=recall, f1=f1)
    return dict(samples=len(labels), correct=int(np.trace(matrix)), accuracy=float(np.trace(matrix) / len(labels)),
                macro_f1=float(np.mean([row["f1"] for row in per_class.values()])),
                confusion_matrix_true_rows_predicted_columns=matrix.tolist(), class_order=classes, per_class=per_class)


def load_model(checkpoint, device="cpu"):
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    if saved["schema"] != SCHEMA:
        raise ValueError("Unsupported checkpoint schema.")
    model = SegmentGRU(**saved["model_config"]).to(device)
    model.load_state_dict(saved["state_dict"])
    model.eval()
    return model, saved


def train_model(dataset, epochs=200, patience=40, hidden_size=32, seed=42, learning_rate=0.003):
    if epochs < 1 or patience < 1 or hidden_size < 1 or not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Epochs, patience, hidden size and learning rate must be positive.")
    dataset = Path(dataset)
    checkpoint_path = dataset / "checkpoint.pt"
    if checkpoint_path.exists():
        raise ValueError("Checkpoint already exists; use a new run directory.")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    data, manifest = load_dataset(dataset)
    train = np.flatnonzero(data["split"] == "train")
    validation = np.flatnonzero(data["split"] == "validation")
    if not len(train) or not len(validation):
        raise ValueError("Both training and validation partitions are required.")
    classes = manifest["classes"]
    mean, scale = training_statistics(data["features"][train], data["lengths"][train])
    config = dict(input_size=manifest["input_size"], hidden_size=hidden_size, num_classes=len(classes))
    model = SegmentGRU(**config)
    model.feature_mean.copy_(torch.from_numpy(mean))
    model.feature_scale.copy_(torch.from_numpy(scale))
    initial_parameters = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
    x = torch.from_numpy(data["features"])
    lengths = torch.from_numpy(data["lengths"])
    y = torch.from_numpy(data["labels"])
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.001)
    # Balanced loss fitted from the training partition only.
    counts = np.bincount(data["labels"][train], minlength=len(classes))
    if np.any(counts == 0):
        raise ValueError("Every class must occur in the training partition.")
    class_weights = torch.tensor(len(train) / (len(classes) * counts), dtype=torch.float32)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    with torch.no_grad():
        initial_loss = float(criterion(model(x[train], lengths[train]), y[train]))
    best_loss, best_state, best_epoch, stale, history = float("inf"), None, 0, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad()
        loss = criterion(model(x[train], lengths[train]), y[train])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss.")
        loss.backward()
        gradient_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 5.0))
        if not np.isfinite(gradient_norm):
            raise ValueError("Nonfinite training gradients.")
        optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(x, lengths)
            train_loss = float(criterion(logits[train], y[train]))
            val_loss = float(nn.functional.cross_entropy(logits[validation], y[validation]))
        if not np.isfinite([train_loss, val_loss]).all():
            raise ValueError("Nonfinite evaluation loss.")
        train_accuracy = float((logits[train].argmax(1) == y[train]).float().mean())
        val_accuracy = float((logits[validation].argmax(1) == y[validation]).float().mean())
        history.append(dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss,
                            train_accuracy=train_accuracy, validation_accuracy=val_accuracy,
                            gradient_norm=gradient_norm))
        if val_loss < best_loss - 1e-6:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 20 == 0:
            print(f"Epoch {epoch:3}: train loss {train_loss:.4f}, internal validation {val_accuracy:.0%} ({len(validation)} intervals)")
        if stale >= patience:
            break
    last_logits = logits.detach().numpy().copy()
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        reference = model(x, lengths)
        final_loss = float(criterion(reference[train], y[train]))
    change = max(float((parameter.detach() - initial_parameters[name]).abs().max())
                 for name, parameter in model.named_parameters())
    if change <= 0 or final_loss >= initial_loss:
        raise ValueError("Training did not update weights and reduce training loss.")
    saved = dict(schema=SCHEMA, model_config=config, state_dict=model.state_dict(), classes=classes,
                 feature_config=manifest["feature_config"], seed=seed, best_epoch=best_epoch,
                 dataset_sha256=manifest["dataset_sha256"],
                 training_clip_ids=[manifest["segments"][i]["clip_id"] for i in train],
                 validation_clip_ids=[manifest["segments"][i]["clip_id"] for i in validation])
    torch.save(saved, checkpoint_path)
    restored, _ = load_model(checkpoint_path)
    with torch.no_grad():
        restored_logits = restored(x, lengths)
    maximum_error = float((reference - restored_logits).abs().max())
    if not torch.allclose(reference, restored_logits, rtol=1e-6, atol=1e-6):
        raise ValueError("Reloaded checkpoint predictions differ from the selected model.")
    report = dict(schema=SCHEMA, device="cpu", seed=seed, torch_version=str(torch.__version__),
                  numpy_version=str(np.__version__), python_version=sys.version.split()[0],
                  model_config=config, parameter_count=sum(p.numel() for p in model.parameters()),
                  requested_epochs=epochs, completed_epochs=len(history), patience=patience,
                  learning_rate=learning_rate, weight_decay=0.001, best_epoch=best_epoch,
                  initial_training_loss=initial_loss, selected_training_loss=final_loss,
                  last_epoch_training_loss=history[-1]["train_loss"],
                  last_epoch_train=metrics(data["labels"][train], last_logits[train], classes),
                  last_epoch_validation=metrics(data["labels"][validation], last_logits[validation], classes),
                  maximum_parameter_change=change, checkpoint_reload_maximum_logit_error=maximum_error,
                  normalization_fit_clip_ids=saved["training_clip_ids"],
                  train=metrics(data["labels"][train], reference[train].numpy(), classes),
                  validation=metrics(data["labels"][validation], reference[validation].numpy(), classes),
                  checkpoint_selection="lowest validation cross entropy; all reported primary metrics use this checkpoint",
                  annotation_provenance=manifest["provenance"], dataset_sha256=manifest["dataset_sha256"],
                  independent_test_set=False, limitations=LIMITATIONS)
    write_json(dataset / "training_report.json", report)
    with (dataset / "training_history.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"Selected epoch {best_epoch}; train {report['train']['accuracy']:.0%}; internal validation {report['validation']['accuracy']:.0%}")
    print(f"Checkpoint reload maximum logit error: {maximum_error:.3g}")
    return checkpoint_path, report


def predict(dataset, checkpoint, out):
    dataset, checkpoint, out = Path(dataset), Path(checkpoint), Path(out)
    if out.exists():
        raise ValueError(f"Prediction output already exists: {out}")
    torch.set_num_threads(1)
    data, manifest = load_dataset(dataset)
    model, saved = load_model(checkpoint)
    if saved["feature_config"] != manifest["feature_config"] or saved["classes"] != manifest["classes"]:
        raise ValueError("Dataset features/classes differ from the checkpoint; do not reorder labels.")
    with torch.no_grad():
        probabilities = torch.softmax(model(torch.from_numpy(data["features"]), torch.from_numpy(data["lengths"])), dim=1).numpy()
    same_dataset = saved["dataset_sha256"] == manifest["dataset_sha256"]
    fields = ["clip_id", "source_id", "start_frame", "stop_frame_exclusive", "recording_start_s",
              "recording_stop_s_exclusive", "length", "annotation", "prediction", "softmax_score",
              "evaluation_role", *[f"score_{name}" for name in saved["classes"]]]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for segment, scores in zip(manifest["segments"], probabilities):
            predicted = int(scores.argmax())
            row = {key: segment[key] for key in fields if key in segment}
            row.update(annotation=segment["label"], prediction=saved["classes"][predicted],
                       softmax_score=float(scores[predicted]),
                       evaluation_role=segment["split"] if same_dataset else "new_annotated_data")
            row.update({f"score_{name}": float(score) for name, score in zip(saved["classes"], scores)})
            writer.writerow(row)
            print(f"{segment['clip_id']:18} [{row['evaluation_role']:10}] {row['prediction']:10} score={row['softmax_score']:.3f}")
    return probabilities


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("build", "run"):
        mode = sub.add_parser(command)
        mode.add_argument("--project", type=Path, default=Path(__file__).resolve().parent.parent)
        mode.add_argument("--out", type=Path, help="New run directory; existing directories are never replaced")
        mode.add_argument("--visibility", type=float, default=0.5)
    for command in ("train", "run"):
        mode = sub.add_parser(command) if command == "train" else sub.choices["run"]
        if command == "train":
            mode.add_argument("--dataset", type=Path, required=True)
        mode.add_argument("--epochs", type=int, default=200)
        mode.add_argument("--patience", type=int, default=40)
        mode.add_argument("--hidden-size", type=int, default=32)
        mode.add_argument("--seed", type=int, default=42)
        mode.add_argument("--learning-rate", type=float, default=0.003)
    mode = sub.add_parser("predict")
    mode.add_argument("--dataset", type=Path, required=True)
    mode.add_argument("--checkpoint", type=Path, required=True)
    mode.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command in ("build", "run"):
            out = args.out or args.project / "data/output/ACCESS_DANCE_GRU" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:6])
            args.dataset = build_dataset(args.project, out, args.visibility)
            print(f"Run directory: {args.dataset.resolve()}")
        if args.command in ("train", "run"):
            checkpoint, _ = train_model(args.dataset, args.epochs, args.patience, args.hidden_size, args.seed, args.learning_rate)
            if args.command == "run":
                predict(args.dataset, checkpoint, args.dataset / "predictions.csv")
        if args.command == "predict":
            predict(args.dataset, args.checkpoint, args.out)
        if args.command in ("run", "train"):
            print("LIMIT: same-video internal validation, selected on validation; no independent test set.")
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    sys.exit(main())
