"""Evaluate the frozen HPM model on a separately reviewed recording."""
import argparse
import json
from pathlib import Path

import torch

from experiment import Classifier, digest, load_raw, metrics, read, sample, suppression, write_csv


def evaluate(project, checkpoint, manifest_file, output):
    model_info = torch.load(checkpoint, map_location="cpu", weights_only=True)
    manifest = json.loads(manifest_file.read_text(encoding="utf-8-sig"))
    if (manifest.get("used_for_training_or_development") is not False
            or not manifest.get("recording_group_id")
            or manifest["recording_group_id"] == model_info["train_recording"]):
        raise ValueError("The recording must have a separate source and have been held out of development")
    base = manifest_file.parent
    video, pose, labels = (base / manifest[k] for k in ("video", "raw_pose", "segments"))
    registry = read(project / "research_foundation/v1/video_registry.csv")
    development_hashes = {row["sha256"].casefold() for row in registry
                          if row["recording_group_id"] == model_info["train_recording"]}
    if digest(video) in development_hashes | {model_info["development_video_sha256"]}:
        raise ValueError("Video matches an existing development recording")
    if digest(pose) == model_info["raw_pose_sha256"]:
        raise ValueError("Pose data matches the development recording")
    entries = read(labels)
    if not entries:
        raise ValueError("No independently reviewed segments were supplied")
    trained = model_info["trained_ids"]
    vocabulary = model_info["labels"]
    accepted, untrained = [], []
    for row in entries:
        if row.get("review_status") != "approved":
            raise ValueError("Independent labels must be reviewed before prediction")
        idx = int(row["study_id"])
        if not 0 <= idx < len(vocabulary):
            raise ValueError(f"Unknown study ID: {idx}")
        if idx in trained:
            accepted.append(row)
        else:
            untrained.append(row["segment_id"])
    if not accepted:
        raise ValueError("No independent samples for the classes this checkpoint learned")
    frame_data = load_raw(project, pose)
    short, long, _ = sample(*frame_data, accepted)
    model = Classifier(model_info["model"])
    model.load_state_dict(model_info["state"])
    model.eval()
    with torch.no_grad():
        logits, _ = model(short, long)
        predicted = logits.masked_fill(suppression(trained), -1e4).argmax(-1).tolist()
    actual = [int(row["study_id"]) for row in accepted]
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "predictions.csv", [
        dict(segment_id=row["segment_id"], actual=vocabulary[y], predicted=vocabulary[p],
             correct=int(y == p)) for row, y, p in zip(accepted, actual, predicted)
    ])
    (output / "results.json").write_text(json.dumps(dict(
        recording_group_id=manifest["recording_group_id"], video_sha256=digest(video),
        pose_sha256=digest(pose), segments_sha256=digest(labels), checkpoint_sha256=digest(checkpoint),
        label_order=vocabulary, checkpoint_label_ids=trained, labels_present=sorted(set(actual)),
        untrained_class_segments=untrained, full_12_label_accuracy=None if len(trained) < 12 else
        (metrics(actual, predicted)["accuracy"] if len(set(actual)) == 12 else None),
        supported_subset=metrics(actual, predicted),
    ), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("project", "checkpoint", "manifest", "output"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    evaluate(args.project, args.checkpoint, args.manifest, args.output)
