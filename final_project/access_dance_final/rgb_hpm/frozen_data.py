"""Read the original 49 windows and enforce their recorded provenance."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


DEFAULT_PROJECT = Path(__file__).resolve().parents[2]
SEEDS = (42, 7, 19, 73, 2026)


def digest(path):
    with path.open("rb") as stream:
        hash_ = hashlib.sha256()
        for block in iter(lambda: stream.read(1024*1024), b""):
            hash_.update(block)
    return hash_.hexdigest()


def read_csv(file):
    with file.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(file, rows):
    with file.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_json(file, value):
    file.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def frozen(project):
    study = project / "research_foundation"
    reference = json.loads((study / "hpm_v3/run/real_results.json").read_text(encoding="utf-8"))
    old = study / "motion_labels_v3/segments.csv"
    raw = project / "analysis/raw_keypoints.npz"
    if digest(old) != reference["window_sha256"] or digest(raw) != reference["pose_sha256"]:
        raise ValueError("Frozen V3 inputs do not match the archived SHA-256.")
    rows = [r for r in read_csv(old) if r["evaluation_status"] == "evaluate"]
    groups = np.array([r["choreography_group"] for r in rows])
    if (len({r["segment_id"] for r in rows}) != 49 or len(rows) != 49 or sorted(set(groups)) != reference["folds"]
            or {r["video_id"] for r in rows} != {"clip_001"} or {r["recording_group_id"] for r in rows} != {"recording_001"}):
        raise ValueError("Expected the 49 single-recording development segments.")
    frame_sets = {}
    for r in rows:
        times = range(int(r["start_frame"]), int(r["stop_frame_exclusive"]))
        for f in times:
            if frame_sets.setdefault(f, r["choreography_group"]) != r["choreography_group"]:
                raise ValueError("Frames overlap across fold groups.")
    clocks = np.array([np.rint(np.linspace(int(r["start_frame"]), int(r["stop_frame_exclusive"])-1, 6)).astype(int)
                       for r in rows])
    fps = float(json.loads((project/"analysis/source.json").read_text(encoding="utf-8"))["fps"])
    return rows, groups, clocks, fps, reference


def legacy_imports(project, v2=False):
    sys.path.insert(0, str(project/"access_dance_final/tools"))
    sys.path.insert(0, str(project/"research_foundation/hpm_v4"))
    if v2:
        sys.path.insert(0, str(project/"research_foundation/hpm_v2"))


def splits(groups):
    for fold in sorted(set(groups)):
        yield fold, np.flatnonzero(groups != fold), np.flatnonzero(groups == fold)


def save_predictions(out, runs, entries, groups, refs, metadata):
    # Import only when the training environment is needed.
    from experiment import metrics
    labels = refs["labels"]
    labels = [r if isinstance(r, str) else r["label_name"] for r in labels]
    y = np.array([int(r["study_id"]) for r in entries])
    by_seed, predictions, class_rows, matrices = [], [], [], {}
    for (seed, model), pred in runs.items():
        if len(pred) != 49 or (pred < 0).any():
            raise ValueError(f"Missing predictions: {seed}, {model}")
        score = metrics(y, pred)
        by_seed.append(dict(model=model, seed=seed, **{k: score[k] for k in ("correct","total","accuracy","macro_f1")}))
        matrices[f"{seed}:{model}"] = score["confusion_true_rows"]
        for r in score["per_class"]:
            class_rows.append(dict(model=model, seed=seed, label=labels[int(r["study_id"])], **r))
        for i, row in enumerate(entries):
            predictions.append(dict(model=model, seed=seed, segment_id=row["segment_id"], fold=groups[i],
                                    actual=labels[y[i]], prediction=labels[pred[i]], correct=int(y[i]==pred[i])))
    summary = []
    for m in dict.fromkeys(r["model"] for r in by_seed):
        scores = [r for r in by_seed if r["model"] == m]
        record = dict(model=m, seeds=len(scores), correct_seed42=scores[0]["correct"], total=49)
        for metric in ("accuracy", "macro_f1"):
            values = [r[metric] for r in scores]
            record.update({f"{metric}_seed42": values[0], f"{metric}_mean": float(np.mean(values)),
                           f"{metric}_std": float(np.std(values))})
        summary.append(record)
        print(m, f'{record["accuracy_mean"]:.1%}', f'{record["macro_f1_mean"]:.3f}', flush=True)
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("summary",summary),("per_seed",by_seed),("predictions",predictions),("class_recall",class_rows)):
        save_csv(out/f"{name}.csv",rows)
    save_csv(out/"split_manifest.csv",[
        dict(segment_id=r["segment_id"], held_out_group=r["choreography_group"], action_id=r["study_id"],
             start_frame=r["start_frame"], stop_frame_exclusive=r["stop_frame_exclusive"], video_id=r["video_id"])
        for r in entries])
    save_json(out/"results.json", dict(**metadata, segments_sha256=refs["window_sha256"], pose_sha256=refs["pose_sha256"],
          source_video_id="clip_001", held_out_groups=refs["folds"],
          seeds=list(dict.fromkeys(seed for seed,_ in runs)), labels=labels, confusions=matrices))
