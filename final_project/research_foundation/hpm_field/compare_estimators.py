"""Compare frozen estimates and a train-only anatomical agreement fusion."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiment import MANIFEST, STUDY, load_split, save_csv, score_rows, split_rows, summarize
from field import BONDS, JOINTS


def projected_prior(rows):
    _, targets, weights = load_split(rows, MANIFEST.parent)
    points, weights = targets.numpy(), weights.numpy()
    samples = []
    for a, b in BONDS:
        valid = (weights[:, a] > 0) & (weights[:, b] > 0)
        distance = np.linalg.norm(points[valid, a] - points[valid, b], axis=-1)
        center = np.median(distance)
        samples.append((center, max(np.median(np.abs(distance - center)), 0.04)))
    return np.asarray(samples)


def fuse(candidates, prior):
    # A wide empirical 2D bone-length range allows foreshortening. A detector
    # with absent neighbors contributes no structural evidence for that bone.
    cost = np.zeros(candidates.shape[:2])
    count = np.zeros_like(cost)
    for (a, b), (center, spread) in zip(BONDS, prior, strict=True):
        length = np.linalg.norm(candidates[:, a] - candidates[:, b], axis=-1)
        keep = np.isfinite(length)
        violation = np.maximum(np.abs(length[keep] - center) / spread - 1, 0)
        for joint in (a, b):
            cost[keep, joint] += violation
            count[keep, joint] += 1
    finite = np.isfinite(candidates).all(-1)
    trust = np.exp(-cost / np.maximum(count, 1)) * finite
    total = trust.sum(0)
    combined = (np.nan_to_num(candidates) * trust[..., None]).sum(0)
    return np.divide(combined, total[:, None], out=np.full_like(combined, np.nan),
                     where=total[:, None] > 0)


def run(live, out):
    splits = split_rows(json.loads(MANIFEST.read_text()))
    prior = projected_prior(splits["train"])
    coordinates = {}
    for path in (STUDY / "track_a_replay/joints_2d.csv", live):
        with path.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                key = (int(row["frame"]), row["model"], row["joint"])
                if key in coordinates:
                    raise ValueError(key)
                coordinates[key] = [float(row[k]) if row[k] else np.nan for k in ("x_px", "y_px")]
    predictions = {}
    for row in splits["pilot"]:
        def estimate(name):
            return np.array([coordinates[row["frame"], name, joint] for joint in JOINTS])
        rtm = "rtmpose_live" if (row["frame"], "rtmpose_live", JOINTS[0]) in coordinates else "rtmpose"
        sources = {k: estimate(k) for k in dict.fromkeys(
            ["rtmpose", "mediapipe_same_crop", "mediapipe_archive", "mediapipe_live", rtm])}
        aff = np.array(row["source_from_input"])
        pair = np.stack([sources[rtm], sources["mediapipe_live"]])
        z = ((pair - aff[:, 2]) @ np.linalg.inv(aff[:, :2]).T) / 63.5 - 1
        sources["equal_mix"] = np.nanmean(pair, axis=0)
        sources["bone_mix"] = ((fuse(z, prior) + 1) * 63.5) @ aff[:, :2].T + aff[:, 2]
        for k, xy in sources.items():
            predictions.setdefault(k, []).append(xy)
    out.mkdir(parents=True, exist_ok=False)
    details, summary = [], []
    for name, coords in predictions.items():
        records = score_rows(splits["pilot"], coords, name, "")
        details.extend(records)
        summary.append(dict(model=name, **summarize(records)))
    save_csv(out / "pilot_joints.csv", details)
    save_csv(out / "results.csv", summary)
    save_csv(out / "bone_prior.csv", [dict(start=JOINTS[a], end=JOINTS[b],
                                           median=med, robust_scale=scale)
                                     for (a, b), (med, scale) in zip(BONDS, prior, strict=True)])
    print(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.live, args.out)
