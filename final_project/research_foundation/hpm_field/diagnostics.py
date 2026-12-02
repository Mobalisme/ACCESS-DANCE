"""Check saved RGB predictions against pixel-shuffled-across-frames and mean-pose controls."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from experiment import MANIFEST, in_source, load_split, save_csv, score_rows, split_rows, summarize
from field import FieldPose, JOINTS


def run(trained, out):
    splits = split_rows(json.loads(MANIFEST.read_text()))
    rgb, xy, weight = load_split(splits["validation"], MANIFEST.parent)
    _, tx, tw = load_split(splits["train"], MANIFEST.parent)
    mean = (tx * tw[..., None]).sum(0) / tw.sum(0)[:, None]
    mean_error = ((mean - xy).norm(dim=-1) * weight).sum() / weight.sum()
    pilot = splits["pilot"]
    group = defaultdict(list)
    with (trained / "pilot_joints.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            group[row["model"], row["seed"], row["joint"].split("_")[1]].append(float(row["error_px"]))
    by_joint = [dict(model=k[0], seed=k[1], joint=k[2], n=len(v), mean_px=np.mean(v))
                for k, v in group.items()]
    controls = []
    torch.set_num_threads(4)
    with torch.inference_mode():
        for path in sorted(trained.glob("*.pt")):
            saved = torch.load(path, weights_only=True)
            model = FieldPose(saved["kind"])
            model.load_state_dict(saved["state"])
            pred = model.eval()(rgb)[0]
            matched = ((pred - xy).norm(dim=-1) * weight).sum() / weight.sum()
            # Mean over all non-identity circular permutations. Targets never move.
            mismatched = torch.stack([((pred.roll(k, 0) - xy).norm(dim=-1) * weight).sum() / weight.sum()
                                      for k in range(1, len(rgb))])
            controls.append(dict(model=model.kind, seed=saved["seed"], matched=float(matched),
                                 wrong_rgb=float(mismatched.mean()), training_mean=float(mean_error)))
    out.mkdir(parents=True, exist_ok=False)
    save_csv(out / "validation_controls.csv", controls)
    save_csv(out / "pilot_by_joint.csv", by_joint)
    mean_rows = score_rows(pilot, in_source(pilot, np.tile(mean.numpy(), (len(pilot), 1, 1))),
                           "train_mean_pose", "")
    save_csv(out / "mean_pose.csv", [summarize(mean_rows)])
    print(len(controls), "checkpoint controls", summarize(mean_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trained", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.trained, args.out)
