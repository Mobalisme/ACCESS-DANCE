"""Independent synthetic-actor check and depth sampling at predicted 2D coordinates."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiment import HERE, STUDY, fit, load_split, save_csv
from field import JOINTS, KINDS


def main(out):
    manifest = STUDY / "synthetic/manifest.json"
    doc = json.loads(manifest.read_text())
    if doc["joint_order"] != JOINTS:
        raise ValueError("Joint order mismatch")
    splits = {"train": [], "validation": [], "pilot": []}
    for r in doc["records"]:
        part = {0: "train", 1: "train", 2: "validation", 3: "pilot"}[r["actor"]]
        if (part == "pilot") != (r["split"] == "synthetic_test"):
            raise ValueError("Inconsistent actor split")
        splits[part].append(r)
    tensors = {k: load_split(rows, manifest.parent) for k, rows in splits.items()}
    held = {r["frame"]: r for r in splits["pilot"]}
    if len(held) != len(splits["pilot"]):
        raise ValueError("Duplicate held-out frame")
    depth = {f: np.load(manifest.parent / r["depth_m"]) for f, r in held.items()}
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    config = dict(epochs=14, seeds=[416, 417, 418], device="cpu", torch=torch.__version__,
                  depth="nearest surface sample at the predicted RGB joint, metres",
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 (manifest, Path(__file__), HERE / "experiment.py", HERE / "field.py")})
    (out / "config.json").write_text(json.dumps(config, indent=2))
    save_csv(out / "split.csv", [dict(split=part, actor=r["actor"], frame=r["frame"],
                                      action=r["action"]) for part, rows in splits.items() for r in rows])
    results, details = [], []
    for seed in config["seeds"]:
        for kind in KINDS:
            records, summary = fit(kind, seed, splits, tensors, 14, out)
            for row in records:
                f, j = row["frame"], JOINTS.index(row["joint"])
                z = held[f]["joints_camera_m"][j][2]
                for prefix, x, y in (("pred", row["x"], row["y"]),
                                     ("ref", row["ref_x"], row["ref_y"])):
                    u, v = np.rint([x, y]).astype(int)
                    image = depth[f]
                    sample = image[v, u] if 0 <= v < len(image) and 0 <= u < image.shape[1] else np.nan
                    row[prefix + "_surface_error_m"] = abs(float(sample) - z) if np.isfinite(sample) else None
            errors = [r["pred_surface_error_m"] for r in records if r["pred_surface_error_m"] is not None]
            summary.update(finite_depth=len(errors), surface_mae_m=np.mean(errors) if errors else None)
            results.append(summary)
            details.extend(records)
    save_csv(out / "results.csv", results)
    save_csv(out / "joint_depth.csv", details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
