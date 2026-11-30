"""Choose actual held-out mistakes and decode their exact sampled frames."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

JOINTS = [11, 12, 13, 14, 15, 16, 23, 24]
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (0, 6), (1, 7), (6, 7)]
PREFERRED = {"Forward Reach": 3544, "Arm Cross": 3532, "Side Lean": 3888}


def run(project, output):
    report = json.loads((output / "results.json").read_text(encoding="utf-8"))
    source = project / "research_foundation/motion_labels_v3/reextracted_pose.npz"
    with np.load(source, allow_pickle=False) as data:
        pose = dict(zip(data["frames"].tolist(), data["plane"][:, JOINTS]))
    cap = cv2.VideoCapture(str(project / "data/raw_videos/seated_choreo.mp4"))
    choices = []
    try:
        for label, reference in PREFERRED.items():
            candidates = [row for row in report["traces"] if row["actual"] == label]
            sample = min(candidates, key=lambda r: (r["actual"] == r["predicted"],
                         min(abs(f - reference) for f in r["frame_ids"])))
            t = min(range(len(sample["frame_ids"])), key=lambda i: abs(sample["frame_ids"][i]-reference))
            frame = sample["frame_ids"][t]
            key = sample["segment_id"]
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, raw = cap.read()
            if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES)) != frame + 1:
                raise ValueError(f"Could not read exact frame {frame}")
            overlay = raw.copy()
            points = pose.get(frame)
            if points is not None:
                xy = np.rint(points[:, :2] * [1, -1]).astype(int)
                good = points[:, 3] >= .5
                for a, b in EDGES:
                    if good[a] and good[b]:
                        cv2.line(overlay, tuple(xy[a]), tuple(xy[b]), (230, 220, 40), 2, cv2.LINE_AA)
                for i in np.flatnonzero(good):
                    cv2.circle(overlay, tuple(xy[i]), 4, (50, 245, 255), -1, cv2.LINE_AA)
            for name, image in [("source", raw), ("overlay", overlay)]:
                if not cv2.imwrite(str(output / f"{key}_{name}.jpg"), image):
                    raise ValueError(f"Could not write {key} {name}")
            choices.append(dict(sample, frame=frame, time_index=t,
                                overlay_joint_count=int((points[:, 3] >= .5).sum()) if points is not None else 0))
    finally:
        cap.release()
    (output / "visual_selection.json").write_text(json.dumps(choices, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.project, args.output)
