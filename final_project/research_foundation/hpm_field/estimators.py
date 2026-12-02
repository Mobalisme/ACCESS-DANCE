"""Replay a crop-matched MediaPipe baseline and optionally the pinned RTMPose ONNX."""
import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
STUDY = HERE.parent / "inmeoreo2" / "HPM-Pose-Study"
MP_IDS = (11, 12, 13, 14, 15, 16, 23, 24)


def run(out, onnx):
    if out.exists():
        raise FileExistsError(out)
    manifest = json.loads((STUDY / "data/manifest.json").read_text())
    session = None
    if onnx:
        if hashlib.sha256(onnx.read_bytes()).hexdigest() != manifest["teacher_sha256"]:
            raise ValueError("Unexpected RTMPose weights")
        if importlib.util.find_spec("onnxruntime") is None:
            sys.path.append(str(HERE / ".runtime"))
        import onnxruntime as ort
        sys.path.insert(0, str(PROJECT / "access_dance_final/hpm_pose"))
        from compare_pose import infer_rtm
        session = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    with np.load(STUDY / "data/frames.npz") as data:
        ids = {int(f): i for i, f in enumerate(data["ids"])}
        frames = data["frames"]
    records = []
    with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=2,
                                min_detection_confidence=0.5) as model:
        for row in manifest["records"]:
            if row["split"] != "pilot":
                continue
            # Undo the archived 192x256 -> 128x128 resize and padding to recover
            # the original crop-to-source transform of the comparison pipeline.
            padded_to_crop = np.array([[2, 0, -31.5], [0, 2, 0.5], [0, 0, 1]])
            inverse = np.asarray(row["source_from_input"]) @ np.linalg.inv(padded_to_crop)
            crop = cv2.warpAffine(frames[ids[row["frame"]]], inverse, (192, 256),
                                  flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            result = model.process(crop).pose_landmarks
            points = np.full((8, 3), np.nan)
            if result:
                for k, idx in enumerate(MP_IDS):
                    p = result.landmark[idx]
                    xy = inverse @ [p.x * 192, p.y * 256, 1]
                    points[k] = (*xy, p.visibility)
            estimates = {"mediapipe_live": points}
            if session is not None:
                estimates["rtmpose_live"] = infer_rtm(session, crop, inverse)
            for name, arr in estimates.items():
                for joint, (x, y, score) in zip(manifest["joint_order"], arr, strict=True):
                    records.append(dict(frame=row["frame"], joint=joint, model=name,
                                        x_px=x, y_px=y, native_score=score))
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    print(f"{len(records)} joint estimates, MediaPipe {mp.__version__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--onnx", type=Path)
    args = parser.parse_args()
    run(args.out, args.onnx)
