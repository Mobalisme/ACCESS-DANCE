"""Extract and analyze local calibration footage plus optional still photographs."""

import argparse
import csv
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from joint_geometry import SIDES, analyze, rows_for_export


def detect(model, image):
    # Preserve the image coordinates used for the 2D overlay.
    height, width = image.shape[:2]
    result = model.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not result.pose_landmarks or not result.pose_world_landmarks:
        missing = np.full((33, 4), np.nan)
        return missing, missing.copy()
    plane = np.asarray([(p.x * width, p.y * height, p.z, p.visibility) for p in result.pose_landmarks.landmark])
    world = np.asarray([(p.x, -p.y, p.z, p.visibility) for p in result.pose_world_landmarks.landmark])
    return plane, world


def probe_hands(detector, frame, plane):
    result = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    height, width = frame.shape[:2]
    hands = result.multi_hand_landmarks or []
    eye = np.array([width, height])
    diag = np.linalg.norm(eye)
    wrists = plane[[15, 16], :2]
    distances = {}
    for hand in hands:
        point = hand.landmark[0]
        d = np.linalg.norm(wrists - np.asarray([point.x, point.y])*eye, axis=1) / diag
        if not np.isfinite(d).all():
            continue
        order = np.argsort(d)
        first, second = order
        if d[first] < .065 and d[second] - d[first] > .02:
            distances[first] = min(distances.get(first, 1), float(d[first]))
    return len(hands), [distances.get(i, np.nan) for i in range(2)]


def run(video, images, out, inspect_hands=False):
    output = out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Video could not be opened.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Video FPS is unavailable.")
    plane, world, timestamps = [], [], []
    matched, detected = [], []
    try:
        with ExitStack() as models:
            pose = models.enter_context(mp.solutions.pose.Pose(model_complexity=1, smooth_landmarks=False))
            hands = models.enter_context(mp.solutions.hands.Hands(max_num_hands=2, model_complexity=1)) if inspect_hands else None
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                t = cap.get(cv2.CAP_PROP_POS_MSEC)
                coordinates, estimate = detect(pose, frame)
                plane.append(coordinates)
                world.append(estimate)
                timestamps.append(t / 1000)
                if hands:
                    count, candidate = probe_hands(hands, frame, coordinates)
                    detected.append(count)
                    matched.append(candidate)
    finally:
        cap.release()
    if not plane:
        raise ValueError("No frames decoded.")
    actual = np.asarray(timestamps)
    timestamp_method = "decoder timestamp"
    if not np.isfinite(actual).all() or not (np.diff(actual) > 0).all():
        actual = np.arange(len(plane)) / fps
        timestamp_method = "frame / nominal FPS"
    actual -= actual[0]
    plane, world = np.stack(plane), np.stack(world)
    features = analyze(world, plane, actual, np.ones(len(actual), dtype=int))
    if inspect_hands:
        matched = np.asarray(matched)
        for i, side in enumerate(SIDES):
            features[side]["hand_match_distance_image_diagonal"] = matched[:, i]
    with (output / "pilot_joint_features.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        rows = rows_for_export(features, actual)
        first = next(rows)
        writer = csv.DictWriter(stream, fieldnames=tuple(first))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)
    np.savez_compressed(output / "pilot_pose.npz", frames=np.arange(len(actual)), seconds=actual, plane=plane, world=world)
    meta = dict(fps=fps, frames=len(actual), timestamp_method=timestamp_method,
                usage="standing mirrored development pilot only; no label or test assignment", photos=[],
                measured_frames={side: int(features[side]["arm_valid"].sum()) for side in SIDES})
    if inspect_hands:
        meta["hand_probe"] = {
            "frames_with_any_detected_hand": sum(n > 0 for n in detected),
            "candidate_pose_wrist_matches": {side: int(np.isfinite(matched[:, i]).sum()) for i, side in enumerate(SIDES)},
            "palm_labels": "unverified",
            "method": "image-plane wrist proximity only; excludes close alternate wrist; detector side is mirrored",
        }
    for path in images:
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable image: {path.name}")
        with mp.solutions.pose.Pose(static_image_mode=True, model_complexity=1) as pose:
            p, w = detect(pose, image)
        still = analyze(w[None], p[None], np.zeros(1), np.ones(1, dtype=int))
        row = next(rows_for_export(still, [0]))
        for side in SIDES:
            row[f"{side}_elbow_velocity_deg_s"] = None
        meta["photos"].append(dict(filename=path.name, features=row))
    (output / "pilot_metadata.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--images", nargs="*", type=Path, default=[])
    parser.add_argument("--probe-hands", action="store_true")
    args = parser.parse_args()
    run(args.video, args.images, args.out, args.probe_hands)
