"""Extract image-plane and world pose for selected choreography blocks."""
import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


def run(video_file, output):
    with (output / "annotations.tsv").open(encoding="utf-8-sig", newline="") as stream:
        annotations = list(csv.DictReader(stream, delimiter="\t"))
    ranges = {}
    for row in annotations:
        if row["use"] != "evaluate":
            continue
        start, stop = int(row["start"]), int(row["stop"])
        ranges.setdefault(row["group"], []).append((start, stop))
    cap = cv2.VideoCapture(str(video_file))
    frame_width = round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    x0, x1 = round(0.06 * frame_width), round(0.94 * frame_width)
    y0, y1 = round(0.04 * frame_height), round(0.95 * frame_height)
    result_frames, plane, world = [], [], []
    retained = set()
    for spans in ranges.values():
        wanted = {i for start, stop in spans for i in range(start, stop)}
        retained.update(wanted)
        start, stop = max(0, min(wanted) - 10), max(wanted) + 1
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        with mp.solutions.pose.Pose(model_complexity=2, smooth_landmarks=True,
                                    min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
            for idx in range(start, stop):
                ok, frame = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != idx + 1:
                    raise ValueError(f"Video frame {idx} unavailable")
                roi = frame[y0:y1, x0:x1]
                result = pose.process(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
                if idx not in wanted or not result.pose_landmarks or not result.pose_world_landmarks:
                    continue
                p = np.array([[pt.x, pt.y, pt.visibility] for pt in result.pose_landmarks.landmark])
                p[:, :2] = p[:, :2] * [x1 - x0, y1 - y0] + [x0, y0]
                mid_hip = p[[23, 24], :2].mean(axis=0)
                mid_shoulder = p[[11, 12], :2].mean(axis=0)
                # Spatial sanity check for the center foreground performer.
                if not (0.32 < mid_hip[0] / frame_width < 0.68
                        and 0.55 < mid_hip[1] / frame_height < 0.93
                        and 0.22 < mid_shoulder[1] / frame_height < 0.68):
                    continue
                w = np.array([[pt.x, -pt.y, pt.z, pt.visibility]
                              for pt in result.pose_world_landmarks.landmark])
                coordinates = np.column_stack((p[:, 0], -p[:, 1], np.zeros(33), p[:, 2]))
                result_frames.append(idx)
                plane.append(coordinates)
                world.append(w)
    cap.release()
    np.savez_compressed(output / "reextracted_pose.npz", frames=result_frames,
                        plane=np.stack(plane), world=np.stack(world))
    print(f"Collected {len(result_frames)} / {len(retained)} selected frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.video, args.output)
