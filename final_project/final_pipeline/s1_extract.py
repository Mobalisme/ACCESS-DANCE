"""Final pipeline, step 1: self-filmed clips -> MediaPipe Pose 3D keypoints + labels.

Input  (stays on this PC, never committed):  data/own_recordings/<date>_<session>/*.mp4 + *.json + clips.csv
        (recorded with research_foundation/data_rebuild/own_capture.py)
Output (committed, no video):                data/own_keypoints/<date>_<session>/<clip>_t<take>.npz
                                             data/own_keypoints/<date>_<session>/labels.csv

The keypoint file has the same layout as scripts/p1_create_raw_keypoints.py and
standard_capture/capture_pipeline.py (rows = frame, landmark, x, -y, z, visibility; 33 world landmarks),
plus the real arrival time of every frame (from the capture record) so later steps can cut windows in seconds.
labels.csv has one row per prompted step of every clip (what the screen asked for, and when).

Run from final_project/:
    python final_pipeline/s1_extract.py                      (all sessions; clips already done are skipped)
    python final_pipeline/s1_extract.py --sessions 20261220_A 20261220_B
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REC = ROOT / "data" / "own_recordings"
OUT = ROOT / "data" / "own_keypoints"
KINDS = ("class", "test")            # check / probe / live clips are not part of the action dataset


def read_clips(folder):
    with (folder / "clips.csv").open(newline="", encoding="utf-8-sig") as f:
        return [r for r in csv.DictReader(f)
                if r.get("use") == "1" and r.get("status") == "complete" and r.get("kind") in KINDS]


def extract(video, record):
    import cv2
    import mediapipe as mp
    # a new tracker per clip, so smoothing never carries over from the previous clip (same settings as capture_pipeline.py)
    pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=2, smooth_landmarks=True,
                                  enable_segmentation=False, min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5)
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    rows, pts, image_xy, i = [], [], [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        pts.append(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0)
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for j, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append((i, j, lm.x, -lm.y, lm.z, lm.visibility))      # same sign convention as p1
        image_xy.append([(lm.x, lm.y) for lm in res.pose_landmarks.landmark] if res.pose_landmarks
                        else [(np.nan, np.nan)] * 33)
        i += 1
    cap.release()
    pose.close()
    t = record.get("t") or []
    if len(t) == i:                    # real time of each frame, on the same clock as the prompted steps
        times, clock = np.asarray(t, dtype=np.float64), "capture record (frame arrival time)"
    else:                              # should not happen; fall back to the video's own time stamps
        times, clock = np.asarray(pts, dtype=np.float64), f"video time stamps (record has {len(t)} times, video {i} frames)"
        print(f"  note: {video.name}: {clock}")
    detected = len({r[0] for r in rows})
    return dict(data=np.asarray(rows, dtype=np.float64), frame_time_s=times, video_time_s=np.asarray(pts),
                fps=fps, frames=i, source=video.name, time_source=clock,
                image_xy=np.asarray(image_xy, dtype=np.float32).reshape(i, 33, 2)), detected


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="*", help="folder names under data/own_recordings (default: all with a clips.csv)")
    a = ap.parse_args()
    folders = [REC / s for s in a.sessions] if a.sessions else sorted(p.parent for p in REC.glob("*/clips.csv"))
    if not folders:
        raise SystemExit(f"no session folder with clips.csv under {REC}")
    for folder in folders:
        clips = read_clips(folder)
        if not clips:
            print(f"{folder.name}: no finished class/test clip, skipped")
            continue
        out = OUT / folder.name
        out.mkdir(parents=True, exist_ok=True)
        label_rows = []
        for c in clips:
            video = folder / c["file"]
            record = json.loads(video.with_suffix(".json").read_text(encoding="utf-8"))
            stem = video.stem
            for k, s in enumerate(record.get("steps", [])):
                label_rows.append(dict(session=folder.name, clip=stem, kind=c["kind"], posture=c.get("posture", ""),
                                       clip_label=c.get("label", ""), variant=c.get("variant", ""), step=k,
                                       step_label=s["label"], start_s=s["start"], end_s=s["end"],
                                       tags=" ".join(s.get("tags", [])), labels_status="scripted (prompt times)"))
            target = out / f"{stem}.npz"
            if target.exists():
                print(f"{folder.name}/{stem}: cached")
                continue
            if not video.is_file():
                print(f"{folder.name}/{stem}: MISSING video {video}")
                continue
            z, detected = extract(video, record)
            np.savez(target, **z)
            print(f"{folder.name}/{stem}: {z['frames']} frames, pose detected in {detected} "
                  f"({detected / max(z['frames'], 1):.0%})", flush=True)
        with (out / "labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(label_rows[0].keys()))
            w.writeheader()
            w.writerows(label_rows)
        print(f"{folder.name}: {len(clips)} clips -> {out}")


if __name__ == "__main__":
    main()
