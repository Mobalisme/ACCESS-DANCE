"""Decode the frozen frames and measure adjacent-frame motion."""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

DEFAULT_PROJECT = Path(__file__).resolve().parents[2]


def decode_inputs(video, rgb, boxes, clocks, starts):
    requests = {int(f) for f in clocks.ravel()}
    requests.update(int(f-1) for sequence, start in zip(clocks, starts) for f in sequence if f > start)
    previous = rgb.copy()
    crop_size = rgb.shape[2]
    cap = cv2.VideoCapture(str(video))
    decoded = {}
    try:
        for i in range(max(requests)+1):
            if not cap.grab():
                raise ValueError(f"Cannot advance to video frame {i}.")
            if i in requests:
                ok, frame = cap.retrieve()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != i+1:
                    raise ValueError(f"Cannot decode exact video frame {i}.")
                decoded[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    full_samples = np.empty((*clocks.shape, 360, 416, 3), dtype=np.uint8)
    for row, (sequence, start) in enumerate(zip(clocks, starts)):
        for step, frame in enumerate(sequence):
            x0, y0, x1, y1 = boxes[row, step]

            def crop(n):
                return cv2.resize(decoded[n][y0:y1, x0:x1], (crop_size, crop_size), interpolation=cv2.INTER_AREA)

            np.testing.assert_array_equal(crop(frame), rgb[row, step])
            full_samples[row, step] = cv2.resize(decoded[frame], (416, 360), interpolation=cv2.INTER_AREA)
            if frame > start:
                previous[row, step] = crop(frame-1)
    return full_samples, previous


def flow_plane(current, previous, fps):
    if np.array_equal(current, previous):
        return np.zeros(current.shape[:2], np.float32)
    gray_previous = cv2.cvtColor(previous, cv2.COLOR_RGB2GRAY)
    gray_now = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(gray_previous, gray_now, None, .5, 3, 15, 3, 5, 1.2, 0)
    speed = np.linalg.norm(flow, axis=-1) * fps / current.shape[1]
    return np.clip(speed / .8, 0, 1)


def run(project, video, rgb_file, manifest, out):
    sys.path.insert(0, str(project/"access_dance_final/rgb_hpm"))
    from frozen_data import digest, frozen, save_csv, save_json

    rows, _, clocks, fps, _ = frozen(project)
    source = json.loads(manifest.read_text(encoding="utf-8"))
    if (source["source_video"] != "clip_001" or source["mirror_pilot_used"] or digest(video) != source["video_sha256"]):
        raise ValueError("Expected the verified development video only.")
    ids = [r["segment_id"] for r in rows]
    with np.load(rgb_file, allow_pickle=False) as data:
        np.testing.assert_array_equal(data["segment_ids"], ids)
        np.testing.assert_array_equal(data["clocks"], clocks)
        rgb, boxes = (data[k] for k in ("rgb", "boxes"))
    starts = [int(row["start_frame"]) for row in rows]
    full_samples, adjacent = decode_inputs(video, rgb, boxes, clocks, starts)
    motion, qc = np.zeros(rgb.shape[:-1], np.float32), []
    cv2.setNumThreads(2)
    for row, step in np.ndindex(clocks.shape):
        motion[row, step] = flow_plane(rgb[row, step], adjacent[row, step], fps)
        frame = int(clocks[row, step])
        qc.append(dict(segment_id=ids[row], frame=frame, predecessor=frame-1 if frame>starts[row] else "",
                       flow_energy=float(motion[row, step].mean()), saturated_fraction=float((motion[row, step]==1).mean())))
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out/"full_frames.npz", rgb=full_samples, clocks=clocks, segment_ids=ids)
    np.savez_compressed(out/"adjacent_motion.npz", motion=motion, clocks=clocks, segment_ids=ids)
    save_csv(out/"motion_qa.csv", qc)
    save_json(out/"motion_manifest.json", dict(
        source_video="clip_001", video_sha256=source["video_sha256"], rgb_cache_sha256=digest(rgb_file),
        mirror_pilot_used=False, segment_count=len(ids), sample_count=int(clocks.size),
        motion="Adjacent raw-frame Farneback flow magnitude, same current ROI for both frames, fixed .8 crop widths/s cap",
        motion_boundary="Zero when the previous frame is outside the annotated segment",
        fps=fps, opencv_version=cv2.__version__))
    print(f"Prepared {clocks.size} exact RGB positions and {sum(bool(r['predecessor']) for r in qc)} adjacent pairs.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.project, args.video, args.rgb, args.manifest, args.out)
