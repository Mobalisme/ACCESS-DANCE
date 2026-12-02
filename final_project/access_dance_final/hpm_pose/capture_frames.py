"""Collect exact, locked frame indices for a 2D pose comparison."""
import argparse
import json
from pathlib import Path
import sys

import cv2
import numpy as np

DEFAULT_PROJECT = Path(__file__).resolve().parents[2]
SEGMENTS = {"V3_12", "V3_13", "V3_43", "V3_44", "V3_30", "V3_02"}


def run(project, video, provenance, out):
    sys.path.insert(0, str(project / "access_dance_final/rgb_hpm"))
    from frozen_data import digest, frozen

    if out.exists():
        raise FileExistsError(out)
    rows, _, clocks, fps, _ = frozen(project)
    manifest = json.loads(provenance.read_text(encoding="utf-8"))
    video_hash = digest(video)
    if manifest["source_video"] != "clip_001" or manifest["mirror_pilot_used"] or manifest["video_sha256"] != video_hash:
        raise ValueError("Use the archived development video only.")
    sample = sorted((int(f), r["segment_id"], r["study_label"]) for r, seq in zip(rows, clocks)
                    if r["segment_id"] in SEGMENTS for f in seq)
    ids, segments, actions = zip(*sample)
    if len(ids) != 36 or len(set(ids)) != 36:
        raise ValueError("Expected six frames in each of six frozen segments.")
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        next_id = iter(ids)
        requested = next(next_id)
        for f in range(ids[-1]+1):
            if not cap.grab():
                raise ValueError(f"Could not reach frame {f}.")
            if f == requested:
                ok, bgr = cap.retrieve()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != f+1:
                    raise ValueError(f"Unavailable exact frame {f}.")
                frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                requested = next(next_id, None)
    finally:
        cap.release()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, frames=np.stack(frames), ids=ids, segments=segments, actions=actions,
                        fps=fps, video_sha256=video_hash)
    for segment in sorted(SEGMENTS):
        print(segment, [f for f,s,_ in sample if s==segment])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--provenance", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.project, a.video, a.provenance, a.out)
