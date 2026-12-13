"""Loaders. Each returns a raw Motion (source units/axes); call post.postprocess next."""
import pickle
from pathlib import Path
import numpy as np
from .motion import Motion
from .skeleton import MEDIAPIPE33_TO_COCO17


def load_mediapipe_npz(path, posture="standing"):
    """standard_capture/capture_pipeline.py output: data rows (frame, joint, x, y, z, visibility),
    world landmarks in metres, y already flipped to up (z is flipped here, see below). Frames without a detection are absent from `data`
    but present in `frame_time_s`, so they become NaN here (filled or flagged later)."""
    z = np.load(path, allow_pickle=False)
    rows = z["data"]
    n = int(z["frames"]) if "frames" in z.files else int(rows[:, 0].max()) + 1
    t = z["frame_time_s"] if "frame_time_s" in z.files else np.arange(n) / float(z["fps"])
    t = np.asarray(t, dtype=np.float64)[:n]
    if len(t) < n:                                   # older files: fall back to nominal fps
        t = np.arange(n) / float(z["fps"])
    xyz33 = np.full((n, 33, 3), np.nan)
    vis33 = np.zeros((n, 33))
    f, j = rows[:, 0].astype(int), rows[:, 1].astype(int)
    xyz33[f, j] = rows[:, 2:5]
    # capture_pipeline stores (x, -y, z) of MediaPipe world (x right, y down, z away from the camera).
    # Flipping only y mirrors the body (left-handed). Flip z too -> (x, -y, -z): a proper rotation,
    # right-handed, y up, z towards the camera. (Distances and angles are unaffected; directions are.)
    xyz33[..., 2] *= -1
    vis33[f, j] = rows[:, 5]
    idx = MEDIAPIPE33_TO_COCO17
    xy = None
    if "image_xy" in z.files:                        # optional: normalised image landmarks (T,33,2)
        xy = np.asarray(z["image_xy"], dtype=np.float64)[:n][:, idx]
    return Motion(xyz=xyz33[:, idx], t=t, conf=vis33[:, idx], xy=xy, posture=posture,
                  source=Path(path).name, origin="mediapipe_world",
                  meta={"loader": "mediapipe_npz", "fps_nominal": float(z["fps"]) if "fps" in z.files else None})


def load_aist_keypoints3d(path, fps=60.0, posture="standing", optimised=True):
    """AIST++ annotations/keypoints3d/<seq>.pkl: COCO-17, (N,17,3), centimetres, 60 fps.
    Music id is in the sequence name (..._mXX#_...)."""
    with open(path, "rb") as f:
        d = pickle.load(f)
    key = "keypoints3d_optim" if optimised and "keypoints3d_optim" in d else "keypoints3d"
    xyz = np.asarray(d[key], dtype=np.float64)
    name = Path(path).stem
    music_id = next((p for p in name.split("_") if p.startswith("m") and len(p) == 4), "")
    return Motion(xyz=xyz, t=np.arange(len(xyz)) / fps, conf=np.ones(xyz.shape[:2]), posture=posture,
                  source=name, origin="aistpp_keypoints3d", music={"aist_music_id": music_id},
                  meta={"loader": "aistpp_keypoints3d", "key": key})


def load_web_clip(path):
    """A dance clip saved by web/index.html ("access-dance-web-clip/0.1"): COCO-17 joints already filtered
    (One-Euro) and in the page's canonical frame (x = left->right hip, y up, z = facing), metres.
    Missing or low-confidence joints are null -> NaN. postprocess() can be applied as to any source."""
    import json
    with open(path, encoding="utf-8") as f:
        c = json.load(f)
    fr = c["frames"]
    xyz = np.array([[q if q is not None else [np.nan] * 3 for q in f["p"]] for f in fr], dtype=np.float64)
    conf = np.array([f.get("c", [1.0] * 17) for f in fr], dtype=np.float64)
    t = np.array([f["t"] for f in fr], dtype=np.float64)
    m = Motion(xyz=xyz, t=t, conf=conf, posture=c.get("posture", "standing"), source=Path(path).name,
               origin="web_mediapipe_canonical", provenance=c.get("provenance", {}),
               meta={"loader": "web_clip", "web_tempo": c.get("tempo"), "web_format": c.get("format")})
    return m
