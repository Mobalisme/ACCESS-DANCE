"""Compact JSON for the 3D viewer (viewer/index.html)."""
import json
import numpy as np
from .skeleton import JOINTS, BONES
from .features import features, summary


def to_viewer_json(m, path=None, title=None, decimals=3, every=1):
    f = features(m)
    xyz = np.round(np.where(np.isfinite(m.xyz), m.xyz, np.nan)[::every], decimals)
    frames = [[None if not np.isfinite(p).all() else p.tolist() for p in fr] for fr in xyz]
    pick = ["l_elbow", "r_elbow", "l_arm_elev", "r_arm_elev", "trunk_tilt", "trunk_twist", "l_knee", "r_knee"]
    series = {k: [None if not np.isfinite(v) else round(float(v), 1) for v in f["angles"][k][::every]] for k in pick}
    series["upper_speed"] = [None if not np.isfinite(v) else round(float(v), 3) for v in f["upper_speed"][::every]]
    doc = {"format": "access-dance-viewer/0.1", "title": title or m.source, "posture": m.posture,
           "fps": m.fps / every, "joints": JOINTS, "bones": BONES, "tracked": m.tracked,
           "frames": frames, "series": series, "labels": m.labels, "music": m.music,
           "summary": summary(m, f)}
    s = json.dumps(doc, separators=(",", ":"), allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(s)
    return doc
