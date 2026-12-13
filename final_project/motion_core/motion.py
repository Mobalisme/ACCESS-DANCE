"""The common motion record (same fields for standing and seated; seated adds chair info)."""
from dataclasses import dataclass, field, asdict
import json
import numpy as np
from .skeleton import JOINTS

FORMAT = "access-dance-motion/0.1"


@dataclass
class Motion:
    xyz: np.ndarray                      # (T, 17, 3) metres; after postprocess: y up, pelvis-centred world
    t: np.ndarray                        # (T,) seconds
    conf: np.ndarray                     # (T, 17) 0..1 (MediaPipe visibility; 1.0 for mocap)
    posture: str = "standing"            # "standing" | "seated"
    source: str = ""                     # file or video id
    origin: str = ""                     # "mediapipe_world" | "aistpp_keypoints3d" | ...
    xy: np.ndarray | None = None         # (T, 17, 2) normalised image coords when available
    valid: np.ndarray | None = None      # (T, 17) bool: measured or short-gap filled
    tracked: list = field(default_factory=lambda: list(range(17)))   # joints used for analysis
    music: dict = field(default_factory=dict)   # {"title", "bpm", "beat_times": [...], "offset_s"}
    chair: dict = field(default_factory=dict)   # seated only: {"type": "chair|wheelchair|stool", "armrests": bool, ...}
    labels: list = field(default_factory=list)  # [{"start": s, "end": s, "label": str}]
    meta: dict = field(default_factory=dict)    # processing log
    # where it came from and what it may be used for (checked before training or shipping):
    # {"source_type": own_recording|public_dataset|screen_capture|video_link|user_upload,
    #  "rights": free text (licence / owner), "consent": True|False|None (people in it agreed),
    #  "allowed_use": research|training|product}
    provenance: dict = field(default_factory=dict)

    @property
    def fps(self):
        d = np.diff(self.t)
        return float(1.0 / np.median(d)) if len(d) else 0.0

    def __post_init__(self):
        if self.valid is None:
            self.valid = np.isfinite(self.xyz).all(-1)


def _jsonable(d):
    return json.loads(json.dumps(d, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def save_motion(m: Motion, path):
    """path without extension -> <path>.adm.npz (arrays) + <path>.adm.json (everything else)."""
    path = str(path)
    arrays = dict(xyz=m.xyz.astype(np.float32), t=m.t.astype(np.float64), conf=m.conf.astype(np.float32),
                  valid=m.valid.astype(bool))
    if m.xy is not None:
        arrays["xy"] = m.xy.astype(np.float32)
    np.savez_compressed(path + ".adm.npz", **arrays)
    head = dict(format=FORMAT, joints=JOINTS, posture=m.posture, source=m.source, origin=m.origin,
                fps=round(m.fps, 3), frames=int(len(m.t)), tracked=m.tracked, music=m.music,
                chair=m.chair, labels=m.labels, provenance=m.provenance, meta=m.meta)
    with open(path + ".adm.json", "w", encoding="utf-8") as f:
        json.dump(_jsonable(head), f, ensure_ascii=False, indent=1)


def load_motion(path):
    path = str(path).removesuffix(".adm.npz").removesuffix(".adm.json")
    z = np.load(path + ".adm.npz")
    with open(path + ".adm.json", encoding="utf-8") as f:
        h = json.load(f)
    return Motion(xyz=z["xyz"].astype(np.float64), t=z["t"], conf=z["conf"].astype(np.float64),
                  valid=z["valid"], xy=z["xy"] if "xy" in z.files else None,
                  posture=h["posture"], source=h["source"], origin=h["origin"], tracked=h["tracked"],
                  music=h["music"], chair=h["chair"], labels=h["labels"], meta=h["meta"],
                  provenance=h.get("provenance", {}))
