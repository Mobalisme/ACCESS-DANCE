"""Evidence ranking in crop pixels. All accepted targets remain pseudo-labels."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class JointDecision:
    state: str
    xy: tuple | None
    candidate: str
    teacher_gap: float
    costs: tuple


def select_joint(rtm, mp, student, tracked, rgb_edge, shoulder_span, radius=2):
    """Rank candidates with frozen teacher vetoes and a bounded local search.

    tracked is an optional externally verified temporal correspondence, and
    rgb_edge a normalized HxW edge magnitude from the current RGB crop.
    A weak edge alone cannot turn a disagreement into a training target.
    """
    if rgb_edge.ndim != 2 or not np.isfinite(rgb_edge).all():
        raise ValueError("Expected a finite two-dimensional edge map")
    h, w = rgb_edge.shape
    scale = float(shoulder_span)
    def inside(p):
        return (p is not None and np.shape(p) == (2,) and np.isfinite(p).all()
                and 0 <= p[0] <= w-1 and 0 <= p[1] <= h-1)
    if not all(inside(p) for p in (rtm, mp)) or not np.isfinite(scale) or scale < 4:
        return JointDecision("hold_missing_evidence", None, "", float("nan"), ())
    rtm, mp = np.asarray(rtm), np.asarray(mp)
    gap = np.linalg.norm(rtm-mp) / scale
    candidates = [("rtmpose", rtm), ("mediapipe", mp)]
    if inside(student):
        candidates.append(("hpm", np.asarray(student)))
    if inside(tracked):
        candidates.append(("temporal", np.asarray(tracked)))
    if gap > 0.08:
        for name, center in candidates[:2]:
            for dx, dy in ((radius, 0), (-radius, 0), (0, radius), (0, -radius)):
                p = center + (dx, dy)
                if inside(p):
                    candidates.append((name + "_local", p))
    scores = []
    for name, p in candidates:
        teacher_cost = max(np.linalg.norm(p-rtm), np.linalg.norm(p-mp)) / scale
        temporal_cost = min(np.linalg.norm(p-tracked)/scale, 0.25) if inside(tracked) else 0.
        x, y = np.rint(p).astype(int)
        image_cost = 1. - np.clip(rgb_edge[y,x], 0., 1.)
        scores.append((name, float(teacher_cost + .2*temporal_cost + .025*image_cost)))
    best = min(range(len(scores)), key=lambda i: scores[i][1])
    name, p = candidates[best]
    if gap > .23 or scores[best][1] > .18:
        return JointDecision("hold_disagreement", None, name, float(gap), tuple(scores))
    return JointDecision("auto_pseudo", tuple(map(float, p)), name, float(gap), tuple(scores))
