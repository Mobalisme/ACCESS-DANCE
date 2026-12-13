"""Standing Group: several dancers in one video.

STATUS 2026-12-11: PRESERVED, OUT OF SCOPE. Group dance was removed from the ACCESS DANCE scope (only Standing Solo
and Seated Solo). This module stays as written and tested so nothing is lost; it is not developed further.

    MultiTracker.update(t, detections)  -> stable session IDs (P01, P02, ...) across crossings and short exits
    GroupSession                        -> per-person Motion (the normal .adm format) + group-level data
    save_group / load_group             -> <name>.group.json + <name>_P01.adm.npz/json ...  (each person file is a
                                           normal single-person .adm, so every existing tool still reads it)
    analyse_group(session)              -> pairwise synchrony (same / mirrored, with time lag), onset timing,
                                           formation and trajectories, distances

Rules kept on purpose:
  * The order of poses returned by the detector is never trusted; identity comes only from tracking.
  * IDs are session-local labels (P01...). No face, name or appearance identity is used or stored.
  * Positions between people are in IMAGE space (normalised 0..1, distances in body heights). MediaPipe's
    3D world coordinates are centred on each person's own hips, so they cannot give stage distances;
    metric stage positions would need camera calibration.
  * Nobody is assumed to dance the same choreography: synchrony is measured, with lag and mirroring,
    and an intentional canon (consistent lag) is reported as such rather than as "out of sync".
"""
import json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
from .motion import Motion, save_motion, load_motion
from .skeleton import J, LOWER
from .features import angles as _angles

FORMAT = "access-dance-group/0.1"


# ----------------------------------------------------------------------------------------------- detections
def bbox_from_xy(xy, conf, min_conf=0.3, pad=0.08):
    ok = np.isfinite(xy).all(-1) & (conf >= min_conf)
    if ok.sum() < 3:
        return None
    lo, hi = xy[ok].min(0), xy[ok].max(0)
    m = (hi - lo) * pad
    return np.array([lo[0] - m[0], lo[1] - m[1], hi[0] + m[0], hi[1] + m[1]])


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


@dataclass
class Detection:
    xy: np.ndarray                 # (17,2) normalised image coords
    conf: np.ndarray               # (17,)
    xyz: np.ndarray | None = None  # (17,3) person-centred world coords (right-handed, y up), optional
    bbox: np.ndarray | None = None

    def __post_init__(self):
        if self.bbox is None:
            self.bbox = bbox_from_xy(self.xy, self.conf)


# ----------------------------------------------------------------------------------------------- tracking
@dataclass
class Track:
    id: str
    xy: np.ndarray
    conf: np.ndarray
    bbox: np.ndarray
    t: float
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))   # bbox-centre velocity, image units / s
    hits: int = 1
    state: str = "active"            # active | lost
    lost_since: float | None = None

    def centre(self):
        return np.array([(self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2])

    def height(self):
        return max(self.bbox[3] - self.bbox[1], 1e-3)

    def predict(self, t):
        """Constant-velocity guess of the box and keypoints at time t (velocity damped after 0.5 s)."""
        dt = t - self.t
        k = dt if dt < 0.5 else 0.5 + 0.5 * (dt - 0.5) / (1 + dt)
        shift = self.vel * k
        return self.bbox + np.r_[shift, shift], self.xy + shift


class MultiTracker:
    """Assignment = Hungarian on a cost that mixes box overlap and keypoint distance (in body heights),
    both against a constant-velocity prediction, so people who cross keep their IDs while their motion
    is smooth. A track that misses frames is 'lost' for up to max_lost_s and can be picked up again
    near where it was heading; after that the ID is retired (never reused)."""

    def __init__(self, max_lost_s=2.0, gate=1.0, lost_gate=1.6, min_conf=0.3):
        self.tracks: list[Track] = []
        self.next_id = 1
        self.max_lost_s, self.gate, self.lost_gate, self.min_conf = max_lost_s, gate, lost_gate, min_conf
        self.id_events = []            # (t, "new"/"lost"/"found"/"ended", id)

    def _cost(self, tr, det, t):
        pb, pxy = tr.predict(t)
        h = tr.height()
        ok = (det.conf >= self.min_conf) & (tr.conf >= self.min_conf) & np.isfinite(det.xy).all(-1) & np.isfinite(pxy).all(-1)
        kp = np.linalg.norm(det.xy[ok] - pxy[ok], axis=-1).mean() / h if ok.sum() >= 3 else 1.0
        size = abs(np.log((det.bbox[3] - det.bbox[1] + 1e-3) / h))      # sudden size change = different person
        return 0.35 * (1 - iou(pb, det.bbox)) + 0.5 * min(kp, 2.0) + 0.15 * min(size, 2.0)

    def update(self, t, dets):
        dets = [d for d in dets if d.bbox is not None]
        live = [tr for tr in self.tracks if tr.state in ("active", "lost")]
        out = {}
        if live and dets:
            C = np.array([[self._cost(tr, d, t) for d in dets] for tr in live])
            rows, cols = linear_sum_assignment(C)
            used_t, used_d = set(), set()
            for r, c in sorted(zip(rows, cols), key=lambda rc: C[rc]):
                tr = live[r]
                if C[r, c] > (self.gate if tr.state == "active" else self.lost_gate):
                    continue
                d = dets[c]
                dt = max(t - tr.t, 1e-3)
                newc = np.array([(d.bbox[0] + d.bbox[2]) / 2, (d.bbox[1] + d.bbox[3]) / 2])
                v = (newc - tr.centre()) / dt
                tr.vel = 0.6 * tr.vel + 0.4 * v if tr.state == "active" else v * 0.5
                if tr.state == "lost":
                    self.id_events.append((t, "found", tr.id))
                tr.xy, tr.conf, tr.bbox, tr.t, tr.hits, tr.state, tr.lost_since = d.xy, d.conf, d.bbox, t, tr.hits + 1, "active", None
                out[tr.id] = d
                used_t.add(r); used_d.add(c)
            for i, tr in enumerate(live):
                if i not in used_t and tr.state == "active":
                    tr.state, tr.lost_since = "lost", t
                    self.id_events.append((t, "lost", tr.id))
            new = [d for j, d in enumerate(dets) if j not in used_d]
        else:
            for tr in live:
                if tr.state == "active":
                    tr.state, tr.lost_since = "lost", t
                    self.id_events.append((t, "lost", tr.id))
            new = dets
        for d in new:
            tid = f"P{self.next_id:02d}"; self.next_id += 1
            self.tracks.append(Track(id=tid, xy=d.xy, conf=d.conf, bbox=d.bbox, t=t))
            self.id_events.append((t, "new", tid))
            out[tid] = d
        for tr in self.tracks:
            if tr.state == "lost" and t - tr.lost_since > self.max_lost_s:
                tr.state = "ended"
                self.id_events.append((t, "ended", tr.id))
        return out                                   # {track_id: Detection} for this frame


# ----------------------------------------------------------------------------------------------- session
class GroupSession:
    """Collects tracked detections frame by frame; to_motions() gives one Motion per person."""

    def __init__(self, posture="standing", source="", provenance=None):
        self.tracker = MultiTracker()
        self.t = []
        self.rows = {}               # id -> list of (frame_index, Detection)
        self.posture, self.source, self.provenance = posture, source, provenance or {}

    def push(self, t, dets):
        f = len(self.t); self.t.append(float(t))
        assigned = self.tracker.update(t, dets)
        for tid, d in assigned.items():
            self.rows.setdefault(tid, []).append((f, d))
        return assigned

    def persons(self, min_frames=10):
        return [tid for tid, r in self.rows.items() if len(r) >= min_frames]

    def to_motions(self, min_frames=10):
        T = len(self.t); t = np.array(self.t)
        out = {}
        for tid in self.persons(min_frames):
            xyz = np.full((T, 17, 3), np.nan); xy = np.full((T, 17, 2), np.nan); conf = np.zeros((T, 17))
            for f, d in self.rows[tid]:
                xy[f] = d.xy; conf[f] = d.conf
                if d.xyz is not None:
                    xyz[f] = d.xyz
            first, last = self.rows[tid][0][0], self.rows[tid][-1][0] + 1
            out[tid] = Motion(xyz=xyz[first:last], t=t[first:last], conf=conf[first:last], xy=xy[first:last],
                              posture=self.posture, source=f"{self.source}#{tid}", origin="mediapipe_world_multi",
                              provenance=self.provenance, meta={"group_track": tid})
        return out

    def group_frames(self):
        """Per frame and person: bbox, image anchor (mid-hip, else bbox bottom centre), state."""
        T = len(self.t)
        ids = self.persons()
        bbox = {tid: np.full((T, 4), np.nan) for tid in ids}
        for tid in ids:
            for f, d in self.rows[tid]:
                bbox[tid][f] = d.bbox
        anchor = {}
        for tid in ids:
            a = np.full((T, 2), np.nan)
            for f, d in self.rows[tid]:
                hips = d.xy[[J["l_hip"], J["r_hip"]]]
                okh = (d.conf[[J["l_hip"], J["r_hip"]]] >= 0.5).all() and np.isfinite(hips).all()
                a[f] = hips.mean(0) if okh else [(d.bbox[0] + d.bbox[2]) / 2, d.bbox[3]]
            anchor[tid] = a
        return ids, bbox, anchor


def save_group(sess: GroupSession, path, motions=None):
    """<path>.group.json + one normal .adm per person (<path>_P01.adm.*)."""
    from .post import postprocess
    path = str(path)
    motions = motions or sess.to_motions()
    files = {}
    for tid, m in motions.items():
        try:
            pm = postprocess(m)
        except ValueError:
            pm = m                                    # nobody's shoulders seen: keep raw
        save_motion(pm, f"{path}_{tid}"); files[tid] = Path(f"{path}_{tid}").name
    ids, bbox, anchor = sess.group_frames()
    doc = {"format": FORMAT, "posture": sess.posture, "source": sess.source, "provenance": sess.provenance,
           "t": [round(v, 4) for v in sess.t], "persons": ids, "person_files": files,
           "coordinate_frames": {"person": "each .adm: own body frame (x = dancer's left, y up, z facing), metres",
                                 "group": "image space, normalised 0..1 (x right, y down); not metric stage space"},
           "bbox": {k: np.round(v, 4).tolist() for k, v in bbox.items()},
           "anchor": {k: np.round(v, 4).tolist() for k, v in anchor.items()},
           "id_events": [(round(a, 3), b, c) for a, b, c in sess.tracker.id_events],
           "identity_note": "track IDs are session-local labels; no face or name identity is used"}
    with open(path + ".group.json", "w", encoding="utf-8") as f:
        json.dump(json.loads(json.dumps(doc, allow_nan=True).replace("NaN", "null")), f, ensure_ascii=False)
    return path + ".group.json"


def load_group(path):
    path = str(path).removesuffix(".group.json")
    with open(path + ".group.json", encoding="utf-8") as f:
        doc = json.load(f)
    base = Path(path).parent
    motions = {tid: load_motion(base / fn) for tid, fn in doc["person_files"].items()}
    return doc, motions


# ----------------------------------------------------------------------------------------------- analysis
ANG = ["l_elbow", "r_elbow", "l_arm_elev", "r_arm_elev", "trunk_tilt"]
# wrist path relative to its shoulder, body frame, in shoulder widths x 30 (so 8 "units" ~ a quarter shoulder width);
# the path shape separates gestures that share the same elbow/arm angles (a circle vs an X)
WR = [f"{s}_w{a}" for s in "lr" for a in "xyz"]
KEYS = ANG + WR
REL_KEYS = ["hands_dist", "arm_elev_diff", "elbow_diff"]      # extra channels used only by HPM-Phase (H2)
MIRROR = {"l_elbow": "r_elbow", "r_elbow": "l_elbow", "l_arm_elev": "r_arm_elev", "r_arm_elev": "l_arm_elev",
          "trunk_tilt": "trunk_tilt", "l_wx": "r_wx", "r_wx": "l_wx", "l_wy": "r_wy", "r_wy": "l_wy", "l_wz": "r_wz", "r_wz": "l_wz"}
FLIP = {"l_wx", "r_wx"}            # mirroring also flips the sideways axis


def _angle_table(m, t_grid):
    """Angles of one person resampled on the common time grid (NaN where the person is not there)."""
    a = dict(_angles(m.xyz, m.posture))
    sw = float(np.nanmedian(np.linalg.norm(m.xyz[:, J["l_shoulder"]] - m.xyz[:, J["r_shoulder"]], axis=-1)))
    for sd in "lr":
        rel = (m.xyz[:, J[sd + "_wrist"]] - m.xyz[:, J[sd + "_shoulder"]]) / max(sw, 1e-3) * 30
        for i, ax in enumerate("xyz"):
            a[f"{sd}_w{ax}"] = rel[:, i]
    # HPM-Phase relation channels (H2): how the two arms relate, not where each one is
    a["hands_dist"] = np.linalg.norm(m.xyz[:, J["l_wrist"]] - m.xyz[:, J["r_wrist"]], axis=-1) / max(sw, 1e-3) * 30
    a["arm_elev_diff"] = a["l_arm_elev"] - a["r_arm_elev"]
    a["elbow_diff"] = a["l_elbow"] - a["r_elbow"]
    # per-channel confidence (H3): the lowest confidence of the joints a channel is computed from
    c = m.conf if m.conf is not None else np.ones(m.xyz.shape[:2])
    cj = lambda *names: np.min(np.stack([c[:, J[n]] for n in names]), 0)
    conf = {"l_elbow": cj("l_shoulder", "l_elbow", "l_wrist"), "r_elbow": cj("r_shoulder", "r_elbow", "r_wrist"),
            "l_arm_elev": cj("l_shoulder", "l_elbow"), "r_arm_elev": cj("r_shoulder", "r_elbow"),
            "trunk_tilt": cj("l_shoulder", "r_shoulder", "l_hip", "r_hip"),
            "hands_dist": cj("l_wrist", "r_wrist"), "arm_elev_diff": cj("l_elbow", "r_elbow"),
            "elbow_diff": cj("l_elbow", "r_elbow", "l_wrist", "r_wrist")}
    for sd in "lr":
        for ax in "xyz":
            conf[f"{sd}_w{ax}"] = cj(sd + "_wrist", sd + "_shoulder")
    out = {}
    for k in conf:
        out["_conf_" + k] = np.interp(t_grid, m.t, conf[k], left=np.nan, right=np.nan)
    for k in KEYS + REL_KEYS:
        v = a[k]; ok = np.isfinite(v)
        if ok.sum() < 2:
            out[k] = np.full(len(t_grid), np.nan); continue
        r = np.interp(t_grid, m.t[ok], v[ok], left=np.nan, right=np.nan)
        # do not invent values across gaps longer than 0.3 s
        gap = np.ones(len(t_grid), bool)
        idx = np.searchsorted(m.t[ok], t_grid)
        lo = np.clip(idx - 1, 0, ok.sum() - 1); hi = np.clip(idx, 0, ok.sum() - 1)
        gap = (m.t[ok][hi] - m.t[ok][lo]) > 0.3
        r[gap] = np.nan
        out[k] = r
    return out


def _corr(x, y):
    x = x - x.mean(); y = y - y.mean()
    d = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / d) if d > 0 else np.nan


def pair_sync(A, B, fps, max_lag_s=1.0, mirror=False, min_overlap_s=2.0, min_move_deg=8.0):
    """Do two dancers make the same MOVEMENT, and with what delay?
    For each lag of B relative to A (B later = positive): Pearson correlation of each angle's trajectory
    (static posture removed), averaged over the angles that actually move (std >= min_move_deg in A or B).
    Also reported: posture difference (mean |angle difference|, degrees) at the chosen lag.
    Repeated moves match at several lags; among lags within 0.02 of the best, the smallest |lag| is taken."""
    L = int(max_lag_s * fps)
    def other(k):
        if not mirror:
            return B[k]
        v = B[MIRROR[k]]
        return -v if k in FLIP else v
    keys = [k for k in KEYS if (np.nanstd(A[k]) >= min_move_deg) or (np.nanstd(other(k)) >= min_move_deg)]
    if not keys:
        return None
    rows = []
    for lag in range(-L, L + 1):
        cs, ds = [], []
        for k in keys:
            a = A[k]; b = other(k)
            x, y = (a[:len(a) - lag], b[lag:]) if lag >= 0 else (a[-lag:], b[:len(b) + lag])
            ok = np.isfinite(x) & np.isfinite(y)
            if ok.sum() >= min_overlap_s * fps:
                c = _corr(x[ok], y[ok])
                if np.isfinite(c):
                    cs.append(c); ds.append(np.abs(x[ok] - y[ok]).mean())
        if cs:
            rows.append((lag, float(np.mean(cs)), float(np.mean(ds))))
    if not rows:
        return None
    cbest = max(r[1] for r in rows)
    lag, c, dpos = min([r for r in rows if r[1] >= cbest - 0.02], key=lambda r: (abs(r[0]), -r[1]))
    c0 = next((r[1] for r in rows if r[0] == 0), None)
    return {"lag_s": round(lag / fps, 3), "corr": round(c, 3), "corr_at_zero_lag": None if c0 is None else round(c0, 3),
            "posture_diff_deg": round(dpos, 1), "moving_angles": keys}


def formation(ids, anchor, bbox, t, window_s=1.0, move_thresh=0.4):
    """Image-space layout over time. Positions are relative to the group centre and divided by the mean
    person height, so 1.0 = one body height. A 'change' is a window in which at least one dancer's place
    in the layout moves by more than move_thresh body heights."""
    P = np.stack([anchor[i] for i in ids], 1)                          # (T, N, 2)
    H = np.nanmean(np.stack([bbox[i][:, 3] - bbox[i][:, 1] for i in ids], 1), 1)  # (T,)
    cen = np.nanmean(P, 1, keepdims=True)
    rel = (P - cen) / H[:, None, None]
    fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    w = max(1, int(window_s * fps))
    changes = []
    for i in range(w, len(t), w):
        dd = np.linalg.norm(rel[i] - rel[i - w], axis=-1)
        d = np.nanmax(dd) if np.isfinite(dd).any() else np.nan
        if np.isfinite(d) and d > move_thresh:
            changes.append(round(float(t[i]), 2))
    shape = []
    for i in range(0, len(t), w):
        q = rel[i][np.isfinite(rel[i]).all(-1)]
        if len(q) < 2:
            shape.append(None); continue
        ev = np.sort(np.linalg.eigvalsh(np.cov(q.T) + 1e-9 * np.eye(2)))[::-1]
        if ev[1] / ev[0] < 0.08:
            vx = np.ptp(q[:, 0]); vy = np.ptp(q[:, 1])
            shape.append("가로 일렬" if vx >= vy else "세로 일렬(앞뒤)")
        else:
            shape.append("면 대형")
    # merge consecutive changes into segments
    segs = []
    for c in changes:
        if segs and c - segs[-1][1] <= window_s * 1.01:
            segs[-1][1] = c
        else:
            segs.append([c, c])
    return {"relative_positions_body_heights": rel, "change_segments_s": segs,
            "shape_per_window": shape, "window_s": window_s}


def analyse_group(motions, doc_or_session):
    """motions: {id: Motion (raw or post-processed)}. Second argument: the GroupSession or a loaded group doc."""
    from .post import postprocess
    from .features import features, kinematic_beats
    if isinstance(doc_or_session, GroupSession):
        ids, bbox, anchor = doc_or_session.group_frames(); t = np.array(doc_or_session.t)
    else:
        doc = doc_or_session; t = np.array(doc["t"]); ids = doc["persons"]
        bbox = {k: np.array(v, dtype=float) for k, v in doc["bbox"].items()}
        anchor = {k: np.array(v, dtype=float) for k, v in doc["anchor"].items()}
    fps = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    grid = np.arange(t[0], t[-1], 1 / fps)
    pm = {}
    for i in ids:
        m = motions[i]
        try:
            pm[i] = postprocess(m) if m.meta.get("post") is None else m
        except ValueError:
            pass
    tables = {i: _angle_table(pm[i], grid) for i in pm}
    pairs = []
    ids_ok = list(pm)
    from .phase import align_pair
    for a in range(len(ids_ok)):
        for b in range(a + 1, len(ids_ok)):
            A, B = tables[ids_ok[a]], tables[ids_ok[b]]
            same, mir = pair_sync(A, B, fps), pair_sync(A, B, fps, mirror=True)
            if same is None and mir is None:
                continue
            kind, best = ("same", same) if (mir is None or (same and same["corr"] >= mir["corr"])) else ("mirror", mir)
            al = align_pair(A, B, fps, mirror=(kind == "mirror"), band_s=1.0)
            shape = None if al is None else al["aligned_similarity"]
            # separate readings - never folded into one score
            metrics = {
                "shape_similarity_time_aligned": shape,                      # HPM-Phase DTW: speed differences removed
                "similarity_as_performed": best["corr_at_zero_lag"],          # same moment, no shift
                "similarity_best_constant_shift": best["corr"], "best_constant_shift_s": best["lag_s"],
                "timing_offset_median_s": None if al is None else al["timing_offset_median_s"],   # original timing kept
                "timing_offset_p10_p90_s": None if al is None else al["timing_offset_p10_p90_s"],
                "tempo_ratio_b_over_a": None if al is None else al["tempo_ratio_b_over_a"],
                "posture_diff_deg": best["posture_diff_deg"]}
            if shape is not None and shape >= 0.8:
                desc = "same movement" + (" (mirrored)" if kind == "mirror" else "")
                off = metrics["timing_offset_median_s"]
                if off is not None and abs(off) >= 0.2:
                    desc += f", B {'later' if off > 0 else 'earlier'} by {abs(off):.2f} s (intended canon or not cannot be told without a reference choreography)"
                tr = metrics["tempo_ratio_b_over_a"]
                if tr is not None and np.isfinite(tr) and abs(tr - 1) >= 0.15:
                    desc += f", different speed (B/A {tr:.2f})"
            elif shape is not None and shape < 0.5:
                desc = "different movement (different choreography or roles?)"
            else:
                desc = "partly similar movement"
            pairs.append({"a": ids_ok[a], "b": ids_ok[b], "relation": kind, **best, **metrics, "note": desc,
                          "offset_curve_s": None if al is None else al["offset_curve_s"]})
    # onset timing: each person's movement accents vs the group's
    onsets = {}
    for i, m in pm.items():
        f = features(m)
        onsets[i] = kinematic_beats(f["upper_speed"], m.fps) + m.t[0]
    timing = {}
    allb = np.sort(np.concatenate([v for v in onsets.values()])) if onsets else np.array([])
    for i, kb in onsets.items():
        others = np.sort(np.concatenate([v for j, v in onsets.items() if j != i])) if len(onsets) > 1 else np.array([])
        if len(kb) and len(others):
            d = np.array([others[np.abs(others - x).argmin()] - x for x in kb])
            d = d[np.abs(d) < 0.4]
            timing[i] = {"accents": int(len(kb)), "median_offset_vs_others_s": None if not len(d) else round(float(-np.median(d)), 3)}
    form = formation(ids, anchor, bbox, t)
    traj = {i: {"path_length_body_heights": round(float(np.nansum(np.linalg.norm(np.diff(form["relative_positions_body_heights"][:, k], axis=0), axis=-1))), 2)}
            for k, i in enumerate(ids)}
    dist = {}
    rel = form["relative_positions_body_heights"]
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            d = np.linalg.norm(rel[:, a] - rel[:, b], axis=-1)
            if np.isfinite(d).any():
                dist[f"{ids[a]}-{ids[b]}"] = {"median": round(float(np.nanmedian(d)), 2), "min": round(float(np.nanmin(d)), 2)}
    # movement direction (image space): do the dancers travel the same way at the same time?
    for pr in pairs:
        ka, kb = ids.index(pr["a"]) if pr["a"] in ids else None, ids.index(pr["b"]) if pr["b"] in ids else None
        if ka is None or kb is None:
            continue
        va = np.diff(np.stack([anchor[pr["a"]][:, 0], anchor[pr["a"]][:, 1]], -1), axis=0)
        vb = np.diff(np.stack([anchor[pr["b"]][:, 0], anchor[pr["b"]][:, 1]], -1), axis=0)
        Hh = np.nanmean(np.stack([bbox[i][:, 3] - bbox[i][:, 1] for i in (pr["a"], pr["b"])], 1), 1)[1:]
        sa, sb = np.linalg.norm(va, axis=1) / Hh * fps, np.linalg.norm(vb, axis=1) / Hh * fps
        mov = (sa > 0.15) & (sb > 0.15)                                   # both travelling > 0.15 body heights / s
        cos = (va * vb).sum(1) / (np.linalg.norm(va, axis=1) * np.linalg.norm(vb, axis=1) + 1e-9)
        pr["travel_direction_agreement"] = None if mov.sum() < fps else round(float(np.nanmean(cos[mov])), 3)
        pr["travel_frames_both_moving"] = int(mov.sum())
        # rhythm: accents (speed minima) of A that B also has within +-0.15 s, as performed and after the median offset
        oa, ob = onsets.get(pr["a"]), onsets.get(pr["b"])
        if oa is not None and ob is not None and len(oa) and len(ob):
            hit = lambda x, y: float(np.mean([np.min(np.abs(y - v)) <= 0.15 for v in x]))
            off = pr.get("timing_offset_median_s") or 0.0
            pr["rhythm_accent_match_as_performed"] = round(hit(oa, ob), 3)
            pr["rhythm_accent_match_after_offset"] = round(hit(oa + off, ob), 3)
    return {"persons": ids, "pairs": pairs, "timing": timing, "formation_changes_s": form["change_segments_s"],
            "formation_shapes": form["shape_per_window"], "trajectories": traj, "distances_body_heights": dist,
            "space": "image space (normalised), distances in mean body heights; not metric stage distances",
            "stage_coordinates": None,   # real stage metres need camera calibration / a known floor: not available
            "metrics_note": ("each pair keeps separate readings: movement shape (time-aligned), similarity as performed, "
                             "timing offset (original, never removed), tempo ratio, travel direction, rhythm accents; "
                             "formation is group-level. No single overall score. A time offset is reported as a fact; "
                             "whether it is an intended canon or a mistake is not decided without a reference choreography.")}
