"""Automatic action-candidate finder for continuous (seated) dance keypoints.  E-C1.

Purpose: cut the human labelling job from "watch the whole video and mark every start/end" down to
"look at short candidate clips and accept / reject / relabel".  Output rows are CANDIDATES, never
ground truth (status=candidate); only rows a person accepts become reviewed labels.

Signals are computed per frame in the shoulder-centred body frame (same frame as HPM-Net E-A5):
  hand distance and its rate, signed left-right wrist order, wrist height above shoulders and its rate,
  wrist lateral reach, elbow angles and their rate, shoulder-vs-hip yaw (twist), torso tilt (lean),
  total upper-body speed, wrist visibility.
Detectors (thresholds in shoulder widths / radians / seconds; all listed in RULES so they can be tuned):
  Clap         local minimum of hand distance < 1.0 (palm centres), fast approach before and separation
               after; or hands kept < 0.6 apart for >= 0.3 s (small repeated claps)
  Arm Cross    wrist order flips sign (crossed) while both wrists are in front of the chest band
  Arm Raise    a wrist rises > 0.5 within <= 0.8 s and ends above shoulder height - 0.1
  Arm Lower    mirror of Arm Raise
  Side Reach   a wrist moves outward and ends > 1.3 from the body midline
  Elbow Flex / Elbow Extend   elbow angle changes by > 50 deg within <= 0.6 s
  Torso Twist  shoulder-line yaw relative to hip line changes by > 20 deg
  Side Lean    torso tilt from vertical > 12 deg (camera-independent: from world up)
  Neutral      upper-body speed below a floor for >= 0.6 s
Usage:
  python action_candidates.py --keypoints raw_keypoints.npz --fps 29.692 --video-id clip_001 \
         --person AJ --out candidates.csv [--reviewed segments.csv]   (scores recall against reviewed rows)
"""
import argparse, csv
from collections import defaultdict
import numpy as np

RULES = dict(clap_dist=1.0, clap_rate=5.0, cross_band=1.0, raise_delta=0.5, raise_max_s=0.8, reach_x=1.3,
             elbow_delta=np.deg2rad(50), elbow_max_s=0.6, twist_delta=np.deg2rad(20), lean=np.deg2rad(12),
             neutral_speed=4.0, neutral_min_s=0.6, min_vis=0.2, smooth=3, wave_h=0.0, wave_flips=2, reach_z=0.9)


def load(path):
    d = np.load(path, allow_pickle=True)["data"]
    frames = np.unique(d[:, 0]).astype(int)
    m = np.zeros((len(frames), 33, 4), np.float32)
    idx = {f: i for i, f in enumerate(frames)}
    for r in d:
        m[idx[int(r[0])], int(r[1])] = r[2:6]
    return frames, m[..., :3], m[..., 3]


def smooth(x, k):
    if k <= 1:
        return x
    ker = np.ones(k) / k
    pad = np.pad(x, [(k // 2, k // 2)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, ker, "valid"), 0, pad)


def body(w):
    ls, rs, lh, rh = w[:, 11], w[:, 12], w[:, 23], w[:, 24]
    o = (ls + rs) / 2
    x = ls - rs
    width = np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6
    x = x / width
    up = o - (lh + rh) / 2
    y = up - (up * x).sum(-1, keepdims=True) * x
    y /= np.linalg.norm(y, axis=-1, keepdims=True) + 1e-6
    R = np.stack([x, y, np.cross(x, y)], -2)
    return np.einsum("tij,tkj->tki", R, w - o[:, None]) / width[:, None], up


def angle(a, b, c):
    u, v = a - b, c - b
    return np.arccos(np.clip((u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6), -1, 1))


def signals(w, fps):
    w = smooth(w, RULES["smooth"])
    b, up = body(w)
    lw, rw = (b[:, 15] + b[:, 17] + b[:, 19]) / 3, (b[:, 16] + b[:, 18] + b[:, 20]) / 3   # palm centres
    le, re, ls, rs = b[:, 13], b[:, 14], b[:, 11], b[:, 12]
    s = dict(hand_dist=np.linalg.norm(lw - rw, axis=-1), order=lw[:, 0] - rw[:, 0],
             lh=lw[:, 1], rh=rw[:, 1], lx=lw[:, 0], rx=rw[:, 0], lz=lw[:, 2], rz=rw[:, 2],
             lel=angle(ls, le, lw), rel=angle(rs, re, rw))
    sh = w[:, 11] - w[:, 12]; hp = w[:, 23] - w[:, 24]
    s["twist"] = np.arctan2(sh[:, 2], sh[:, 0]) - np.arctan2(hp[:, 2], hp[:, 0])
    s["twist"] = (s["twist"] + np.pi) % (2 * np.pi) - np.pi
    upn = up / (np.linalg.norm(up, axis=-1, keepdims=True) + 1e-6)
    s["lean"] = np.arctan2(upn[:, 0], upn[:, 1])                     # sideways tilt of the torso in world x-y
    s["speed"] = np.r_[0, np.linalg.norm(np.diff(b[:, [13, 14, 15, 16]], axis=0), axis=-1).sum(-1) * fps]
    for k in ("hand_dist", "lh", "rh", "lel", "rel"):
        s[k + "_rate"] = np.gradient(s[k]) * fps
    return s


def runs(mask):
    """Start/stop (exclusive) of True runs."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def detect(s, vis, fps):
    R, n, out = RULES, len(s["hand_dist"]), []
    ok = (vis[:, 15] > R["min_vis"]) & (vis[:, 16] > R["min_vis"])
    sec = lambda f: int(round(f * fps))
    # Clap: local minimum of hand distance with approach then separation
    d, dr = s["hand_dist"], s["hand_dist_rate"]
    for t in range(2, n - 2):
        if d[t] < R["clap_dist"] and d[t] <= d[t - 2:t + 3].min() and ok[t]:
            before, after = dr[max(0, t - sec(0.3)):t], dr[t + 1:t + 1 + sec(0.3)]
            if len(before) and len(after) and before.min() < -R["clap_rate"] and after.max() > R["clap_rate"]:
                out.append(("Clap", t - sec(0.15), t + sec(0.15), float(min(1, (R["clap_dist"] - d[t]) / R["clap_dist"] + 0.5))))
    # Clap (repeated, small): hands stay close for >= 0.3 s (e.g. quick repeated claps in place)
    for a, b in runs((d < 0.6) & ok):
        if b - a >= sec(0.3):
            out.append(("Clap", a, b, 0.4))
    # Arm Cross: wrists swap sides while in front of the chest band
    crossed = (s["order"] < 0) & (np.abs(s["lh"]) < R["cross_band"]) & (np.abs(s["rh"]) < R["cross_band"]) & ok
    for a, b in runs(crossed):
        if b - a >= 2:
            out.append(("Arm Cross", a, b, float(min(1, -s["order"][a:b].min()))))
    # Arm Raise / Arm Lower per wrist: monotone height change inside a short span
    for side in ("lh", "rh"):
        h, hr = s[side], s[side + "_rate"]
        for sign, name in ((1, "Arm Raise"), (-1, "Arm Lower")):
            for a, b in runs(sign * hr > 0.8):
                if b - a < 3 or (b - a) > sec(R["raise_max_s"]) * 2:
                    continue
                delta = sign * (h[b - 1] - h[a])
                end_ok = h[b - 1] > -0.1 if sign > 0 else h[a] > -0.1
                if delta > R["raise_delta"] and end_ok:
                    out.append((name, a, b, float(min(1, delta / (2 * R["raise_delta"])))))
    # Arm Wave: a raised hand whose lateral velocity changes sign repeatedly within 0.8 s
    for side in ("lx", "rx"):
        hside = s["lh" if side == "lx" else "rh"]
        vx = np.sign(np.gradient(s[side]) * fps)
        flips = np.r_[0, (np.diff(vx) != 0).astype(int)]
        span = sec(0.8)
        cnt = np.convolve(flips, np.ones(span), "same")
        for a, b in runs((cnt >= R["wave_flips"]) & (hside > R["wave_h"]) & (s["speed"] > 6)):
            if b - a >= 3:
                out.append(("Arm Wave", a, b, float(min(1, cnt[a:b].max() / 4))))
    # Forward Reach: a hand moves toward the camera side of the body and ends extended
    for side, el in (("lz", "lel"), ("rz", "rel")):
        z = -s[side]
        zr = np.gradient(z) * fps
        for a, b in runs(zr > 1.0):
            if b - a >= 3 and z[b - 1] > R["reach_z"] and s[el][b - 1] > np.deg2rad(130):
                out.append(("Forward Reach", a, b, float(min(1, z[b - 1] / (2 * R["reach_z"])))))
    # Side Reach: outward lateral motion ending far from the midline
    for side, sgn in (("lx", 1), ("rx", -1)):
        x = sgn * s[side]
        xr = np.gradient(x) * fps
        for a, b in runs(xr > 1.0):
            if b - a >= 3 and x[b - 1] > R["reach_x"]:
                out.append(("Side Reach", a, b, float(min(1, x[b - 1] / (2 * R["reach_x"])))))
    # Elbow flex / extend
    for side in ("lel", "rel"):
        ang, ar = s[side], s[side + "_rate"]
        for sign, name in ((-1, "Elbow Flex"), (1, "Elbow Extend")):
            for a, b in runs(sign * ar > np.deg2rad(120)):
                if b - a >= 3 and (b - a) <= sec(R["elbow_max_s"]) * 2 and sign * (ang[b - 1] - ang[a]) > R["elbow_delta"]:
                    out.append((name, a, b, float(min(1, sign * (ang[b - 1] - ang[a]) / (2 * R["elbow_delta"])))))
    # Torso twist: change of shoulder-vs-hip yaw within 1 s
    tw = s["twist"]
    step = sec(0.5)
    for t in range(0, n - step, max(1, step // 2)):
        if abs(tw[t + step] - tw[t]) > R["twist_delta"]:
            out.append(("Torso Twist", t, t + step, float(min(1, abs(tw[t + step] - tw[t]) / (2 * R["twist_delta"])))))
    # Side lean: torso tilt beyond threshold
    for a, b in runs(np.abs(s["lean"]) > R["lean"]):
        if b - a >= 3:
            out.append(("Side Lean", a, b, float(min(1, np.abs(s["lean"][a:b]).max() / (2 * R["lean"])))))
    # Neutral: low upper-body speed
    for a, b in runs(s["speed"] < R["neutral_speed"]):
        if b - a >= sec(R["neutral_min_s"]):
            out.append(("Neutral", a, b, 0.5))
    # merge overlapping candidates with the same label
    merged = defaultdict(list)
    for lab, a, b, c in sorted(out, key=lambda r: (r[0], r[1])):
        a, b = max(0, a), min(n, b)
        if merged[lab] and a <= merged[lab][-1][1]:
            pa, pb, pc = merged[lab][-1]
            merged[lab][-1] = (pa, max(pb, b), max(pc, c))
        else:
            merged[lab].append((a, b, c))
    return [(lab, a, b, c) for lab, v in merged.items() for a, b, c in v]


def score(cands, reviewed, tol):
    """A reviewed segment is found if a same-label candidate overlaps it after widening by tol frames."""
    by = defaultdict(list)
    for lab, a, b, _ in cands:
        by[lab].append((a, b))
    rows = []
    for r in reviewed:
        lab, a, b = r["study_label"], int(r["start_frame"]), int(r["stop_frame_exclusive"])
        hit = any(ca < b + tol and cb > a - tol for ca, cb in by.get(lab, []))
        rows.append((lab, hit))
    per = defaultdict(lambda: [0, 0])
    for lab, hit in rows:
        per[lab][0] += hit; per[lab][1] += 1
    return dict(per), sum(h for _, h in rows), len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keypoints", required=True); ap.add_argument("--fps", type=float, default=0, help="default: the fps stored in the npz")
    ap.add_argument("--video-id", required=True); ap.add_argument("--person", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--reviewed")
    ap.add_argument("--tol-s", type=float, default=0.3)
    a = ap.parse_args()
    frames, w, vis = load(a.keypoints)
    if not a.fps:
        a.fps = float(np.load(a.keypoints, allow_pickle=True)["fps"])
    s = signals(w, a.fps)
    cands = sorted(detect(s, vis, a.fps), key=lambda r: r[1])
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["candidate_id", "video_id", "person_id", "action_name", "start_frame", "stop_frame_exclusive",
                     "start_s", "end_s", "confidence", "source", "status"])
        for k, (lab, s0, s1, c) in enumerate(cands):
            wr.writerow([f"{a.video_id}_C{k:04d}", a.video_id, a.person, lab, int(frames[s0]), int(frames[min(s1, len(frames)) - 1]) + 1,
                         round(frames[s0] / a.fps, 3), round((frames[min(s1, len(frames)) - 1] + 1) / a.fps, 3),
                         round(c, 2), "rule:action_candidates.py", "candidate"])
    dur = len(frames) / a.fps
    hist = defaultdict(int)
    for lab, *_ in cands:
        hist[lab] += 1
    print(f"{len(cands)} candidates over {dur:.0f}s video: {dict(hist)}")
    if a.reviewed:
        rev = [r for r in csv.DictReader(open(a.reviewed, encoding="utf-8-sig"))
               if r["evaluation_status"] == "evaluate" and r.get("video_id", a.video_id) == a.video_id]
        per, hit, tot = score(cands, rev, int(a.tol_s * a.fps))
        print(f"reviewed segments found: {hit}/{tot}")
        for lab, (h, t) in sorted(per.items()):
            print(f"  {lab:14s} {h}/{t}   candidates of this label: {hist.get(lab, 0)}")
