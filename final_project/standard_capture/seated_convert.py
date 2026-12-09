"""Rule-based standing -> seated choreography conversion, PROTOTYPE baseline.  E-X0.

Not validated with dancers or wheelchair users.  It is the comparison baseline that a later learned
converter must beat, and a way to make the conversion problem concrete.  Its output is a suggestion
list plus a converted keypoint sequence; it does not claim that the result is safe or doable for
every body.

Input : MediaPipe world keypoints of a standing choreography (p1 npz: data (T*33, 6) + fps or frame_time_s)
Output: <out>.csv   one row per lower-body event and the upper-body substitute chosen for it
        <out>.npz   converted sequence: hips/legs frozen in a seated template, upper body = original
                    upper body + substitute motion added in the shoulder frame (same format as p1)
Rules (lower-body event -> upper-body substitute, keeping timing and size):
  lateral step / weight shift (pelvis x moves > 0.12 m in <= 0.6 s) -> torso lean to the same side,
        angle proportional to the step size (capped at 15 deg)
  bounce / jump (pelvis y oscillation, peak-to-peak > 0.06 m)       -> shoulder bounce on the same beats
        (shoulders move down/up by half the pelvis amplitude)
  kick (ankle forward or sideways > 0.35 m from the pelvis)          -> same-side arm reach in the kick
        direction (wrist moved by 0.6 x ankle displacement)
  turn (hip-line yaw change > 45 deg within 1 s)                     -> torso twist of up to 30 deg, same
        direction (a seated dancer can't turn the base)
Every event row keeps start/end time, side, size and the rule used, so a choreographer can accept,
edit or reject it.
"""
import argparse, csv
import numpy as np

L_HIP, R_HIP, L_ANK, R_ANK, L_SH, R_SH = 23, 24, 27, 28, 11, 12
UPPER = list(range(0, 23))


def load(path):
    z = np.load(path, allow_pickle=True)
    d = z["data"]
    fr = np.unique(d[:, 0]).astype(int)
    m = np.zeros((len(fr), 33, 3), np.float32)
    ix = {f: i for i, f in enumerate(fr)}
    for r in d:
        m[ix[int(r[0])], int(r[1])] = r[2:5]
    t = np.asarray(z["frame_time_s"])[fr] if "frame_time_s" in z.files else fr / float(z["fps"])
    return fr, m, t


def runs(mask):
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def events(m, t):
    fps = 1 / np.median(np.diff(t))
    pel = (m[:, L_HIP] + m[:, R_HIP]) / 2
    ev = []
    w = max(1, int(0.6 * fps))
    for i in range(0, len(m) - w, max(1, w // 2)):                      # lateral steps
        dx = pel[i + w, 0] - pel[i, 0]
        if abs(dx) > 0.12:
            ev.append(("lateral_step", i, i + w, "left" if dx > 0 else "right", abs(dx)))
    y = pel[:, 1] - np.convolve(pel[:, 1], np.ones(int(fps)) / int(fps), "same")
    for a, b in runs(np.abs(y) > 0.03):                                 # bounce / jump
        if b - a >= 2:
            pad = int(0.3 * fps)
            ev.append(("bounce", a, b, "both", float(np.ptp(pel[max(0, a - pad):b + pad, 1]))))
    for ank, side in ((L_ANK, "left"), (R_ANK, "right")):              # kicks
        rel = m[:, ank] - pel
        rel = rel - np.median(rel, 0)                                   # displacement from the standing rest pose
        reach = np.linalg.norm(rel[:, [0, 2]], axis=-1)
        for a, b in runs(reach > 0.35):
            if b - a >= 2:
                ev.append(("kick", a, b, side, float(reach[a:b].max())))
    hip = m[:, L_HIP] - m[:, R_HIP]
    yaw = np.unwrap(np.arctan2(hip[:, 2], hip[:, 0]))
    w = int(fps)
    for i in range(0, len(m) - w, max(1, w // 2)):
        dyaw = yaw[i + w] - yaw[i]
        if abs(dyaw) > np.deg2rad(45):
            ev.append(("turn", i, i + w, "ccw" if dyaw > 0 else "cw", float(abs(dyaw))))
    merged = []
    for e in sorted(ev, key=lambda e: (e[0], e[3], e[1])):            # merge overlapping events of one kind/side
        if merged and merged[-1][0] == e[0] and merged[-1][3] == e[3] and e[1] <= merged[-1][2]:
            k, a, b, sd, sz = merged[-1]
            merged[-1] = (k, a, max(b, e[2]), sd, max(sz, e[4]))
        else:
            merged.append(e)
    return sorted(merged, key=lambda e: e[1])


def rot(v, axis, ang):
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    c, s = np.cos(ang), np.sin(ang)
    return v * c + np.cross(axis, v) * s + axis * (axis @ v) * (1 - c)


def convert(m, ev):
    out = m.copy()
    pel0 = (m[0, L_HIP] + m[0, R_HIP]) / 2
    seated = m[0].copy()                                                # seated template: thighs forward
    for j, k in ((25, 23), (26, 24)):
        seated[j] = seated[k] + np.array([0, 0, -0.4])
    for j, k in ((27, 25), (28, 26), (29, 27), (30, 28), (31, 27), (32, 28)):
        seated[j] = seated[k] + np.array([0, -0.4, 0])
    out[:, 23:] = seated[23:]
    rows = []
    for kind, a, b, side, size in ev:
        span = np.sin(np.linspace(0, np.pi, b - a))                     # ease in/out
        if kind == "lateral_step":
            ang = min(np.deg2rad(15), size * 1.2) * (1 if side == "left" else -1)
            for k, f in enumerate(range(a, b)):
                for j in UPPER:
                    out[f, j] = pel0 + rot(out[f, j] - pel0, np.array([0, 0, 1.0]), ang * span[k])
            sub = f"torso lean {side} {np.rad2deg(ang):+.0f} deg"
        elif kind == "bounce":
            for k, f in enumerate(range(a, b)):
                out[f, UPPER, 1] -= 0.5 * size * span[k]
            sub = f"shoulder bounce {0.5 * size * 100:.0f} cm"
        elif kind == "kick":
            wr = 15 if side == "left" else 16
            pel = (m[a:b, L_HIP] + m[a:b, R_HIP]) / 2
            ank = m[a:b, L_ANK if side == "left" else R_ANK]
            disp = (ank - pel) - np.median(m[:, L_ANK if side == "left" else R_ANK] - (m[:, L_HIP] + m[:, R_HIP]) / 2, 0)
            disp[:, 1] = 0
            out[a:b, wr] += 0.6 * disp * span[:, None]
            sub = f"{side} arm reach"
        else:
            ang = min(np.deg2rad(30), size / 1.5) * (1 if side == "ccw" else -1)
            for k, f in enumerate(range(a, b)):
                for j in UPPER:
                    out[f, j] = pel0 + rot(out[f, j] - pel0, np.array([0, 1.0, 0]), ang * span[k])
            sub = f"torso twist {np.rad2deg(ang):+.0f} deg"
        rows.append((kind, a, b, side, round(size, 3), sub))
    return out, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keypoints", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fr, m, t = load(a.keypoints)
    ev = events(m, t)
    conv, rows = convert(m, ev)
    with open(a.out + ".csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["event", "start_s", "end_s", "side", "size", "seated_substitute", "rule", "status"])
        for kind, s, e, side, size, sub in rows:
            w.writerow([kind, round(t[s], 2), round(t[min(e, len(t) - 1)], 2), side, size, sub, "seated_convert.py v0", "suggestion"])
    T = len(fr)
    data = np.zeros((T * 33, 6), np.float32)
    data[:, 0] = np.repeat(fr, 33); data[:, 1] = np.tile(np.arange(33), T)
    data[:, 2:5] = conv.reshape(-1, 3); data[:, 5] = 1
    np.savez(a.out + ".npz", data=data, frame_time_s=t, source="seated_convert.py v0 (prototype)")
    print(f"{len(rows)} lower-body events -> substitutes; written {a.out}.csv / .npz")
