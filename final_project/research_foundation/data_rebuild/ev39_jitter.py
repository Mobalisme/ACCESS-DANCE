"""E-V39: how much do the joints shake?  Live-engine sessions (rt_batch folders), no reference needed.

    python ev39_jitter.py --sessions ../../data/live_sessions/rt_v01f_t1_G_flipf ../../data/live_sessions/rt_v01f_t1_G_track ...

Jitter = |x[t+1] - 2 x[t] + x[t-1]| (second difference) over three consecutive recorded frames, divided by the torso length
of the video (median distance between the shoulder centre and the hip centre of MediaPipe), all 8 shared joints.
Printed for the raw HPM joints (xy), the filtered HPM joints (xy_filtered) and MediaPipe (same 8 joints, confidence >= 0.5).
MediaPipe Tasks in video mode smooths inside the model; HPM sees each frame alone and relies on the filter.
Also the lag of the filtered joints: the median distance between xy_filtered and xy (torso lengths) - how far the smoothing
trails the raw estimate.  Kinect is not used here.  Nothing is written.
"""
import argparse
from pathlib import Path

import numpy as np

MP8 = list(range(5, 13))


def videos(folder):
    for d in sorted(Path(folder).glob("*/*")):
        if d.is_dir():
            s = sorted(x for x in d.iterdir() if x.is_dir() and (x / "hpm_pose.npz").is_file())
            if s:
                yield d.name, s[-1]


def second_diff(x, t):
    if len(x) < 3:
        return np.zeros((0, x.shape[1]))
    dt = np.diff(t)
    ok = (np.abs(dt[1:] - dt[:-1]) < 0.5 * np.median(dt)) & (dt[1:] < 0.2)            # three evenly spaced frames
    a = np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=-1)
    return a[ok]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+", required=True)
    a = ap.parse_args()
    print("== jitter (second difference per frame, torso lengths): median / 95th percentile; lag = median |filtered - raw|")
    for folder in a.sessions:
        acc = {"xy": [], "xy_filtered": [], "MediaPipe": []}; lag = []; n = 0
        for name, s in videos(folder):
            h = np.load(s / "hpm_pose.npz"); m = np.load(s / "motion_raw.adm.npz")
            mp = m["xy"][:, MP8].astype(float); mv = m["conf"][:, MP8] >= 0.5
            tor = np.linalg.norm((mp[:, 0] + mp[:, 1]) / 2 - (mp[:, 6] + mp[:, 7]) / 2, axis=-1)
            okt = mv[:, [0, 1, 6, 7]].all(1) & (tor > 0)
            if not okt.any():
                continue
            T = float(np.median(tor[okt]))
            for key in ("xy", "xy_filtered"):                                              # same normalised image units as MediaPipe
                if key in h.files:
                    acc[key].append(second_diff(h[key].astype(float), h["t"]) / T)
            mpx = mp.copy(); mpx[~mv] = np.nan
            acc["MediaPipe"].append(second_diff(mpx, m["t"]) / T)
            if "xy_filtered" in h.files:
                lag.append(np.linalg.norm(h["xy_filtered"] - h["xy"], axis=-1).ravel() / T)
            n += 1
        if not n:
            print(f"   {folder}: no sessions"); continue
        row = []
        for k, v in acc.items():
            if v:
                z = np.concatenate([q.ravel() for q in v]); z = z[np.isfinite(z)]
                row.append(f"{k} {np.median(z):.4f} / {np.percentile(z, 95):.3f}")
        lg = np.concatenate(lag) if lag else np.array([np.nan])
        print(f"   {Path(folder).name:28s} {n:4d} videos | " + " | ".join(row) + f" | lag {np.nanmedian(lg):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
