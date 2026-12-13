"""E-V25b: UTD-MHAD Kinect skeleton as a second, independent reference for the RT-V01b sessions.

    python utd_kinect_ref.py --sessions ../../data/live_sessions/rt_v01b_20261212

Files:   RGB  data/capture_videos/public/utd_mhad/RGB/RGB/aA_sS_tT_color.avi        (640x480, 15 fps in the .avi)
         Kinect data/capture_videos/public/utd_mhad/Skeleton/**/aA_sS_tT_skeleton.mat  (d_skel: 20 joints x 3 (m) x T)
Facts found while checking (2026-12-12):
  - the skeleton and the RGB file have DIFFERENT frame counts (e.g. 72 vs 51) and no shared timestamps, so the
    time match is estimated: monotonic DTW between the projected Kinect arms and the MediaPipe arms.  The time
    match therefore leans on MediaPipe; positions do not (the projection is fitted on the torso only).
  - the RGB video is MIRRORED relative to the Kinect skeleton: the Kinect (anatomical) right arm is the arm that
    a frontal-view model (MediaPipe, COCO, HPM) calls LEFT.  So image-frontal 'left_x' <- Kinect 'right_x'.
    (Checked visually: 'right hand wave' is the arm MediaPipe labels left.)
  - Kinect v1 joint order used: 0 head 1 shoulder-centre 2 spine 3 hip-centre 4 L shoulder 5 L elbow 6 L wrist
    7 L hand 8 R shoulder 9 R elbow 10 R wrist 11 R hand 12 L hip 13 L knee 14 L ankle 15 L foot 16 R hip ...
  - projection: isotropic pinhole u = f*x/z + ox, v = -f*y/z + oy, fitted per video on the time-averaged
    shoulders and hips (f comes out ~665-675 px).
Limits: Kinect is a depth-sensor estimate, not ground truth; its shoulder/hip/wrist definitions differ from COCO
(typically 0.05-0.3 torso lengths), so it is used mainly for WHICH SIDE a joint is on, and for coarse error.
Output: <sessions>/kinect_ref/kinect_ref.json
"""
import argparse, json
from pathlib import Path

import numpy as np
import scipy.io as sio

HERE = Path(__file__).resolve().parent
K8 = [8, 4, 9, 5, 10, 6, 16, 12]        # image-frontal (l_sh, r_sh, l_el, r_el, l_wr, r_wr, l_hip, r_hip) <- Kinect
OTH = [1, 0, 3, 2, 5, 4, 7, 6]
TOR = [0, 1, 6, 7]
NAMES = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip"]


def dtw(C):
    n, m = C.shape
    D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0
    for i in range(1, n + 1):
        Di, Dp, Ci = D[i], D[i - 1], C[i - 1]
        for j in range(1, m + 1):
            Di[j] = Ci[j - 1] + min(Dp[j], Di[j - 1], Dp[j - 1])
    i, j, path = n, m, []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        k = int(np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]]))
        i, j = (i - 1, j - 1) if k == 0 else ((i - 1, j) if k == 1 else (i, j - 1))
    return path[::-1], D[n, m] / max(1, len(path))


def align(skel_path, sd):
    s = sio.loadmat(skel_path)["d_skel"].transpose(2, 0, 1)[:, K8]               # (T, 8, 3)
    m = np.load(sd / "motion_raw.adm.npz"); h = np.load(sd / "hpm_pose.npz")
    W, H = 640, 480
    mp = m["xy"][:, 5:13].astype(float) * [W, H]; c = m["conf"][:, 5:13] >= 0.5
    idx_h = np.rint(h["t"] * 15).astype(int)
    hp = np.full_like(mp, np.nan); ok = idx_h < len(mp); hp[idx_h[ok]] = h["xy"][ok] * [W, H]
    X, Y = s[..., 0] / s[..., 2], -s[..., 1] / s[..., 2]
    kx, ky = X[:, TOR].mean(0), Y[:, TOR].mean(0)
    mx = np.nanmean(np.where(c[:, TOR], mp[:, TOR, 0], np.nan), 0); my = np.nanmean(np.where(c[:, TOR], mp[:, TOR, 1], np.nan), 0)
    A = np.concatenate([np.stack([kx, np.ones(4), np.zeros(4)], 1), np.stack([ky, np.zeros(4), np.ones(4)], 1)])
    f, ox, oy = np.linalg.lstsq(A, np.concatenate([mx, my]), rcond=None)[0]
    k = np.stack([f * X + ox, f * Y + oy], -1)
    torso = float(np.nanmedian(np.linalg.norm((mp[:, 0] + mp[:, 1]) / 2 - (mp[:, 6] + mp[:, 7]) / 2, axis=1)))
    arms = [2, 3, 4, 5]
    mpa = np.where(c[:, arms, None], mp[:, arms], np.nan)
    C = np.nan_to_num(np.nanmean(np.linalg.norm(mpa[:, None] - k[None][:, :, arms], axis=-1), -1) / torso, nan=1.0)
    path, cost = dtw(C)
    match = {}
    for i, j in path:
        match.setdefault(i, []).append(j)
    kk = np.stack([k[int(np.median(match[i]))] for i in range(len(mp))])
    return dict(k=kk, mp=mp, c=c, hp=hp, torso=torso, dtw_cost=float(cost), f=float(f), T_kinect=len(s), n_rgb=len(mp))


def scores(d, near=0.15, apart=0.3):
    k, mp, hp, c, T = d["k"], d["mp"], d["hp"], d["c"], d["torso"]
    out = {}
    for j, name in enumerate(NAMES):
        sep = np.linalg.norm(k[:, j] - k[:, OTH[j]], axis=1) / T > apart
        hv = np.isfinite(hp[:, j]).all(-1)
        em = np.linalg.norm(mp[:, j] - k[:, j], axis=1) / T; eh = np.linalg.norm(hp[:, j] - k[:, j], axis=1) / T
        side_m = np.linalg.norm(mp[:, j] - k[:, j], axis=1) < np.linalg.norm(mp[:, j] - k[:, OTH[j]], axis=1)
        side_h = np.linalg.norm(hp[:, j] - k[:, j], axis=1) < np.linalg.norm(hp[:, j] - k[:, OTH[j]], axis=1)
        out[name] = {"n_mp": int(c[:, j].sum()), "n_hpm": int(hv.sum()), "n_side": int((sep & hv).sum()),
                     "err_mp_median": float(np.median(em[c[:, j]])) if c[:, j].any() else None,
                     "err_hpm_median": float(np.median(eh[hv])) if hv.any() else None,
                     "side_ok_mp": float(side_m[sep & c[:, j]].mean()) if (sep & c[:, j]).any() else None,
                     "side_ok_hpm": float(side_h[sep & hv].mean()) if (sep & hv).any() else None}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--skeleton", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "Skeleton"))
    ap.add_argument("--max-dtw-cost", type=float, default=0.5, help="videos whose time match is worse are reported but not pooled")
    a = ap.parse_args()
    skels = {p.stem.replace("_skeleton", ""): p for p in Path(a.skeleton).rglob("*_skeleton.mat")}
    per, pooled = {}, {n: {"side_mp": [], "side_hpm": [], "err_mp": [], "err_hpm": []} for n in NAMES}
    for vd in sorted((Path(a.sessions) / "utd").iterdir()):
        key = vd.name.replace("_color", "")
        sds = sorted(d for d in vd.iterdir() if (d / "hpm_pose.npz").is_file()) if vd.is_dir() else []
        if key not in skels or not sds:
            continue
        try:
            d = align(skels[key], sds[-1])
        except Exception as e:
            per[key] = {"error": repr(e)}; continue
        s = scores(d)
        per[key] = {"dtw_cost": d["dtw_cost"], "f_px": d["f"], "kinect_frames": d["T_kinect"], "rgb_frames": d["n_rgb"],
                    "pooled": d["dtw_cost"] <= a.max_dtw_cost, "joints": s}
        if d["dtw_cost"] <= a.max_dtw_cost:
            for n in NAMES:
                for src, dst in (("side_ok_mp", "side_mp"), ("side_ok_hpm", "side_hpm"), ("err_mp_median", "err_mp"), ("err_hpm_median", "err_hpm")):
                    if s[n][src] is not None:
                        pooled[n][dst].append(s[n][src])
        print(f"{key}: dtw {d['dtw_cost']:.3f} f {d['f']:.0f}  right_elbow side ok MP {s['right_elbow']['side_ok_mp']}  HPM {s['right_elbow']['side_ok_hpm']}")
    summ = {n: {k: (round(float(np.median(v)), 3) if v else None) for k, v in pooled[n].items()} | {"videos": len(pooled[n]["side_hpm"])} for n in NAMES}
    out = Path(a.sessions) / "kinect_ref"; out.mkdir(exist_ok=True)
    meta = {"reference": "UTD-MHAD Kinect v1 skeleton (depth-sensor estimate, not ground truth)",
            "mirroring": "RGB is mirrored vs Kinect: image-frontal left <- Kinect right", "time_match": "DTW on arms vs MediaPipe",
            "projection": "isotropic pinhole fitted on torso", "side_check": "only frames where the two Kinect joints are > 0.3 torso apart",
            "pooled_videos": sum(1 for v in per.values() if v.get("pooled")), "max_dtw_cost": a.max_dtw_cost,
            "summary_is": "median over videos of the per-video value"}
    with open(out / "kinect_ref.json", "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "summary": summ, "videos": per}, f, indent=1)
    print(json.dumps(summ, indent=1)); print("saved", out)


if __name__ == "__main__":
    main()
