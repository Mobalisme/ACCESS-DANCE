"""E-V28: HPM-Motion Filter - causal smoothing filters for the live HPM joints, compared on UTD-MHAD with Kinect.

    python ev28_motion_filter.py --sessions ../../data/live_sessions/rt_v01b_20261212

Input: the RT-V01b sessions (HPM top-1 joints `hpm_pose.npz` and MediaPipe `motion_raw.adm.npz` per video, 15 fps)
and the Kinect skeletons (time-matched exactly as in E-V25b, `utd_kinect_ref.align`).  No model is run.

Filters (all CAUSAL: frame t only sees frames <= t, as in the live engine; raw positions are never overwritten):
  none           raw HPM output
  ema            x_t = a*z_t + (1-a)*x_{t-1}
  one_euro       One-Euro filter (Casiez et al. 2012): cutoff = min_cutoff + beta*|speed|
  kalman_cv      constant-velocity Kalman per coordinate (process noise q, measurement noise r)
  gate+X         first reject single-frame jumps larger than g torso lengths (hold the last position for that frame,
                 accept the new position if it persists for 2 frames), then filter X.  Targets the left/right flips.
A missing frame (no HPM output) resets the filter.

Protocol (no tuning on the reported numbers):
  * parameters of every filter are chosen on the SELECT subjects (s1,s3,s5,s7) by lowest median error to Kinect,
  * numbers are REPORTED on the other subjects (s2,s4,s6,s8).
Metrics per joint group, normalised by the video's MediaPipe torso length:
  err       median |HPM - Kinect|        (Kinect is a depth-sensor estimate, not ground truth; joint definitions differ)
  jitter    median |second difference| of the trajectory (frame-to-frame shake); MediaPipe's value on the same frames
            is shown for scale (MediaPipe smooths internally, so it is not a target)
  lag       frames of delay that best align the filtered wrist path with Kinect's (cross-correlation, 0-5 frames)
  peak      ratio of the 95th-percentile wrist speed to Kinect's (1.0 = motion size kept; < 1 = movement flattened)
  (lag and peak use the DTW-matched Kinect path, which repeats frames: compare filters with each other, not as absolutes)
  side_ok   share of frames (Kinect pair > 0.3 torso apart) where the joint is closer to its own Kinect side
Output: <sessions>/ev28_motion_filter/ev28.json and ev28_table.md
"""
import argparse, itertools, json, math, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import utd_kinect_ref as K  # noqa: E402

FPS = 15.0
SELECT, REPORT = {"s1", "s3", "s5", "s7"}, {"s2", "s4", "s6", "s8"}
GROUPS = {"shoulders": [0, 1], "elbows": [2, 3], "wrists": [4, 5], "hips": [6, 7]}


# ---------------------------------------------------------------- filters (input: (T,8,2) with NaN rows = missing)
def run_filter(z, step_fn, init_fn):
    out = np.full_like(z, np.nan); st = None
    for t in range(len(z)):
        if not np.isfinite(z[t]).all():
            st = None; continue
        if st is None:
            st = init_fn(z[t]); out[t] = z[t]; continue
        st, out[t] = step_fn(st, z[t])
    return out


def f_none(z, **_):
    return z.copy()


def f_ema(z, a=0.5, **_):
    return run_filter(z, lambda s, x: (a * x + (1 - a) * s,) * 2, lambda x: x.copy())


def f_one_euro(z, min_cutoff=1.0, beta=0.01, d_cutoff=1.0, torso=100.0, **_):
    dt = 1.0 / FPS
    alpha = lambda fc: 1.0 / (1.0 + 1.0 / (2 * math.pi * fc * dt))
    def step(s, x):
        xp, dxp = s
        dx = (x - xp) / dt
        ad = alpha(d_cutoff); dxh = ad * dx + (1 - ad) * dxp
        fc = min_cutoff + beta * np.linalg.norm(dxh, axis=-1, keepdims=True) / torso   # speed in torso/s
        a = 1.0 / (1.0 + 1.0 / (2 * math.pi * fc * dt))
        xh = a * x + (1 - a) * xp
        return (xh, dxh), xh
    return run_filter(z, step, lambda x: (x.copy(), np.zeros_like(x)))


def f_kalman(z, q=1.0, r=1.0, torso=100.0, **_):
    dt = 1.0 / FPS
    F = np.array([[1, dt], [0, 1]]); Hm = np.array([1.0, 0.0])
    Q = q * (torso ** 2) * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
    R = r * (0.05 * torso) ** 2
    def step(s, x):
        m, P = s                                   # m: (8,2,2) [pos,vel]; P: (8,2,2,2)
        m = m @ F.T; P = F @ P @ F.T + Q
        S = P[..., 0, 0] + R; Kg = P[..., :, 0] / S[..., None]
        m = m + Kg * (x - m[..., 0])[..., None]
        P = P - Kg[..., :, None] * P[..., 0, :][..., None, :]
        return (m, P), m[..., 0].copy()
    def init(x):
        m = np.stack([x, np.zeros_like(x)], -1); P = np.broadcast_to(np.diag([R, (torso * 2) ** 2]), x.shape + (2, 2)).copy()
        return (m, P)
    return run_filter(z, step, init)


def gate(z, g=0.6, torso=100.0):
    """Reject one-frame jumps of a joint larger than g torso lengths: hold the previous value; accept if it persists."""
    # causal: a jumping joint is held for one frame; if the next frame is still far from the held value, it is a real
    # move and is accepted (one frame of delay on real fast moves, a one-frame flip is removed)
    out = z.copy(); held = np.zeros(z.shape[1], bool)
    for t in range(1, len(z)):
        if not (np.isfinite(out[t - 1]).all() and np.isfinite(z[t]).all()):
            held[:] = False; continue
        jump = np.linalg.norm(z[t] - out[t - 1], axis=-1) / torso > g
        hold = jump & ~held
        out[t, hold] = out[t - 1, hold]
        held = hold
    return out


FILTERS = {
    "none": (f_none, [{}]),
    "ema": (f_ema, [{"a": a} for a in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]),
    "one_euro": (f_one_euro, [{"min_cutoff": m, "beta": b} for m, b in itertools.product((0.5, 1.0, 1.5, 2.5, 4.0), (0.0, 0.3, 1.0, 3.0))]),
    "kalman_cv": (f_kalman, [{"q": q, "r": r} for q, r in itertools.product((1.0, 10.0, 100.0, 1000.0), (0.5, 1.0, 2.0))]),
}


def apply(name, params, z, torso):
    if name.startswith("gate+"):
        g = params.get("g", 0.6); base = name[5:]
        fn = FILTERS[base][0]
        return fn(gate(z, g, torso), torso=torso, **{k: v for k, v in params.items() if k != "g"})
    return FILTERS[name][0](z, torso=torso, **params)


# ---------------------------------------------------------------- metrics
def metrics(x, k, torso, mp=None):
    res = {}
    v = np.isfinite(x).all(-1)                                           # (T,8)
    e = np.linalg.norm(x - k, axis=-1) / torso
    acc = np.linalg.norm(x[2:] - 2 * x[1:-1] + x[:-2], axis=-1) / torso
    # comparator: MediaPipe on the same frames (MediaPipe smooths internally).  Kinect is NOT used for jitter: its
    # DTW time match repeats frames, which makes its second difference artificially small.
    acck = np.linalg.norm(mp[2:] - 2 * mp[1:-1] + mp[:-2], axis=-1) / torso if mp is not None else np.full_like(acc, np.nan)
    for gname, js in GROUPS.items():
        ee = e[:, js][v[:, js]]
        aa = acc[:, js]; aa = aa[np.isfinite(aa)]
        sep = np.stack([np.linalg.norm(k[:, j] - k[:, K.OTH[j]], axis=1) / torso > 0.3 for j in js], 1)
        own = np.stack([np.linalg.norm(x[:, j] - k[:, j], axis=1) < np.linalg.norm(x[:, j] - k[:, K.OTH[j]], axis=1) for j in js], 1)
        m = sep & v[:, js]
        res[gname] = {"err": ee.tolist(), "jit": aa.tolist(), "jitk": acck[:, js].ravel().tolist(),
                      "side_n": int(m.sum()), "side_ok": int((own & m).sum())}
    # lag and peak on wrists
    lags, peaks = [], []
    for j in GROUPS["wrists"]:
        sx = np.linalg.norm(np.diff(x[:, j], axis=0), axis=1); sk = np.linalg.norm(np.diff(k[:, j], axis=0), axis=1)
        ok = np.isfinite(sx) & np.isfinite(sk)
        if ok.sum() < 10 or np.nanstd(sk) == 0:
            continue
        a, b = np.where(ok, sx, 0.0), np.where(ok, sk, 0.0)
        best = max(range(0, 6), key=lambda L: np.dot(a[L:], b[:len(b) - L]) / (np.linalg.norm(a[L:]) * np.linalg.norm(b[:len(b) - L]) + 1e-9))
        lags.append(best)
        pk = np.percentile(sk[ok], 95)
        if pk > 0:
            peaks.append(float(np.percentile(sx[ok], 95) / pk))
    res["lag"] = lags; res["peak"] = peaks
    return res


def pool(per_video):
    out = {}
    for gname in GROUPS:
        E = np.concatenate([np.array(r[gname]["err"]) for r in per_video]) if per_video else np.array([])
        A = np.concatenate([np.array(r[gname]["jit"]) for r in per_video])
        AK = np.concatenate([np.array(r[gname]["jitk"]) for r in per_video]); AK = AK[np.isfinite(AK)]
        sn = sum(r[gname]["side_n"] for r in per_video); so = sum(r[gname]["side_ok"] for r in per_video)
        out[gname] = {"err": round(float(np.median(E)), 4) if len(E) else None,
                      "jitter": round(float(np.median(A)), 4) if len(A) else None,
                      "jitter_mediapipe": round(float(np.median(AK)), 4) if len(AK) else None,
                      "side_ok": round(so / sn, 4) if sn else None}
    L = sum((r["lag"] for r in per_video), []); P = sum((r["peak"] for r in per_video), [])
    out["wrist_lag_frames"] = round(float(np.mean(L)), 2) if L else None
    out["wrist_peak_ratio"] = round(float(np.median(P)), 3) if P else None
    out["err_all"] = round(float(np.median(np.concatenate([np.array(r[g]["err"]) for r in per_video for g in GROUPS]))), 4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", required=True)
    ap.add_argument("--skeleton", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "Skeleton"))
    ap.add_argument("--max-dtw-cost", type=float, default=0.5)
    ap.add_argument("--gate", type=float, default=0.6, help="jump gate in torso lengths for the gate+ variants")
    ap.add_argument("--dump", default=None, help="E-V26 UTD candidate dump (e.g. work/ev26_cand/utd_FD_seed416.npz): filter the "
                    "structure-selected joints instead of the session's top-1 joints")
    ap.add_argument("--select-setting", default="rep0w+side+len", help="E-V26 setting used with --dump")
    ap.add_argument("--pred", default=None, help="with --dump: joints chosen by another method (e.g. E-V29 "
                    "work/ev26_cand/ev29/<dump>__ST_full.npz, key 'pred', rows aligned with the dump) instead of the E-V26 setting")
    ap.add_argument("--choose", default="err", choices=["err", "jitter_err2"],
                    help="how parameters are chosen on the SELECT subjects: err = lowest error; jitter_err2 = lowest wrist "
                         "jitter among settings whose SELECT error is within +2%% of the unfiltered SELECT error "
                         "(rule added 2026-12-12 after the first 216-video run, see EXPERIMENTS E-V28)")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    root = Path(a.sessions); out_dir = root / ("ev28_motion_filter" + a.tag); out_dir.mkdir(exist_ok=True)
    struct = None
    if a.dump:
        import ev26_select as S
        dd = dict(np.load(a.dump, allow_pickle=False))
        pc = np.load(a.pred)["pred"] if a.pred else S.run(dd, a.select_setting)   # (N,8,2) crop px
        struct = {}
        for i, (v, fi) in enumerate(zip(dd["video"], dd["frame"])):
            struct.setdefault(str(v), []).append((int(fi), pc[i], dd["mp"][i], dd["mpv"][i]))
        print("joints from", a.pred or (a.dump + " " + a.select_setting), "frames", len(pc))
    skel = {p.name.replace("_skeleton.mat", ""): p for p in Path(a.skeleton).rglob("*_skeleton.mat")}
    vids = []
    for vd in sorted((root / "utd").iterdir()):
        name = vd.name.replace("_color", "")
        sess = sorted(p.parent for p in vd.rglob("hpm_pose.npz"))
        if not sess or name not in skel:
            continue
        d = K.align(skel[name], sess[-1])
        if d["dtw_cost"] > a.max_dtw_cost:
            print("skip (time match)", name, round(d["dtw_cost"], 3)); continue
        if struct is not None:
            # back to image px: the dump stores crop px = (img - x0) * s; recover x0, s per frame from MediaPipe (img vs crop)
            hp = np.full_like(d["hp"], np.nan)
            for fi, pcr, mcr, mv in struct.get(vd.name, []):
                ok = mv & np.isfinite(d["mp"][fi]).all(-1)
                if fi >= len(hp) or ok.sum() < 3:
                    continue
                A, Bm = d["mp"][fi][ok], mcr[ok]
                sc = np.sqrt(((Bm - Bm.mean(0)) ** 2).sum() / max(((A - A.mean(0)) ** 2).sum(), 1e-9))
                x0 = (A - Bm / sc).mean(0)
                hp[fi] = pcr / sc + x0
            d["hp"] = hp
        subj = name.split("_")[1]
        vids.append((name, subj, d))
    print("videos", len(vids), "select", sum(v[1] in SELECT for v in vids), "report", sum(v[1] in REPORT for v in vids))

    def evaluate(fname, params, subset):
        rows = []
        for name, subj, d in vids:
            if subj not in subset:
                continue
            x = apply(fname, params, d["hp"], d["torso"])
            mp = np.where(d["c"][..., None], d["mp"], np.nan)
            rows.append(metrics(x, d["k"], d["torso"], mp))
        return pool(rows) if rows else None

    families = dict(FILTERS)
    for base in ("none", "ema", "one_euro", "kalman_cv"):
        families["gate+" + base] = (None, [dict(p, g=a.gate) for p in FILTERS[base][1]])
    results = {}
    raw_sel = evaluate("none", {}, SELECT)["err_all"]
    for fname, (_, grid) in families.items():
        best, bestv = None, 1e9
        for p in grid:
            r = evaluate(fname, p, SELECT)
            if not r:
                continue
            if a.choose == "err":
                v = r["err_all"]
            else:
                v = r["wrists"]["jitter"] if r["err_all"] <= 1.02 * raw_sel else 1e6 + r["err_all"]
            if v < bestv:
                best, bestv = p, v
        rep = evaluate(fname, best, REPORT)
        sel = evaluate(fname, best, SELECT)
        results[fname] = {"params_chosen_on_select": best, "select": sel, "report": rep}
        print(f"{fname:16s} {json.dumps(best):48s} report err {rep['err_all']:.4f} wrist jit {rep['wrists']['jitter']:.4f}"
              f" lag {rep['wrist_lag_frames']} peak {rep['wrist_peak_ratio']} wrist side {rep['wrists']['side_ok']} elbow side {rep['elbows']['side_ok']}")
    meta = {"experiment": "E-V28 HPM-Motion Filter", "videos": len(vids), "fps": FPS, "choose": a.choose,
            "input_joints": (a.pred if a.pred else ("structure " + a.select_setting + " from " + a.dump)) if a.dump else "session top-1",
            "select_subjects": sorted(SELECT), "report_subjects": sorted(REPORT),
            "reference": "UTD-MHAD Kinect v1 skeleton (depth-sensor estimate, not ground truth), time matched by DTW",
            "input": "HPM top-1 joints from RT-V01b sessions (MediaPipe box), causal filters", "results": results}
    (out_dir / "ev28.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    lines = ["| filter | params (chosen on s1357) | err all | wrist err | wrist jitter (MediaPipe) | wrist lag (frames) | wrist peak ratio | elbow side | wrist side |",
             "|---|---|---|---|---|---|---|---|---|"]
    for fname, r in results.items():
        R = r["report"]
        lines.append(f"| {fname} | {json.dumps(r['params_chosen_on_select'])} | {R['err_all']} | {R['wrists']['err']} | "
                     f"{R['wrists']['jitter']} ({R['wrists']['jitter_mediapipe']}) | {R['wrist_lag_frames']} | {R['wrist_peak_ratio']} | "
                     f"{R['elbows']['side_ok']} | {R['wrists']['side_ok']} |")
    (out_dir / "ev28_table.md").write_text("Reported on subjects s2,s4,s6,s8 (torso-normalised).\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("written", out_dir)


if __name__ == "__main__":
    main()
