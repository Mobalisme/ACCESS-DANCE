"""E-V32 end-to-end check: live-engine sessions (motion_core.rt_batch output) against the Kinect skeletons, with the same
pooled-frame numbers as E-V26 / E-V31 / E-V32.

    python ev32_session_eval.py --sessions ../../data/live_sessions/rt_v01c_t2_track ../../data/live_sessions/rt_v01c_t2_top1

Why: E-V30..E-V32 were measured on stored candidates (dumps).  This measures what the live engine really saved
(hpm_pose.npz), so it also covers the crop transform, timing and the filter, and it can be run on videos that no
experiment has used (UTD takes 2-4 with `rt_batch --utd-trials`).
Per video: hpm_pose.npz (`xy` = selected joints; `xy_filtered` if the filter was on), motion_raw.adm.npz (MediaPipe),
Kinect skeleton (time match and projection exactly as E-V25b, utd_kinect_ref.align).
Unit B (E-V26): recomputed per frame like live.py - box around the MediaPipe joints with confidence >= 0.5, widened by
8 % per side, longer side.  All positions are scaled by 102.4 / B so the E-V26 functions can be used unchanged.
Kinect is a depth-sensor estimate (not ground truth); MediaPipe-based numbers are agreement, not accuracy.
Output: <first sessions folder>/ev32_session_eval.json
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "hpm"))
import utd_kinect_ref as K          # noqa: E402
import ev26_select as S             # noqa: E402
import ev31_track_select as E31     # noqa: E402
import ev32_limb_calib as E32       # noqa: E402

W, H = 640, 480


def box_side(px, valid, margin=0.08):
    p = px[valid]
    if len(p) < 2:
        return np.nan
    wh = np.maximum(p.max(0) - p.min(0), 1.0) * (1 + 2 * margin)
    return float(wh.max())


def load(sessions, skels, max_cost, key):
    out = {k_: [] for k_ in ("pred", "kin", "mp", "mpv", "vid", "frame")}; skipped = []
    for vd in sorted((Path(sessions) / "utd").iterdir()):
        name = vd.name.replace("_color", "")
        sds = sorted(d for d in vd.iterdir() if (d / "hpm_pose.npz").is_file()) if vd.is_dir() else []
        if name not in skels or not sds:
            continue
        sd = sds[-1]; d = K.align(skels[name], sd)
        if d["dtw_cost"] > max_cost:
            skipped.append(name); continue
        h = np.load(sd / "hpm_pose.npz"); m = np.load(sd / "motion_raw.adm.npz")
        if key not in h.files:
            return None, skipped
        n = len(d["mp"]); hp = np.full((n, 8, 2), np.nan); idx = np.rint(h["t"] * 15).astype(int); ok = idx < n
        hp[idx[ok]] = h[key][ok] * [W, H]
        px = m["xy"].astype(float) * [W, H]; val = np.isfinite(px).all(-1) & (m["conf"] >= 0.5)
        Bf = np.array([box_side(px[i], val[i]) for i in range(n)]); f = (S.B / Bf)[:, None, None]
        good = np.isfinite(Bf) & np.isfinite(hp).all((1, 2))
        out["pred"].append((hp * f)[good]); out["kin"].append((d["k"] * f)[good]); out["mp"].append((d["mp"] * f)[good])
        out["mpv"].append(d["c"][good]); out["vid"] += [vd.name] * int(good.sum()); out["frame"].append(np.arange(n)[good])
    if not out["pred"]:
        return None, skipped
    return {k_: (np.array(v) if k_ == "vid" else np.concatenate(v)) for k_, v in out.items()}, skipped


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--skeleton", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "Skeleton"))
    ap.add_argument("--max-dtw-cost", type=float, default=0.5)
    a = ap.parse_args()
    skels = {p.stem.replace("_skeleton", ""): p for p in Path(a.skeleton).rglob("*_skeleton.mat")}
    res = {"note": "end-to-end numbers of the live engine; Kinect = depth-sensor estimate; settings were chosen on take 1 of subjects 1,3,5,7",
           "sessions": {}}
    for sess in a.sessions:
        meta = {}
        sj = Path(sess) / "rt_v01b_summary.json"
        if sj.is_file():
            meta = json.load(open(sj, encoding="utf-8")).get("meta", {})
        print(f"== {sess}  select={meta.get('hpm_select')} kappa={meta.get('hpm_kappa')} beta={meta.get('hpm_beta')} filter={meta.get('hpm_filter')} ckpt={Path(str(meta.get('hpm_ckpt', ''))).parent.name}")
        R = res["sessions"].setdefault(str(sess), {"meta": meta})
        for key in ("xy", "xy_filtered"):
            D, skipped = load(sess, skels, a.max_dtw_cost, key)
            if D is None:
                continue
            vid = D["vid"]; subj = np.array([int(v.split("_s")[1].split("_")[0]) for v in vid])
            dd = {"kin": D["kin"], "mp": D["mp"], "mpv": D["mpv"]}; kv = np.ones(D["kin"].shape[:2], bool)
            R[key] = {"videos": int(len(np.unique(vid))), "frames": int(len(vid)), "skipped_time_match": skipped}
            for nm, mask in (("all subjects", np.ones(len(vid), bool)), ("subjects 1,3,5,7", subj % 2 == 1), ("subjects 2,4,6,8", subj % 2 == 0)):
                if not mask.any():
                    continue
                r = E31.eval_utd(D["pred"], dd, mask)
                r["wrist_pair"] = {"mp": E32.wrist_pair(D["pred"], D["mp"], D["mpv"], mask, vid, D["frame"]),
                                   "kin": E32.wrist_pair(D["pred"], D["kin"], kv, mask, vid, D["frame"])}
                r["mediapipe_side"] = E31.side_stats(D["mp"], D["kin"], mask & D["mpv"].all(1))[0]
                R[key][nm] = r; w = r["wrist_pair"]
                print(f"  {key:11s} {nm:17s} {int(mask.sum()):6d} frames | side {r['side']:.4f} (wrists {r['side_per_joint'][4]:.3f}/{r['side_per_joint'][5]:.3f}; "
                      f"MediaPipe itself {r['mediapipe_side']:.3f}) | collapse {r['collapse_mp']:.3f} | contact kept {r['contact_mp']}/{r['contact_kin']} "
                      f"(n {r['n_contact']}) | wrists false-together {w['mp']['false_together']:.3f} missed-together {w['mp']['missed_together']:.3f} "
                      f"state wrong {w['mp']['state_wrong']:.3f} glued videos {w['mp']['glued_videos']}/{w['mp']['videos']}", flush=True)
    out = Path(a.sessions[0]) / "ev32_session_eval.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1); print("written", out)


if __name__ == "__main__":
    main()
