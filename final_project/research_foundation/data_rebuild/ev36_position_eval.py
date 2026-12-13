"""E-V36b: POSITION check of live-engine sessions against the Kinect skeletons (UTD-MHAD), 2026-12-13.

    python ev36_position_eval.py --sessions ../../data/live_sessions/rt_v01c_t2_adapt_track ../../data/live_sessions/rt_v01c_t2_track ...

Why: the 12/15 target number 'left/right correct' only asks whether a joint is closer to the reference joint of its own
side than to the other side.  A wrist that stays at the hip while the arm is raised can still count as correct.  This
script adds what that number does not show: how often a joint is FAR from where the reference has it.
(Added after the left/right results were known: a post-hoc metric, recorded as such.  Nothing is tuned with it.)

Reference: Kinect skeleton, time match and projection exactly as ev32_session_eval.py (utd_kinect_ref.align).
Kinect is a depth-sensor estimate; its joint definitions differ from COCO by roughly 0.05-0.1 B, so
  * 'gross' = more than 0.2 B away from the Kinect joint (B = person box size; 0.2 B is about 60 % of the torso length)
  * 'close' = within 0.1 B
and MediaPipe is measured against Kinect on the same frames as the yardstick (it is not the ground truth either).
'arm up' = Kinect wrist above the Kinect shoulder of the same side.
For gross wrist errors the script also says where our wrist was: on its own hip / own elbow / the other wrist (within 0.08 B).
Output: <first sessions folder>/ev36_position_eval.json and a printed table.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "hpm"))
import ev26_select as S             # noqa: E402
import ev32_session_eval as E       # noqa: E402

B = S.B
J8 = ["lsh", "rsh", "lel", "rel", "lwr", "rwr", "lhip", "rhip"]


def rate(x):
    x = np.asarray(x)
    return round(float(x.mean()), 4) if x.size else None


def numbers(D, mask):
    k, mp, mv, p = D["kin"][mask], D["mp"][mask], D["mpv"][mask], D["pred"][mask]
    kv = np.isfinite(k).all(-1); kz = np.nan_to_num(k)
    dk = np.linalg.norm(p - kz, axis=-1) / B; dmk = np.linalg.norm(mp - kz, axis=-1) / B
    out = {"frames": int(len(p)),
           "gross": [rate((dk[:, j] > 0.2)[kv[:, j]]) for j in range(8)],
           "gross_mediapipe": [rate((dmk[:, j] > 0.2)[kv[:, j] & mv[:, j]]) for j in range(8)],
           "close": [rate((dk[:, j] <= 0.1)[kv[:, j]]) for j in range(8)],
           "close_mediapipe": [rate((dmk[:, j] <= 0.1)[kv[:, j] & mv[:, j]]) for j in range(8)],
           "median_dist": [round(float(np.median(dk[kv[:, j], j])), 4) if kv[:, j].any() else None for j in range(8)],
           "median_dist_mediapipe": [round(float(np.median(dmk[kv[:, j] & mv[:, j], j])), 4) if (kv[:, j] & mv[:, j]).any() else None for j in range(8)]}
    al = np.concatenate([(dk[:, j] > 0.2)[kv[:, j]] for j in range(8)]); alm = np.concatenate([(dmk[:, j] > 0.2)[kv[:, j] & mv[:, j]] for j in range(8)])
    out["gross_all_joints"] = rate(al); out["gross_all_joints_mediapipe"] = rate(alm)
    arms = {}
    for q, j in enumerate((4, 5)):
        ok = kv[:, j] & kv[:, j - 4]; up = ok & (kz[:, j, 1] < kz[:, j - 4, 1]); dn = ok & ~up
        g = up & (dk[:, j] > 0.2)
        where = {}
        if g.any():
            for name, tgt in (("own_hip", kz[:, j + 2]), ("own_elbow", kz[:, j - 2]), ("other_wrist", kz[:, 9 - j])):
                where[name] = rate((np.linalg.norm(p[:, j] - tgt, axis=-1) / B <= 0.08)[g])
            where["below_shoulder"] = rate((p[:, j, 1] > kz[:, j - 4, 1])[g])
        arms[J8[j]] = {"n_up": int(up.sum()), "n_down": int(dn.sum()),
                       "gross_up": rate((dk[:, j] > 0.2)[up]), "gross_up_mediapipe": rate((dmk[:, j] > 0.2)[up & mv[:, j]]),
                       "gross_down": rate((dk[:, j] > 0.2)[dn]), "gross_down_mediapipe": rate((dmk[:, j] > 0.2)[dn & mv[:, j]]),
                       "elbow_gross_up": rate((dk[:, j - 2] > 0.2)[up & kv[:, j - 2]]), "gross_up_wrist_was": where}
    out["arms"] = arms
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", nargs="+", required=True)
    ap.add_argument("--skeleton", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "Skeleton"))
    ap.add_argument("--max-dtw-cost", type=float, default=0.5)
    a = ap.parse_args()
    skels = {p.stem.replace("_skeleton", ""): p for p in Path(a.skeleton).rglob("*_skeleton.mat")}
    if not skels:
        raise SystemExit(f"no Kinect skeleton files under {a.skeleton}")
    res = {"note": "position vs Kinect (depth-sensor estimate, joint definitions differ from COCO); gross = > 0.2 B, close = <= 0.1 B; "
                   "MediaPipe vs Kinect on the same frames is the yardstick; post-hoc metric (added 2026-12-13)", "sessions": {}}
    pc = lambda v: "  n/a" if v is None else f"{v * 100:5.1f}"
    for sess in a.sessions:
        meta = {}
        sj = Path(sess) / "rt_v01b_summary.json"
        if sj.is_file():
            meta = json.load(open(sj, encoding="utf-8")).get("meta", {})
        name = Path(sess).name
        print(f"\n== {name}  select={meta.get('hpm_select')} ckpt={Path(str(meta.get('hpm_ckpt', ''))).parent.name}")
        R = res["sessions"].setdefault(name, {"meta": meta})
        for key in ("xy", "xy_filtered"):
            D, skipped = E.load(sess, skels, a.max_dtw_cost, key)
            if D is None:
                continue
            vid = D["vid"]; subj = np.array([int(v.split("_s")[1].split("_")[0]) for v in vid])
            R[key] = {"videos": int(len(np.unique(vid)))}
            for nm, mask in (("all subjects", np.ones(len(vid), bool)), ("subjects 1,3,5,7", subj % 2 == 1), ("subjects 2,4,6,8", subj % 2 == 0)):
                if not mask.any():
                    continue
                r = numbers(D, mask); R[key][nm] = r; A = r["arms"]
                if nm == "all subjects" or key == "xy":
                    print(f"  {key:11s} {nm:17s} {r['frames']:6d} fr | GROSS (>0.2B from Kinect) %: all joints {pc(r['gross_all_joints'])} (MediaPipe {pc(r['gross_all_joints_mediapipe'])}) | "
                          f"wrists {pc(r['gross'][4])}/{pc(r['gross'][5])} (MP {pc(r['gross_mediapipe'][4])}/{pc(r['gross_mediapipe'][5])}) elbows {pc(r['gross'][2])}/{pc(r['gross'][3])} | "
                          f"wrist, ARM UP {pc(A['lwr']['gross_up'])}/{pc(A['rwr']['gross_up'])} (n {A['lwr']['n_up']}/{A['rwr']['n_up']}; MP {pc(A['lwr']['gross_up_mediapipe'])}/{pc(A['rwr']['gross_up_mediapipe'])}) "
                          f"arm down {pc(A['lwr']['gross_down'])}/{pc(A['rwr']['gross_down'])} | close (<=0.1B) wrists {pc(r['close'][4])}/{pc(r['close'][5])} (MP {pc(r['close_mediapipe'][4])}/{pc(r['close_mediapipe'][5])})", flush=True)
        x = R.get("xy", {}).get("all subjects")
        if x:
            for j in ("lwr", "rwr"):
                w = x["arms"][j]["gross_up_wrist_was"]
                if w:
                    print(f"     {j} gross with the arm up: our wrist was below the shoulder line in {pc(w['below_shoulder'])} %, on its own hip {pc(w['own_hip'])} %, on its own elbow {pc(w['own_elbow'])} %, on the other wrist {pc(w['other_wrist'])} %")
    out = Path(a.sessions[0]) / "ev36_position_eval.json"
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1); print("\nwritten", out)


if __name__ == "__main__":
    main()
