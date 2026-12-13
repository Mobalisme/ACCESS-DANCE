"""E-V32: online limb-length calibration for the E-V31 tracker (uses research_foundation/hpm/hpm_select.py).

    python ev32_limb_calib.py work/ev26_cand --sessions ../../data/live_sessions/rt_v01b_20261212
    python ev32_limb_calib.py work/ev26_cand --pseudo-tf            # no session files needed

No new inference and no training: reads the candidate dumps of ev26_cand_dump.py (utd_FD_seed*.npz).

Why: after E-V31 the remaining wrong wrists were looked at one by one (2026-12-12).  Two kinds:
  M1  the wrist sits on the OTHER hand (duplicate)
  M2  the wrist stays at its own hip while the arm is raised
In both the arm has to be longer than this person's arm, but the fixed cap of E-V26 (0.35 B, loose so that it fits any
body and framing) does not notice.  LimbCalibrator measures the person's upper arm and forearm from confident frames
while tracking (causal) and gives a tight cap.

What is compared (every candidate source: each seed, 3 seeds pooled):
  per-frame structure on modes, fixed cap            = the E-V30 baseline
  per-frame structure on modes, calibrated cap       = effect of the calibration alone
  tracker, fixed cap,       kappa in KAPPAS          = E-V31
  tracker, calibrated cap,  kappa in KAPPAS, length weight 1 and 3 (penalty per limb limited to 4 units)
  tracker, calibrated cap,  kappa in (1, 2, 4, 8) x beta in (5, 10)                                   (E-V32b)
      beta = penalty, while the wrists are together, for evidence of a wrist's OWN channel somewhere else (mass of its
      largest mode farther than 0.18 B).  Added after watching the live output: with kappa alone the wrists stayed glued
      for about half a second after a real clap; a hand that has left shows up as a clear own-channel mode elsewhere,
      while in a real contact that mass is small (median 0.01-0.05).  kappa keeps contacts, beta releases them.
Tried and NOT adopted, reported for the record at kappa 0 with the fixed cap:
  beta 10 alone  without kappa nothing holds a real contact, so it only removes contacts
  ghost 0.5 / 1  discount for a wrist at its own hip (E-V32c): pushes truly resting hands onto the other hand
Choice (same rule as E-V31, made on subjects 1,3,5,7 only): the highest left/right-correct among settings whose kept
contacts (MediaPipe reference AND Kinect reference) are not below the per-frame fixed-cap baseline of the same source.
Second view (added after the first run): wrists only - false-together, missed-together, their sum as 'wrist-pair state
wrong', and videos with wrists glued for 0.5 s or more; the setting with the fewest wrong wrist-pair states on the select
subjects is listed too (this is what the live engine uses as its default, see hpm_select.LIVE_DEFAULT).
REPORTED on subjects 2,4,6,8.  All UTD numbers are DEVELOPMENT evaluation: these subjects were used in E-V26..E-V31,
and the failure analysis that led to this experiment looked at both subject groups.
Metrics: see ev31_track_select.py.
Outputs: <dumps>/ev32/ev32.json, <dumps>/ev32/<source>__<variant>.npz (key 'pred', crop px, rows aligned with the dump).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "hpm"))
import ev26_select as S            # noqa: E402
import hpm_select as HS            # noqa: E402
import ev31_track_select as E31    # noqa: E402

B = S.B
KAPPAS = (0.0, 0.3, 0.5, 1.0, 2.0, 4.0)
STRUCTS = {"fixed cap": dict(wS=HS.STRUCT, limb=None),
           "calibrated cap": dict(wS=HS.STRUCT, limb={}),
           "calibrated cap, length x3": dict(wS=dict(HS.STRUCT, len=3, len_max=4), limb={})}


def fmt(r):
    return (f"side {r['side']:.4f} (wrists {r['side_per_joint'][4]:.3f}/{r['side_per_joint'][5]:.3f}) collapse {r['collapse_mp']:.3f} "
            f"contact {r['contact_mp']:.3f}/{r['contact_kin']:.3f} wrist-pair wrong {r['wrist_pair']['mp']['state_wrong']:.3f}/{r['wrist_pair']['kin']['state_wrong']:.3f}")


def wrist_pair(pred, ref, valid, mask, vid, frame):
    """Wrists only (added 2026-12-12 after looking at live output: the pooled 'collapse' number mixes four joint pairs and
    hides what the wrists do).  Per frame the pair is 'apart' (reference > 0.12 B) or 'together' (reference < 0.05 B):
      false_together   reference apart, predicted < 0.05 B        missed_together   reference together, predicted >= 0.10 B
      state_wrong      (false_together + missed_together) / frames that are apart or together   <- one number for the trade
      glued_videos     videos with a run of >= 8 consecutive false_together frames (0.5 s at 15 fps)"""
    v = mask & valid[:, 4] & valid[:, 5]
    rd = np.linalg.norm(ref[:, 4] - ref[:, 5], axis=-1) / B; pd = np.linalg.norm(pred[:, 4] - pred[:, 5], axis=-1) / B
    ap, tg = v & (rd > 0.12), v & (rd < 0.05)
    ft, mt = ap & (pd < 0.05), tg & (pd >= 0.10)
    glued = 0; nvid = 0
    for x in np.unique(vid[mask]):
        r = np.where(vid == x)[0]; r = r[np.argsort(frame[r])]; best = cur = 0; nvid += 1
        for q in ft[r]:
            cur = cur + 1 if q else 0; best = max(best, cur)
        glued += best >= 8
    n = max(1, int(ap.sum() + tg.sum()))
    return {"false_together": round(float(ft.sum() / max(1, ap.sum())), 4), "missed_together": round(float(mt.sum() / max(1, tg.sum())), 4),
            "state_wrong": round(float((ft.sum() + mt.sum()) / n), 4), "n_apart": int(ap.sum()), "n_together": int(tg.sum()),
            "glued_videos": int(glued), "videos": int(nvid)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dumps"); ap.add_argument("--sessions", default=None); ap.add_argument("--pseudo-tf", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[416, 417, 418])
    ap.add_argument("--sources", nargs="+", default=None, help="e.g. seed417 3seeds (default: every seed and the pooled seeds)")
    a = ap.parse_args()
    dumps = Path(a.dumps); out_dir = dumps / "ev32"; out_dir.mkdir(exist_ok=True)
    U = E31.load_utd(dumps, a.seeds)                 # dumps made with --box upper come back in whole-body-crop units
    d0 = next(iter(U.values())); vid = d0["video"].astype(str); fr = d0["frame"].astype(int); unit = d0.get("unit")
    if a.sessions and not a.pseudo_tf:
        import ev29_temporal_select as E29
        s, x0, ok = E29.transforms(d0, a.sessions); tf = "true (session files)"
    else:
        s, x0, ok = E31.pseudo_tf(d0); tf = "pseudo (MediaPipe torso anchored)"
    if not ok.all():
        s = np.where(ok, s, 1.0); x0 = np.where(ok[:, None], x0, 0.0)
    subj = np.array([int(v.split("_s")[1].split("_")[0]) for v in vid]); sel, rep = subj % 2 == 1, subj % 2 == 0
    res = {"experiment": "E-V32 online limb-length calibration", "transform": tf, "kappas": KAPPAS, "struct": HS.STRUCT, "track": HS.TRACK,
           "limb_defaults": dict(tau=0.5, tau_t=0.3, q=0.9, factor=1.15, warm=8, loose=0.35),
           "note": "UTD = development evaluation; choice on subjects 1,3,5,7, reported on 2,4,6,8", "sources": {}}
    if unit is not None:
        res["box"] = "upper (E-V33), median zoom %.2f" % float(np.median(unit))
    print(f"== UTD rows {len(s)}, transform {tf} ok {ok.mean():.3f}, select {sel.sum()} report {rep.sum()}"
          + ("" if unit is None else f", ZOOMED crops (upper-body box), median zoom {np.median(unit):.2f}"), flush=True)
    kin0 = np.nan_to_num(d0["kin"]); kv0 = np.isfinite(d0["kin"]).all(-1)

    def one(pred, mask):
        r = E31.eval_utd(pred, d0, mask)
        r["wrist_pair"] = {"mp": wrist_pair(pred, d0["mp"], d0["mpv"], mask, vid, fr), "kin": wrist_pair(pred, kin0, kv0, mask, vid, fr)}
        return r
    both = lambda pred: {"select": one(pred, sel), "report": one(pred, rep)}
    for name, cs, ps in E31.sources(U, flip_too=False):
        if a.sources and name not in a.sources:
            continue
        t0 = time.time(); mc, mm = E31.modes_of(cs, ps, unit); R = res["sources"].setdefault(name, {}); preds = {}
        cu, cf = HS.limb_caps(mc, mm, vid, fr)
        act = cf < 0.349 * B
        R["calibration"] = {"frames_with_calibrated_cap": round(float(act.mean()), 3), "median_cap_forearm_B": round(float(np.median(cf[act]) / B), 3),
                            "median_cap_upper_arm_B": round(float(np.median(cu[act]) / B), 3)}
        print(f"-- {name}: calibrated cap active in {act.mean():.2f} of frames, forearm cap {np.median(cf[act]) / B:.3f} B, upper arm {np.median(cu[act]) / B:.3f} B", flush=True)
        R["per-frame, fixed cap"] = both(HS.decode_modes(mc, mm)); base = R["per-frame, fixed cap"]["select"]
        R["per-frame, calibrated cap"] = both(HS.decode_modes(mc, mm, cap_u=cu, cap_f=cf))
        for k_ in ("per-frame, fixed cap", "per-frame, calibrated cap"):
            print(f"  {k_:44s} SELECT {fmt(R[k_]['select'])} | REPORT {fmt(R[k_]['report'])}", flush=True)
        for sn, sk in STRUCTS.items():
            prep = HS.prepare(mc, mm, vid, fr, sk["wS"], 32, 5, sk["limb"])
            for kap in KAPPAS:
                key = f"tracker, {sn}, kappa {kap}"
                pred, _ = HS.run_track(prep, mc, mm, s, x0, vid, fr, kappa=kap); preds[key] = pred; R[key] = both(pred)
                print(f"  {key:44s} SELECT {fmt(R[key]['select'])} | REPORT {fmt(R[key]['report'])}", flush=True)
        prep = HS.prepare(mc, mm, vid, fr, HS.STRUCT, 32, 5, {})
        for kap in (1.0, 2.0, 4.0, 8.0):
            for beta in (5.0, 10.0):
                key = f"tracker, calibrated cap, kappa {kap}, beta {beta}"
                pred, _ = HS.run_track(prep, mc, mm, s, x0, vid, fr, kappa=kap, beta=beta); preds[key] = pred; R[key] = both(pred)
                print(f"  {key:44s} SELECT {fmt(R[key]['select'])} | REPORT {fmt(R[key]['report'])}", flush=True)
        prep = HS.prepare(mc, mm, vid, fr)
        for key, kw in (("NOT adopted: beta 10 alone (fixed cap, kappa 0)", dict(beta=10.0)),):
            pred, _ = HS.run_track(prep, mc, mm, s, x0, vid, fr, kappa=0.0, **kw); R[key] = both(pred)
            print(f"  {key:44s} SELECT {fmt(R[key]['select'])} | REPORT {fmt(R[key]['report'])}", flush=True)
        for g in (0.5, 1.0):
            key = f"NOT adopted: hip ghost {g} (fixed cap, kappa 0)"
            pred, _ = HS.select_track(mc, mm, s, x0, vid, fr, kappa=0.0, ghost=dict(gamma=g)); R[key] = both(pred)
            print(f"  {key:44s} SELECT {fmt(R[key]['select'])} | REPORT {fmt(R[key]['report'])}", flush=True)
        # ---- choice on the select subjects
        trk = [k_ for k_ in R if k_.startswith("tracker")]
        okc = [k_ for k_ in trk if R[k_]["select"]["contact_mp"] >= base["contact_mp"] and R[k_]["select"]["contact_kin"] >= base["contact_kin"]]
        chosen = max(okc, key=lambda k_: R[k_]["select"]["side"]) if okc else None
        best_side = max(trk, key=lambda k_: R[k_]["select"]["side"])
        # second rule (added after the first run, see EXPERIMENTS E-V32): fewest wrong wrist-pair states on select (mean of both references)
        pair_err = lambda k_: 0.5 * (R[k_]["select"]["wrist_pair"]["mp"]["state_wrong"] + R[k_]["select"]["wrist_pair"]["kin"]["state_wrong"])
        best_pair = min(trk, key=pair_err)
        R["chosen (contacts kept >= per-frame baseline on select)"] = chosen; R["best left/right on select (contacts ignored)"] = best_side
        R["fewest wrong wrist-pair states on select"] = best_pair
        for k_ in trk:
            if ("calibrated cap, kappa" in k_ and "length" not in k_) or k_ == best_pair:
                w = R[k_]["report"]["wrist_pair"]
                print(f"     wrists on REPORT, {k_}: false-together {w['mp']['false_together']:.3f} missed-together {w['mp']['missed_together']:.3f} "
                      f"state wrong {w['mp']['state_wrong']:.3f} glued videos {w['mp']['glued_videos']}/{w['mp']['videos']} (MediaPipe ref) | "
                      f"{w['kin']['false_together']:.3f} {w['kin']['missed_together']:.3f} {w['kin']['state_wrong']:.3f} {w['kin']['glued_videos']} (Kinect ref)", flush=True)
        for tag, k_ in (("CHOSEN", chosen), ("BEST SIDE", best_side), ("FEWEST WRONG WRIST-PAIR STATES", best_pair)):
            if k_:
                r = R[k_]["report"]; b = R["per-frame, fixed cap"]["report"]
                print(f"  => {tag}: {k_}\n     REPORT {fmt(r)}   [per-frame baseline: {fmt(b)}]\n     targets on REPORT: side >= 0.98 {'yes' if r['side'] >= 0.98 else 'NO'} | "
                      f"collapse <= 0.02 {'yes' if r['collapse_mp'] <= 0.02 else 'NO'} | contacts >= baseline {'yes' if (r['contact_mp'] >= b['contact_mp'] and r['contact_kin'] >= b['contact_kin']) else 'NO'}", flush=True)
                np.savez_compressed(out_dir / f"{name}__{ {'CHOSEN': 'chosen', 'BEST SIDE': 'best_side'}.get(tag, 'best_pair') }.npz", pred=preds[k_], variant=np.array(k_))
        print(f"   ({time.time() - t0:.0f} s)", flush=True)
        json.dump(res, open(out_dir / "ev32.json", "w"), indent=1)
    print("written", out_dir)


if __name__ == "__main__":
    main()
