"""E-V37: do the fine-tuned checkpoints find raised arms on VIDEO?  UTD-MHAD take 1 (development data), Kinect reference.

    python ev37_utd_eval.py --sessions ../../data/live_sessions/rt_v01b_20261212 --ft work/ev37_ft ^
        --reuse orig=work/ev26_cand/utd_FD_seed417.npz --ckpt ctrl=work/ev37_ft/ckpt/FD_seed417_ctrl/final.pt up25=... up50=...

For every checkpoint: candidates of all 216 take-1 videos (same crops as the live engine, ev26_cand_dump.dump_utd), then
    top1    the strongest site per joint
    track   the live default: tracker with online limb calibration, kappa 4, beta 10 (hpm_select.LIVE_DEFAULT) - NOT re-tuned
Numbers (subjects 1,3,5,7 = SELECT, 2,4,6,8 = REPORT):
    side / collapse / contact kept   as in E-V31 / E-V32 (ev31_track_select.eval_utd)
    gross                            joint more than 0.2 B from the Kinect joint (ev36_position_eval.numbers); wrists also
                                     split into arm up (Kinect wrist above its shoulder) and arm down; MediaPipe as yardstick
    any16 (arm up)                   one of the 16 wrist candidates within 0.1 B of the Kinect wrist: is the evidence there?
RULE, fixed before the run.  On the SELECT subjects with 'track', a fine-tuned variant replaces the original only if
    (a) it has the lowest mean of the left and right 'wrist gross, arm up' among the variants, and that mean is lower than
        the original's,
    (b) left/right-correct (side) >= original - 0.002,
    (c) gross over all joints <= original,
    (d) COCO dev PCK@0.1 >= original - 0.01   (read from <ft>/protocol_<variant>.json),
    (e) contact kept (MediaPipe reference and Kinect reference) >= original - 0.05 each.
Otherwise the original stays.  The REPORT subjects are printed for the chosen one; they do not enter the choice.
Take 1 was used for development all along: these are development numbers.  A chosen variant still has to be confirmed
end to end on a take that was never used (take 3), original and variant side by side.
Kinect is a depth-sensor estimate, MediaPipe is an estimate: neither is ground truth.
Output: <ft>/utd/utd_<name>.npz (candidates), <ft>/utd/ev37_utd_eval.json.
"""
import argparse, json, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "hpm")); sys.path.insert(0, str(HERE.parent))
import ev26_select as S              # noqa: E402
import hpm_select as HS              # noqa: E402
import ev31_track_select as E31      # noqa: E402
import ev29_temporal_select as E29   # noqa: E402
import ev36_position_eval as E36     # noqa: E402

B = S.B


def pairs(items):
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"expected name=path, got {it}")
        k, v = it.split("=", 1); out[k] = v
    return out


def numbers(pred, d, mask):
    r = E31.eval_utd(pred, d, mask)
    p = E36.numbers(dict(kin=d["kin"], mp=d["mp"], mpv=d["mpv"], pred=pred), mask)
    A = p["arms"]
    return {"side": r["side"], "side_wrists": r["side_per_joint"][4:6], "collapse": r["collapse_mp"],
            "contact_mp": r["contact_mp"], "contact_kin": r["contact_kin"],
            "gross_all": p["gross_all_joints"], "gross_all_mediapipe": p["gross_all_joints_mediapipe"],
            "gross_wrists": p["gross"][4:6], "gross_elbows": p["gross"][2:4],
            "gross_up": [A["lwr"]["gross_up"], A["rwr"]["gross_up"]], "gross_up_mediapipe": [A["lwr"]["gross_up_mediapipe"], A["rwr"]["gross_up_mediapipe"]],
            "gross_down": [A["lwr"]["gross_down"], A["rwr"]["gross_down"]], "n_up": [A["lwr"]["n_up"], A["rwr"]["n_up"]],
            "close_wrists": p["close"][4:6]}


def any16_up(d, mask):
    k = d["kin"].astype(float); kv = np.isfinite(k).all(-1); out = []
    for j in (4, 5):
        up = mask & kv[:, j] & kv[:, j - 4] & (k[:, j, 1] < k[:, j - 4, 1])
        dist = np.linalg.norm(d["cand"][up, j].astype(float) - k[up, j][:, None], axis=-1) / B
        out.append(round(float((dist.min(1) <= 0.1).mean()), 4) if up.any() else None)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", default="", help="take-1 sessions (rt_v01b_20261212): person boxes and the crop transform")
    ap.add_argument("--pseudo-tf", action="store_true", help="no session files: crop transform from the MediaPipe torso (ev31 pseudo_tf); dumps must exist")
    ap.add_argument("--ft", required=True, help="output folder of ev37_finetune.py")
    ap.add_argument("--ckpt", nargs="*", default=[], help="name=checkpoint (candidates are dumped if <ft>/utd/utd_<name>.npz is missing)")
    ap.add_argument("--reuse", nargs="*", default=[], help="name=existing dump of ev26_cand_dump.py (e.g. the original model)")
    ap.add_argument("--original", default="orig"); ap.add_argument("--kind", default="FD")
    ap.add_argument("--videos", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "RGB" / "RGB"))
    ap.add_argument("--skeleton", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "Skeleton"))
    a = ap.parse_args()
    if not a.sessions and not a.pseudo_tf:
        raise SystemExit("--sessions is needed (or --pseudo-tf with existing dumps)")
    ft = Path(a.ft); out = ft / "utd"; out.mkdir(parents=True, exist_ok=True)
    dumps = {k: Path(v) for k, v in pairs(a.reuse).items()}
    for name, ck in pairs(a.ckpt).items():
        f = out / f"utd_{name}.npz"; dumps[name] = f
        if f.exists():
            print("exists, skip dump", f); continue
        if not Path(ck).is_file():
            print(f"checkpoint missing, {name} left out: {ck}"); dumps.pop(name); continue
        import torch
        import ev26_cand_dump as CD
        import lr_diagnose as L
        device = "cuda" if torch.cuda.is_available() else "cpu"
        net = L.load_net(ck, a.kind, device)
        print(f"== candidates for {name} ({ck}) on {device}", flush=True)
        import contextlib

        class Thin:                                    # dump_utd prints one line per video: show every 36th
            n = 0
            def write(self, t):
                if t.strip():
                    Thin.n += 1
                    if Thin.n % 36 == 0:
                        sys.__stdout__.write(f"   {Thin.n} videos\n"); sys.__stdout__.flush()
            def flush(self):
                pass
        Thin.n = 0
        with contextlib.redirect_stdout(Thin()):
            d = CD.dump_utd(SimpleNamespace(src=a.sessions, skeleton=a.skeleton, videos=a.videos, box="full"), net, device, 0)
        d.pop("unit", None)
        np.savez_compressed(f, **d); print("saved", f, flush=True)
    if a.original not in dumps or not dumps[a.original].is_file():
        raise SystemExit(f"the original model's dump is needed (--reuse {a.original}=...)")
    res = {"experiment": "E-V37 UTD take 1 (development)", "selection": {"top1": "strongest site", "track": dict(HS.LIVE_DEFAULT, note="hpm_select.LIVE_DEFAULT, not re-tuned")},
           "rule": "see the module docstring", "models": {}}
    ref = None
    for name, f in dumps.items():
        d = dict(np.load(f, allow_pickle=False)); d.pop("unit", None)
        vid = d["video"].astype(str); fr = d["frame"].astype(int)
        if ref is None:
            ref = (vid, fr)
        elif len(vid) != len(ref[0]) or not (np.array_equal(vid, ref[0]) and np.array_equal(fr, ref[1])):
            print(f"{name}: rows differ from the first dump - left out"); continue
        s, x0, ok = E31.pseudo_tf(d) if a.pseudo_tf else E29.transforms(d, a.sessions)
        if not ok.all():
            s = np.where(ok, s, 1.0); x0 = np.where(ok[:, None], x0, 0.0)
        subj = np.array([int(v.split("_s")[1].split("_")[0]) for v in vid]); sel, rep = subj % 2 == 1, subj % 2 == 0
        mc, mm = E31.modes_of([d["cand"]], [d["prob"]])
        kw = HS.LIVE_DEFAULT
        prep = HS.prepare(mc, mm, vid, fr, HS.STRUCT, kw["Q"], 5, kw["limb"])
        track, _ = HS.run_track(prep, mc, mm, s, x0, vid, fr, kappa=kw["kappa"], beta=kw["beta"])
        preds = {"top1": d["cand"][:, :, 0].astype(np.float32), "track": track}
        R = res["models"][name] = {"dump": str(f), "rows": int(len(vid))}
        for pn, pred in preds.items():
            R[pn] = {"select": numbers(pred, d, sel), "report": numbers(pred, d, rep)}
        R["any16_arm_up"] = {"select": any16_up(d, sel), "report": any16_up(d, rep)}
        np.savez_compressed(out / f"pred_{name}.npz", top1=preds["top1"], track=track)
        pj = ft / f"protocol_{name}.json"
        if pj.is_file():
            pr = json.load(open(pj, encoding="utf-8")); R["coco_dev_pck01"] = pr["after"]["coco_dev"]["pck01"]; R["coco_dev_pck01_before"] = pr["before"]["coco_dev"]["pck01"]
        print(f"   done {name}", flush=True)
    M = res["models"]; o = M[a.original]
    pc = lambda v: "  n/a" if v is None else f"{v * 100:5.1f}"
    for grp in ("select", "report"):
        print(f"\n== UTD take 1, subjects {'1,3,5,7 (SELECT)' if grp == 'select' else '2,4,6,8 (REPORT)'}   (% ; gross = more than 0.2 B from the Kinect joint)")
        print(f"   {'model':6s} {'pick':5s} | {'side':>6s} {'coll.':>5s} contact MP/Kin | gross all  wrists L/R  elbows L/R | wrist gross ARM UP L/R (n)        arm down L/R | any16 arm up L/R")
        for name, R in M.items():
            for pn in ("top1", "track"):
                x = R[pn][grp]
                print(f"   {name:6s} {pn:5s} | {x['side'] * 100:6.2f} {pc(x['collapse'])}   {pc(x['contact_mp'])} {pc(x['contact_kin'])}  |   {pc(x['gross_all'])}  {pc(x['gross_wrists'][0])} {pc(x['gross_wrists'][1])}  {pc(x['gross_elbows'][0])} {pc(x['gross_elbows'][1])} |"
                      f"   {pc(x['gross_up'][0])} {pc(x['gross_up'][1])} ({x['n_up'][0]}/{x['n_up'][1]})   {pc(x['gross_down'][0])} {pc(x['gross_down'][1])} |  {pc(R['any16_arm_up'][grp][0])} {pc(R['any16_arm_up'][grp][1])}")
        x = o["track"][grp]
        print(f"   MediaPipe (yardstick): gross all {pc(x['gross_all_mediapipe'])}, wrist gross arm up {pc(x['gross_up_mediapipe'][0])} {pc(x['gross_up_mediapipe'][1])}")
    # the rule
    up = lambda R: float(np.mean([v for v in R["track"]["select"]["gross_up"] if v is not None]))
    base = o["track"]["select"]; ok_ = {}
    for name, R in M.items():
        if name == a.original:
            continue
        x = R["track"]["select"]
        cond = {"a_lower_arm_up_gross": up(R) < up(o), "b_side": x["side"] >= base["side"] - 0.002, "c_gross_all": x["gross_all"] <= base["gross_all"],
                "d_coco_dev": ("coco_dev_pck01" in R) and R["coco_dev_pck01"] >= R["coco_dev_pck01_before"] - 0.01,
                "e_contact": x["contact_mp"] >= base["contact_mp"] - 0.05 and x["contact_kin"] >= base["contact_kin"] - 0.05}
        R["rule"] = dict(cond, arm_up_gross_mean=round(up(R), 4)); ok_[name] = all(cond.values())
        print(f"   rule {name}: arm-up wrist gross {up(R) * 100:.1f} % (original {up(o) * 100:.1f} %) | " + "  ".join(f"{k} {'yes' if v else 'NO'}" for k, v in cond.items()))
    cands = [n for n, v in ok_.items() if v]
    chosen = min(cands, key=lambda n: up(M[n])) if cands else None
    res["chosen"] = chosen
    print(f"\n=> CHOSEN by the rule: {chosen if chosen else 'none - the original stays'}")
    if chosen:
        x, b = M[chosen]["track"]["report"], o["track"]["report"]
        print(f"   REPORT subjects, track: wrist gross arm up {pc(b['gross_up'][0])}/{pc(b['gross_up'][1])} -> {pc(x['gross_up'][0])}/{pc(x['gross_up'][1])} %, gross all joints {pc(b['gross_all'])} -> {pc(x['gross_all'])} %, "
              f"side {b['side'] * 100:.2f} -> {x['side'] * 100:.2f} %, collapse {pc(b['collapse'])} -> {pc(x['collapse'])} %, contact {pc(b['contact_mp'])}/{pc(b['contact_kin'])} -> {pc(x['contact_mp'])}/{pc(x['contact_kin'])} %")
        print("   (development data; confirm on take 3 with the live engine before using it)")
    json.dump(res, open(out / "ev37_utd_eval.json", "w", encoding="utf-8"), indent=1, default=float)
    print("written", out / "ev37_utd_eval.json")


if __name__ == "__main__":
    main()
