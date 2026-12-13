"""E-V38 stage 2: is a model trained longer on all images better on VIDEO than the stage-1 choice?  UTD-MHAD take 1 (development).

    python ev38b_utd_eval.py --sessions ../../data/live_sessions/rt_v01b_20261212 --stage1 work/ev38 --out work/ev38b ^
        --ckpt S1=work/ev38b/ckpt/S1 [S2=...]            (--base A: default = the model chosen in stage 1)

The same measurement as stage 1 (ev38_utd_eval.py): candidates of all 216 take-1 videos on the crops of the live engine,
'top1' and 'track' (hpm_select.LIVE_DEFAULT, NOT re-tuned), numbers against Kinect, MediaPipe as yardstick.  The dumps
of orig, up25 and the stage-1 model are reused from <stage1>/utd (their paths are read from its ev38_utd_eval.json).

RULE, fixed before the stage-2 run (2026-12-13).  W = the stage-1 model (--base).  On the SELECT subjects (1,3,5,7) with
'track' a stage-2 model S replaces W only if
    (a) gross over all 8 joints is at least 0.15 points lower than W's,
    (b) left/right-correct (side) >= W - 0.002,
    (c) wrist gross with the arm up (mean of left and right) <= W + 0.005,
    (d) contact kept (MediaPipe reference and Kinect reference) >= W - 0.05 each,
    (e) false collapse <= max(0.02, W),
    (f) on the COCO people held out in BOTH stages ('select' of the protocol files: the same 4,994 people, human labels)
        PCK@0.1 is at least 0.01 higher than W's,
    (g) COCO dev PCK@0.1 >= W - 0.01 and UIW dev PCK@0.1 >= W - 0.02.
Why 0.15 and not the 0.3 points of stage 1: W is already at about 1.6 %, and (f) adds a large held-out set that does
not depend on the UTD subjects.  Among the eligible models the lowest gross wins; another eligible model within 0.1
points with fewer parameters is preferred.  Otherwise W stays.  The REPORT subjects (2,4,6,8) are printed, they do not
enter the choice.  Take 1 is development data: the chosen model still has to be confirmed end to end with the live
engine on a take that was not used for any choice.  Kinect and MediaPipe are estimates, not ground truth.
Output: <out>/utd/utd_<name>.npz, <out>/utd/pred_<name>.npz, <out>/utd/ev38b_utd_eval.json.  Nothing of stage 1 is changed.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "hpm")); sys.path.insert(0, str(HERE.parent))
import hpm_select as HS              # noqa: E402
import ev31_track_select as E31      # noqa: E402
import ev29_temporal_select as E29   # noqa: E402
import ev37_utd_eval as E37U         # noqa: E402  (numbers, any16_up, pairs)
import ev38_utd_eval as E38U         # noqa: E402  (dump: the stage-1 code, unchanged)

RULE = dict(gross_gain=0.0015, side_tol=0.002, arm_up_tol=0.005, contact_tol=0.05, collapse_cap=0.02, heldout_gain=0.01,
            coco_dev_tol=0.01, uiw_dev_tol=0.02, smaller_within=0.001)


def protocol(folder, name):
    p = Path(folder) / f"protocol_{name}.json"
    if not p.is_file():
        return {}
    pr = json.loads(p.read_text(encoding="utf-8"))
    af = pr["after"]
    return dict(parameters=pr.get("parameters", 56932), heldout_pck01=af.get("select", {}).get("pck01"), heldout_people=af.get("select", {}).get("people"),
                coco_dev_pck01=af.get("coco_dev", {}).get("pck01"), uiw_dev_pck01=af.get("uiw_dev", {}).get("pck01"),
                steps=pr["run"].get("steps"), images=pr["run"].get("images"), aug=pr["run"].get("aug"), training_people=pr.get("training_people"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", default="", help="take-1 sessions (rt_v01b_20261212): person boxes and the crop transform")
    ap.add_argument("--pseudo-tf", action="store_true", help="self-test without session files; dumps must exist")
    ap.add_argument("--stage1", default=str(HERE / "work" / "ev38"), help="stage-1 folder (protocol_*.json, utd/ev38_utd_eval.json)")
    ap.add_argument("--out", required=True, help="stage-2 folder (output of ev38b_train.py)")
    ap.add_argument("--base", default="", help="stage-1 model to beat (default: the one chosen in stage 1)")
    ap.add_argument("--ckpt", nargs="*", default=[], help="name=checkpoint folder of a stage-2 model (final.pt + arch.json)")
    ap.add_argument("--kind", default="FD")
    ap.add_argument("--videos", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "RGB" / "RGB"))
    ap.add_argument("--skeleton", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "Skeleton"))
    a = ap.parse_args()
    if not a.sessions and not a.pseudo_tf:
        raise SystemExit("--sessions is needed")
    s1 = Path(a.stage1)
    f1 = s1 / "utd" / "ev38_utd_eval.json"
    if not f1.is_file():
        raise SystemExit(f"stage-1 table not found: {f1}")
    one = json.loads(f1.read_text(encoding="utf-8"))
    base = a.base or one.get("chosen")
    if not base or base not in one["models"]:
        raise SystemExit(f"no stage-1 model to compare with (--base); models in {f1}: {list(one['models'])}, chosen: {one.get('chosen')}")
    out = Path(a.out) / "utd"; out.mkdir(parents=True, exist_ok=True)
    folders = E37U.pairs(a.ckpt)
    if base in folders or {"orig", "up25"} & set(folders):
        raise SystemExit("a stage-2 model needs a name of its own (not orig, up25 or the stage-1 name)")
    dumps, kinds, info = {}, {}, {}
    for name in ("orig", "up25", base):
        if name in one["models"]:
            f = Path(one["models"][name]["dump"])
            dumps[name] = f if f.is_absolute() or f.is_file() else HERE / f
            kinds[name] = one["models"][name].get("kind", "FD")
            info[name] = protocol(s1, name)
    for name, folder in folders.items():
        f = E38U.dump(name, folder, a, out)
        if f is not None:
            dumps[name] = f
            meta = out / f"utd_{name}.json"
            kinds[name] = json.loads(meta.read_text(encoding="utf-8"))["kind"] if meta.is_file() else a.kind
            info[name] = protocol(a.out, name)
    res = {"experiment": "E-V38 stage 2, UTD take 1 (development)", "base": base, "rule": dict(RULE, text="see the module docstring"),
           "selection": {"top1": "strongest site", "track": dict(HS.LIVE_DEFAULT, note="hpm_select.LIVE_DEFAULT, not re-tuned")}, "models": {}}
    ref = None
    for name, f in dumps.items():
        if not Path(f).is_file():
            print(f"{name}: dump not found - left out ({f})"); continue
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
        R = res["models"][name] = {"dump": str(f), "rows": int(len(vid)), "kind": kinds[name]}
        for pn, pred in preds.items():
            R[pn] = {"select": E37U.numbers(pred, d, sel), "report": E37U.numbers(pred, d, rep)}
        R["any16_arm_up"] = {"select": E37U.any16_up(d, sel), "report": E37U.any16_up(d, rep)}
        R.update(info.get(name, {}))
        R.setdefault("parameters", 56932)
        if name in folders:
            np.savez_compressed(out / f"pred_{name}.npz", top1=preds["top1"], track=track)
        print(f"   done {name}", flush=True)
    M = res["models"]
    if base not in M:
        raise SystemExit(f"the stage-1 model {base} could not be evaluated")
    pc = lambda v: "  n/a" if v is None else f"{v * 100:5.1f}"
    p3 = lambda v: " n/a " if v is None else f"{v:.3f}"
    up = lambda R, g="select": float(np.mean([v for v in R["track"][g]["gross_up"] if v is not None]))
    print("\n== still images, human labels (PCK@0.1): the COCO people held out in both stages | COCO dev | UIW dev | training")
    for name, R in M.items():
        if name in folders or name == base:
            print(f"   {name:8s} {R['kind']:10s} held out {p3(R.get('heldout_pck01'))} (n {R.get('heldout_people')}) | COCO dev {p3(R.get('coco_dev_pck01'))} | UIW dev {p3(R.get('uiw_dev_pck01'))} | "
                  f"{R.get('training_people')} people, {R.get('steps')} steps, aug {R.get('aug')}, {R['parameters']:,} parameters")
    for grp in ("select", "report"):
        print(f"\n== UTD take 1, subjects {'1,3,5,7 (SELECT)' if grp == 'select' else '2,4,6,8 (REPORT)'}   (% ; gross = more than 0.2 B from the Kinect joint)")
        print(f"   {'model':8s} {'kind':10s} {'pick':5s} | {'side':>6s} {'coll.':>5s} contact MP/Kin | gross all  wrists L/R   elbows L/R | wrist gross ARM UP L/R    arm down L/R | any16 up L/R | close wrists L/R")
        for name, R in M.items():
            for pn in ("top1", "track"):
                x = R[pn][grp]
                print(f"   {name:8s} {R['kind']:10s} {pn:5s} | {x['side'] * 100:6.2f} {pc(x['collapse'])}   {pc(x['contact_mp'])} {pc(x['contact_kin'])}  |  {x['gross_all'] * 100:5.2f}  "
                      f"{pc(x['gross_wrists'][0])} {pc(x['gross_wrists'][1])}  {pc(x['gross_elbows'][0])} {pc(x['gross_elbows'][1])} |   {pc(x['gross_up'][0])} {pc(x['gross_up'][1])}"
                      f"          {pc(x['gross_down'][0])} {pc(x['gross_down'][1])} |  {pc(R['any16_arm_up'][grp][0])} {pc(R['any16_arm_up'][grp][1])} |  "
                      f"{pc(x['close_wrists'][0])} {pc(x['close_wrists'][1])}")
        x = M[base]["track"][grp]
        print(f"   MediaPipe (yardstick): gross all {x['gross_all_mediapipe'] * 100:5.2f}, wrist gross arm up {pc(x['gross_up_mediapipe'][0])} {pc(x['gross_up_mediapipe'][1])}")
    # ---- the stage-2 rule
    W = M[base]; b = W["track"]["select"]; ok_ = {}
    ge = lambda x, y, tol: x is not None and y is not None and x >= y - tol
    print(f"\n== stage-2 rule (SELECT subjects, track; to beat: {base} with gross all {b['gross_all'] * 100:.2f} %, side {b['side'] * 100:.2f} %, arm-up wrist gross {up(W) * 100:.1f} %, "
          f"held-out COCO {p3(W.get('heldout_pck01'))}, COCO dev {p3(W.get('coco_dev_pck01'))}, UIW dev {p3(W.get('uiw_dev_pck01'))})")
    for name in folders:
        if name not in M:
            continue
        R = M[name]; x = R["track"]["select"]
        same_people = R.get("heldout_people") is not None and R.get("heldout_people") == W.get("heldout_people")
        cond = {"a_gross_all_0.15_lower": x["gross_all"] <= b["gross_all"] - RULE["gross_gain"],
                "b_side": x["side"] >= b["side"] - RULE["side_tol"],
                "c_arm_up": up(R) <= up(W) + RULE["arm_up_tol"],
                "d_contact": ge(x["contact_mp"], b["contact_mp"], RULE["contact_tol"]) and ge(x["contact_kin"], b["contact_kin"], RULE["contact_tol"]),
                "e_collapse": x["collapse"] is not None and x["collapse"] <= max(RULE["collapse_cap"], b["collapse"] or 0.0),
                "f_heldout_coco_0.01_higher": same_people and ge(R.get("heldout_pck01"), W.get("heldout_pck01"), -RULE["heldout_gain"]),
                "g_dev_sets": ge(R.get("coco_dev_pck01"), W.get("coco_dev_pck01"), RULE["coco_dev_tol"])
                              and (W.get("uiw_dev_pck01") is None or ge(R.get("uiw_dev_pck01"), W.get("uiw_dev_pck01"), RULE["uiw_dev_tol"]))}
        cond = {k: bool(v) for k, v in cond.items()}
        R["rule"] = dict(cond, arm_up_gross_mean=round(up(R), 4), heldout_same_people=bool(same_people)); ok_[name] = all(cond.values())
        print(f"   {name:8s} gross all {x['gross_all'] * 100:.2f} %  side {x['side'] * 100:.2f} %  arm up {up(R) * 100:5.1f} %  held-out COCO {p3(R.get('heldout_pck01'))}  COCO dev {p3(R.get('coco_dev_pck01'))}  "
              f"UIW dev {p3(R.get('uiw_dev_pck01'))} | " + "  ".join(f"{k[0]} {'yes' if v else 'NO'}" for k, v in cond.items()) + f"   -> {'eligible' if ok_[name] else 'not eligible'}")
        if not same_people:
            print(f"            (f) cannot be judged: held-out people differ ({R.get('heldout_people')} against {W.get('heldout_people')})")
    cands = [n for n, v in ok_.items() if v]
    chosen = None
    if cands:
        best = min(cands, key=lambda n: M[n]["track"]["select"]["gross_all"])
        near = [n for n in cands if M[n]["track"]["select"]["gross_all"] <= M[best]["track"]["select"]["gross_all"] + RULE["smaller_within"]]
        chosen = min(near, key=lambda n: (M[n]["parameters"], M[n]["track"]["select"]["gross_all"]))
    res["chosen"] = chosen
    print(f"\n=> stage 2: {'CHOSEN by the rule: ' + chosen if chosen else f'no stage-2 model passes - {base} stays'}")
    if chosen:
        x, y = M[chosen]["track"]["report"], W["track"]["report"]
        print(f"   REPORT subjects, track ({base} -> {chosen}): gross all joints {y['gross_all'] * 100:.2f} -> {x['gross_all'] * 100:.2f} %, "
              f"wrists {pc(y['gross_wrists'][0])}/{pc(y['gross_wrists'][1])} -> {pc(x['gross_wrists'][0])}/{pc(x['gross_wrists'][1])} %, arm up {pc(y['gross_up'][0])}/{pc(y['gross_up'][1])} -> "
              f"{pc(x['gross_up'][0])}/{pc(x['gross_up'][1])} %, side {y['side'] * 100:.2f} -> {x['side'] * 100:.2f} %, collapse {pc(y['collapse'])} -> {pc(x['collapse'])} %, "
              f"contact {pc(y['contact_mp'])}/{pc(y['contact_kin'])} -> {pc(x['contact_mp'])}/{pc(x['contact_kin'])}")
        print("   (development data; confirm end to end with the live engine on a take that was not used for any choice)")
    json.dump(res, open(out / "ev38b_utd_eval.json", "w", encoding="utf-8"), indent=1, default=float)
    print("written", out / "ev38b_utd_eval.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
