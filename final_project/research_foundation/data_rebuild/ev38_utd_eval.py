"""E-V38: which newly trained model is better on VIDEO?  UTD-MHAD take 1 (development data), Kinect reference.

    python ev38_utd_eval.py --sessions ../../data/live_sessions/rt_v01b_20261212 --out work/ev38 ^
        --reuse orig=work/ev26_cand/utd_FD_seed417.npz up25=work/ev37_ft/utd/utd_up25.npz ^
        --ckpt A=work/ev38/ckpt/A B=work/ev38/ckpt/B ...

Same measurement as E-V37 (ev37_utd_eval.py): candidates of all 216 take-1 videos on the crops of the live engine, then
'top1' and 'track' (hpm_select.LIVE_DEFAULT, NOT re-tuned), numbers against Kinect (side, collapse, contact kept, gross
= more than 0.2 B away, wrists with the arm up / down, any16), MediaPipe as yardstick.  Each checkpoint folder carries
arch.json with its 'kind' (width / depth / context), written by ev38_train.py.

RULE, fixed before the run.  Baseline = --baseline (default up25, the E-V37 model confirmed on take 3).  On the SELECT
subjects (1,3,5,7) with 'track' a new model is eligible only if
    (a) gross over all 8 joints is at least 0.3 points lower than the baseline's,
    (b) left/right-correct (side) >= baseline - 0.002,
    (c) wrist gross with the arm up (mean of left and right) <= baseline,
    (d) contact kept (MediaPipe reference and Kinect reference) >= baseline - 0.05 each,
    (e) false collapse <= max(0.02, baseline),
    (f) COCO dev PCK@0.1 >= baseline's - 0.01 (protocol files).
Among the eligible models the one with the lowest gross over all joints is chosen; if another eligible model is within
0.2 points of it and has fewer parameters, the smaller one is chosen.  Otherwise the baseline stays.
The REPORT subjects (2,4,6,8) are printed for the chosen model; they do not enter the choice.
Take 1 is development data.  A chosen model still has to be confirmed end to end with the live engine on a take that was
not used for this choice, baseline and new model side by side (rt_batch --hpm-kind <kind>).  Kinect and MediaPipe are
estimates, not ground truth.
Output: <out>/utd/utd_<name>.npz (candidates), <out>/utd/pred_<name>.npz, <out>/utd/ev38_utd_eval.json.
"""
import argparse, contextlib, json, sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "hpm")); sys.path.insert(0, str(HERE.parent))
import hpm_select as HS              # noqa: E402
import ev31_track_select as E31      # noqa: E402
import ev29_temporal_select as E29   # noqa: E402
import ev37_utd_eval as E37U         # noqa: E402  (numbers, any16_up, pairs: the same code as E-V37)


def dump(name, folder, a, out):
    f = out / f"utd_{name}.npz"
    if f.exists():
        print("exists, skip dump", f)
        return f
    folder = Path(folder)
    ck = folder / "final.pt" if folder.is_dir() else folder
    arch = ck.parent / "arch.json"
    kind = json.loads(arch.read_text(encoding="utf-8"))["kind"] if arch.is_file() else a.kind
    if not ck.is_file():
        print(f"checkpoint missing, {name} left out: {ck}")
        return None
    import torch
    import ev26_cand_dump as CD
    import lr_diagnose as L
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = L.load_net(ck, kind, device)
    print(f"== candidates for {name}: {kind} ({ck}) on {device}", flush=True)

    class Thin:                                    # dump_utd prints one line per video: show every 36th
        n = 0
        def write(self, t):
            if t.strip():
                Thin.n += 1
                if Thin.n % 36 == 0:
                    sys.__stdout__.write(f"   {Thin.n} videos\n"); sys.__stdout__.flush()
        def flush(self):
            pass
    with contextlib.redirect_stdout(Thin()):
        d = CD.dump_utd(SimpleNamespace(src=a.sessions, skeleton=a.skeleton, videos=a.videos, box="full"), net, device, 0)
    d.pop("unit", None)
    np.savez_compressed(f, **d)
    (out / f"utd_{name}.json").write_text(json.dumps(dict(kind=kind, checkpoint=str(ck))), encoding="utf-8")
    print("saved", f, flush=True)
    return f


def protocol_of(name, folder, a):
    """COCO dev PCK@0.1 and parameter count of a model: from the E-V38 / E-V37 protocol files."""
    out = {}
    for p in (Path(a.out) / f"protocol_{name}.json", Path(a.ev37) / f"protocol_{name}.json"):
        if p.is_file():
            pr = json.loads(p.read_text(encoding="utf-8"))
            out["coco_dev_pck01"] = pr["after"]["coco_dev"]["pck01"]
            out["parameters"] = pr.get("parameters", 56932)
            if name == "ctrl" or "before" in pr:
                out.setdefault("coco_dev_pck01_original", pr["before"]["coco_dev"]["pck01"])
            break
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", default="", help="take-1 sessions (rt_v01b_20261212): person boxes and the crop transform")
    ap.add_argument("--pseudo-tf", action="store_true", help="self-test without session files (ev31 pseudo_tf); dumps must exist")
    ap.add_argument("--out", required=True, help="output folder of ev38_train.py")
    ap.add_argument("--ev37", default=str(HERE / "work" / "ev37_ft"), help="E-V37 folder (protocol of the baseline)")
    ap.add_argument("--ckpt", nargs="*", default=[], help="name=checkpoint folder (final.pt + arch.json)")
    ap.add_argument("--reuse", nargs="*", default=[], help="name=existing dump (orig, up25)")
    ap.add_argument("--baseline", default="up25"); ap.add_argument("--kind", default="FD")
    ap.add_argument("--videos", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "RGB" / "RGB"))
    ap.add_argument("--skeleton", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "Skeleton"))
    a = ap.parse_args()
    if not a.sessions and not a.pseudo_tf:
        raise SystemExit("--sessions is needed")
    out = Path(a.out) / "utd"; out.mkdir(parents=True, exist_ok=True)
    dumps = {k: Path(v) for k, v in E37U.pairs(a.reuse).items()}
    folders = E37U.pairs(a.ckpt)
    for name, folder in folders.items():
        f = dump(name, folder, a, out)
        if f is not None:
            dumps[name] = f
    if a.baseline not in dumps or not dumps[a.baseline].is_file():
        raise SystemExit(f"the baseline dump is needed (--reuse {a.baseline}=...)")
    res = {"experiment": "E-V38 UTD take 1 (development)", "baseline": a.baseline, "rule": "see the module docstring",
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
        R = res["models"][name] = {"dump": str(f), "rows": int(len(vid))}
        for pn, pred in preds.items():
            R[pn] = {"select": E37U.numbers(pred, d, sel), "report": E37U.numbers(pred, d, rep)}
        R["any16_arm_up"] = {"select": E37U.any16_up(d, sel), "report": E37U.any16_up(d, rep)}
        np.savez_compressed(out / f"pred_{name}.npz", top1=preds["top1"], track=track)
        R.update(protocol_of(name, folders.get(name), a))
        meta = out / f"utd_{name}.json"
        R["kind"] = json.loads(meta.read_text(encoding="utf-8"))["kind"] if meta.is_file() else "FD"
        R.setdefault("parameters", 56932)
        print(f"   done {name}", flush=True)
    M = res["models"]
    if a.baseline not in M:
        raise SystemExit("the baseline could not be evaluated")
    base = M[a.baseline]
    pc = lambda v: "  n/a" if v is None else f"{v * 100:5.1f}"
    up = lambda R, g="select": float(np.mean([v for v in R["track"][g]["gross_up"] if v is not None]))
    for grp in ("select", "report"):
        print(f"\n== UTD take 1, subjects {'1,3,5,7 (SELECT)' if grp == 'select' else '2,4,6,8 (REPORT)'}   (% ; gross = more than 0.2 B from the Kinect joint)")
        print(f"   {'model':8s} {'kind':10s} {'pick':5s} | {'side':>6s} {'coll.':>5s} contact MP/Kin | gross all  wrists L/R   elbows L/R | wrist gross ARM UP L/R    arm down L/R | any16 up L/R | close wrists L/R")
        for name, R in M.items():
            for pn in ("top1", "track"):
                x = R[pn][grp]
                print(f"   {name:8s} {R['kind']:10s} {pn:5s} | {x['side'] * 100:6.2f} {pc(x['collapse'])}   {pc(x['contact_mp'])} {pc(x['contact_kin'])}  |   {pc(x['gross_all'])}  "
                      f"{pc(x['gross_wrists'][0])} {pc(x['gross_wrists'][1])}  {pc(x['gross_elbows'][0])} {pc(x['gross_elbows'][1])} |   {pc(x['gross_up'][0])} {pc(x['gross_up'][1])}"
                      f"          {pc(x['gross_down'][0])} {pc(x['gross_down'][1])} |  {pc(R['any16_arm_up'][grp][0])} {pc(R['any16_arm_up'][grp][1])} |  "
                      f"{pc(x['close_wrists'][0])} {pc(x['close_wrists'][1])}")
        x = base["track"][grp]
        print(f"   MediaPipe (yardstick): gross all {pc(x['gross_all_mediapipe'])}, wrist gross arm up {pc(x['gross_up_mediapipe'][0])} {pc(x['gross_up_mediapipe'][1])}")
    # ---- the rule
    b = base["track"]["select"]; ok_ = {}
    print(f"\n== rule (SELECT subjects, track; baseline {a.baseline}: gross all {pc(b['gross_all'])} %, side {b['side'] * 100:.2f} %, arm-up wrist gross {up(base) * 100:.1f} %, "
          f"COCO dev PCK@0.1 {base.get('coco_dev_pck01')})")
    for name, R in M.items():
        if name in (a.baseline, "orig") or name not in folders:
            continue
        x = R["track"]["select"]
        cond = {"a_gross_all_0.3_lower": x["gross_all"] <= b["gross_all"] - 0.003, "b_side": x["side"] >= b["side"] - 0.002,
                "c_arm_up": up(R) <= up(base), "d_contact": x["contact_mp"] >= b["contact_mp"] - 0.05 and x["contact_kin"] >= b["contact_kin"] - 0.05,
                "e_collapse": x["collapse"] <= max(0.02, b["collapse"]),
                "f_coco_dev": ("coco_dev_pck01" in R and "coco_dev_pck01" in base) and R["coco_dev_pck01"] >= base["coco_dev_pck01"] - 0.01}
        R["rule"] = dict(cond, arm_up_gross_mean=round(up(R), 4)); ok_[name] = all(cond.values())
        print(f"   {name:8s} gross all {pc(x['gross_all'])} %  side {x['side'] * 100:.2f} %  arm up {up(R) * 100:5.1f} %  COCO dev {R.get('coco_dev_pck01')} | "
              + "  ".join(f"{k[0]} {'yes' if v else 'NO'}" for k, v in cond.items()) + f"   -> {'eligible' if ok_[name] else 'not eligible'}")
    cands = [n for n, v in ok_.items() if v]
    chosen = None
    if cands:
        best = min(cands, key=lambda n: M[n]["track"]["select"]["gross_all"])
        near = [n for n in cands if M[n]["track"]["select"]["gross_all"] <= M[best]["track"]["select"]["gross_all"] + 0.002]
        chosen = min(near, key=lambda n: (M[n]["parameters"], M[n]["track"]["select"]["gross_all"]))
    res["chosen"] = chosen
    print(f"\n=> CHOSEN by the rule: {chosen if chosen else f'none - {a.baseline} stays'}")
    if chosen:
        x, y = M[chosen]["track"]["report"], base["track"]["report"]
        print(f"   REPORT subjects, track ({a.baseline} -> {chosen}, {M[chosen]['kind']}, {M[chosen]['parameters']:,} parameters): gross all joints {pc(y['gross_all'])} -> {pc(x['gross_all'])} %, "
              f"wrists {pc(y['gross_wrists'][0])}/{pc(y['gross_wrists'][1])} -> {pc(x['gross_wrists'][0])}/{pc(x['gross_wrists'][1])} %, arm up {pc(y['gross_up'][0])}/{pc(y['gross_up'][1])} -> "
              f"{pc(x['gross_up'][0])}/{pc(x['gross_up'][1])} %, side {y['side'] * 100:.2f} -> {x['side'] * 100:.2f} %, collapse {pc(y['collapse'])} -> {pc(x['collapse'])} %, "
              f"contact {pc(y['contact_mp'])}/{pc(y['contact_kin'])} -> {pc(x['contact_mp'])}/{pc(x['contact_kin'])}")
        print("   (development data; confirm end to end with the live engine on another take before using it)")
    json.dump(res, open(out / "ev38_utd_eval.json", "w", encoding="utf-8"), indent=1, default=float)
    print("written", out / "ev38_utd_eval.json")


if __name__ == "__main__":
    main()
