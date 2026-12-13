"""E-V20a: why do HPM-Pose models miss a joint?  (DEV sets only: COCO val 64 + UIW dev; never val1000)

For every labelled joint (visibility 1 or 2, inside the crop) of every dev person, using the model's 16
candidates per joint (rgb_operator_study.candidates):
  correct            top-1 within 0.1 (PCK@0.1 hit)
  generation_fail    NO candidate within 0.1          -> the right place was never proposed  (Adaptive Sampling)
  selection_fail     a candidate within 0.1, top-1 not -> proposed but not chosen            (Evidence / Particle Field / Cross-Section)
  left_right_swap    top-1 within 0.1 of the OTHER side's same joint (counted inside the two failure kinds too)
Breakdowns: per joint; visible vs occluded label; person size (box max side in image px: <100, 100-200, >200);
view proxy from the ground truth (shoulder width / shoulder-hip height: < 0.35 'side-on', else 'frontal');
dataset (COCO = mostly standing; UIW = wheelchair users).
Not measurable on still images (need labelled video): fast motion / motion blur, temporal loss.
  python -B error_analysis.py work/pose_coco5000 work/opstudy_20261211_v15 work/error_analysis_v15 --conditions F FD DHD
"""
import argparse, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("ros", HERE / "rgb_operator_study.py")
ros = importlib.util.module_from_spec(spec); spec.loader.exec_module(ros)
JOINTS = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip")
OTHER = [1, 0, 3, 2, 5, 4, 7, 6]


def classify(cand, rows, dataset):
    recs = []
    for c, r in zip(cand, rows):
        g = r[1]
        side = 128 / r[5] / 1.25                                         # box max side in image px
        sw = np.linalg.norm(g[0] - g[1]) if np.isfinite(g[[0, 1]]).all() else np.nan
        hh = np.linalg.norm((g[0] + g[1]) / 2 - (g[6] + g[7]) / 2) if np.isfinite(g[[0, 1, 6, 7]]).all() else np.nan
        view = "unknown" if not np.isfinite(sw / hh) else ("side-on" if sw / hh < 0.35 else "frontal")
        size = "<100px" if side < 100 else ("100-200px" if side < 200 else ">200px")
        for j in range(8):
            if not np.isfinite(g[j]).all():
                continue
            vis = r[6][j]["visibility"] if len(r) > 6 and r[6] is not None and isinstance(r[6][j], dict) else "visible"
            d = np.linalg.norm(c[j] - g[j], axis=-1) / (128 / 1.25)         # all candidates
            top1, best = d[0] <= .1, d.min() <= .1
            swap = np.isfinite(g[OTHER[j]]).all() and np.linalg.norm(c[j][0] - g[OTHER[j]]) / (128 / 1.25) <= .1 and not top1
            recs.append(dict(dataset=dataset, joint=JOINTS[j], vis=vis, size=size, view=view,
                             kind="correct" if top1 else ("selection_fail" if best else "generation_fail"), swap=bool(swap)))
    return recs


def table(recs, key):
    out = {}
    for k in sorted({r[key] for r in recs}):
        rr = [r for r in recs if r[key] == k]
        n = len(rr)
        out[k] = dict(n=n, correct=round(sum(r["kind"] == "correct" for r in rr) / n, 3),
                      generation_fail=round(sum(r["kind"] == "generation_fail" for r in rr) / n, 3),
                      selection_fail=round(sum(r["kind"] == "selection_fail" for r in rr) / n, 3),
                      left_right_swap=round(sum(r["swap"] for r in rr) / n, 3))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data"); ap.add_argument("models"); ap.add_argument("out")
    ap.add_argument("--conditions", nargs="+", default=["F", "FD", "DHD"]); ap.add_argument("--seeds", type=int, nargs="+", default=[416, 417, 418])
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = Path(a.data)
    if data.name == "synthetic":
        sets = {"synthetic": ros.synthetic(40, 1)}
    else:
        from pose_data import ROOT
        sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
        from train_square import public_set
        sets = {"coco_dev (standing, mostly)": public_set(data / "val2017/joints.csv", "test")}
        if (data / "uiw/joints.csv").is_file():
            sets["uiw_dev (wheelchair)"] = public_set(data / "uiw/joints.csv", "test")
    report = {}
    for cond in a.conditions:
        recs = []
        for s in a.seeds:
            p = Path(a.models) / "ckpt" / f"{cond}_seed{s}" / "final.pt"
            net = ros.OperatorNet(cond)
            if p.is_file():
                net.load_state_dict(torch.load(p, map_location="cpu"))
            elif data.name != "synthetic":
                sys.exit(f"missing {p}")
            net = net.to(device).eval()
            for name, rows in sets.items():
                cand, _ = ros.candidates(net, rows, device)
                recs += [dict(r, seed=s) for r in classify(cand, rows, name)]
        report[cond] = {k: table(recs, k) for k in ("dataset", "joint", "vis", "size", "view")}
        report[cond]["all"] = table([dict(r, all="all") for r in recs], "all")["all"]
        a_ = report[cond]["all"]
        print(f"{cond:4s} correct {a_['correct']:.3f} | generation fail {a_['generation_fail']:.3f} | selection fail "
              f"{a_['selection_fail']:.3f} | left-right swap {a_['left_right_swap']:.3f}  (n {a_['n']}, {len(a.seeds)} seeds pooled)", flush=True)
        for k in ("dataset", "vis", "view", "size"):
            print("   ", k, {kk: (v["correct"], v["generation_fail"], v["selection_fail"]) for kk, v in report[cond][k].items()}, flush=True)
    (out / "error_analysis.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
