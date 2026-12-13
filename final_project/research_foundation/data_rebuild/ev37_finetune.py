"""E-V37 (2026-12-13): continue training HPM-Pose so that RAISED arms are found - from COCO GROUND TRUTH only.

    python ev37_finetune.py --coco work/pose_coco5000 --out work/ev37_ft

Why (E-V36b): with the arm raised, the wrist of the original model (seed 417, COCO-only) is more than 0.2 B away from the
Kinect wrist in 64 % / 52 % of the frames (UTD take 2, tracker on; MediaPipe 0.8 %) and nearly always below the shoulder
line: the arm is drawn hanging.  Ground truth says the same on the COCO dev people (raised wrists: top-1 within 0.1 B for
3 of 24, lowered 105 of 214).  In the training people a wrist is above its shoulder for only about 11 % of the labelled
wrists (1,414 of 12,500 people have one).  So the network mostly learned where a hanging hand is.

What this does: continues from the existing checkpoint with the SAME loss, data and augmentation; only the way people are
drawn for a batch changes:
    ctrl   uniform, as in the original training               (control: what 'just more steps' does)
    up25   4 of the 16 people of a batch come from the people with a raised wrist
    up50   8 of 16
No MediaPipe output is used: every target is a human COCO annotation.  The result stays an independent model.
The 10 % of training images that the original training kept aside for selection (crc32 rule of rgb_operator_study.py) are
not trained on here either.  They are used to measure raised and lowered wrists with ground truth before and after (about
ten times more raised wrists than the COCO dev people).  val1000 is never read.

Measured before / after on the kept-aside training people ('select'), COCO dev and UIW dev:
    PCK@0.05 / @0.1 over the 8 joints (crop_metrics of rgb_operator_study.py)
    wrists, raised and lowered separately: top-1 within 0.1 B ('close'), top-1 more than 0.2 B away ('gross'),
    any of the 16 candidates within 0.1 B ('any16').   B = 102.4 crop px = longer side of the person box.
Old checkpoints are not touched.  New files: <out>/ckpt/FD_seed<seed>_<variant>/final.pt, <out>/protocol_<variant>.json.
Whether a variant is used is decided on UTD take 1 by ev37_utd_eval.py (rule written there), not by these numbers alone.
"""
import argparse, json, sys, time, zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import lr_diagnose as L            # noqa: E402  (load_net)
import rgb_operator_study as ROS   # noqa: E402  (objective, to_batch, augment, candidates, crop_metrics)

B = 102.4
SHARE = {"ctrl": 0, "up25": 4, "up50": 8}


def is_raised(point):
    """Ground truth, crop px, joints = l_sh r_sh l_el r_el l_wr r_wr l_hip r_hip: a wrist above its own shoulder."""
    return [bool(np.isfinite(point[[4 + q, q]]).all() and point[4 + q, 1] < point[q, 1]) for q in (0, 1)]


@torch.no_grad()
def scores(net, sets, device):
    out = {}
    for name, rows in sets.items():
        cand = ROS.candidates(net, rows, device)[0]                    # (N, 8, 16, 2) crop px, best first
        cm = ROS.crop_metrics(cand, rows)
        r = {"people": len(rows), "pck005": round(float(cm["pck005"]), 4), "pck01": round(float(cm["pck01"]), 4)}
        acc = {"raised": [], "lowered": []}
        for c, row in zip(cand, rows):
            up = is_raised(row[1])
            for q in (0, 1):
                gt = row[1][4 + q]
                if not (np.isfinite(gt).all() and np.isfinite(row[1][q]).all()):
                    continue
                d = np.linalg.norm(c[4 + q] - gt, axis=-1) / B
                acc["raised" if up[q] else "lowered"].append((d[0], d.min()))
        for k, v in acc.items():
            v = np.array(v).reshape(-1, 2)
            r[f"wrists_{k}"] = {"n": int(len(v)), "close": round(float((v[:, 0] <= 0.1).mean()), 4) if len(v) else None,
                                "gross": round(float((v[:, 0] > 0.2).mean()), 4) if len(v) else None,
                                "any16": round(float((v[:, 1] <= 0.1).mean()), 4) if len(v) else None}
        out[name] = r
    net.train()
    return out


def show(tag, sc):
    for name, r in sc.items():
        a, b = r["wrists_raised"], r["wrists_lowered"]
        f = lambda x: " n/a " if x is None else f"{x:.3f}"
        print(f"   {tag:7s} {name:9s} PCK@.05 {r['pck005']:.3f} @.1 {r['pck01']:.3f} | raised wrists (n {a['n']:4d}): close {f(a['close'])} gross {f(a['gross'])} any16 {f(a['any16'])}"
              f" | lowered (n {b['n']:5d}): close {f(b['close'])} gross {f(b['gross'])} any16 {f(b['any16'])}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", required=True, help="pose_coco5000 folder (train2017/joints.csv, val2017/joints.csv, uiw/joints.csv)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=str(HERE / "work" / "opstudy_20261211_v15" / "ckpt" / "FD_seed417" / "final.pt"))
    ap.add_argument("--kind", default="FD"); ap.add_argument("--seed", type=int, default=417)
    ap.add_argument("--variants", nargs="+", default=["ctrl", "up25", "up50"], choices=sorted(SHARE))
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--holdout-frac", type=float, default=0.1); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    todo = [v for v in a.variants if not (out / "ckpt" / f"{a.kind}_seed{a.seed}_{v}" / "final.pt").exists()]
    for v in a.variants:
        if v not in todo:
            print(f"exists, skip {v} (nothing is overwritten)")
    if not todo:
        return
    t0 = time.time()
    from pose_data import ROOT
    sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
    from train_square import public_set
    data = Path(a.coco)
    rows = public_set(data / "train2017/joints.csv", "train")
    keep = lambda r: (zlib.crc32(str(r[2]).encode()) % 1000) >= a.holdout_frac * 1000      # same split as the original training
    train = [r for r in rows if keep(r)]; select = [r for r in rows if not keep(r)]
    pool = [i for i, r in enumerate(train) if any(is_raised(r[1]))]
    sets = {"select": select, "coco_dev": public_set(data / "val2017/joints.csv", "test")}
    if (data / "uiw/joints.csv").is_file():
        sets["uiw_dev"] = public_set(data / "uiw/joints.csv", "test")
    n_wr = sum(int(np.isfinite(r[1][[4 + q, q]]).all()) for r in train for q in (0, 1)); n_up = sum(sum(is_raised(r[1])) for r in train)
    print(f"training people {len(train)} (kept aside {len(select)}); with a raised wrist {len(pool)} ({len(pool) / len(train):.3f}); "
          f"raised wrists {n_up} of {n_wr} labelled ({n_up / max(1, n_wr):.3f})  [{time.time() - t0:.0f} s]", flush=True)
    if len(pool) < 16:
        sys.exit("too few people with a raised wrist")
    net = L.load_net(a.init, a.kind, device)
    before = scores(net, sets, device)
    print("before (the existing checkpoint):"); show("before", before)
    for v in todo:
        t1 = time.time()
        net = L.load_net(a.init, a.kind, device); net.train()
        torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
        k = SHARE[v]; run = []; drawn_up = 0; drawn = 0
        for step in range(1, a.steps + 1):
            ids = list(rng.choice(len(train), size=16 - k, replace=False))
            if k:
                ids += [pool[i] for i in rng.choice(len(pool), size=k, replace=False)]
            batch = [train[i] for i in ids]
            drawn += len(batch); drawn_up += sum(any(is_raised(r[1])) for r in batch)
            x, y = ROS.to_batch(batch, device); x, y = ROS.augment(x, y, rng)
            logits, pos = net(x, 0.); loss = ROS.objective(logits, pos, y)
            if not torch.isfinite(loss):
                raise ValueError("non-finite loss")
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); run.append(float(loss.detach()))
            if step % max(1, a.steps // 5) == 0 or step == a.steps:
                print(f"  {v}: step {step}/{a.steps} loss {np.mean(run[-max(1, a.steps // 5):]):.3f}", flush=True)
        ck = out / "ckpt" / f"{a.kind}_seed{a.seed}_{v}"; ck.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), ck / "final.pt")
        after = scores(net, sets, device)
        show(v, after)
        info = {"experiment": "E-V37 raised-arm rebalanced fine-tuning (COCO ground truth only, no MediaPipe)", "variant": v,
                "raised_people_per_batch_of_16": k, "share_of_drawn_people_with_a_raised_wrist": round(drawn_up / max(1, drawn), 4),
                "init": str(a.init), "kind": a.kind, "seed": a.seed, "steps": a.steps, "lr": a.lr, "batch": 16, "augment": True, "cosine": True,
                "train_people": len(train), "kept_aside_people": len(select), "people_with_raised_wrist": len(pool),
                "loss_first": float(np.mean(run[:50])), "loss_last": float(np.mean(run[-50:])),
                "before": before, "after": after, "train_s": round(time.time() - t1, 1), "checkpoint": str(ck / "final.pt"),
                "note": "targets are human COCO annotations; 'select' = training images kept aside by the original training (not trained on)"}
        (out / f"protocol_{v}.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        print(f"saved {ck / 'final.pt'}  ({time.time() - t1:.0f} s)", flush=True)
    print(f"done ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
