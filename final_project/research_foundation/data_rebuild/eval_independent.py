"""Independent test evaluation on COCO val1000 - prepared 2026-12-11, NOT RUN until the user confirms.

Two modes:
  --check (default)  verifies the protocol WITHOUT running any model on the test images:
                     data overlap, crop rule, PCK normalisation, visibility handling, checkpoint identity.
  --run --confirm val1000-once
                     the one-time evaluation.  Refuses if work/VAL1000_USED.json exists (the test set has been
                     opened before) unless --rerun-same-config is given for an identical frozen configuration.

Protocol (frozen here, read it before running):
  data      work/pose_coco_val1000/val2017/joints.csv (COCO val2017, 1000 images chosen by sha256 order).
            The 64 dev images (work/pose_coco5000/val2017, used for model selection) are the FIRST 64 of the same
            sha256 order, so they are inside val1000 -> they are EXCLUDED here (by recording id; checked).
            Train images come from train2017 (official COCO split) -> no image overlap with val2017 (checked by path).
  input     top-down with the GROUND-TRUTH PERSON BOX of the COCO annotation (not derived from the joints):
            square crop, side = 1.25 x max(box w, h), centred on the box, resized to 128 px (train_square.public_set,
            identical to training and dev evaluation).  So these numbers assume a perfect person detector.
  targets   8 upper-body joints (shoulders, elbows, wrists, hips).  COCO visibility 2 (visible) and 1 (labelled but
            occluded) are scored; 0 (not labelled) is excluded; joints outside the crop are excluded and counted.
  metric    top-1 candidate (no test-time augmentation, no tuning).  error / max(box w, h) in image pixels
            (= crop-space error / (128 / 1.25)); PCK@0.05 and PCK@0.1; per joint; visible vs occluded.
            Also the official scorer used in training logs (score.score_pose) for continuity.
  models    v15 (COCO 5000, 36k steps, seeds 416-418): F, FD, DHD final.pt, identified by sha256.
  cost      parameters, counted MFLOPs per crop, synchronised batch-1/32 latency (mean/median/p95) and peak memory.
Report: per seed, mean +- std over seeds, per joint, per visibility.

  python -B eval_independent.py work/final_eval_check                     (check only)
  python -B eval_independent.py work/final_eval_20261212 --run --confirm val1000-once
"""
import argparse, hashlib, json, platform, sys, time
from collections import Counter
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("ros", HERE / "rgb_operator_study.py")
ros = importlib.util.module_from_spec(spec); spec.loader.exec_module(ros)
from hpm.timing import stats as tstats, timed  # noqa: E402

WORK = HERE / "work"
TEST = WORK / "pose_coco_val1000/val2017/joints.csv"
DEV = WORK / "pose_coco5000/val2017/joints.csv"
TRAIN = WORK / "pose_coco5000/train2017/joints.csv"
MODELS = WORK / "opstudy_20261211_v15"
LOCK = WORK / "VAL1000_USED.json"
JOINTS = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip")


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_csv_meta(path):
    import csv
    recs, imgs, splits, vis = set(), set(), Counter(), Counter()
    with open(path, newline="", encoding="utf8") as f:
        for r in csv.DictReader(f):
            recs.add(r["recording"]); imgs.add(Path(r["image"]).name); splits[r["official_split"]] += 1
            if r["joint"] in JOINTS:
                vis[r["visibility"]] += 1
    return recs, imgs, splits, vis


def load_rows(exclude):
    from pose_data import ROOT
    sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
    from train_square import public_set
    rows = public_set(TEST, "test")
    keep = [r for r in rows if r[2] not in exclude]
    return rows, keep


def check(models, conds, seeds):
    rep = {}
    t_recs, t_imgs, t_split, t_vis = read_csv_meta(TEST)
    d_recs, d_imgs, _, _ = read_csv_meta(DEV)
    tr_recs, tr_imgs, tr_split, _ = read_csv_meta(TRAIN) if TRAIN.is_file() else (set(), set(), Counter(), Counter())
    rep["data"] = dict(test_images_with_people=len(t_recs), test_official_split=dict(t_split),
                       dev_images=len(d_recs), dev_inside_test=len(d_recs & t_recs),
                       dev_not_in_test=len(d_recs - t_recs), excluded_images=len(d_recs & t_recs),
                       remaining_test_images=len(t_recs - d_recs),
                       train_official_split=dict(tr_split), train_test_image_overlap=len(tr_imgs & t_imgs),
                       test_upper_joint_visibility=dict(t_vis))
    assert rep["data"]["train_test_image_overlap"] == 0, "train/test image overlap"
    assert set(t_split) == {"val2017"}, "test rows must all be COCO val2017"
    rep["protocol"] = dict(input="ground-truth COCO person box -> square crop 1.25 x max side -> 128 px (train_square.public_set)",
                           uses_gt_joints_for_input=False, targets="8 upper-body joints; visibility 1 and 2 scored, 0 excluded; outside crop excluded",
                           normalisation="error / max(box w, h) in image px (= crop error / 102.4 px)",
                           decode="top-1 candidate, no TTA", thresholds=[0.05, 0.1])
    ck = {}
    for c in conds:
        for s in seeds:
            p = models / "ckpt" / f"{c}_seed{s}" / "final.pt"
            ck[f"{c}_seed{s}"] = dict(path=str(p), exists=p.is_file(), sha256=sha256(p) if p.is_file() else None,
                                     bytes=p.stat().st_size if p.is_file() else None)
    rep["checkpoints"] = ck
    proto = models / "protocol.json"
    rep["training_protocol"] = json.loads(proto.read_text()) if proto.is_file() else None
    rep["lock_exists"] = LOCK.exists()
    return rep, d_recs


@torch.no_grad()
def evaluate(net, rows, device):
    cand, ms = ros.candidates(net, rows, device)
    per_joint = {j: [] for j in JOINTS}
    by_vis = {"visible": [], "occluded": []}
    outside = 0
    for c, r in zip(cand, rows):
        for j, name in enumerate(JOINTS):
            ref = r[6][j]
            if not ref["x_px"]:
                continue                                   # visibility 0: not labelled
            if not np.isfinite(r[1][j]).all():
                outside += 1; continue                     # labelled but outside the crop
            e = float(np.linalg.norm(c[j, 0] - r[1][j]) / (128 / 1.25))
            per_joint[name].append(e); by_vis.setdefault(ref["visibility"], []).append(e)
    allv = np.concatenate([np.array(v) for v in per_joint.values()])
    pck = lambda a, t: round(float((np.asarray(a) <= t).mean()), 4) if len(a) else None
    return dict(pck005=pck(allv, .05), pck01=pck(allv, .1), n_joints=int(allv.size), outside_crop_excluded=outside,
                per_joint={k: dict(pck005=pck(v, .05), pck01=pck(v, .1), n=len(v)) for k, v in per_joint.items()},
                by_visibility={k: dict(pck005=pck(v, .05), pck01=pck(v, .1), n=len(v)) for k, v in by_vis.items()},
                loop_ms_per_crop=round(ms, 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out"); ap.add_argument("--run", action="store_true"); ap.add_argument("--confirm", default="")
    ap.add_argument("--rerun-same-config", action="store_true")
    ap.add_argument("--models", default=str(MODELS)); ap.add_argument("--conditions", nargs="+", default=["F", "FD", "DHD"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[416, 417, 418]); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    rep, dev = check(Path(a.models), a.conditions, a.seeds)
    rep["env"] = dict(torch=torch.__version__, python=platform.python_version(), at=time.strftime("%Y-%m-%d %H:%M:%S"))
    print(json.dumps({k: v for k, v in rep.items() if k != "checkpoints"}, indent=1, ensure_ascii=False))
    missing = [k for k, v in rep["checkpoints"].items() if not v["exists"]]
    print("checkpoints:", len(rep["checkpoints"]) - len(missing), "found", ("MISSING " + str(missing)) if missing else "")
    (out / "check.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    if not a.run:
        print("\nCHECK ONLY - no model was run on the test images.  To evaluate once: --run --confirm val1000-once")
        return
    if a.confirm != "val1000-once":
        sys.exit("refusing: --confirm val1000-once is required")
    if LOCK.exists() and not a.rerun_same_config:
        sys.exit(f"refusing: {LOCK} exists - val1000 was already used ({LOCK.read_text()[:200]})")
    if missing:
        sys.exit("refusing: missing checkpoints")
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    LOCK.write_text(json.dumps(dict(at=time.strftime("%Y-%m-%d %H:%M:%S"), out=str(out), models=a.models,
                                    conditions=a.conditions, seeds=a.seeds,
                                    checkpoints={k: v["sha256"] for k, v in rep["checkpoints"].items()}), indent=1))
    rows_all, rows = load_rows(dev)
    print(f"test people {len(rows_all)}, after excluding dev images {len(rows)}", flush=True)
    res = []
    for c in a.conditions:
        for s in a.seeds:
            net = ros.OperatorNet(c)
            net.load_state_dict(torch.load(rep["checkpoints"][f"{c}_seed{s}"]["path"], map_location="cpu"))
            net = net.to(device).eval()
            m = evaluate(net, rows, device)
            eff = ros.efficiency(net, device)
            lat = {}
            for b in (1, 32):
                x = torch.zeros(b, 3, 128, 128, device=device)
                with torch.no_grad():
                    ms, peak = timed(lambda: net(x, 0.), device, 20, 200)
                lat[f"batch{b}"] = dict(ms=tstats(ms), peak_mem_mb=peak)
            r = dict(condition=c, seed=s, sha256=rep["checkpoints"][f"{c}_seed{s}"]["sha256"],
                     params=sum(p.numel() for p in net.parameters()), mflops_per_crop=eff["mflops_per_crop_counted"],
                     latency=lat, **m)
            res.append(r)
            print(f"{c:4s} seed {s}: PCK@.05 {m['pck005']:.4f} PCK@.1 {m['pck01']:.4f} (n {m['n_joints']}) "
                  f"params {r['params']} MFLOPs {r['mflops_per_crop']} b32 median {lat['batch32']['ms']['median']} ms", flush=True)
            (out / "results.json").write_text(json.dumps(dict(check=rep, results=res), indent=1, ensure_ascii=False))
    summ = {}
    for c in a.conditions:
        rr = [r for r in res if r["condition"] == c]
        for k in ("pck005", "pck01"):
            v = np.array([r[k] for r in rr])
            summ.setdefault(c, {})[k] = dict(mean=round(float(v.mean()), 4), std=round(float(v.std()), 4), seeds=v.round(4).tolist())
        summ[c]["per_joint_pck01_mean"] = {j: round(float(np.mean([r["per_joint"][j]["pck01"] for r in rr])), 4) for j in JOINTS}
    (out / "results.json").write_text(json.dumps(dict(check=rep, results=res, summary=summ), indent=1, ensure_ascii=False))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
