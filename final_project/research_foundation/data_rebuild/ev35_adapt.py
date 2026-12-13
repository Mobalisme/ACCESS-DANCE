"""E-V35 (prepared 2026-12-13, NOT yet run on the PC): HPM-Adapt - fine-tune an HPM-Pose checkpoint on in-domain video frames
whose targets are MediaPipe's joints (pseudo-labels), mixed with the original COCO training people.

    python ev35_adapt.py --sessions ../../data/live_sessions/rt_v01b_20261212 --coco work/pose_coco5000 --out work/ev35_adapt

Why: after E-V30..E-V32 the remaining wrong joints are mostly a MODEL failure (an arm stretched far out is lost and drawn in
the resting pose; EXPERIMENTS E-V32).  Selection cannot repair evidence that is not there.  The cheapest model-level step
that needs no new labelling: let the network see such frames, with an existing estimator as the teacher.

What this is - read before quoting any number from it:
  * targets are MediaPipe ESTIMATES, not ground truth.  The result is a MediaPipe-distilled model on this kind of video;
    it must be reported as such and never as an independent result of the HPM operators.
  * training frames: UTD-MHAD take 1 of subjects --subjects (default 1 3 5 7, the 'select' subjects of E-V26..E-V32).
    Evaluation must be on other takes / subjects (rt_batch --utd-trials 2 + ev32_session_eval.py, Kinect reference).
    Same room, camera and 8 people as the evaluation videos: a gain here does not prove a gain on other videos.
  * the old checkpoint is not touched; the new one is written to <out>/ckpt/<kind>_seed<seed>_adapt/final.pt.
  * val1000 is never read.  The COCO / UIW DEV sets are scored before and after only to see how much is forgotten.
Crops and targets use exactly the live-engine convention (box around the MediaPipe joints with confidence >= 0.5, 8 % margin,
side = 1.25 x longer side, 128 px), so training and live inputs match.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import lr_diagnose as L            # noqa: E402  (load_net, read_frames, crop_params, batch_crops, boxes_from_keypoints)
import rgb_operator_study as ROS   # noqa: E402  (objective, to_batch, augment, candidates, crop_metrics)

W, H = 640, 480


def utd_rows(sessions, videos, subjects, every=1, max_videos=0):
    """[(crop uint8 (128,128,3), target (8,2) crop px with NaN, name)] from the recorded MediaPipe joints of each session."""
    rows = []; nv = 0
    for vd in sorted(p for p in (Path(sessions) / "utd").iterdir() if p.is_dir()):
        subj = int(vd.name.split("_s")[1].split("_")[0])
        sds = sorted(d for d in vd.iterdir() if (d / "motion_raw.adm.npz").is_file())
        avi = Path(videos) / (vd.name + ".avi")
        if subj not in subjects or not sds or not avi.is_file():
            continue
        m = np.load(sds[-1] / "motion_raw.adm.npz")
        frames = L.read_frames(avi); px = m["xy"][:, :, :2].astype(np.float32) * [W, H]; conf = m["conf"]
        for i in range(0, min(len(frames), len(px)), every):
            ok = np.isfinite(px[i]).all(-1) & (conf[i] >= 0.5)
            b = L.boxes_from_keypoints(px[i], ok)
            if b is None or ok[5:13].sum() < 4:
                continue
            x0, y0, s = L.crop_params(b)
            fr = torch.from_numpy(frames[i]).permute(2, 0, 1).float() / 255
            crop = (L.batch_crops(fr, [(x0, y0, s)])[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            t = ((px[i, 5:13] - [x0, y0]) * s).astype(np.float32)
            t[~ok[5:13] | (t < 0).any(-1) | (t >= 128).any(-1)] = np.nan
            rows.append((crop, t, f"{vd.name}:{i}"))
        nv += 1
        if max_videos and nv >= max_videos:
            break
    return rows, nv


@torch.no_grad()
def dev_scores(net, sets, device):
    out = {}
    for name, rows in sets.items():
        cm = ROS.crop_metrics(ROS.candidates(net, rows, device)[0], rows)
        out[name] = {"pck005": round(float(cm["pck005"]), 4), "pck01": round(float(cm["pck01"]), 4)}
    net.train()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sessions", required=True, help="rt_batch output with utd/<video>/<session>/motion_raw.adm.npz (take 1)")
    ap.add_argument("--videos", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "RGB" / "RGB"))
    ap.add_argument("--coco", default="", help="pose_coco5000 folder (train2017/joints.csv, val2017/joints.csv, uiw/joints.csv); "
                                               "empty = in-domain frames only (wiring test)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--init", default=str(HERE / "work" / "opstudy_20261211_v15" / "ckpt" / "FD_seed417" / "final.pt"))
    ap.add_argument("--kind", default="FD"); ap.add_argument("--seed", type=int, default=417)
    ap.add_argument("--subjects", type=int, nargs="+", default=[1, 3, 5, 7])
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--mix", type=float, default=0.5, help="share of each batch taken from the in-domain frames")
    ap.add_argument("--every", type=int, default=1, help="use every n-th frame of each video")
    ap.add_argument("--max-videos", type=int, default=0); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    out = Path(a.out); ck = out / "ckpt" / f"{a.kind}_seed{a.seed}_adapt"
    if (ck / "final.pt").exists():
        sys.exit(f"{ck / 'final.pt'} exists - nothing is overwritten; choose another --out")
    ck.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    dom, nv = utd_rows(a.sessions, a.videos, set(a.subjects), a.every, a.max_videos)
    print(f"in-domain frames {len(dom)} from {nv} videos (subjects {a.subjects}), targets = MediaPipe joints  [{time.time() - t0:.0f} s]", flush=True)
    coco, dev = [], {}
    if a.coco:
        from pose_data import ROOT
        sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
        from train_square import public_set
        data = Path(a.coco)
        coco = public_set(data / "train2017/joints.csv", "train")
        dev = {"coco_dev": public_set(data / "val2017/joints.csv", "test")}
        if (data / "uiw/joints.csv").is_file():
            dev["uiw_dev"] = public_set(data / "uiw/joints.csv", "test")
        print(f"COCO training people {len(coco)}, dev sets {', '.join(f'{k} {len(v)}' for k, v in dev.items())}", flush=True)
    net = L.load_net(a.init, a.kind, device); net.train()
    before = dev_scores(net, dev, device) if dev else {}
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.steps)
    nd = 16 if not coco else max(1, min(15, round(16 * a.mix))); run = []
    for step in range(1, a.steps + 1):
        rows = [dom[i] for i in rng.choice(len(dom), size=min(nd, len(dom)), replace=False)]
        if coco:
            rows += [coco[i] for i in rng.choice(len(coco), size=16 - nd, replace=False)]
        x, y = ROS.to_batch(rows, device); x, y = ROS.augment(x, y, rng)
        logits, pos = net(x, 0.); loss = ROS.objective(logits, pos, y)
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss")
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); run.append(float(loss.detach()))
        if step % max(1, a.steps // 10) == 0 or step == a.steps:
            print(f"  step {step}/{a.steps} loss {np.mean(run[-max(1, a.steps // 10):]):.3f}", flush=True)
    torch.save(net.state_dict(), ck / "final.pt")
    after = dev_scores(net, dev, device) if dev else {}
    info = {"experiment": "E-V35 HPM-Adapt (MediaPipe pseudo-label fine-tuning)", "init": str(a.init), "kind": a.kind, "seed": a.seed,
            "in_domain": {"videos": nv, "frames": len(dom), "subjects": a.subjects, "take": 1, "targets": "MediaPipe joints (estimates, not ground truth)"},
            "coco_train_people": len(coco), "steps": a.steps, "lr": a.lr, "batch": 16, "in_domain_per_batch": nd, "augment": True, "cosine": True,
            "loss_first": float(np.mean(run[:50])), "loss_last": float(np.mean(run[-50:])), "dev_before": before, "dev_after": after,
            "train_s": round(time.time() - t0, 1), "checkpoint": str(ck / "final.pt"),
            "note": "report as MediaPipe-distilled; evaluate on other takes/subjects with rt_batch --utd-trials 2 + ev32_session_eval.py"}
    (out / "protocol.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    for k_ in dev:
        print(f"  dev {k_}: PCK@.05 {before[k_]['pck005']:.3f} -> {after[k_]['pck005']:.3f}   PCK@.1 {before[k_]['pck01']:.3f} -> {after[k_]['pck01']:.3f}")
    print("saved", ck / "final.pt", f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
