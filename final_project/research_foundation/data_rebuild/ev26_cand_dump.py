"""E-V26 step 1: dump HPM top-16 candidates (and the mirrored pass) so selection rules can be studied offline.

    python ev26_cand_dump.py dev  work/pose_coco5000 work/ev26_cand          # COCO val dev + UIW dev (GT labels); never val1000
    python ev26_cand_dump.py utd  ../../data/live_sessions/rt_v01b_20261212 work/ev26_cand   # UTD 216 (MediaPipe + Kinect references)
    python ev26_cand_dump.py utd  ../../data/live_sessions/rt_v01b_20261212 work/ev26_cand_upper --box upper   # E-V33 (2026-12-12)

--box upper (E-V33): the crop is made from the box around head, arms and hips only (MediaPipe joints 0-12, margin 15 %), so
the upper body is larger in the 128-px crop.  Everything is still stored in the pixels of THAT crop; `unit` (N,) = whole-body
box side / upper box side tells the experiment scripts how to bring positions back to whole-body-crop units (B).

Saved per seed (FD seeds 416/417/418 of v15) in crop pixels (128x128 crop, box max side = 102.4 px):
  cand (N,8,16,2) top-16 sites, prob (N,8,16) their softmax probabilities, the same from the mirrored crop
  (unmirrored, left/right swapped: fcand, fprob), and the references:
  dev: gt (N,8,2) crop px (NaN = not labelled / outside), dataset name
  utd: mp (N,8,2) MediaPipe in crop px, mpv (N,8) MediaPipe conf>=0.5, kin (N,8,2) Kinect in crop px (mirroring handled,
       see utd_kinect_ref.py), video name, frame index
Nothing is trained or tuned here.
"""
import argparse, sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import lr_diagnose as L          # noqa: E402  (load_net, read_frames, crop_params, batch_crops, FLIP)
import utd_kinect_ref as K       # noqa: E402

FLIP = L.FLIP


@torch.no_grad()
def topk(net, x, k=16):
    logits, sites = net(x, 0.)
    p = logits.softmax(-1)
    pk, ik = p.topk(k, -1)
    pos = sites.gather(2, ik[..., None].expand(-1, -1, -1, 2))
    return pos.cpu().numpy(), pk.cpu().numpy()


def both(net, x):
    c, p = topk(net, x)
    fc, fp = topk(net, x.flip(-1))
    fc = fc.copy(); fc[..., 0] = 128 - fc[..., 0]
    return c, p, fc[:, FLIP], fp[:, FLIP]


def dump_dev(a, net, device, seed):
    import importlib.util
    from pose_data import ROOT
    sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
    from train_square import public_set
    data = Path(a.src)
    sets = {"coco_dev": public_set(data / "val2017/joints.csv", "test")}
    if (data / "uiw/joints.csv").is_file():
        sets["uiw_dev"] = public_set(data / "uiw/joints.csv", "test")
    out = {k: [] for k in ("cand", "prob", "fcand", "fprob", "gt", "dataset")}
    for name, rows in sets.items():
        for s in range(0, len(rows), 64):
            r = rows[s:s + 64]
            x = torch.as_tensor(np.stack([q[0] for q in r]), device=device).permute(0, 3, 1, 2).float() / 255
            c, p, fc, fp = both(net, x)
            out["cand"].append(c); out["prob"].append(p); out["fcand"].append(fc); out["fprob"].append(fp)
            out["gt"].append(np.stack([q[1] for q in r]).astype(np.float32)); out["dataset"] += [name] * len(r)
    return {k: (np.concatenate(v) if k != "dataset" else np.array(v)) for k, v in out.items()}


def dump_utd(a, net, device, seed):
    root = Path(a.src) / "utd"
    skels = {p.stem.replace("_skeleton", ""): p for p in Path(a.skeleton).rglob("*_skeleton.mat")}
    out = {k: [] for k in ("cand", "prob", "fcand", "fprob", "mp", "mpv", "kin", "video", "frame", "unit")}
    for vd in sorted(p for p in root.iterdir() if p.is_dir()):
        sds = sorted(d for d in vd.iterdir() if (d / "hpm_pose.npz").is_file())
        avi = Path(a.videos) / (vd.name + ".avi"); key = vd.name.replace("_color", "")
        if not sds or not avi.is_file():
            continue
        sd = sds[-1]
        m = np.load(sd / "motion_raw.adm.npz")
        frames = L.read_frames(avi); W, H = 640, 480
        px = m["xy"][:, :, :2].astype(np.float32) * [W, H]; conf = m["conf"]
        kin = None
        if key in skels:
            try:
                kin = K.align(skels[key], sd)["k"]
            except Exception as e:
                print(key, "kinect align failed", e)
        n = min(len(frames), len(px))
        for i in range(n):
            okj = np.isfinite(px[i]).all(-1) & (conf[i] >= 0.5)
            b = L.boxes_from_keypoints(px[i], okj)
            if b is None:
                continue
            unit = 1.0
            if a.box == "upper":                       # same rule as live.py --hpm-box upper
                up = okj.copy(); up[13:] = False
                ub = L.boxes_from_keypoints(px[i], up, 0.15) if up.sum() >= 4 else None
                if ub is not None:
                    unit = max(b[2], b[3]) / max(ub[2], ub[3]); b = ub
            x0, y0, s = L.crop_params(b)
            fr = torch.from_numpy(frames[i]).to(device).permute(2, 0, 1).float() / 255
            x = L.batch_crops(fr, [(x0, y0, s)])
            c, p, fc, fp = both(net, x)
            to_crop = lambda q: (q - [x0, y0]) * s
            out["cand"].append(c[0]); out["prob"].append(p[0]); out["fcand"].append(fc[0]); out["fprob"].append(fp[0])
            out["mp"].append(to_crop(px[i, 5:13]).astype(np.float32)); out["mpv"].append(conf[i, 5:13] >= 0.5)
            out["kin"].append(to_crop(kin[i]).astype(np.float32) if kin is not None and i < len(kin) else np.full((8, 2), np.nan, np.float32))
            out["video"].append(vd.name); out["frame"].append(i); out["unit"].append(unit)
        print(vd.name, n, flush=True)
    return {k: (np.stack(v) if k not in ("video", "frame", "unit") else np.array(v)) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["dev", "utd"]); ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--models", default=str(HERE / "work" / "opstudy_20261211_v15"))
    ap.add_argument("--kind", default="FD"); ap.add_argument("--seeds", type=int, nargs="+", default=[416, 417, 418])
    ap.add_argument("--videos", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "RGB" / "RGB"))
    ap.add_argument("--skeleton", default=str(HERE.parents[1] / "data" / "capture_videos" / "public" / "utd_mhad" / "Skeleton"))
    ap.add_argument("--box", default="full", choices=["full", "upper"], help="utd only: crop box (upper = E-V33 zoom on the upper body)")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        f = out / f"{a.mode}_{a.kind}_seed{seed}.npz"
        if f.exists():
            print("exists, skip", f); continue
        net = L.load_net(Path(a.models) / "ckpt" / f"{a.kind}_seed{seed}" / "final.pt", a.kind, device)
        d = (dump_dev if a.mode == "dev" else dump_utd)(a, net, device, seed)
        np.savez_compressed(f, **d)
        print("saved", f, {k: v.shape for k, v in d.items()}, flush=True)


if __name__ == "__main__":
    main()
