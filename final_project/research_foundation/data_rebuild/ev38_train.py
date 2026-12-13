"""E-V38 (2026-12-13): train HPM-Pose from scratch with more data, a proper schedule and (optionally) a larger net.

    python ev38_train.py --data work/ev38_data/train20000 --dev work/pose_coco5000 --out work/ev38 ^
        --run "name=A,kind=FD@64x4u,steps=60000" --run "name=B,kind=FD,steps=60000" ...

What is known (EXPERIMENTS: E-V13, E-V36b, E-V37):
  - 1,000 -> 5,000 images gave +2..4 points and the curve was still rising at 36,000 steps: data and steps both help;
  - finishing with a decaying learning rate alone cut the gross errors on video (E-V37 control);
  - the arm is drawn hanging when it is raised: with two operator layers on a 32x32 lattice a wrist site cannot see the
    shoulder and elbow it belongs to; raised wrists are only 11 % of the labelled wrists.
What a run can change (one line per run):
    kind    FD (as before, 56,932 parameters)  |  FD@64x4  wider and deeper  |  FD@64x4u  + coarse context path
            (the same HPM operator on 16x16 and 8x8 copies of the features; rgb_operator_study.parse_arch)
    steps   AdamW 2e-3, 500 warm-up steps, cosine to 0 (the original training kept 2e-3 to the end)
    images  first N images of the cache (5000 = exactly the people of work/pose_coco5000)
    up      people with a raised wrist per batch of 16 (4 = 'up25', the E-V37 choice; 0 = uniform)
    aug     v1 = as before (flip, scale 0.8-1.2, rotation +-20)
            v2 = flip, scale 0.75-1.3, rotation +-35, shift +-10 % of the crop, brightness / contrast / colour gain,
                 motion blur (15 %), one erased rectangle (25 %): for boxes that are not the labelled box, moving arms
                 and covered joints.  Labels are human COCO annotations in every case: no MediaPipe output is used.
Held out exactly as before: 10 % of the training images by the crc32 rule ('select'), never trained on.  Measured on
select, COCO dev and UIW dev: PCK@0.05 / 0.1 and raised / lowered wrists (close, gross, any16), as in E-V37.
val1000 is never read.  These are development numbers; which model is used is decided on UTD take 1 by ev38_utd_eval.py.
New files only:  <out>/ckpt/<name>/final.pt + arch.json,  <out>/protocol_<name>.json.  An existing run is skipped.
"""
import argparse, json, math, sys, time, zlib
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rgb_operator_study as ROS   # noqa: E402
import ev37_finetune as E37        # noqa: E402  (scores, show, is_raised: the same measurements as E-V37)

DEFAULT = dict(kind="FD", steps=60000, images=0, up=4, aug="v1", lr=2e-3, warmup=500, batch=16, seed=417)


def parse_run(text):
    r = dict(DEFAULT)
    for part in text.split(","):
        k, _, v = part.strip().partition("=")
        if k not in r and k != "name":
            raise SystemExit(f"unknown run setting {k!r} in {text!r}")
        r[k] = v if k in ("name", "kind", "aug") else (float(v) if k == "lr" else int(v))
    if "name" not in r:
        raise SystemExit(f"a run needs name=...: {text}")
    if r["aug"] not in ("v1", "v2") or not 0 <= r["up"] < r["batch"]:
        raise SystemExit(f"bad run: {text}")
    ROS.parse_arch(r["kind"])
    return r


def load_data(prefix):
    """Crop cache of ev38_data.py -> rows (crop, joints in crop px, recording) like train_square.public_set."""
    prefix = Path(prefix)
    crops = np.load(str(prefix) + "_crops.npy", mmap_mode="r")
    meta = np.load(str(prefix) + "_meta.npz")
    point, image_id, order = meta["point"], meta["image_id"], meta["order"]
    if len(crops) != len(point):
        raise SystemExit("crop cache and meta do not match")
    return crops, point, image_id, order


def augment2(x, y, rng, geo=True, photo=True):
    """E-V38 'v2'.  x (B,3,128,128) in 0..1, y (B,8,2) crop px with NaN = not labelled.  Image and joints move together."""
    n = len(x)
    dev, dt = x.device, x.dtype
    if geo:
        flip = torch.as_tensor(rng.random(n) < .5, device=dev)
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        y = y.clone()
        y[flip] = y[flip][:, ROS.FLIP]
        y[flip, :, 0] = 128 - y[flip, :, 0]
        s = torch.as_tensor(rng.uniform(.75, 1.3, n), dtype=dt, device=dev)
        a = torch.as_tensor(np.deg2rad(rng.uniform(-35, 35, n)), dtype=dt, device=dev)
        t = torch.as_tensor(rng.uniform(-12.8, 12.8, (n, 2)), dtype=dt, device=dev)          # +-10 % of the crop, in px
        cos, sin = torch.cos(a), torch.sin(a)
        tx, ty = t[:, 0] / 64, t[:, 1] / 64
        # output pixel p_out = s R (p_in - c) + c + t   ->   sample p_in = R^T (p_out - c - t) / s + c
        theta = torch.stack([torch.stack([cos / s, sin / s, -(cos * tx + sin * ty) / s], -1),
                             torch.stack([-sin / s, cos / s, -(-sin * tx + cos * ty) / s], -1)], 1)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
        p = y - 64.0
        y = torch.stack([s[:, None] * (cos[:, None] * p[..., 0] - sin[:, None] * p[..., 1]) + t[:, :1],
                         s[:, None] * (sin[:, None] * p[..., 0] + cos[:, None] * p[..., 1]) + t[:, 1:]], -1) + 64.0
        out = (y < 0) | (y > 128)
        y[out.any(-1)] = float("nan")
    if photo:
        gain = torch.as_tensor(rng.uniform(.75, 1.3, (n, 1, 1, 1)), dtype=dt, device=dev)       # contrast
        bias = torch.as_tensor(rng.uniform(-.15, .15, (n, 1, 1, 1)), dtype=dt, device=dev)      # brightness
        col = torch.as_tensor(rng.uniform(.92, 1.08, (n, 3, 1, 1)), dtype=dt, device=dev)       # colour cast
        m = x.mean((1, 2, 3), keepdim=True)
        x = (((x - m) * gain + m + bias) * col).clamp(0, 1)
        for i in np.flatnonzero(rng.random(n) < .15):                                           # motion blur: a short line kernel
            L, ang = int(rng.choice([3, 5, 7, 9])), rng.uniform(0, np.pi)
            k = torch.zeros(9, 9, dtype=dt, device=dev)
            for u in np.linspace(-(L - 1) / 2, (L - 1) / 2, 2 * L + 1):
                k[int(round(4 + u * np.sin(ang))), int(round(4 + u * np.cos(ang)))] = 1
            k = (k / k.sum())[None, None].expand(3, 1, 9, 9)
            x[i:i + 1] = F.conv2d(F.pad(x[i:i + 1], (4, 4, 4, 4), mode="replicate"), k, groups=3)
        for i in np.flatnonzero(rng.random(n) < .25):                                           # one covered rectangle
            w, h = int(rng.integers(10, 37)), int(rng.integers(10, 37))
            x0, y0 = int(rng.integers(0, 128 - w)), int(rng.integers(0, 128 - h))
            x[i, :, y0:y0 + h, x0:x0 + w] = torch.as_tensor(rng.uniform(0, 1, (3, 1, 1)), dtype=dt, device=dev)
    return x, y


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="prefix of the crop cache, e.g. work/ev38_data/train20000")
    ap.add_argument("--dev", required=True, help="pose_coco5000 folder (val2017/joints.csv, uiw/joints.csv): development sets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", default=[], help='e.g. "name=A,kind=FD@64x4u,steps=60000,images=20000,up=4,aug=v1"')
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=10000)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    runs = [parse_run(t) for t in a.run]
    if not runs:
        raise SystemExit("no --run given")
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    todo = [r for r in runs if not (out / "ckpt" / r["name"] / "final.pt").exists()]
    for r in runs:
        if r not in todo:
            print(f"exists, skip {r['name']} (nothing is overwritten)")
    if not todo:
        return
    t0 = time.time()
    crops, point, image_id, order = load_data(a.data)
    rec = np.array([f"coco2017/{i}" for i in image_id])
    held = np.array([(zlib.crc32(r.encode()) % 1000) < a.holdout_frac * 1000 for r in rec])       # the original split rule
    raised = np.array([any(E37.is_raised(p)) for p in point])
    rank = {int(v): k for k, v in enumerate(order)}
    img_rank = np.array([rank[int(i)] for i in image_id])
    row = lambda i: (crops[i], point[i], rec[i])
    from pose_data import ROOT
    sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
    from train_square import public_set
    dev = Path(a.dev)
    sel_idx = np.flatnonzero(held)
    sets = {"select": [row(i) for i in sel_idx], "coco_dev": public_set(dev / "val2017/joints.csv", "test")}
    if (dev / "uiw/joints.csv").is_file():
        sets["uiw_dev"] = public_set(dev / "uiw/joints.csv", "test")
    quick = {"select": sets["select"][:: max(1, len(sets["select"]) // 1000)], "coco_dev": sets["coco_dev"]}
    print(f"cache: {len(point)} people from {len(order)} images; kept aside (select) {int(held.sum())}; "
          f"with a raised wrist {int(raised.sum())} ({raised.mean():.3f})  [{time.time() - t0:.0f} s]", flush=True)

    for r in todo:
        name = r["name"]
        lim = r["images"] or len(order)
        ok = (~held) & (img_rank < lim)
        train = np.flatnonzero(ok); pool = np.flatnonzero(ok & raised)
        if len(train) < r["batch"] or (r["up"] and len(pool) < r["up"]):
            raise SystemExit(f"{name}: too few people ({len(train)} / raised {len(pool)})")
        torch.manual_seed(r["seed"]); rng = np.random.default_rng(r["seed"])
        net = ROS.build_net(r["kind"], device); net.train()
        params = sum(p.numel() for p in net.parameters())
        opt = torch.optim.AdamW(net.parameters(), lr=r["lr"])
        lr_at = lambda s: r["lr"] * (s / r["warmup"] if s < r["warmup"] else 0.5 * (1 + math.cos(math.pi * (s - r["warmup"]) / max(1, r["steps"] - r["warmup"]))))
        aug = ROS.augment if r["aug"] == "v1" else augment2
        k, B = r["up"], r["batch"]
        print(f"\n== run {name}: {r['kind']} ({params:,} parameters), {r['steps']} steps, {len(train)} training people from the first {lim} images "
              f"(raised pool {len(pool)}), {k} of {B} raised per batch, aug {r['aug']}", flush=True)
        t1 = time.time(); losses = []; curve = []
        for step in range(1, r["steps"] + 1):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            ids = list(train[rng.integers(0, len(train), B - k)])
            if k:
                ids += list(pool[rng.integers(0, len(pool), k)])
            x, y = ROS.to_batch([row(i) for i in sorted(ids)], device)
            x, y = aug(x, y, rng)
            logits, pos = net(x, 0.)
            loss = ROS.objective(logits, pos, y)
            if not torch.isfinite(loss):
                raise SystemExit(f"{name}: non-finite loss at step {step}")
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 10.0)
            opt.step(); losses.append(float(loss.detach()))
            if step == 200:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ms = (time.time() - t1) / 200 * 1000
                print(f"   {ms:.1f} ms per step -> about {ms * r['steps'] / 60000:.0f} min for this run", flush=True)
            if step % a.eval_every == 0 or step == r["steps"]:
                q = E37.scores(net, quick, device)
                pt = dict(step=step, loss=round(float(np.mean(losses[-a.eval_every:])), 4), select_pck01=q["select"]["pck01"], coco_dev_pck01=q["coco_dev"]["pck01"],
                          select_raised_close=q["select"]["wrists_raised"]["close"], minutes=round((time.time() - t1) / 60, 1))
                curve.append(pt)
                print(f"   step {step:6d}  loss {pt['loss']:.3f}  select PCK@.1 {pt['select_pck01']:.3f}  COCO dev {pt['coco_dev_pck01']:.3f}  "
                      f"raised wrists close {pt['select_raised_close']}  [{pt['minutes']} min]", flush=True)
        sec = time.time() - t1
        ck = out / "ckpt" / name; ck.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), ck / "final.pt")
        (ck / "arch.json").write_text(json.dumps(dict(kind=r["kind"], parameters=params)), encoding="utf-8")
        after = E37.scores(net, sets, device)
        print(f"   {name} after {sec / 60:.1f} min:"); E37.show(name[:7], after)
        proto = dict(experiment="E-V38 training from scratch", run=r, parameters=params, training_people=int(len(train)), raised_pool=int(len(pool)),
                     held_out_people=int(held.sum()), seconds=round(sec, 1), ms_per_step=round(sec / r["steps"] * 1000, 2), curve=curve, after=after,
                     data=str(a.data), dev=str(a.dev), schedule=f"AdamW {r['lr']}, {r['warmup']} warm-up steps, cosine to 0, grad-norm clip 10, batch {B}",
                     labels="human COCO annotations only (no MediaPipe output)", note="development numbers; val1000 is not read",
                     checkpoint=str(ck / "final.pt"), created=time.strftime("%Y-%m-%dT%H:%M:%S"))
        (out / f"protocol_{name}.json").write_text(json.dumps(proto, indent=1), encoding="utf-8")
        del net, opt
    print("\nwritten:", out)


if __name__ == "__main__":
    main()
