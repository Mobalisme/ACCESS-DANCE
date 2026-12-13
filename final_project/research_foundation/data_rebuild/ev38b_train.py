"""E-V38 stage 2 (2026-12-13): the configuration chosen in stage 1, trained longer on ALL COCO train2017 images.

    python ev38b_train.py --data work/ev38_data/trainall --dev work/pose_coco5000 --out work/ev38b ^
        --run "name=S1,kind=FD@64x4u,steps=200000,aug=v1"

The training itself is the code of ev38_train.py: same sampler (4 of 16 people per batch with a raised wrist), same
augmentation (v1 / v2), same objective, AdamW 2e-3 with 500 warm-up steps and cosine to 0, human COCO labels only.
val1000 is never read.  What a long run needs is added here:
  - a restart file every --save-every steps (<out>/ckpt/<name>/last.pt: weights, optimizer, step, random state, curve).
    The same command continues from it; the protocol lists the steps at which a run was continued.  (On the GPU the
    numbers after a restart are not bit-identical to an uninterrupted run: cuDNN picks its own algorithms.)
  - 'init=<checkpoint>' in a run: start from existing weights of the same kind instead of random ones (recorded).
Held out exactly as in stage 1: 10 % of the images by the crc32 rule, never trained on.  Measured on
    select      the held-out people of the first --stage1-images images (20,000): the SAME people as 'select' of stage 1,
                so the protocol numbers of both stages can be compared directly
    select_all  all held-out people of this cache (only when that is a different set)
    coco_dev, uiw_dev   as before
These are development numbers; which model is used is decided on UTD take 1 by ev38b_utd_eval.py (rule written there).
New files only:  <out>/ckpt/<name>/final.pt + arch.json (+ last.pt),  <out>/protocol_<name>.json.  A finished run is skipped.
"""
import argparse, json, math, os, sys, time, zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import rgb_operator_study as ROS   # noqa: E402
import ev37_finetune as E37        # noqa: E402  (scores, show, is_raised: the same measurements as E-V37 / stage 1)
import ev38_train as T             # noqa: E402  (load_data, augment2, parse_run: the stage-1 code, unchanged)


def parse_run(text):
    init, parts = "", []
    for part in text.split(","):
        k, _, v = part.strip().partition("=")
        if k == "init":
            init = v
        else:
            parts.append(part)
    r = T.parse_run(",".join(parts))
    r["init"] = init
    if init and not Path(init).is_file():
        raise SystemExit(f"init checkpoint not found: {init}")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="prefix of the crop cache, e.g. work/ev38_data/trainall")
    ap.add_argument("--dev", required=True, help="pose_coco5000 folder (val2017/joints.csv, uiw/joints.csv): development sets")
    ap.add_argument("--out", required=True)
    ap.add_argument("--run", action="append", default=[], help='e.g. "name=S1,kind=FD@64x4u,steps=200000,aug=v1"')
    ap.add_argument("--holdout-frac", type=float, default=0.1)
    ap.add_argument("--stage1-images", type=int, default=20000, help="'select' = held-out people of the first N images (the stage-1 set)")
    ap.add_argument("--eval-every", type=int, default=20000)
    ap.add_argument("--save-every", type=int, default=5000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stop-after", type=int, default=0, help="self-test: stop as if interrupted after this many steps of this start")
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
        return 0
    t0 = time.time()
    crops, point, image_id, order = T.load_data(a.data)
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
    sel1 = np.flatnonzero(held & (img_rank < a.stage1_images))
    sets = {"select": [row(i) for i in sel1]}
    if int(held.sum()) != len(sel1):
        sets["select_all"] = [row(i) for i in np.flatnonzero(held)]
    sets["coco_dev"] = public_set(dev / "val2017/joints.csv", "test")
    if (dev / "uiw/joints.csv").is_file():
        sets["uiw_dev"] = public_set(dev / "uiw/joints.csv", "test")
    quick = {"select": sets["select"][:: max(1, len(sets["select"]) // 1000)], "coco_dev": sets["coco_dev"]}
    print(f"cache: {len(point)} people from {len(order)} images; kept aside {int(held.sum())} (of them in the first {a.stage1_images} images: {len(sel1)}); "
          f"with a raised wrist {int(raised.sum())} ({raised.mean():.3f})  [{time.time() - t0:.0f} s]", flush=True)

    for r in todo:
        name = r["name"]
        ck = out / "ckpt" / name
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
        aug = ROS.augment if r["aug"] == "v1" else T.augment2
        k, B = r["up"], r["batch"]
        start, curve, resumed, spent = 0, [], [], 0.0
        last = ck / "last.pt"
        print(f"\n== run {name}: {r['kind']} ({params:,} parameters), {r['steps']} steps, {len(train)} training people from the first {lim} images "
              f"(raised pool {len(pool)}), {k} of {B} raised per batch, aug {r['aug']}", flush=True)
        if last.is_file():
            sd = torch.load(last, map_location=device, weights_only=True)
            st = json.loads(sd["info"])
            if st["run"] != r:
                raise SystemExit(f"{name}: the restart file {last} was written with other settings:\n   then {st['run']}\n   now  {r}\n"
                                 "Use another name for the new run (nothing is overwritten).")
            net.load_state_dict(sd["net"]); opt.load_state_dict(sd["opt"])
            rng.bit_generator.state = st["rng"]
            start, curve, resumed, spent = st["step"], st["curve"], st["resumed_at"] + [st["step"]], st["seconds"]
            print(f"   continuing from step {start} (restart file of {st['saved']})", flush=True)
            del sd
        elif r["init"]:
            net.load_state_dict(torch.load(r["init"], map_location=device, weights_only=True))
            print(f"   starting from the weights of {r['init']}", flush=True)
        ck.mkdir(parents=True, exist_ok=True)
        t1 = time.time(); losses = []

        def save(step):
            info = dict(run=r, step=step, curve=curve, resumed_at=resumed, seconds=round(spent + time.time() - t1, 1),
                        rng=rng.bit_generator.state, saved=time.strftime("%Y-%m-%dT%H:%M:%S"))
            tmp = ck / "last.tmp.pt"
            torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "info": json.dumps(info)}, tmp)
            os.replace(tmp, last)                                   # one file, swapped in whole: a crash never leaves half a restart file

        for step in range(start + 1, r["steps"] + 1):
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
            if step == start + 200:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ms = (time.time() - t1) / 200 * 1000
                print(f"   {ms:.1f} ms per step -> about {ms * (r['steps'] - start) / 60000:.0f} min for the remaining {r['steps'] - start} steps", flush=True)
            if step % a.eval_every == 0 or step == r["steps"]:
                q = E37.scores(net, quick, device)
                pt = dict(step=step, loss=round(float(np.mean(losses[-a.eval_every:])), 4), select_pck01=q["select"]["pck01"], coco_dev_pck01=q["coco_dev"]["pck01"],
                          select_raised_close=q["select"]["wrists_raised"]["close"], minutes=round((spent + time.time() - t1) / 60, 1))
                curve.append(pt)
                print(f"   step {step:6d}  loss {pt['loss']:.3f}  select PCK@.1 {pt['select_pck01']:.3f}  COCO dev {pt['coco_dev_pck01']:.3f}  "
                      f"raised wrists close {pt['select_raised_close']}  [{pt['minutes']} min]", flush=True)
            if (step % a.save_every == 0 and step < r["steps"]) or (a.stop_after and step - start >= a.stop_after and step < r["steps"]):
                save(step)
                if a.stop_after and step - start >= a.stop_after:
                    print(f"   stopped after step {step} (self-test); the same command continues", flush=True)
                    return 3
        sec = spent + time.time() - t1
        torch.save(net.state_dict(), ck / "final.pt")
        (ck / "arch.json").write_text(json.dumps(dict(kind=r["kind"], parameters=params)), encoding="utf-8")
        after = E37.scores(net, sets, device)
        print(f"   {name} after {sec / 60:.1f} min:"); E37.show(name[:7], after)
        proto = dict(experiment="E-V38 stage 2: training from scratch on all images, longer", run=r, parameters=params, training_people=int(len(train)),
                     raised_pool=int(len(pool)), held_out_people=int(held.sum()), held_out_people_stage1=int(len(sel1)), stage1_images=a.stage1_images,
                     seconds=round(sec, 1), ms_per_step=round(sec / max(1, r["steps"]) * 1000, 2), curve=curve, resumed_at=resumed, after=after,
                     data=str(a.data), dev=str(a.dev), schedule=f"AdamW {r['lr']}, {r['warmup']} warm-up steps, cosine to 0, grad-norm clip 10, batch {B}",
                     labels="human COCO annotations only (no MediaPipe output)",
                     note="development numbers; val1000 is not read; 'select' = the same held-out people as in stage 1",
                     checkpoint=str(ck / "final.pt"), created=time.strftime("%Y-%m-%dT%H:%M:%S"))
        (out / f"protocol_{name}.json").write_text(json.dumps(proto, indent=1), encoding="utf-8")
        net = opt = None                                            # free the GPU memory before the next run
    print("\nwritten:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
