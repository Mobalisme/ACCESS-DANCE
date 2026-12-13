"""E-V18s helper: where do the learned taps of FB6 (E-V17) actually go?

For every FB6 checkpoint (one per seed) and every sampled layer, the learned tap offsets (tap position minus
its site, in feature cells) are collected over TRAIN crops (never the dev or test sets) and summarised per tap:
  mean_xy      mean offset vector                       -> MF6 (fixed taps at the average learned place)
  dir_x_dist   unit mean direction x mean |offset|       -> MR6 (fixed taps at the learned distance)
  mean_dist, p90_dist, spread (std of the offset per axis = how much the tap moves between places/images)
Output JSON: {seed: {layer: {...}}}, used by rgb_operator_study.py --taps-json.
  python -B tap_stats.py work/pose_coco5000 work/opstudy_20261211_v17/ckpt work/tap_stats_FB6_v17.json
"""
import json, sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
import importlib.util  # noqa: E402
spec = importlib.util.spec_from_file_location("ros", HERE / "rgb_operator_study.py")
ros = importlib.util.module_from_spec(spec); spec.loader.exec_module(ros)


def main():
    data, ckdir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if out.exists():
        sys.exit(f"{out} exists - not overwriting")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if data.name == "synthetic":
        rows = ros.synthetic(256, 0)
    else:
        from pose_data import ROOT
        sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
        from train_square import public_set
        rows = public_set(data / "train2017/joints.csv", "train")
        rows = [rows[i] for i in np.random.default_rng(0).choice(len(rows), size=min(512, len(rows)), replace=False)]
    res = {}
    for ck in sorted(ckdir.glob("FB6_seed*/final.pt")):
        seed = ck.parent.name.split("seed")[1]
        net = ros.OperatorNet("FB6").to(device).eval()
        net.load_state_dict(torch.load(ck, map_location="cpu"))
        offs = {i: [] for i in range(len(net.ops))}
        with torch.no_grad():
            for s in range(0, len(rows), 64):
                x, _ = ros.to_batch(rows[s:s + 64], device)
                net(x, 0.)
                for i, op in enumerate(net.ops):
                    P = op.last_pos                                    # (B, K, 2, H, W)
                    B, K, _, h, w = P.shape
                    yy, xx = torch.meshgrid(torch.arange(h, device=P.device), torch.arange(w, device=P.device), indexing="ij")
                    o = (P - torch.stack((xx, yy))[None, None]).permute(1, 0, 3, 4, 2).reshape(K, -1, 2)
                    offs[i].append(o.cpu().numpy())
        res[seed] = {}
        for i, lst in offs.items():
            o = np.concatenate(lst, 1)                                 # (K, N, 2)
            mean = o.mean(1); dist = np.linalg.norm(o, axis=-1)
            unit = mean / np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-9)
            dxd = unit * dist.mean(1)[:, None]
            dxd[np.linalg.norm(mean, axis=-1) < 1e-6] = 0              # the centre-like tap stays at the centre
            res[seed][str(i)] = dict(mean_xy=mean.round(4).tolist(), dir_x_dist=dxd.round(4).tolist(),
                                     mean_dist=dist.mean(1).round(3).tolist(), p90_dist=np.percentile(dist, 90, axis=1).round(3).tolist(),
                                     spread_xy=o.std(1).round(3).tolist(), n_offsets=int(o.shape[1]))
            print(f"seed {seed} layer {i}: mean |offset| per tap {np.round(dist.mean(1), 2).tolist()}  "
                  f"|mean offset| {np.round(np.linalg.norm(mean, axis=-1), 2).tolist()}  spread {np.round(o.std(1).mean(1), 2).tolist()}", flush=True)
    out.write_text(json.dumps(dict(source=str(ckdir), crops="train (512 random people, seed 0)", stats=res), indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
