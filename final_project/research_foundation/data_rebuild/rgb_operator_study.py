"""HPM-Pose RGB-only operator study (Track B).  E-V1.

Question: does the way a network compares a location with its neighbours (lattice shape, neighbour
count, difference-based comparison, learned sampling positions) change how well it finds upper-body
joints in real RGB images?  Everything except the local operator is held fixed:
  - data: COCO train joints (all people, same as B_full) ; holdouts: COCO val sample + UIW sample
  - stem: Conv5x5/2 -> GN -> SiLU -> Conv3x3/2 -> GN -> SiLU  (128x128 crop -> 32x32 features, 40 ch)
  - two OPERATOR layers (40 -> 40, SiLU)  <-- the only thing that changes
  - head: 1x1 site scores (8 joints) + 1x1 sub-cell offset ; nearest-site cross-entropy + 0.25 smooth-L1
  - optimiser, steps, batch 16, seeds
Conditions
  A  square 3x3 (9 taps)                                   ordinary CNN
  B  square 7 taps (two opposite corners masked)            same neighbour count as hex, square geometry
  C  hex 7 taps on a true hexagonal lattice                 features resampled to offset-row hex sites (HexaConv idea)
  D  square + DIFF                                          our comparison operator on the square lattice
  E  hex + DIFF                                             our comparison operator on the hex lattice
  F  adaptive sampling (deformable conv v1, Dai et al. 2017) learned tap offsets - existing method, reference
  A0 the original CompetitionField at strength 0 (only one 3x3 operator layer) - link to E-P1..E-P5
DIFF (ours):  y_i = W_c f_i + sum_k W_k [ (f_k - f_i) * sigmoid(a * |f_k - f_i| + b) ]
  the neighbour enters only through its difference to the centre, and each difference is passed through
  an input-dependent, per-channel gate.  Because the gate depends on |f_k - f_i| the operator is not a
  linear convolution in disguise (a linear "W f_i + sum W_k (f_k - f_i)" would be).
Metrics (per holdout): PCK@0.05 / 0.1 via evaluation/score.py, top-16 candidate oracle (is a candidate
within PCK@0.05 at all = generation), selected-if-available (is the top-1 that candidate = selection),
parameters, train seconds, inference ms per crop.  Diagnostics: for 4 UIW crops, PNGs with the
difference-energy map (D/E), top-16 candidates and the chosen point per joint.
UIW is used to compare conditions, so it is a DEVELOPMENT set here, not a final test.
Run (PC, conda env ai_ml_final), from research_foundation/data_rebuild:
  python rgb_operator_study.py work/<data dir> work/<new out dir> --steps 3000 --seeds 416 417
Smoke test without data (CPU):  python rgb_operator_study.py --synthetic smoke_out --steps 20 --device cpu
"""
import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from pathlib import Path

H = W = 32           # square feature lattice
HEX_ROWS = 37        # 32 * 2/sqrt(3) rows -> same area on the hex lattice
J = 8                # shoulders, elbows, wrists, hips


# ------------------------------------------------------------------ lattices
def square_sites():
    y, x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    return torch.stack((x, y), -1).reshape(-1, 2).float() * 4 + 1.5


def hex_sites():
    r, c = torch.meshgrid(torch.arange(HEX_ROWS), torch.arange(W), indexing="ij")
    x = (c + 0.5 * (r % 2)) * 4 + 1.5
    y = r * 4 * math.sqrt(3) / 2 + 1.5
    return torch.stack((x, y), -1).reshape(-1, 2).float()


import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # research_foundation/ -> import hpm
from hpm.ops import (TapConv, DiffOp, SampledOp, SQ9, SQ7, HEX7, SQ9_F, SQ7_F, HEX_UNIT7)  # noqa: E402


class OperatorNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 5, 2, 2), nn.GroupNorm(4, 24), nn.SiLU(),
                                  nn.Conv2d(24, 40, 3, 2, 1), nn.GroupNorm(5, 40), nn.SiLU())
        self.hex = kind in ("C", "E")
        make = {"A": lambda: TapConv(40, SQ9, False), "B": lambda: TapConv(40, SQ7, False),
                "C": lambda: TapConv(40, HEX7, True), "D": lambda: DiffOp(40, SQ9, False),
                "E": lambda: DiffOp(40, HEX7, True),
                "F": lambda: SampledOp(40, SQ9_F, "free"),            # deformable conv v1 (existing)
                "A3": lambda: TapConv(40, SQ9, False),                # E-V2: deeper/wider control (params ~= F)
                "F7": lambda: SampledOp(40, SQ7_F, "free"),           # E-V2: deformable, 7 taps
                "FD": lambda: SampledOp(40, SQ9_F, "free", diff=True),  # E-V2: deformable + gated difference (ours)
                "F0": lambda: SampledOp(40, SQ9_F, "fixed"),          # E-V3: F's sampling code, positions fixed
                "DH": lambda: SampledOp(40, HEX_UNIT7, "affine"),     # E-V3: Dynamic Hexagonal, structured (ours)
                "DHF": lambda: SampledOp(40, HEX_UNIT7, "free"),      # E-V3: hexagon start, free offsets (deformable)
                "DHD": lambda: SampledOp(40, HEX_UNIT7, "affine", diff=True),
                "AD2": lambda: SampledOp(40, [(2 * x, 2 * y) for x, y in SQ9_F], "fixed"),   # E-V5: dilated x2 (receptive-field control)
                "AD4": lambda: SampledOp(40, [(4 * x, 4 * y) for x, y in SQ9_F], "fixed")}[kind]  # E-V5: dilated x4  # E-V3: DH + gated difference (ours)
        self.ops = nn.ModuleList([make() for _ in range(3 if kind == "A3" else 2)])
        self.sites, self.offset = nn.Conv2d(40, J, 1), nn.Conv2d(40, 2 * J, 1)
        self.register_buffer("site_xy", hex_sites() if self.hex else square_sites())
        if self.hex:   # sampling grid from the 32x32 square features onto hex sites (align_corners coords)
            u = (self.site_xy - 1.5) / 4 / (W - 1) * 2 - 1
            self.register_buffer("hex_grid", u.reshape(1, HEX_ROWS, W, 2))

    def forward(self, image, strength=0.):
        f = self.stem(image)
        if self.hex:
            f = F.grid_sample(f, self.hex_grid.expand(len(f), -1, -1, -1), align_corners=True)
        for op in self.ops:
            f = F.silu(op(f))
        self.last_features = f                     # (B,40,h,w) used by selection_study.py (evidence operator)
        n = len(f)
        logits = self.sites(f).flatten(2)
        delta = self.offset(f).reshape(n, J, 2, -1).transpose(2, 3).tanh() * 2
        return logits, self.site_xy[None, None] + delta


def objective(scores, sites, target):
    """Nearest-site cross-entropy + 0.25 smooth-L1 at that site (works for any lattice)."""
    valid = torch.isfinite(target).all(-1)
    t = target.nan_to_num()
    d = torch.cdist(t.reshape(-1, 1, 2), sites.detach().reshape(-1, sites.shape[2], 2)).squeeze(1)
    index = d.argmin(-1).reshape(t.shape[:2])
    rank = F.cross_entropy(scores.transpose(1, 2), index, reduction="none")
    loc = sites.gather(2, index[:, :, None, None].expand(-1, -1, 1, 2)).squeeze(2)
    corr = F.smooth_l1_loss(loc, t, reduction="none").mean(-1)
    return ((rank + .25 * corr) * valid).sum() / valid.sum().clamp_min(1)


# ------------------------------------------------------------------ training / evaluation
def to_batch(rows, device):
    x = torch.as_tensor(np.stack([r[0] for r in rows]), device=device).permute(0, 3, 1, 2).float() / 255
    y = torch.as_tensor(np.stack([r[1] for r in rows]), dtype=torch.float32, device=device)
    return x, y


FLIP = [1, 0, 3, 2, 5, 4, 7, 6]   # l/r swap for shoulders, elbows, wrists, hips


def augment(x, y, rng):
    """E-V7 (a): random horizontal flip (with left/right joint swap), scale 0.8-1.2 and rotation +-20 deg
    around the crop centre, applied to image and targets together."""
    n = len(x)
    flip = torch.as_tensor(rng.random(n) < .5, device=x.device)
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    y = y.clone()
    y[flip] = y[flip][:, FLIP]
    y[flip, :, 0] = 128 - y[flip, :, 0]
    s = torch.as_tensor(rng.uniform(.8, 1.2, n), dtype=x.dtype, device=x.device)
    a = torch.as_tensor(np.deg2rad(rng.uniform(-20, 20, n)), dtype=x.dtype, device=x.device)
    cos, sin = torch.cos(a), torch.sin(a)
    # output pixel p_out = s R (p_in - c) + c  ->  sample p_in = R^T (p_out - c) / s + c
    theta = torch.stack([torch.stack([cos / s, sin / s, torch.zeros_like(s)], -1),
                         torch.stack([-sin / s, cos / s, torch.zeros_like(s)], -1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    c = 64.0
    p = y - c
    y = torch.stack([s[:, None] * (cos[:, None] * p[..., 0] - sin[:, None] * p[..., 1]),
                     s[:, None] * (sin[:, None] * p[..., 0] + cos[:, None] * p[..., 1])], -1) + c
    out = (y < 0) | (y > 128)
    y[out.any(-1)] = float("nan")
    return x, y


def build_net(kind, device):
    if kind == "A0":
        from experiment import CompetitionField          # original Square model (hpm_field_v4)
        return CompetitionField().to(device)
    return OperatorNet(kind).to(device)


@torch.no_grad()
def mean_loss(net, rows, device):
    net.eval()
    tot, n = 0.0, 0
    for s in range(0, len(rows), 32):
        x, y = to_batch(rows[s:s + 32], device)
        lo, po = net(x, 0.)
        tot += float(objective(lo, po, y)) * len(x); n += len(x)
    net.train()
    return tot / max(1, n)


def train(kind, rows, steps, seed, device, aug=False, cosine=False, eval_every=0, evaluate=None, ckpt_dir=None):
    """evaluate(net) -> dict is called every eval_every steps (curves); checkpoints go to ckpt_dir."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_net(kind, device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps) if cosine else None
    net.train()
    t0, run, curve = time.time(), [], []
    for step in range(1, steps + 1):
        x, y = to_batch([rows[i] for i in rng.choice(len(rows), size=min(16, len(rows)), replace=False)], device)
        if aug:
            x, y = augment(x, y, rng)
        logits, pos = net(x, 0.)
        loss = objective(logits, pos, y)
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss")
        opt.zero_grad(); loss.backward(); opt.step()
        if sched:
            sched.step()
        run.append(float(loss.detach()))
        if eval_every and (step % eval_every == 0 or step == steps) and evaluate:
            point = dict(step=step, train_loss=float(np.mean(run[-eval_every:])), lr=opt.param_groups[0]["lr"], **evaluate(net))
            curve.append(point)
            net.train()
            if ckpt_dir:
                torch.save(net.state_dict(), Path(ckpt_dir) / f"step{step:06d}.pt")
    if device.type == "cuda":
        torch.cuda.synchronize()
    sec = time.time() - t0
    if ckpt_dir:
        torch.save(net.state_dict(), Path(ckpt_dir) / "final.pt")
    return net, sec, curve


@torch.no_grad()
def efficiency(net, device):
    """Peak GPU memory for a 32-crop inference batch and counted FLOPs for one crop
    (torch FlopCounterMode: matmul/conv/einsum are counted, grid_sample sampling is NOT counted)."""
    net.eval()
    x = torch.zeros(32, 3, 128, 128, device=device)
    mem = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device); torch.cuda.synchronize()
        net(x, 0.); torch.cuda.synchronize()
        mem = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
    flops = None
    try:
        from torch.utils.flop_counter import FlopCounterMode
        with FlopCounterMode(display=False) as fc:
            net(x[:1], 0.)
        flops = round(fc.get_total_flops() / 1e6, 1)
    except Exception:
        pass
    net.train()
    return dict(peak_mem_mb_batch32=mem, mflops_per_crop_counted=flops)


@torch.no_grad()
def tap_reach(net, rows, device):
    """Mean / 90th-percentile distance (feature cells, 1 cell = 4 crop px) from each site to its taps, per layer."""
    if not isinstance(net, OperatorNet):
        return None
    net.eval(); x, _ = to_batch(rows[:32], device); net(x, 0.)
    out = []
    for op in net.ops:
        if isinstance(op, SampledOp) and op.last_pos is not None:
            B, K, _, h, w = op.last_pos.shape
            yy, xx = torch.meshgrid(torch.arange(h, device=op.last_pos.device), torch.arange(w, device=op.last_pos.device), indexing="ij")
            d = (op.last_pos - torch.stack((xx, yy))[None, None]).norm(dim=2).flatten()
            out.append(dict(mean=round(float(d.mean()), 2), p90=round(float(d.quantile(.9)), 2)))
    return out or None


@torch.no_grad()
def candidates(net, rows, device):
    """Top-16 candidates per joint in crop pixels, plus inference ms per crop."""
    net.eval()
    out, t0 = [], time.time()
    for s in range(0, len(rows), 32):
        x, _ = to_batch(rows[s:s + 32], device)
        logits, pos = net(x, 0.)
        top = logits.topk(16, dim=-1).indices
        out.append(pos.gather(2, top[..., None].expand(-1, -1, -1, 2)).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    return np.concatenate(out), (time.time() - t0) * 1000 / max(1, len(rows))


def crop_metrics(cand, rows):
    """PCK in crop space normalised by the crop side of the person box (works for synthetic data too)."""
    top1, oracle = [], []
    for c, r in zip(cand, rows):
        scale = 128 / 1.25                                   # crop side = 1.25 x max bbox side
        for j in range(J):
            if np.isfinite(r[1][j]).all():
                e = np.linalg.norm(c[j] - r[1][j], axis=-1) / scale
                top1.append(e[0]); oracle.append(e.min())
    top1, oracle = np.array(top1), np.array(oracle)
    close = oracle <= .05
    return dict(pck005=float((top1 <= .05).mean()), pck01=float((top1 <= .1).mean()),
                oracle_within_005=float(close.mean()),
                selected_if_available=float((top1[close] <= .05).mean()) if close.any() else None, n=int(len(top1)))


def save_diagnostics(net, rows, path, device, S=4):
    """Per crop: top-16 candidates (yellow), chosen point (red), truth (green box); for sampled operators the
    last layer's taps at the site nearest each joint (grey = initial pattern, cyan = learned); right panel =
    difference-energy map for difference operators."""
    from PIL import Image, ImageDraw
    x, _ = to_batch(rows, device)
    with torch.no_grad():
        logits, pos = net(x, 0.)
    top = logits.topk(16, dim=-1).indices
    cand = pos.gather(2, top[..., None].expand(-1, -1, -1, 2)).cpu().numpy()
    energy, pos, base = None, None, None
    if isinstance(net, OperatorNet):
        last = net.ops[-1]
        if isinstance(last, DiffOp):
            energy = last.last_energy.cpu().numpy()
        if isinstance(last, SampledOp):
            pos = last.last_pos.cpu().numpy()                     # (B,K,2,H,W) feature cells
            base = last.base.cpu().numpy()
            if last.diff:
                energy = last.gd.last_energy.cpu().numpy()
    tiles = []
    for i, r in enumerate(rows):
        im = Image.fromarray(r[0]).resize((128 * S, 128 * S))
        dr = ImageDraw.Draw(im)
        for j in range(J):
            for k, (cx, cy) in enumerate(cand[i, j]):
                rad = 4 if k == 0 else 1.5
                col = (255, 60, 60) if k == 0 else (255, 220, 0)
                dr.ellipse([cx * S - rad, cy * S - rad, cx * S + rad, cy * S + rad], fill=col)
            if np.isfinite(r[1][j]).all():
                gx, gy = r[1][j] * S
                dr.rectangle([gx - 3, gy - 3, gx + 3, gy + 3], outline=(0, 255, 0), width=2)
                if pos is not None:    # sampling taps of the site nearest this joint: grey = initial, cyan = learned
                    cx = int(np.clip(round((r[1][j][0] - 1.5) / 4), 0, W - 1)); cy = int(np.clip(round((r[1][j][1] - 1.5) / 4), 0, H - 1))
                    sx, sy = (cx * 4 + 1.5) * S, (cy * 4 + 1.5) * S
                    for k in range(pos.shape[1]):
                        bx, by = ((cx + base[k, 0]) * 4 + 1.5) * S, ((cy + base[k, 1]) * 4 + 1.5) * S
                        lx, ly = (pos[i, k, 0, cy, cx] * 4 + 1.5) * S, (pos[i, k, 1, cy, cx] * 4 + 1.5) * S
                        dr.ellipse([bx - 1.5, by - 1.5, bx + 1.5, by + 1.5], fill=(150, 150, 150))
                        dr.line([sx, sy, lx, ly], fill=(0, 220, 255), width=1)
                        dr.ellipse([lx - 2, ly - 2, lx + 2, ly + 2], outline=(0, 220, 255))
        row = [np.asarray(im)]
        if energy is not None:
            e = energy[i]; e = (e - e.min()) / (np.ptp(e) + 1e-6)
            row.append(np.asarray(Image.fromarray((e * 255).astype(np.uint8)).resize((128 * S, 128 * S)).convert("RGB")))
        tiles.append(np.concatenate(row, 1))
    Image.fromarray(np.concatenate(tiles, 0)).save(path)


def synthetic(n, seed):
    """Stick figures on noise - only to exercise the code path, never for results."""
    from PIL import Image, ImageDraw
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        im = Image.fromarray(rng.integers(0, 80, (128, 128, 3), dtype=np.uint8))
        dr = ImageDraw.Draw(im)
        sh = np.array([[44, 40], [84, 40]]) + rng.normal(0, 4, (2, 2))
        el = sh + [[-10, 25], [10, 25]] + rng.normal(0, 8, (2, 2))
        wr = el + [[0, 25], [0, 25]] + rng.normal(0, 10, (2, 2))
        hp = np.array([[50, 95], [78, 95]]) + rng.normal(0, 3, (2, 2))
        pts = np.stack([sh[0], sh[1], el[0], el[1], wr[0], wr[1], hp[0], hp[1]]).astype(np.float32)
        for a, b in ((0, 1), (0, 2), (2, 4), (1, 3), (3, 5), (0, 6), (1, 7), (6, 7)):
            dr.line([tuple(pts[a]), tuple(pts[b])], fill=(230, 200, 170), width=5)
        rows.append((np.asarray(im), pts, "synthetic", 0, np.zeros(2, np.float32), 1.0, None))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="<data dir> <out dir>, or just <out dir> with --synthetic")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[416, 417])
    ap.add_argument("--conditions", nargs="+", default=["A0", "A", "B", "C", "D", "E", "F"],
                    help="E-V2: A3 F7 FD | E-V3: F0 (F with fixed positions), DH (dynamic hexagon, affine), "
                         "DHF (hexagon start, free offsets), DHD (DH + gated difference) | E-V5 controls: AD2, AD4 (fixed dilated "
                         "taps x2 / x4 = larger receptive field without learning positions). Operators: hpm/ops.py")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--augment", action="store_true", help="E-V7: flip / scale / rotation augmentation")
    ap.add_argument("--cosine", action="store_true", help="E-V7: cosine learning-rate decay")
    ap.add_argument("--eval-every", type=int, default=0, help="E-V8: record curves (train/val loss, PCK, existence, "
                    "selection) and save a checkpoint every N steps")
    ap.add_argument("--holdout-frac", type=float, default=0.0, help="E-V8: fraction of training IMAGES kept out of "
                    "backbone training as 'select_train' for selection_study.py (selectors learn only from these)")
    ap.add_argument("--save-ckpt", action="store_true", help="save final (and periodic) checkpoints under <out>/ckpt")
    a = ap.parse_args()
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if a.synthetic:
        out = Path(a.paths[0]); train_rows = synthetic(256, 0); holdout = {"synthetic_dev": synthetic(48, 1)}
        train_rows = [(r[0], r[1], f"syn{i}", *r[3:]) for i, r in enumerate(train_rows)]
        conds = [c for c in a.conditions if c != "A0"]
    else:
        import sys
        from pose_data import ROOT, WORK
        sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
        from train_square import public_set
        data, out = Path(a.paths[0]), Path(a.paths[1])
        out.resolve().relative_to(WORK.resolve())
        train_rows = public_set(data / "train2017/joints.csv", "train")
        holdout = {"coco2017_val": public_set(data / "val2017/joints.csv", "test")}
        if (data / "uiw/joints.csv").is_file():
            holdout["uiw_sample_dev"] = public_set(data / "uiw/joints.csv", "test")
        conds = a.conditions
    select_rows = []
    if a.holdout_frac > 0:   # split by image id so people from one image stay together
        import zlib
        keep = lambda r: (zlib.crc32(str(r[2]).encode()) % 1000) >= a.holdout_frac * 1000
        select_rows = [r for r in train_rows if not keep(r)]
        train_rows = [r for r in train_rows if keep(r)]
    out.mkdir(parents=True, exist_ok=False)
    (out / "protocol.json").write_text(json.dumps(dict(train_people=len(train_rows), steps=a.steps, seeds=a.seeds,
                                                       augment=a.augment, cosine=a.cosine,
                                                       conditions=conds, holdouts=sorted(holdout), device=str(device),
                                                       select_train_people=len(select_rows), holdout_frac=a.holdout_frac,
                                                       eval_every=a.eval_every,
                                                       note="UIW is a development set in this study"), indent=1))
    results = []
    for seed in a.seeds:
        for kind in conds:
            ck = None
            if a.save_ckpt or a.eval_every:
                ck = out / "ckpt" / f"{kind}_seed{seed}"; ck.mkdir(parents=True, exist_ok=True)

            def evaluate(net_):
                res = {}
                if select_rows:
                    res["select_train_loss"] = mean_loss(net_, select_rows, device)
                for nm, rw in holdout.items():
                    res[f"{nm}_loss"] = mean_loss(net_, rw, device)
                    cm = crop_metrics(candidates(net_, rw, device)[0], rw)
                    res.update({f"{nm}_{k}": v for k, v in cm.items() if k != "n"})
                return res
            net, sec, curve = train(kind, train_rows, a.steps, seed, device, a.augment, a.cosine,
                                    a.eval_every, evaluate, ck)
            if curve:
                (out / f"curve_{kind}_seed{seed}.json").write_text(json.dumps(curve, indent=1))
                last = curve[-1]
                print(f"    curve {kind} seed {seed}: " + " | ".join(
                    f"{c['step']}: train {c['train_loss']:.2f} val {c.get('coco2017_val_loss', c.get('synthetic_dev_loss', 0)):.2f} "
                    f"PCK.1 {c.get('coco2017_val_pck01', c.get('synthetic_dev_pck01', 0)):.3f}" for c in curve), flush=True)
            npar = sum(p.numel() for p in net.parameters())
            eff = efficiency(net, device)
            reach = tap_reach(net, list(holdout.values())[0], device)
            for name, rows in holdout.items():
                cand, ms = candidates(net, rows, device)
                m = crop_metrics(cand, rows)
                if not a.synthetic:     # official scorer in original image pixels
                    from score import score_pose
                    preds, truth = [], []
                    for c, r in zip(cand, rows):
                        px = c[:, 0] / r[5] + r[4]
                        for p, ref in zip(px, r[6]):
                            pr = {k: ref[k] for k in ("recording", "person", "frame", "joint")}
                            pr.update(x_px=str(p[0]), y_px=str(p[1])); preds.append(pr); truth.append(ref)
                    m["official"] = score_pose(truth, preds, "test", "human")["overall"]
                results.append(dict(condition=kind, seed=seed, data=name, params=npar, train_s=round(sec, 1),
                                    infer_ms_per_crop=round(ms, 3), tap_reach_cells=reach, **eff, **m))
                print(f"{kind:3s} seed {seed} {name:16s} PCK@.05 {m['pck005']:.3f} PCK@.1 {m['pck01']:.3f} "
                      f"oracle {m['oracle_within_005']:.3f} select {m['selected_if_available']} "
                      f"params {npar} {sec:.0f}s {ms:.2f}ms/crop mem {eff['peak_mem_mb_batch32']}MB "
                      f"MFLOPs {eff['mflops_per_crop_counted']}" + (f" reach {reach}" if reach else ""), flush=True)
            if seed == a.seeds[0]:
                diag = list(holdout.values())[-1][:4]
                save_diagnostics(net, diag, out / f"diag_{kind}.png", device)
            (out / "operator_results.json").write_text(json.dumps(results, indent=1))
