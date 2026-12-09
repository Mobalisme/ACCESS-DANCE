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


SQ9 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
SQ7 = [t for t in SQ9 if t not in ((-1, 1), (1, -1))]
# hex taps on offset rows (odd rows shifted right by half a cell): (even-row offset, odd-row offset)
HEX7 = [((-1, -1), (-1, 0)), ((-1, 0), (-1, 1)), ((0, -1), (0, -1)), ((0, 0), (0, 0)), ((0, 1), (0, 1)),
        ((1, -1), (1, 0)), ((1, 0), (1, 1))]


def neighbours(f, taps, hex_lattice):
    """Stack of neighbour feature maps, one per tap: (B, K, C, H, W). Zero outside the lattice."""
    B, C, h, w = f.shape
    p = F.pad(f, (1, 1, 1, 1))
    odd = (torch.arange(h, device=f.device) % 2 == 1)[None, None, :, None]
    out = []
    for t in taps:
        if hex_lattice:
            (ey, ex), (oy, ox) = t
            even_n = p[:, :, 1 + ey:1 + ey + h, 1 + ex:1 + ex + w]
            odd_n = p[:, :, 1 + oy:1 + oy + h, 1 + ox:1 + ox + w]
            out.append(torch.where(odd, odd_n, even_n))
        else:
            dy, dx = t
            out.append(p[:, :, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w])
    return torch.stack(out, 1)


class TapConv(nn.Module):
    """Linear operator over an explicit tap list (square 9, square 7, hex 7)."""
    def __init__(self, c, taps, hex_lattice):
        super().__init__()
        self.taps, self.hex = taps, hex_lattice
        self.w = nn.Parameter(torch.randn(len(taps), c, c) / math.sqrt(c * len(taps)))
        self.b = nn.Parameter(torch.zeros(c))

    def forward(self, f):
        n = neighbours(f, self.taps, self.hex)
        return torch.einsum("bkchw,koc->bohw", n, self.w) + self.b[None, :, None, None]


class DiffOp(nn.Module):
    """Ours: centre term + gated neighbour differences (see module docstring)."""
    def __init__(self, c, taps, hex_lattice):
        super().__init__()
        self.taps, self.hex = taps, hex_lattice
        self.centre = nn.Conv2d(c, c, 1)
        self.w = nn.Parameter(torch.randn(len(taps), c, c) / math.sqrt(c * len(taps)))
        self.a = nn.Parameter(torch.ones(c))
        self.b = nn.Parameter(torch.zeros(c))
        self.last_energy = None

    def forward(self, f):
        d = neighbours(f, self.taps, self.hex) - f[:, None]
        g = torch.sigmoid(self.a[None, None, :, None, None] * d.abs() + self.b[None, None, :, None, None])
        self.last_energy = d.abs().mean((1, 2)).detach()          # difference energy per site (B,H,W)
        return self.centre(f) + torch.einsum("bkchw,koc->bohw", d * g, self.w)


class Deform(nn.Module):
    """Deformable conv v1 (Dai et al. 2017): 3x3 taps with learned per-site offsets, bilinear sampling."""
    def __init__(self, c):
        super().__init__()
        self.off = nn.Conv2d(c, 18, 3, padding=1)
        nn.init.zeros_(self.off.weight); nn.init.zeros_(self.off.bias)
        self.w = nn.Parameter(torch.randn(9, c, c) / math.sqrt(9 * c))
        self.b = nn.Parameter(torch.zeros(c))

    def forward(self, f):
        B, C, h, w = f.shape
        off = self.off(f).reshape(B, 9, 2, h, w)
        y, x = torch.meshgrid(torch.arange(h, device=f.device), torch.arange(w, device=f.device), indexing="ij")
        samples = []
        for k, (dy, dx) in enumerate(SQ9):
            gx = (x + dx + off[:, k, 0]) / (w - 1) * 2 - 1
            gy = (y + dy + off[:, k, 1]) / (h - 1) * 2 - 1
            samples.append(F.grid_sample(f, torch.stack((gx, gy), -1), align_corners=True, padding_mode="zeros"))
        return torch.einsum("bkchw,koc->bohw", torch.stack(samples, 1), self.w) + self.b[None, :, None, None]


class OperatorNet(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        self.stem = nn.Sequential(nn.Conv2d(3, 24, 5, 2, 2), nn.GroupNorm(4, 24), nn.SiLU(),
                                  nn.Conv2d(24, 40, 3, 2, 1), nn.GroupNorm(5, 40), nn.SiLU())
        self.hex = kind in ("C", "E")
        make = {"A": lambda: TapConv(40, SQ9, False), "B": lambda: TapConv(40, SQ7, False),
                "C": lambda: TapConv(40, HEX7, True), "D": lambda: DiffOp(40, SQ9, False),
                "E": lambda: DiffOp(40, HEX7, True), "F": lambda: Deform(40)}[kind]
        self.ops = nn.ModuleList([make(), make()])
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


def train(kind, rows, steps, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if kind == "A0":
        from experiment import CompetitionField          # original Square model (hpm_field_v4)
        net = CompetitionField().to(device)
    else:
        net = OperatorNet(kind).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3)
    net.train()
    t0 = time.time()
    for _ in range(steps):
        x, y = to_batch([rows[i] for i in rng.choice(len(rows), size=min(16, len(rows)), replace=False)], device)
        logits, pos = net(x, 0.)
        loss = objective(logits, pos, y)
        if not torch.isfinite(loss):
            raise ValueError("non-finite loss")
        opt.zero_grad(); loss.backward(); opt.step()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return net, time.time() - t0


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


def save_diagnostics(net, rows, path, device):
    from PIL import Image, ImageDraw
    x, _ = to_batch(rows, device)
    with torch.no_grad():
        logits, pos = net(x, 0.)
    top = logits.topk(16, dim=-1).indices
    cand = pos.gather(2, top[..., None].expand(-1, -1, -1, 2)).cpu().numpy()
    energy = None
    if isinstance(net, OperatorNet) and isinstance(net.ops[-1], DiffOp):
        energy = net.ops[-1].last_energy.cpu().numpy()
    tiles = []
    for i, r in enumerate(rows):
        im = Image.fromarray(r[0]).resize((256, 256))
        dr = ImageDraw.Draw(im)
        for j in range(J):
            for k, (cx, cy) in enumerate(cand[i, j]):
                rad = 4 if k == 0 else 1.5
                col = (255, 60, 60) if k == 0 else (255, 220, 0)
                dr.ellipse([cx * 2 - rad, cy * 2 - rad, cx * 2 + rad, cy * 2 + rad], fill=col)
            if np.isfinite(r[1][j]).all():
                gx, gy = r[1][j] * 2
                dr.rectangle([gx - 3, gy - 3, gx + 3, gy + 3], outline=(0, 255, 0), width=2)
        row = [np.asarray(im)]
        if energy is not None:
            e = energy[i]; e = (e - e.min()) / (np.ptp(e) + 1e-6)
            row.append(np.asarray(Image.fromarray((e * 255).astype(np.uint8)).resize((256, 256)).convert("RGB")))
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
    ap.add_argument("--conditions", nargs="+", default=["A0", "A", "B", "C", "D", "E", "F"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    if a.synthetic:
        out = Path(a.paths[0]); train_rows = synthetic(256, 0); holdout = {"synthetic_dev": synthetic(48, 1)}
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
    out.mkdir(parents=True, exist_ok=False)
    (out / "protocol.json").write_text(json.dumps(dict(train_people=len(train_rows), steps=a.steps, seeds=a.seeds,
                                                       conditions=conds, holdouts=sorted(holdout), device=str(device),
                                                       note="UIW is a development set in this study"), indent=1))
    results = []
    for seed in a.seeds:
        for kind in conds:
            net, sec = train(kind, train_rows, a.steps, seed, device)
            npar = sum(p.numel() for p in net.parameters())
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
                                    infer_ms_per_crop=round(ms, 3), **m))
                print(f"{kind:3s} seed {seed} {name:16s} PCK@.05 {m['pck005']:.3f} PCK@.1 {m['pck01']:.3f} "
                      f"oracle {m['oracle_within_005']:.3f} select {m['selected_if_available']} "
                      f"params {npar} {sec:.0f}s", flush=True)
            if seed == a.seeds[0]:
                diag = list(holdout.values())[-1][:4]
                save_diagnostics(net, diag, out / f"diag_{kind}.png", device)
            (out / "operator_results.json").write_text(json.dumps(results, indent=1))
