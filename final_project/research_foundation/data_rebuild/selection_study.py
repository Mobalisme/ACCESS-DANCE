"""E-V9: candidate SELECTION study on frozen HPM-Pose checkpoints.

The backbone (F / FD / DHD ...) is frozen; only the way one candidate per joint is chosen changes.
Selectors (all choose among the same top-K candidates, except S1):
  S0 top1        highest site score per joint (what every run so far reported)
  S1 soft        probability-weighted mean of the K candidates (a position, not a candidate)
  S2 length      tree DP: unary + log-Gaussian of normalised bone LENGTH only (sigma x1.5, no angle,
                 no fixed proportion is forced: the prior is fitted, wide, per edge)
  S3 geometry    tree DP: unary + learned pair model on the pair's geometry (offset, length, edge)
  S4 evidence    tree DP: unary + learned pair model on path evidence only (E/R on RGB and on features)
  S5 geo+evid    tree DP: unary + learned pair model on geometry + path evidence      (HPM Evidence)
  S6 cross       tree DP: unary + pair model on Cross-Section profiles only (RGB, stem 64x64, final 32x32)
  S7 geo+cross   tree DP: unary + geometry + Cross-Section   (S7r: RGB profiles only, S7s: stem profiles only)
Pair models and the weight lam are fitted ONLY on 'select_train' (training images held out from the
backbone by --holdout-frac in rgb_operator_study.py).  COCO val and UIW are never used for fitting;
UIW stays a development set.
Metrics per set: PCK@0.05 / 0.1 (crop normalisation as rgb_operator_study), selection rate (chosen
within 0.05 among joints whose top-K holds such a candidate), and how often a selector changed S0's
choice and whether that helped or hurt.
Run (PC):
  python -B selection_study.py work/run_20261209_123058_346/pose work/opstudy_20261209_v8 --conditions F FD DHD
Smoke test: python selection_study.py --synthetic <synthetic run dir> --device cpu
"""
import argparse, json, sys, zlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import rgb_operator_study as R                       # noqa: E402
from hpm.evidence import path_evidence, cross_section, Grid   # noqa: E402
from hpm.selection import TREE, tree_dp               # noqa: E402

SCALE = 128 / 1.25                                     # person box max side in crop px
EDGE_ONEHOT = np.eye(len(TREE), dtype=np.float32)


@torch.no_grad()
def candidate_pack(net, rows, device, K):
    """Top-K candidates, their log-softmax scores and pair features for every tree edge."""
    net.eval()
    out = dict(pos=[], unary=[], soft=[], feat=[])
    for s in range(0, len(rows), 16):
        x, _ = R.to_batch(rows[s:s + 16], device)
        logits, pos = net(x, 0.)
        lk, idx = logits.topk(K, dim=-1)                                       # (B,J,K)
        pk = pos.gather(2, idx[..., None].expand(-1, -1, -1, 2))               # (B,J,K,2)
        u = torch.log_softmax(lk, -1)
        soft = (torch.softmax(logits, -1)[..., None] * pos).sum(2)            # (B,J,2)
        B = len(x)
        feats = []
        for a, b in TREE:
            p = pk[:, a][:, :, None].expand(-1, -1, K, -1).reshape(B, K * K, 2)
            q = pk[:, b][:, None].expand(-1, K, -1, -1).reshape(B, K * K, 2)
            d = (q - p) / SCALE
            geo = torch.cat([d, d.norm(dim=-1, keepdim=True)], -1)
            Ef, Rf = path_evidence(net.last_features, p, q, Grid("features"))
            Er, Rr = path_evidence(x, p, q, Grid("rgb"))
            cs = torch.cat([cross_section(x, p, q, Grid("rgb"), raw_edges=True),                  # 7
                            cross_section(net.last_stem1, p, q, Grid("stem1")),                   # 6
                            cross_section(net.last_features, p, q, Grid("features"))], -1)        # 6
            feats.append(torch.cat([geo, torch.stack([Ef, Rf, Er, Rr], -1), cs], -1))    # (B,K*K,7+19)
        out["pos"].append(pk.cpu()); out["unary"].append(u.cpu()); out["soft"].append(soft.cpu())
        out["feat"].append(torch.stack(feats, 1).cpu())                       # (B,E,K*K,7)
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def truth(rows):
    return np.stack([r[1] for r in rows]).astype(np.float32)                  # (N,J,2) crop px, NaN = unknown


def correct(pos, gt, thr=0.05):
    """pos (N,J,K,2) vs gt (N,J,2) -> (N,J,K) bool within thr of box size."""
    return np.linalg.norm(pos - gt[:, :, None], axis=-1) / SCALE <= thr


class PairModel(nn.Module):
    def __init__(self, cols, hidden=32):
        super().__init__()
        self.cols = cols
        self.net = nn.Sequential(nn.Linear(len(cols) + len(TREE), hidden), nn.ReLU(), nn.Linear(hidden, 1)) \
            if hidden else nn.Linear(len(cols) + len(TREE), 1)
        self.mu = self.sd = None

    def x(self, feat):                                   # feat (..., E, P, 7)
        f = feat[..., self.cols]
        e = np.broadcast_to(EDGE_ONEHOT[:, None, :], f.shape[:-1] + (len(TREE),)) if f.ndim == 3 else \
            np.broadcast_to(EDGE_ONEHOT[None, :, None, :], f.shape[:-1] + (len(TREE),))
        f = (f - self.mu) / self.sd
        return torch.tensor(np.concatenate([f, e], -1), dtype=torch.float32)

    def fit(self, feat, label, seed=0, steps=600):
        torch.manual_seed(seed)
        flat = feat[..., self.cols].reshape(-1, len(self.cols))
        self.mu, self.sd = flat.mean(0), flat.std(0) + 1e-6
        X = self.x(feat).reshape(-1, len(self.cols) + len(TREE))
        y = torch.tensor(label.reshape(-1), dtype=torch.float32)
        pos, neg = torch.where(y > 0)[0], torch.where(y == 0)[0]
        if len(pos) == 0:
            raise ValueError("no positive pairs in select_train")
        opt = torch.optim.Adam(self.parameters(), lr=3e-3, weight_decay=1e-4)
        g = torch.Generator().manual_seed(seed)
        for _ in range(steps):
            i = torch.cat([pos[torch.randint(len(pos), (256,), generator=g)], neg[torch.randint(len(neg), (256,), generator=g)]])
            loss = F.binary_cross_entropy_with_logits(self.net(X[i])[:, 0], y[i])
            opt.zero_grad(); loss.backward(); opt.step()
        return self

    @torch.no_grad()
    def potential(self, feat):                            # (N,E,P,7) or (E,P,7) -> log-sigmoid pair score
        return F.logsigmoid(self.net(self.x(feat))[..., 0]).numpy()


def length_prior(feat_sel, ok_pairs):
    """Per-edge Gaussian on normalised length from correct pairs (select_train), sigma widened x1.5."""
    mus, sds = [], []
    for e in range(len(TREE)):
        L = feat_sel[:, e, :, 2][ok_pairs[:, e]]
        mus.append(L.mean()); sds.append(1.5 * L.std() + 1e-3)
    mus, sds = np.array(mus), np.array(sds)
    return lambda feat: -0.5 * ((feat[..., 2] - mus[:, None]) / sds[:, None]) ** 2


def select(pack, pot, lam, K):
    """pot (N, E, K*K) precomputed pair potentials."""
    N, J = pack["unary"].shape[:2]
    picks = np.zeros((N, J), int)
    for i in range(N):
        P = {e: pot[i, e].reshape(K, K) for e in range(len(TREE))}
        picks[i] = tree_dp(pack["unary"][i], P, lam)
    return picks


def metrics(chosen, pack, gt, base_pick=None, pick=None):
    ok = np.isfinite(gt).all(-1)
    err = np.linalg.norm(chosen - gt, axis=-1) / SCALE
    cand = correct(pack["pos"], gt).any(-1) & ok
    m = dict(pck005=float((err[ok] <= .05).mean()), pck01=float((err[ok] <= .1).mean()),
             existence=float(cand[ok].mean()), selection=float((err[cand] <= .05).mean()))
    if pick is not None:
        base = np.take_along_axis(pack["pos"], base_pick[..., None, None].repeat(2, -1), 2)[:, :, 0]
        be = np.linalg.norm(base - gt, axis=-1) / SCALE
        ch = (pick != base_pick) & ok
        m.update(changed=float(ch[ok].mean()), helped=int(((be > .05) & (err <= .05) & ch).sum()),
                 hurt=int(((be <= .05) & (err > .05) & ch).sum()))
    return m


def run_one(net, sets, device, K, seed):
    packs = {k: candidate_pack(net, v, device, K) for k, v in sets.items()}
    gts = {k: truth(v) for k, v in sets.items()}
    sel, gsel = packs["select_train"], gts["select_train"]
    c = correct(sel["pos"], gsel)                                                    # (N,J,K)
    lab = np.stack([(c[:, a][:, :, None] & c[:, b][:, None]).reshape(len(c), -1) for a, b in TREE], 1)  # (N,E,K*K)
    feat_sel = sel["feat"]
    geo, evid = [0, 1, 2], [3, 4, 5, 6]
    cross = list(range(7, 26))                         # RGB 7-13, stem1 14-19, final features 20-25
    models = {"S2_length": length_prior(feat_sel, lab),
              "S3_geometry": PairModel(geo).fit(feat_sel, lab, seed).potential,
              "S4_evidence": PairModel(evid, hidden=0).fit(feat_sel, lab, seed).potential,
              "S5_geo_evidence": PairModel(geo + evid).fit(feat_sel, lab, seed).potential,
              "S6_cross": PairModel(cross).fit(feat_sel, lab, seed).potential,                  # Cross-Section only
              "S7_geo_cross": PairModel(geo + cross).fit(feat_sel, lab, seed).potential,        # geometry + Cross-Section
              "S7r_geo_cross_rgb": PairModel(geo + cross[:7]).fit(feat_sel, lab, seed).potential,      # RGB profiles only
              "S7s_geo_cross_stem": PairModel(geo + cross[7:13]).fit(feat_sel, lab, seed).potential}  # stem1 profiles only
    # evidence-only linear weights (interpretable: support E should be +, contradiction R should be -)
    lin = PairModel(evid, hidden=0).fit(feat_sel, lab, seed)
    w = lin.net.weight.detach().numpy()[0][:4] / lin.sd
    weights = dict(E_features=float(w[0]), R_features=float(w[1]), E_rgb=float(w[2]), R_rgb=float(w[3]))
    lam = {}
    base = {k: np.zeros(p["unary"].shape[:2], int) for k, p in packs.items()}
    pots = {s_: {n: fn(p["feat"]) for n, fn in models.items()} for s_, p in packs.items()}
    for name in models:                                                              # lam fitted on select_train only
        best = max((metrics(np.take_along_axis(sel["pos"], select(sel, pots["select_train"][name], l, K)[..., None, None].repeat(2, -1), 2)[:, :, 0],
                            sel, gsel)["pck005"], l) for l in (0.25, 0.5, 1, 2, 4))
        lam[name] = best[1]
    res = {}
    for setname, pack in packs.items():
        gt = gts[setname]
        top1 = pack["pos"][:, :, 0]
        r = {"S0_top1": metrics(top1, pack, gt), "S1_soft": metrics(pack["soft"], pack, gt)}
        for name in models:
            pick = select(pack, pots[setname][name], lam[name], K)
            ch = np.take_along_axis(pack["pos"], pick[..., None, None].repeat(2, -1), 2)[:, :, 0]
            r[name] = metrics(ch, pack, gt, base[setname], pick)
        res[setname] = r
    return res, lam, weights


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="<data dir> <run dir>  |  --synthetic <run dir>")
    ap.add_argument("--conditions", nargs="+", default=["F", "FD", "DHD"])
    ap.add_argument("--ckpt", default="final.pt")
    ap.add_argument("--K", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for selection_results<tag>.json (earlier results are kept)")
    a = ap.parse_args()
    device = torch.device(a.device if (a.device == "cpu" or torch.cuda.is_available()) else "cpu")
    run = Path(a.paths[-1])
    proto = json.loads((run / "protocol.json").read_text())
    if not proto.get("holdout_frac"):
        sys.exit("this run has no select_train split: rerun rgb_operator_study.py with --holdout-frac 0.1 --save-ckpt")
    if a.synthetic:
        train_rows = [(r[0], r[1], f"syn{i}", *r[3:]) for i, r in enumerate(R.synthetic(256, 0))]
        holdouts = {"synthetic_dev": R.synthetic(48, 1)}
    else:
        from pose_data import ROOT
        sys.path[:0] = [str(ROOT.parent / "hpm_field_v4"), str(ROOT.parent / "evaluation")]
        from train_square import public_set
        data = Path(a.paths[0])
        train_rows = public_set(data / "train2017/joints.csv", "train")
        holdouts = {"coco2017_val": public_set(data / "val2017/joints.csv", "test")}
        if (data / "uiw/joints.csv").is_file():
            holdouts["uiw_sample_dev"] = public_set(data / "uiw/joints.csv", "test")
    frac = proto["holdout_frac"]
    sets = {"select_train": [r for r in train_rows if (zlib.crc32(str(r[2]).encode()) % 1000) < frac * 1000], **holdouts}
    print(f"select_train {len(sets['select_train'])} people (same split as the backbone run)")
    report = dict(run=str(run), K=a.K, ckpt=a.ckpt, results={})
    for kind in a.conditions:
        for seed in proto["seeds"]:
            ck = run / "ckpt" / f"{kind}_seed{seed}" / a.ckpt
            if not ck.is_file():
                print("missing", ck); continue
            net = R.build_net(kind, device)
            net.load_state_dict(torch.load(ck, map_location=device))
            res, lam, w = run_one(net, sets, device, a.K, seed)
            report["results"][f"{kind}_seed{seed}"] = dict(sets=res, lam=lam, evidence_weights=w)
            for setname, r in res.items():
                if setname == "select_train":
                    continue
                print(f"{kind:3s} seed {seed} {setname:15s} " + "  ".join(
                    f"{n.split('_')[0]} {v['pck005']:.3f}/{v['pck01']:.3f}/sel {v['selection']:.3f}"
                    + (f" (+{v['helped']}/-{v['hurt']})" if "helped" in v else "") for n, v in r.items()), flush=True)
            print(f"    lam {lam}  evidence weights (E>0 = support, R<0 = contradiction): "
                  + ", ".join(f"{k} {v:+.2f}" for k, v in w.items()), flush=True)
            (run / f"selection_results{a.tag}.json").write_text(json.dumps(report, indent=1))
