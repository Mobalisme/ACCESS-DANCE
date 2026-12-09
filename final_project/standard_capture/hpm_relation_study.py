"""HPM-Net relation study (Track B -> Track A).  E-B1 / E-B2 / E-B3.

Question: E-A5 showed that hand-made relations (hand distance, wrist order, elbow angle) beat raw
coordinates on 3 standing classes.  Can a network *learn which joint relations matter* instead, and
does that generalise better (noise, tracking loss, mirrored performer, tempo change, seated dancer)?

Data: UTD-MHAD MediaPipe keypoints, 8 people, 7 upper-body actions (UTD names kept):
  swipe(a1,a2) wave(a3) clap(a4) arm_cross(a6) draw_circle(a9,a10) arm_curl(a16) push(a18)
Input: one 1.0 s window, linearly time-normalised to 30 steps.  Train: 5 windows per clip
(centres at 30..70 % of the clip).  Test: the clip-centre window.  Leave-one-person-out x seeds.

Conditions (E-B1 representation, same MLP):
  A raw33   33 world joints (course baseline input)        B upper   13 upper joints, world coords
  C body    13 upper joints in shoulder frame / shoulder w   D bone    C + unit bone lengths (arm-length free)
  E rel     hand-made relation features (E-A5)               F vel     velocities of C only
Architectures on C (E-B2):
  MLP | GCN (fixed skeleton graph, ST-GCN style) | ATTN (joint self-attention, Transformer style)
  HPM-Rel (ours): every joint pair (+ a body-origin anchor) gives a geometric relation vector
      r_ij = [p_j - p_i, |p_j - p_i|, d|p_j - p_i|/dt]  (direction, distance, approach/separation rate)
  -> shared relation MLP phi -> per-pair gate g_ij = sigmoid(a_ij + w_ij . c(x)), static strength a_ij
  plus an input-conditioned (action-dependent) term from a pooled context c(x) -> temporal conv -> class.
  L1 on gates keeps the learned relation graph sparse so it can be read back.
  Precedent: Relation Networks (Santoro 2017) also apply a shared MLP to all object pairs; the parts
  that are ours are the geometric pair primitives with approach rate, the body-origin anchor, and the
  sparse static+dynamic gate that is read back as "which relations this action uses".
Stress tests on the held-out person (E-B3): clean, gaussian noise 3 cm, tracking freeze (20 % of
joint-frames hold the previous value), mirrored performer, tempo x0.5 / x2 (window 0.5 s / 2 s).
Seated check: Sit Down AJ reviewed segments; in-vocabulary = clap, arm_cross, wave(Arm Wave), push(Forward Reach).
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(2)
ACT = {1: "swipe", 2: "swipe", 3: "wave", 4: "clap", 6: "arm_cross", 9: "draw_circle", 10: "draw_circle",
       16: "arm_curl", 18: "push"}
CLASSES = ["swipe", "wave", "clap", "arm_cross", "draw_circle", "arm_curl", "push"]
SEATED_MAP = {"Clap": "clap", "Arm Cross": "arm_cross", "Arm Wave": "wave", "Forward Reach": "push"}
UPPER = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24]       # nose, shoulders, elbows, wrists, hands, hips
MIRROR = {11: 12, 13: 14, 15: 16, 17: 18, 19: 20, 21: 22, 23: 24, 25: 26, 27: 28, 29: 30, 31: 32,
          1: 4, 2: 5, 3: 6, 7: 8, 9: 10}
MIRROR.update({v: k for k, v in list(MIRROR.items())})
T = 30
EDGES_UP = [(0, 1), (0, 2), (1, 2), (1, 3), (3, 5), (5, 7), (5, 9), (2, 4), (4, 6), (6, 8), (6, 10), (1, 11), (2, 12), (11, 12)]


# ---------------------------------------------------------------- data
def load_p1(path):
    d = np.load(path, allow_pickle=True)["data"]
    frames = np.unique(d[:, 0]).astype(int)
    out = np.zeros((len(frames), 33, 3), np.float32)
    idx = {f: i for i, f in enumerate(frames)}
    for row in d:
        out[idx[int(row[0])], int(row[1])] = row[2:5]
    return frames, out


def window(m, times, centre, span):
    tgt = np.clip(np.linspace(centre - span / 2, centre + span / 2, T), times[0], times[-1])
    flat = m.reshape(len(m), -1)
    return np.stack([np.interp(tgt, times, flat[:, k]) for k in range(flat.shape[1])], 1).reshape(T, 33, 3)


def load_utd(kp_dir):
    clips = []
    for a, lab in ACT.items():
        for s in range(1, 9):
            for t in range(1, 5):
                p = Path(kp_dir) / f"a{a}_s{s}_t{t}_color.npz"
                if p.exists():
                    fr, m = load_p1(p)
                    times = np.asarray(np.load(p, allow_pickle=True)["frame_time_s"])[fr]
                    clips.append(dict(m=m, times=times, y=CLASSES.index(lab), person=s))
    return clips


def clip_windows(c, span, centres):
    t0, t1 = c["times"][0], c["times"][-1]
    return [window(c["m"], c["times"], t0 + f * (t1 - t0), span) for f in centres]


# ---------------------------------------------------------------- corruptions (applied in world coords)
def corrupt(w, kind, rng):
    w = w.copy()
    if kind == "noise":
        w += rng.normal(0, 0.03, w.shape)
    elif kind == "freeze":
        mask = rng.random(w.shape[:2]) < 0.2
        for t in range(1, T):
            w[t][mask[t]] = w[t - 1][mask[t]]
    elif kind == "mirror":
        w = w[:, [MIRROR.get(j, j) for j in range(33)]]
        w[..., 0] *= -1
    return w


# ---------------------------------------------------------------- representations
def body_frame(w):
    ls, rs, lh, rh = w[:, 11], w[:, 12], w[:, 23], w[:, 24]
    o = (ls + rs) / 2
    x = ls - rs
    width = np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6
    x = x / width
    up = o - (lh + rh) / 2
    y = up - (up * x).sum(-1, keepdims=True) * x
    y /= np.linalg.norm(y, axis=-1, keepdims=True) + 1e-6
    R = np.stack([x, y, np.cross(x, y)], -2)
    return np.einsum("tij,tkj->tki", R, w - o[:, None]) / width[:, None]


def unit_bones(b):
    """Keep every bone direction but set arm/hand bone lengths to fixed values (removes arm-length differences)."""
    out = b.copy()
    for s, e, f, h1, h2 in ((1, 3, 5, 7, 9), (2, 4, 6, 8, 10)):        # indices inside UPPER
        def put(a, c, L):
            v = b[:, c] - b[:, a]
            out[:, c] = out[:, a] + L * v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-6)
        put(s, e, 0.8); put(e, f, 0.7); put(f, h1, 0.15); put(f, h2, 0.15)
    return out


def angle(a, b, c):
    u, v = a - b, c - b
    return np.arccos(np.clip((u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6), -1, 1))


def rel_features(b):
    lw, rw, le, re, ls, rs = b[:, 15], b[:, 16], b[:, 13], b[:, 14], b[:, 11], b[:, 12]
    fa_l = (lw - le) / (np.linalg.norm(lw - le, axis=-1, keepdims=True) + 1e-6)
    fa_r = (rw - re) / (np.linalg.norm(rw - re, axis=-1, keepdims=True) + 1e-6)
    f = np.concatenate([np.linalg.norm(lw - rw, axis=-1, keepdims=True), lw[:, :1] - rw[:, :1], le[:, :1] - re[:, :1],
                        angle(ls, le, lw)[:, None], angle(rs, re, rw)[:, None], fa_l, fa_r, lw, rw, le, re], 1)
    return np.concatenate([f, np.vstack([np.zeros((1, f.shape[1])), np.diff(f, axis=0)])], 1)


def represent(w, kind):
    if kind == "raw33":
        return w.reshape(T, -1)
    if kind == "upper":
        return w[:, UPPER].reshape(T, -1)
    b = body_frame(w)
    if kind in ("body", "nodes"):
        return b[:, UPPER] if kind == "nodes" else b[:, UPPER].reshape(T, -1)
    if kind == "bone":
        return unit_bones(b[:, UPPER]).reshape(T, -1)
    if kind == "vel":
        v = np.diff(b[:, UPPER], axis=0, prepend=b[:1, UPPER])
        return v.reshape(T, -1)
    if kind == "rel":
        return rel_features(b)
    raise ValueError(kind)


# ---------------------------------------------------------------- models
class MLP(nn.Module):  # course ActionMLP layout
    def __init__(self, d, n):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(T * d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n))

    def forward(self, x):
        return self.net(x)


class GCN(nn.Module):
    """ST-GCN-style baseline: fixed normalised skeleton adjacency, graph conv + temporal conv."""
    def __init__(self, n, J=13, C=(32, 64)):
        super().__init__()
        A = np.eye(J)
        for i, j in EDGES_UP:
            A[i, j] = A[j, i] = 1
        D = np.diag(1 / np.sqrt(A.sum(1)))
        self.register_buffer("A", torch.tensor(D @ A @ D, dtype=torch.float32))
        self.g1, self.t1 = nn.Linear(3, C[0]), nn.Conv1d(C[0] * J, C[0] * J, 5, padding=2, groups=J)
        self.g2, self.t2 = nn.Linear(C[0], C[1]), nn.Conv1d(C[1] * J, C[1] * J, 5, padding=2, groups=J)
        self.head = nn.Linear(C[1], n)

    def block(self, x, g, tc):
        B, Tt, J, _ = x.shape
        x = F.relu(g(torch.einsum("ij,btjc->btic", self.A, x)))
        x = F.relu(tc(x.permute(0, 2, 3, 1).reshape(B, -1, Tt))).reshape(B, J, -1, Tt).permute(0, 3, 1, 2)
        return x

    def forward(self, x):
        x = self.block(self.block(x, self.g1, self.t1), self.g2, self.t2)
        return self.head(x.mean((1, 2)))


class ATTN(nn.Module):
    """Transformer-style baseline: per-frame self-attention over joint tokens, then temporal conv."""
    def __init__(self, n, J=13, d=48):
        super().__init__()
        self.emb, self.jemb = nn.Linear(3, d), nn.Parameter(torch.randn(J, d) * 0.1)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 96, 0.0, batch_first=True), 2)
        self.tconv, self.head = nn.Conv1d(d, 64, 5, padding=2), nn.Linear(64, n)

    def forward(self, x):
        B, Tt, J, _ = x.shape
        h = self.enc((self.emb(x) + self.jemb).reshape(B * Tt, J, -1)).mean(1).reshape(B, Tt, -1)
        return self.head(F.relu(self.tconv(h.transpose(1, 2))).amax(-1))


class HPMRel(nn.Module):
    """HPM-Rel: learned, gated geometric pair relations (see module docstring)."""
    def __init__(self, n, J=13, k=8, hid=64, dynamic=True, rate="raw"):
        super().__init__()
        J1 = J + 1                                         # + body-origin anchor
        iu = torch.triu_indices(J1, J1, 1)
        self.register_buffer("i", iu[0]); self.register_buffer("j", iu[1])
        P = iu.shape[1]
        self.phi = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, k))
        self.a = nn.Parameter(torch.zeros(P))              # static connection strength per pair
        self.dyn = nn.Linear(k, P) if dynamic else None    # input-conditioned (action-dependent) part
        self.tconv = nn.Conv1d(P * k, hid, 5, padding=2)
        self.head = nn.Linear(2 * hid, n)
        self.P, self.k, self.last_gate, self.rate = P, k, None, rate

    def forward(self, x):
        B, Tt, J, _ = x.shape
        x = torch.cat([x, torch.zeros(B, Tt, 1, 3, device=x.device)], 2)
        d = x[:, :, self.j] - x[:, :, self.i]                       # (B,T,P,3)
        dist = d.norm(dim=-1, keepdim=True)
        if self.rate == "smooth":                                    # E-B4: rate from a 5-step moving average
            sm = F.avg_pool1d(dist.squeeze(-1).permute(0, 2, 1).reshape(-1, 1, Tt), 5, 1, 2, count_include_pad=False)
            sm = sm.reshape(B, -1, Tt).permute(0, 2, 1).unsqueeze(-1)
            rate = (torch.roll(sm, -2, 1) - torch.roll(sm, 2, 1)) * Tt / 4
            rate[:, :2] = rate[:, 2:3]; rate[:, -2:] = rate[:, -3:-2]
        else:
            rate = torch.diff(dist, dim=1, prepend=dist[:, :1]) * Tt     # approach (<0) / separation (>0)
        if self.rate == "none":
            rate = torch.zeros_like(rate)
        r = self.phi(torch.cat([d, dist, rate], -1))                 # (B,T,P,k)
        logit = self.a.expand(B, -1)
        if self.dyn is not None:
            logit = logit + self.dyn(r.mean((1, 2)))
        g = torch.sigmoid(logit)
        self.last_gate = g
        z = (r * g[:, None, :, None]).reshape(B, Tt, -1).transpose(1, 2)
        h = F.relu(self.tconv(z))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


def build(name, d, n):
    return {"mlp": lambda: MLP(d, n), "gcn": lambda: GCN(n), "attn": lambda: ATTN(n),
            "hpmrel": lambda: HPMRel(n), "hpmrel_static": lambda: HPMRel(n, dynamic=False),
            "hpmrel_static_smooth": lambda: HPMRel(n, dynamic=False, rate="smooth"),
            "hpmrel_static_norate": lambda: HPMRel(n, dynamic=False, rate="none")}[name]()


# ---------------------------------------------------------------- training
def fit(name, X, y, seed, epochs=30, l1=1e-3, n_classes=None):
    torch.manual_seed(seed); np.random.seed(seed)
    flat = name == "mlp"
    if flat:
        mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    else:
        mu, sd = 0.0, 1.0
    model = build(name, X.shape[-1] if flat else None, n_classes or len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt, yt = torch.tensor((X - mu) / sd, dtype=torch.float32), torch.tensor(y)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt), generator=g).split(32):
            opt.zero_grad()
            loss = F.cross_entropy(model(Xt[idx]), yt[idx])
            if isinstance(model, HPMRel):  # sparse gates
                loss = loss + l1 * model.last_gate.mean()
            loss.backward(); opt.step()
    model.eval()
    npar = sum(p.numel() for p in model.parameters())

    def predict(Z):
        with torch.no_grad():
            return torch.softmax(model(torch.tensor((Z - mu) / sd, dtype=torch.float32)), -1).numpy()
    return predict, model, npar


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg)
    return float(((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean()))


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--utd", required=True); ap.add_argument("--seated", required=True)
    ap.add_argument("--segments", required=True); ap.add_argument("--seated-fps", type=float, default=29.692)
    ap.add_argument("--out", required=True); ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--tag", default="")
    ap.add_argument("--only", nargs="*", help="run only these condition names")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    clips = load_utd(a.utd)
    y = np.array([c["y"] for c in clips]); person = np.array([c["person"] for c in clips])
    print(f"{len(clips)} clips, per class {np.bincount(y).tolist()}")
    TRAIN_C = [0.3, 0.4, 0.5, 0.6, 0.7]
    rng = np.random.default_rng(0)
    W_train = [clip_windows(c, 1.0, TRAIN_C) for c in clips]
    tests = {"clean": [clip_windows(c, 1.0, [0.5])[0] for c in clips]}
    tests["noise"] = [corrupt(w, "noise", rng) for w in tests["clean"]]
    tests["freeze"] = [corrupt(w, "freeze", rng) for w in tests["clean"]]
    tests["mirror"] = [corrupt(w, "mirror", rng) for w in tests["clean"]]
    tests["tempo_x2"] = [clip_windows(c, 0.5, [0.5])[0] for c in clips]
    tests["tempo_x0.5"] = [clip_windows(c, 2.0, [0.5])[0] for c in clips]
    # seated
    fr, sm = load_p1(a.seated); st = fr / a.seated_fps
    segs = [r for r in csv.DictReader(open(a.segments, encoding="utf-8-sig")) if r["evaluation_status"] == "evaluate"]
    Ws = [window(sm, st, (int(r["start_frame"]) + int(r["stop_frame_exclusive"])) / 2 / a.seated_fps, 1.0) for r in segs]
    seat_truth = [SEATED_MAP.get(r["study_label"]) for r in segs]

    CONDS = [("A_raw33", "raw33", "mlp"), ("B_upper", "upper", "mlp"), ("C_body", "body", "mlp"),
             ("D_bone", "bone", "mlp"), ("E_rel", "rel", "mlp"), ("F_vel", "vel", "mlp"),
             ("G_gcn", "nodes", "gcn"), ("G_attn", "nodes", "attn"),
             ("H_hpmrel_static", "nodes", "hpmrel_static"), ("H_hpmrel", "nodes", "hpmrel"),
             ("C_body+mirror_aug", "body", "mlp"), ("H_hpmrel+mirror_aug", "nodes", "hpmrel"),
             ("H_static_smoothrate", "nodes", "hpmrel_static_smooth"), ("H_static_norate", "nodes", "hpmrel_static_norate"),
             ("H_static_smoothrate+mirror_aug", "nodes", "hpmrel_static_smooth")]
    ONLY = set(a.only) if a.only else None
    report, gates_by_class = {}, {}
    for cname, rep, arch in CONDS:
        if ONLY and cname not in ONLY:
            continue
        t0 = time.time()
        Wt = [ws + [corrupt(w, "mirror", rng) for w in ws] for ws in W_train] if "mirror_aug" in cname else W_train
        Xtr_all = np.array([[represent(w, rep) for w in ws] for ws in Wt], np.float32)   # (N,5|10,T,...)
        Xte = {k: np.array([represent(w, rep) for w in v], np.float32) for k, v in tests.items()}
        Xseat = np.array([represent(w, rep) for w in Ws], np.float32)
        res = {k: [] for k in tests}; cm = np.zeros((7, 7), int); seat_probs = []; npar = 0
        for seed in a.seeds:
            for held in range(1, 9):
                tr, te = person != held, person == held
                Xtr = Xtr_all[tr].reshape(-1, *Xtr_all.shape[2:]); ytr = np.repeat(y[tr], Xtr_all.shape[1])
                pred, model, npar = fit(arch, Xtr, ytr, seed, a.epochs)
                for k in tests:
                    p = pred(Xte[k][te]).argmax(-1)
                    res[k].append((p == y[te]).mean())
                    if k == "clean":
                        for u, v in zip(y[te], p): cm[u, v] += 1
            # seated: model trained on all 8 people
            Xtr = Xtr_all.reshape(-1, *Xtr_all.shape[2:]); ytr = np.repeat(y, Xtr_all.shape[1])
            pred, model, npar = fit(arch, Xtr, ytr, seed, a.epochs)
            seat_probs.append(pred(Xseat))
            if cname == "H_hpmrel":
                with torch.no_grad():
                    Xc = torch.tensor(np.array([represent(w, rep) for w in tests["clean"]], np.float32))
                    model(Xc); G = model.last_gate.numpy()
                gates_by_class[seed] = {CLASSES[c]: G[y == c].mean(0).tolist() for c in range(7)}
                gates_by_class["pairs"] = [[int(i), int(j)] for i, j in zip(model.i.tolist(), model.j.tolist())]
        sp = np.mean(seat_probs, 0); spred = sp.argmax(-1); conf = sp.max(-1)
        known = [i for i, t in enumerate(seat_truth) if t]
        unk = [i for i, t in enumerate(seat_truth) if not t]
        seat = dict(known_correct=int(sum(CLASSES[spred[i]] == seat_truth[i] for i in known)), known=len(known),
                    pred_hist={c: int((spred == k).sum()) for k, c in enumerate(CLASSES)},
                    auroc_known_vs_unsupported=auroc(conf[known], conf[unk]),
                    per_known=[(segs[i]["segment_id"], seat_truth[i], CLASSES[spred[i]], round(float(conf[i]), 2)) for i in known])
        f1 = float(np.mean([2 * cm[k, k] / max(1, cm[k].sum() + cm[:, k].sum()) for k in range(7)]))
        report[cname] = dict(params=npar, macro_f1_clean=f1, confusion_clean=cm.tolist(),
                             **{f"acc_{k}": [float(np.mean(v)), float(np.std(v))] for k, v in res.items()}, seated=seat,
                             seconds=round(time.time() - t0))
        r = report[cname]
        print(f"{cname:17s} p={npar:7d} clean {r['acc_clean'][0]:.3f}±{r['acc_clean'][1]:.3f} F1 {f1:.3f} | noise {r['acc_noise'][0]:.3f}"
              f" freeze {r['acc_freeze'][0]:.3f} mirror {r['acc_mirror'][0]:.3f} x2 {r['acc_tempo_x2'][0]:.3f} x0.5 {r['acc_tempo_x0.5'][0]:.3f}"
              f" | seated {seat['known_correct']}/{seat['known']} AUROC {seat['auroc_known_vs_unsupported']:.2f}"
              f" hist {seat['pred_hist']} ({r['seconds']}s)", flush=True)
        (out / f"hpm_relation_study{a.tag}.json").write_text(json.dumps(dict(report=report, gates=gates_by_class), indent=1), encoding="utf-8")
