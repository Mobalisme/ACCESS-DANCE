"""ACCESS DANCE — temporal window & body-relation study (Track A finding -> Track B research).

Three controlled experiments on data already in the project:
  E-A4  window length: one window per clip, centred on the clip centre; only the time span S changes
        (0.2/0.4/0.67/1.0/2.0 s). Frames inside S are linearly time-normalised to 30 steps, so the
        course baseline MLP (30 x D input) and the sample set stay identical across S.
  E-A5  input representation at the hard setting (S = 1.0 s):
        raw33   = 33 MediaPipe world joints (course baseline input)
        upper   = 13 upper-body joints in a shoulder-centred body frame, scaled by shoulder width
        rel     = body-relation features (hand distance, left/right wrist order, elbow angles,
                  forearm directions, wrists/elbows in body frame) + their velocities
  E-T1  standing -> seated transfer: train on all 8 UTD people, test on reviewed Sit Down AJ segments
        (clip_001 = seated_choreo.mp4) with windows centred on each segment. Clap and Arm Cross are
        scored; every other reviewed segment is reported as an out-of-vocabulary prediction.

Evaluation: leave-one-person-out over 8 UTD people, 3 seeds, course ActionMLP / 30 epochs / Adam 1e-3 / batch 16.
"""
import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ACTIONS = {1: "Arm Sweep", 2: "Arm Sweep", 4: "Clap", 6: "Arm Cross"}
CLASSES = ["Arm Sweep", "Clap", "Arm Cross"]
UPPER = [0, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24]
T = 30


def load_p1(path):
    d = np.load(path, allow_pickle=True)["data"]
    frames = np.unique(d[:, 0]).astype(int)
    m = np.stack([d[d[:, 0] == f][np.argsort(d[d[:, 0] == f][:, 1])][:, 2:5] for f in frames])
    return frames, m


def window(motion, times, centre, span):
    """Linear time-normalisation of the frames whose timestamps fall in [centre-span/2, centre+span/2]."""
    target = np.linspace(centre - span / 2, centre + span / 2, T)
    target = np.clip(target, times[0], times[-1])
    flat = motion.reshape(len(motion), -1)
    out = np.stack([np.interp(target, times, flat[:, k]) for k in range(flat.shape[1])], 1)
    return out.reshape(T, 33, 3)


def body_frame(w):
    """Shoulder-centred frame: x = right->left shoulder, y = up (orthogonalised), z = x cross y."""
    ls, rs, lh, rh = w[:, 11], w[:, 12], w[:, 23], w[:, 24]
    origin = (ls + rs) / 2
    x = ls - rs
    width = np.linalg.norm(x, axis=-1, keepdims=True) + 1e-6
    x = x / width
    up = origin - (lh + rh) / 2
    y = up - (up * x).sum(-1, keepdims=True) * x
    y = y / (np.linalg.norm(y, axis=-1, keepdims=True) + 1e-6)
    z = np.cross(x, y)
    R = np.stack([x, y, z], -2)  # (T,3,3)
    local = np.einsum("tij,tkj->tki", R, w - origin[:, None])
    return local / width[:, None]


def angle(a, b, c):
    u, v = a - b, c - b
    cos = (u * v).sum(-1) / (np.linalg.norm(u, axis=-1) * np.linalg.norm(v, axis=-1) + 1e-6)
    return np.arccos(np.clip(cos, -1, 1))


def features(w, kind):
    if kind == "raw33":
        return w.reshape(T, -1)
    b = body_frame(w)
    if kind == "upper":
        return b[:, UPPER].reshape(T, -1)
    lw, rw, le, re, ls, rs = b[:, 15], b[:, 16], b[:, 13], b[:, 14], b[:, 11], b[:, 12]
    fa_l = (lw - le) / (np.linalg.norm(lw - le, axis=-1, keepdims=True) + 1e-6)
    fa_r = (rw - re) / (np.linalg.norm(rw - re, axis=-1, keepdims=True) + 1e-6)
    f = np.concatenate([
        np.linalg.norm(lw - rw, axis=-1, keepdims=True),        # hand distance
        (lw[:, :1] - rw[:, :1]),                                  # signed left-right wrist order (<0 = crossed)
        (le[:, :1] - re[:, :1]),                                  # signed elbow order
        angle(ls, le, lw)[:, None], angle(rs, re, rw)[:, None],   # elbow angles
        fa_l, fa_r, lw, rw, le, re,                               # directions and positions in body frame
    ], 1)
    vel = np.vstack([np.zeros((1, f.shape[1])), np.diff(f, axis=0)])
    return np.concatenate([f, vel], 1)


def utd_samples(kp_dir, span, kind):
    X, y, person = [], [], []
    for a, label in ACTIONS.items():
        for s in range(1, 9):
            for t in range(1, 5):
                p = Path(kp_dir) / f"a{a}_s{s}_t{t}_color.npz"
                if not p.exists():
                    continue
                z = np.load(p, allow_pickle=True)
                frames, m = load_p1(p)
                times = np.asarray(z["frame_time_s"])[frames]
                X.append(features(window(m, times, (times[0] + times[-1]) / 2, span), kind))
                y.append(CLASSES.index(label))
                person.append(s)
    return np.asarray(X, np.float32), np.asarray(y, np.int64), np.asarray(person)


class MLP(nn.Module):
    """Same layout as scripts/p3_train_mlp.ActionMLP: Flatten -> 128 -> 64 -> classes."""
    def __init__(self, d, n):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(T * d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(),
                                 nn.Linear(64, n))

    def forward(self, x):
        return self.net(x)


def fit(X, y, seed, epochs=30):
    torch.manual_seed(seed)
    mu, sd = X.reshape(-1, X.shape[-1]).mean(0), X.reshape(-1, X.shape[-1]).std(0) + 1e-6
    model = MLP(X.shape[-1], len(CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    Xt, yt = torch.tensor((X - mu) / sd), torch.tensor(y)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(Xt), generator=g).split(16):
            opt.zero_grad()
            nn.functional.cross_entropy(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()
    return lambda Z: torch.softmax(model(torch.tensor((Z - mu) / sd, dtype=torch.float32)), -1).detach().numpy()


def loso(X, y, person, seeds):
    accs, cm = [], np.zeros((3, 3), int)
    for seed in seeds:
        for held in sorted(set(person)):
            tr, te = person != held, person == held
            pred = fit(X[tr], y[tr], seed)(X[te]).argmax(-1)
            accs.append((pred == y[te]).mean())
            for a, b in zip(y[te], pred):
                cm[a, b] += 1
    f1 = np.mean([2 * cm[k, k] / (cm[k].sum() + cm[:, k].sum()) for k in range(3)])
    return float(np.mean(accs)), float(np.std(accs)), float(f1), cm


def seated_segments(seg_csv, statuses=("evaluate",)):
    rows = list(csv.DictReader(open(seg_csv, encoding="utf-8-sig")))
    return [r for r in rows if r["evaluation_status"] in statuses]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--utd", required=True, help="folder with UTD a*_s*_t*_color.npz (capture_keypoints)")
    ap.add_argument("--seated", required=True, help="Sit Down AJ raw_keypoints.npz (p1 format, clip_001)")
    ap.add_argument("--seated-fps", type=float, default=29.692)
    ap.add_argument("--segments", required=True, help="research_foundation/motion_labels_v3/segments.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}

    print("E-A4 window length (raw33, LOSO x seeds)")
    report["E-A4"] = {}
    for span in (0.2, 0.4, 0.67, 1.0, 2.0):
        acc, sd, f1, cm = loso(*utd_samples(a.utd, span, "raw33"), a.seeds)
        report["E-A4"][span] = dict(acc=acc, std=sd, macro_f1=f1, confusion=cm.tolist())
        print(f"  S={span:4.2f}s acc {acc:.3f} ± {sd:.3f}  F1 {f1:.3f}  clap->cross {cm[1,2]} cross->clap {cm[2,1]}")

    print("E-A5 representation at S=1.0s and S=0.4s")
    report["E-A5"] = {}
    for span in (1.0, 0.4):
        for kind in ("raw33", "upper", "rel"):
            acc, sd, f1, cm = loso(*utd_samples(a.utd, span, kind), a.seeds)
            report["E-A5"][f"{kind}@{span}"] = dict(acc=acc, std=sd, macro_f1=f1, confusion=cm.tolist())
            print(f"  {kind:5s} S={span}s acc {acc:.3f} ± {sd:.3f}  F1 {f1:.3f}  clap->cross {cm[1,2]} cross->clap {cm[2,1]}")

    print("E-T1 standing (UTD, all 8 people) -> seated (Sit Down AJ reviewed segments)")
    frames, m = load_p1(a.seated)
    times = frames / a.seated_fps
    segs = seated_segments(a.segments)
    report["E-T1"] = {}
    for span in (0.67, 1.0, 2.0):
        for kind in ("raw33", "upper", "rel"):
            X, y, _ = utd_samples(a.utd, span, kind)
            probs = np.mean([fit(X, y, s)(np.asarray([features(window(m, times, (int(r["start_frame"]) + int(r["stop_frame_exclusive"])) / 2 / a.seated_fps, span), kind) for r in segs], np.float32)) for s in a.seeds], 0)
            pred = [CLASSES[i] for i in probs.argmax(-1)]
            rows = [dict(segment=r["segment_id"], truth=r["study_label"], pred=p, conf=float(q.max()),
                         dur_s=round(float(r["clip_stop_s"]) - float(r["clip_start_s"]), 2)) for r, p, q in zip(segs, pred, probs)]
            known = [r for r in rows if r["truth"] in CLASSES]
            hit = sum(r["truth"] == r["pred"] for r in known)
            ood = Counter(r["pred"] for r in rows if r["truth"] not in CLASSES)
            report["E-T1"][f"{kind}@{span}"] = dict(known=len(known), correct=hit, per_segment=rows,
                                                   ood_predictions=dict(ood),
                                                   mean_conf_known=float(np.mean([r["conf"] for r in known])),
                                                   mean_conf_ood=float(np.mean([r["conf"] for r in rows if r["truth"] not in CLASSES])))
            print(f"  {kind:5s} S={span}s known {hit}/{len(known)}  "
                  f"conf known {report['E-T1'][f'{kind}@{span}']['mean_conf_known']:.2f} vs unsupported "
                  f"{report['E-T1'][f'{kind}@{span}']['mean_conf_ood']:.2f}  unsupported->{dict(ood)}")
    (out / "dance_temporal_study.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", out / "dance_temporal_study.json")
