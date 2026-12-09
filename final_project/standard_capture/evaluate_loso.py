"""Leave-one-person-out evaluation of the course baseline MLP (scripts/p3_train_mlp.ActionMLP).

Why: a single validation person gives ~30 windows, so one split cannot separate a good model from luck.
Each person in the train/val pool is held out once; the model is retrained from scratch with the
baseline's hyperparameters (30 epochs, Adam lr 1e-3, batch 16) and scored on that person only.
Test-split people are never touched.

Usage (from final_project/):
  python standard_capture/evaluate_loso.py --classes "Arm Sweep" "Clap" "Arm Cross" --tag utd_3cls
  python standard_capture/evaluate_loso.py --classes ... --target-fps 15 --tag utd_3cls_15fps
Writes standard_capture/results/<tag>/{folds.csv,summary.json,confusion.csv}
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scripts")]
import capture_pipeline as cp  # noqa: E402
from p3_train_mlp import ActionMLP, BATCH_SIZE, EPOCHS, LEARNING_RATE  # noqa: E402


def load(kept, labels, target_fps):
    data = []
    for x in kept:
        if x["label"] in labels and x["split"] in ("train", "val"):
            f = cp.ROOT / x["file"]
            w = cp.windows(cp.resample(cp.to_motion(f), cp.segment_fps(f), target_fps))
            if w:
                data.append((x["person"], labels[x["label"]], np.asarray(w, np.float32)))
    return data


def fit_predict(Xtr, ytr, Xte, n_cls, seed, device):
    torch.manual_seed(seed)
    model = ActionMLP(num_classes=n_cls).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    X = torch.tensor(Xtr, dtype=torch.float32, device=device)
    y = torch.tensor(ytr, dtype=torch.long, device=device)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        for idx in torch.randperm(len(X), generator=g).split(BATCH_SIZE):
            opt.zero_grad()
            loss_fn(model(X[idx]), y[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        prob = torch.softmax(model(torch.tensor(Xte, device=device)), -1).cpu().numpy()
    return prob


def macro_f1(cm):
    f = []
    for k in range(len(cm)):
        tp, fp, fn = cm[k, k], cm[:, k].sum() - cm[k, k], cm[k, :].sum() - cm[k, k]
        f.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--classes", nargs="+", required=True)
    p.add_argument("--target-fps", type=float, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tag", required=True)
    p.add_argument("--sessions", default=str(HERE / "sessions.csv"))
    p.add_argument("--annotations", default=str(HERE / "annotations.csv"))
    a = p.parse_args()
    labels = {c: i for i, c in enumerate(a.classes)}
    reg = cp.sessions(a.sessions)
    kept, _ = cp.segment(reg, cp.read_csv(a.annotations))
    data = load(kept, labels, a.target_fps)
    people = sorted({d[0] for d in data})
    if len(people) < 3:
        sys.exit(f"Need >=3 people in train/val pool, got {people}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n = len(labels)
    total = np.zeros((n, n), int)
    rows = []
    for held in people:
        tr = [d for d in data if d[0] != held]
        te = [d for d in data if d[0] == held]
        Xtr = np.concatenate([d[2] for d in tr]); ytr = np.concatenate([[d[1]] * len(d[2]) for d in tr]).astype(np.int64)
        Xte = np.concatenate([d[2] for d in te]); yte = np.concatenate([[d[1]] * len(d[2]) for d in te]).astype(np.int64)
        pred = fit_predict(Xtr, ytr, Xte, n, a.seed, device).argmax(-1)
        cm = np.zeros((n, n), int)
        for t, q in zip(yte, pred):
            cm[t, q] += 1
        total += cm
        rows.append(dict(held_out=held, windows=len(yte), accuracy=float((pred == yte).mean()), macro_f1=macro_f1(cm)))
        print(f"{held}: acc {rows[-1]['accuracy']:.3f}  macroF1 {rows[-1]['macro_f1']:.3f}  ({len(yte)} windows)")
    out = HERE / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    with (out / "folds.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (out / "confusion.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + a.classes)
        for c, r in zip(a.classes, total):
            w.writerow([c] + list(map(int, r)))
    acc = np.array([r["accuracy"] for r in rows])
    summary = dict(tag=a.tag, classes=a.classes, people=people, target_fps=a.target_fps or "source",
                   model="scripts/p3_train_mlp.ActionMLP", epochs=EPOCHS, lr=LEARNING_RATE, batch=BATCH_SIZE,
                   seed=a.seed, mean_accuracy=float(acc.mean()), std_accuracy=float(acc.std()),
                   min_accuracy=float(acc.min()), pooled_macro_f1=macro_f1(total),
                   pooled_confusion=total.tolist())
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nLOSO mean acc {acc.mean():.3f} ± {acc.std():.3f} (min {acc.min():.3f}), pooled macro-F1 {macro_f1(total):.3f}")
    print("confusion (rows=true):", a.classes)
    print(total)
    print("written:", out)
