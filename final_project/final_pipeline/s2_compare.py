"""Final pipeline, step 2: baseline vs changed inputs/models on the self-filmed seated clips (session A).

Split: by VIDEO.  Each class was filmed five ways (normal, slow+big, fast+small, turned left, turned right = 5 videos per
class).  Fold k holds out the k-th video of every class (4 videos), trains on the other 16, and is scored on the held-out
windows.  Every model sees the same windows and the same folds; --seeds repeats the training with different initial weights.
The evaluation session (B) is not read here.

Run from final_project/:
    python final_pipeline/s2_compare.py --session 20261220_A
Writes results_final/cv/cv_results.json, cv_predictions.csv and one confusion matrix image per model.
"""
import argparse
import csv
import json

import numpy as np

import common as C


def run(name, items, clips, seeds):
    folds = sorted({i["fold"] for i in items})
    probs = np.full((len(seeds), len(items), len(C.CLASSES)), np.nan)
    for si, seed in enumerate(seeds):
        for held in folds:
            tr = [i for i in items if i["fold"] != held]
            te_idx = [k for k, i in enumerate(items) if i["fold"] == held]
            Xtr, ytr, _ = C.make_inputs(name, clips, tr, train=True, seed=seed)
            predict, _ = C.fit(name, Xtr, ytr, seed)
            Xte, _, keep = C.make_inputs(name, clips, [items[k] for k in te_idx], train=False)
            probs[si, [te_idx[k] for k in keep]] = predict(Xte)
    y = np.array([i["y"] for i in items])
    per_seed = [float((probs[s].argmax(-1) == y).mean()) for s in range(len(seeds))]
    p = probs.mean(0)                                   # seeds averaged, then one prediction per window
    pred = p.argmax(-1)
    cm = C.confusion(y, pred)
    # one prediction per held-out VIDEO = mean probability of its windows
    vids = sorted({i["clip"] for i in items})
    vy = np.array([next(i["y"] for i in items if i["clip"] == v) for v in vids])
    vp = np.array([p[[k for k, i in enumerate(items) if i["clip"] == v]].mean(0).argmax() for v in vids])
    fold_acc = [float((pred[[k for k, i in enumerate(items) if i["fold"] == f]] == y[[k for k, i in enumerate(items) if i["fold"] == f]]).mean())
                for f in folds]
    return dict(window_acc=float((pred == y).mean()), macro_f1=C.macro_f1(cm), window_acc_per_seed=per_seed,
                window_acc_seed_mean=float(np.mean(per_seed)), window_acc_seed_std=float(np.std(per_seed)),
                acc_per_fold=fold_acc, per_class_recall={c: float(cm[k, k] / max(1, cm[k].sum())) for k, c in enumerate(C.CLASSES)},
                video_acc=float((vp == vy).mean()), videos_wrong=[f"{v} -> {C.CLASSES[b]}" for v, a, b in zip(vids, vy, vp) if a != b],
                confusion=cm.tolist()), pred, p


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="20261220_A")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=list(C.VARIANTS))
    ap.add_argument("--span", type=float, default=C.SPAN, help="window length in seconds (time-normalised models only)")
    ap.add_argument("--margin", type=float, default=None, help="centre margin in seconds (default span/2)")
    ap.add_argument("--tag", default="cv", help="results_final/<tag>/")
    a = ap.parse_args()
    C.SPAN, C.MARGIN = a.span, a.margin
    items, clips = C.training_windows(a.session)
    out = C.RESULTS / a.tag
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(items)} windows from {len(clips)} videos; per class: "
          + ", ".join(f"{c} {sum(i['y'] == k for i in items)}" for k, c in enumerate(C.CLASSES)))
    report = dict(environment=C.environment(), session=a.session, classes=C.CLASSES, span_s=C.SPAN, centre_margin_s=C.MARGIN if C.MARGIN is not None else C.SPAN / 2, stride_s=C.STRIDE, lead_s=C.LEAD, seeds=a.seeds,
                  split="leave one video per class out (5 folds: the five ways each class was performed)",
                  n_windows=len(items), n_videos=len(clips),
                  windows_per_class={c: sum(i["y"] == k for i in items) for k, c in enumerate(C.CLASSES)}, results={})
    table = {(i["clip"], round(i["c"], 3)): dict(clip=i["clip"], variant=i["variant"], fold=i["fold"], centre_s=round(i["c"], 3),
                                                  true=C.CLASSES[i["y"]]) for i in items}
    for name in a.models:
        r, pred, p = run(name, items, clips, a.seeds)
        report["results"][name] = r
        for i, b, q in zip(items, pred, p):
            row = table[(i["clip"], round(i["c"], 3))]
            row[f"{name}_pred"], row[f"{name}_conf"] = C.CLASSES[b], round(float(q.max()), 3)
        C.save_confusion(np.array(r["confusion"]), C.CLASSES,
                         f"{name} - held-out videos (session A), windows  acc {r['window_acc']:.1%}", out / f"confusion_{name.replace('+', '_')}.png")
        print(f"{name:14s} window acc {r['window_acc']:.3f} (seeds {r['window_acc_seed_mean']:.3f} +- {r['window_acc_seed_std']:.3f})  "
              f"F1 {r['macro_f1']:.3f}  video acc {r['video_acc']:.2f}  recall "
              + " ".join(f"{c}={v:.2f}" for c, v in r["per_class_recall"].items()), flush=True)
        (out / "cv_results.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    rows = list(table.values())
    with (out / "cv_predictions.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print("written", out)
