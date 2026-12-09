"""Seated-data model comparison: course baseline vs improved models, same segments, same split.  E-S1.

Run after the new seated videos are extracted, annotated and segmented by capture_pipeline.py:
  python standard_capture/compare_models.py --classes Clap "Arm Cross" "Arm Raise" Neutral \
         [--persons-from sessions] [--seeds 0 1 2] [--tag E-S1_seated]
Reads standard_capture/capture_segments.csv (written by capture_pipeline.py audit/build) and the
per-video keypoints in data/capture_keypoints/ (for context around short segments).

Compared on identical segments and an identical split:
  baseline  course pipeline: 30-frame windows, stride 15, 33 raw joints, ActionMLP; a segment is
            predicted by averaging its windows; a segment with no 30-frame window gets NO prediction
            and counts as wrong (that is what the course pipeline does to short actions)
  centre    same ActionMLP and raw joints, but one window centred on the segment, span --span s,
            time-normalised to 30 steps (keeps short actions, uses surrounding context)
  body      centre window, 13 upper joints in the shoulder frame (E-A5 / E-B1 C)
  rel       centre window, hand-made relation features (E-A5 / E-B1 E)
  hpmrel    centre window, HPM-Rel with static gates and smoothed approach rate (best in E-B4)
  (+mirror) the same with mirrored copies added to training only
Split: leave-one-person-out when >= 3 people have the classes, otherwise leave-one-video(group)-out
(reported).  Test-split videos in sessions.csv are never used here; they are for the final test only.
Metrics: accuracy, macro-F1, per-class recall, short-action recall (< 0.5 s), confusion.
"""
import argparse, csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import hpm_relation_study as H   # noqa: E402  (representations, models, fit)


def load_video(stem, cache):
    if stem not in cache:
        p = ROOT / "data" / "capture_keypoints" / f"{stem}.npz"
        z = np.load(p, allow_pickle=True)
        fr, m = H.load_p1(p)
        t = np.asarray(z["frame_time_s"])[fr] if "frame_time_s" in z.files else fr / float(z["fps"])
        cache[stem] = (m, t, float(z["fps"]))
    return cache[stem]


def segment_rows(seg_csv, classes):
    rows = [r for r in csv.DictReader(open(seg_csv, encoding="utf-8-sig")) if r["label"] in classes and r["split"] in ("train", "val")]
    out, cache = [], {}
    for r in rows:
        seg = np.load(ROOT / r["file"], allow_pickle=True)
        fr = np.unique(seg["data"][:, 0]).astype(int)
        m, t, fps = load_video(Path(r["video"]).stem, cache)
        st = np.asarray(seg["frame_time_s"]) if "frame_time_s" in seg.files else fr / fps
        _, sm = H.load_p1(ROOT / r["file"])
        out.append(dict(r, y=classes.index(r["label"]), start=float(st[0]), end=float(st[-1]) + 1 / fps,
                        seg_motion=sm, video_motion=m, video_t=t, fps=fps))
    return out


def baseline_windows(sm):
    return [sm[i:i + 30].reshape(30, 99) for i in range(0, len(sm) - 29, 15)]


def run(rows, classes, folds, model, span, seeds, mirror):
    n = len(classes)
    probs = np.full((len(seeds), len(rows), n), np.nan)
    for si, seed in enumerate(seeds):
        for held in sorted(set(folds)):
            tr = [i for i, f in enumerate(folds) if f != held]
            te = [i for i, f in enumerate(folds) if f == held]
            if model == "baseline":
                X, y = [], []
                for i in tr:
                    w = baseline_windows(rows[i]["seg_motion"]); X += w; y += [rows[i]["y"]] * len(w)
                if len(set(y)) < 2:
                    continue
                pred, _, _ = H.fit("mlp", np.asarray(X, np.float32).reshape(len(X), 30, 99), np.asarray(y), seed, n_classes=n)
                for i in te:
                    w = baseline_windows(rows[i]["seg_motion"])
                    if w:
                        probs[si, i] = pred(np.asarray(w, np.float32)).mean(0)
                continue
            rep, arch = {"centre": ("raw33", "mlp"), "body": ("body", "mlp"), "rel": ("rel", "mlp"),
                         "hpmrel": ("nodes", "hpmrel_static_smooth")}[model]
            def win(i, centre_shift=0.0):
                r = rows[i]
                c = (r["start"] + r["end"]) / 2 + centre_shift * span
                return H.window(r["video_motion"], r["video_t"], c, span)
            X, y = [], []
            rng = np.random.default_rng(seed)
            for i in tr:
                for sh in (-0.2, -0.1, 0.0, 0.1, 0.2):           # small centre jitter = 5 training windows
                    w = win(i, sh)
                    X.append(H.represent(w, rep)); y.append(rows[i]["y"])
                    if mirror:
                        X.append(H.represent(H.corrupt(w, "mirror", rng), rep)); y.append(rows[i]["y"])
            pred, _, _ = H.fit(arch, np.asarray(X, np.float32), np.asarray(y), seed, n_classes=n)
            for i in te:
                probs[si, i] = pred(np.asarray([H.represent(win(i), rep)], np.float32))[0]
    p = np.nanmean(probs, 0)
    pred = np.where(np.isnan(p).any(-1), -1, np.nan_to_num(p, nan=-1).argmax(-1))
    y = np.array([r["y"] for r in rows])
    dur = np.array([r["end"] - r["start"] for r in rows])
    cm = np.zeros((n, n + 1), int)
    for a, b in zip(y, pred):
        cm[a, b if b >= 0 else n] += 1
    rec = {c: float(cm[k, k] / max(1, cm[k].sum())) for k, c in enumerate(classes)}
    f1 = float(np.mean([2 * cm[k, k] / max(1, cm[k].sum() + cm[:, k].sum()) for k in range(n)]))
    short = dur < 0.5
    return dict(acc=float((pred == y).mean()), macro_f1=f1, per_class_recall=rec,
                short_recall=float((pred[short] == y[short]).mean()) if short.any() else None,
                n_short=int(short.sum()), no_prediction=int((pred < 0).sum()),
                confusion_with_no_prediction_column=cm.tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", nargs="+", required=True)
    ap.add_argument("--segments", default=str(HERE / "capture_segments.csv"))
    ap.add_argument("--span", type=float, default=1.0)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--models", nargs="+", default=["baseline", "centre", "body", "rel", "hpmrel", "body+mirror", "hpmrel+mirror"])
    ap.add_argument("--tag", default="E-S1_seated")
    a = ap.parse_args()
    if len(a.classes) < 3:
        ap.error("at least 3 classes (course rule)")
    rows = segment_rows(a.segments, a.classes)
    people = sorted({r["person"] for r in rows})
    by_person = len(people) >= 3
    folds = [r["person"] if by_person else r["group"] for r in rows]
    print(f"{len(rows)} segments, {len(people)} people, folds by {'person' if by_person else 'video group'}: {sorted(set(folds))}")
    for c in a.classes:
        print(f"  {c}: {sum(r['label'] == c for r in rows)} segments, {len({r['group'] for r in rows if r['label'] == c})} videos")
    out = ROOT / "results" / a.tag
    out.mkdir(parents=True, exist_ok=True)
    report = dict(classes=a.classes, folds="person" if by_person else "video_group", span_s=a.span, seeds=a.seeds,
                  n_segments=len(rows), people=people, results={})
    for m in a.models:
        base, mirror = m.split("+")[0], m.endswith("+mirror")
        r = run(rows, a.classes, folds, base, a.span, a.seeds, mirror)
        report["results"][m] = r
        print(f"{m:15s} acc {r['acc']:.3f} F1 {r['macro_f1']:.3f} short {r['short_recall']} (n={r['n_short']}) "
              f"no-pred {r['no_prediction']} recall {({k: round(v, 2) for k, v in r['per_class_recall'].items()})}", flush=True)
        (out / "compare_models.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("written", out / "compare_models.json")
