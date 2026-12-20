"""Final pipeline, step 4: test on the evaluation session (B) - videos that were never used for training or validation.

The test videos are continuous: the screen prompts 16 class segments (4 per class), 3 moves OUTSIDE the classes
(Side Reach, Arm Wave, Torso Twist) and "hold still" transitions between them.  The models from step 3 slide over the
whole video (one prediction every 0.5 s).  Scoring rules (fixed before session B was read):
  - a window is scored for a prompted step when the 2.0 s around its centre lies inside [start + 0.5 s, end] of that step
    (0.5 s = time to react to the prompt); the baseline's 30-frame window uses the same centres
  - segment prediction = mean probability of the segment's scored windows
  - class segments -> accuracy, confusion matrix;  outside-class segments -> what the model calls them, with confidence
  - transitions / still -> share called Neutral (reported, not part of the accuracy)
Labels are the prompt times (what was asked, when), not a frame-by-frame check of what was done.

Run from final_project/:
    python final_pipeline/s4_test.py --session 20261220_B
Writes results_final/test/<clip>/: test_results.json, windows.csv, confusion_<model>.png, timeline.png
"""
import argparse
import csv
import json

import numpy as np

import common as C
import s3_train as S

LEAD, HALF = 0.5, 1.0


def predict_video(clip, models):
    cs = np.arange(HALF, clip["t"][-1] - HALF + 1e-9, C.STRIDE)
    out = {}
    for name, (pred, variant, span) in models.items():
        C.SPAN = span
        if variant == "baseline":
            X = np.asarray([C.baseline_window(clip, c) for c in cs], np.float32)
        else:
            rep = C.VARIANTS[variant][0]
            X = np.asarray([C.H.represent(C.norm_window(clip, c), rep) for c in cs], np.float32)
        out[name] = pred(X)
    return cs, out


def step_of(steps, c):
    """(step index, scored?) for a window centre."""
    for k, s in enumerate(steps):
        if s["start_s"] <= c < s["end_s"]:
            return k, (c - HALF >= s["start_s"] + LEAD - 1e-9 and c + HALF <= s["end_s"] + 1e-9)
    return -1, False


def timeline(path, steps, cs, probs, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    col = {"Clap": "#257de0", "Arm Cross": "#f47230", "Arm Raise": "#00b894", "Neutral": "#f2a600"}
    fig, ax = plt.subplots(figsize=(13, 0.75 * (len(probs) + 1) + 1.6))
    rows = ["prompt"] + list(probs)
    for s in steps:
        outside = "outside_classes" in s["tags"]
        c = col.get(s["step_label"], "#555555" if outside else "#e4e4e4")
        ax.barh(len(rows) - 1, s["end_s"] - s["start_s"], left=s["start_s"], color=c, edgecolor="white", height=0.8)
        if s["step_label"] not in ("transition", "still"):
            ax.text((s["start_s"] + s["end_s"]) / 2, len(rows) - 1, s["step_label"].replace(" ", "\n"), ha="center", va="center", fontsize=6,
                    color="white" if outside else "#191919")
    for r, name in enumerate(probs):
        y = len(rows) - 2 - r
        for c, p in zip(cs, probs[name]):
            ax.barh(y, C.STRIDE, left=c - C.STRIDE / 2, color=col[C.CLASSES[int(p.argmax())]], height=0.8, alpha=0.35 + 0.65 * float(p.max()))
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_yticks(range(len(rows)), rows[::-1]); ax.set_xlabel("time (s)"); ax.set_xlim(0, steps[-1]["end_s"]); ax.set_title(title, fontsize=10)
    ax.legend(handles=[Patch(color=v, label=k) for k, v in col.items()] + [Patch(color="#555555", label="outside the classes (prompt)"),
                                                                             Patch(color="#e4e4e4", label="hold still / transition (prompt)")],
              ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="20261220_B")
    ap.add_argument("--models", nargs="+", default=list(S.TESTED))
    a = ap.parse_args()
    models = {m: S.load(m) for m in a.models}
    labels = C.read_labels(a.session)
    for clip_name in sorted({r["clip"] for r in labels if r["kind"] == "test"}):
        steps = [r for r in labels if r["clip"] == clip_name]
        clip = C.load_clip(C.KP / a.session / f"{clip_name}.npz")
        cs, probs = predict_video(clip, models)
        out = C.RESULTS / "test" / clip_name
        out.mkdir(parents=True, exist_ok=True)
        where = [step_of(steps, c) for c in cs]
        report = dict(environment=C.environment(), session=a.session, clip=clip_name, posture=steps[0]["posture"], frames=clip["n_frames"], frames_with_pose=int(len(clip["t"])),
                      classes=C.CLASSES, n_windows=int(len(cs)), scoring="see the docstring of s4_test.py", models={})
        rows = [dict(centre_s=round(float(c), 2), step=k, prompt=steps[k]["step_label"] if k >= 0 else "", tags=steps[k]["tags"] if k >= 0 else "",
                     scored=int(ok)) for c, (k, ok) in zip(cs, where)]
        for name in models:
            p = probs[name]
            seg, outside, still_n, still_neutral = [], [], 0, 0
            wy, wp = [], []
            for k, s in enumerate(steps):
                idx = [i for i, (kk, ok) in enumerate(where) if kk == k and ok]
                if s["step_label"] in ("transition", "still"):
                    inside = [i for i, (kk, _) in enumerate(where) if kk == k and cs[i] - 0.5 >= s["start_s"] and cs[i] + 0.5 <= s["end_s"]]
                    still_n += len(inside); still_neutral += int(sum(p[i].argmax() == C.CLASSES.index("Neutral") for i in inside))
                    continue
                if not idx:
                    continue
                q = p[idx].mean(0)
                rec = dict(step=k, prompt=s["step_label"], start_s=s["start_s"], end_s=s["end_s"], predicted=C.CLASSES[int(q.argmax())],
                           confidence=round(float(q.max()), 3), windows=len(idx),
                           window_predictions=[C.CLASSES[int(p[i].argmax())] for i in idx])
                if s["step_label"] in C.CLASSES:
                    rec["correct"] = rec["predicted"] == s["step_label"]
                    seg.append(rec)
                    wy += [C.CLASSES.index(s["step_label"])] * len(idx); wp += [int(p[i].argmax()) for i in idx]
                else:
                    outside.append(rec)
            sy = [C.CLASSES.index(r["prompt"]) for r in seg]; sp = [C.CLASSES.index(r["predicted"]) for r in seg]
            cm_w, cm_s = C.confusion(wy, wp), C.confusion(sy, sp)
            conf_in = [r["confidence"] for r in seg]; conf_out = [r["confidence"] for r in outside]
            report["models"][name] = dict(
                segment_acc=float(np.mean([r["correct"] for r in seg])), n_segments=len(seg), segment_macro_f1=C.macro_f1(cm_s),
                window_acc=float(np.mean(np.array(wy) == np.array(wp))), n_scored_windows=len(wy), window_macro_f1=C.macro_f1(cm_w),
                per_class_window_recall={c: float(cm_w[i, i] / max(1, cm_w[i].sum())) for i, c in enumerate(C.CLASSES)},
                confusion_windows=cm_w.tolist(), confusion_segments=cm_s.tolist(), segments=seg, outside_class_segments=outside,
                mean_confidence_class_segments=float(np.mean(conf_in)), mean_confidence_outside_segments=float(np.mean(conf_out)) if conf_out else None,
                hold_still_windows=still_n, hold_still_called_neutral=still_neutral)
            # confusion image: the 4 classes + one row per outside-class move
            extra = sorted({r["prompt"] for r in outside})
            cm_img = np.vstack([cm_w] + [[sum(w == c for r in outside if r["prompt"] == e for w in r["window_predictions"]) for c in C.CLASSES] for e in extra])
            m = report["models"][name]
            C.save_confusion(cm_img, C.CLASSES + [f"({e})" for e in extra],
                             f"{name} - test {steps[0]['posture']} (session B), windows  acc {m['window_acc']:.1%}, segments {int(round(m['segment_acc'] * len(seg)))}/{len(seg)}",
                             out / f"confusion_{name}.png", col_labels=C.CLASSES)
            for r, q in zip(rows, p):
                r[f"{name}_pred"], r[f"{name}_conf"] = C.CLASSES[int(q.argmax())], round(float(q.max()), 3)
                for c, v in zip(C.CLASSES, q):
                    r[f"{name}_p_{c.replace(' ', '')}"] = round(float(v), 4)
            print(f"{clip_name} {name:9s} segments {int(round(m['segment_acc'] * len(seg)))}/{len(seg)}  windows {m['window_acc']:.3f} (n={len(wy)})  "
                  f"F1 {m['window_macro_f1']:.3f}  outside-class -> {[(r['prompt'], r['predicted'], r['confidence']) for r in outside]}  "
                  f"hold-still called Neutral {still_neutral}/{still_n}")
        (out / "test_results.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
        with (out / "windows.csv").open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
        timeline(out / "timeline.png", steps, cs, {n: probs[n] for n in models}, f"{clip_name}: prompt vs prediction (colour = class, opacity = confidence)")
        print("written", out)
