"""Shared code of the final pipeline (data loading, windows, models).

Classes (seated, self-filmed):  Clap / Arm Cross / Arm Raise / Neutral
Window: 1.0 s of motion.  Two input formats are built from the same window centre:
  course baseline   30 consecutive frames x 33 world joints x 3 = (30, 99)   (scripts/p2_create_dataset.py)
  time-normalised   the 1.0 s around the centre, linearly resampled to 30 steps (standard_capture/hpm_relation_study.py)
Models:
  baseline          scripts/p3_train_mlp.ActionMLP, trained exactly as p3 does (Adam 1e-3, batch 16, 30 epochs, no input scaling)
  raw33             control: the same raw 33 joints as the baseline, but built and trained like the models below
                    (1.0 s resampled to 30 steps, per-feature scaling, batch 32) - separates "how it is trained" from "what is fed"
  body / rel        the same MLP layout on body-frame joints / hand-made relation features (E-A5, E-B1)
  hpmrel            HPM-Rel, static gates, smoothed approach rate (E-B2, E-B4)
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "standard_capture"))
sys.path.insert(0, str(ROOT / "scripts"))
import hpm_relation_study as H            # noqa: E402  representations, HPM-Rel, fit
from p3_train_mlp import ActionMLP        # noqa: E402  the provided baseline model

KP = ROOT / "data" / "own_keypoints"
RESULTS = ROOT / "results_final"
MODELS = ROOT / "final_pipeline" / "models"
CLASSES = ["Clap", "Arm Cross", "Arm Raise", "Neutral"]
SPAN = 1.0            # seconds per window
STRIDE = 0.5          # seconds between window centres
LEAD, TAIL = 0.5, 0.0  # a prompted step [start, end] is used from start+LEAD to end-TAIL (time to react to the prompt)
MARGIN = None         # distance of the window centres from the ends of the usable step; None = SPAN / 2
                      # (set it to the half of the longest span when two spans are compared, so both use the same centres)
# model name -> (representation, architecture, mirrored copies in training)
VARIANTS = {"baseline": None,
            "raw33": ("raw33", "mlp", False),      # control: the baseline's raw joints, but trained like the models below
            "body": ("body", "mlp", False), "rel": ("rel", "mlp", False),
            "hpmrel": ("nodes", "hpmrel_static_smooth", False),
            "body+mirror": ("body", "mlp", True), "rel+mirror": ("rel", "mlp", True),
            "hpmrel+mirror": ("nodes", "hpmrel_static_smooth", True)}


def environment():
    import platform
    return dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__, device="cpu")


def load_clip(path):
    """-> dict(m (F,33,3) world joints of the frames with a detected pose, t (F,) seconds, n_frames, xy (N,33,2), frames)."""
    z = np.load(path, allow_pickle=True)
    fr, m = H.load_p1(path)
    return dict(m=m, t=np.asarray(z["frame_time_s"], dtype=np.float64)[fr], frames=fr, n_frames=int(z["frames"]),
                xy=z["image_xy"], t_all=np.asarray(z["frame_time_s"], dtype=np.float64), name=Path(path).stem)


def read_labels(session):
    with (KP / session / "labels.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["start_s"], r["end_s"] = float(r["start_s"]), float(r["end_s"])
    return rows


def centres(start, end):
    """Window centres inside a prompted step: every window lies in [start+LEAD, end-TAIL]."""
    m = SPAN / 2 if MARGIN is None else MARGIN
    return np.arange(start + LEAD + m, end - TAIL - m + 1e-9, STRIDE)


def baseline_window(clip, c):
    """30 consecutive frames centred on time c, raw 33 joints -> (30, 99); None if the clip has fewer than 30 frames."""
    n = len(clip["t"])
    if n < 30:
        return None
    k = int(np.argmin(np.abs(clip["t"] - c)))
    a = min(max(k - 15, 0), n - 30)
    return clip["m"][a:a + 30].reshape(30, 99)


def norm_window(clip, c):
    """1.0 s around c, resampled to 30 steps -> (30, 33, 3) world joints."""
    return H.window(clip["m"], clip["t"], c, SPAN)


def training_windows(session):
    """All windows of the class clips of one session: list of dict(clip, fold, y, c)."""
    out, clips, seen = [], {}, {}
    for r in read_labels(session):
        if r["kind"] != "class" or r["step_label"] not in CLASSES:
            continue
        name = r["clip"]
        if name not in clips:
            clips[name] = load_clip(KP / session / f"{name}.npz")
        y = CLASSES.index(r["step_label"])
        fold = seen.setdefault((y, name), sum(1 for k in seen if k[0] == y))      # 0..4 = the five ways each class was performed
        for c in centres(r["start_s"], r["end_s"]):
            out.append(dict(clip=name, fold=fold, y=y, c=float(c), variant=r["variant"]))
    return out, clips


def fit_baseline(X, y, seed, n_classes=len(CLASSES), epochs=30, lr=1e-3, batch=16):
    """The provided ActionMLP with p3's settings.  X: (N, 30, 99) float32."""
    torch.manual_seed(seed)
    model = ActionMLP(input_size=30 * 99, num_classes=n_classes)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, yt = torch.tensor(X, dtype=torch.float32), torch.tensor(y, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(Xt), generator=g).split(batch):
            opt.zero_grad()
            F.cross_entropy(model(Xt[idx]), yt[idx]).backward()
            opt.step()
    model.eval()

    def predict(Z):
        with torch.no_grad():
            return torch.softmax(model(torch.tensor(np.asarray(Z), dtype=torch.float32)), -1).numpy()
    return predict, model


def make_inputs(name, clips, items, train, seed=0):
    """Inputs of one model for a list of windows.  Training adds mirrored copies for the '+mirror' variants."""
    if name == "baseline":
        X = [baseline_window(clips[i["clip"]], i["c"]) for i in items]
        keep = [k for k, x in enumerate(X) if x is not None]
        return np.asarray([X[k] for k in keep], np.float32), np.asarray([items[k]["y"] for k in keep]), keep
    rep, _, mirror = VARIANTS[name]
    rng = np.random.default_rng(seed)
    X, y = [], []
    for i in items:
        w = norm_window(clips[i["clip"]], i["c"])
        X.append(H.represent(w, rep)); y.append(i["y"])
        if train and mirror:
            X.append(H.represent(H.corrupt(w, "mirror", rng), rep)); y.append(i["y"])
    return np.asarray(X, np.float32), np.asarray(y), list(range(len(items)))


def fit(name, X, y, seed):
    """-> predict(Z) giving class probabilities, and the torch model."""
    if name == "baseline":
        return fit_baseline(X, y, seed)
    _, arch, _ = VARIANTS[name]
    predict, model, _ = H.fit(arch, X, y, seed, n_classes=len(CLASSES))
    return predict, model


def confusion(y, pred, n=len(CLASSES)):
    cm = np.zeros((n, n), int)
    for a, b in zip(y, pred):
        cm[int(a), int(b)] += 1
    return cm


def macro_f1(cm):
    return float(np.mean([2 * cm[k, k] / max(1, cm[k].sum() + cm[:, k].sum()) for k in range(len(cm))]))


def save_confusion(cm, labels, title, path, col_labels=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cols = col_labels or labels
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 2.2, 0.9 * len(labels) + 1.8))
    im = ax.imshow(cm, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(cols)), cols, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True (prompted)"); ax.set_title(title, fontsize=10)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
