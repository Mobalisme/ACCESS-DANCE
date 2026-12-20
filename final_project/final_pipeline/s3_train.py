"""Final pipeline, step 3: train the models that are tested, on ALL 20 videos of session A, and save them.

  baseline   provided ActionMLP, raw 33 joints, 30 consecutive frames (course pipeline)
  final      relation features, 2.0 s window resampled to 30 steps, same MLP layout  (chosen in step 2, before session B was read)
  hpmrel     HPM-Rel on the same 2.0 s window (kept for reference; not the final model)
Each is trained with seeds 0, 1, 2; a prediction is the mean probability of the three.

Run from final_project/:
    python final_pipeline/s3_train.py --session 20261220_A
Writes final_pipeline/models/<name>_seed<k>.pth  (weights + input scaling + settings).
"""
import argparse
import json

import numpy as np
import torch

import common as C

# name -> (variant in common.VARIANTS, window seconds)
TESTED = {"baseline": ("baseline", 1.0), "final": ("rel", 2.0), "hpmrel": ("hpmrel", 2.0)}
MARGIN = 1.0      # all three use the same window centres (>= 1.0 s from the ends of the usable part of a step)


def train(name, session, seeds):
    variant, span = TESTED[name]
    C.SPAN, C.MARGIN = span, MARGIN
    items, clips = C.training_windows(session)
    out = []
    for seed in seeds:
        X, y, _ = C.make_inputs(variant, clips, items, train=True, seed=seed)
        _, model = C.fit(variant, X, y, seed)
        ck = dict(name=name, variant=variant, span_s=span, classes=C.CLASSES, seed=seed, state_dict=model.state_dict(),
                  n_train_windows=int(len(X)), session=session)
        if variant != "baseline" and C.VARIANTS[variant][1] == "mlp":      # same scaling as hpm_relation_study.fit
            flat = X.reshape(-1, X.shape[-1])
            ck["mu"], ck["sd"], ck["dim"] = torch.tensor(flat.mean(0)), torch.tensor(flat.std(0) + 1e-6), int(X.shape[-1])
        C.MODELS.mkdir(parents=True, exist_ok=True)
        torch.save(ck, C.MODELS / f"{name}_seed{seed}.pth")
        out.append(ck)
    return len(items)


def load(name, seeds=(0, 1, 2)):
    """-> predict(windows) -> (N, classes) mean probability of the saved seeds, plus the settings."""
    variant, span = TESTED[name]
    models = []
    for seed in seeds:
        ck = torch.load(C.MODELS / f"{name}_seed{seed}.pth", map_location="cpu", weights_only=True)
        if variant == "baseline":
            m = C.ActionMLP(input_size=30 * 99, num_classes=len(C.CLASSES)); mu, sd = 0.0, 1.0
        elif C.VARIANTS[variant][1] == "mlp":
            m = C.H.build("mlp", ck["dim"], len(C.CLASSES)); mu, sd = ck["mu"].numpy(), ck["sd"].numpy()
        else:
            m = C.H.build(C.VARIANTS[variant][1], None, len(C.CLASSES)); mu, sd = 0.0, 1.0
        m.load_state_dict(ck["state_dict"]); m.eval()
        models.append((m, mu, sd))

    def predict(Z):
        Z = np.asarray(Z, np.float32)
        with torch.no_grad():
            return np.mean([torch.softmax(m(torch.tensor((Z - mu) / sd, dtype=torch.float32)), -1).numpy() for m, mu, sd in models], 0)
    return predict, variant, span


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--session", default="20261220_A")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()
    for name in TESTED:
        n = train(name, a.session, a.seeds)
        print(f"{name}: trained on {n} windows of {a.session}, seeds {a.seeds} -> {C.MODELS}")
    (C.MODELS / "models.json").write_text(json.dumps(dict(environment=C.environment(), session=a.session, seeds=a.seeds, classes=C.CLASSES,
                                                         models={k: dict(variant=v[0], window_s=v[1]) for k, v in TESTED.items()}), indent=1), encoding="utf-8")
