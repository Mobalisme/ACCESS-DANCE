"""Train and evaluate A–G on identical synthetic splits, with known XYZ targets."""
import argparse
import csv
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from hpm_data import synthetic_sequences
from hpm_model import HPMNet, LABELS, VARIANTS


def batches(data, indices, size):
    for idx in indices.split(size):
        yield {key:value[idx] for key,value in data.items()}


def evaluate(model, data):
    with torch.no_grad():
        outputs = [model(batch) for batch in batches(data, torch.arange(len(data["label"])), 6)]
    pose = torch.cat([o["pose"] for o in outputs])
    action = torch.cat([o["action"] for o in outputs])
    target = data["target"]
    error = (pose - target).abs()
    selected = data["stress_mask"]
    truth, pred = data["label"], action.argmax(-1)
    cm = 31.
    return {"xyz_mae_cm": float(error.mean()*cm), "z_mae_cm": float(error[...,2].mean()*cm),
            "raw_z_mae_cm": float((data["pose"][...,2]-target[...,2]).abs().mean()*cm),
            "stress_z_mae_cm": float(error[...,2][selected].mean()*cm) if selected.any() else None,
            "raw_stress_z_mae_cm": float((data["pose"][...,2]-target[...,2]).abs()[selected].mean()*cm)
            if selected.any() else None,
            "accuracy_pct": 100*float((pred == truth).float().mean()),
            "confusion": torch.bincount(truth*len(LABELS)+pred, minlength=len(LABELS)**2)
                .reshape(len(LABELS),len(LABELS)).tolist()}


def train(out, epochs, seeds, size):
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True, exist_ok=True)
    train_set = synthetic_sequences(size, 124, "train")
    test_set = synthetic_sequences(36, 911, "test")
    stress_set = synthetic_sequences(36, 911, "stress", stress=True)
    report = {"seeds":seeds, "train_count":size, "test_count":36, "epochs":epochs,
              "data_seeds":{"train":124,"test_and_paired_stress":911},
              "cm_per_shoulder_width":31., "labels":LABELS, "rows":[]}
    for seed in seeds:
        for name in VARIANTS:
            torch.manual_seed(seed)
            order = torch.Generator().manual_seed(seed)
            model = HPMNet(name)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.004, weight_decay=.001)
            before = {key:p.detach().clone() for key,p in model.named_parameters()}
            shape = {}
            started = time.monotonic()
            for epoch in range(epochs):
                model.train()
                for batch in batches(train_set, torch.randperm(size,generator=order), 6):
                    y = model(batch)
                    cls = F.cross_entropy(y["action"],batch["label"])
                    xyz = F.smooth_l1_loss(y["pose"],batch["target"],beta=.15)
                    loss = cls + 3*xyz
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 4.)
                    optimizer.step()
            model.eval()
            with torch.no_grad():
                observed = model({k:v[:1] for k,v in test_set.items()}, inspect=True)
                for key in ("raster","feature_map","pose","action","relation_weight"):
                    if key in observed:
                        shape[key] = list(observed[key].shape)
                if model.spatial is not None:
                    shape["weight"] = list(model.spatial.weight.shape)
                    shape["bias"] = list(model.spatial.bias.shape)
                if "particles" in observed:
                    shape["particle_xyz"] = list(observed["particles"]["xyz"].shape)
            delta = {key:float((p.detach()-before[key]).norm()) for key,p in model.named_parameters()
                     if key in ("spatial.weight","particles.offset.weight","particles.logit.weight",
                                "molecular.relation.0.weight","temporal.weight_hh_l0")}
            row = {"variant":name,"seed":seed,"parameters":sum(p.numel() for p in model.parameters()),
                   "shapes":shape,"updates_l2":delta,"test":evaluate(model,test_set),
                   "stress":evaluate(model,stress_set)}
            print(f"{name} {VARIANTS[name]:25} seed {seed}: Z MAE {row['test']['z_mae_cm']:.2f} cm; "
                  f"sign-flip Z MAE {row['stress']['stress_z_mae_cm']:.2f} cm; "
                  f"action {row['test']['accuracy_pct']:.1f}%  ({time.monotonic()-started:.1f}s)", flush=True)
            if seed == seeds[0] and name in ("B","C","G"):
                torch.save({"weights":model.state_dict(),"variant":name,"labels":LABELS,"seed":seed},out/f"model_{name}.pt")
                print("  Shapes",shape,"  Weight updates (L2)",delta,flush=True)
            report["rows"].append(row)
            (out/"synthetic_results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    with (out/"synthetic_comparison.csv").open("w",newline="",encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant","seed","parameters","xyz_mae_cm","z_mae_cm","sign_flip_z_mae_cm","accuracy_pct"])
        for r in report["rows"]:
            writer.writerow([r["variant"],r["seed"],r["parameters"],r["test"]["xyz_mae_cm"],
                             r["test"]["z_mae_cm"],r["stress"]["stress_z_mae_cm"],r["test"]["accuracy_pct"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=Path("output"))
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--samples",type=int,default=72)
    p.add_argument("--seeds",type=int,nargs="+",default=[11,29,47])
    a = p.parse_args()
    if a.epochs < 1 or a.samples < 12 or a.samples % len(LABELS):
        p.error("Use positive epochs and at least 12 samples, a multiple of the class count.")
    train(a.out,a.epochs,a.seeds,a.samples)
