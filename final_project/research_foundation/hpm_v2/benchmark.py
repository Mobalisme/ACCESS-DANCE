"""Train V2 and estimate held-out performance under the existing v4 protocol."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from model_v2 import EDGE_NAMES, HPMV2, JOINTS
from experiment import Classifier, digest, metrics, reflect, sample, source_data, suppression, write_csv

V1 = ("A_baseline_mlp", "C_relationship_mlp", "I_hpm_gru")
SPECS = {
    "original_only": dict(streams="A", strategy=None),
    "relationship_only": dict(streams="C", strategy=None),
    "spatial_only": dict(streams="B"),
    "improved_particle": dict(streams="B", edges=()),
    "improved_molecular_direct": dict(streams="B", strategy=None),
    "concat": {},
    "residual": dict(fusion="residual"),
    "fixed": dict(fusion="fixed"),
    "gated": dict(fusion="gated"),
    "adaptive": dict(fusion="adaptive"),
    "temporal": dict(fusion="adaptive", temporal=True),
    "no_spatial_edge": dict(edges=tuple(n for n in EDGE_NAMES if n != "spatial")),
    "no_anatomical_edge": dict(edges=tuple(n for n in EDGE_NAMES if n != "anatomical")),
    "no_temporal_edge": dict(edges=tuple(n for n in EDGE_NAMES if n != "temporal")),
    "no_edges": dict(edges=()),
    "no_particle": dict(strategy=None),
    "uniform_particle": dict(strategy="uniform"),
    "motion_particle": dict(strategy="motion"),
    "uncertainty_particle": dict(strategy="uncertainty"),
    "multiple_depths": dict(strategy="multiple"),
    "frozen_depth": {},
    "partial_depth": {},
}
FOLLOWUP = {
    "ordered_relationship": dict(streams="C", strategy=None, ordered=True),
    "ordered_particle": dict(streams="B", edges=(), ordered=True),
    "ordered_concat": dict(ordered=True),
    "ordered_concat_no_edges": dict(edges=(), ordered=True),
}
SPECS.update(FOLLOWUP)


def load_model(name, depth_path):
    model = Classifier(name) if name in V1 else HPMV2(**SPECS[name])
    if name in ("frozen_depth", "partial_depth"):
        model.b.bank.load_state_dict(torch.load(depth_path, map_location="cpu", weights_only=True))
        for key, param in model.b.bank.named_parameters():
            param.requires_grad_(name == "partial_depth" and key.startswith("scorer.4."))
    return model


def evaluate(model, short, long, y, indices, blocked, weights):
    with torch.no_grad():
        logits = model(short[indices], long[indices])[0].masked_fill(blocked, -1e4)
        loss = F.cross_entropy(logits, y[indices], weight=weights)
    return logits.argmax(-1), float(loss)


def fit(name, short, long, y, train, epochs, augment, seed, depth_path, *, lr=.004, batch=10):
    torch.manual_seed(seed)
    model = load_model(name, depth_path)
    trainable = [p for p in model.parameters() if p.requires_grad]
    start = {key: param.detach().clone() for key, param in model.named_parameters()}
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=.01)
    x, baseline, target = short[train], long[train], y[train]
    left, left_base = reflect(x), reflect(baseline)
    blocked = suppression(target.unique())
    weights = torch.bincount(target, minlength=12).clamp_min(1).float().rsqrt()
    histories, peak = [], {}
    for epoch in range(epochs):
        flip = ((torch.arange(len(train)) + epoch) % 2 == 1)[:, None, None, None]
        first = torch.where(flip, left, x) if augment else x
        second = torch.where(flip, left_base, baseline) if augment else baseline
        losses = []
        for ids in torch.randperm(len(train)).split(batch):
            optimizer.zero_grad()
            logits, _ = model(first[ids], second[ids])
            loss = F.cross_entropy(logits.masked_fill(blocked, -1e4), target[ids], weight=weights)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Nonfinite training loss in {name}")
            loss.backward()
            if epoch in (0, epochs - 1):
                norms = {}
                for key, param in model.named_parameters():
                    module = key.rsplit(".", 1)[0] if "." in key else key
                    if param.grad is not None:
                        norms[module] = norms.get(module, 0.) + float(param.grad.square().sum())
                for module, l2_squared in norms.items():
                    peak[module] = max(peak.get(module, 0.), math.sqrt(l2_squared))
            nn_total = torch.nn.utils.clip_grad_norm_(trainable, 5.)
            if not torch.isfinite(nn_total):
                raise RuntimeError(f"Nonfinite parameter gradient in {name}")
            optimizer.step()
            losses.append((float(loss.detach()), len(ids)))
        histories.append(sum(a*b for a,b in losses)/len(train))
    changed = {}
    for key, param in model.named_parameters():
        module = key.rsplit(".", 1)[0] if "." in key else key
        changed[module] = max(changed.get(module, 0.), float((param.detach() - start[key]).abs().max()))
        if not param.requires_grad and not torch.equal(param.detach(), start[key]):
            raise ValueError(f"Frozen parameter changed: {key}")
    return model.eval(), blocked, weights, dict(
        parameters=sum(p.numel() for p in model.parameters()), trainable=sum(p.numel() for p in trainable),
        updates=epochs*math.ceil(len(train)/batch), learning_rate=lr, optimizer="AdamW",
        weight_decay=.01, batch_size=batch, gradient_clip=5.,
        train_loss=histories, peak_gradient_l2_first_last_epoch=peak, parameter_change_linf=changed,
    )


def tests(short, long):
    source = short[:2]
    assert torch.equal(reflect(reflect(source)), source)
    assert torch.equal(reflect(source)[:, :, 11, 1:], source[:, :, 12, 1:])
    assert torch.equal(reflect(source)[:, :, 11, 0], -source[:, :, 12, 0])
    model = HPMV2(fusion="adaptive", temporal=True).eval()
    mask = torch.ones_like(source[..., 0, 0], dtype=torch.bool)
    added = torch.cat([source, torch.full_like(source[:, :2], 456.)], 1)
    padded_mask = torch.cat([mask, torch.zeros_like(mask[:, :2])], 1)
    dirty = source.clone()
    dirty[..., :3] += (source[..., 3] == 0)[..., None] * 99.
    with torch.no_grad():
        result = model(source)[0]
        torch.testing.assert_close(result, model(added, time_mask=padded_mask)[0], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(result, model(dirty)[0])
        _, details = model(source, inspect=True)
        bank = details["candidates"]
        torch.testing.assert_close(bank["probability"].sum(-1), (details["confidence"] > 0).float())
        for name, w in details["edge_weight"].items():
            assert torch.isfinite(w).all()
            if name == "temporal":
                assert not w[:, 0, :, 0].any() and not w[:, -1, :, 1].any()
    return dict(mirror_involution=True, mirror_joint_exchange=True, padded_tail_invariant=True,
                masked_joint_xyz_invariant=True, particle_mask_sum=True, temporal_boundary_mask=True)


def tiny(short, long, y, entries, depth_path):
    chosen = []
    # Select first two best-observed occurrences of three classes using visibility only.
    for label in (0, 1, 8):
        ids = torch.flatnonzero(y == label).tolist() if hasattr(torch, "flatnonzero") else (y == label).nonzero().flatten().tolist()
        ids.sort(key=lambda i: float((short[i, :, JOINTS, 3] > 0).float().mean()), reverse=True)
        chosen += ids[:2]
    outcomes = {}
    for name in ("A_baseline_mlp", "I_hpm_gru", "temporal"):
        model, blocked, weights, info = fit(name, short, long, y, chosen, 120, False, 42,
                                             depth_path, lr=.006, batch=len(chosen))
        pred, loss = evaluate(model, short, long, y, chosen, blocked, weights)
        outcomes[name] = dict(correct=int((pred == y[chosen]).sum()), total=len(chosen),
                              final_training_loss=loss, **info)
    return dict(segment_ids=[entries[i]["segment_id"] for i in chosen],
                protocol="training examples only", results=outcomes)


def serialize_trace(out, name, entry, group, frames, trace, labels, predicted, logits):
    values = dict(frame_ids=frames, logits=logits.detach().numpy())
    for key, item in trace.items():
        if torch.is_tensor(item):
            values[key] = item.detach().numpy()
        elif isinstance(item, dict):
            for field, value in item.items():
                if torch.is_tensor(value):
                    values[f"{key}_{field}"] = value.detach().numpy()
    stem = f"{name}_{entry['segment_id']}.npz"
    np.savez_compressed(out / stem, **values)
    return dict(run=name, segment=entry["segment_id"], group=group, actual=entry["study_label"],
                predicted=labels[predicted], file=stem, frame_ids=frames.tolist())


def compare(project, output, names, epochs):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True)
    raw, v3, label_rows, entries, frames, xyz, confidence = source_data(project)
    labels = [row["label_name"] for row in label_rows]
    short, long, selected_frames = sample(frames, xyz, confidence, entries)
    y = torch.tensor([int(r["study_id"]) for r in entries])
    groups = np.asarray([r["choreography_group"] for r in entries])
    derived = output / "depth_directional.pt"
    check = tests(short, long)
    check["tiny"] = tiny(short, long, y, entries, derived)
    (output / "implementation_checks.json").write_text(json.dumps(check, indent=2), encoding="utf-8")
    print("Tiny fit", {k: r["correct"] for k,r in check["tiny"]["results"].items()}, flush=True)
    results, predictions, trace_index = {}, [], []
    for name in names:
        predicted = torch.full_like(y, -1)
        fold_rows = []
        for group in sorted(set(groups)):
            train = np.flatnonzero(groups != group)
            test = np.flatnonzero(groups == group)
            model, blocked, weights, info = fit(name, short, long, y, train, epochs, True, 42, derived)
            pred, val_loss = evaluate(model, short, long, y, test, blocked, weights)
            predicted[test] = pred
            fold_rows.append(dict(group=group, validation_loss=val_loss, val_samples=len(test), **info))
            for i, p in zip(test, pred.tolist()):
                predictions.append(dict(model=name, group=group, segment_id=entries[i]["segment_id"],
                                        label=labels[int(y[i])], prediction=labels[p], correct=int(y[i]==p)))
                if name in ("I_hpm_gru", "temporal") and entries[i]["segment_id"] in ("V3_43", "V3_44", "V3_46"):
                    with torch.no_grad():
                        logits, trace = model(short[i:i+1], long[i:i+1], inspect=True)
                    trace_index.append(serialize_trace(output, name, entries[i], group, selected_frames[i],
                                                       trace, labels, p, logits.masked_fill(blocked,-1e4)[0]))
        result = metrics(y.numpy(), predicted.numpy())
        result.update(parameters=fold_rows[0]["parameters"], trainable=fold_rows[0]["trainable"], folds=fold_rows)
        results[name] = result
        print(name, f"{result['correct']}/{result['total']} macro F1 {result['macro_f1']:.3f}", flush=True)
        # Save incrementally to preserve completed comparisons.
        (output / "real_results.json").write_text(json.dumps(dict(
            labels=labels, windows_sha256=digest(v3 / "segments.csv"), pose_sha256=digest(raw),
            split="same recording, one choreography block held out at a time",
            augmentation="same alternating training-only anatomical left-right reflection as v4",
            untested_ids=["05", "07", "11"], independent_results=None, seed=42, epochs=epochs,
            runs=results, trace_index=trace_index,
        ), indent=2), encoding="utf-8")
        write_csv(output / "real_predictions.csv", predictions)
        write_csv(output / "real_class_metrics.csv", [
            dict(model=key, label=labels[i], **metric)
            for key, run in results.items() for i, metric in enumerate(run["per_class"])
        ])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--epochs", type=int, default=14)
    cli.add_argument("--models", nargs="+", choices=[*V1,*SPECS],
                     default=[*V1, *(name for name in SPECS if name not in FOLLOWUP)])
    args = cli.parse_args()
    compare(args.project, args.output, args.models, args.epochs)
