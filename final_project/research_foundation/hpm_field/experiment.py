"""Train five paired RGB-to-pose models and evaluate group-held-out clips."""
import argparse
import csv
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from field import FieldPose, JOINTS, KINDS, bond_lengths


HERE = Path(__file__).resolve().parent
STUDY = HERE.parent / "inmeoreo2" / "HPM-Pose-Study"
MANIFEST = STUDY / "data" / "manifest.json"
VALIDATION_GROUP = "wave_2"


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def split_rows(doc):
    if doc["joint_order"] != JOINTS:
        raise ValueError("Joint order differs from the archived study")
    groups = {"train": [], "validation": [], "pilot": []}
    seen = set()
    for row in doc["records"]:
        key = (row["recording"], row["frame"])
        if key in seen:
            raise ValueError(f"Duplicated frame {key}")
        seen.add(key)
        split = row["split"]
        if (split, row["label_source"]) not in (("train", "rtmpose_pseudo"), ("pilot", "visual_pilot")):
            raise ValueError("Unrecognized split or supervision")
        if split == "train" and row["group"] == VALIDATION_GROUP:
            split = "validation"
        groups[split].append(row)
    used = set()
    for rows in groups.values():
        keys = {(r["recording"], r["group"]) for r in rows}
        if not keys or used.intersection(keys):
            raise ValueError("Empty split or shared choreography group")
        used.update(keys)
    return groups


def load_split(rows, directory):
    images, targets, weights = [], [], []
    for r in rows:
        with Image.open(directory / r["image"]) as im:
            if im.size != (128, 128):
                raise ValueError(r["image"])
            images.append(torch.from_numpy(np.array(im.convert("RGB"))).permute(2, 0, 1))
        a = np.asarray(r["source_from_input"])
        xy = np.asarray([[j["x"], j["y"]] for j in r["joints"]], dtype=float)
        normalized = ((xy - a[:, 2]) @ np.linalg.inv(a[:, :2]).T) * (2 / 127) - 1
        valid = np.isfinite(normalized).all(-1)
        if r["split"] == "train":
            valid &= (np.abs(normalized) <= 1).all(-1)
        w = np.array([j["confidence"] if j["state"] in ("visible", "pseudo") else 0
                      for j in r["joints"]])
        targets.append(np.nan_to_num(normalized))
        weights.append(w * valid)
    return (torch.stack(images).float() / 255, torch.tensor(np.stack(targets)).float(),
            torch.tensor(np.stack(weights)).float())


def objective(result, xy, weight):
    estimate, mass, atoms = result
    squared = (atoms.detach() - xy.unsqueeze(-2)).square().sum(-1)
    teacher = (-squared / (2 * 0.10**2)).softmax(-1)
    density_loss = -(teacher * mass.clamp_min(1e-12).log()).sum(-1)
    point_loss = F.smooth_l1_loss(estimate, xy, reduction="none", beta=0.1).sum(-1)
    return ((density_loss + 4 * point_loss) * weight).sum() / weight.sum().clamp_min(1)


def score_rows(rows, predictions, name, seed):
    """Source-pixel PCK. Every visible reference counts, including missed detections."""
    records = []
    for row, xy in zip(rows, predictions, strict=True):
        joints = row["joints"]
        ref = np.array([[j["x"], j["y"]] for j in joints], dtype=float)
        width = np.linalg.norm(ref[0] - ref[1])
        if not np.isfinite(width) or width <= 0:
            raise ValueError("Pilot scoring requires labeled shoulders")
        for joint, j, p, gt in zip(JOINTS, joints, xy, ref, strict=True):
            if j["state"] != "visible":
                continue
            err = np.linalg.norm(p - gt)
            records.append(dict(model=name, seed=seed, frame=row["frame"], joint=joint,
                                x=float(p[0]), y=float(p[1]), ref_x=gt[0], ref_y=gt[1],
                                error_px=float(err), normalized=float(err / width),
                                hit=int(np.isfinite(err) and err <= 0.2 * width)))
    return records


def summarize(records):
    errors = [r["error_px"] for r in records if np.isfinite(r["error_px"])]
    return dict(labeled=len(records), detected=len(errors), hits=sum(r["hit"] for r in records),
                mean_px=float(np.mean(errors)) if errors else None)


def in_source(rows, coords):
    output = []
    for row, xy in zip(rows, coords, strict=True):
        affine = np.array(row["source_from_input"])
        output.append(((xy + 1) * 63.5) @ affine[:, :2].T + affine[:, 2])
    return np.stack(output)


def fit(kind, seed, splits, tensors, epochs, out):
    torch.manual_seed(seed)
    rgb, xy, w = tensors["train"]
    model = FieldPose(kind, bond_lengths(xy, w))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.001)
    batch_rng = torch.Generator().manual_seed(seed)
    val_rgb, val_xy, val_w = tensors["validation"]
    best = float("inf")
    history = []
    checkpoint = out / f"{kind}_{seed}.pt"
    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = count = 0
        for idx in torch.randperm(len(rgb), generator=batch_rng).split(16):
            opt.zero_grad(set_to_none=True)
            loss = objective(model(rgb[idx]), xy[idx], w[idx])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training objective")
            loss.backward()
            opt.step()
            total += loss.item() * w[idx].sum().item()
            count += w[idx].sum().item()
        model.eval()
        with torch.inference_mode():
            pred, _, _ = model(val_rgb)
            val = float(((pred - val_xy).norm(dim=-1) * val_w).sum() / val_w.sum())
        history.append(dict(epoch=epoch, train_loss=total / count, validation_distance=val))
        if val < best:
            best = val
            torch.save(dict(kind=kind, seed=seed, epoch=epoch, state=model.state_dict(),
                            joint_order=JOINTS), checkpoint)
    save_csv(out / f"{kind}_{seed}_history.csv", history)
    saved = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(saved["state"])
    with torch.inference_mode():
        xy = model(tensors["pilot"][0])[0].numpy()
    records = score_rows(splits["pilot"], in_source(splits["pilot"], xy), kind, seed)
    result = dict(model=kind, seed=seed, best_epoch=saved["epoch"], validation_distance=best,
                  parameters=sum(p.numel() for p in model.parameters()),
                  seconds=round(time.perf_counter() - start, 2), **summarize(records))
    print(result, flush=True)
    return records, result


def run(out, seeds, epochs):
    if len(set(seeds)) != len(seeds) or epochs < 1:
        raise ValueError("Provide unique seeds and at least one epoch")
    splits = split_rows(json.loads(MANIFEST.read_text()))
    tensors = {k: load_split(rows, MANIFEST.parent) for k, rows in splits.items()}
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    config = dict(seeds=seeds, epochs=epochs, batch_size=16, learning_rate=0.002,
                  weight_decay=0.001, optimizer="AdamW", device="cpu", torch=torch.__version__,
                  python=platform.python_version(), validation_group=VALIDATION_GROUP,
                  selection="minimum confidence-weighted validation distance in [-1,1] units",
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (MANIFEST, HERE / "field.py", Path(__file__))})
    (out / "config.json").write_text(json.dumps(config, indent=2))
    save_csv(out / "split.csv", [dict(split=k, recording=r["recording"], group=r["group"],
                                      segment=r["segment"], frame=r["frame"], labels=r["label_source"])
                                 for k, rows in splits.items() for r in rows])
    records, results = [], []
    for seed in seeds:
        for kind in KINDS:
            joint_rows, result = fit(kind, seed, splits, tensors, epochs, out)
            records.extend(joint_rows)
            results.append(result)
    save_csv(out / "pilot_joints.csv", records)
    save_csv(out / "results.csv", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[416, 417, 418])
    parser.add_argument("--epochs", type=int, default=14)
    args = parser.parse_args()
    run(args.out, args.seeds, args.epochs)
