"""Audit actual V1 intermediate features and fit identical held-out linear probes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmark import fit
from experiment import metrics, sample, source_data
from model_v2 import masked_softmax, JOINTS


def summarize(x, mask=None):
    values = x.flatten() if mask is None else x[mask].flatten()
    return dict(shape=list(x.shape), variance=float(values.var(unbiased=False)) if len(values) else None,
                rms=float(values.square().mean().sqrt()) if len(values) else None,
                zero_fraction=float((values == 0).float().mean()) if len(values) else None)


def similarity(x, valid):
    vectors = F.normalize(x, dim=-1, eps=1e-6)
    same = vectors @ vectors.transpose(-1,-2)
    mask = valid[..., None] & valid[..., None, :] & ~torch.eye(x.size(-2), dtype=torch.bool)
    return float(same[mask].mean()) if mask.any() else None


def unpack(model, short, long):
    capture = {}
    def stash(name):
        def hook(_, args, result):
            capture[name] = (args, result)
        return hook
    handles = [module.register_forward_hook(stash(name)) for name, module in
               (("grid", model.grid), ("particle", model.particles), ("molecular", model.molecular),
                ("conv", model.grid.conv))]
    try:
        with torch.no_grad():
            _, trace = model(short, long, inspect=True)
    finally:
        for handle in handles:
            handle.remove()
    context, pooled, cell, encoded, occupancy = capture["grid"][1]
    p = capture["particle"][1]
    score, message, _ = capture["molecular"][1]
    pose, conf = trace["input_xyz"], trace["confidence"]
    valid = conf > 0
    mask = trace["particle_mask"]
    base_weight = masked_softmax(p["logits"], mask)
    final_weight = trace["particle_weight"]
    pre = (p["feature"] * base_weight[..., None]).sum(-2)
    before_same_weight = (p["feature"] * final_weight[..., None]).sum(-2)
    post = ((p["feature"] + message) * final_weight[..., None]).sum(-2)
    particle_xyz = (p["xyz"] * base_weight[..., None]).sum(-2)
    values = dict(
        original=short[:, :, JOINTS],
        hex_joint_context=context,
        hex_map_pooled=pooled,
        particle_before_molecular=torch.cat([particle_xyz, pre], -1),
        particle_after_molecular=torch.cat([trace["refined_xyz"], post], -1),
    )
    centers = trace["cell_xy"][cell]
    depth = trace["depth_centers"]
    depth_error = (pose[..., 2,None]-depth).abs().min(-1).values
    xy_error = (pose[..., :2] - centers).norm(dim=-1)
    depth_slot = (pose[..., 2,None]-depth).abs().argmin(-1)
    same = ((cell[..., None] == cell[..., None, :])
            & (depth_slot[..., None] == depth_slot[..., None, :])
            & valid[...,None] & valid[...,None,:] & ~torch.eye(pose.size(-2), dtype=torch.bool))
    pair_count = int(same.sum()) // 2
    collided = int(same.any(-1).sum())
    same_context_error = (context[..., None, :] - context.unsqueeze(-3)).norm(dim=-1)
    before_vec = torch.cat([pose, conf[...,None]], -1)
    def distribution(w):
        max_w = w.max(-1).values[valid]
        entropy = -(w * w.clamp_min(1e-8).log()).sum(-1)[valid]
        return dict(mean_top1=float(max_w.mean()), top1_over_0_75=int((max_w > .75).sum()),
                    mean_effective_k=float(entropy.exp().mean()))
    return values, dict(
        samples=len(short), valid_joint_count=int(valid.sum()), collided_joints=collided,
        same_xyz_cell_joint_pairs=pair_count, xy_quantization_mean_SW=float(xy_error[valid].mean()),
        xy_quantization_max_SW=float(xy_error[valid].max()),
        z_quantization_mean_SW=float(depth_error[valid].mean()),
        maximum_context_difference_in_same_cell=float(same_context_error[same].max()) if pair_count else None,
        grid_spatial_slots=list(encoded.shape[2:4]), pooled_width=pooled.shape[-1],
        occupancy_counts=int(occupancy.sum()),
        particle_before=distribution(base_weight), particle_after=distribution(final_weight),
        cosine_before_molecular_same_weights=similarity(before_same_weight, valid),
        cosine_after_molecular_same_weights=similarity(post, valid),
        particle_coordinate_shift_median_SW=float((trace["refined_xyz"]-pose).norm(dim=-1)[valid].median()),
        molecular_message_rms=float(message[mask].square().mean().sqrt()),
        stages=dict(raw=summarize(before_vec, valid), raster_input=summarize(capture["conv"][0][0], occupancy),
                    hex_encoded=summarize(encoded, occupancy), pooled=summarize(pooled),
                    hex_joint=summarize(context, valid), candidate_xyz=summarize(p["xyz"], mask),
                    particle_before_molecular=summarize(values["particle_before_molecular"], valid),
                    particle_after_molecular=summarize(values["particle_after_molecular"], valid),
                    molecular_message=summarize(message, mask), molecular_affinity=summarize(score, mask)),
    )


def ridge(train, y, held, active):
    x, v = train.flatten(1).numpy().astype(float), held.flatten(1).numpy().astype(float)
    center, scale = x.mean(0), np.maximum(x.std(0), .1)
    x, v = (x-center)/scale, (v-center)/scale
    cls = y.numpy()
    expected = (cls[:,None] == active[None,:]).astype(float)
    weights = 1 / np.bincount(cls)[cls]
    root = np.sqrt(weights)[:,None]
    design = np.column_stack([x, np.ones(len(x))])
    design *= root
    kernel = design @ design.T
    dual = np.linalg.solve(kernel + np.eye(len(x)), root * expected)
    return active[np.argmax(np.column_stack([v,np.ones(len(v))]) @ design.T @ dual, axis=1)]


def run(project, out):
    torch.set_num_threads(1)
    _, _, label_rows, entries, frames, xyz, conf = source_data(project)
    x, p30, _ = sample(frames, xyz, conf, entries)
    y = torch.tensor([int(r["study_id"]) for r in entries])
    groups = np.array([r["choreography_group"] for r in entries])
    pred_by_stage, details = {}, []
    for group in sorted(set(groups)):
        train, test = np.flatnonzero(groups != group), np.flatnonzero(groups == group)
        model, _, _, loss = fit("I_hpm_gru", x, p30, y, train, 14, True, 42, None)
        train_values, _ = unpack(model, x[train], p30[train])
        test_values, audit = unpack(model, x[test], p30[test])
        for key, vector in test_values.items():
            result = pred_by_stage.setdefault(key, np.full(len(x), -1))
            result[test] = ridge(train_values[key], y[train], vector, np.unique(y))
        details.append(dict(group=group, **audit, gradients=loss["peak_gradient_l2_first_last_epoch"]))
        print("V1 probe", group, flush=True)
    assert all((p >= 0).all() for p in pred_by_stage.values())
    report = dict(
        labels=[r["label_name"] for r in label_rows],
        explanation="Frozen V1 features after fold training. Fixed class-balanced ridge. Separate probes are diagnostic, not single-module causal estimates.",
        stages={key: metrics(y.numpy(), p) for key,p in pred_by_stage.items()}, folds=details,
    )
    (out / "v1_information_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.project, args.output)
