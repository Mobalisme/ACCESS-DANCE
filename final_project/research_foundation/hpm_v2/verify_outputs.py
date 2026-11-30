"""Merge follow-up runs and verify the staged comparison artifacts."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from benchmark import fit, serialize_trace
from experiment import read, sample, source_data, write_csv
from hpm_model import AdaptiveParticles
from model_v2 import CandidateBank


def gradient_paths():
    torch.manual_seed(42)
    pose = torch.randn(1, 6, 8, 3)
    confidence = torch.full((1,6,8), .75)
    context = torch.randn(1,6,8,8)
    original = AdaptiveParticles(8)(pose, context, confidence, torch.zeros(1,6,8,dtype=torch.long))
    assert not original["mask"].requires_grad
    modern = CandidateBank("directional")(pose,confidence)
    modern["logits"].retain_grad()
    modern["refined"][...,2].square().mean().backward()
    grads = modern["logits"].grad
    rates = (grads.abs() > 0).float().mean()
    assert torch.isfinite(grads).all() and rates > .95
    return dict(
        v1_discrete_candidate_mask_has_gradient=False,
        v2_fraction_of_candidate_logits_with_gradient=float(rates),
        note="Synthetic gradient path test. Does not assert a useful gradient on every real frame.",
    )


def audit_trace(out, report):
    observations = []
    for entry in report["trace_index"]:
        if entry["run"] != "temporal":
            continue
        with np.load(out / entry["file"],allow_pickle=False) as data:
            valid = data["confidence"] > 0
            mask = valid[...,None] & valid[...,None,:] & ~np.eye(8,dtype=bool)
            def cos(key):
                arr = data[key]
                arr = arr / np.linalg.norm(arr,axis=-1,keepdims=True).clip(1e-6)
                scores = arr @ arr.swapaxes(-1,-2)
                return float(scores[mask].mean())
            p = data["candidates_probability"]
            assert np.allclose(p.sum(-1),valid,atol=1e-6)
            branch, gate = data["branches"], data["fusion_weight"]
            assert np.allclose(gate.sum(-1),1,atol=1e-6)
            observations.append(dict(segment=entry["segment"],branch_shape=list(branch.shape),
                                     branch_variance=branch.var(axis=(0,1,3)).tolist(),
                                     branch_activation_rms=np.sqrt((branch**2).mean(axis=(0,1,3))).tolist(),
                                     node_cosine_before=cos("node_before"), node_cosine_after=cos("node_after"),
                                     gate_mean=gate.mean((0,1)).tolist(), gate_range_per_branch=np.ptp(gate[0],axis=0).tolist(),
                                     edge_mix=data["edge_mix"].tolist()))
    return observations


def merge(project, out, extra):
    torch.set_num_threads(1)
    report = json.loads((out / "real_results.json").read_text(encoding="utf-8"))
    later = json.loads((extra / "real_results.json").read_text(encoding="utf-8"))
    for key in ("labels","windows_sha256","pose_sha256","split","augmentation","seed","epochs"):
        if report[key] != later[key]:
            raise ValueError(f"Mismatched experiment condition: {key}")
    report["runs"].update(later["runs"])
    report["followup_models"] = list(later["runs"])
    _, _, _, entries, frames, xyz, conf = source_data(project)
    x, p30, clocks = sample(frames,xyz,conf,entries)
    y = torch.tensor([int(row["study_id"]) for row in entries])
    groups = np.array([row["choreography_group"] for row in entries])
    best = max(("ordered_concat","ordered_concat_no_edges"),key=lambda name: report["runs"][name]["macro_f1"])
    report["trace_index"] = [row for row in report["trace_index"] if row["run"] not in later["runs"]]
    for previous in [row for row in report["trace_index"] if row["run"] == "temporal"]:
        i = next(i for i,row in enumerate(entries) if row["segment_id"] == previous["segment"])
        group = groups[i]
        model, blocked, _, _ = fit(best,x,p30,y,np.flatnonzero(groups!=group),
                                    report["epochs"],True,report["seed"],None)
        with torch.no_grad():
            logits, trace = model(x[i:i+1],p30[i:i+1],inspect=True)
            logits = logits.masked_fill(blocked,-1e4)[0]
            prediction = int(logits.argmax())
        report["trace_index"].append(serialize_trace(
            out,best,entries[i],group,clocks[i],trace,report["labels"],prediction,logits))
    report["visual_followup_model"] = best
    checks = json.loads((out / "implementation_checks.json").read_text(encoding="utf-8"))
    checks.update(gradient_paths=gradient_paths(), selected_v2_traces=audit_trace(out,report))
    (out / "implementation_checks.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    for file in ("real_class_metrics.csv","real_predictions.csv"):
        rows = [row for row in read(out/file) if row["model"] not in later["runs"]] + read(extra/file)
        write_csv(out/file,rows)
    predictions = read(out / "real_predictions.csv")
    for name, values in report["runs"].items():
        rows = [r for r in predictions if r["model"] == name]
        matrix = np.asarray(values["confusion_true_rows"])
        assert len({r["segment_id"] for r in rows}) == len(rows) == matrix.sum() == 49
        assert sum(int(row["correct"]) for row in rows) == values["correct"] == matrix.trace()
        assert len(values["folds"]) == 11 and all(values["per_class"][i]["support"] == 0 for i in (5,7,11))
        if name == best:
            assert all(
                next(r for r in rows if r["segment_id"]==entry["segment"])["prediction"] == entry["predicted"]
                for entry in report["trace_index"] if entry["run"] == best
            )
    (out / "real_results.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(f"Verified {len(report['runs'])} architectures × 49 validation segments")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ("project","out","followup"):
        cli.add_argument(arg,type=Path)
    a = cli.parse_args()
    merge(a.project,a.out,a.followup)
