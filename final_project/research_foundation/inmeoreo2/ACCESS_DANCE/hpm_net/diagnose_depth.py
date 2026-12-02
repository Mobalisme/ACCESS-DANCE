"""Separate candidate coverage from the quality of the selection rule."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch

from hpm_data import synthetic_sequences
from inspect_hpm import load_model


def compare_legacy(path):
    spec = importlib.util.spec_from_file_location("old_spatial",path)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    frames = np.arange(180)
    phase = frames/180*4*np.pi
    truth = np.zeros((180,33,3))
    truth[:,11,0], truth[:,12,0] = -.18,.18
    truth[:,13],truth[:,14] = [-.18,-.25,0],[.18,-.25,0]
    for elbow,wrist in ((13,15),(14,16)):
        truth[:,wrist] = truth[:,elbow]+.24*np.column_stack((np.cos(phase),np.zeros(180),np.sin(phase)))
    lengths = old.bone_lengths(truth)[0]
    valid = np.ones(truth.shape[:2],dtype=bool)
    rows = []
    for seed in (11,29,47):
        noisy = truth.copy()
        noisy[:,[15,16],2] += np.random.default_rng(seed).normal(0,.03,(len(frames),2))
        noisy[70:79,[15,16],2] *= -1
        for variant, layer in [("I",None),("J",.05)]:
            trace = {}
            refined = old.refine_depth(noisy,frames,valid.astype(float),valid,lengths,depth_layer=layer,trace=trace)
            best, covered = [], []
            for w,(idx,z,cost,chosen) in trace.items():
                delta = np.abs(z-truth[idx,w,2,None])
                best.extend(100*np.where(np.isfinite(cost),delta,np.inf).min(-1))
                covered.extend((np.where(np.isfinite(cost),delta,np.inf).min(-1)<.01).tolist())
            rows.append({"variant":variant,"seed":seed,
                         "selected_mae_cm":float(100*np.abs(refined[:,[15,16],2]-truth[:,[15,16],2]).mean()),
                         "oracle_mae_cm":float(np.mean(best)),
                         "candidate_within_1_cm_pct":100*float(np.mean(covered))})
    return rows


def compare_learned(model_path):
    net = load_model(model_path)
    results = []
    with torch.no_grad():
        for stress in (False,True):
            row = {key:[] for key in ("model_mae_cm","raw_mae_cm","oracle_bank_mae_cm","oracle_active_mae_cm",
                                      "center_active_pct")}
            test = synthetic_sequences(36,911,"stress" if stress else "test",stress=stress)
            for idx in torch.arange(36).split(6):
                batch = {k:v[idx] for k,v in test.items()}
                r = net(batch,inspect=True)
                p = r["particles"]
                select = batch["stress_mask"] if stress else torch.ones_like(batch["stress_mask"])
                truth = batch["target"][...,2]
                delta = (p["xyz"][...,2]-truth.unsqueeze(-1)).abs()
                row["oracle_bank_mae_cm"].extend((delta.min(-1).values[select]*31).tolist())
                row["oracle_active_mae_cm"].extend((delta.masked_fill(~p["mask"],1e4).min(-1).values[select]*31).tolist())
                row["model_mae_cm"].extend(((r["pose"][...,2]-truth).abs()[select]*31).tolist())
                row["raw_mae_cm"].extend(((batch["pose"][...,2]-truth).abs()[select]*31).tolist())
                row["center_active_pct"].extend((100*p["mask"][...,len(p["slices"])//2][select].float()).tolist())
            results.append({"split":"sign-flip wrist frames" if stress else "test",**{k:float(np.mean(v)) for k,v in row.items()}})
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint",type=Path,required=True)
    p.add_argument("--legacy",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    report = {"learned_G":compare_learned(a.checkpoint)}
    if a.legacy:
        report["legacy_fixed_cost"] = compare_legacy(a.legacy)
    a.out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))
