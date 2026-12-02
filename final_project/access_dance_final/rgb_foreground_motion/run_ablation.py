"""Evaluate RGB background and motion in isolated, paired ablations."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

DEFAULT_PROJECT = Path(__file__).resolve().parents[2]
PRIORITY = ("Forward Reach", "Arm Cross")
CONDITIONS = ("rgb", "foreground", "motion")
GRIDS = ("square", "hex")


def compare(out, archived, seeds):
    from frozen_data import read_csv, save_csv
    historical = {(r["model"], int(r["seed"]), r["segment_id"]): r["prediction"]
                  for r in read_csv(archived/"predictions.csv")}
    predictions, summary, cases = {}, [], []
    for r in read_csv(out/"predictions.csv"):
        predictions.setdefault((r["model"],int(r["seed"])),{})[r["segment_id"]] = r
    scores = {(r["model"],int(r["seed"])):r for r in read_csv(out/"per_seed.csv")}
    for grid in GRIDS:
        for seed in seeds:
            baseline = predictions[f"rgb_{grid}7",seed]
            for entry, row in baseline.items():
                if row["prediction"] != historical[f"rgb_{grid}7",seed,entry]:
                    raise ValueError(f"Archived RGB prediction disagrees for {grid}, {seed}, {entry}.")
            for condition in CONDITIONS:
                name = f"{condition}_{grid}7"
                result = predictions[name,seed]
                score, original = scores[name,seed], scores[f"rgb_{grid}7",seed]
                row = dict(grid=grid, condition=condition, seed=seed, accuracy=float(score["accuracy"]),
                           macro_f1=float(score["macro_f1"]), correct=int(score["correct"]),
                           accuracy_delta=float(score["accuracy"])-float(original["accuracy"]),
                           macro_f1_delta=float(score["macro_f1"])-float(original["macro_f1"]),
                           repaired=sum(r["correct"]=="1" and baseline[k]["correct"]=="0" for k,r in result.items()),
                           regressed=sum(r["correct"]=="0" and baseline[k]["correct"]=="1" for k,r in result.items()))
                for label, prefix in zip(PRIORITY,("forward_reach","arm_cross")):
                    examples = [(k,r) for k,r in result.items() if r["actual"]==label]
                    row.update({f"{prefix}_correct":sum(int(r["correct"]) for _,r in examples),
                                f"{prefix}_support":len(examples)})
                    for k,r in examples:
                        cases.append(dict(grid=grid, condition=condition, seed=seed, segment_id=k,
                                          fold=r["fold"], actual=label, rgb_prediction=baseline[k]["prediction"],
                                          prediction=r["prediction"], correct=r["correct"]))
                summary.append(row)
    save_csv(out/"paired_comparison.csv",summary)
    save_csv(out/"priority_predictions.csv",cases)
    print(f"Archived RGB predictions reproduced exactly ({len(seeds)*len(GRIDS)*49}).",flush=True)


def run(project, rgb_file, encoded, mask_dir, motion_dir, resnet, out):
    sys.path.insert(0, str(project/"access_dance_final/rgb_hpm"))
    from encode_video import frozen_rgb
    from frozen_data import SEEDS, digest, frozen, legacy_imports, save_predictions, splits
    from train_visual import fit
    from visual_models import sampled_video

    legacy_imports(project)
    torch.set_num_threads(2)
    rows, groups, clocks, fps, ref = frozen(project)
    ids = [r["segment_id"] for r in rows]
    rgb_hash = digest(rgb_file)
    for path, key in ((encoded.parent/"encode_manifest.json","rgb_input_sha256"),
                      (motion_dir/"motion_manifest.json","rgb_cache_sha256"),
                      (mask_dir/"foreground_manifest.json","rgb_sha256")):
        if json.loads(path.read_text(encoding="utf-8"))[key]!=rgb_hash:
            raise ValueError(f"Input provenance mismatch at {path}.")
    weights_hash = digest(resnet)
    if weights_hash!=json.loads((encoded.parent/"encode_manifest.json").read_text(encoding="utf-8"))["resnet_weights_sha256"]:
        raise ValueError("The RGB stem weights differ from the original experiment.")
    with (np.load(encoded,allow_pickle=False) as base, np.load(mask_dir/"masked_rgb.npz",allow_pickle=False) as mask,
          np.load(motion_dir/"adjacent_motion.npz",allow_pickle=False) as flow):
        for data in (base,mask,flow):
            np.testing.assert_array_equal(data["segment_ids"],ids)
            np.testing.assert_array_equal(data["clocks"],clocks)
        base_stem = torch.from_numpy(base["features"])
        fg_rgb = mask["rgb"]
        motion = torch.from_numpy(flow["motion"])
    fg_encoded = frozen_rgb(fg_rgb.reshape(-1,*fg_rgb.shape[2:]),resnet).reshape(base_stem.shape).astype(np.float16)
    zeros = torch.zeros_like(motion)
    outputs, params = {}, {}
    labels = torch.tensor([int(r["study_id"]) for r in rows])
    for grid in GRIDS:
        original = sampled_video(base_stem,zeros,grid)
        features = {
            "rgb":original,
            "foreground":sampled_video(torch.from_numpy(fg_encoded),zeros,grid),
            "motion":sampled_video(base_stem,motion,grid),
        }
        torch.testing.assert_close(features["motion"][...,:128],original[...,:128],rtol=0,atol=0)
        for seed in SEEDS:
            by_condition = {key:np.full(len(rows),-1) for key in CONDITIONS}
            for _,train,test in splits(groups):
                for condition in CONDITIONS:
                    # The existing depth-value input slot carries motion; the RGB channels and weight shapes are shared.
                    cfg = f"rgbd_{grid}7" if condition=="motion" else f"rgb_{grid}7"
                    logits,_,n = fit(cfg,None,None,{grid:features[condition]},labels,train,test,seed,
                                     int(ref["train_epochs"]),{})
                    by_condition[condition][test] = logits.argmax(-1)
                    params[f"{condition}_{grid}7"] = n
            if (np.stack(list(by_condition.values()))<0).any():
                raise ValueError("Missing held-out predictions.")
            outputs.update({(seed,f"{key}_{grid}7"):value for key,value in by_condition.items()})
            print(f"Completed {grid} seed {seed}",flush=True)
    if set(params.values())!={11172}:
        raise ValueError("The six conditions must have matching trainable parameter counts.")
    # Present one row per intervention before changing grid or seed.
    ordered = {(seed,f"{condition}_{grid}7"):outputs[seed,f"{condition}_{grid}7"] for grid in GRIDS
               for condition in CONDITIONS for seed in SEEDS}
    save_predictions(out,ordered,rows,groups,ref,dict(
        experiment="foreground-only vs adjacent-frame optical flow only",
        mirror_pilot_used=False, trainable_parameters=params, fps=fps, epochs=int(ref["train_epochs"]),
        rgb_stem_sha256=weights_hash, source_bundle_sha256=rgb_hash,
        background_intervention="Replace only the RGB pixels off the selected person mask; no motion channel.",
        motion_intervention="Unmasked RGB is identical to baseline; a single Farneback magnitude plane occupies the scalar input slot.",
        evaluation="Same 49 development windows, 11 leave-one-time-block-out folds, six frames and five seeds."))
    archived = project/"access_dance_final/report/rgb_hpm_development/visual"
    if (out/"split_manifest.csv").read_bytes()!=(archived/"split_manifest.csv").read_bytes():
        raise ValueError("The holdout manifest does not match the original experiment.")
    compare(out,archived,SEEDS)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--encoded",type=Path,required=True)
    p.add_argument("--masked-dir",type=Path,required=True)
    p.add_argument("--motion-dir",type=Path,required=True)
    p.add_argument("--resnet",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.project,a.rgb,a.encoded,a.masked_dir,a.motion_dir,a.resnet,a.out)
