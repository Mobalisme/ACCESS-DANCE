"""Compare the dismantled D variants without changing previous experiments."""
import argparse

import numpy as np
import torch

from frozen_data import DEFAULT_PROJECT, SEEDS, frozen, legacy_imports, save_predictions, splits
from pathlib import Path


FEATURES = {
    "xyz_v": (),
    "xyz_angle": ("angle",),
    "xyz_extension": ("extension",),
    "xyz_directions": ("directions",),
    "d_without_extension": ("angle","directions"),
    "d_full": ("angle","extension","directions"),
}


def run(project,out):
    legacy_imports(project,v2=True)
    from experiment import JOINTS, MIRROR, source_data, sample, reflect, suppression
    from benchmark import fit as fit_relationship
    from joint_geometry import analyze
    import run_joint_ablation as original
    rows, groups, clocks, fps, ref = frozen(project)
    _, _, _, _, frames, xyz, visibility = source_data(project)
    x, p30, times = sample(frames, xyz, visibility, rows)
    np.testing.assert_array_equal(times, clocks)
    y = torch.tensor([int(r["study_id"]) for r in rows])
    base = x[:,:, JOINTS].flatten(-2).numpy()
    mirror = reflect(x)[:,:,JOINTS].flatten(-2).numpy()
    a = original.geometry(rows, frames, xyz, visibility, clocks, fps, None, analyze)
    b = original.geometry(rows, frames, xyz, visibility, clocks, fps, MIRROR, analyze)
    pairs = {k: (v,b[k]) for k,v in a.items()}
    variants = tuple(FEATURES) + ("relationship_mlp",)
    runs = {}
    torch.set_num_threads(1)
    for seed in SEEDS:
        print(f"Pose seed {seed}", flush=True)
        for model in variants:
            runs[seed,model] = np.full(len(y), -1, dtype=int)
        for _, train, valid in splits(groups):
            for model, enabled in FEATURES.items():
                masked = {key: values if key in enabled else tuple(np.zeros_like(v) for v in values)
                          for key,values in pairs.items()}
                t, flipped = original.feature_tensors(base, mirror, masked, train, "D")
                runs[seed,model][valid] = original.fit(t, flipped, y, train, valid, int(ref["train_epochs"]),seed,suppression)
            model, blocks, _, _ = fit_relationship("C_relationship_mlp", x, p30, y, train, int(ref["train_epochs"]),
                                                   True, seed, None)
            with torch.no_grad():
                logits = model(x[valid],p30[valid])[0].masked_fill(blocks,-1e4)
                runs[seed,"relationship_mlp"][valid]=logits.argmax(-1).numpy()
    save_predictions(out,runs,rows,groups,ref,dict(experiment="pose follow-up",feature_blocks=FEATURES,
          aliases={"xyz_angle_directions":"d_without_extension"}, mirror_pilot_used=False,
          epochs=int(ref["train_epochs"]), controls="Identical padded MLP and prior angle/visibility inputs; reference relationship MLP refit."))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    run(args.project,args.out)
