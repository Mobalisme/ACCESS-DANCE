"""Held-out RGB, RGB+depth and three-stream development comparisons."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from frozen_data import DEFAULT_PROJECT, SEEDS, frozen, legacy_imports, save_predictions, save_json, splits
from visual_models import ActionNet, VISUAL, sampled_video, validate_grid


FUSIONS={
    "skeleton_geometry": ("skeleton","geometry"),
    "skeleton_visual": ("skeleton","rgb_hex7"),
    "geometry_visual": ("geometry","rgb_hex7"),
    "three_stream_scores": ("skeleton","geometry","rgb_hex7"),
    "three_stream_depth_scores": ("skeleton","geometry","sliced_hex7"),
}
TRACE_SEGMENTS=("V3_12","V3_13","V3_30","V3_31","V3_43","V3_44")


def skeleton_geometry(project,rows,clocks,fps,frame_bundle):
    from experiment import JOINTS, MIRROR, motion, relationship, reflect, sample, source_data
    from run_joint_ablation import geometry
    from joint_geometry import analyze
    _,_,_,_,frames,xyz,vis=source_data(project)
    short,_,legacy_frames=sample(frames,xyz,vis,rows)
    np.testing.assert_array_equal(clocks,legacy_frames)
    box=frame_bundle["boxes"]
    xy=frame_bundle["plane"][...,:2] * [1,-1]
    xy=2*(xy - box[:,:,None,:2])/(box[:,:,None,2:]-box[:,:,None,:2])-1
    valid=np.isfinite(xy).all(-1) & (frame_bundle["plane"][...,3]>=.5)
    a=np.concatenate((np.where(valid[...,None],xy,0),valid[...,None]),-1)
    flipped=a[:,:,MIRROR].copy()
    flipped[...,0]*=-1
    skeleton=[]
    direct=[]
    vectors=[]
    for ss, plane, order in ((short,a,None),(reflect(short),flipped,MIRROR)):
        pos,conf=ss[:,:,JOINTS,:3],ss[:,:,JOINTS,3]
        info=torch.cat((pos,motion(pos,conf),conf[...,None],torch.from_numpy(plane[:,:,JOINTS]).float()),-1)
        skeleton.append(info.flatten(-2))
        direct.append(relationship(pos,conf))
        g=geometry(rows,frames,xyz,vis,clocks,fps,order,analyze)
        vectors.append({k:g[k] for k in ("directions","position","angular_velocity")})
    return torch.stack(skeleton),torch.stack(direct),vectors


def fold_geometry(direct, vector, train):
    from run_joint_ablation import scale_block
    extras=[scale_block(v, vector[1][k], train) for k,v in vector[0].items()]
    data=torch.from_numpy(np.concatenate([np.stack(block) for block in extras],axis=-1)).float()
    return torch.cat((direct,data),-1)


def fit(model_name, s, g, visuals, y, train, test, seed, epochs, trace_ids):
    torch.manual_seed(seed)
    generator=torch.Generator().manual_seed(seed)
    use_s, use_g=model_name in {"skeleton","joint_concat"},model_name in {"geometry","joint_concat"}
    cfg=VISUAL["rgb_hex7"] if model_name=="joint_concat" else VISUAL.get(model_name)
    model=ActionNet(s.shape[-1] if use_s else 0,g.shape[-1] if use_g else 0,cfg,cfg[3] if cfg else True)
    opt=torch.optim.AdamW(model.parameters(),lr=.004,weight_decay=.01)
    labels=y[train]
    blocked=torch.ones(12,dtype=torch.bool)
    blocked[labels.unique()]=False
    weight=torch.bincount(labels,minlength=12).clamp_min(1).float().rsqrt()
    tr=torch.as_tensor(train)
    va=torch.as_tensor(test)
    image=visuals[cfg[0]] if cfg else None
    initial=model.visual.conv.weight.detach().clone() if cfg else None
    for epoch in range(epochs):
        flips=(torch.arange(len(tr))+epoch)%2
        for b in torch.randperm(len(tr),generator=generator).split(10):
            f=flips[b]
            idx=tr[b]
            logits,_=model(s[f,idx] if use_s else None,g[f,idx] if use_g else None,
                           image[f,idx] if cfg else None)
            loss=F.cross_entropy(logits.masked_fill(blocked,-1e4),labels[b],weight=weight)
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite loss: {model_name}")
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True)
            opt.step()
    if initial is not None and torch.equal(initial,model.visual.conv.weight.detach()):
        raise ValueError("Visual spatial weights did not learn.")
    model.eval()
    with torch.no_grad():
        logits,trace=model(s[0,va] if use_s else None,g[0,va] if use_g else None,
                           image[0,va] if cfg else None,inspect=bool(trace_ids and cfg))
        scores=F.log_softmax(logits.masked_fill(blocked,-1e4),-1).numpy()
    return scores,trace,sum(p.numel() for p in model.parameters())


def run(project,rgb_file,encoded,out,seeds):
    legacy_imports(project)
    torch.set_num_threads(2)
    geometry_check=validate_grid()
    rows,groups,clocks,fps,ref=frozen(project)
    expected=[r["segment_id"] for r in rows]
    with np.load(rgb_file,allow_pickle=False) as rgb, np.load(encoded,allow_pickle=False) as data:
        for source in (rgb,data):
            np.testing.assert_array_equal(source["segment_ids"],expected)
            np.testing.assert_array_equal(source["clocks"],clocks)
        rgb_maps=torch.from_numpy(data["features"])
        depth=torch.from_numpy(data["depth_crop"])
        s,direct,vector=skeleton_geometry(project,rows,clocks,fps,rgb)
    visuals={k:sampled_video(rgb_maps,depth,k) for k in ("square","hex")}
    y=torch.tensor([int(r["study_id"]) for r in rows])
    models=("skeleton","geometry",*VISUAL,"joint_concat")
    epochs=int(ref["train_epochs"])
    runs,traces,weights={}, {}, {}
    for seed in seeds:
        print(f"Visual seed {seed}: {len(models)} trained variants, {len(set(groups))} folds",flush=True)
        native={m:np.full((len(rows),12),np.nan) for m in models}
        for fold,train,test in splits(groups):
            g=fold_geometry(direct,vector,train)
            cases={j:expected[i] for j,i in enumerate(test) if expected[i] in TRACE_SEGMENTS} if seed==42 else {}
            for name in models:
                display=cases if name in {"rgb_square7","rgb_hex7","sliced_hex7"} else {}
                score,trace,n_params=fit(name,s,g,visuals,y,train,test,seed,epochs,display)
                native[name][test]=score
                weights[name]=n_params
                for j,segment in display.items():
                    for key,t in trace.items():
                        saved=t[j] if key in {"cells","relative_score","slice_membership"} else t
                        traces[f"{name}_{segment}_{key}"]=saved.numpy()
        if not all(np.isfinite(score).all() for score in native.values()):
            raise ValueError("Missing held-out scores.")
        fused={m:np.mean([native[s] for s in stream],axis=0) for m,stream in FUSIONS.items()}
        runs.update({(seed,m):s.argmax(-1) for m,s in {**native,**fused}.items()})
    save_predictions(out,runs,rows,groups,ref,dict(
        experiment="real RGB three-stream prototype", evaluated_seeds=list(seeds), fps=fps, epochs=epochs,
        trainable_parameters=weights, lattice=geometry_check, mirror_pilot_used=False,
        visual_inputs=VISUAL, feature_concat_model="joint_concat (Skeleton+Geometry+RGB Hex7, trained jointly)",
        fixed_fusions=FUSIONS, visual_feature_file=encoded.name, depth_slicing="three continuous triangular channels",
        temporal="GRU over six matched frames; rgb_hex7_mean is a time-mean control with differing temporal parameter count",
        augmentation="Train-only alternating horizontal flip across video, 2D, 3D, and geometry; held-out samples unflipped."))
    np.savez_compressed(out/"activation_traces.npz",**traces)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--encoded",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",nargs="+",type=int,default=list(SEEDS))
    a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds) or a.seeds[0]!=42:
        p.error("Use distinct seeds, starting with 42.")
    run(a.project,a.rgb,a.encoded,a.out,a.seeds)
