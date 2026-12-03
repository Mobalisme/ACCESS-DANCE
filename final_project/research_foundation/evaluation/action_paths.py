"""Compare existing HPM-Net path hypotheses on aligned, whole-recording folds."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import torch

V5=Path(__file__).resolve().parents[1]/"hpm_field_v5"
sys.path.insert(0,str(V5))
from action_model import FOCUS, ActionField, merge_candidates, scores, structural, tensor, windows
from data import CLIPS, RATES, clip_crops, load_sources, read_json, write_json


PATHS={"P":"joint_xy_and_temporal_difference","R":"rgb_and_image_edge","G":"joint_angles_and_segment_relations"}
COMBINATIONS=("P","R","G","PR","PG","RG","PRG")


def features(variant, crops):
    ids,time,xy,_=variant
    structural_input=structural(xy,time)
    pose=np.c_[structural_input[:,:32],structural_input[:,-8:]]
    shoulders=xy[:,:2]
    axis=shoulders[:,0]-shoulders[:,1]
    length=np.linalg.norm(axis,axis=-1)
    span=np.where(length>=4,length,np.nan)
    axis=axis/span[:,None]
    normal=np.stack((-axis[:,1],axis[:,0]),-1)
    upper=(xy[:,2:4]-xy[:,:2])/span[:,None,None]
    lower=(xy[:,4:6]-xy[:,2:4])/span[:,None,None]
    arm=(xy[:,4:6]-xy[:,:2])/span[:,None,None]
    relations=[structural_input[:,32:34]]
    for part in (upper,lower,arm):
        relations.extend(((part*axis[:,None]).sum(-1),(part*normal[:,None]).sum(-1),
                          np.linalg.norm(part,axis=-1)))
    relations.append((np.linalg.norm(xy[:,4]-xy[:,5],axis=-1)/span)[:,None])
    geometry=np.nan_to_num(np.hstack(relations)).astype(np.float32)
    colors=[]
    for frame in ids:
        image=crops[int(frame)]
        rgb=cv2.resize(image,(8,8),interpolation=cv2.INTER_AREA).astype(np.float32).ravel()/255.
        gray=cv2.cvtColor(image,cv2.COLOR_RGB2GRAY)
        edge=np.abs(cv2.Laplacian(gray,cv2.CV_32F))
        edge=cv2.resize(edge,(8,8),interpolation=cv2.INTER_AREA).ravel()/255.
        colors.append(np.r_[rgb,edge])
    return {"P":pose,"R":np.stack(colors),"G":geometry}


def load_windows(followup):
    sources=load_sources(followup)
    weak=read_json(followup/"sampling/action_review_15hz.json")
    all_rows=[]
    for clip,variants in sources.items():
        crops=clip_crops(clip,variants)
        streams={r:features(v,crops) for r,v in variants.items()}
        rows=windows(clip,variants,streams,merge_candidates(weak[clip]["segments"]))
        for row in rows:
            for rate in RATES:
                p=row["streams"][rate]["P"].copy()
                p[0,16:32]=0
                row["streams"][rate]["P"]=p
        all_rows.extend(rows)
    return all_rows


def evaluate_paths(rows,out,seeds,epochs):
    device=torch.device("cuda:0")
    for group in sorted(set(CLIPS.values())):
        fit=[row for row in rows if row["group"]!=group]
        test=[row for row in rows if row["group"]==group]
        if not fit or not test:
            raise ValueError(f"Missing grouped windows for {group}")
        for paths in COMBINATIONS:
            rate=15
            x,length,y,normalization=tensor(fit,rate,paths,None,device)
            held,held_length,target,_=tensor(test,rate,paths,normalization,device)
            active=(y.sum(0)>0)&(y.sum(0)<len(y))
            if not active.any():
                raise ValueError(f"No supported labels in {group} training fold")
            for seed in seeds:
                torch.manual_seed(seed)
                rng=np.random.default_rng(seed)
                model=ActionField(x.shape[-1],len(FOCUS)).to(device)
                optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
                model.train()
                for _ in range(epochs):
                    for part in np.array_split(rng.permutation(len(x)),max(1,(len(x)+31)//32)):
                        batch=torch.as_tensor(part,device=device)
                        loss=torch.nn.functional.binary_cross_entropy_with_logits(
                            model(x[batch],length[batch])[:,active],y[batch][:,active])
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                model.eval()
                with torch.no_grad():
                    probabilities=model(held,held_length).sigmoid()
                    probabilities[:,~active]=0
                    results=scores(target.cpu().numpy(),probabilities.cpu().numpy(),active.cpu().numpy())
                tag=f"{group}_{paths}_{seed}"
                torch.save(dict(state=model.state_dict(),labels=FOCUS,paths=paths,
                                mean=torch.from_numpy(normalization[0]),scale=torch.from_numpy(normalization[1])),
                           out/(tag+".pt"))
                write_json(out/(tag+".json"),dict(
                    paths=[PATHS[k] for k in paths],held_family=group,seed=seed,epochs=epochs,
                    pseudo_reference="15Hz rules",train_windows=len(fit),test_windows=len(test),
                    single_label_accuracy=None,**results,
                ))
                print(tag,results["macro_f1"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("followup",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--epochs",type=int,default=12)
    parser.add_argument("--seed",type=int,nargs="+",default=[416,417])
    args=parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    if not 1<=args.epochs<=40 or not 1<=len(set(args.seed))==len(args.seed)<=4:
        parser.error("Use 1..40 epochs and 1..4 distinct seeds")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=False)
    evaluate_paths(load_windows(args.followup),args.out,args.seed,args.epochs)
