"""Nested sample sizes at identical optimizer step counts, plus matched feature controls."""
import argparse
from collections import defaultdict

import torch.nn as nn
from torchvision.models import resnet18
import json
from pathlib import Path
import numpy as np
import torch
from common import (ROOT, PROJECT, in_source, load_split, objective, save_csv, score_rows, 
                    summarize, FieldPose, JOINTS, setup, real, read_csv)


class FrozenStem(nn.Module):
    def __init__(self,pretrained):
        super().__init__()
        net=resnet18(weights=None)
        if pretrained:
            net.load_state_dict(torch.load(ROOT/"models/resnet18-f37072fd.pth",weights_only=True))
        self.body=nn.Sequential(net.conv1,net.bn1,net.relu,net.maxpool,net.layer1)
        self.body.requires_grad_(False)
        self.project=nn.Conv2d(64,24,1)
        self.register_buffer("mean",torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer("std",torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,x):
        self.body.eval()
        return self.project(self.body((x-self.mean)/self.std))


def nested_order(rows):
    # Deterministically interleave shuffled examples across all actions.
    pools=defaultdict(list)
    for i,r in enumerate(rows): pools[r["action"]].append(i)
    rng=np.random.default_rng(209)
    for v in pools.values(): rng.shuffle(v)
    order=[]
    while any(pools.values()):
        for k in sorted(pools):
            if pools[k]: order.append(pools[k].pop())
    return order


def external_errors(rows,pred):
    refs={(int(r["frame"]),r["joint"]):r for r in read_csv(ROOT/"external_reference.csv")}
    return [dict(frame=r["frame"],joint=j,error_px=float(np.linalg.norm(p-[float(ref["x"]),float(ref["y"])])))
            for r,pts in zip(rows,pred) if r["recording"]=="pexels_8527465"
            for j,p in zip(JOINTS,pts) if (ref:=refs.get((r["frame"],j))) is not None]


def agreement_weights(rows):
    source=PROJECT/"research_foundation/motion_labels_v3/reextracted_pose.npz"
    with np.load(source) as d:
        idx={int(f):i for i,f in enumerate(d["frames"])}
        plane=d["plane"]
    factors=[]; audit=[]
    for r in rows:
        mp=plane[idx[r["frame"]],[11,12,13,14,15,16,23,24],:2]*[1,-1]
        rtm=np.array([[j["x"],j["y"]] for j in r["joints"]])
        dist=np.linalg.norm(rtm-mp,axis=1)
        norm=dist/max(10,np.linalg.norm(rtm[0]-rtm[1]))
        factors.append(np.nan_to_num(1/(1+norm**2),nan=.5))
        for j,e,g in zip(JOINTS,dist,norm):
            audit.append(dict(frame=r["frame"],joint=j,mp_rtm_px=e,by_shoulder=g))
    return torch.tensor(np.stack(factors)).float(),audit


def run(data_dir,out):
    setup()
    rows,tensors=real()
    doc=json.loads((data_dir/"manifest.json").read_text())
    extra=doc["extra"]
    if set(r["group"] for r in extra)-set(r["group"] for r in rows["train"]):
        raise ValueError("Held-out group in expansion")
    ext=[r for r in doc["external"] if r["split"]=="test"]
    external=load_split(ext,data_dir)[0]
    add=load_split(extra,data_dir)
    full=[torch.cat((t,u)) for t,u in zip(tensors["train"],add)]
    n=len(rows["train"])
    order=nested_order(rows["train"])+[n+i for i in nested_order(extra)]
    agree,audit=agreement_weights(rows["train"])
    out.mkdir(parents=True,exist_ok=False)
    save_csv(out/"teacher_disagreement.csv",audit)
    save_csv(out/"nested_order.csv",[dict(rank=i+1,frame=(rows["train"]+extra)[k]["frame"],
            action=(rows["train"]+extra)[k]["action"],group=(rows["train"]+extra)[k]["group"]) for i,k in enumerate(order)])
    history,results,predictions=[],[],[]
    configs=[("square",k) for k in (32,80,n,len(order))]
    configs.extend((v,n) for v in ("agreement","shuffled_agreement","frozen_random","frozen_imagenet"))
    for variant,size in configs:
        ids=order[:size]
        for seed in (416,417,418):
            torch.manual_seed(seed)
            model=FieldPose("square")
            if variant.startswith("frozen_"):
                model.encoder=FrozenStem(variant=="frozen_imagenet")
            opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.002,weight_decay=.001)
            rng=torch.Generator().manual_seed(seed)
            im,xy,weight=[t[ids] for t in full]
            if "agreement" in variant:
                g=agree.clone()
                if variant=="shuffled_agreement":
                    g=g[torch.randperm(n,generator=torch.Generator().manual_seed(seed+70))]
                weight=weight*g[ids]
            best=float("inf")
            path=out/f"{variant}_{size}_{seed}.pt"
            draws=torch.cat([torch.randperm(size,generator=rng) for _ in range(2240//size+1)])[:2240]
            for step,ix in enumerate(draws.reshape(140,16),1):
                model.train()
                loss=objective(model(im[ix]),xy[ix],weight[ix])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%10==0:
                    model.eval()
                    with torch.no_grad():
                        vx,vy,vw=tensors["validation"]
                        vres=model(vx)
                        val=float(((vres[0]-vy).norm(dim=-1)*vw).sum()/vw.sum())
                        history.append(dict(model=variant,n=size,seed=seed,step=step,batch_loss=loss.item(),
                                            val_objective=float(objective(vres,vy,vw)),val_distance=val))
                    if val<best:
                        best=val
                        torch.save(dict(state=model.state_dict(),step=step,variant=variant,seed=seed),path)
            saved=torch.load(path,weights_only=True)
            model.load_state_dict(saved["state"]); model.eval()
            with torch.no_grad():
                pilot_pred=in_source(rows["pilot"],model(tensors["pilot"][0])[0].numpy())
                pilot=score_rows(rows["pilot"],pilot_pred,variant,seed)
                ee=external_errors(ext,in_source(ext,model(external)[0].numpy()))
            for split,records in (("development_manual",pilot),("other_recording_provisional",ee)):
                for r in records:
                    predictions.append(dict(model=variant,n=size,seed=seed,split=split,frame=r["frame"],
                                            joint=r["joint"],error_px=r["error_px"]))
            results.append(dict(model=variant,n=size,seed=seed,step=saved["step"],val_distance=best,
                            pilot_px=summarize(pilot)["mean_px"],pilot_hits=summarize(pilot)["hits"],
                            external_px=np.mean([r["error_px"] for r in ee])))
    save_csv(out/"results.csv",results);save_csv(out/"curves.csv",history);save_csv(out/"points.csv",predictions)
    base=[]
    for key in ("joints","mediapipe_pseudo"):
        coords=np.array([[[j["x"],j["y"]] if key=="joints" else j[:2] for j in r[key]] for r in ext],float)
        for r in external_errors(ext,coords): base.append(dict(teacher=key,**r))
    save_csv(out/"external_teachers.csv",base)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.data,a.out)
