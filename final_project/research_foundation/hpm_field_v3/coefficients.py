"""Reconstruct the training initializers and contrast every learned tensor with its checkpoint."""
import argparse
import hashlib
from pathlib import Path
import torch
from torch.nn import functional as F
from paths import V1,V2,setup,save_csv
from common import checkpoint
from field import FieldPose
from train_body import read_model
from auxiliary import AuxiliaryPose
from scale_study import FrozenStem
from ranking import CandidateRanker,extract,loss_terms
from search import split_data


def original(path,seed):
    group=path.parent.name
    name=path.stem.rsplit("_",1)[0]
    torch.manual_seed(seed)
    if group=="auxiliary":return AuxiliaryPose(name=="aux_gate")
    if group in ("adapt","body"):
        model=read_model(name)
        if group=="adapt":
            model.load_state_dict(torch.load(V2/"runs/body"/path.name,weights_only=True)["state"])
        return model
    model=FieldPose(name if group=="pilot_v1" else "square")
    if name.startswith("frozen_"):model.encoder=FrozenStem(name.startswith("frozen_imagenet"))
    return model


def run(out):
    setup();out.mkdir(parents=True,exist_ok=False)
    rows=[]
    paths=sorted((V2/"runs").glob("*/*.pt"))+sorted((V1/"runs/pilot_v1").glob("*.pt"))
    for p in paths:
        seed=int(p.stem.split("_")[-1]);m=original(p,seed)
        saved=torch.load(p,weights_only=True)
        trained=saved.get("state",saved)
        # Compare parameters, excluding fixed lattice buffers and BN running statistics.
        for key,x in m.named_parameters():
            a=x.detach();b=trained[key]
            rows.append(dict(checkpoint=str(p.relative_to(V1.parent)),parameter=key,seed=seed,shape=str(list(a.shape)),
                trainable=x.requires_grad,init_hash=hashlib.sha256(a.numpy().tobytes()).hexdigest(),
                init_mean=float(a.mean()),init_sd=float(a.std(unbiased=False)),initial_min=float(a.min()),initial_max=float(a.max()),
                final_mean=float(b.mean()),final_sd=float(b.std(unbiased=False)),update_rms=float((a-b).square().mean().sqrt()),
                final_hash=hashlib.sha256(b.numpy().tobytes()).hexdigest()))
    save_csv(out/"all_initial_final.csv",rows)
    gradients=[]
    _,(rgb,gt,w)=split_data("train")
    for seed in (416,417,418):
        base,_=checkpoint("particle",seed)
        f,prior,a=extract(base,rgb[:16]);torch.manual_seed(seed);m=CandidateRanker()
        logp=m(f,prior);ce,huber,pair=loss_terms(logp,a,gt[:16])
        diff=(logp.exp()[...,None]*a).sum(-2)-gt[:16]
        terms=dict(CE=(ce,1.),Huber=(huber,4.),MAE=(diff.abs().sum(-1),4.),
                   MSE=(diff.square().sum(-1),4.),pair=(pair,.25))
        for name,(t,weight) in terms.items():
            mean=(t*w[:16]).sum()/w[:16].sum()
            grad=torch.autograd.grad(mean,m.head[-1].weight,retain_graph=True)[0].norm()
            gradients.append(dict(seed=seed,term=name,raw_value=float(mean.detach()),coefficient=weight,
                                 last_layer_grad_norm=float(grad),weighted_grad_norm=float(grad)*weight))
    save_csv(out/"loss_gradients.csv",gradients)
    print(len(paths),"checkpoints;",len(rows),"initial/final parameter pairs")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);run(p.parse_args().out)
