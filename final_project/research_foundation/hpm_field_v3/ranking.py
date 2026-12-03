"""Residual per-candidate RGB ranker over the frozen Particle field."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from paths import V2, setup, write_json, save_csv
from common import checkpoint
from field import JOINTS
from experiment import load_split, in_source
from scale_study import external_errors
from search import FieldCache, Design, split_data, metrics, average


class CandidateRanker(nn.Module):
    def __init__(self):
        super().__init__()
        self.head=nn.Sequential(nn.Linear(39,24),nn.SiLU(),nn.Linear(24,1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, features, prior):
        return (prior+self.head(features).squeeze(-1)).log_softmax(-1)


@torch.no_grad()
def extract(backbone,rgb):
    features,logps,positions=[],[],[]
    for batch in rgb.split(16):
        cache=FieldCache(backbone,batch)
        a,p=cache.candidates(Design())
        logp=p.log()
        support=F.grid_sample(cache.features,a,align_corners=True,padding_mode="border").permute(0,2,3,1)
        neighbors=logp[...,backbone.neighbors].masked_fill(~backbone.mask, -torch.inf)
        delta=a-(a*p[...,None]).sum(-2,keepdim=True)
        labels=torch.eye(8).expand(len(a),256,8,8).transpose(1,2)
        feats=torch.cat((support,a,delta,logp[...,None],(neighbors.amax(-1)-logp)[...,None],
                         p[...,None],labels),-1)
        features.append(feats);logps.append(logp);positions.append(a)
    return tuple(map(torch.cat,(features,logps,positions)))


def loss_terms(logp,a,gt):
    dist=(a-gt[:,:,None]).square().sum(-1)
    teacher=(-dist/.02).softmax(-1)
    ce=-(teacher*logp).sum(-1)
    xy=(a*logp.exp()[...,None]).sum(-2)
    coord=F.smooth_l1_loss(xy,gt,reduction="none",beta=.1).sum(-1)
    good=logp.gather(-1,dist.argmin(-1,keepdim=True))
    # Hard negatives outside a two-cell radius, still plausible under current scores.
    bad=logp.masked_fill(dist<=dist.amin(-1,keepdim=True)+.25**2,-torch.inf).topk(4).values
    pair=F.softplus(bad-good+.5).mean(-1)
    return ce,coord,pair


def run(out):
    setup()
    out.mkdir(parents=True,exist_ok=False)
    rows,(rgb,gt,w)=split_data("train")
    dev,(vx,vy,vw)=split_data("validation")
    records,history,points,locks=[],[],[],{}
    models={}
    for seed in (416,417,418):
        backbone,_=checkpoint("particle",seed)
        feats,prior,a=extract(backbone,rgb);vf,vp,va=extract(backbone,vx)
        for coeff in (0.,.25,1.):
            torch.manual_seed(seed)
            model=CandidateRanker()
            rng=torch.Generator().manual_seed(seed)
            optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
            target=out/f"rank_{seed}_{coeff}.pt"
            best=float("inf")
            started=time.perf_counter()
            for epoch in range(9):
                totals=torch.zeros(4);grad=0.
                if epoch:
                    for idx in torch.randperm(len(feats),generator=rng).split(16):
                        logp=model(feats[idx],prior[idx])
                        terms=loss_terms(logp,a[idx],gt[idx])
                        ls=[(t*w[idx]).sum()/w[idx].sum() for t in terms]
                        loss=ls[0]+4*ls[1]+coeff*ls[2]
                        optimizer.zero_grad(set_to_none=True)
                        loss.backward()
                        grad+=float(model.head[-1].weight.grad.norm())
                        optimizer.step()
                        totals+=torch.tensor([float(t.detach()) for t in (*ls,loss)])*len(idx)/len(feats)
                with torch.no_grad():
                    p=model(vf,vp).exp();xy=(va*p[...,None]).sum(-2)
                    measures=metrics(va,p,xy,vy,vw,dev)
                    val=average(measures["error"],vw)
                history.append(dict(seed=seed,pair_weight=coeff,epoch=epoch,ce=float(totals[0]),
                               coordinate=float(totals[1]),pair=float(totals[2]),objective=float(totals[3]),
                               head_gradient_sum=grad,val_px=val))
                if val<best:
                    best=val;locks[str((seed,coeff))]=epoch
                    torch.save(model.state_dict(),target)
            records.append(dict(seed=seed,pair_weight=coeff,dev_px=best,epoch=locks[str((seed,coeff))],
                                seconds=time.perf_counter()-started,trainable=sum(p.numel() for p in model.parameters())))
            models[seed,coeff]=target
    chosen=min((r for r in records if r["seed"]==416),key=lambda r:r["dev_px"])["pair_weight"]
    write_json(out/"locked.json",dict(chosen_pair_weight=chosen,best_epochs=locks,train_frames=len(rows),
               dev_frames=len(dev),criterion="seed416 dev source-pixel RTMPose confidence-weighted error"))
    save_csv(out/"history.csv",history);save_csv(out/"fit.csv",records)
    summary=[]
    for split in ("validation","pilot","external_provisional"):
        if split=="external_provisional":
            folder=V2/"runs/data_expanded"
            rows=[r for r in json.loads((folder/"manifest.json").read_text())["external"] if r["split"]=="test"]
            rgb,gt,w=load_split(rows,folder)
        else:
            rows,(rgb,gt,w)=split_data(split)
        for seed in (416,417,418):
            backbone,_=checkpoint("particle",seed)
            f,base,a=extract(backbone,rgb)
            for coeff in ("baseline",0.,.25,1.):
                start=time.perf_counter()
                if coeff=="baseline":
                    p=base.exp()
                else:
                    m=CandidateRanker();m.load_state_dict(torch.load(models[seed,coeff],weights_only=True))
                    start=time.perf_counter()
                    with torch.no_grad():p=m(f,base).exp()
                xy=(p[...,None]*a).sum(-2)
                ms=(time.perf_counter()-start)*1000/len(rows)
                meta=dict(split=split,seed=seed,pair_weight=coeff,locked=int(coeff==chosen))
                if split=="external_provisional":
                    vals=external_errors(rows,in_source(rows,xy.numpy()))
                    summary.append(dict(**meta,error=sum(v["error_px"] for v in vals)/len(vals),points=len(vals),
                                        oracle="",top5="",nearest_rank="",rank_ms_frame=ms))
                    continue
                msr=metrics(a,p,xy,gt,w,rows)
                summary.append(dict(**meta,error=average(msr["error"],w),points=int((w>0).sum()),
                    **{k:average(msr[k],w) for k in ("oracle","top5","nearest_rank")},rank_ms_frame=ms))
                for i,j in torch.nonzero(w>0).tolist():
                    points.append(dict(**meta,joint=JOINTS[j],frame=rows[i]["frame"],weight=float(w[i,j]),
                                       **{k:float(t[i,j]) for k,t in msr.items()}))
    save_csv(out/"scores.csv",summary);save_csv(out/"points.csv",points)
    print("rank objective locked",chosen,"; 9 trained checkpoints")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
