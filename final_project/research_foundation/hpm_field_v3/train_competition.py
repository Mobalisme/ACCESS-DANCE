"""Bounded search with actor 4 as development and freshly rendered actors 7/8 after locking."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from paths import V2, setup, save_csv, write_json
from field import JOINTS
from body_data import render,ACTIONS
from train_body import data
from competition import Competition


def heldout(actors=(7,8)):
    obs=[]
    for actor in actors:
        for j,act in enumerate(ACTIONS):
            for step in range(6):
                rgb,_,_,xy,w,_=render(actor,act,step*.61+actor*.22)
                obs.append((actor,j,rgb,xy,w))
    actors,actions,rgb,xy,w=map(np.stack,zip(*obs))
    return dict(actor=actors,act=actions,rgb=torch.tensor(rgb).permute(0,3,1,2).float()/255,
                xy=torch.tensor(xy).float()/63.5-1,w=torch.tensor(w).float())


def encode(m,rgb):
    batches=[m.encode(x) for x in rgb.split(24)]
    return tuple(torch.cat(v) for v in zip(*batches))


def fetch(cache,idx):
    return tuple(x[idx] for x in cache)


def design_list():
    return [("uniform",0,True,0.),("uniform",0,True,.3),("random",8,True,.3),
            ("parts",8,True,.3),("parts",8,False,.3),("parts",16,True,.3),
            ("evidence",8,True,.3),("evidence",16,True,.3)]


def loss_terms(r,gt,w):
    d=(r["pos"][:,None]-gt[:,:,None]).square().sum(-1)
    q=(-d/.02+r["area"][:,None].log()).softmax(-1)
    logp=r["prob"].clamp_min(1e-30).log()
    near=logp.gather(-1,d.argmin(-1,keepdim=True))
    bad=logp.masked_fill(d<=d.amin(-1,keepdim=True)+.25**2,-torch.inf).topk(4).values
    def avg(x):return (x*w).sum()/w.sum().clamp_min(1)
    return (avg(-(q*logp).sum(-1)),avg(F.smooth_l1_loss(r["xy"],gt,reduction="none",beta=.1).sum(-1)),
            avg(F.softplus(.5+bad-near).mean(-1)),F.binary_cross_entropy(r["unknown"],1-w))


def fit(seed,back_seed,design,i,d,cache,tr,va,out,hist):
    torch.manual_seed(seed)
    model=Competition(back_seed)
    mode,pairs,area,rank=design
    params=list(model.score.parameters())+list(model.unknown.parameters())
    opt=torch.optim.AdamW(params,lr=.003,weight_decay=.001)
    rng=torch.Generator().manual_seed(seed)
    best=float("inf");path=out/f"head_{seed}_{i}.pt";started=time.perf_counter()
    for epoch in range(6):
        totals=np.zeros(4);grad=0.
        if epoch:
            for ix in torch.randperm(len(tr),generator=rng).split(32):
                idx=tr[ix]
                r=model(fetch(cache,idx),mode,pairs,area)
                terms=loss_terms(r,d["xy"][idx],d["w"][idx])
                loss=terms[0]+4*terms[1]+rank*terms[2]+.2*terms[3]
                opt.zero_grad(set_to_none=True);loss.backward()
                grad+=float(model.score[-1].weight.grad.norm())
                opt.step()
                totals+=np.array([float(z.detach()) for z in terms])*len(ix)/len(tr)
        with torch.no_grad():
            r=model(fetch(cache,va),mode,pairs,area)
            val=float(((r["xy"]-d["xy"][va]).norm(dim=-1)*63.5)[d["w"][va].bool()].mean())
            hist.append(dict(seed=seed,trial=i,epoch=epoch,ce=totals[0],coord=totals[1],rank=totals[2],
                visibility_bce=totals[3],gradient_sum=grad,dev_crop_px=val))
            if val<best:
                best=val;best_epoch=epoch
                torch.save(dict(score=model.score.state_dict(),unknown=model.unknown.state_dict()),path)
    return dict(seed=seed,backbone_seed=back_seed,trial=i,mode=mode,pairs=pairs,area=area,rank=rank,
                dev_crop_px=best,epoch=best_epoch,fit_s=time.perf_counter()-started,trainable=sum(x.numel() for x in params))


def test(records,chosen,d,out):
    rows=[];detail=[]
    for seed in (416,417,418):
        back_seed=417 if seed==417 else 416
        model=Competition(back_seed);cache=encode(model,d["rgb"])
        for trial in sorted({-1,0,chosen}):
            if trial==-1:model=Competition(back_seed)
            else:
                state=torch.load(out/f"head_{seed}_{trial}.pt",weights_only=True)
                model.score.load_state_dict(state["score"]);model.unknown.load_state_dict(state["unknown"])
            mode,pairs,area,_=design_list()[max(0,trial)]
            start=time.perf_counter()
            r=model(cache,mode,pairs,area)
            ms=(time.perf_counter()-start)*1000/len(d["rgb"])
            assert torch.all(r["count"].sum(-1)==256)
            torch.testing.assert_close(r["area"].sum(-1),torch.full((len(d["rgb"]),),64.))
            torch.testing.assert_close(r["joint_mass"].sum(-1)+r["unknown"],torch.ones_like(r["unknown"]))
            if trial==-1:
                torch.testing.assert_close(r["xy"],model.base(d["rgb"])[0][0],atol=2e-6,rtol=0)
            w=d["w"].bool();err=(r["xy"]-d["xy"]).norm(dim=-1)*63.5
            dist=(r["pos"][:,None]-d["xy"][:,:,None]).norm(dim=-1)*63.5
            best5=dist.gather(-1,r["prob"].topk(5).indices).amin(-1)
            visible_score=1-r["unknown"]
            # Select 80% of all observations before testing visibility or position error.
            keep=torch.zeros_like(w.flatten())
            keep[visible_score.flatten().topk(round(.8*w.numel())).indices]=True
            selected=keep.view_as(w)&w
            rows.append(dict(seed=seed,trial=trial,visible=int(w.sum()),error=float(err[w].mean()),
                    oracle=float(dist.amin(-1)[w].mean()),top5=float(best5[w].mean()),decode_ms_frame=ms,
                    unknown_brier=float(((r["unknown"]-(~w).float())**2).mean()) if trial!=-1 else "",
                    accepted_visible_error=float(err[selected].mean()) if trial!=-1 else "",
                    accepted_visibility=float(selected.sum()/keep.sum()) if trial!=-1 else ""))
            for i,j in torch.nonzero(w).tolist():
                other=j^1
                detail.append(dict(seed=seed,trial=trial,actor=d["actor"][i],action=ACTIONS[d["act"][i]],
                    joint=JOINTS[j],index=i,error=float(err[i,j]),oracle=float(dist[i,j].min()),
                    top5=float(best5[i,j]),swap_eligible=int(w[i,other]),
                    closer_to_other=int(w[i,other] and (r["xy"][i,j]-d["xy"][i,other]).norm()*63.5<err[i,j])))
            if seed==416 and trial==chosen:
                torch.save(dict(rgb=d["rgb"][:6],truth=d["xy"][:6],**{k:v[:6].clone() for k,v in r.items()}),
                           out/"particle_trace.pt")
    save_csv(out/"heldout.csv",rows);save_csv(out/"heldout_points.csv",detail)


def run(out):
    setup();out.mkdir(parents=True,exist_ok=False)
    d=data(V2/"runs/body_data.npz")
    # Avoid even encoding old test actors during optimization.
    tr=torch.tensor(np.flatnonzero(d["actor"]<4));va=torch.tensor(np.flatnonzero(d["actor"]==4))
    assert torch.equal(torch.cat((tr,va)),torch.arange(len(tr)+len(va)))
    records=[];hist=[]
    for seed in (416,417,418):
        back=417 if seed==417 else 416
        cache=encode(Competition(back),d["rgb"][:len(tr)+len(va)])
        trials=range(len(design_list())) if seed==416 else sorted({0,chosen})
        for i in trials:records.append(fit(seed,back,design_list()[i],i,d,cache,tr,va,out,hist))
        if seed==416:chosen=min(records,key=lambda r:r["dev_crop_px"])["trial"]
    save_csv(out/"history.csv",hist);save_csv(out/"trials.csv",records)
    write_json(out/"locked.json",dict(trial=chosen,train_actors=[0,1,2,3],dev_actor=4,test_actors=[7,8],
                   test_steps=6,test_phase="0.61*step+0.22*actor",backbone_seeds=[416,417,416]))
    with torch.no_grad():test(records,chosen,heldout(),out)
    print("locked structure",chosen,"; completed fresh 108-frame test")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);run(p.parse_args().out)
