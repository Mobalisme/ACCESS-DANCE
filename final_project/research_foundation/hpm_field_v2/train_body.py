"""Controlled part/bond/assembly ablations with actor-held-out evaluation."""
import argparse
import math
import torch.nn.functional as F
import json
from pathlib import Path
import numpy as np
import torch
from common import (save_csv, FieldPose, setup, write_json)
from assembly import BodyParticles, MODES


def data(path):
    with np.load(path) as z:
        rgb=torch.from_numpy(z["rgb"]).permute(0,3,1,2).float()/255
        labels=torch.from_numpy(z["part"].astype("int64"))
        # Pixel fractions give small hand surfaces supervision even in mixed cells.
        part=torch.stack([F.avg_pool2d((labels==i).float()[:,None],8).flatten(1) for i in range(8)],-1)
        surface=torch.from_numpy(z["surface_z"])
        visible=(labels>0)&surface.isfinite()
        zsum=F.avg_pool2d(surface.nan_to_num().mul(visible)[:,None],8).flatten(1)
        support=F.avg_pool2d(visible.float()[:,None],8).flatten(1)
        return dict(rgb=rgb,part=part,z=zsum/support.clamp_min(1e-6),zw=support,
                    xy=torch.tensor(z["xy"]).float()/63.5-1,w=torch.tensor(z["visible"]).float(),
                    actor=z["actor"],actions=z["action_names"].tolist(),act=z["action"],step=z["step"])


def read_model(mode):
    return FieldPose("square") if mode=="square" else BodyParticles(mode)


def observe(model,d,idx):
    if isinstance(model,FieldPose):
        xy,p,a=model(d["rgb"][idx]);return dict(xy=xy,mass=p,position=a[:,0])
    prev=np.where(d["step"][idx]>0,idx-1,idx)
    return model(d["rgb"][idx],d["rgb"][prev])


def cost(model,r,d,idx,cw):
    gt,w=d["xy"][idx],d["w"][idx]
    sites=r["position"][:,None]
    target=(-(sites.detach()-gt[:,:,None]).square().sum(-1)/.02).softmax(-1)
    per=-(target*r["mass"].clamp_min(1e-9).log()).sum(-1)
    per+=4*F.smooth_l1_loss(r["xy"],gt,reduction="none",beta=.1).sum(-1)
    loss=(per*w).sum()/w.sum().clamp_min(1)
    if "part" in r:
        t=d["part"][idx]*cw
        loss+=2*(-t*r["part"].clamp_min(1e-9).log()).sum()/t.sum()
        # Supervise the distribution over camera-ray depths with synthetic surfaces only.
        zw=d["zw"][idx]
        zt=(-((d["z"][idx,:,None]-model.z_bins)/.12).square()*.5).softmax(-1)
        loss+=.35*((-zt*r["depth"].clamp_min(1e-9).log()).sum(-1)*zw).sum()/zw.sum().clamp_min(1)
    return loss


def evaluate(model,d,ix):
    results=[]
    with torch.inference_mode():
        for sub in np.array_split(ix,max(1,math.ceil(len(ix)/16))):
            results.append(observe(model,d,sub))
    return {k:torch.cat([r[k] for r in results]) for k in results[0]}


def score(model,mode,seed,d,idx,r,zmean):
    xy=r["xy"]
    gt=d["xy"][idx]; w=d["w"][idx].bool()
    smooth=xy.clone()
    for i,step in enumerate(d["step"][idx]):
        if step: smooth[i]=.5*smooth[i-1]+.5*xy[i]
    record=[]
    for dec,pred in (("frame",xy),("ema",smooth)):
        for a,name in enumerate(d["actions"]):
            mask=torch.tensor(d["act"][idx]==a)[:,None]&w
            moving=mask & w.roll(1,0) & torch.tensor(d["step"][idx]>0)[:,None]
            err=(pred-gt).norm(dim=-1)*63.5
            v=(pred-pred.roll(1,0))*63.5
            gv=(gt-gt.roll(1,0))*63.5
            arm=mask[:,2:6]&w[:,[3,2,5,4]]
            swap=((pred[:,2:6]-gt[:,[3,2,5,4]]).norm(dim=-1)<err[:,2:6]/63.5)&arm
            record.append(dict(model=mode,seed=seed,readout=dec,action=name,points=int(mask.sum()),
                sum_px=float(err[mask].sum()),moving=int(moving.sum()),velocity_error_sum=float((v-gv).norm(dim=-1)[moving].sum()),
                speed_sum=float(v.norm(dim=-1)[moving].sum()),gt_speed_sum=float(gv.norm(dim=-1)[moving].sum()),
                swap=int(swap.sum()),swap_eligible=int(arm.sum())))
    summary=dict(model=mode,seed=seed,points=int(w.sum()),mean_px=float(((xy-gt).norm(dim=-1)*63.5)[w].mean()))
    if "part" in r:
        ref=d["part"][idx].argmax(-1);hat=r["part"].argmax(-1)
        ious=[]
        for k in range(1,8):
            union=(ref==k)|(hat==k)
            ious.append(float(((ref==k)&(hat==k)).sum()/union.sum().clamp_min(1)))
        delta=(r["part"].sum(1)-r["prebond"].sum(1)).abs().max()
        dz=(r["depth"]@model.z_bins-d["z"][idx]).abs()
        zw=d["zw"][idx]
        summary.update(foreground_miou=float(np.mean(ious)),per_part_iou=json.dumps(ious),
            mass_drift=float(delta),site_norm_error=float((1-r["part"].sum(-1)).abs().max()),
            negative_edge_fraction=float((r["relation"]<0).float().mean()),
            mean_shift_crop_px=float((r["position"]-model.pos).norm(dim=-1).mean()*63.5),
            surface_mae_m=float((dz*zw).sum()/zw.sum()),
            constant_surface_mae_m=float(((zmean-d["z"][idx]).abs()*zw).sum()/zw.sum()))
    else:
        summary.update({k:"" for k in ("foreground_miou","per_part_iou","mass_drift","site_norm_error",
                                       "negative_edge_fraction","mean_shift_crop_px","surface_mae_m","constant_surface_mae_m")})
    return summary,record


def run(path,out,epochs,seeds):
    setup();d=data(path)
    train=np.flatnonzero(d["actor"]<4);val=np.flatnonzero(d["actor"]==4);test=np.flatnonzero(d["actor"]>=5)
    out.mkdir(parents=True,exist_ok=False)
    save_csv(out/"split.csv",[dict(index=i,actor=int(d["actor"][i]),action=d["actions"][d["act"][i]],
                            step=int(d["step"][i]),split=split) for split,ids in (("train",train),("val",val),("test",test)) for i in ids])
    freq=d["part"][train].mean((0,1));cw=freq.clamp_min(.001).rsqrt()
    zmean=(d["z"][train]*d["zw"][train]).sum()/d["zw"][train].sum()
    write_json(out/"config.json",dict(epochs=epochs,seeds=seeds,lr=.002,batch=16,actors_train=[0,1,2,3],
                actors_val=[4],actors_test=[5,6],criterion="visible validation joint mean distance",device="cpu"))
    metrics=[];actions=[]
    for seed in seeds:
        for mode in ("square",*MODES):
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            m=read_model(mode)
            opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001)
            history=[];best=float("inf");edge_grad=0.
            for epoch in range(1,epochs+1):
                m.train();losses=[]
                for ix in rng.permutation(train).reshape(-1,16):
                    r=observe(m,d,ix)
                    loss=cost(m,r,d,ix,cw)
                    opt.zero_grad(set_to_none=True);loss.backward()
                    if hasattr(m,"edge") and m.edge[0].weight.grad is not None:
                        edge_grad=max(edge_grad,float(m.edge[0].weight.grad.norm()))
                    opt.step();losses.append(loss.item())
                m.eval();vr=evaluate(m,d,val)
                ve=float(((vr["xy"]-d["xy"][val]).norm(dim=-1)*63.5)[d["w"][val].bool()].mean())
                history.append(dict(epoch=epoch,train_loss=np.mean(losses),val_px=ve))
                if ve<best:
                    best=ve
                    torch.save(dict(mode=mode,seed=seed,epoch=epoch,state=m.state_dict()),out/f"{mode}_{seed}.pt")
            save_csv(out/f"{mode}_{seed}_history.csv",history)
            m.load_state_dict(torch.load(out/f"{mode}_{seed}.pt",weights_only=True)["state"])
            summary,rec=score(m,mode,seed,d,test,evaluate(m,d,test),zmean)
            summary.update(edge_gradient_max=edge_grad,val_px=best)
            metrics.append(summary);actions+=rec
            print(mode,seed,round(best,2),round(summary["mean_px"],2),flush=True)
    save_csv(out/"results.csv",metrics);save_csv(out/"motion.csv",actions)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("out",type=Path);p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--seeds",type=int,nargs="+",default=[416,417])
    a=p.parse_args();run(a.data,a.out,a.epochs,a.seeds)
