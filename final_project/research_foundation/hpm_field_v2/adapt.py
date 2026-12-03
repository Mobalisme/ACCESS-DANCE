"""Real RGB adaptation. Mix in semantic supervision only from rendered surfaces."""
import argparse
import torch.nn.functional as F
import json
from pathlib import Path
import numpy as np
import torch
from common import (in_source, load_split, objective, save_csv, score_rows, summarize, setup, 
                    real)
from train_body import data, cost, observe, read_model
from scale_study import external_errors


def run(data_dir,body_dir,synthetic,out):
    setup();rows,tensors=real()
    doc=json.loads((data_dir/"manifest.json").read_text())
    ext=[r for r in doc["external"] if r["split"]=="test"]
    ex=load_split(ext,data_dir)[0]
    extra=load_split(doc["extra"],data_dir)
    rgb,xy,weight=[torch.cat((x,y)) for x,y in zip(tensors["train"],extra)]
    sd=data(synthetic);train=np.flatnonzero(sd["actor"]<4)
    cw=sd["part"][train].mean((0,1)).clamp_min(.001).rsqrt()
    out.mkdir(parents=True,exist_ok=False);res=[];hist=[]
    for seed in (416,417):
        for mode in ("square","assembly"):
            m=read_model(mode)
            m.load_state_dict(torch.load(body_dir/f"{mode}_{seed}.pt",weights_only=True)["state"])
            opt=torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.001)
            rng=np.random.default_rng(seed)
            best=float("inf")
            for step in range(141):
                if step:
                    ix=rng.choice(len(rgb),16,replace=False);s=rng.choice(train,8,replace=False)
                    r=m(rgb[ix])
                    if mode=="assembly":
                        r=r["xy"],r["mass"],r["position"][:,None]
                    loss=objective(r,xy[ix],weight[ix])+.35*cost(m,observe(m,sd,s),sd,s,cw)
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%10==0:
                    m.eval()
                    with torch.inference_mode():
                        vx,vy,vw=tensors["validation"]
                        def pred(x):
                            r=m(x)
                            return r["xy"] if mode=="assembly" else r[0]
                        val=float(((pred(vx)-vy).norm(dim=-1)*vw).sum()/vw.sum())
                        hist.append(dict(seed=seed,model=mode,step=step,val_distance=val))
                        if val<best:
                            best=val
                            torch.save(dict(seed=seed,mode=mode,step=step,state=m.state_dict()),out/f"{mode}_{seed}.pt")
                        if step==0:
                            ee=external_errors(ext,in_source(ext,pred(ex).numpy()))
                            pilot=score_rows(rows["pilot"],in_source(rows["pilot"],pred(tensors["pilot"][0]).numpy()),mode,seed)
                            res.append(dict(model=mode,seed=seed,stage="synthetic_only",step=0,
                                pilot_px=summarize(pilot)["mean_px"],external_px=np.mean([r["error_px"] for r in ee])))
                    m.train()
            ck=torch.load(out/f"{mode}_{seed}.pt",weights_only=True)
            m.load_state_dict(ck["state"]);m.eval()
            with torch.no_grad():
                ee=external_errors(ext,in_source(ext,pred(ex).numpy()))
                pilot=score_rows(rows["pilot"],in_source(rows["pilot"],pred(tensors["pilot"][0]).numpy()),mode,seed)
                res.append(dict(model=mode,seed=seed,stage="adapted",step=ck["step"],pilot_px=summarize(pilot)["mean_px"],
                                external_px=np.mean([r["error_px"] for r in ee])))
    save_csv(out/"results.csv",res);save_csv(out/"validation.csv",hist)

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("data","body","synthetic","out"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.data,a.body,a.synthetic,a.out)
