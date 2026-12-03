"""An alternative to the compulsory part bottleneck: square pose plus auxiliary parsing."""
import argparse
import torch.nn as nn
import torch.nn.functional as F
import json
from pathlib import Path
import numpy as np
import torch
from common import (objective, save_csv, FieldPose, setup)
from assembly import ATTACH
from train_body import data


class AuxiliaryPose(FieldPose):
    def __init__(self,gated):
        super().__init__("square")
        self.parts=nn.Conv2d(24,8,1)
        membership=torch.zeros(8,8)
        for j,parts in enumerate(ATTACH):membership[j,list(parts)]=1
        self.register_buffer("attachment",membership)
        self.gain=nn.Parameter(torch.zeros(8),requires_grad=gated)

    def forward(self,x):
        f=self.encoder(F.avg_pool2d(x,2))
        score=self.local(f)+F.interpolate(self.context(f).reshape(len(x),8,8,8),size=f.shape[-2:],
                                          mode="bilinear",align_corners=True)
        sem=self.parts(f).softmax(1).flatten(2).transpose(1,2)
        samples=F.grid_sample(score,self.centers.expand(len(x),1,-1,-1),
                              align_corners=True,padding_mode="border").squeeze(2)
        support=(sem@self.attachment.T).transpose(1,2)
        mass=(samples+self.gain.tanh()[None,:,None]*support.clamp_min(1e-7).log()).softmax(-1)
        return (mass@self.centers,mass,self.centers.expand(len(x),8,-1,-1)),sem


def run(path,out):
    setup();d=data(path);out.mkdir(parents=True,exist_ok=False)
    train=np.flatnonzero(d["actor"]<4);val=np.flatnonzero(d["actor"]==4);test=np.flatnonzero(d["actor"]>=5)
    cw=d["part"][train].mean((0,1)).clamp_min(.001).rsqrt()
    rows=[];history=[]
    for seed in (416,417):
        for mode in ("aux_only","aux_gate"):
            torch.manual_seed(seed);rng=np.random.default_rng(seed)
            m=AuxiliaryPose(mode=="aux_gate")
            opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001)
            best=float("inf")
            for epoch in range(1,13):
                m.train();losses=[]
                for ix in rng.permutation(train).reshape(-1,16):
                    coords,sem=m(d["rgb"][ix]);gt=d["part"][ix]*cw
                    loss=objective(coords,d["xy"][ix],d["w"][ix])-2*(gt*sem.clamp_min(1e-8).log()).sum()/gt.sum()
                    opt.zero_grad(set_to_none=True);loss.backward();opt.step();losses.append(float(loss.detach()))
                with torch.no_grad():
                    m.eval();xy=m(d["rgb"][val])[0][0]
                    error=float(((xy-d["xy"][val]).norm(dim=-1)*63.5)[d["w"][val].bool()].mean())
                    history.append(dict(seed=seed,model=mode,epoch=epoch,loss=np.mean(losses),val_px=error))
                    if error<best:
                        best=error
                        torch.save(m.state_dict(),out/f"{mode}_{seed}.pt")
            m.load_state_dict(torch.load(out/f"{mode}_{seed}.pt",weights_only=True))
            with torch.inference_mode():
                pred,sem=m(d["rgb"][test])
                px=float(((pred[0]-d["xy"][test]).norm(dim=-1)*63.5)[d["w"][test].bool()].mean())
                target=d["part"][test].argmax(-1);hat=sem.argmax(-1)
                iou=np.mean([float(((hat==k)&(target==k)).sum()/((hat==k)|(target==k)).sum().clamp_min(1)) for k in range(1,8)])
            rows.append(dict(model=mode,seed=seed,validation_px=best,test_px=px,foreground_miou=iou,
                             gains=json.dumps(m.gain.tanh().tolist())))
    save_csv(out/"results.csv",rows);save_csv(out/"history.csv",history)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.data,a.out)
