"""Apply locked policies to the archived external recording and compare feature pretraining."""
import argparse
import json
from pathlib import Path
import torch
from torch.nn import functional as F
from paths import V2,setup,write_json,save_csv
from common import checkpoint
from experiment import in_source,load_split
from field import FieldPose,KINDS
from scale_study import FrozenStem,external_errors
from search import FieldCache,Design,decode,split_data,errors,average


def quadratic(a,p):
    # Gaussian smoothing followed by a local log-quadratic peak fit on a Cartesian grid.
    sm=p.reshape(-1,1,16,16)
    kernel=p.new_tensor([1,2,1])
    sm=F.conv2d(F.pad(sm,(1,1,1,1),mode="replicate"),(kernel[:,None]*kernel)[None,None]/16)
    v=sm[:,0].clamp_min(1e-30).log()
    k=v.flatten(1).argmax(-1);y,x=k//16,k%16
    interior=(x>0)&(x<15)&(y>0)&(y<15)
    ix=x.clamp(1,14);iy=y.clamp(1,14);rows=torch.arange(len(x))
    def h(dy,dx):return v[rows,iy+dy,ix+dx]
    gx=(h(0,1)-h(0,-1))/2;gy=(h(1,0)-h(-1,0))/2
    xx=h(0,-1)+h(0,1)-2*h(0,0);yy=h(-1,0)+h(1,0)-2*h(0,0)
    cross=(h(1,1)+h(-1,-1)-h(1,-1)-h(-1,1))/4
    det=xx*yy-cross.square()
    valid=interior&(xx<0)&(det>1e-6)
    offset=torch.stack((cross*gy-yy*gx,cross*gx-xx*gy),-1)/det.clamp_min(1e-6)[:,None]
    use=valid&(offset.abs()<=1).all(-1)
    center=a.reshape(-1,256,2)[rows,k]
    return (center+torch.where(use[:,None],offset,0.)/8).reshape(*p.shape[:2],2)


def load_model(name,seed):
    if name in KINDS:return checkpoint(name,seed)[0]
    m=FieldPose("square");m.encoder=FrozenStem(False)
    m.load_state_dict(torch.load(V2/"runs/scaling"/f"{name}_154_{seed}.pt",weights_only=True)["state"])
    return m.eval()


def options(a,p,c,cartesian):
    result={"mean":decode(a,p,Design())[0],"policy":decode(a,p,c)[0]}
    if cartesian:
        result.update(quadratic=quadratic(a,p),uniform_floor=decode(a,p,Design(rule="floor"))[0],
                      soft65=decode(a,p,Design(temperature=.65))[0])
    return result


@torch.no_grad()
def run(search,out):
    setup();out.mkdir(parents=True,exist_ok=False)
    frozen=json.loads((search/"locked.json").read_text())
    names=(*KINDS,"frozen_random","frozen_imagenet")
    trials=[];winners={}
    dev,(rgb,gt,w)=split_data("validation")
    for name in names:
        c=Design(**frozen.get(name,frozen["square"]))
        m=load_model(name,416);cache=FieldCache(m,rgb)
        a,p=cache.candidates(Design())
        choices=options(a,p,c,m.kind=="square")
        aa,pp=cache.candidates(c);choices["policy"]=decode(aa,pp,c)[0]
        scored={k:average(errors(x-gt,dev),w) for k,x in choices.items()}
        winners[name]=min(scored,key=scored.get)
        trials.extend(dict(model=name,readout=k,dev_px=v) for k,v in scored.items())
    save_csv(out/"trials.csv",trials);write_json(out/"locked.json",winners)
    folder=V2/"runs/data_expanded"
    rows=[r for r in json.loads((folder/"manifest.json").read_text())["external"] if r["split"]=="test"]
    x=load_split(rows,folder)[0]
    res=[]
    for split in ("validation","pilot","external_provisional"):
        if split!="external_provisional":rows,(x,gt,w)=split_data(split)
        else:
            rows=[r for r in json.loads((folder/"manifest.json").read_text())["external"] if r["split"]=="test"]
            x=load_split(rows,folder)[0]
        for name in names:
            c=Design(**frozen.get(name,frozen["square"]))
            for seed in (416,417,418):
                m=load_model(name,seed);cache=FieldCache(m,x)
                a,p=cache.candidates(Design())
                outs=options(a,p,c,m.kind=="square")
                a,p=cache.candidates(c);outs["policy"]=decode(a,p,c)[0]
                for k,xy in outs.items():
                    if split=="external_provisional":
                        values=external_errors(rows,in_source(rows,xy.numpy()))
                        e=sum(v["error_px"] for v in values)/len(values)
                    else:e=average(errors(xy-gt,rows),w)
                    res.append(dict(model=name,seed=seed,split=split,method=k,locked=int(winners[name]==k),error=e))
    save_csv(out/"scores.csv",res);print(len(res),"transfer scores")


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("search",type=Path);parser.add_argument("out",type=Path)
    args=parser.parse_args();run(args.search,args.out)
