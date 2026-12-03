"""Frozen-field interventions. No labels enter candidate generation or decoding."""
import argparse
import json
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from paths import V2, setup, save_csv, write_json
from common import checkpoint
from experiment import MANIFEST, load_split, split_rows
from field import JOINTS, KINDS, transfer_mass
from audit_v1 import stages


@dataclass(frozen=True)
class Design:
    temperature: float = 1.
    drift: float = .5
    transfer: float = .5
    neighbors: int = 6
    rule: str = "mean"
    k: int = 16
    radius: float = .25


class FieldCache:
    def __init__(self, model, rgb):
        self.model = model
        _, a, p, f = next(stages(model, rgb))
        self.base, self.logp, self.features = a, p.log(), f
        self.geometry = {}

    def candidates(self, c):
        m = self.model
        key = (c.drift, c.transfer, c.neighbors)
        if key in self.geometry:
            return self.geometry[key]
        a, p = self.base, self.logp.exp()
        if m.kind in ("particle", "molecular", "continuous"):
            near, mask = m.neighbors, m.mask
            diff = self.logp[...,near] - self.logp.unsqueeze(-1)
            # Retain neighbors with strongest evidence, not arbitrary tie-ordered directions.
            masked = diff.masked_fill(~mask, -torch.inf)
            if c.neighbors < near.shape[1]:
                threshold = masked.topk(c.neighbors).values[..., -1:]
                masked = masked.masked_fill(masked < threshold, -torch.inf)
            vectors = m.centers[near] - m.centers[:,None]
            a = a + c.drift * (masked.softmax(-1)[...,None] * vectors).sum(-2)
            if m.kind in ("molecular","continuous"):
                transported = transfer_mass(p, m.bond_energy(a,p), near, mask)
                p = p + (2*c.transfer)*(transported-p)
            if m.kind == "continuous":
                slope = ((diff.tanh()[...,None]*vectors*mask[...,None]).sum(-2)/.24).tanh()
                a = a + (1-a.abs()).clamp(0,.125)*slope/3
        torch.testing.assert_close(p.sum(-1), torch.ones_like(p[...,0]),atol=2e-6,rtol=0)
        assert p.min() >= 0
        self.geometry[key] = a,p
        return a,p


def decode(a, original, c):
    logp = original.clamp_min(1e-30).log()/c.temperature
    p = logp.softmax(-1)
    peak = p.argmax(-1,keepdim=True)
    center = a.gather(-2,peak[...,None].expand(*peak.shape,2))
    if c.rule in ("max","topk"):
        ix = p.topk(1 if c.rule=="max" else c.k).indices
        p = torch.zeros_like(p).scatter(-1,ix,p.gather(-1,ix))
    elif c.rule == "local":
        p = p * ((a-center).norm(dim=-1)<=c.radius)
    elif c.rule == "floor":
        # Uniform-background mixture inversion with the observed minimum as floor.
        p = (p - p.amin(-1,keepdim=True)).clamp_min(0)
    elif c.rule == "sparsemax":
        v = logp.sort(descending=True).values
        cumulative = v.cumsum(-1)-1
        n = torch.arange(1,v.size(-1)+1)
        count = (n*v>cumulative).sum(-1,keepdim=True).clamp_min(1)
        p = (logp-cumulative.gather(-1,count-1)/count).relu()
    elif c.rule != "mean":
        raise ValueError(c.rule)
    total = p.sum(-1,keepdim=True)
    p = torch.where(total>0,p/total.clamp_min(1e-30),original)
    return (a*p[...,None]).sum(-2),p


def split_data(name):
    rows=split_rows(json.loads(MANIFEST.read_text()))[name]
    return rows,load_split(rows,MANIFEST.parent)


def errors(delta, rows):
    matrix=torch.tensor([r["source_from_input"] for r in rows],dtype=delta.dtype)[:,:,:2]
    return torch.einsum("biq,b...q->b...i",matrix,delta*63.5).norm(dim=-1)


def metrics(a,p,xy,gt,w,rows):
    dist=errors(a-gt[:,:,None],rows)
    err=errors(xy-gt,rows)
    closest=dist.argmin(-1,keepdim=True)
    rank=1+(p>p.gather(-1,closest)).sum(-1)
    ids=p.topk(5).indices
    # Three spatially separated hypotheses; score uses GT only for the oracle diagnostic.
    free=p.masked_fill(p<=0,-torch.inf)
    mode_errors=[]
    for _ in range(3):
        best=free.argmax(-1,keepdim=True)
        valid=free.gather(-1,best).isfinite()
        mode_errors.append(dist.gather(-1,best).masked_fill(~valid,torch.inf))
        pos=a.gather(-2,best[...,None].expand(*best.shape,2))
        free=free.masked_fill((a-pos).norm(dim=-1)<.20,-torch.inf)
    top_dist=dist.gather(-1,ids).masked_fill(p.gather(-1,ids)<=0,torch.inf)
    return dict(error=err,oracle=dist.amin(-1),top5=top_dist.amin(-1),
                oracle_three_modes=torch.cat(mode_errors,-1).amin(-1),
                nearest_rank=rank.float(),nearest_mass=p.gather(-1,closest).squeeze(-1),
                nearest_pruned=(p.gather(-1,closest).squeeze(-1)==0).float(),
                within20mass=(p*(dist<=20)).sum(-1))


def average(value,w):
    return float((value*w).sum()/w.sum())


def designs(kind):
    base=Design()
    cs=[base]
    cs.extend(replace(base,temperature=t) for t in (.45,.65,.8,1.2,1.5,2.))
    cs.extend(replace(base,rule=r) for r in ("max","sparsemax","floor"))
    cs.extend(replace(base,rule="topk",k=k) for k in (3,8,16,32,64))
    cs.extend(replace(base,rule="local",radius=r) for r in (.125,.25,.5))
    if kind in ("particle","molecular","continuous"):
        cs.extend(replace(base,drift=d) for d in (0,.25,.75,1))
        cs.extend(replace(base,neighbors=n) for n in (2,4))
    if kind in ("molecular","continuous"):
        cs.extend(replace(base,transfer=b) for b in (0,.25,.75,1))
    rng=random.Random(416)
    for _ in range(16):
        cs.append(replace(rng.choice(cs),temperature=rng.choice((.6,.9,1.15,1.4)),
                          rule=rng.choice(("mean","topk","local")),k=rng.choice((8,32))))
    return list(dict.fromkeys(cs))


def search(out):
    setup()
    out.mkdir(parents=True,exist_ok=False)
    rows,(rgb,gt,w)=split_data("validation")
    results,locked=[],{}
    for kind in KINDS:
        m,_=checkpoint(kind,416)
        cache=FieldCache(m,rgb)
        a,p=cache.candidates(Design())
        pred,baseline,sites=m(rgb)
        torch.testing.assert_close(a,sites)
        torch.testing.assert_close(p,baseline)
        torch.testing.assert_close(decode(a,p,Design())[0],pred)
        choices=designs(kind)
        def trial(c):
            start=time.perf_counter()
            a,base=cache.candidates(c)
            xy,p=decode(a,base,c)
            latency=(time.perf_counter()-start)*1000/len(rgb)
            measures=metrics(a,p,xy,gt,w,rows)
            record=dict(model=kind,seed=416,**asdict(c),cached_ms_frame=latency,
                        **{k:average(t,w) for k,t in measures.items()})
            results.append(record)
            return record["error"]
        scored=[(trial(c),c) for c in choices]
        best_score,best=min(scored,key=lambda item:item[0])
        refined=[replace(best,temperature=round(best.temperature*s,4)) for s in (.92,1.08)]
        scores=[best_score]
        scores.extend(trial(c) for c in refined)
        locked[kind]=asdict(([best]+refined)[scores.index(min(scores))])
    save_csv(out/"trials.csv",results)
    write_json(out/"locked.json",locked)
    # Historical pilot opened only after all choices are locked.
    summaries,details=[],[]
    for split in ("validation","pilot"):
        rows,(rgb,gt,w)=split_data(split)
        for kind in KINDS:
            for seed in (416,417,418):
                model,_=checkpoint(kind,seed)
                cache=FieldCache(model,rgb)
                for method,c in (("baseline",Design()),("locked",Design(**locked[kind]))):
                    a,base=cache.candidates(c)
                    xy,p=decode(a,base,c)
                    measures=metrics(a,p,xy,gt,w,rows)
                    meta=dict(split=split,model=kind,seed=seed,method=method)
                    summaries.append(dict(**meta,**{k:average(t,w) for k,t in measures.items()}))
                    for i,j in torch.nonzero(w>0).tolist():
                        details.append(dict(**meta,frame=rows[i]["frame"],group=rows[i]["group"],
                              joint=JOINTS[j],weight=float(w[i,j]),**{k:float(t[i,j]) for k,t in measures.items()}))
    save_csv(out/"scores.csv",summaries)
    save_csv(out/"points.csv",details)
    print(len(results),"frozen trials;",len(details),"point diagnostics")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("out",type=Path)
    with torch.no_grad():
        search(parser.parse_args().out)
