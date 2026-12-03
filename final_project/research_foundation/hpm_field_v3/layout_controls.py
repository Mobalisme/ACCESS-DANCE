"""Confirm the effect of allocation alone. Same objective, optimization budget and weights at start."""
import argparse
import time
from pathlib import Path
import numpy as np
import torch
from paths import setup,V2,save_csv,write_json
from competition import Competition
from train_body import data
from body_data import ACTIONS
from field import JOINTS
from train_competition import encode,fetch,fit,heldout


def run(out):
    setup();out.mkdir(parents=True,exist_ok=False)
    designs=[(mode,16,True,.3) for mode in ("uniform","random","parts","evidence")]
    protocol=dict(train=[0,1,2,3],development=[4],new_test=[9,10],seeds=[416,417,418],
                  designs=designs,unknown_threshold="retain highest predicted visibility for 80% of points",
                  compare="all four choices on fresh actors; no new winner selection")
    write_json(out/"protocol.json",protocol)
    d=data(V2/"runs/body_data.npz")
    tr=torch.tensor(np.flatnonzero(d["actor"]<4));va=torch.tensor(np.flatnonzero(d["actor"]==4))
    prior=(1-d["w"][tr]).mean(0)
    history=[];fits=[]
    for seed in protocol["seeds"]:
        back=417 if seed==417 else 416
        cache=encode(Competition(back),d["rgb"][:len(tr)+len(va)])
        for i,design in enumerate(designs):fits.append(fit(seed,back,design,i,d,cache,tr,va,out,history))
    save_csv(out/"fit.csv",fits);save_csv(out/"history.csv",history)
    d=heldout(protocol["new_test"]);w=d["w"].bool();results=[];detail=[]
    for seed in protocol["seeds"]:
        back=417 if seed==417 else 416
        with torch.no_grad():
            base=Competition(back)
            start=time.perf_counter();cache=encode(base,d["rgb"])
            enc_ms=(time.perf_counter()-start)*1000/len(w)
            for i,(mode,pairs,area,rank) in enumerate(designs):
                model=Competition(back)
                for version in ("before","trained"):
                    if version=="trained":
                        saved=torch.load(out/f"head_{seed}_{i}.pt",weights_only=True)
                        model.score.load_state_dict(saved["score"]);model.unknown.load_state_dict(saved["unknown"])
                    start=time.perf_counter();r=model(cache,mode,pairs,area)
                    ms=(time.perf_counter()-start)*1000/len(w)
                    assert (r["count"].sum(-1)==256).all()
                    err=(r["xy"]-d["xy"]).norm(dim=-1)*63.5
                    dist=(r["pos"][:,None]-d["xy"][:,:,None]).norm(dim=-1)*63.5
                    unknown=r["unknown"] if version=="trained" else prior.expand_as(w)
                    reject=unknown.flatten().argsort(stable=True)
                    selected=torch.zeros_like(w.flatten());selected[reject[:round(.8*len(reject))]]=True
                    kept=selected.reshape_as(w)&w
                    meta=dict(seed=seed,layout=mode,version=version)
                    results.append(dict(**meta,error=float(err[w].mean()),oracle=float(dist.amin(-1)[w].mean()),
                            top5=float(dist.gather(-1,r["prob"].topk(5).indices).amin(-1)[w].mean()),
                            brier=float((unknown-(~w).float()).square().mean()),error_kept=float(err[kept].mean()),
                            visible_points=int(w.sum()),kept_visible=int(kept.sum()),encoder_ms_frame=enc_ms,decode_ms_frame=ms))
                    for n,j in torch.nonzero(w).tolist():
                        mate=j^1
                        detail.append(dict(**meta,actor=d["actor"][n],action=ACTIONS[d["act"][n]],frame=n,joint=JOINTS[j],
                                    error=float(err[n,j]),oracle=float(dist[n,j].min()),both_visible=int(w[n,mate]),
                                    swap=int(w[n,mate] and (r["xy"][n,j]-d["xy"][n,mate]).norm()*63.5<err[n,j])))
    save_csv(out/"results.csv",results);save_csv(out/"points.csv",detail)
    print("same-loss geometry comparison,",len(results),"rows, distinct actors 9 and 10")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path);run(p.parse_args().out)
