"""Fixed-budget multi-recording pose experiments. Run from the mnist environment.

The common development split is the original grouped development split; V4 B/D
use Chelsie as training data and therefore cannot claim V3's Chelsie holdout.
No participant-independent final test is used in the search.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from prepare import CACHE, STUDY, JOINTS, build_all, build_clip, to_crop
from original_split import original_split


class CompetitionField(nn.Module):
    """Square particle sites compete via local support minus local opposition."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(3,24,5,2,2), nn.GroupNorm(4,24), nn.SiLU(),
                                     nn.Conv2d(24,40,3,2,1), nn.GroupNorm(5,40), nn.SiLU(),
                                     nn.Conv2d(40,40,3,padding=1),nn.SiLU())
        self.sites = nn.Conv2d(40,8,1)
        self.support = nn.Conv2d(40,8,3,padding=1)
        self.opposition = nn.Conv2d(40,8,3,padding=1)
        self.offset = nn.Conv2d(40,16,1)
        self.gate = nn.Parameter(torch.zeros(8))

    def forward(self,image,strength):
        features = self.encoder(image)
        base = self.sites(features)
        evidence = F.softplus(self.support(features))-F.softplus(self.opposition(features))
        logits = base + strength*self.gate.sigmoid()[None,:,None,None]*evidence
        n,j,h,w = logits.shape
        y,x = torch.meshgrid(torch.arange(h,device=image.device),torch.arange(w,device=image.device),indexing="ij")
        grid = torch.stack((x,y),-1).reshape(1,1,h*w,2)*4+1.5
        delta = self.offset(features).reshape(n,j,2,h*w).transpose(2,3).tanh()*2
        return logits.flatten(2), grid+delta


def prediction(scores,sites,k):
    values,index=scores.topk(k,dim=2)
    picks=sites.gather(2,index[...,None].expand(-1,-1,-1,2))
    return (picks*values.softmax(2)[...,None]).sum(2)


def objective(scores,sites,target):
    valid=torch.isfinite(target).all(-1)
    target=target.nan_to_num()
    cells=((target+0.5)/4).floor().long().clamp(0,31)
    index=cells[:,:,1]*32+cells[:,:,0]
    rank=F.cross_entropy(scores.transpose(1,2),index,reduction="none")
    location=sites.gather(2,index[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
    correction=F.smooth_l1_loss(location,target,reduction="none").mean(-1)
    return ((rank+.25*correction)*valid).sum()/valid.sum().clamp_min(1)


def original(*, with_split_metadata=False):
    manifest_path=STUDY/"manifest.json"
    manifest=json.loads(manifest_path.read_text(encoding="utf8"))
    membership,split_metadata=original_split(manifest["records"])
    split_metadata["manifest_path"]=str(manifest_path)
    groups={"train":[],"dev":[]}
    for role,records in membership.items():
        for row in records:
            image=STUDY/row["image"]
            with Image.open(image) as im:
                rgb=np.array(im.convert("RGB"))
            original_h,original_w=rgb.shape[:2]
            joints=row["joints"]
            if isinstance(joints,dict):
                joints=[joints[name] for name in JOINTS]
            elif "joint_order" in manifest:
                joints=[joints[manifest["joint_order"].index(name)] for name in JOINTS]
            source=np.array([[p["x"],p["y"]] for p in joints],dtype=float)
            if source.shape!=(8,2): raise ValueError("Unexpected keypoint schema")
            affine=np.asarray(row["source_from_input"])[:2]
            if affine.shape!=(2,3):raise ValueError("Expected a source-from-input affine matrix")
            xy=to_crop(source[None],affine[None])[0]
            if (original_h,original_w)!=(128,128):
                rgb=np.asarray(Image.fromarray(rgb).resize((128,128),Image.Resampling.BILINEAR))
                xy=(xy+.5)*np.array([128/original_w,128/original_h])-.5
            xy[(xy<0).any(1)|(xy>127).any(1)]=np.nan
            groups[role].append((rgb,xy,row["group"],int(row["frame"])))
    for role,rows in groups.items():
        if not rows:raise ValueError(f"Empty original {role} split")
        if np.isfinite(np.stack([r[1] for r in rows])).mean()<.4:
            raise ValueError(f"Too few in-crop {role} coordinates; check affine and units")
    if {a[2] for a in groups["train"]}&{a[2] for a in groups["dev"]}:
        raise ValueError("Original train/development groups overlap")
    return (groups,split_metadata) if with_split_metadata else groups


def batch(rows,device):
    x=np.stack([r[0] for r in rows])
    y=np.stack([r[1] for r in rows])
    return (torch.as_tensor(x,device=device).permute(0,3,1,2).float()/255,
            torch.as_tensor(y,dtype=torch.float32,device=device))


@torch.no_grad()
def evaluate(model,rows,device,strength):
    model.eval()
    all_err={k:[] for k in (1,4,16)}
    oracle=[]
    for i in range(0,len(rows),32):
        x,y=batch(rows[i:i+32],device)
        scores,sites=model(x,strength)
        candidates=sites.gather(2,scores.topk(16,dim=2).indices[...,None].expand(-1,-1,-1,2))
        oracle.extend((candidates-y[:,:,None]).norm(dim=-1).amin(2).cpu().numpy())
        for k in all_err:
            all_err[k].extend((prediction(scores,sites,k)-y).norm(dim=-1).cpu().numpy())
    return {k:dict(mean=float(np.nanmean(v)),joint=np.nanmean(v,axis=0).tolist(),
                   oracle_top16=float(np.nanmean(oracle))) for k,v in all_err.items()}


def train(rows,dev,device,seed,strength,steps,rate):
    start=time.monotonic()
    torch.manual_seed(seed)
    model=CompetitionField().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=rate)
    rng=np.random.default_rng(seed)
    losses=[]
    sample_order=[]
    while len(sample_order)<steps*16:
        sample_order.extend(rng.permutation(len(rows)).tolist())
    for step in range(steps):
        ids=sample_order[step*16:(step+1)*16]
        x,y=batch([rows[i] for i in ids],device)
        scores,sites=model(x,strength)
        loss=objective(scores,sites,y)
        if not torch.isfinite(loss): raise ValueError("Non-finite masked loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return model,evaluate(model,dev,device,strength),losses,time.monotonic()-start


def read_extra(folder):
    groups={}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as z:
            rows=[(x,y,path.stem,int(f)) for x,y,f in zip(z["rgb"],z["xy"],z["frame"])
                  if np.isfinite(y).all(-1).sum()>=4]
        groups.setdefault("Ballet" if path.stem.startswith("ballet_") else "Chelsie",[]).extend(rows)
    return groups


def balanced(sources,n):
    if any(not src for src in sources):raise ValueError("A training source has no usable labels")
    rows=[]
    for i,src in enumerate(sources):
        count=n//len(sources)+int(i<n%len(sources))
        if len(src)<count: raise ValueError("Insufficient unique frames for matched budget")
        rows.extend(src[j] for j in np.linspace(0,len(src)-1,count,dtype=int))
    return rows


@torch.no_grad()
def student_refinement(model,k,strength,labels,folder,device):
    folder.mkdir()
    for path in sorted(labels.glob("*.npz")):
        with np.load(path) as z:
            rgb=z["rgb"]
        guesses=[]
        for i in range(0,len(rgb),32):
            x=torch.as_tensor(rgb[i:i+32],device=device).permute(0,3,1,2).float()/255
            guesses.extend(prediction(*model(x,strength),k).cpu().numpy())
        build_clip(CACHE/path.name,folder,np.asarray(guesses))


def run(out,seeds,steps,budgets):
    out.mkdir(parents=True,exist_ok=False)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(2)
    labels=out/"pseudo"
    build_all(labels)
    from actions import run as propose_actions
    propose_actions(labels)
    groups,split_metadata=original(with_split_metadata=True)
    extras=read_extra(labels)
    n=min(len(groups["train"]),2*min(map(len,extras.values())))
    experiments={"A":[], "B":["Chelsie"], "C":["Ballet"], "D":["Chelsie","Ballet"]}
    best={}
    descriptor={"device":str(device),"gpu":torch.cuda.get_device_name(0) if device.type=="cuda" else None,
                "matched_unique_frame_budget":n,"budgets":budgets,
                "steps_per_trial":steps,"seeds":seeds,"batch":16,"optimizer":"AdamW",
                "dev_units":"128x128 crop pixels against original held-out pseudo coordinates",
                "original_split":split_metadata,
                "dev_frames":[[r[2],r[3]] for r in groups["dev"]],"final_test_used":False}
    (out/"protocol.json").write_text(json.dumps(descriptor,indent=2))
    with (out/"trials.jsonl").open("x",encoding="utf8") as log:
        for budget in budgets:
            for seed in seeds:
                for name,keys in experiments.items():
                    trial_id=(budget,seed,name)
                    sources=[groups["train"], *(extras[key] for key in keys)]
                    rows=balanced(sources,n) if budget=="matched" else sum(sources,[])
                    # A has the same inputs under both budgets. Reuse its fitted model
                    # when the matched budget already covers every original training row.
                    reusable=("matched",seed,name)
                    if budget=="full" and not keys and n==len(rows) and reusable in best:
                        best[trial_id]=best[reusable]
                        log.write(json.dumps(dict(trial=f"{budget}_{name}_seed{seed}",
                                                  reused=best[reusable][-1]))+"\n")
                        log.flush()
                        continue
                    hypotheses=[(0.,"square baseline"),(1.,"support minus opposition")]
                    for strength,hypothesis in hypotheses:
                        parent=best.get(trial_id)
                        iteration=int(strength)
                        model,metrics,losses,elapsed=train(rows,groups["dev"],device,seed,strength,steps,.002)
                        k=min(metrics,key=lambda k:metrics[k]["mean"])
                        score=metrics[k]["mean"]
                        if not np.isfinite(score):raise ValueError("No finite development metric")
                        keep=parent is None or score<parent[0]
                        tag=f"{budget}_{name}_seed{seed}_round{iteration}"
                        torch.save(dict(state=model.state_dict(),strength=strength,k=k),out/(tag+".pt"))
                        record=dict(trial=tag,budget=budget,hypothesis=hypothesis,strength=strength,lr=.002,
                                    loss=losses,decode_metrics=metrics,selected_k=k,
                                    retained=keep,seconds=elapsed,unique_frames=len(rows),
                                    parameters=sum(p.numel() for p in model.parameters()),
                                    train_frames=[[r[2],r[3]] for r in rows])
                        log.write(json.dumps(record)+"\n");log.flush()
                        if keep: best[trial_id]=(score,k,strength,tag)
                        print(tag,round(score,3),"retain" if keep else "rollback",flush=True)
                    if name!="D":
                        continue
                    parent=best[trial_id]
                    # Regenerate target candidates using the winner of the earlier
                    # rounds while retaining the two unchanged external teachers.
                    parent_model=CompetitionField().to(device)
                    checkpoint=torch.load(out/(parent[3]+".pt"),map_location=device,weights_only=True)
                    parent_model.load_state_dict(checkpoint["state"])
                    parent_model.eval()
                    updated=out/f"pseudo_student_{budget}_{seed}"
                    student_refinement(parent_model,parent[1],parent[2],labels,updated,device)
                    new=read_extra(updated)
                    sources=[groups["train"], *(new[key] for key in keys)]
                    rows=balanced(sources,n) if budget=="matched" else sum(sources,[])
                    strength=parent[2]
                    model,metrics,losses,elapsed=train(rows,groups["dev"],device,seed,strength,steps,.002)
                    k=min(metrics,key=lambda k:metrics[k]["mean"])
                    score=metrics[k]["mean"]
                    if not np.isfinite(score):raise ValueError("No finite development metric")
                    keep=score<parent[0]
                    tag=f"{budget}_{name}_seed{seed}_round2"
                    torch.save(dict(state=model.state_dict(),strength=strength,k=k),out/(tag+".pt"))
                    record=dict(trial=tag,budget=budget,hypothesis="frozen teachers plus student candidates",
                                parent=parent[-1],strength=strength,lr=.002,loss=losses,
                                decode_metrics=metrics,selected_k=k,retained=keep,seconds=elapsed,
                                unique_frames=len(rows),parameters=sum(p.numel() for p in model.parameters()),
                                train_frames=[[r[2],r[3]] for r in rows])
                    log.write(json.dumps(record)+"\n");log.flush()
                    if keep: best[trial_id]=(score,k,strength,tag)
                    print(tag,round(score,3),"retain" if keep else "rollback",flush=True)
    (out/"selected.json").write_text(json.dumps({f"{b}_{s}_{c}":v[-1] for (b,s,c),v in best.items()},indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,default=[416,417])
    p.add_argument("--steps",type=int,default=120)
    p.add_argument("--budget",choices=("matched","full","both"),default="both")
    a=p.parse_args()
    if not 1<=a.steps<=500 or not 1<=len(set(a.seeds))==len(a.seeds)<=5:p.error("Use 1..500 steps and 1..5 distinct seeds")
    budgets=("matched","full") if a.budget=="both" else (a.budget,)
    run(a.out,a.seeds,a.steps,budgets)
