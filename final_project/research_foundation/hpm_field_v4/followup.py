"""Reweight the saved matched-D inputs and audit cross-recording agreement.

The development split remains wave_2. Chelsie/Ballet agreement is reported
only when the entire recording family was absent from training.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from experiment import CompetitionField, batch, evaluate, original, read_extra
from prepare import CACHE, JOINTS, cache_clip


def json_file(path):
    return json.loads(path.read_text(encoding="utf8"))


def label_weights(folder):
    weights = {}
    for path in folder.glob("*_joints.csv"):
        clip = path.stem.removesuffix("_joints")
        with path.open(newline="",encoding="utf8") as file:
            for row in csv.DictReader(file):
                if row["status"]!="auto_pseudo":
                    continue
                gap=float(row["teacher_gap_spans"])
                # Relative agreement weight. The floor leaves a gradient for
                # ambiguous accepted joints and avoids claiming calibration.
                quality=max(.25, np.exp(-.5*(gap/.10)**2))
                weights[clip,int(row["frame"]),row["joint"]]=quality
    return weights


def source_family(group):
    if group.startswith("chelsie_"):
        return "Chelsie"
    if group.startswith("ballet_"):
        return "Ballet"
    return "original"


def sample_weights(rows, quality, rebalance, use_agreement):
    sources=[source_family(row[2]) for row in rows]
    counts=Counter(sources)
    target={"original":.5,"Ballet":.25,"Chelsie":.25}
    valid=np.isfinite(np.stack([row[1] for row in rows])).all(-1)
    wanted=np.ones(valid.shape,dtype=np.float32)
    for i,(_,_,group,frame) in enumerate(rows):
        if use_agreement and sources[i]!="original":
            wanted[i]=[quality.get((group,frame,name),1.) for name in JOINTS]
    # Keep frame mass fixed while redistributing it between valid joints.
    wanted *= valid
    wanted *= (valid.sum(-1)/np.maximum(wanted.sum(-1),1e-8))[:,None]
    if rebalance:
        for source in counts:
            mask=np.array([x==source for x in sources])
            mass=float(wanted[mask].sum())
            if mass<=0:
                raise ValueError(f"No valid targets for {source}")
            wanted[mask] *= target[source]*float(valid.sum())/mass
    return wanted


def fit(rows, weights, device, seed, strength, steps, rate):
    torch.manual_seed(seed)
    model=CompetitionField().to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=rate)
    rng=np.random.default_rng(seed)
    order=[]
    while len(order)<steps*16:
        order.extend(rng.permutation(len(rows)).tolist())
    losses=[]
    for step in range(steps):
        indices=order[step*16:(step+1)*16]
        images,targets=batch([rows[index] for index in indices],device)
        weight=torch.as_tensor(weights[indices],device=device)
        scores,sites=model(images,strength)
        target=targets.nan_to_num()
        cells=((target+.5)/4).floor().long().clamp(0,31)
        indices=cells[:,:,1]*32+cells[:,:,0]
        ranking=F.cross_entropy(scores.transpose(1,2),indices,reduction="none")
        coords=sites.gather(2,indices[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
        correction=F.smooth_l1_loss(coords,target,reduction="none").mean(-1)
        loss=((ranking+.25*correction)*weight).sum()/weight.sum().clamp_min(1)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite weighted joint loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return model,losses


def cross_recording(run, device):
    """Freeze prior checkpoints, and score against each original teacher separately."""
    chosen=json_file(run/"selected.json")
    rows=[]
    original_held_out={"A":{"Ballet","Chelsie"},"B":{"Ballet"},"C":{"Chelsie"}}
    cache={clip.stem:cache_clip(clip) for clip in sorted(CACHE.glob("*.npz"))
           if clip.stem.startswith(("ballet_","chelsie_0256_take2"))}
    for key,tag in chosen.items():
        budget, seed, condition=key.split("_")
        if condition not in original_held_out:
            continue
        checkpoint=torch.load(run/(tag+".pt"),map_location=device,weights_only=True)
        model=CompetitionField().to(device)
        model.load_state_dict(checkpoint["state"])
        for clip,(rgb,_,rt,mp,frames,_) in cache.items():
            if source_family(clip) not in original_held_out[condition]:
                continue
            paired=(np.isfinite(rt[0]).all(-1)&np.isfinite(mp[0]).all(-1)&
                    (mp[1]>=.5)&(rt[1]>=.25)&
                    ((rt[0]>=0)&(rt[0]<=127)&(mp[0]>=0)&(mp[0]<=127)).all(-1))
            if not paired.any():
                continue
            for teacher,xy in (("RTMPose",rt[0]),("MediaPipe",mp[0])):
                points=np.where(paired[:,:,None],xy,np.nan)
                test=[(image,target,clip,int(frame)) for image,target,frame in zip(rgb,points,frames)]
                metrics=evaluate(model,test,device,checkpoint["strength"])[checkpoint["k"]]
                rows.append(dict(budget=budget,seed=seed,condition=condition,clip=clip,teacher=teacher,
                                 valid_joints=int(paired.sum()),agreement_crop_px=metrics["mean"],
                                 per_joint=dict(zip(JOINTS,metrics["joint"]))))
    return rows


def run_followup(run,out,steps):
    device=torch.device("cuda:0")
    if not torch.cuda.is_available():
        raise RuntimeError("GPU is required for the requested follow-up")
    protocol=json_file(run/"protocol.json")
    if protocol.get("final_test_used") is not False:
        raise ValueError("Expected an untouched independent test")
    original_groups=original()
    if sorted((r[2],r[3]) for r in original_groups["dev"])!=sorted(map(tuple,protocol["dev_frames"])):
        raise ValueError("Current original development split differs from the saved run")
    all_rows=original_groups["train"]+sum(read_extra(run/"pseudo").values(),[])
    index={(row[2],row[3]):row for row in all_rows}
    quality=label_weights(run/"pseudo")
    logs=[json.loads(line) for line in (run/"trials.jsonl").read_text(encoding="utf8").splitlines() if line]
    trials={row["trial"]:row for row in logs}
    out.mkdir(parents=True,exist_ok=False)
    (out/"cross_recording_agreement.json").write_text(json.dumps(cross_recording(run,device),indent=2),encoding="utf8")
    with (out/"trials.jsonl").open("x",encoding="utf8") as output:
        for seed in protocol["seeds"]:
            base=trials[f"matched_D_seed{seed}_round1"]
            rows=[index[tuple(key)] for key in base["train_frames"]]
            default_k=base["selected_k"]
            for name,rebalance,agreement in (("uniform",False,False),("source_prior",True,False),
                                             ("joint_agreement",False,True),("combined",True,True)):
                weights=sample_weights(rows,quality,rebalance,agreement)
                model,loss=fit(rows,weights,device,seed,base["strength"],steps,base["lr"])
                results=evaluate(model,original_groups["dev"],device,base["strength"])
                tag=f"{name}_seed{seed}"
                torch.save(dict(state=model.state_dict(),strength=base["strength"],k=default_k),out/f"{tag}.pt")
                record=dict(trial=tag,seed=seed,steps=steps,train_frames=base["train_frames"],fixed_k=default_k,
                            result=results[default_k],all_decoders=results,loss=loss,
                            reference_trial=base["trial"],
                            source_weighting="50/25/25 labelled joint mass" if rebalance else "uniform",
                            agreement_weighting=agreement)
                output.write(json.dumps(record)+"\n")
                output.flush()
                print(tag,results[default_k]["mean"],flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--steps",type=int,default=120,choices=range(1,501),metavar="1-500")
    args=parser.parse_args()
    run_followup(args.run,args.out,args.steps)
