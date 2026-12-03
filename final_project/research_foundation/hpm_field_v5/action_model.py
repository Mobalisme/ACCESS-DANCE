"""Multilabel action experiment on shared two-second windows and whole-video folds."""
from collections import Counter
import math

import cv2
import numpy as np
import torch
from torch import nn

from data import CLIPS, RATES
from dynamic import motion_grid


FOCUS=("Forward Reach","Side Reach","Arm Cross","Clap","Elbow Flex","Elbow Extend",
       "Arm Circle","Arm Wave","Torso Twist")
VIEWS=("S","D","K","SD","SK","DK","SDK")


def structural(xy,time):
    shoulder=xy[:,:2].mean(1)
    span=np.linalg.norm(xy[:,0]-xy[:,1],axis=-1)
    span=np.where(span>=4,span,np.nan)
    normalized=(xy-shoulder[:,None,:])/span[:,None,None]
    delta=np.full_like(normalized,np.nan)
    delta[1:]=np.diff(normalized,axis=0)/np.diff(time)[:,None,None]
    upper=normalized[:,2:4]-normalized[:,:2]
    lower=normalized[:,4:6]-normalized[:,2:4]
    lengths=np.linalg.norm(upper,axis=-1)*np.linalg.norm(lower,axis=-1)
    cosine=(upper*lower).sum(-1)/np.where(lengths>1e-6,lengths,np.nan)
    valid=np.isfinite(normalized).all(-1)
    return np.nan_to_num(np.column_stack((normalized.reshape(len(xy),-1),
                                         delta.reshape(len(xy),-1),cosine,valid))).astype(np.float32)


def streams(variant, crops):
    ids,time,xy,_=variant
    spatial=[]
    motion=[]
    previous=None
    for i,frame in enumerate(ids):
        rgb=crops[int(frame)]
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        color=cv2.resize(rgb,(8,8),interpolation=cv2.INTER_AREA).astype(np.float32)/255.
        edge=np.abs(cv2.Laplacian(gray,cv2.CV_32F))
        edge=cv2.resize(edge,(8,8),interpolation=cv2.INTER_AREA).ravel()/255.
        spatial.append(np.r_[color.ravel(),edge])
        if previous is None or time[i]-time[i-1]>.8:
            motion.append(np.zeros(4*4*5,dtype=np.float32))
        else:
            motion.append(motion_grid(previous,gray,time[i]-time[i-1]))
        previous=gray
    return {"S":np.stack(spatial),"D":np.stack(motion),"K":structural(xy,time)}


def merge_candidates(rows):
    result={}
    for name in FOCUS:
        intervals=[]
        for row in sorted((r for r in rows if r["label"]==name),key=lambda r:r["start"]):
            start,end=float(row["start"]),float(row["end"])
            if not math.isfinite(start) or not math.isfinite(end) or start>=end:
                raise ValueError(f"Invalid interval for {name}")
            if intervals and start<=intervals[-1][1]+1e-7:
                intervals[-1]=(intervals[-1][0],max(end,intervals[-1][1]))
            else:
                intervals.append((start,end))
        result[name]=intervals
    return result


def windows(clip,variants,features,segments):
    """Freeze all labels at 15 Hz before looking at any model prediction."""
    start=max(variants[rate][1][0] for rate in RATES)
    stop=min(variants[rate][1][-1] for rate in RATES)
    rows=[]
    for left in np.arange(math.ceil(start*2)/2,stop-2.+1e-8,1.):
        right=left+2.
        slices={}
        for rate in RATES:
            clock=variants[rate][1]
            first,last=np.searchsorted(clock,[left,right],side="left")
            if last-first<2 or np.diff(clock[first:last]).max()>.8:
                break
            slices[rate]={key:x[first:last] for key,x in features[rate].items()}
        if len(slices)!=len(RATES):
            continue
        target=np.array([
            any(min(right,end)-max(left,start)>=.055 for start,end in segments[name])
            for name in FOCUS
        ],dtype=np.float32)
        rows.append(dict(clip=clip,group=CLIPS[clip],start=float(left),end=float(right),target=target,streams=slices))
    return rows


def tensor(rows,rate,view,stats,device):
    values=[np.concatenate([row["streams"][rate][key] for key in view],axis=1) for row in rows]
    if stats is None:
        fit=np.concatenate(values)
        stats=(fit.mean(0),np.maximum(.03,fit.std(0)))
    lengths=np.array([len(x) for x in values])
    data=np.zeros((len(rows),int(lengths.max()),values[0].shape[1]),dtype=np.float32)
    for i,x in enumerate(values):
        data[i,:len(x)]=(x-stats[0])/stats[1]
    output=[torch.as_tensor(a,device=device) for a in (data,lengths,np.stack([r["target"] for r in rows]))]
    return (*output,stats)


class ActionField(nn.Module):
    def __init__(self,dims,classes):
        super().__init__()
        self.project=nn.Sequential(nn.Linear(dims,48),nn.LayerNorm(48),nn.SiLU())
        self.temporal=nn.GRU(48,48,batch_first=True)
        self.head=nn.Linear(48,classes)

    def forward(self,x,length):
        hidden,_=self.temporal(self.project(x))
        return self.head(hidden[torch.arange(len(x),device=x.device),length-1])


def scores(actual,probabilities,learnable):
    predictions=probabilities>=.5
    report={}
    for j,label in enumerate(FOCUS):
        truth=actual[:,j]>0
        hit=int((predictions[:,j]&truth).sum())
        fp=int((predictions[:,j]&~truth).sum())
        fn=int((~predictions[:,j]&truth).sum())
        report[label]=dict(support=int(truth.sum()),predict_count=int(predictions[:,j].sum()),
                           precision=hit/(hit+fp) if hit+fp else None,recall=hit/(hit+fn) if hit+fn else None,
                           f1=2*hit/(2*hit+fp+fn) if truth.any() and learnable[j] else None,
                           both_pos_and_neg_in_training=bool(learnable[j]))
    observed=[r["f1"] for r in report.values() if r["f1"] is not None]
    return dict(macro_f1=float(np.mean(observed)) if observed else None,defined_classes=len(observed),by_label=report)


def experiment(rows,out,device,seeds,epochs):
    """The two families are never mixed across fit and evaluation in each fold."""
    results=[]
    demo=[]
    schedule=[(rate,view) for rate in RATES for view in ("K","D","DK")]
    schedule.extend((15,view) for view in VIEWS if view not in ("K","D","DK"))
    for held in sorted(set(CLIPS.values())):
        training=[r for r in rows if r["group"]!=held]
        testing=[r for r in rows if r["group"]==held]
        if not training or not testing:
            raise ValueError(f"No shared windows for fold {held}")
        for rate,view in schedule:
            train,n,y,stats=tensor(training,rate,view,None,device)
            test,m,z,_=tensor(testing,rate,view,stats,device)
            learnable=(y.sum(0)>0)&(y.sum(0)<len(y))
            if not learnable.any():
                raise ValueError(f"No supported action classes in training fold {held}")
            for seed in seeds:
                torch.manual_seed(seed)
                rng=np.random.default_rng(seed)
                model=ActionField(train.shape[-1],len(FOCUS)).to(device)
                optimizer=torch.optim.AdamW(model.parameters(),lr=.002)
                for _ in range(epochs):
                    ids=rng.permutation(len(train))
                    for start in range(0,len(train),32):
                        idx=torch.as_tensor(ids[start:start+32],device=device)
                        loss=nn.functional.binary_cross_entropy_with_logits(
                            model(train[idx],n[idx])[:,learnable],y[idx][:,learnable])
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                model.eval()
                with torch.no_grad():
                    probability=model(test,m).sigmoid()
                    probability[:,~learnable]=0
                metrics=scores(z.cpu().numpy(),probability.cpu().numpy(),learnable.cpu().numpy())
                tag=f"{held}_{rate}hz_{view}_seed{seed}"
                torch.save(dict(state=model.state_dict(),normalization_mean=torch.from_numpy(stats[0]),
                                normalization_scale=torch.from_numpy(stats[1]),labels=FOCUS),out/(tag+".pt"))
                results.append(dict(held_family=held,rate=rate,view=view,seed=seed,epochs=epochs,
                                    train_windows=len(train),test_windows=len(test),train_positive=y.sum(0).cpu().tolist(),
                                    metric="agreement with frozen 15Hz action candidates",
                                    **metrics))
                if (rate,view,seed)==(15,"DK",seeds[0]):
                    for row,values in zip(testing,probability.cpu().numpy()):
                        demo.append(dict(clip=row["clip"],start=row["start"],end=row["end"],
                                         scores={label:float(value) for label,value in zip(FOCUS,values)}))
                print(tag,metrics["macro_f1"],flush=True)
    return results,demo
