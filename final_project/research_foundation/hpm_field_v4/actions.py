"""Propose multilabel motion intervals and diverse optional review instants.
Run against V4's pseudo/ folder (2 Hz). All times are recording seconds.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from prepare import JOINTS

FOCUS=("Forward Reach","Side Reach","Arm Cross","Clap","Elbow Flex","Elbow Extend",
       "Arm Circle","Arm Wave","Torso Twist")


def angle(u,v):
    lengths=np.linalg.norm(u,axis=-1)*np.linalg.norm(v,axis=-1)
    return np.degrees(np.arccos(np.clip((u*v).sum(-1)/np.where(lengths>.1,lengths,np.nan),-1,1)))


def detect(xy,seconds,*,dense=False):
    if len(seconds)!=len(xy) or not np.isfinite(seconds).all() or (np.diff(seconds)<=0).any():
        raise ValueError("Action analysis requires aligned, increasing presentation timestamps")
    s,e,w=xy[:,0:2],xy[:,2:4],xy[:,4:6]
    span=np.linalg.norm(s[:,0]-s[:,1],axis=-1)
    span=np.where(span>=4,span,np.nan)
    mid=s.mean(1)
    a,b=(s-e),(w-e)
    angles=angle(a,b)
    gap=np.linalg.norm(w[:,0]-w[:,1],axis=1)/span
    reach=(w-s)/span[:,None,None]
    candidates=[]
    flags={name:np.zeros(len(xy),dtype=bool) for name in FOCUS}
    for i in range(1,len(xy)-1):
        min_step=.02 if dense else .15
        if not (min_step<=seconds[i]-seconds[i-1]<=.8 and min_step<=seconds[i+1]-seconds[i]<=.8):continue
        before,after=i-1,i+1
        if dense:
            before=int(np.searchsorted(seconds,seconds[i]-.12,side="right"))-1
            after=int(np.searchsorted(seconds,seconds[i]+.12))
            if before<0 or after>=len(seconds) or max(seconds[i]-seconds[before],seconds[after]-seconds[i])>.8:
                continue
        flags["Arm Cross"][i]=(w[i,0,0]-w[i,1,0])*(s[i,0,0]-s[i,1,0])<-.06*span[i]**2
        flags["Clap"][i]=gap[i]<.45 and min(gap[before],gap[after])-gap[i]>.22
        flags["Side Reach"][i]=((np.abs(reach[i,:,0])>.95)&(angles[i]>125)&(np.abs(reach[i,:,1])<.7)).any()
        angular_speed=(angles[after]-angles[before])/(seconds[after]-seconds[before])
        flags["Elbow Flex"][i]=(angular_speed < -30).any()
        flags["Elbow Extend"][i]=(angular_speed > 30).any()
        # Foreshortening can arise from many 3D poses. Use this only for review.
        segment=np.linalg.norm(b[i],axis=-1)/span[i]
        flags["Forward Reach"][i]=((segment<.4)&(np.abs(reach[i,:,0])<.55)&(angles[i]>125)).any()
        if dense:
            history=np.searchsorted(seconds,seconds[i]-np.array([1.5,1.,.5,0.]))
        else:
            history=np.arange(i-3,i+1)
        if (history[0]>=0 and len(set(history))==4
                and 1.0<=seconds[i]-seconds[history[0]]<=1.9
                and np.diff(seconds[history]).max()<=.8):
            points=w[history]-mid[history,None,:]
            motion=np.diff(points,axis=0)
            turns=angle(motion[:-1],motion[1:])
            cross=motion[:-1,:,0]*motion[1:,:,1]-motion[:-1,:,1]*motion[1:,:,0]
            travel=np.linalg.norm(motion,axis=-1).sum(0)/span[i]
            flags["Arm Circle"][i]=((turns.sum(0)>95)&(cross[0]*cross[1]>0)&(travel>1.25)).any()
            flags["Arm Wave"][i]=((cross[0]*cross[1]<0)&(turns.sum(0)>100)&(travel>1.)).any()
            hips=xy[history,6:8].mean(1)
            shift=(mid[history,0]-hips[:,0])/span[history]
            flags["Torso Twist"][i]=(np.isfinite(shift).all() and np.ptp(shift)>.32 and
                                     np.ptp(span[history])/span[i]>.18)
    for label,mask in flags.items():
        start=None
        for i,flag in enumerate([*mask,False]):
            if start is not None and (not flag or seconds[i]-seconds[i-1]>.8):
                last=i-1
                if i<len(seconds) and seconds[i]-seconds[last]<=.8:
                    half_interval=(seconds[i]-seconds[last])/2
                else:
                    half_interval=min(.4,(seconds[last]-seconds[last-1])/2) if last else 0.
                candidates.append(dict(label=label,start=float(seconds[start]),end=float(seconds[last]+half_interval),
                                       state="auto_candidate",evidence="2d_kinematics",human_reviewed=False))
                start=None
            if flag and start is None:start=i
    return sorted(candidates,key=lambda row:(row["start"],row["label"]))


def review_times(xy,seconds,candidates,*,dense=False):
    missing=(~np.isfinite(xy[:,2:6]).all(-1)).sum(1)
    steps=np.diff(seconds,prepend=seconds[0])
    elapsed=np.where((steps>=(.02 if dense else .15))&(steps<=.8),steps,np.nan)
    speed=np.linalg.norm(np.diff(xy[:,4:6],axis=0,prepend=xy[:1,4:6]),axis=-1)/elapsed[:,None]
    speed=np.max(np.nan_to_num(speed),axis=1)
    selected=[]
    def offer(i,reason):
        t=float(seconds[i])
        if all(abs(t-row["time"])>=2 for row in selected):
            selected.append(dict(time=t,reason=reason))
    for label in ("Arm Cross","Forward Reach","Elbow Flex","Clap"):
        first=next((row for row in candidates if row["label"]==label),None)
        if first:offer(np.abs(seconds-first["start"]).argmin(),label+" candidate")
    for values,reason in ((missing,"uncertain joints"),(speed,"fast wrists")):
        if values.max()>0:offer(np.argmax(values),reason)
    for i in np.linspace(0,len(xy)-1,24,dtype=int):
        if len(selected)>=8:break
        offer(i,"time coverage")
    return sorted(selected,key=lambda row:row["time"])


def run(folder):
    paths=sorted(folder.glob("*.npz"))
    if not paths:raise ValueError("No V4 pseudo-label archives")
    report={}
    for path in paths:
        with np.load(path) as z:
            rows=detect(z["xy"],z["seconds"])
            report[path.stem]={"segments":rows,"frames":review_times(z["xy"],z["seconds"],rows)}
    with (folder/"action_review.json").open("x",encoding="utf8") as f:json.dump(report,f,indent=2)
    with (folder/"action_candidates.csv").open("x",newline="",encoding="utf8") as f:
        writer=csv.writer(f);writer.writerow(("clip","start_s","end_s","label","state"))
        for clip,item in report.items():
            writer.writerows((clip,r["start"],r["end"],r["label"],r["state"]) for r in item["segments"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path)
    run(p.parse_args().folder)
