"""Test the relative pivot with known synthetic joints and on held video tracks."""
import csv
import math

import cv2
import numpy as np

from dynamic import particles, relative_pivot


def point_to_segment(points,a,b):
    direction=b-a
    offset=np.clip((points-a)@direction/max(float(direction@direction),1e-8),0.,1.)
    return np.linalg.norm(points-a-offset[:,None]*direction,axis=1)


def clip_pivots(clip,variant,frames,writer):
    ids,time,xy,_=variant
    for i in range(1,len(time)):
        previous=int(np.searchsorted(time,time[i]-.24,side="right"))-1
        if previous<0 or time[i]-time[previous]>.4:
            continue
        before=cv2.cvtColor(frames[int(ids[previous])],cv2.COLOR_RGB2GRAY)
        after=cv2.cvtColor(frames[int(ids[i])],cv2.COLOR_RGB2GRAY)
        sites=np.array([(x,y) for y in range(10,119,5) for x in range(10,119,5)],dtype=np.float32)
        x,y,confidence=particles(before,after,sites)
        for side in range(2):
            shoulder,elbow,wrist=xy[previous,[side,side+2,side+4]]
            teacher=xy[i,side+2]
            if not np.isfinite([shoulder,elbow,wrist,teacher]).all():
                continue
            proximal=point_to_segment(x,shoulder,elbow)
            distal=point_to_segment(x,elbow,wrist)
            membership=np.where(proximal<distal,0,1)
            reliability=confidence*(np.minimum(proximal,distal)<7)* (np.abs(proximal-distal)>2)
            pivot=relative_pivot(x,y,membership,reliability)
            base=float(np.linalg.norm(elbow-teacher))
            pred="" if pivot is None else float(np.linalg.norm(np.array([pivot.x,pivot.y])-teacher))
            writer.writerow([clip,ids[previous],ids[i],time[i]-time[previous],("left","right")[side],
                             int((reliability>0).sum()),base,pred,
                             "" if pivot is None else pivot.x,"" if pivot is None else pivot.y,
                             "" if pivot is None else pivot.rotation_difference,
                             "" if pivot is None else pivot.rigid_residual_px])


def synthetic():
    metrics=[]
    for seed in (416,417,418):
        rng=np.random.default_rng(seed)
        for scenario in ("clean","outliers","low_rotation"):
            errors={False:[],True:[]}
            for _ in range(300):
                prior=rng.uniform(50,75,2)
                truth=prior+rng.uniform(-9,9,2)
                base=rng.uniform(-.3,.3)
                rel=.015 if scenario=="low_rotation" else rng.choice([-1,1])*rng.uniform(.2,.85)
                start=np.vstack([rng.uniform([8,-5],[28,5],(24,2)),rng.uniform([-28,-5],[-8,5],(24,2))])
                end=np.zeros_like(start)
                for group,part in enumerate((slice(0,24),slice(24,48))):
                    angle=base+group*rel
                    cos,sin=math.cos(angle),math.sin(angle)
                    end[part]=start[part]@np.array([[cos,sin],[-sin,cos]])+truth
                end+=rng.uniform(-.55,.55,end.shape)
                if scenario=="outliers":
                    wrong=rng.random(len(end))<.25
                    end[wrong]+=rng.uniform(-14,14,end[wrong].shape)
                for robust in errors:
                    pivot=relative_pivot(start+prior,end,np.repeat([0,1],24),np.ones(48),robust=robust)
                    if pivot:
                        errors[robust].append(float(np.linalg.norm([pivot.x-truth[0],pivot.y-truth[1]])))
            for robust,values in errors.items():
                metrics.append(dict(seed=seed,scenario=scenario,robust=robust,coverage=len(values)/300,
                                    mean_px=float(np.mean(values)) if values else None))
    return metrics


def open_csv(path,stack):
    stream=stack.enter_context(path.open("x",newline="",encoding="utf8"))
    writer=csv.writer(stream)
    writer.writerow(("clip","previous_frame","frame","seconds_elapsed","elbow","tracked_part_sites",
                     "carry_forward_to_mp_crop_px","dynamic_to_mp_crop_px","pivot_x_crop","pivot_y_crop",
                     "relative_rotation_rad","rigid_residual_crop_px"))
    return writer
