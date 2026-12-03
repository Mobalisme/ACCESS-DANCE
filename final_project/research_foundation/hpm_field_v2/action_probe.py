"""Frozen HPM-Net input probes with identical clip split, classifier and label dictionary."""
import argparse
from pathlib import Path
import numpy as np
import torch
from common import (PROJECT, STUDY, save_csv, setup, read_csv, points)
from evidence import load_body


def pose_paths(points):
    root=points[:,:,6:8].mean(2,keepdims=True)
    width=np.linalg.norm(points[:,:,0]-points[:,:,1],axis=-1).mean(1).clip(5)
    p=(points-root)/width[:,None,None,None]
    upper=p[:,:,2:4]-p[:,:,:2];fore=p[:,:,4:6]-p[:,:,2:4]
    def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-7)
    u,v=unit(upper),unit(fore)
    geometry=np.concatenate([u.reshape(*u.shape[:2],-1),v.reshape(*u.shape[:2],-1),
                            (-u*v).sum(-1),np.linalg.norm(p[:,:,4:6]-p[:,:,:2],axis=-1)],-1)
    return p.reshape(*p.shape[:2],-1),geometry


def describe(series,clocks):
    dt=np.maximum(1,np.diff(clocks,axis=1))[...,None]
    motion=np.diff(series,axis=1)/dt
    return np.concatenate((series.mean(1),series.std(1),motion.mean(1),motion.std(1)),axis=-1)


def run(weights,out):
    setup();action=STUDY/"action";rows=read_csv(action/"split.csv")
    dictionary=read_csv(PROJECT/"access_dance_final/annotations/label_definitions.csv")
    labels={r["action_name"]:int(r["action_id"]) for r in dictionary}
    assert len(labels)==30
    m=load_body(weights)
    with np.load(action/"poses_2d.npz") as poses,np.load(action/"inputs.npz") as inputs:
        clocks=poses["clocks"];idx=np.searchsorted(inputs["ids"],clocks)
        np.testing.assert_array_equal(inputs["ids"][idx],clocks)
        rgb=torch.from_numpy(inputs["rgb"][idx]).permute(0,1,4,2,3).float()/255
        p1,geom=pose_paths(poses["rtmpose"])
        mp,_=pose_paths(poses["mediapipe_archive"])
    segs={r["segment_id"]:r for r in read_csv(PROJECT/"research_foundation/motion_labels_v3/segments.csv")}
    for row,ids in zip(rows,clocks,strict=True):
        s=segs[row["segment"]]
        if not (int(s["start_frame"])<=ids.min()<=ids.max()<int(s["stop_frame_exclusive"])):raise ValueError(row)
    with torch.no_grad():
        p2=[]
        for clip in rgb:
            r=m(clip,torch.cat((clip[:1],clip[:-1])))
            # Precision-weighted body part positions and graph summaries on each side.
            membership=r["part"][:,m.src]*r["part"][:,m.dst]
            bond=(membership*r["relation"][...,None]).sum(1)/membership.sum(1).clamp_min(1e-7)
            p2.append(torch.cat((r["centroids"].flatten(1),r["part"].mean(1),bond),-1).numpy())
    paths=dict(joints=p1,particles=np.stack(p2),geometry=geom,mediapipe=mp)
    train=np.array([r["split"]=="train" for r in rows]);test=~train
    assert {r["group"] for r in rows if r["split"]=="train"}.isdisjoint(r["group"] for r in rows if r["split"]=="test")
    y=np.array([labels[r["action"]] for r in rows]);onehot=np.eye(30)[y[train]]
    # Normalize each feature block on training clips and match block dimensional scales.
    for k,x in paths.items():
        f=describe(x,clocks)
        paths[k]=(f-f[train].mean(0))/f[train].std(0).clip(.001)/np.sqrt(f.shape[1])
    out.mkdir(parents=True,exist_ok=False);metrics=[];predictions=[];classes=[]
    for names in (["joints"],["mediapipe"],["particles"],["geometry"],["joints","particles"],["joints","particles","geometry"]):
        name="+".join(names);x=np.concatenate([paths[k] for k in names],1)/np.sqrt(len(names))
        gram=x[train]@x[train].T
        weights=np.linalg.solve(gram+np.eye(train.sum()),onehot-onehot.mean(0))
        scores=x[test]@x[train].T@weights+onehot.mean(0)
        present=np.unique(y[train]);pred=present[scores[:,present].argmax(1)]
        for r,true,pr in zip(np.array(rows)[test],y[test],pred):
            predictions.append(dict(path=name,segment=r["segment"],truth=true,predicted=pr))
        metrics.append(dict(path=name,train=train.sum(),test=test.sum(),hits=(pred==y[test]).sum()))
        for label,i in labels.items():
            sel=y[test]==i
            classes.append(dict(path=name,action=label,label=i,train_support=(y[train]==i).sum(),
                                test_support=sel.sum(),hits=(pred[sel]==i).sum()))
    save_csv(out/"results.csv",metrics);save_csv(out/"predictions.csv",predictions);save_csv(out/"class_support.csv",classes)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("weights",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.weights,a.out)
