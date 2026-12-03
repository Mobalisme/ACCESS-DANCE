"""Same six decoded time stamps per real segment, evaluated against RTMPose pseudo-labels."""
import argparse
from pathlib import Path
import numpy as np
import torch
from common import (STUDY, save_csv, setup, read_csv)
from evidence import load_body


def run(body,out):
    setup()
    actions={"Forward Reach","Side Reach","Arm Cross","Clap","Arm Wave"}
    archive=STUDY/"action";rows=read_csv(archive/"split.csv");metrics=[]
    with np.load(archive/"inputs.npz") as inp,np.load(archive/"poses_2d.npz") as pose:
        clocks=pose["clocks"];ids=np.searchsorted(inp["ids"],clocks)
        np.testing.assert_array_equal(inp["ids"][ids],clocks)
        rgb=torch.tensor(inp["rgb"][ids]).permute(0,1,4,2,3).float()/255
        aff=inp["affines"][ids];teacher=pose["rtmpose"]
    for seed in (416,417):
        for mode in ("assembly","tracked","temporal"):
            m=load_body(body/f"{mode}_{seed}.pt")
            with torch.inference_mode():
                for i,row in enumerate(rows):
                    if row["split"]!="test" or row["action"] not in actions:continue
                    clip=rgb[i]
                    result=m(clip,torch.cat((clip[:1],clip[:-1])))
                    xy=((result["xy"].numpy()+1)*63.5)@aff[i,:,:,:2].transpose(0,2,1)+aff[i,:,None,:,2]
                    for post in ("frame","ema"):
                        p=xy.copy()
                        if post=="ema":
                            for f in range(1,len(p)):p[f]=.5*(p[f-1]+p[f])
                        dt=np.diff(clocks[i]);valid=dt>0
                        dv=np.diff(p,axis=0)[valid]/dt[valid,None,None]
                        ref=np.diff(teacher[i],axis=0)[valid]/dt[valid,None,None]
                        metrics.append(dict(model=mode,seed=seed,readout=post,action=row["action"],
                            segment=row["segment"],group=row["group"],reference="rtmpose_pseudo",
                            mean_px=np.linalg.norm(p-teacher[i],axis=-1).mean(),
                            speed_px_per_frame=np.linalg.norm(dv,axis=-1).mean(),
                            reference_speed=np.linalg.norm(ref,axis=-1).mean(),
                            velocity_error=np.linalg.norm(dv-ref,axis=-1).mean()))
    out.mkdir(parents=True,exist_ok=False);save_csv(out/"real_motion.csv",metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("body",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.body,a.out)
