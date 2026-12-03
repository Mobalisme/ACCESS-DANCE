"""Paired replacement of teacher coordinates and removal of high spatial frequencies."""
import argparse
import torch.nn.functional as F
import json
from pathlib import Path
import numpy as np
import torch
from common import (PROJECT, in_source, load_split, objective, save_csv, score_rows, summarize, 
                    FieldPose, setup, real)
from scale_study import external_errors,nested_order


def run(data_dir,out):
    setup();rs,d=real()
    doc=json.loads((data_dir/"manifest.json").read_text());ext=doc["external"]
    ex=load_split(ext,data_dir)[0]
    ix=nested_order(rs["train"])
    rgb,rtm,w=[t[ix] for t in d["train"]]
    alt=[]
    with np.load(PROJECT/"research_foundation/motion_labels_v3/reextracted_pose.npz") as z:
        where={int(f):i for i,f in enumerate(z["frames"])}
        plane=z["plane"]
    for i in ix:
        row=rs["train"][i];a=np.array(row["source_from_input"])
        src=plane[where[row["frame"]],[11,12,13,14,15,16,23,24],:2]*[1,-1]
        alt.append(((src-a[:,2])@np.linalg.inv(a[:,:2]).T)/63.5-1)
    alt=torch.tensor(np.stack(alt)).float()
    w=w*(alt.isfinite().all(-1)&(alt.abs()<=1).all(-1))
    alt=alt.nan_to_num()
    out.mkdir(parents=True,exist_ok=False);results=[];history=[]
    for name in ("rtmpose","mediapipe","rgb16"):
        def view(im):
            return F.interpolate(F.avg_pool2d(im,8),size=(128,128),mode="nearest") if name=="rgb16" else im
        x=view(rgb);target=alt if name=="mediapipe" else rtm
        for seed in (416,417,418):
            torch.manual_seed(seed);m=FieldPose("square")
            opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.001)
            gen=torch.Generator().manual_seed(seed);best=float("inf")
            draws=torch.cat([torch.randperm(len(x),generator=gen) for _ in range(2240//len(x)+1)])[:2240]
            for step,ind in enumerate(draws.reshape(140,16),1):
                m.train();loss=objective(m(x[ind]),target[ind],w[ind])
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
                if step%10==0:
                    m.eval()
                    with torch.no_grad():
                        vx,vy,vw=d["validation"];pred=m(view(vx))[0]
                        val=float(((pred-vy).norm(dim=-1)*vw).sum()/vw.sum())
                        history.append(dict(mode=name,seed=seed,step=step,val_rtm_distance=val,batch_loss=loss.item()))
                        if val<best:
                            best=val;torch.save(m.state_dict(),out/f"{name}_{seed}.pt")
            m.load_state_dict(torch.load(out/f"{name}_{seed}.pt",weights_only=True))
            with torch.no_grad():
                pp=in_source(rs["pilot"],m(view(d["pilot"][0]))[0].numpy())
                pilot=score_rows(rs["pilot"],pp,name,seed)
                ee=external_errors(ext,in_source(ext,m(view(ex))[0].numpy()))
                results.append(dict(input_or_teacher=name,seed=seed,valid_joints=int((w>0).sum()),
                    val_rtm_distance=best,pilot_px=summarize(pilot)["mean_px"],external_px=np.mean([r["error_px"] for r in ee])))
    save_csv(out/"results.csv",results);save_csv(out/"history.csv",history)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.data,a.out)
