"""Export per-particle evidence, short-sequence tracks and synthetic camera-ray metrics."""
import argparse
from PIL import ImageDraw
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from common import (save_csv, setup, image, heat, points, panel)
from assembly import BodyParticles
from train_body import data, evaluate

PALETTE=np.asarray([[30,33,43],[215,178,98],[62,183,230],[242,116,130],
                    [48,121,214],[200,60,115],[118,237,239],[255,183,196]],np.uint8)


def load_body(path):
    ck=torch.load(path,weights_only=True)
    m=BodyParticles(ck["mode"]);m.load_state_dict(ck["state"]);return m.eval()


def tile(rgb,m,r):
    im=image(rgb)
    pos=(m.pos.numpy()+1)*63.5
    moved=(r["position"][0].numpy()+1)*63.5
    part=r["part"][0].numpy()
    feat=r["tokens"][0,:,:24].square().mean(-1).sqrt().reshape(16,16)
    initial=im.copy();points(initial,pos,"white",1)
    semantic=Image.fromarray((part@PALETTE).astype(np.uint8).reshape(16,16,3))
    forces=im.copy();draw=ImageDraw.Draw(forces)
    for a,b in zip(pos,moved): draw.line((tuple(a),tuple(a+6*(b-a))),fill="orange")
    edges=im.copy();draw=ImageDraw.Draw(edges)
    for a,b,v in zip(m.src,m.dst,r["relation"][0].numpy()):
        c=(int(255*abs(v)),40,70) if v<0 else (15,int(230*v),100)
        draw.line((tuple(moved[a]),tuple(moved[b])),fill=c)
    cent=im.copy()
    for p,c in zip((r["centroids"][0].numpy()[1:]+1)*63.5,PALETTE[1:]):points(cent,p,tuple(c),4)
    pose=im.copy();joint=(r["xy"][0].numpy()+1)*63.5
    for i,j in ((0,1),(0,2),(1,3),(2,4),(3,5),(0,6),(1,7)):
        ImageDraw.Draw(pose).line((tuple(joint[i]),tuple(joint[j])),fill="white",width=2)
    points(pose,joint,"orange",2)
    flow=im.copy()
    for end,vel in zip(moved,r["velocity"][0].numpy()*63.5):
        ImageDraw.Draw(flow).line((tuple(end-vel*3),tuple(end)),fill="cyan")
    return [("RGB",im),("Encoder RMS",heat(feat)),("256 starting sites",initial),("Part probabilities",semantic),
            ("Bond displacement x6",forces),("Bond +/- strength",edges),("Part centroids",cent),
            ("Final joint coordinates",pose),("Inter-frame motion x3",flow)]


def run(body,synthetic,out):
    setup();out.mkdir(parents=True,exist_ok=False)
    d=data(synthetic);idx=np.flatnonzero(d["actor"]>=5)
    m=load_body(body/"temporal_416.pt")
    si=idx[(d["act"][idx]==2)&(d["step"][idx]==3)][0]
    with torch.no_grad():
        scene=m(d["rgb"][si:si+1],d["rgb"][si-1:si])
        panel(tile(d["rgb"][si],m,scene),out/"synthetic_trace.png",cols=3)
        frames=np.flatnonzero((d["actor"]==5)&(d["act"]==2))
        per=evaluate(m,d,frames)
        np.savez_compressed(out/"sequence_trace.npz",frames=frames,rgb=d["rgb"][frames].numpy(),start=m.pos.numpy(),
                        src=m.src.numpy(),dst=m.dst.numpy(),gt_membership=d["part"][frames].numpy(),
                        **{k:t.numpy() for k,t in per.items()})
        actor=d["actor"][idx]
        zref=np.load(synthetic)["xyz"][idx]
        metrics=[]
        for mode in ("assembly","temporal"):
            for seed in (416,417):
                b=load_body(body/f"{mode}_{seed}.pt")
                r=evaluate(b,d,idx);posterior=r["mass"]@r["depth"]
                z=(posterior@b.z_bins).numpy()
                xy=(r["xy"].numpy()+1)*63.5
                camera_xy=(xy-[63.5,61.5])/(76+actor[:,None,None]*1.1)
                w=d["w"][idx].numpy().astype(bool)
                xyz=np.concatenate([camera_xy,z[...,None]],-1)
                metrics.append(dict(model=mode,seed=seed,visible=w.sum(),
                    surface_readout_joint_z_mae_m=np.abs(z-zref[...,2])[w].mean(),
                    surface_readout_mpjpe_m=np.linalg.norm(xyz-zref,axis=-1)[w].mean()))
                if mode=="assembly" and seed==416:
                    np.savez_compressed(out/"synthetic_rays.npz",frames=idx,depth_hypotheses_m=b.z_bins.numpy(),
                        joint_depth_probability=posterior.numpy(),camera_xy=camera_xy,
                        gt_camera_xyz=zref,visible=w)
        save_csv(out/"synthetic_3d.csv",metrics)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("body","synthetic","out"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.body,a.synthetic,a.out)
