"""Counterfactual readouts of frozen V1 weights. All errors are original pixels."""
import argparse
import math
from collections import defaultdict

import torch.nn.functional as F
from pathlib import Path
import numpy as np
import torch
from common import (V1, objective, save_csv, JOINTS, KINDS, setup, real, read_csv, checkpoint, 
                    image, heat, points, panel)
from field import transfer_mass


def stages(model, rgb):
    f=model.encoder(F.avg_pool2d(rgb,2))
    logits=model.local(f)+F.interpolate(model.context(f).reshape(len(f),8,8,8),
                                         size=f.shape[-2:],mode="bilinear",align_corners=True)
    v=F.grid_sample(logits,model.centers.expand(len(f),1,-1,-1),align_corners=True,
                    padding_mode="border").squeeze(2)
    p=v.softmax(-1)
    a=model.centers.expand(*p.shape,2)
    yield "grid",a,p,f
    if model.kind in ("particle","molecular","continuous"):
        diff=v[...,model.neighbors]-v.unsqueeze(-1)
        offsets=model.centers[model.neighbors]-model.centers[:,None]
        a=a+.5*(diff.masked_fill(~model.mask,-torch.inf).softmax(-1)[...,None]*offsets).sum(-2)
        yield "drift",a,p,f
    if model.kind in ("molecular","continuous"):
        p=transfer_mass(p,model.bond_energy(a,p),model.neighbors,model.mask)
        yield "bond",a,p,f
    if model.kind=="continuous":
        slope=((diff.tanh()[...,None]*offsets*model.mask[...,None]).sum(-2)/.24).tanh()
        a=a+(1-a.abs()).clamp(0,.125)*slope/3
        yield "cell",a,p,f


def run(out):
    setup()
    rows,data=real()
    out.mkdir(parents=True,exist_ok=False)
    detail,losses,geometry=[],[],[]
    rgb,gt,w=data["pilot"]
    for kind in KINDS:
        for seed in (416,417,418):
            m,s=checkpoint(kind,seed)
            with torch.no_grad():
                for split in ("train","validation"):
                    x,y,wt=data[split]
                    losses.append(dict(model=kind,seed=seed,split=split,epoch=s["epoch"],
                                       objective=float(objective(m(x),y,wt))))
                material=list(stages(m,rgb))
                xy,p,a=m(rgb)
                torch.testing.assert_close(a,material[-1][1])
                torch.testing.assert_close(p,material[-1][2])
                if seed==416:
                    center=m.centers.numpy()*63.5+63.5
                    pitch=(m.centers[m.neighbors[:,0]]-m.centers).norm(dim=-1).median().item()*63.5
                    geometry.append(dict(model=kind,pitch_crop_px=pitch,mean_degree=m.mask.float().sum(-1).mean().item(),
                                         min_x=center[:,0].min(),max_x=center[:,0].max(),min_y=center[:,1].min(),max_y=center[:,1].max()))
                for stage,atoms,mass,f in material:
                    for i,r in enumerate(rows["pilot"]):
                        aff=torch.tensor(r["source_from_input"],dtype=torch.float)
                        for j in torch.where(w[i]>0)[0].tolist():
                            pos=atoms[i,j]
                            prob=mass[i,j]
                            delta=(pos-gt[i,j])*63.5 @ aff[:,:2].T
                            err=delta.norm(dim=-1)
                            mean=(prob[:,None]*pos).sum(0)
                            distance=(mean-pos).norm(dim=-1)
                            peak=int(prob.argmax())
                            # Two distinct graph-local maxima, at least two pitches apart.
                            peaks=(prob[:,None]>=prob[m.neighbors]).logical_or(~m.mask).all(1)
                            separation=(pos-pos[peak]).norm(dim=-1)
                            pitch_n=(m.centers[m.neighbors[peak,0]]-m.centers[peak]).norm()
                            alternatives=torch.where(peaks & (separation>2*pitch_n) & (prob>=.25*prob[peak]))[0]
                            nearest=int(distance.argmin())
                            e=float((prob@delta).norm())
                            second=int(alternatives[prob[alternatives].argmax()]) if len(alternatives) else peak
                            valley=bool(len(alternatives) and prob[nearest]<.5*min(prob[peak],prob[second])
                                        and e>min(err[peak],err[second]))
                            detail.append(dict(model=kind,seed=seed,stage=stage,frame=r["frame"],joint=JOINTS[j],
                                expectation_px=e,peak_px=float(err[peak]),oracle_all_px=float(err.min()),
                                oracle_top5_px=float(err[prob.topk(5).indices].min()),mass_20px=float(prob[err<=20].sum()),
                                effective_sites=float((-(prob*prob.clamp_min(1e-12).log()).sum()).exp()),
                                peak_mass=float(prob[peak]),two_peaks=int(len(alternatives)>0),mean_in_valley=int(valley)))
                # Linear probe, fitted only on training pixels. Channel-mean baseline
                # and sample-and-hold 16x16 RGB distinguish color vs texture loss.
                if seed==416:
                    def probe_batch(x):
                        ff=m.encoder(F.avg_pool2d(x,2)).permute(0,2,3,1).reshape(-1,24)
                        return torch.cat([ff,torch.ones(len(ff),1)],1)
                    def patches(x):
                        return F.unfold(x,8,stride=8).transpose(1,2).reshape(-1,192)
                    z=probe_batch(data["train"][0]); target=patches(data["train"][0])
                    coef=torch.linalg.solve(z.T@z+torch.eye(25),z.T@target)
                    x=data["validation"][0]; y=patches(x)
                    geom=geometry[-1]
                    geom["feature_linear_rgb_rmse"]=float(((probe_batch(x)@coef-y).square().mean()).sqrt())
                    for side in (64,16):
                        down=F.adaptive_avg_pool2d(x,side)
                        rec=F.interpolate(down,size=(128,128),mode="nearest")
                        geom[f"rgb_{side}_rmse"]=float((x-rec).square().mean().sqrt())
                    # Same visible wrist frame/joint for all five figures.
                    ii,jj=next((ii,jj) for ii in range(len(w)) for jj in (4,5) if w[ii,jj]>0)
                    board=[("RGB",image(rgb[ii])),("encoder channel RMS",heat(f[ii].square().mean(0).sqrt()))]
                    for st,aa,pp,_ in material:
                        im=image(rgb[ii])
                        p0=pp[ii,jj]; loc=(aa[ii,jj]+1)*63.5
                        points(im,loc[p0.topk(5).indices],"cyan",2)
                        points(im,loc[p0.argmax()],"yellow",3)
                        points(im,p0@loc,"magenta",3)
                        points(im,(gt[ii,jj]+1)*63.5,"lime",4)
                        board.append((st+" top5/max/mean/GT",im))
                    panel(board,out/(kind+".png"),cols=3)
                    np.savez_compressed(out/(kind+"_maps.npz"),features=f.numpy(),
                        rgb=rgb.numpy(),frames=[r["frame"] for r in rows["pilot"]],
                        **{st+"_xy":aa.numpy() for st,aa,_,_ in material},
                        **{st+"_mass":pp.numpy() for st,_,pp,_ in material})
    save_csv(out/"candidates.csv",detail)
    save_csv(out/"checkpoint_losses.csv",losses)
    save_csv(out/"geometry_features.csv",geometry)
    epochs=[]
    for k in KINDS:
        for s in (416,417,418):
            for r in read_csv(V1/"runs/pilot_v1"/f"{k}_{s}_history.csv"):
                epochs.append(dict(model=k,seed=s,**r))
    save_csv(out/"epoch_curves.csv",epochs)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
