"""Render measured densities, training curves and held-out real RGB readouts."""
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from common import (ROOT, load_split, FieldPose, JOINTS, KINDS, setup, real, read_csv, image, 
                    points, panel)
from evidence import PALETTE,load_body


def run(base,out):
    setup();out.mkdir(parents=True,exist_ok=False)
    oldrows,old=real()
    ix,j=next((i,j) for i in range(6) for j in (4,5) if old["pilot"][2][i,j]>0)
    fig,axes=plt.subplots(5,3,figsize=(9,12),layout="constrained")
    for k,ax in zip(KINDS,axes):
        with np.load(base/"audit"/(k+"_maps.npz")) as d:
            st=[n[:-3] for n in d.files if n.endswith("_xy")][-1]
            rgb=d["rgb"][ix].transpose(1,2,0);feat=d["features"][ix]
            xy=(d[st+"_xy"][ix,j]+1)*63.5;p=d[st+"_mass"][ix,j]
        ax[0].imshow(rgb);ax[0].set_ylabel(k);ax[1].imshow(np.sqrt((feat**2).mean(0)),cmap="gray")
        ax[2].imshow(rgb);ax[2].scatter(*xy.T,c=p,s=8+220*p/p.max(),cmap="inferno",alpha=.65)
        gt=(old["pilot"][1][ix,j].numpy()+1)*63.5
        for loc,marker,col in ((gt,"+","cyan"),(p@xy,"x","lime"),(xy[p.argmax()],"s","white")):
            ax[2].scatter(*loc,s=65,marker=marker,facecolors="none" if marker=="s" else col,edgecolors=col)
        for a in ax:a.set(xticks=[],yticks=[])
    for a,t in zip(axes[0],("Input RGB","Feature RMS","Mass / GT + / mean x / peak square")):a.set_title(t,fontsize=9)
    fig.suptitle(f"Frozen fields | frame {oldrows['pilot'][ix]['frame']} | {JOINTS[j]} | seed 416")
    fig.savefig(out/"heatmaps.png",dpi=130);plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    hist=read_csv(base/"audit/epoch_curves.csv");summ=read_csv(base/"scaling/results.csv")
    for k in KINDS:
        for a,metric in zip(ax,("train_loss","validation_distance")):
            values=[[float(r[metric]) for r in hist if r["model"]==k and int(r["seed"])==s] for s in (416,417,418)]
            a.plot(range(1,15),np.mean(values,0),label=k)
    for key,title in (("pilot_px","Original pilot"),("external_px","Other recording, provisional")):
        sizes=sorted({int(r["n"]) for r in summ if r["model"]=="square"})
        means=[];lo=[];hi=[]
        for n in sizes:
            a=[float(r[key]) for r in summ if r["model"]=="square" and int(r["n"])==n]
            means.append(np.mean(a));lo.append(min(a));hi.append(max(a))
        ax[2].plot(sizes,means,marker="o",label=title);ax[2].fill_between(sizes,lo,hi,alpha=.15)
    for a,title,x,y in zip(ax,("Original training objective","Held-out pseudo-label distance","Square / fixed update budget"),
                           ("Epoch","Epoch","Training frames"),("Loss","Normalized crop distance","Source-pixel error")):
        a.set(title=title,xlabel=x,ylabel=y);a.legend(fontsize=6);a.grid(alpha=.2)
    fig.savefig(out/"training_scaling.png",dpi=140);plt.close(fig)
    # Held-out real comparison with the same four frames and locked tentative references.
    doc=json.loads((base/"data_expanded/manifest.json").read_text());rows=doc["external"];x=load_split(rows,base/"data_expanded")[0]
    ref=read_csv(ROOT/"external_reference.csv")
    m=load_body(base/"adapt/assembly_416.pt");sq=FieldPose("square")
    sq.load_state_dict(torch.load(base/"scaling/square_232_416.pt",weights_only=True)["state"])
    with torch.inference_mode():
        r=m(x);q=sq.eval()(x)[0]
    panels=[]
    for i,row in enumerate(rows):
        mat=np.array(row["source_from_input"])
        def crop(xy):return (xy-mat[:,2])@np.linalg.inv(mat[:,:2]).T
        gt=crop(np.array([[float(t["x"]),float(t["y"])] for t in ref if int(t["frame"])==row["frame"]]))
        rgb=image(x[i]);points(rgb,gt,"cyan",2);panels.append((f"Frame {row['frame']} / reference",rgb))
        for title,xy in (("RTMPose",crop(np.asarray([[j["x"],j["y"]] for j in row["joints"]]))),
                         ("Square",(q[i].numpy()+1)*63.5),("Assembly adapted",(r["xy"][i].numpy()+1)*63.5)):
            im=rgb.copy();points(im,xy,"orange",2);panels.append((title,im))
        parts=Image.fromarray((r["part"][i].numpy()@PALETTE).astype("uint8").reshape(16,16,3))
        panels.append(("Predicted memberships",parts))
    panel(panels,out/"external_compare.png",cols=5,size=160)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("base",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.base,a.out)
