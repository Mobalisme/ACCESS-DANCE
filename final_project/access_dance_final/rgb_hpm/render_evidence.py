"""Render same-frame evidence from saved measurements and held-out activations."""
import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import RegularPolygon, Rectangle
from matplotlib.colors import ListedColormap

from frozen_data import DEFAULT_PROJECT, frozen, read_csv, legacy_imports

EDGES=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24)]
ARMS={"left":(11,13,15),"right":(12,14,16)}
COLORS={"left":"#068778","right":"#cc7537"}
QUADS=[("V3_44","V3_30","reach_visual.png"),("V3_43","V3_31","cross_clap_visual.png"),
       ("V3_13","V3_12","low_visibility_visual.png")]


def tracked(axes,pose,plane=False):
    xyz=pose[:,:3] if not plane else pose[:,:2]*[224/624,-194/540]
    visible=(pose[:,3]>=.5) & np.isfinite(xyz).all(1)
    for a,b in EDGES:
        if visible[a] and visible[b]:
            points=xyz[[a,b]]
            color=next((COLORS[k] for k,v in ARMS.items() if a in v and b in v),"#647d83")
            dims=points if plane else points[:,[0,2,1]]
            axes.plot(*dims.T, lw=2.6, marker="o",ms=4,color=color)
    return visible


def topdown(axes, body):
    axes.set(xlim=(-2,2),ylim=(-.85,2.15),xlabel="Body right (SW)",ylabel="Forward (SW)")
    axes.axhline(0,color="#96a5a8",lw=.7)
    axes.axvline(0,color="#96a5a8",lw=.7)
    axes.plot([-.5,.5],[0,0],color="#657879",lw=3)
    for name, shoulder in zip(ARMS,(-.5,.5)):
        e,w=body[name]
        if all(v is not None for v in (e[0],e[2],w[0],w[2])):
            axes.plot([shoulder,e[0],w[0]],[0,e[2],w[2]],"o-",label=name,color=COLORS[name],lw=2.7)
    if axes.get_legend_handles_labels()[0]:
        axes.legend(frameon=False,fontsize=8,loc="upper right")
    else:
        axes.text(0,.8,"Arm missing in training pose",ha="center",fontsize=8)
    axes.set_aspect("equal")
    axes.grid(alpha=.18)


def tile(ax,trace,prefix,j,kind,values=None,limits=None):
    valid,centers=(trace[f"{prefix}_{name}"] for name in ("valid","centers"))
    xyz=centers[valid]
    if values is None:
        values=np.linalg.norm(trace[f"{prefix}_cells"][j,valid],axis=-1)
    if kind=="square":
        patches=[Rectangle((x-.078,y-.078),.156,.156) for x,y in xyz]
    else:
        spacing=.156*np.sqrt(2/np.sqrt(3))
        patches=[RegularPolygon((x,y),6,radius=spacing/np.sqrt(3)) for x,y in xyz]
    cm=ListedColormap(["#3d4c7f","#47a39a","#f2b666"]) if not limits else "viridis"
    collection=PatchCollection(patches,cmap=cm,linewidth=.23,edgecolor="#f4f7f7")
    collection.set_array(np.asarray(values))
    collection.set_clim(*(limits or (0,2)))
    ax.add_collection(collection)
    ax.set(xlim=(-.98,.98),ylim=(.98,-.98),aspect="equal")
    ax.axis("off")
    return collection


def run(project,rgb_file,depth_file,pose_results,direction_results,visual,out):
    legacy_imports(project)
    from experiment import source_data
    rows,_,clocks,fps,_=frozen(project)
    _,_,_,_,frames,xyz,confidence=source_data(project)
    train_pose=np.concatenate((xyz,confidence[...,None]),axis=-1)
    cases={k["segment_id"]:k for k in json.loads((direction_results/"cases.json").read_text(encoding="utf8"))}
    directions=read_csv(direction_results/"direction_frames.csv")
    predicted={(r["segment_id"],r["model"]):r["prediction"] for r in read_csv(visual/"predictions.csv") if r["seed"]=="42"}
    body_at={(r["segment"],int(r["frame"]),r["side"]):r for r in directions}
    pose_pred={r["segment_id"]:r["prediction"] for r in read_csv(pose_results/"predictions.csv")
               if r["seed"]=="42" and r["model"]=="d_full"}
    ids={r["segment_id"]:i for i,r in enumerate(rows)}
    out.mkdir(parents=True,exist_ok=True)
    with (np.load(rgb_file,allow_pickle=False) as cache,
          np.load(depth_file,allow_pickle=False) as depth,
          np.load(visual/"activation_traces.npz",allow_pickle=False) as trace):
        full,full_frames,plane,boxes=[cache[k] for k in ("full_rgb","full_frames","plane","boxes")]
        estimate=depth["relative_depth"]
        for first,second,name in QUADS:
            fig=plt.figure(figsize=(15,8.1),layout="constrained")
            layout=fig.add_gridspec(4,4,height_ratios=[1.05,1,1.05,1])
            for sample2,key in enumerate((first,second)):
                top=sample2*2
                i=ids[key]
                f=cases[key]["same_frame"]
                j=int(np.flatnonzero(clocks[i]==f)[0])
                image_idx=int(np.flatnonzero(full_frames==f)[0])
                rgb=full[image_idx]
                axes=[fig.add_subplot(layout[top,k],projection="3d" if k==2 else None) for k in range(4)]
                axes+= [fig.add_subplot(layout[top+1,k]) for k in range(4)]
                for k in [0,1]:
                    axes[k].imshow(rgb)
                    axes[k].axis("off")
                x0,y0,x1,y1=boxes[i,j]*[224/624,194/540,224/624,194/540]
                axes[0].add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,ec="#f4bd42",lw=2))
                axes[0].set_title(f"{key} | {rows[i]['study_label']} | f{f} · {f/fps:.2f}s",fontsize=11)
                valid2=tracked(axes[1],plane[i,j],True)
                axes[1].set_title(f"2D pose · wrist count {sum(valid2[[15,16]])}/2",fontsize=11)
                raw=train_pose[np.searchsorted(frames,f)]
                valid3=tracked(axes[2],raw)
                axes[2].set(xlim=(-.63,.63),ylim=(-.54,.23),zlim=(-.08,.70),xlabel="X",ylabel="Z",zlabel="Y",
                            xticks=[-.5,0,.5],yticks=[-.5,0],zticks=[0,.3,.6])
                axes[2].view_init(17,-66)
                axes[2].tick_params(labelsize=7,pad=0)
                axes[2].set_title(f"3D ({sum(valid3[[15,16]])}/2 wrists) · Skeleton: {predicted[key,'skeleton']}",fontsize=10)
                pair={s:body_at[key,f,s] for s in ARMS}
                topdown(axes[3],{s:(json.loads(row["elbow_body_sw"]),json.loads(row["wrist_body_sw"]))
                                for s,row in pair.items()})
                angles=" / ".join(f'{float(row["elbow_angle_deg"]):.0f}°' if row["elbow_angle_deg"] else "missing"
                                  for row in pair.values())
                axes[3].set_title(f"Top-down · elbow L/R {angles}\nGeometry: {predicted[key,'geometry']} · D: {pose_pred[key]}",fontsize=9.3)
                axes[4].imshow(estimate[image_idx],cmap="inferno")
                axes[4].axis("off")
                axes[4].set_title("Depth Anything V2 | relative score",fontsize=10)
                sq,he=f"rgb_square7_{key}",f"rgb_hex7_{key}"
                common=max(np.linalg.norm(trace[f"{k}_cells"][j],axis=-1).max() for k in (sq,he))
                for ax,key2,g in [(axes[5],sq,"square"),(axes[6],he,"hex")]:
                    display=tile(ax,trace,key2,j,g,limits=(0,float(common)))
                    pred=predicted[(key,"rgb_square7" if g=="square" else "rgb_hex7")]
                    ax.set_title(f"{g.title()}7 activation · {pred}",fontsize=10)
                fig.colorbar(display,ax=axes[5:7],orientation="horizontal",fraction=.065,pad=.035,label="Activation norm (shared range)")
                sl=f"sliced_hex7_{key}"
                bins=trace[f"{sl}_slice_membership"][j,trace[f"{sl}_valid"]].argmax(axis=-1)
                tile(axes[7],trace,sl,j,"hex",values=bins)
                combined=predicted[(key,"three_stream_depth_scores")]
                axes[7].set_title(f"Depth slices · fused: {combined}",fontsize=10)
            fig.suptitle("ACCESS DANCE | Same-frame evidence · held-out seed 42 · SW = shoulder width",fontsize=14)
            fig.savefig(out/name,dpi=140,facecolor="white")
            plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--depth",type=Path,required=True)
    p.add_argument("--pose",type=Path,required=True)
    p.add_argument("--direction",type=Path,required=True)
    p.add_argument("--visual",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.project,a.rgb,a.depth,a.pose,a.direction,a.visual,a.out)
