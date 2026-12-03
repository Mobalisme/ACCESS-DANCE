"""Render visible *surface owners* using the legacy seated mannequin geometry."""
import argparse
import math
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"inmeoreo2/HPM-Pose-Study"))
from synthetic import frame

PARTS=("other","torso","left_upper","right_upper","left_fore","right_fore","left_hand","right_hand")
ACTIONS=("Forward Reach","Side Reach","Arm Cross","Clap","Arm Wave","Arm Circle","Elbow Flexion","Torso Twist","Side Lean")


def part_id(piece,shirt):
    owners=piece["owners"]
    if len(owners)==2:
        return 2+owners[0] if owners[0]<2 else 4+owners[0]-2
    if len(owners)==1 and owners[0] in (4,5):
        return 6+owners[0]-4
    return int(piece["body"] and piece["color"]==shirt and not owners)


def render(actor,action,t):
    xyz,pieces,rotation,shirt=frame(actor,"Elbow Flexion" if action=="Arm Wave" else action,t)
    if action=="Arm Wave":
        # Replace only the articulated arm primitives. Preserve skin topology and side.
        original=xyz.copy()
        for side,sign in enumerate((1,-1)):
            rot=np.array(rotation)
            phase=t+side*1.6
            u=np.array([sign*.82,-.25+.3*np.sin(phase),-.3])
            v=np.array([sign*.60,-.50+.78*np.sin(phase-.8),-.2])
            for start,end,vec in [(side,side+2,u),(side+2,side+4,v)]:
                xyz[end]=xyz[start]+rot@vec/np.linalg.norm(vec)*np.linalg.norm(original[end]-original[start])
        for p in pieces:
            ids=p["owners"]
            if len(ids)==2:
                a,b=ids;axis=original[b]-original[a]
                alpha=np.dot(p["center"]-original[a],axis)/np.dot(axis,axis)
                p["center"]=xyz[a]*(1-alpha)+xyz[b]*alpha
            elif len(ids)==1 and ids[0] in (4,5):
                p["center"]=xyz[ids[0]]
    scale=76+actor*1.1
    cx,cy=63.5,61.5
    z=np.full((128,128),np.inf)
    labels=np.zeros(z.shape,np.uint8)
    owners=np.full((*z.shape,2),-1,int)
    rgb=np.empty((*z.shape,3),np.uint8)
    rgb[:]=[42+actor*3,52,69+actor*2]
    for piece in pieces:
        x,y,zc=piece["center"];r=piece["radius"]
        u,v=x*scale+cx,y*scale+cy
        x0,x1=max(0,math.floor(u-r*scale)),min(128,math.ceil(u+r*scale)+1)
        y0,y1=max(0,math.floor(v-r*scale)),min(128,math.ceil(v+r*scale)+1)
        if x1<=x0 or y1<=y0: continue
        yy,xx=np.mgrid[y0:y1,x0:x1]
        dx,dy=(xx-u)/scale,(yy-v)/scale
        disc=r*r-dx**2-dy**2
        dz=np.sqrt(np.maximum(0,disc));front=zc-dz
        area=np.s_[y0:y1,x0:x1]
        keep=(disc>=0)&(front<z[area])
        z[area][keep]=front[keep]
        labels[area][keep]=part_id(piece,shirt)
        ids=piece["owners"]
        owners[area][keep]=list(ids)+[-1]*(2-len(ids))
        illumination=np.clip(.7+.25*dz[keep]/r-.12*dy[keep]/r,.45,1)
        rgb[area][keep]=(illumination[:,None]*piece["color"]).astype(np.uint8)
    xy=xyz[:,:2]*scale+[cx,cy]
    rounded=xy.round().astype(int)
    visible=np.array([0<=x<128 and 0<=y<128 and j in owners[y,x] for j,(x,y) in enumerate(rounded)])
    return rgb,labels,np.where(np.isfinite(z),z,np.nan).astype("float32"),xy,visible,xyz


def main(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists(): raise FileExistsError(path)
    data=[]
    for actor in range(7):
        for act,action in enumerate(ACTIONS):
            for step in range(8):
                obs=render(actor,action,step*.52+.22*actor)
                data.append((*obs,actor,act,step))
    names=("rgb","part","surface_z","xy","visible","xyz","actor","action","step")
    np.savez_compressed(path,**{n:np.stack(v) for n,v in zip(names,zip(*data))},part_names=PARTS,action_names=ACTIONS)
    print(len(data),"frames",len(ACTIONS),"actions")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("out",type=Path)
    main(p.parse_args().out)
