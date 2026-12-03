"""Decode one recording at original cadence, then track a lattice of material points."""
import argparse
from pathlib import Path
import json
import numpy as np

ROOT=Path(__file__).resolve().parent


def decode(registry,out):
    from prepare_data import subject_crop
    import cv2
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    with registry.open() as f:entry=json.load(f)[0]
    cap=cv2.VideoCapture(str(ROOT.parents[1]/entry["video"]))
    fps=cap.get(cv2.CAP_PROP_FPS)
    frames=[]
    while True:
        ok,im=cap.read()
        if not ok: break
        crop,inv=subject_crop(im[:,:,::-1],np.array(entry["box"]))
        im=np.zeros((128,128,3),np.uint8)
        im[:,16:112]=cv2.resize(crop,(96,128),interpolation=cv2.INTER_AREA)
        frames.append(im)
    assert len(frames)==round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    aff=inv@np.array([[2,0,-31.5],[0,2,.5],[0,0,1]])
    np.savez_compressed(out,rgb=frames,fps=fps,source_from_input=aff)


def trace(pack,weights,out):
    import torch
    import torch.nn.functional as F
    from common import setup,image,points,panel
    from evidence import tile,load_body
    from PIL import ImageDraw
    setup();out.mkdir(parents=True,exist_ok=False)
    m=load_body(weights)
    with np.load(pack) as z:
        rgb=torch.from_numpy(z["rgb"]).permute(0,3,1,2).float()/255
        fps=float(z["fps"]);aff=z["source_from_input"]
    positions=m.pos.clone()
    positions_log=[];parts=[];joints=[];bonds=[];strength=[];frames=[]
    with torch.inference_mode():
        for i in range(len(rgb)):
            prev=rgb[max(i-1,0):max(i-1,0)+1];x=rgb[i:i+1]
            r=m(x,prev)
            if i:
                pt=m.encode(prev)[0]
                _,backward=m.correspond(pt,r["tokens"])
                # Sample local forward displacement at advected material coordinates.
                # Model sites are pixel centers 3.5,11.5,...,123.5.
                lattice_coords=positions*(63.5/60)
                def sample(field):
                    return F.grid_sample(field.transpose(1,2).reshape(1,-1,16,16),
                       lattice_coords.reshape(1,1,-1,2),align_corners=True,padding_mode="border")[0,:,0].T
                positions=(positions-sample(backward)).clamp(-1,1)
            uv=positions*(63.5/60)
            prob=F.grid_sample(r["part"].transpose(1,2).reshape(1,8,16,16),uv.reshape(1,1,-1,2),
                               align_corners=True,padding_mode="border")[0,:,0].T
            positions_log.append(positions.numpy().copy());parts.append(prob.numpy())
            joints.append(r["xy"][0].numpy());bonds.append(r["relation"][0].numpy())
            strength.append(r["temporal_strength"][0].numpy())
            if i==220:
                panel(tile(x[0],m,r),out/"real_trace.png",cols=3)
                np.savez_compressed(out/"frame_220.npz",rgb=x.numpy(),start=m.pos.numpy(),src=m.src.numpy(),dst=m.dst.numpy(),
                                    **{k:v.numpy() for k,v in r.items()})
            if i%6==0:
                canvas=image(x[0]).resize((256,256))
                coords=(positions.numpy()+1)*127
                points(canvas,coords[::5],"cyan",1.5)
                points(canvas,(r["xy"][0].numpy()+1)*127,"orange",3)
                ImageDraw.Draw(canvas).text((4,4),f"frame {i}",fill="white")
                frames.append(canvas)
    frames[0].save(out/"tracking.gif",save_all=True,append_images=frames[1:],duration=round(6000/fps),loop=0)
    np.savez_compressed(out/"whole_video.npz",frame=np.arange(len(rgb)),fps=fps,source_from_input=aff,
        material_xy=positions_log,material_part=parts,joint_xy=joints,site_bond=bonds,site_temporal_gate=strength,
        src=m.src.numpy(),dst=m.dst.numpy())
    print("Tracked",len(rgb),"consecutive frames")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("decode");s.add_argument("registry",type=Path);s.add_argument("out",type=Path)
    s=sub.add_parser("trace");s.add_argument("pack",type=Path);s.add_argument("weights",type=Path);s.add_argument("out",type=Path)
    a=p.parse_args()
    if a.cmd=="decode":decode(a.registry,a.out)
    else:trace(a.pack,a.weights,a.out)
