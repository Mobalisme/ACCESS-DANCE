"""First held-out Forward Reach frame, drawn from the saved winning model trace."""
import argparse
from pathlib import Path
import torch
from PIL import Image,ImageDraw
from paths import ROOT
from common import image,panel


def run(run_dir):
    dest=run_dir/"trace.png"
    if dest.exists():raise FileExistsError(dest)
    r=torch.load(run_dir/"particle_trace.pt",weights_only=True)
    rgb=image(r["rgb"][0])
    pos=(r["pos"][0]+1)*63.5
    colors=["#555555","#d2ab55","#167ac6","#eb4e88","#48b9de","#eb914d","#9cf1f3","#ffb9a0"]
    layout=rgb.copy();dot=ImageDraw.Draw(layout)
    for xy,area in zip(pos,r["area"][0]):
        x,y=xy.tolist();dot.ellipse((x-1,y-1,x+1,y+1),fill="lime" if area<.24 else ("gold" if area>.26 else "white"))
    parts=rgb.copy();dot=ImageDraw.Draw(parts)
    for xy,k in zip(pos,r["parts"][0].argmax(-1)):
        x,y=xy.tolist();dot.ellipse((x-2,y-2,x+2,y+2),fill=colors[k])
    joint=4
    def probabilities(p):
        im=rgb.copy();d=ImageDraw.Draw(im)
        for (x,y),v in zip(pos.tolist(),(p/p.max()).tolist()):
            radius=.5+3*v
            d.ellipse((x-radius,y-radius,x+radius,y+radius),outline=(int(255*v),140,255))
        return im
    output=rgb.copy();draw=ImageDraw.Draw(output)
    for x,y in (63.5*(r["xy"][0]+1)).tolist():
        draw.ellipse((x-2,y-2,x+2,y+2),outline="magenta",width=2)
    for x,y in (63.5*(r["truth"][0]+1)).tolist():
        draw.line((x-2,y,x+2,y),fill="lime");draw.line((x,y-2,x,y+2),fill="lime")
    panel([("RGB",rgb),("256 sites: split / normal / fused",layout),("Predicted part at each site",parts),
           ("Wrist: base density",probabilities(r["prior"][0,joint].softmax(-1))),
           ("Wrist: competed mass incl. area",probabilities(r["prob"][0,joint])),("Pred / synthetic GT",output)],dest,3,230)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);run(p.parse_args().directory)
