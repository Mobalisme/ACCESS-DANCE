"""Visual check of background removal and optical flow at held-out timestamps."""
import argparse
from pathlib import Path
import sys

import numpy as np
from matplotlib import pyplot as plt

DEFAULT_PROJECT=Path(__file__).resolve().parents[2]
CASES={"V3_13":"Forward Reach", "V3_44":"Forward Reach", "V3_12":"Arm Cross", "V3_43":"Arm Cross"}


def run(project,rgb_file,mask,flow,out):
    sys.path.insert(0,str(project/"access_dance_final/rgb_hpm"))
    from frozen_data import frozen
    rows,_,clocks,_,_=frozen(project)
    segments={r["segment_id"]:i for i,r in enumerate(rows)}
    with (np.load(rgb_file,allow_pickle=False) as rgb, np.load(mask,allow_pickle=False) as fg,
          np.load(flow,allow_pickle=False) as motion):
        images, masked, heat = rgb["rgb"],fg["rgb"],motion["motion"]
        for data in (rgb,fg,motion):
            np.testing.assert_array_equal(data["clocks"],clocks)
            np.testing.assert_array_equal(data["segment_ids"],list(segments))
    fig,axes = plt.subplots(len(CASES),3,figsize=(8.5,10),layout="constrained")
    fig.suptitle("ACCESS DANCE | Inputs at the same held-out frames",fontsize=15)
    for ax,title in zip(axes[0],("Original RGB crop","Masked RGB (target estimate)","Adjacent-frame flow magnitude")):
        ax.set_title(title,fontsize=11)
    for axs,(key,label) in zip(axes,CASES.items()):
        row = segments[key]
        step = 3
        frame = int(clocks[row,step])
        for ax,values in zip(axs,(images,masked,heat)):
            options = dict(cmap="inferno",vmin=0,vmax=1) if values is heat else {}
            plot = ax.imshow(values[row,step],**options)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        axs[0].set_ylabel(f"{label}\n{key} / f{frame}",fontsize=10)
        axs[2].set_xlabel(f"f{frame-1} to f{frame}",fontsize=9)
    c=fig.colorbar(plot,ax=axes[:,-1],location="right",aspect=25,shrink=.8,ticks=[0,.25,.5,.75,1])
    c.set_label("Flow magnitude (0–0.8 crop widths/s; clipped)")
    c.set_ticklabels(["0","0.2","0.4","0.6","≥0.8"])
    fig.savefig(out, dpi=160,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--masked",type=Path,required=True)
    p.add_argument("--motion",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.project,a.rgb,a.masked,a.motion,a.out)
