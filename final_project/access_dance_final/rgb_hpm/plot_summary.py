"""Plot means and individual training seeds from the saved evaluation CSVs."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib import pyplot as plt

from frozen_data import read_csv


def chart(source, title, output, highlight):
    runs=defaultdict(list)
    for row in read_csv(source/"per_seed.csv"):
        runs[row["model"]].append(row)
    names=list(runs)
    y=np.arange(len(names))
    fig, axes=plt.subplots(1,2,sharey=True,figsize=(11.7,.30*len(y)+2.45),layout="constrained")
    for ax,key,unit,legend in ((axes[0],"accuracy",100,"Accuracy (%)"),(axes[1],"macro_f1",1,"Macro F1")):
        data=[[float(r[key])*unit for r in runs[m]] for m in names]
        mean=[np.mean(s) for s in data]
        ax.barh(y,mean,color=["#067f72" if m in highlight else "#d9e4e5" for m in names],height=.57)
        for i,v in enumerate(data):
            ax.scatter(v,i+np.linspace(-.14,.14,len(v)),c=["#bb572f"]+["#394d5f"]*(len(v)-1),s=19,zorder=3)
            ax.text(max(max(v),mean[i])+.022*unit,i,f"{mean[i]:.1f}" if unit==100 else f"{mean[i]:.3f}",va="center",fontsize=9)
        ax.set_xlim(0,max(max(s) for s in data)+.13*unit)
        ax.set_xlabel(legend)
        ax.grid(axis="x",alpha=.22)
        ax.set_axisbelow(True)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
    axes[0].set_yticks(y,names)
    axes[0].invert_yaxis()
    fig.suptitle(title+"\n49 windows · 11 block holdouts · bars = 5-seed mean; dots = seeds",fontsize=14)
    fig.savefig(output,dpi=150,facecolor="white")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pose",type=Path,required=True)
    p.add_argument("--visual",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    chart(a.pose,"Direction and extension in the existing pose model", a.out/"pose_ablation.png",{"d_without_extension","relationship_mlp"})
    chart(a.visual,"RGB, depth and multimodal fusion", a.out/"visual_comparison.png",{"rgb_square7","rgb_hex7","sliced_hex7","three_stream_depth_scores"})
