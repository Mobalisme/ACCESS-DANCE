"""Draw measured synthetic results by model and individual training seed."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hpm_model import VARIANTS


def main(folder):
    report = json.loads((folder/"synthetic_results.json").read_text(encoding="utf-8"))
    if len(report["rows"]) != len(report["seeds"]) * len(VARIANTS):
        raise ValueError("The A–G experiment is incomplete.")
    fields = [("test","z_mae_cm","Z error · standard synthetic test","MAE (cm)"),
              ("stress","stress_z_mae_cm","Z error · perturbed wrist","MAE (cm)"),
              ("test","accuracy_pct","Action recognition · standard test","Accuracy (%)")]
    fig, axes = plt.subplots(1,3,figsize=(13.4,4.5),layout="constrained")
    offsets = np.linspace(-.18,.18,len(report["seeds"]))
    colors = ("#3b638d","#0e8a7b","#b36b38")
    for ax,(split,metric,title,ylabel) in zip(axes,fields):
        for i,name in enumerate(VARIANTS):
            series = np.array([r[split][metric] for r in report["rows"] if r["variant"]==name])
            ax.plot([i-.24,i+.24],[series.mean()]*2,c="#263b55",lw=2.0,zorder=2)
            for j,(off,v) in enumerate(zip(offsets,series)):
                ax.scatter(i+off,v,c=colors[j % len(colors)],s=38,zorder=3,
                           label=f"seed {report['seeds'][j]}" if i==0 else None)
        ax.set_title(title,fontsize=12,fontweight="bold",loc="left")
        ax.set(xticks=range(len(VARIANTS)),xticklabels=list(VARIANTS),ylabel=ylabel)
        ax.set_axisbelow(True)
        ax.grid(axis="y",alpha=.22)
        ax.spines[["top","right"]].set_visible(False)
    axes[-1].legend(loc="lower left",fontsize=8,frameon=False)
    fig.suptitle("HPM-Net ablation  |  36 held-out synthetic sequences per condition",fontsize=14,fontweight="bold")
    fig.supxlabel("A MLP  ·  B Square  ·  C Hex  ·  D Hex+P  ·  E P+M  ·  F Square+P+M  ·  G Hex+P+M",
                  fontsize=10)
    fig.savefig(folder/"HPM_Synthetic_Comparison.png",dpi=145)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    main(p.parse_args().folder)
