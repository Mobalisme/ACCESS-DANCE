"""Measure projected pose variety and local-update failures without assigning action labels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from PIL import Image
from common import MANIFEST, read_csv, save_csv, split_rows, panel


def run(base,out):
    out.mkdir(parents=True,exist_ok=False)
    train=split_rows(json.loads(MANIFEST.read_text()))["train"]
    extra=json.loads((base/"data_expanded/manifest.json").read_text())["extra"]
    coverage=[]
    for name,rows in (("original",train),("additional",extra)):
        for row in rows:
            p=np.asarray([[j["x"],j["y"]] for j in row["joints"]])
            width=max(5,np.linalg.norm(p[0]-p[1]))
            for side in range(2):
                a,b,c=p[[side,side+2,side+4]]
                u,v=a-b,c-b
                angle=np.degrees(np.arccos(np.clip(u@v/max(.001,np.linalg.norm(u)*np.linalg.norm(v)),-1,1)))
                reach=(c-a)/width
                coverage.append(dict(source=name,frame=row["frame"],action=row["action"],side=side,
                    projected_elbow_deg=angle,projected_reach_width=np.linalg.norm(reach),
                    projected_direction_deg=np.degrees(np.arctan2(reach[1],reach[0])),
                    wrist_native_confidence=row["joints"][side+4]["confidence"]))
    save_csv(out/"pose_coverage.csv",coverage)
    ordered=sorted(extra,key=lambda r:r["frame"])
    chosen=[ordered[i] for i in np.linspace(0,len(ordered)-1,16,dtype=int)]
    panel([(f"{r['frame']} / {r['group']}",Image.open(base/"data_expanded"/r["image"]).convert("RGB")) for r in chosen],
          out/"extra_crops.png",cols=4,size=128)
    stages=defaultdict(dict)
    for r in read_csv(base/"audit/candidates.csv"):
        stages[r["model"],r["seed"],r["frame"],r["joint"]][r["stage"]]=r
    pairs=[]
    for (kind,seed,frame,joint),rs in stages.items():
        names=list(rs)
        for a,b in zip(names,names[1:]):
            item=dict(model=kind,seed=seed,frame=frame,joint=joint,before=a,after=b)
            for c in ("expectation_px","oracle_all_px","oracle_top5_px","mass_20px","effective_sites"):
                item["delta_"+c]=float(rs[b][c])-float(rs[a][c])
            pairs.append(item)
    save_csv(out/"paired_changes.csv",pairs)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("base",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.base,a.out)
