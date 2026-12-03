"""Compare archived decoders to both pseudo-label sources, without tuning on these videos."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from paths import ROOT, setup, save_csv
from field import KINDS
from common import checkpoint
from search import Design, FieldCache, decode


@torch.no_grad()
def run(folder):
    setup()
    locked=json.loads((ROOT/"runs/frozen_verified/locked.json").read_text())
    results=[]
    for item in json.loads((folder/"manifest.json").read_text()):
        with np.load(folder/(item["clip"]+".npz")) as data:
            images=torch.from_numpy(data["rgb"]).permute(0,3,1,2).float()/255
            aff=data["source_from_input"]
            for name in KINDS:
                for seed in (416,417,418):
                    model,_=checkpoint(name,seed)
                    batches={"baseline":[],"locked":[]}
                    for x in images.split(24):
                        cache=FieldCache(model,x)
                        for mode,design in (("baseline",Design()),("locked",Design(**locked[name]))):
                            pos,mass=cache.candidates(design)
                            xy,_=decode(pos,mass,design)
                            batches[mode].append(xy.numpy())
                    for mode,parts in batches.items():
                        px=(np.concatenate(parts)+1)*63.5
                        xy=np.einsum("bij,bkj->bki",aff[:,:,:2],px)+aff[:,None,:,2]
                        for teacher in ("rtmpose","mediapipe"):
                            gap=np.linalg.norm(xy-data[teacher][:,:,:2],axis=-1)
                            results.append(dict(clip=item["clip"],role=item["role"],model=name,seed=seed,
                                mode=mode,reference=teacher,finite_pairs=int(np.isfinite(gap).sum()),
                                mean_gap_px=float(np.nanmean(gap)),wrist_gap_px=float(np.nanmean(gap[:,4:6]))))
    save_csv(folder/"frozen_agreement.csv",results)
    print(len(results),"comparisons with pseudo labels")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder",type=Path)
    run(p.parse_args().folder)
