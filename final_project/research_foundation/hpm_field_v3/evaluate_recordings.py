"""Paired source-pixel evaluation of locked policies using human-reviewed recording manifests."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from paths import setup,write_json,save_csv
from common import checkpoint
from field import JOINTS,KINDS
from experiment import load_split,in_source
from search import FieldCache,Design,decode


@torch.no_grad()
def run(manifest,lock,out):
    setup()
    doc=json.loads(manifest.read_text());assert doc["joint_order"]==JOINTS
    roles={}
    for r in doc["external"]:
        for ident in (r["source_id"],r["recording"],r["video_sha256"]):
            if roles.setdefault(ident,r["split"])!=r["split"]:raise ValueError("same source in multiple roles")
    rows=[r for r in doc["external"] if r["split"]=="test"]
    seen=set()
    for r in rows:
        key=(r["video_sha256"],r["frame"])
        if key in seen:raise ValueError("duplicate test observation")
        seen.add(key)
    out.mkdir(parents=True,exist_ok=False)
    refs=[(i,j,ann["xy"]) for i,r in enumerate(rows) for j,name in enumerate(JOINTS)
          if (ann:=r.get("human_annotations",{}).get(name)) and ann["state"]=="visible" and ann["source"]=="human_corrected"]
    write_json(out/"coverage.json",dict(test_frames=len(rows),reviewed_visible=len(refs),
               recordings=sorted({r["recording"] for r in rows})))
    if not refs:
        print("0 reviewed visible points; no final accuracy computed");return
    policy=json.loads(lock.read_text())
    points=[]
    def record(name,seed,pred):
        for i,j,xy in refs:
            err=np.linalg.norm(pred[i,j]-xy)
            points.append(dict(model=name,seed=seed,recording=rows[i]["recording"],frame=rows[i]["frame"],
                joint=JOINTS[j],error_px=float(err) if np.isfinite(err) else "",detected=int(np.isfinite(err))))
    record("rtmpose","",np.array([[[q["x"],q["y"]] for q in r["joints"]] for r in rows],dtype=float))
    if all("mediapipe_pseudo" in r for r in rows):
        record("mediapipe","",np.array([r["mediapipe_pseudo"] for r in rows],dtype=float)[...,:2])
    for kind in KINDS:
        for seed in (416,417,418):
            m,_=checkpoint(kind,seed);preds={"original":[],"locked":[]}
            for offset in range(0,len(rows),32):
                batch=rows[offset:offset+32];x=load_split(batch,manifest.parent)[0];cache=FieldCache(m,x)
                for name,c in (("original",Design()),("locked",Design(**policy[kind]))):
                    a,p=cache.candidates(c);preds[name].extend(in_source(batch,decode(a,p,c)[0].numpy()))
            for name,values in preds.items():record(kind+"_"+name,seed,np.stack(values))
    save_csv(out/"paired_points.csv",points)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("manifest",type=Path);p.add_argument("lock",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();run(a.manifest,a.lock,a.out)
