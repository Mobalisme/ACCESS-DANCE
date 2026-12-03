"""Validate source preservation, numeric baselines, candidate support and split integrity."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from paths import ROOT,V1,V2,read_csv,write_json,setup
from field import KINDS
from search import decode,Design,metrics


def verify(root):
    setup()
    audit=json.loads((root/"audit/runtime.json").read_text())
    for name,value in audit["source_sha256"].items():
        assert hashlib.sha256((ROOT.parent/name).read_bytes()).hexdigest()==value
    scores=read_csv(root/"frozen_verified/scores.csv")
    original=read_csv(V1/"runs/pilot_v1/results.csv")
    deltas=[]
    for r in scores:
        if r["split"]=="pilot" and r["method"]=="baseline":
            old=next(v for v in original if v["model"]==r["model"] and v["seed"]==r["seed"])
            deltas.append(abs(float(old["mean_px"])-float(r["error"])))
    assert len(deltas)==15 and max(deltas)<.0001
    a=torch.tensor([[[[-.5,0.],[.5,0.],[.1,0.],[.3,0.],[.9,0.]]]])
    p=torch.tensor([[[.2,.5,.15,.1,.05]]])
    gt=a[:,:,0];w=torch.ones(1,1)
    for rule in ("mean","max","topk","floor","sparsemax","local"):
        xy,q=decode(a,p,Design(rule=rule,k=2))
        torch.testing.assert_close(q.sum(-1),w)
        if rule=="max":
            ms=metrics(a,q,xy,gt,w,[dict(source_from_input=[[1,0,0],[0,1,0]])])
            torch.testing.assert_close(ms["top5"],ms["error"])
            torch.testing.assert_close(ms["oracle_three_modes"],ms["error"])
    tr=read_csv(root/"ranking/history.csv")
    assert all(max(float(r["head_gradient_sum"]) for r in tr if r["seed"]==str(s))>0 for s in (416,417,418))
    for key in ("competition","layout_controls"):
        h=read_csv(root/key/"history.csv")
        assert all(max(float(r["gradient_sum"]) for r in h if r["seed"]==str(s))>0 for s in (416,417,418))
    files=list(root.glob("*/*.pt"))
    # Exclude the trace (tensor data) from the trained-state count.
    trained=[p for p in files if p.name!="particle_trace.pt"]
    ntr=len(read_csv(root/"frozen_verified/trials.csv"))
    tests=[set(int(r["actor"]) for r in read_csv(root/(s+"/" + f))) for s,f in
           (("competition","heldout_points.csv"),("layout_controls","points.csv"))]
    assert tests==[{7,8},{9,10}]
    assert ntr==195 and len(trained)==33 and len(read_csv(root/"actions/predictions.csv"))==45
    data_hashes={str(p.relative_to(ROOT.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [V2/"runs/body_data.npz",V2/"external_reference.csv",V2/"runs/data_expanded/manifest.json",
                 *sorted((V1/"runs/pilot_v1").glob("*.pt")),*sorted((V2/"runs/auxiliary").glob("*.pt")),
                 *sorted((V2/"runs/scaling").glob("frozen*.pt"))]}
    write_json(root/"verified.json",dict(frozen_trials=ntr,trained_states=len(trained),source_hashes=audit["source_sha256"],
                    input_hashes=data_hashes,max_original_error_discrepancy_px=max(deltas),
                    v3_code_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")}))
    print("Verified",ntr,"frozen settings,",len(trained),"trained heads; max baseline discrepancy",max(deltas))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("runs",type=Path);verify(p.parse_args().runs)
