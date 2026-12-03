"""Replay both main experiment families and test signed, differentiable transport."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from common import (ROOT, V1, MANIFEST, in_source, load_split, score_rows, summarize, FieldPose, 
                    setup, real, read_csv, write_json)
from assembly import BodyParticles
from train_body import data,evaluate,read_model
from scale_study import FrozenStem,external_errors
from auxiliary import AuxiliaryPose


def check_operator():
    x=torch.rand(2,3,128,128)
    m=BodyParticles("temporal")
    r=m(x,x.roll(1,-1))
    torch.testing.assert_close(r["part"].sum(1),r["prebond"].sum(1),atol=5e-5,rtol=1e-5)
    torch.testing.assert_close(r["part"].sum(-1),torch.ones_like(r["part"][...,0]))
    assert r["part"].min()>=0
    loss=r["xy"].square().sum()
    loss.backward()
    grads={k:float(layer.weight.grad.norm()) for k,layer in
           (("edge",m.edge[0]),("body_readout",m.endpoint[0]),("temporal_gate",m.temporal_gate),("membership",m.part[0]))}
    assert all(np.isfinite(v) and v>0 for v in grads.values())
    # Force both signs on a single model. Negative edges must repel and
    # cannot mix semantic probabilities, even if the RGB tokens disagree.
    for sign in (-1,1):
        with torch.no_grad():
            m.edge[-1].weight.zero_();m.edge[-1].bias.fill_(12*sign)
            out=m(x)
            border=0
            displacement=(out["position"]-m.pos)[0,border]
            assert torch.sign(displacement[0])==sign
            if sign<0:torch.testing.assert_close(out["part"],out["prebond"])
    return grads


def main(base):
    setup()
    torch.manual_seed(1202)
    grads=check_operator()
    rows,tensors=real()
    expanded=json.loads((base/"data_expanded/manifest.json").read_text())
    old={r["frame"] for v in rows.values() for r in v}
    new={r["frame"] for r in expanded["extra"]}
    assert not old&new and len(new)==len(expanded["extra"])
    ext=expanded["external"];ex=load_split(ext,base/"data_expanded")[0]
    scale=read_csv(base/"scaling/results.csv")
    errors=[]
    for r in scale:
        mode,seed,n=r["model"],int(r["seed"]),int(r["n"])
        ck=torch.load(base/"scaling"/f"{mode}_{n}_{seed}.pt",weights_only=True)
        m=FieldPose("square")
        if mode.startswith("frozen_"):m.encoder=FrozenStem(False)
        m.load_state_dict(ck["state"]);m.eval()
        with torch.no_grad():
            xy=in_source(rows["pilot"],m(tensors["pilot"][0])[0].numpy())
            sc=summarize(score_rows(rows["pilot"],xy,mode,seed))
            ee=external_errors(ext,in_source(ext,m(ex)[0].numpy()))
        errors.extend((abs(float(r["pilot_px"])-sc["mean_px"]),abs(float(r["external_px"])-np.mean([v["error_px"] for v in ee]))))
    d=data(base/"body_data.npz")
    test=np.flatnonzero(d["actor"]>=5)
    body_rows=read_csv(base/"body/results.csv")
    for r in body_rows:
        ck=torch.load(base/"body"/f"{r['model']}_{r['seed']}.pt",weights_only=True)
        m=read_model(r["model"]);m.load_state_dict(ck["state"]);m.eval()
        xy=evaluate(m,d,test)["xy"]
        px=float(((xy-d["xy"][test]).norm(dim=-1)*63.5)[d["w"][test].bool()].mean())
        errors.append(abs(px-float(r["mean_px"])))
    assert max(errors)<.001
    with np.load(base/"real_trace/whole_video.npz") as trace:
        assert np.array_equal(trace["frame"],np.arange(642))
        assert trace["material_xy"].shape==(642,256,2)
        assert np.isfinite(trace["material_xy"]).all()
        np.testing.assert_allclose(trace["material_part"].sum(-1),1,atol=1e-5)
    # The v1 archive records all three source hashes for the original real run.
    legacy=json.loads((V1/"runs/pilot_v1/config.json").read_text())["source_sha256"]
    for name,sha in legacy.items():
        p=MANIFEST if name=="manifest.json" else V1/name
        assert hashlib.sha256(p.read_bytes()).hexdigest()==sha
    write_json(base/"verification.json",dict(gradients=grads,scale_checkpoints=len(scale),
        body_checkpoints=len(body_rows),max_replay_error_px=max(errors),heldout_real_frames=len(ext),
        full_video_frames=642,legacy_source_hashes=legacy,
        research_sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob("*.py")}))
    print("Checkpoint replay, temporal trace, transport and original-source hashes passed.")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("runs",type=Path)
    main(p.parse_args().runs)
