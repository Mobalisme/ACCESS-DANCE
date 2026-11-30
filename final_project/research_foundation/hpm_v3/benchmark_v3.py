"""Matched blocked comparisons and exact paired residual decisions."""
import argparse
import copy
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from model_v3 import OrderedV3, ResidualV3, JOINTS, xy_weights, z_weights
from model_v2 import HPMV2
from benchmark import fit
from experiment import Classifier, digest, metrics, motion, read, reflect, relationship, sample, source_data, suppression, write_csv

HEX = dict(mode="continuous")
FINE = dict(mode="continuous",pitches=(.70,))
MULTI = dict(mode="continuous",pitches=(1.05,.70))
INTEGRATED = dict(**MULTI,ranked=True,cue=True)
ORDERED = {
    "v3_hard_offset": {},
    "v3_hard_no_offset": dict(offset=False),
    "v3_soft_write": dict(mode="soft"),
    "v3_continuous": HEX,
    "v3_fine": FINE,
    "v3_multires": MULTI,
    "v3_frozen_bank_average": dict(ranked="average"),
    "v3_particle_rank": dict(ranked=True),
    "v3_continuous_relation_cues": dict(**HEX,cue=True),
    "v3_integrated_ordered": INTEGRATED,
}
RESIDUAL = {
    "v3_residual_hard_frozen": ({},False),
    "v3_residual_continuous_frozen": (HEX,False),
    "v3_integrated_frozen": (INTEGRATED,False),
    "v3_integrated_joint": (INTEGRATED,True),
}
ABLATE = {
    "without_torso_vector": [0,1,2],
    "without_shoulder_axis": [3,4,5],
    "without_wrist_interaction": [6,7,8,9],
    "without_shoulder_wrist_depth": [12,15],
    "without_elbow_angles": [16,17],
}
MAIN = "C_relationship_mlp"
PICTURES = ("V3_43","V3_44","V3_46")
CHOSEN_TRACES = ("v3_hard_offset","v3_continuous","v3_integrated_frozen","v3_integrated_joint")


class RelationshipAblation(Classifier):
    def __init__(self, fields):
        super().__init__(MAIN)
        keep = torch.ones(18)
        keep[fields] = 0
        self.register_buffer("keep",keep)

    def forward(self,x,p30,inspect=False):
        p,c = x[:,:,JOINTS,:3],x[:,:,JOINTS,3]
        a = torch.cat([p,motion(p,c),c[...,None]],-1).flatten(-2)
        b = relationship(p,c)*self.keep
        return self.head(torch.cat([a,b],-1)), {}


def trainer(model, x, p30, target, indices, test, epochs, *, main_joint=False, residual=False,
            base_lr=.004, tune_lr=.0004):
    seed, batch = 42,10
    torch.manual_seed(seed)
    if residual and main_joint:
        parameters = [{"params":model.main.parameters(),"lr":tune_lr},
                      {"params":[p for n,p in model.named_parameters()
                                 if not n.startswith("main.") and p.requires_grad],"lr":base_lr}]
    else:
        parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters,lr=base_lr,weight_decay=.01)
    blocked = suppression(target[indices].unique())
    balanced = torch.bincount(target[indices],minlength=12).clamp_min(1).float().rsqrt()
    train_x,train_p,train_y = x[indices],p30[indices],target[indices]
    inv_x,inv_p = reflect(train_x),reflect(train_p)
    initial = {k:v.detach().clone() for k,v in model.named_parameters()} if residual else {}
    if residual:
        with torch.no_grad():
            expected = model.main(x[test],p30[test])[0]
            torch.testing.assert_close(model(x[test],p30[test])[0], expected, atol=0,rtol=0)
    history, first_gradient = [],None
    for epoch in range(epochs):
        flip = ((torch.arange(len(indices))+epoch)%2==1)[:,None,None,None]
        a,b = torch.where(flip,inv_x,train_x),torch.where(flip,inv_p,train_p)
        losses = []
        for ids in torch.randperm(len(a)).split(batch):
            logits, trace = model(a[ids],b[ids],inspect=residual)
            loss = F.cross_entropy(logits.masked_fill(blocked,-1e4),train_y[ids],weight=balanced)
            if residual:
                loss = loss + .04*trace["residual_logits"].square().mean()
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            optimizer.zero_grad()
            loss.backward()
            if residual and first_gradient is None:
                first_gradient = float(model.readout.weight.grad.norm())
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        history.append(sum(losses)/len(losses))
    max_change = {}
    if residual:
        for key,v in model.named_parameters():
            m = key.split(".")[0]
            delta = float((v.detach()-initial[key]).abs().max())
            max_change[m] = max(max_change.get(m,0.),delta)
            if not v.requires_grad and delta != 0:
                raise RuntimeError(f"Frozen {key} changed")
        assert max_change["readout"]>0 and first_gradient>0
    model.eval()
    with torch.no_grad():
        logits = model(x[test],p30[test])[0].masked_fill(blocked,-1e4)
        val_loss = float(F.cross_entropy(logits,target[test],weight=balanced))
    return logits.argmax(-1).numpy(),dict(
        parameters=sum(p.numel() for p in model.parameters()),
        trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
        learning_rates=[group["lr"] for group in optimizer.param_groups], updates=epochs*math.ceil(len(indices)/batch),
        loss=history,validation_loss=val_loss,weight_decay=.01,gradient_clip=5.,
        residual_zero_start_verified=residual,first_residual_readout_gradient=first_gradient,parameter_change=max_change)


def snapshot(model,x,p,output,rows,frames,model_name):
    with torch.no_grad():
        logits,trace=model(x,p,inspect=True)
    path=output/f"{model_name}_{rows['segment_id']}.npz"
    values=dict(frame_ids=frames,logits=logits.numpy())
    for key,value in trace.items():
        if torch.is_tensor(value):
            values[key]=value.numpy()
        elif key=="scales":
            for n,scale in enumerate(value):
                for field, data in scale.items():
                    values[f"scale{n}_{field}"]=data.numpy() if torch.is_tensor(data) else np.asarray(data)
        elif isinstance(value,dict):
            for field,data in value.items():
                if torch.is_tensor(data):
                    values[f"{key}_{field}"]=data.numpy()
    np.savez_compressed(path,**values)
    return path.name


def spatial_audit(model,x,p):
    with torch.no_grad():
        pose,conf=x[:,:,JOINTS,:3],x[:,:,JOINTS,3]
        _,_,details=model.b(pose,motion(pose,conf),conf,inspect=True)
        valid=conf>0
        reports=[]
        eps=1e-3
        for scale in details["scales"]:
            cell,z=scale["cell"],scale["depth"]
            neighbors=(cell[...,None]==cell[...,None,:]) & (z[...,None]==z[...,None,:])
            neighbors=neighbors & valid[...,None] & valid[...,None,:] & ~torch.eye(len(JOINTS),dtype=torch.bool)
            center=scale["centers"][cell]
            q=(pose[...,:2]-center).norm(dim=-1)
            reconstructed=scale["residual"]+scale["used_center"]
            w=scale["xy_weights"][valid]
            reports.append(dict(pitch=scale["pitch"],cells=len(scale["centers"]),valid=int(valid.sum()),
                nearest_cell_collisions=int(neighbors.any(-1).sum()),
                nearest_xy_error_sum=float(q[valid].sum()),
                used_center_xyz_error_sum=float(scale["residual"].norm(dim=-1)[valid].sum()),
                effective_xy_cells_sum=float((-(w*w.clamp_min(1e-8).log()).sum(-1)).exp().sum()),
                center_plus_offset_max_reconstruction_error=float((reconstructed[valid]-pose[valid]).abs().max()),
                relative_offset_passed_to_model=model.b.use_offset,raw_slot_xyz_retained=True))
        # Fix other joints and move one visible joint across an edge midpoint.
        mid=model.b.hex.base.grid.centers
        p0=torch.zeros_like(pose[:1])
        c0=torch.zeros_like(conf[:1])
        c0[...,0]=.98; c0[...,1]=.95
        j0,j1=12,13
        midpoint=(mid[j0]+mid[j1])/2
        axis=F.normalize(mid[j1]-mid[j0],dim=0)
        p0[...,1,:2]=mid[j0]
        p0[...,0,:2]=midpoint-eps*axis
        left=model.b.hex(p0,torch.zeros_like(p0),c0)[0][...,0,:]
        p0[...,0,:2]=midpoint+eps*axis
        right=model.b.hex(p0,torch.zeros_like(p0),c0)[0][...,0,:]
        return reports,float((right-left).norm(dim=-1).mean())


def checks(x,p30,assets):
    torch.manual_seed(42)
    v2=HPMV2(ordered=True).eval()
    torch.manual_seed(42)
    hard=OrderedV3({},assets).eval()
    with torch.no_grad():
        torch.testing.assert_close(v2(x[:4],p30[:4])[0],hard(x[:4],p30[:4])[0],atol=1e-6,rtol=1e-6)
    modern=OrderedV3(MULTI,assets).eval()
    for g,pitch in zip(modern.b.hex.grids,MULTI["pitches"]):
        center=(g.qr==0).all(-1).nonzero().item()
        neighbors=g.centers[g.neighbors[center,1:]]
        step=(neighbors-g.centers[center]).norm(dim=-1)
        # Pointy hex apothem = sqrt(3)/2 * circumradius, one common edge per neighbor.
        spacing=pitch*math.sqrt(2/math.sqrt(3))
        expected=spacing/math.sqrt(3)
        apothem=expected*math.sqrt(3)/2
        torch.testing.assert_close(step,torch.full_like(step,2*apothem))
        a=torch.tensor([.25,.12],requires_grad=True)
        w=xy_weights(a,g.centers,pitch)
        torch.testing.assert_close(w.sum(),torch.ones(()))
        (w@g.centers).sum().backward()
        assert torch.isfinite(a.grad).all() and a.grad.norm()>0
    z=modern.b.hex.base.z_centers
    weight=z_weights(torch.tensor([-2.5,-1.5,.18,1.5,2.5]),z)
    torch.testing.assert_close(weight.sum(-1),torch.ones(5))
    assert torch.equal(reflect(reflect(x[:4])),x[:4])
    return dict(previous_hard_operator_matches_v2=True, hex_edges_share_apothem_boundary=True,
                xy_weights_sum_to_one_and_have_position_gradient=True,z_weights_sum_to_one=True,
                mirror_joint_exchange_involution=True)


def run(project,output):
    torch.set_num_threads(1)
    v2=project/"research_foundation/hpm_v2/run"
    raw,v3labels,definitions,entries,frames,xyz,conf=source_data(project)
    names=[row["label_name"] for row in definitions]
    x,p30,clocks=sample(frames,xyz,conf,entries)
    target=torch.tensor([int(row["study_id"]) for row in entries])
    groups=np.array([row["choreography_group"] for row in entries])
    main_results=json.loads((v2/"real_results.json").read_text(encoding="utf-8"))
    assert main_results["windows_sha256"]==digest(v3labels/"segments.csv")
    assert main_results["pose_sha256"]==digest(raw)
    old=read(v2/"real_predictions.csv")
    stored_models={MAIN:MAIN,"v1_hpm_gru":"I_hpm_gru","v2_ordered_concat":"ordered_concat"}
    def ordered_predict(key):
        rows={r["segment_id"]:r for r in old if r["model"]==key}
        return np.array([names.index(rows[r["segment_id"]]["prediction"]) for r in entries])
    oof={key:ordered_predict(value) for key,value in stored_models.items()}
    run_details={key:dict(source="verified v2 experiment artifact",
                          parameters=main_results["runs"][value]["parameters"],
                          trainable=main_results["runs"][value]["trainable"])
                 for key,value in stored_models.items()}
    assets=dict(bank=torch.load(v2/"depth_multiple.pt",weights_only=True),
                ranker=torch.load(output/"rank_temporal.pt",weights_only=True))
    (output/"checks.json").write_text(json.dumps(checks(x,p30,assets),indent=2),encoding="utf-8")
    specs=[*ORDERED,*RESIDUAL,*ABLATE,"relation_only_continue"]
    oof.update({name:np.full(len(x),-1,dtype=int) for name in specs})
    audit, traces={},[]
    for group in sorted(set(groups)):
        train,test=np.flatnonzero(groups!=group),np.flatnonzero(groups==group)
        assert set(target[train].tolist())==set(target.tolist())
        main,blocked,_,_=fit(MAIN,x,p30,target,train,14,True,42,None)
        with torch.no_grad():
            verified=main(x[test],p30[test])[0].masked_fill(blocked,-1e4).argmax(-1).numpy()
        np.testing.assert_array_equal(verified,oof[MAIN][test])
        for key in specs:
            torch.manual_seed(42)
            if key in ORDERED:
                model=OrderedV3(ORDERED[key],assets)
            elif key in RESIDUAL:
                options,joint=RESIDUAL[key]
                model=ResidualV3(copy.deepcopy(main),options,assets,joint=joint)
            elif key in ABLATE:
                model=RelationshipAblation(ABLATE[key])
            else:
                model=copy.deepcopy(main)
            pred, details=trainer(model,x,p30,target,train,test,14,
                                   main_joint=key=="v3_integrated_joint",residual=key in RESIDUAL,
                                   base_lr=.0004 if key=="relation_only_continue" else .004)
            oof[key][test]=pred
            run_details.setdefault(key,dict(source="new V3 experiment",folds=[]))["folds"].append(
                dict(group=group,**details))
            if key in ORDERED:
                rows,jump=spatial_audit(model,x[test],p30[test])
                audit.setdefault(key,[]).append(dict(group=group,scales=rows,boundary_jump=jump))
            for i in test:
                if key in CHOSEN_TRACES and entries[i]["segment_id"] in PICTURES:
                    file=snapshot(model,x[i:i+1],p30[i:i+1],output,entries[i],clocks[i],key)
                    traces.append(dict(model=key,segment=entries[i]["segment_id"],file=file,
                                       frame_ids=clocks[i].tolist(),prediction=names[oof[key][i]],
                                       actual=entries[i]["study_label"],group=group))
        print("Verified V3 block",group,flush=True)
    reports={}
    base=oof[MAIN]
    actual=target.numpy()
    for key,pred in oof.items():
        assert (pred>=0).all()
        old_ok,new_ok=base==actual,pred==actual
        detail=run_details[key]
        if "folds" in detail:
            detail.update({k:detail["folds"][0][k] for k in ("parameters","trainable")})
        reports[key]=dict(**metrics(actual,pred),**detail,
            fixed=int((~old_ok & new_ok).sum()),broken=int((old_ok & ~new_ok).sum()),
            unchanged_correct=int((old_ok & new_ok).sum()),wrong_to_other_wrong=int((~old_ok & ~new_ok & (base!=pred)).sum()))
        print(key,reports[key]["correct"],round(reports[key]["macro_f1"],3),flush=True)
    report=dict(labels=names,window_sha256=digest(v3labels/"segments.csv"),pose_sha256=digest(raw),
                runs=reports,trace_index=traces,folds=sorted(set(groups)),untrained_ids=[5,7,11],
                independent_accuracy=None,alpha=ResidualV3.alpha,train_epochs=14)
    (output/"real_results.json").write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    (output/"hex_audit.json").write_text(json.dumps(audit,indent=2,allow_nan=False),encoding="utf-8")
    write_csv(output/"predictions.csv",[
        dict(model=k,segment_id=row["segment_id"],group=groups[i],actual=names[actual[i]],
             relation_prediction=names[base[i]],prediction=names[pred[i]],
             changed=int(pred[i]!=base[i]),correct=int(pred[i]==actual[i]))
        for k,pred in oof.items() for i,row in enumerate(entries)])
    write_csv(output/"class_metrics.csv",[dict(model=k,label=names[i],**c)
              for k,r in reports.items() for i,c in enumerate(r["per_class"])])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("project",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    run(a.project,a.output)
