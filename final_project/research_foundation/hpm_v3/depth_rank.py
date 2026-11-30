"""Candidate selection on a fixed V2 bank with unseen synthetic test seeds."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "hpm_v2"))
from model_v2 import CandidateBank, masked_softmax, motion, relationship
from hpm_data import synthetic_sequences


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = nn.Linear(15, 12)
        self.temporal = nn.Conv1d(12, 12, 3, padding=1)
        self.rank = nn.Sequential(nn.Linear(21, 16), nn.GELU(), nn.Linear(16, 1))
        self.sign = nn.Linear(12, 1)
        self.magnitude = nn.Sequential(nn.Linear(21, 12), nn.GELU(), nn.Linear(12, 1))

    def forward(self, pose, conf, xyz, temporal=False):
        v = motion(pose, conf)
        rel = relationship(pose, conf)[..., :6].unsqueeze(-2).expand(-1,-1,pose.size(-2),-1)
        side = pose.new_tensor([1,-1,1,-1,1,-1,1,-1]).expand_as(conf)
        parent = pose[:, :, [6,7,0,1,2,3,7,6]]
        arm_distance = (pose-parent).norm(dim=-1)
        observed = torch.cat([pose, v, conf[...,None], side[...,None], arm_distance[...,None], rel], -1)
        mask = (conf > 0)[...,None]
        h = F.gelu(self.context(observed)) * mask
        if temporal:
            b,t,j,c = h.shape
            clock = h.permute(0,2,3,1).reshape(b*j,c,t)
            h = (h + F.gelu(self.temporal(clock)).reshape(b,j,c,t).permute(0,3,1,2)) * mask
        offset = xyz-pose[...,None,:]
        to_bone = xyz-parent[...,None,:]
        sign_logit = self.sign(h).squeeze(-1)
        feat = torch.cat([h[...,None,:].expand(-1,-1,-1,xyz.size(-2),-1),
                          offset, xyz, to_bone.norm(dim=-1,keepdim=True),
                          (xyz[...,2]-parent[...,None,2]).unsqueeze(-1),
                          (xyz[...,2]-pose[...,None,2]).abs().unsqueeze(-1)], -1)
        return self.rank(feat).squeeze(-1), sign_logit, self.magnitude(feat).squeeze(-1).tanh()*.12


def select(xyz, logits, valid, mode, sign=None, magnitude=None):
    ordering = logits.masked_fill(~valid,-1e4).argsort(dim=-1,descending=True)
    z = xyz[...,2]
    if mode == "sign":
        agree = (z >= 0) == (sign >= 0)[...,None]
        scores = logits + torch.where(agree, 0., -8.)
        ordering = scores.masked_fill(~valid,-1e4).argsort(dim=-1,descending=True)
    probability = masked_softmax(logits,valid)
    index = ordering[..., :1]
    if mode == "average":
        return (xyz*probability[...,None]).sum(-2), ordering, probability
    top = xyz.gather(-2,index[...,None].expand(*index.shape,3)).squeeze(-2)
    if mode == "sign":
        dz = magnitude.gather(-1,index).squeeze(-1)
        corrected = (top[...,2].abs()+dz).clamp_min(1e-4) * torch.where(top[...,2]>=0,1.,-1.)
        top = torch.cat([top[...,:2],corrected[...,None]],-1)
    if mode == "topk":
        in_top = ordering.argsort(-1) < 3
        same_mode = (z >= 0) == (top[...,2] >= 0)[...,None]
        probability = masked_softmax(logits,valid & in_top & same_mode)
        return (xyz * probability[...,None]).sum(-2),ordering,probability
    # Hard inference only. The ranker is trained with the differentiable ranking loss.
    hard = torch.zeros_like(logits).scatter_(-1,index,1.) * valid
    return top * valid.any(-1)[...,None], ordering, hard


def loss_value(model, bank, part, style):
    x, c, y = (part[k] for k in ("pose","confidence","target"))
    with torch.no_grad():
        cand = bank(x,c)["xyz"]
    rank, sign, mag = model(x,c,cand,temporal=style=="temporal")
    truth = y[...,2]
    error = (cand[...,2]-truth[...,None]).abs()
    rank_target = (-error/.15).softmax(-1)
    loss = -(rank_target*rank.log_softmax(-1)).sum(-1).mean()
    if style=="sign":
        eligible = truth.abs() > .05
        loss = loss + .8*F.binary_cross_entropy_with_logits(sign[eligible],(truth[eligible]>=0).float())
        nearest = error.argmin(-1,keepdim=True)
        raw = cand[...,2].gather(-1,nearest).squeeze(-1)
        reg = raw.abs()+mag.gather(-1,nearest).squeeze(-1)
        loss = loss + F.smooth_l1_loss(reg, truth.abs(), beta=.12)
    if style=="temporal":
        used = (cand[...,2]*rank.softmax(-1)).sum(-1)
        loss = loss + .7*F.smooth_l1_loss(used.diff(dim=1),truth.diff(dim=1),beta=.12)
    return loss


def metrics(bank, model, data, stress, mode, style):
    x, c, truth = (data[k] for k in ("pose","confidence","target"))
    p = bank(x,c)
    xyz, valid = p["xyz"], p["valid"]
    if model is None:
        scores, sign, mag = p["logits"], None, None
    else:
        scores, sign, mag = model(x,c,xyz,temporal=style=="temporal")
    estimate, order, w = select(xyz,scores,valid,mode,sign,mag)
    mask = data["stress_mask"] if stress else torch.ones_like(data["stress_mask"])
    z, y = xyz[...,2], truth[...,2]
    chosen = estimate[...,2]
    error = (z-y[...,None]).abs()
    best = error.argmin(-1)
    ranked = (order==best[...,None]).long().argmax(-1)+1
    opposite = ((w*(z < 0)).sum(-1) >= .2) & ((w*(z >= 0)).sum(-1) >= .2)
    between = (z-chosen[...,None]).abs().min(-1).values > .10
    decisive = mask & (y.abs() > .05)
    top3 = error.gather(-1,order[...,:3]).min(-1).values
    diff_error = (chosen.diff(dim=1)-y.diff(dim=1)).abs()
    return dict(samples=int(mask.sum()), raw_mae_cm=float((x[...,2]-y).abs()[mask].mean()*31),
                oracle_all_cm=float(error.min(-1).values[mask].mean()*31),
                top3_oracle_cm=float(top3[mask].mean()*31), mae_cm=float((chosen-y).abs()[mask].mean()*31),
                best_candidate_mean_rank=float(ranked[mask].float().mean()),
                best_candidate_hit1=float((ranked[mask]==1).float().mean()),
                sign_accuracy=float((chosen[decisive].sign()==y[decisive].sign()).float().mean()),
                sign_samples=int(decisive.sum()), mixed_sign_gap_count=int((opposite & between & mask).sum()),
                temporal_delta_mae_cm=float(diff_error[(mask[:,1:] & mask[:,:-1])].mean()*31),
                temporal_pair_samples=int((mask[:,1:] & mask[:,:-1]).sum()))


def run(bank_path, out):
    torch.set_num_threads(1)
    out.mkdir(parents=True,exist_ok=True)
    bank = CandidateBank("multiple")
    bank.load_state_dict(torch.load(bank_path,map_location="cpu",weights_only=True))
    bank.eval().requires_grad_(False)
    a = synthetic_sequences(96,812,"train")
    b = synthetic_sequences(96,813,"train",stress=True)
    data = {k:torch.cat([a[k],b[k]]) for k in a}
    tests = {"standard":synthetic_sequences(48,1317,"test"),
             "stress":synthetic_sequences(48,1763,"stress",stress=True)}
    models, history = {}, {}
    for name in ("rank","sign","temporal"):
        torch.manual_seed(42)
        model = Ranker()
        optimizer = torch.optim.AdamW(model.parameters(),lr=.004)
        curve = []
        for _ in range(24):
            totals = []
            for ids in torch.randperm(len(data["pose"])).split(12):
                loss = loss_value(model,bank,{k:v[ids] for k,v in data.items()},name)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                totals.append(float(loss.detach()))
            curve.append(sum(totals)/len(totals))
        model.eval()
        torch.save(model.state_dict(),out/f"rank_{name}.pt")
        models[name],history[name]=model,curve
    checks = [
        ("v2_weighted",None,"average",""), ("v2_top1",None,"top1",""), ("v2_top3_same_mode",None,"topk",""),
        ("rank_weighted",models["rank"],"average","rank"), ("rank_top1",models["rank"],"top1","rank"),
        ("rank_top3_same_mode",models["rank"],"topk","rank"),
        ("sign_then_depth",models["sign"],"sign","sign"),
        ("temporal_rank_top1",models["temporal"],"top1","temporal"),
        ("temporal_rank_top3_same_mode",models["temporal"],"topk","temporal"),
    ]
    report = {}
    with torch.no_grad():
        for key,model,mode,style in checks:
            report[key] = {s:metrics(bank,model,d,s=="stress",mode,style) for s,d in tests.items()}
    summary = dict(training_seeds=[812,813], test_seeds=[1317,1763], test_sequences_per_condition=48,
                   synthetic_unit="cm assuming 31cm shoulder width", candidate_bank="frozen V2 multiple",
                   real_video_metric=None, loss=history, methods=report)
    (out/"depth_results.json").write_text(json.dumps(summary,indent=2,allow_nan=False),encoding="utf-8")
    print({k:round(v["stress"]["mae_cm"],2) for k,v in report.items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("bank",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    run(args.bank,args.out)
