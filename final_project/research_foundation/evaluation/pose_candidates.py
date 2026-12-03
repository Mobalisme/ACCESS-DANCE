"""Re-score the exact same RGB-only Square candidates from existing V4 weights."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

V4=Path(__file__).resolve().parents[1]/"hpm_field_v4"
sys.path.insert(0,str(V4))
from experiment import CompetitionField, batch, original
from prepare import JOINTS


@torch.no_grad()
def freeze(model, rows, device):
    result=[]
    for start in range(0,len(rows),32):
        image,target=batch(rows[start:start+32],device)
        logits,sites=model(image,0.)
        top,indices=logits.topk(16,dim=-1)
        points=sites.gather(2,indices[...,None].expand(-1,-1,-1,2))
        result.append((top,points,target,indices))
    return tuple(torch.cat(values) for values in zip(*result))


def feature_matrix(logits,points):
    """Isolate neighborhood evidence from the original candidate score."""
    distance=torch.cdist(points,points)
    affinity=torch.exp(-.5*(distance/4.)**2)
    mask=torch.eye(distance.shape[-1],device=distance.device,dtype=torch.bool)
    affinity=affinity.masked_fill(mask,0.)
    probability=logits.softmax(-1)
    support=(affinity*probability.unsqueeze(-2)).sum(-1)
    gap=(logits-logits[:,:,:1]).clamp(min=-8.)
    return torch.stack((gap,support),dim=-1), support


def train_selector(logits,points,target, *, soft):
    features,_=feature_matrix(logits,points)
    finite=torch.isfinite(target).all(-1)
    distances=(points-target.nan_to_num()[:,:,None]).norm(dim=-1)
    if soft:
        labels=(-distances/2.).softmax(-1)
    else:
        labels=nn.functional.one_hot(distances.argmin(-1),num_classes=points.shape[2]).float()
    weights=nn.Parameter(torch.zeros(2,device=logits.device))
    opt=torch.optim.AdamW([weights],lr=.03,weight_decay=0)
    for step in range(160):
        adjusted=logits+features@weights
        cross_entropy=-(labels*adjusted.log_softmax(-1)).sum(-1)
        loss=cross_entropy[finite].mean()+.025*weights.square().sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return weights.detach()


def metrics(points,target,score, *, average=False):
    candidates=(points-target[:,:,None]).norm(dim=-1)
    oracle=candidates.min(-1).values
    finite=torch.isfinite(target).all(-1)
    if average:
        prediction=(points*score.softmax(-1)[...,None]).sum(2)
    else:
        choice=score.argmax(-1)
        prediction=points.gather(2,choice[:,:,None,None].expand(-1,-1,1,2)).squeeze(2)
    error=(prediction-target).norm(dim=-1)
    near=finite & (oracle<=4)
    def avg(values,mask):
        return float(values[mask].mean()) if mask.any() else None
    return dict(
        mean_crop_px=avg(error,finite),
        median_crop_px=float(error[finite].median()) if finite.any() else None,
        oracle_crop_px=avg(oracle,finite),
        signed_delta_from_discrete_oracle_crop_px=avg(error-oracle,finite),
        valid_joints=int(finite.sum()),oracle_within_4px=int(near.sum()),
        chosen_within_4px_if_available=avg((error<=4).float(),near),
        per_joint={name:avg(error[:,j],finite[:,j]) for j,name in enumerate(JOINTS)},
        joint_mean_crop_px_when_candidate_exists=avg(error,near),
        decoder="softmax expectation" if average else "choose one frozen candidate",
    )


def test_seed(run,groups,seed,device,out):
    checkpoint=run/f"matched_A_seed{seed}_round0.pt"
    artifact=torch.load(checkpoint,map_location=device,weights_only=True)
    if float(artifact["strength"])!=0.:
        raise ValueError(f"{checkpoint.name} is not the neutral Square baseline")
    model=CompetitionField().to(device)
    model.load_state_dict(artifact["state"])
    model.eval()
    train_logits,train_points,train_target,_=freeze(model,groups["train"],device)
    logits,points,target,sites=freeze(model,groups["dev"],device)
    matrix,support=feature_matrix(logits,points)
    methods={"max_logit":metrics(points,target,logits),"softmax_mean":metrics(points,target,logits,average=True),
             "local_support_fixed":metrics(points,target,logits+support)}
    for name,soft in (("hard_ranking_target",False),("soft_distance_target",True)):
        weights=train_selector(train_logits,train_points,train_target,soft=soft)
        methods[name]=metrics(points,target,logits+matrix@weights)
        methods[name]["learned_delta_weights"]=weights.cpu().tolist()
    np.savez_compressed(out/f"candidates_{seed}.npz",logits=logits.cpu().numpy(),positions=points.cpu().numpy(),
                        grid_index=sites.cpu().numpy(),target_crop_xy=target.cpu().numpy(),
                        frame=[row[3] for row in groups["dev"]],group=[row[2] for row in groups["dev"]])
    return dict(seed=seed,checkpoint=checkpoint.name,sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                candidate_count=16,results=methods)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=parser.parse_args()
    protocol=json.loads((args.run/"protocol.json").read_text(encoding="utf8"))
    if protocol.get("final_test_used") is not False:
        raise ValueError("Expected a protected final test in V4")
    groups=original()
    if sorted((r[2],r[3]) for r in groups["dev"])!=sorted(map(tuple,protocol["dev_frames"])):
        raise ValueError("Development split no longer matches the V4 run")
    fit_ids=sorted(r[3] for r in groups["train"])
    if fit_ids!=sorted(protocol["original_split"]["training_frames"]):
        raise ValueError("Training split no longer matches the V4 run")
    args.out.mkdir(parents=True,exist_ok=False)
    device=torch.device(args.device)
    torch.set_num_threads(2)
    trials=[test_seed(args.run,groups,seed,device,args.out) for seed in protocol["seeds"]]
    means={method:float(np.mean([result["results"][method]["mean_crop_px"] for result in trials]))
           for method in trials[0]["results"]}
    payload=dict(
        reference_source="pseudo",split="dev",selected_independent_test=False,
        score_space="128x128 existing subject crop",candidate_generator="frozen V4 Square with strength 0",
        zero_additional_teacher_inputs_for_decoding=True,rank_fit_source="original training pseudo targets",
        means=means,trials=trials,
    )
    (args.out/"pose_candidates.json").write_text(json.dumps(payload,indent=2,allow_nan=False),encoding="utf8")
    print(json.dumps(means,indent=2),flush=True)


if __name__=="__main__":
    main()
