"""Train the existing Square model with true public joints and frozen project pseudo labels."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import sys

from PIL import Image
import cv2
import numpy as np
import torch

from pose_data import ROOT,UPPER,WORK,write_json

sys.path[:0]=[str(ROOT.parent/"hpm_field_v4"),str(ROOT.parent/"evaluation")]
from experiment import CompetitionField, batch, objective, original
from score import score_pose


def public_set(path,split):
    names=tuple(UPPER)
    people=defaultdict(list)
    with path.open(newline="",encoding="utf8") as file:
        for row in csv.DictReader(file):
            if row["split"]!=split or row["annotation_method"]!="human":
                raise ValueError(f"Unexpected split or target in {path}")
            if row["joint"] in names:
                people[row["recording"],row["person"]].append(row)
    output=[]
    for person,rows in people.items():
        first=rows[0]
        by={row["joint"]:row for row in rows}
        if set(by)!=set(names) or len(rows)!=len(names):
            raise ValueError(f"Missing or duplicated joints for {person}")
        x,y,w,h=json.loads(first["bbox"])
        side=max(w,h)*1.25
        scale=128/side
        offset=np.array([x+(w-side)/2,y+(h-side)/2],dtype=np.float32)
        transform=np.column_stack((np.eye(2,dtype=np.float32)*scale,-offset*scale))
        with Image.open(first["image"]) as image:
            rgb=np.asarray(image.convert("RGB"))
        crop=cv2.warpAffine(rgb,transform,(128,128),flags=cv2.INTER_LINEAR)
        raw=np.array([[float(by[name]["x_px"]),float(by[name]["y_px"])] if by[name]["x_px"] else [np.nan,np.nan]
                      for name in names],dtype=np.float32)
        point=(raw-offset)*scale
        outside=((point<0)|(point>=128)).any(-1)
        point[outside]=np.nan
        if split=="train" and not np.isfinite(point).all(-1).any():
            continue
        output.append((crop,point,person[0],0,offset,scale,tuple(by[j] for j in names)))
    if not output:
        raise ValueError(f"No eligible data: {path}")
    return output


def fit(rows,steps,seed,strength,device):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=CompetitionField().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    net.train()
    for _ in range(steps):
        ids=rng.choice(len(rows),size=min(len(rows),16),replace=False)
        x,y=batch([rows[i] for i in ids],device)
        logits,positions=net(x,strength)
        loss=objective(logits,positions,y)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training objective")
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


@torch.no_grad()
def measure(net,strength,rows,device):
    net.eval()
    predictions=[]
    oracle=[]
    selected=[]
    for start in range(0,len(rows),32):
        group=rows[start:start+32]
        x,_=batch(group,device)
        logits,points=net(x,strength)
        top=logits.topk(16,dim=-1).indices
        chosen=points.gather(2,top[...,None].expand(-1,-1,-1,2)).cpu().numpy()
        for candidates,row in zip(chosen,group):
            original_pixels=candidates/row[5]+row[4]
            for positions,ref in zip(original_pixels,row[6]):
                prediction={k:ref[k] for k in ("recording","person","frame","joint")}
                prediction.update(x_px=str(positions[0,0]),y_px=str(positions[0,1]))
                predictions.append(prediction)
                if ref["x_px"]:
                    truth=[float(ref[key]) for key in ("x_px","y_px")]
                    error=np.linalg.norm(positions-truth,axis=-1)/float(ref["scale_px"])
                    oracle.append(float(error.min()))
                    selected.append(float(error[0]))
    close=np.asarray(oracle)<=.05
    return predictions,dict(top16_oracle_mean_normalized=float(np.mean(oracle)),
                            oracle_within_pck005=int(close.sum()),
                            selected_within_pck005_if_available=float((np.asarray(selected)[close]<=.05).mean())
                            if close.any() else None)


def teacher_baselines(holdouts,out):
    pose_dir=ROOT.parents[1]/"access_dance_final/hpm_pose"
    sys.path[:0]=[str(pose_dir),str(ROOT.parent/"hpm_field/.runtime")]
    import mediapipe as mp
    import onnxruntime as ort
    from compare_pose import JOINTS, infer_rtm, mediapipe_on_crop, subject_crop

    teacher_model=ROOT.parent/"hpm_field/models/rtmpose-m.onnx"
    session=ort.InferenceSession(str(teacher_model),providers=["CPUExecutionProvider"])
    reports=[]
    with mp.solutions.pose.Pose(static_image_mode=True,model_complexity=2,min_detection_confidence=.5) as tracker:
        for name,reference in holdouts.items():
            tracked={"RTMPose":[],"MediaPipe":[]}
            truth=[joint for row in reference for joint in row[6]]
            for row in reference:
                ref=row[6]
                first=ref[0]
                with Image.open(first["image"]) as image:
                    rgb=np.asarray(image.convert("RGB"))
                x,y,w,h=json.loads(first["bbox"])
                crop,affine=subject_crop(rgb,np.array([x,y,x+w,y+h]))
                observed={"RTMPose":infer_rtm(session,crop,affine),
                          "MediaPipe":mediapipe_on_crop(tracker,crop,affine)}
                for tool,joints in observed.items():
                    for target in ref:
                        index=list(JOINTS).index(target["joint"])
                        point=joints[index][:2]
                        result={k:target[k] for k in ("recording","person","frame","joint")}
                        result.update(x_px=str(point[0]),y_px=str(point[1]))
                        tracked[tool].append(result)
            for tool,predictions in tracked.items():
                with (out/f"{tool}_{name}_predictions.csv").open("x",encoding="utf8",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=tuple(predictions[0]))
                    writer.writeheader()
                    writer.writerows(predictions)
                reports.append(dict(condition=f"F/{tool}",data=name,score=score_pose(truth,predictions,"test","human")))
    write_json(out/"teacher_results.json",reports)


def run(data,out,baseline,steps,seeds,teachers,full_steps=0):
    if not torch.cuda.is_available():
        raise RuntimeError("Square training requires the existing CUDA environment")
    device=torch.device("cuda:0")
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    human=public_set(data/"train2017/joints.csv","train")
    pseudo=original()["train"]
    holdout={"coco2017_val":public_set(data/"val2017/joints.csv","test")}
    if (data/"uiw/joints.csv").is_file():
        holdout["uiw_sample"]=public_set(data/"uiw/joints.csv","test")
    n=min(len(human),len(pseudo))
    out.mkdir(parents=True,exist_ok=False)
    protocol=dict(training_budget=n,steps=steps,seeds=seeds,held_out=sorted(holdout),
                  full_condition=dict(people=len(human),steps=full_steps) if full_steps else None,
                  fixed_decoder="top1",normalizer="max side of annotated person box",
                  purpose="bbox-conditioned 2D benchmark; pretraining exposure not independently audited")
    write_json(out/"protocol.json",protocol)
    results=[]
    for seed in seeds:
        rng=np.random.default_rng(seed)
        h=[human[i] for i in rng.permutation(len(human))[:n]]
        p=[pseudo[i] for i in rng.permutation(len(pseudo))[:n]]
        mix=h[:n//2]+p[:n-n//2]
        plan=[("A",None,0.),("B",h,0.),("C",p,0.),("D",mix,0.),("E",mix,1.)]
        if full_steps:
            # 2026-12-09: unmatched condition — every COCO person, not capped at the pseudo-label count.
            plan.append(("B_full",human,0.))
        for kind,rows,strength in plan:
            if rows is None:
                checkpoint=baseline/f"matched_A_seed{seed}_round0.pt"
                weights=torch.load(checkpoint,map_location=device,weights_only=True)
                if weights["strength"]!=0.:
                    raise ValueError(f"Unexpected Square baseline strength: {checkpoint}")
                model=CompetitionField().to(device)
                model.load_state_dict(weights["state"])
            else:
                model=fit(rows,full_steps if kind=="B_full" else steps,seed,strength,device)
                torch.save(dict(state=model.state_dict(),strength=strength),out/f"{kind}_{seed}.pt")
            for dataset,reference in holdout.items():
                pred,candidates=measure(model,strength,reference,device)
                actual=[row for person in reference for row in person[6]]
                score=score_pose(actual,pred,"test","human")
                file=out/f"{kind}_{seed}_{dataset}_predictions.csv"
                with file.open("x",encoding="utf8",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=tuple(pred[0]))
                    writer.writeheader()
                    writer.writerows(pred)
                results.append(dict(condition=kind,seed=seed,data=dataset,candidates=candidates,score=score))
                print(kind,seed,dataset,score["overall"],flush=True)
    write_json(out/"pose_results.json",results)
    if teachers:
        teacher_baselines(holdout,out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--baseline",type=Path,required=True)
    parser.add_argument("--steps",type=int,default=400)
    parser.add_argument("--seeds",type=int,nargs="+",default=[416,417])
    parser.add_argument("--teachers",action="store_true")
    parser.add_argument("--full-steps",type=int,default=0,help="also train B_full on all public people for this many steps")
    args=parser.parse_args()
    if not 1<=args.steps<=5000 or not 1<=len(set(args.seeds))==len(args.seeds)<=4:
        parser.error("Use 1..5000 steps and 1..4 distinct seeds")
    args.out.resolve().relative_to(WORK.resolve())
    if not 0<=args.full_steps<=50000:
        parser.error("--full-steps must be 0..50000")
    run(args.data,args.out,args.baseline,args.steps,args.seeds,args.teachers,args.full_steps)
