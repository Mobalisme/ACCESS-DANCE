"""Produce V5 research artifacts in a fresh run directory."""
import argparse
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from action_model import FOCUS, experiment, merge_candidates, streams, windows
from data import CLIPS, ROOT, RATES, V3, V4, clip_crops, load_sources, read_json, write_json
from pose_probe import clip_pivots, open_csv, synthetic


def inspect_v4(folder, sources):
    previous=read_json(folder/"audit.json")
    trials=[]
    with (folder/"weights/trials.jsonl").open(encoding="utf8") as handle:
        for line in handle:
            row=json.loads(line)
            checkpoint=folder/"weights"/(row["trial"]+".pt")
            saved=torch.load(checkpoint,map_location="cpu",weights_only=True)
            if "state" not in saved or not saved["state"]:
                raise ValueError(f"Missing weights in {checkpoint}")
            trials.append(dict(trial=row["trial"],checkpoint=checkpoint.name,mean_crop_px=row["result"]["mean"]))
    report=read_json(folder/"sampling/sampling_report.json")
    for rate in RATES:
        for clip,variants in sources.items():
            if report[clip]["sample_rates"][str(rate)]["unique_frames"]!=len(variants[rate][0]):
                raise ValueError(f"Sampling report differs from actual NPZ for {clip}/{rate}")
    return {
        "directories":{p.relative_to(folder).as_posix():p.stat().st_size for p in sorted(folder.rglob("*")) if p.is_file()},
        "saved_v4_audit_issue_count":len(previous["issues"]),
        "saved_v4_audit_issues":previous["issues"],"recording_coverage":previous["pseudo"],
        "saved_video_decode":previous["videos"],"weight_trials":trials,
        "sampling_report":report,
    }


def roi_check(clip,variant,frames,pose):
    ids,time,_,_=variant
    indices=(11,12,13,14,15,16,23,24)
    swapped=np.array([1,0,3,2,5,4,7,6])
    with np.load(V3/"runs/recorded_clean"/f"{clip}.npz",allow_pickle=False) as z:
        clock=z["pts_seconds"]
        transforms=next(z[key] for key in ("source_from_input","affine","aff","affines","affine_to_source") if key in z)
    differences=[]
    errors=[]
    for i in np.linspace(0,len(ids)-1,16,dtype=int):
        rgb=frames[int(ids[i])]
        if rgb.shape!=(128,128,3):
            raise ValueError("MediaPipe V5 expects square crop input")
        a=pose.process(rgb)
        b=pose.process(np.ascontiguousarray(rgb[:,::-1]))
        if a.pose_landmarks is None or b.pose_landmarks is None:
            continue
        def keypoints(result):
            marks=result.pose_landmarks.landmark
            return np.array([(128*marks[j].x,128*marks[j].y,marks[j].visibility) for j in indices])
        plain=keypoints(a)
        flipped=keypoints(b)[swapped]
        flipped[:,0]=128-flipped[:,0]
        visible=(plain[:,2]>=.5)&(flipped[:,2]>=.5)
        if not visible.any():
            continue
        differences.extend(np.linalg.norm(plain[visible,:2]-flipped[visible,:2],axis=-1))
        matrix=transforms[np.argmin(np.abs(clock-time[i])),:2,:3]
        point=plain[visible,:2]
        source=point@matrix[:,:2].T+matrix[:,2]
        restored=np.linalg.solve(matrix[:,:2],(source-matrix[:,2]).T).T
        errors.extend(np.linalg.norm(restored-point,axis=-1))
    return dict(frames_attempted=16,visible_pairs=len(differences),
                median_flip_disagreement_crop_px=float(np.median(differences)) if differences else None,
                affine_round_trip_max_crop_px=float(max(errors)) if errors else None)


def summarize_pivots(path):
    with path.open(newline="",encoding="utf8") as file:
        rows=list(csv.DictReader(file))
    groups={}
    for clip in CLIPS:
        for elbow in ("left","right"):
            eligible=[r for r in rows if r["clip"]==clip and r["elbow"]==elbow]
            accepted=[r for r in eligible if r["dynamic_to_mp_crop_px"]]
            groups[f"{clip}/{elbow}"]=dict(
                reference_valid=len(eligible),accepted=len(accepted),
                coverage=len(accepted)/len(eligible) if eligible else None,
                dynamic_mean_crop_px=float(np.mean([float(r["dynamic_to_mp_crop_px"]) for r in accepted]))
                                     if accepted else None,
                matched_carry_forward_mean_crop_px=float(np.mean([float(r["carry_forward_to_mp_crop_px"]) for r in accepted]))
                                                   if accepted else None,
            )
    return groups


def summarize_coverage(windows_by_clip, segments_by_clip):
    report={}
    for label in FOCUS:
        videos=[clip for clip in CLIPS if segments_by_clip[clip][label]]
        report[label]={"independent_candidate_intervals":sum(len(segments_by_clip[c][label]) for c in videos),
                       "clips_with_candidates":videos,"recording_families_with_candidates":sorted({CLIPS[c] for c in videos}),
                       "positive_windows":int(sum(row["target"][FOCUS.index(label)] for rows in windows_by_clip.values()
                                                  for row in rows)),
                       "human_verified_training_examples":0}
    return report


def manual_label_inventory():
    """Read an unambiguous 30-entry catalog if present; never rewrite it."""
    annotations=ROOT.parents[1]/"access_dance_final"/"annotations"
    found={}
    for path in annotations.glob("*.json"):
        if path.stat().st_size>200_000:
            continue
        raw=read_json(path)
        items=raw.get("labels") if isinstance(raw,dict) else raw
        if not isinstance(items,list) or len(items)!=30:
            continue
        names=[item if isinstance(item,str) else item.get("name") if isinstance(item,dict) else None
               for item in items]
        if all(isinstance(name,str) and name for name in names) and len(set(names))==30:
            found[str(path)]=names
    if len({tuple(values) for values in found.values()})==1:
        return {"catalog_files":sorted(found),"labels":[{
            "name":label,"included_in_v5_proxy_experiment":label in FOCUS,
            "human_verified_training_count_in_this_experiment":0,
        } for label in next(iter(found.values()))]}
    return {"catalog_files":sorted(found),"labels":None,"scanned_directory":str(annotations)}


def screen(trials):
    """Shortlist tests only if both held-family folds support the change."""
    folds=sorted(set(row["held_family"] for row in trials))
    scores={}
    for row in trials:
        if row["macro_f1"] is not None:
            key=(row["rate"],row["view"],row["held_family"])
            scores.setdefault(key,[]).append(row["macro_f1"])
    configurations=sorted({(row["rate"],row["view"]) for row in trials})
    results=[]
    for rate,view in configurations:
        deltas={}
        for family in folds:
            baseline=scores.get((15,"K",family),[])
            trial=scores.get((rate,view,family),[])
            if len(trial)==len(baseline) and len(trial)>=2:
                deltas[family]=float(np.mean(trial)-np.mean(baseline))
        next_test=(len(deltas)==len(folds) and len(folds)>=2 and
                   min(deltas.values())>=0 and np.mean(list(deltas.values()))>=.02)
        results.append(dict(rate=rate,view=view,delta_macro_f1_by_held_family=deltas,
                            shortlist_for_independent_validation=bool(next_test)))
    return {"baseline":"15Hz structural-only","minimum_mean_delta":.02,
            "status":"proxy development screening, not independent validation","configurations":results}


def render_model_demo(rows,clip,out):
    entries=[row for row in rows if row["clip"]==clip]
    fps=12.
    cap=cv2.VideoCapture(str(V3/"recorded_clips"/f"{clip}.webm"))
    writer=None
    last=-1.
    previous=None
    tick=0
    try:
        while True:
            ok,image=cap.read()
            if not ok:
                break
            pts=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not np.isfinite(pts) or pts<last:
                raise ValueError(f"Invalid rendering timestamp {pts} in {clip}")
            last=pts
            if writer is None:
                h,w=image.shape[:2]
                writer=cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*"mp4v"),fps,(w,h))
                if not writer.isOpened():
                    raise OSError(out)
            while tick/fps<pts:
                time=tick/fps
                active=[row for row in entries if row["start"]<=time<row["end"]]
                values={label:float(np.mean([r["scores"][label] for r in active])) for label in FOCUS} if active else {}
                predicted=[label for label,value in sorted(values.items(),key=lambda item:-item[1]) if value>=.5]
                canvas=(previous if previous is not None else image).copy()
                for i,text in enumerate(["V5 held-recording model | pseudo-label training",
                                         ", ".join(predicted[:4]) if predicted else "Unresolved"]):
                    y=42+28*i
                    cv2.putText(canvas,text,(18,y),cv2.FONT_HERSHEY_SIMPLEX,.7,(10,10,10),4)
                    cv2.putText(canvas,text,(18,y),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),1)
                writer.write(canvas)
                tick+=1
            previous=image
    finally:
        cap.release()
        if writer is not None:
            writer.release()
    if tick<2:
        raise ValueError(f"No playable output for {clip}")


def run(followup,out,seeds,epochs,device,make_demo):
    out.mkdir(parents=True,exist_ok=False)
    cv2.setNumThreads(2)
    torch.set_num_threads(2)
    write_json(out/"python_synthetic_pivots.json",synthetic())
    sources=load_sources(followup)
    write_json(out/"v4_followup_audit.json",inspect_v4(followup,sources))
    source_labels=read_json(followup/"sampling/action_review_15hz.json")
    segment_groups={clip:merge_candidates(source_labels[clip]["segments"]) for clip in CLIPS}
    windows_by_clip={}
    roi={}
    from mediapipe import solutions
    with ExitStack() as stack:
        tracker=stack.enter_context(solutions.pose.Pose(static_image_mode=True,model_complexity=1))
        pivot_writer=open_csv(out/"real_elbow_pivots.csv",stack)
        for clip,variants in sources.items():
            crops=clip_crops(clip,variants)
            roi[clip]=roi_check(clip,variants[15],crops,tracker)
            clip_pivots(clip,variants[15],crops,pivot_writer)
            features={rate:streams(variant,crops) for rate,variant in variants.items()}
            windows_by_clip[clip]=windows(clip,variants,features,segment_groups[clip])
            print(clip,len(windows_by_clip[clip]),"shared windows",flush=True)
    write_json(out/"roi_audit.json",roi)
    write_json(out/"coverage.json",{"priority_actions":summarize_coverage(windows_by_clip,segment_groups),
                                     "existing_catalog":manual_label_inventory(),
                                     "excluded_final_test":True,"labels":"V4 15Hz unverified candidates"})
    write_json(out/"real_elbow_pivot_summary.json",summarize_pivots(out/"real_elbow_pivots.csv"))
    write_json(out/"roi_check.json",roi)
    trials,demo=experiment(sum(windows_by_clip.values(),[]),out,device,seeds,epochs)
    write_json(out/"action_trials.json",trials)
    write_json(out/"screening.json",screen(trials))
    write_json(out/"demo_predictions.json",demo)
    if make_demo:
        for clip in CLIPS:
            count=sum(row["clip"]==clip for row in demo)
            if count:
                render_model_demo(demo,clip,out/f"{clip}_v5_predictions.mp4")
    print(out,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--followup",type=Path,default=V4/"runs/followup_20261203_221528_644")
    p.add_argument("--out",type=Path)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--seed",nargs="+",type=int,default=[416,417])
    p.add_argument("--cpu",action="store_true")
    p.add_argument("--skip-demo",action="store_true")
    args=p.parse_args()
    if not 1<=args.epochs<=40 or len(args.seed)>4 or len(set(args.seed))!=len(args.seed):
        p.error("Use 1..40 epochs and 1..4 distinct seeds")
    if not args.cpu and not torch.cuda.is_available():
        p.error("CUDA is unavailable. Use the ai_ml_final environment or pass --cpu for a smoke run.")
    path=args.out or ROOT/"runs"/datetime.now().strftime("real_%Y%m%d_%H%M%S_%f")
    run(args.followup,path,args.seed,args.epochs,torch.device("cpu" if args.cpu else "cuda:0"),not args.skip_demo)
