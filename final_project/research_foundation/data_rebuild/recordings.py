"""Probe new recordings and optionally extract timestamped MediaPipe pseudo labels."""
import argparse
from collections import Counter
import csv
import hashlib
import json
import math
from pathlib import Path
import importlib.util
import sys

from pose_data import ROOT,WORK,write_json


VIDEO_SUFFIXES={".mp4",".mov",".avi",".mkv",".webm"}


def file_sha(path):
    digest=hashlib.sha256()
    with path.open("rb") as file:
        while chunk:=file.read(1024*1024):
            digest.update(chunk)
    return digest.hexdigest()


def probe(path,out,rate,tracker,group):
    import cv2
    import numpy as np
    cap=cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise OSError(f"Cannot open {path}")
    frames=0
    prior=-1.
    times=[]
    invalid=0
    sampled=0
    unknown=0
    size=None
    motion=[]
    motion_times=[]
    try:
        while True:
            ok,bgr=cap.read()
            if not ok:
                break
            frame=frames
            frames+=1
            if size is None:
                size=list(bgr.shape[:2][::-1])
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(t) or t<=prior:
                invalid+=1
                continue
            if prior>=0:
                times.append(t-prior)
            prior=t
            if tracker is None or (sampled and t<next_time-1e-8):
                continue
            if not sampled:
                next_time=t
            while next_time<=t+1e-8:
                next_time+=1/rate
            h,w=bgr.shape[:2]
            side=max(h,w)
            top,left=(side-h)//2,(side-w)//2
            square=np.zeros((side,side,3),dtype=np.uint8)
            square[top:top+h,left:left+w]=bgr
            image=cv2.resize(square,(320,320),interpolation=cv2.INTER_AREA)
            pose=tracker.process(cv2.cvtColor(image,cv2.COLOR_BGR2RGB)).pose_landmarks
            points=[] if pose is None else [
                dict(joint=i,x_px=m.x*side-left,y_px=m.y*side-top,visibility_score=m.visibility)
                for i,m in enumerate(pose.landmark)
            ]
            unknown+=int(not points or min(p["visibility_score"] for p in points[11:17])<.5)
            region=[(p["x_px"],p["y_px"]) for p in points[:25] if p["visibility_score"]>=.5]
            if len(region)>=4:
                sx,sy=np.min(region,axis=0)
                ex,ey=np.max(region,axis=0)
                roi=[max(0.,float(sx)),max(0.,float(sy)),min(float(w),float(ex)),min(float(h),float(ey))]
                if roi[2]<=roi[0] or roi[3]<=roi[1]:
                    roi=None
            else:
                roi=None
            out.write(json.dumps(dict(frame=frame,timestamp_s=t,annotation_method="MediaPipe",
                                      reference_source="pseudo",split_group=group,points=points,
                                      upper_body_roi_xyxy=roi))+"\n")
            motion.append([[points[i]["x_px"],points[i]["y_px"]]
                           if points and points[i]["visibility_score"]>=.5 else [np.nan,np.nan]
                           for i in (11,12,13,14,15,16,23,24)])
            motion_times.append(t)
            sampled+=1
    finally:
        cap.release()
    if frames<2 or not times:
        raise ValueError(f"No reliable decoder presentation timestamps: {path}")
    middle=sorted(times)[len(times)//2]
    if invalid:
        raise ValueError(f"Non-increasing or invalid decoder PTS for {invalid} frames: {path}")
    report=dict(decoded=frames,last_timestamp_s=prior,median_delta_seconds=middle,sampled=sampled,
                uncertain=unknown,resolution_wh=size)
    if len(motion)>=4:
        candidate=action_detector().detect(np.asarray(motion),np.asarray(motion_times),dense=rate>2)
        report["action_candidates"]=[dict(item,reference_source="pseudo") for item in candidate]
    return report


def action_detector():
    directory=ROOT.parent/"hpm_field_v4"
    sys.path.append(str(directory))
    spec=importlib.util.spec_from_file_location("recording_action_rules",directory/"actions.py")
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(folder,out,registry,extract,rate):
    meta={}
    if registry:
        with registry.open(newline="",encoding="utf8") as file:
            data=list(csv.DictReader(file))
        meta={row["path"]:row for row in data}
        if len(meta)!=len(data):
            raise ValueError("Duplicate path in recording registry")
        assignments={}
        for row in data:
            if row["split"] not in {"train","dev","test"}:
                raise ValueError(f"Invalid split: {row}")
            for key in ("person","recording","split_group"):
                if not row[key]:
                    raise ValueError(f"Missing {key} in recording registry")
                old=assignments.setdefault((key,row[key]),row["split"])
                if old!=row["split"]:
                    raise ValueError(f"{key} crosses recording splits: {row[key]}")
    out.mkdir(parents=True,exist_ok=False)
    tracker=None
    if extract:
        import mediapipe as mp
        tracker=mp.solutions.pose.Pose(static_image_mode=True,model_complexity=1)
    records=[]
    seen=set()
    try:
        for path in sorted(folder.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in VIDEO_SUFFIXES:
                continue
            sha=file_sha(path)
            key=path.relative_to(folder).as_posix()
            row=meta.get(key)
            state=dict(path=key,sha256=sha,group=row["split_group"] if row else None,
                       recording=row["recording"] if row else None,person=row["person"] if row else None,
                       split=row["split"] if row else None)
            records.append(state)
            if sha in seen:
                state["status"]="duplicate_file"
                continue
            seen.add(sha)
            eligible=tracker is not None and row and all(row.get(k) for k in ("recording","person","split_group")) and row["split"]=="train"
            try:
                if eligible:
                    target=out/f"{sha[:16]}.jsonl"
                    partial=target.with_suffix(".partial")
                    with partial.open("x",encoding="utf8") as file:
                        state.update(probe(path,file,rate,tracker,row["split_group"]))
                    partial.rename(target)
                    state["status"]="pseudo_complete"
                else:
                    state.update(probe(path,None,rate,None,None))
                    state["status"]="probe_only"
            except (OSError,ValueError) as error:
                state.update(status="invalid",error=str(error))
    finally:
        if tracker is not None:
            tracker.close()
    write_json(out/"video_manifest.json",dict(videos=records,status_counts=Counter(r["status"] for r in records)))
    print("Videos",len(records),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--registry",type=Path);p.add_argument("--extract",action="store_true")
    p.add_argument("--rate",type=float,default=15.)
    a=p.parse_args()
    if not 1<=a.rate<=30 or not a.folder.is_dir():
        p.error("Pass an existing recording folder and sample rate from 1 to 30")
    a.out.resolve().relative_to(WORK.resolve())
    run(a.folder,a.out,a.registry,a.extract,a.rate)
