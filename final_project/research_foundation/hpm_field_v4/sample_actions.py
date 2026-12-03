"""Build matched 2/5/10/15 Hz MediaPipe timelines from decoded WebM PTS."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from actions import FOCUS, detect, review_times
from prepare import CACHE
from render_actions import VIDEOS

CLIPS=("ballet_0911","ballet_1607","chelsie_0256_take2")
RATES=(2,5,10,15)
LANDMARKS=(11,12,13,14,15,16,23,24)


def extract_clip(clip, tracker):
    with np.load(CACHE/f"{clip}.npz",allow_pickle=False) as cache:
        ids=cache["frame"]
        reference=cache["pts_seconds"]
        affine=cache["source_from_input"][:,:2,:3]
    anchor=dict(zip(map(int,ids),map(float,reference)))
    targets={rate:reference[0]+np.arange(math.floor((reference[-1]-reference[0])*rate+1e-6)+1)/rate
             for rate in RATES}
    cursor={rate:0 for rate in RATES}
    result={rate:[] for rate in RATES}
    capture=cv2.VideoCapture(str(VIDEOS/f"{clip}.webm"))
    if not capture.isOpened():
        capture.release()
        raise OSError(f"Cannot decode {clip}")
    checked=0
    last=None
    last_inference=None
    intervals=[]
    try:
        frame_index=0
        while True:
            ok,bgr=capture.read()
            if not ok:
                break
            seconds=capture.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not np.isfinite(seconds) or (last is not None and seconds<last[1]):
                raise ValueError(f"Invalid PTS at {clip} frame {frame_index}")
            if frame_index in anchor:
                if abs(seconds-anchor[frame_index])>.1:
                    raise ValueError(f"Decoder and cache PTS disagree at {clip} frame {frame_index}")
                checked+=1
            if last is not None and seconds>last[1]:
                intervals.append(seconds-last[1])
            current=(frame_index,seconds,bgr)
            for rate,grid in targets.items():
                start=cursor[rate]
                stop=int(np.searchsorted(grid,seconds+1e-8,side="right"))
                for target in grid[start:stop]:
                    picked=last if last is not None and abs(last[1]-target)<abs(seconds-target) else current
                    if result[rate] and picked[0]==result[rate][-1][0]:
                        continue
                    if last_inference is None or last_inference[0]!=picked[0]:
                        near=int(np.argmin(np.abs(reference-picked[1])))
                        crop=cv2.warpAffine(picked[2],affine[near],(128,128),
                                            flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
                        pose=tracker.process(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB))
                        xy=np.full((8,2),np.nan,dtype=np.float32)
                        score=np.zeros(8,dtype=np.float32)
                        if pose.pose_landmarks is not None:
                            for j,index in enumerate(LANDMARKS):
                                landmark=pose.pose_landmarks.landmark[index]
                                score[j]=landmark.visibility
                                if score[j]>=.5 and 0<=landmark.x<1 and 0<=landmark.y<1:
                                    xy[j]=(128*landmark.x,128*landmark.y)
                        last_inference=(picked[0],xy,score)
                    result[rate].append((picked[0],picked[1],last_inference[1],last_inference[2]))
                cursor[rate]=stop
            last=current
            frame_index+=1
            if checked==len(anchor) and all(cursor[rate]==len(grid) for rate,grid in targets.items()):
                break
    finally:
        capture.release()
    if checked!=len(anchor) or not intervals:
        raise ValueError(f"Only verified {checked}/{len(anchor)} anchors in {clip}")
    if any(cursor[rate]!=len(grid) for rate,grid in targets.items()):
        raise ValueError(f"Did not reach all sample targets in {clip}")
    return result,{rate:len(grid) for rate,grid in targets.items()},intervals


def rapid_motion_summary(seconds,xy):
    dt=np.diff(seconds)
    travel=np.linalg.norm(np.diff(xy[:,4:6],axis=0),axis=-1)
    speed=travel/np.where(dt[:,None]<=.8,dt[:,None],np.nan)
    present=speed[np.isfinite(speed)]
    return {
        "valid_wrist_intervals":int(len(present)),
        "median_wrist_crop_px_per_second":float(np.median(present)) if len(present) else None,
        "p95_wrist_crop_px_per_second":float(np.percentile(present,95)) if len(present) else None,
    }


def compare_to_dense(candidates, dense):
    overlap={}
    for label in FOCUS:
        group=[row for row in candidates if row["label"]==label]
        expected=[row for row in dense if row["label"]==label]
        hit=sum(any(a["start"]<b["end"] and b["start"]<a["end"] for a in group) for b in expected)
        overlap[label]={"candidate_count":len(group),"dense_candidate_count":len(expected),
                        "dense_candidates_with_any_time_overlap":hit}
    return overlap


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    reports={}
    candidates_by_rate={rate:{} for rate in RATES}
    with mp.solutions.pose.Pose(static_image_mode=True,model_complexity=1,min_detection_confidence=.5) as tracker:
        for clip in CLIPS:
            results,requested,intervals=extract_clip(clip,tracker)
            report=reports[clip]={
                "decoder_pts_interval_median_seconds":float(np.median(intervals)),
                "decoder_pts_intervals_count":len(intervals),"sample_rates":{},
            }
            for rate,records in results.items():
                ids,seconds,xy,visibility=map(np.asarray,zip(*records))
                np.savez_compressed(out/f"{clip}_{rate}hz.npz",frame=ids,pts_seconds=seconds,
                                    xy_crop=xy,visibility=visibility,joint_indices=LANDMARKS)
                candidates=detect(xy,seconds,dense=True)
                candidates_by_rate[rate][clip]={
                    "segments":candidates,"frames":review_times(xy,seconds,candidates,dense=True),
                }
                report["sample_rates"][rate]=dict(
                    unique_frames=len(ids), requested=requested[rate],
                    first_pts=float(seconds[0]),last_pts=float(seconds[-1]),
                    median_pts_interval=float(np.median(np.diff(seconds))),
                    visible_joint_fraction=float(np.isfinite(xy).all(-1).mean()),
                    label_counts=dict(Counter(item["label"] for item in candidates)),
                    **rapid_motion_summary(seconds,xy),
                )
                print(clip,rate,len(ids),"frames",len(candidates),"candidates",flush=True)
            dense=candidates_by_rate[15][clip]["segments"]
            for rate in (2,5,10):
                report["sample_rates"][rate]["overlap_vs_15hz_candidates"]=compare_to_dense(
                    candidates_by_rate[rate][clip]["segments"],dense)
    for rate,candidates in candidates_by_rate.items():
        (out/f"action_review_{rate}hz.json").write_text(json.dumps(candidates,indent=2),encoding="utf8")
    (out/"sampling_report.json").write_text(json.dumps(reports,indent=2,allow_nan=False),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    run(parser.parse_args().out)
