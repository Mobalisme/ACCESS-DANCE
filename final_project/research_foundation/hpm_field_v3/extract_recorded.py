"""Two-Hz intake of recorded RGB, teacher predictions and source-disjoint review samples."""
import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "hpm_field_v2"))
from prepare_data import BASE, digest, ort, mp
from compare_pose import INPUT_SIZE, JOINTS, MP_IDS, infer_rtm, subject_crop, to_source

# Player interior and central dancer bounding box, both in original capture pixels.
CLIPS = [
    ("ballet_0911", "YDJTtw6HpEY", "train", (18,72,750,472), (237,76,554,463)),
    ("ballet_1607", "YDJTtw6HpEY", "train", (18,72,750,472), (237,76,554,463)),
    ("chelsie_0256_take2", "ujC-kNgPg08", "validation", (20,73,725,462), (238,110,573,451)),
]


def overlay(image, rtm, pipe, stamp):
    canvas = image.copy()
    for pose,color in ((rtm,(230,200,0)),(pipe,(40,150,255))):
        for j,k in ((0,1),(0,2),(2,4),(1,3),(3,5),(0,6),(1,7)):
            pair=pose[[j,k],:2]
            if np.isfinite(pair).all():
                cv2.line(canvas,tuple(pair[0].round().astype(int)),tuple(pair[1].round().astype(int)),color,2)
    cv2.putText(canvas,stamp,(8,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(40,255,90),2)
    return cv2.resize(canvas,(420,240))


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=3
    teacher=ort.InferenceSession(str(BASE/"models/rtmpose-m.onnx"),opts,providers=["CPUExecutionProvider"])
    manifest=[];summary=[];sheets=[];review=[]
    for stem,source,role,player,person in CLIPS:
        path=ROOT/"recorded_clips"/(stem+".webm")
        cap=cv2.VideoCapture(str(path))
        if not cap.isOpened():raise IOError(path)
        images=[];rtms=[];pipes=[];landmarks=[];transforms=[];times=[];frames=[];strips=[]
        left,top,right,bottom=player
        offset=np.array([left,top],dtype=float)
        box=np.array(person)-np.tile(offset,2)
        # The Ballet captures still show the paused YouTube player at two seconds.
        next_stamp=10.0 if source=="YDJTtw6HpEY" else 2.0
        with mp.solutions.pose.Pose(static_image_mode=True,model_complexity=1) as mp_pose:
            frame=-1
            while True:
                ok,bgr=cap.read()
                if not ok:break
                frame+=1
                t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000.
                if t<next_stamp:continue
                next_stamp=(np.floor(t*2)+1)/2
                view=bgr[top:bottom,left:right]
                crop,inv=subject_crop(view[:,:,::-1],box)
                rtm=infer_rtm(teacher,crop,inv)
                result=mp_pose.process(crop).pose_landmarks
                raw=np.full((33,4),np.nan)
                if result:
                    raw=np.array([(p.x,p.y,p.z,p.visibility) for p in result.landmark])
                pts=to_source(raw[MP_IDS,:2]*INPUT_SIZE,inv)
                pipe=np.column_stack((pts,raw[MP_IDS,3]))
                if len(images)%60==0:
                    strips.append(overlay(view,rtm,pipe,f"{stem}  {t:.1f}s"))
                canvas=np.zeros((128,128,3),np.uint8)
                canvas[:,16:112]=cv2.resize(crop,(96,128),interpolation=cv2.INTER_AREA)
                aff=inv@np.array([[2,0,-31.5],[0,2,.5],[0,0,1]])
                aff[:,2]+=offset
                rtm[:,:2]+=offset;pipe[:,:2]+=offset
                images.append(canvas);transforms.append(aff);rtms.append(rtm);pipes.append(pipe)
                landmarks.append(raw);times.append(t);frames.append(frame)
        cap.release()
        if len(images)<100:raise ValueError(f"Incomplete active clip: {stem}")
        rtm,pipe=map(np.stack,(rtms,pipes))
        gap=np.linalg.norm(rtm[:,:,:2]-pipe[:,:,:2],axis=-1)
        np.savez_compressed(out/(stem+".npz"),rgb=images,rtmpose=rtm,mediapipe=pipe,
                            mp33_crop_xy_z_visibility=landmarks,source_from_input=transforms,
                            frame=frames,pts_seconds=times,joint_names=list(JOINTS))
        manifest.append(dict(clip=stem,youtube_id=source,role=role,sha256=digest(path),player=player,
            person=person,joint_xy="original recording pixels",labels="model_pseudo",action_labels="unreviewed"))
        summary.append(dict(clip=stem,samples=len(times),mp_detected=int(np.isfinite(pipe[:,0,0]).sum()),
                            elbows_median_px=float(np.nanmedian(gap[:,2:4])),wrists_median_px=float(np.nanmedian(gap[:,4:6]))))
        for j,name in enumerate(JOINTS):
            if name.endswith(("wrist","elbow")):
                valid=np.flatnonzero(np.isfinite(gap[:,j]))
                if valid.size:
                    i=valid[gap[valid,j].argmax()]
                    review.append(dict(clip=stem,time_s=times[i],frame=frames[i],joint=name,
                               teacher_gap_px=float(gap[i,j]),ground_truth="unreviewed"))
        sheets.append(np.hstack([strips[i] for i in (0,len(strips)//2,-1)]))
        print(summary[-1],flush=True)
    for name,data in (("manifest",manifest),("summary",summary)):
        (out/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False))
    with (out/"review_queue.csv").open("x",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(review[0]))
        writer.writeheader();writer.writerows(review)
    (out/"pose_review.jpg").write_bytes(cv2.imencode(".jpg",np.vstack(sheets))[1].tobytes())


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    run(p.parse_args().out)
