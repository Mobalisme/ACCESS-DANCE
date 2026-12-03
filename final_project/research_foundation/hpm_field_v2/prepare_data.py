"""Extract real frames with frozen group exclusions and build a recording-level intake."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parents[1]
STUDY=ROOT.parent/"inmeoreo2/HPM-Pose-Study"
BASE=ROOT.parent/"hpm_field"
sys.path[:0]=[str(BASE/".runtime"),str(PROJECT/"access_dance_final/hpm_pose")]
import onnxruntime as ort
import mediapipe as mp
from compare_pose import JOINTS, subject_crop, infer_rtm, mediapipe_on_crop


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def capture(cap,frame,box,teacher,mp_pose):
    cap.set(cv2.CAP_PROP_POS_FRAMES,frame)
    ok,bgr=cap.read()
    if not ok or int(cap.get(cv2.CAP_PROP_POS_FRAMES))!=frame+1:
        raise ValueError(f"Frame mismatch {frame}")
    crop,inv=subject_crop(bgr[:,:,::-1],np.array(box))
    pred=infer_rtm(teacher,crop,inv)
    other=mediapipe_on_crop(mp_pose,crop,inv)
    arr=np.zeros((128,128,3),np.uint8)
    arr[:,16:112]=cv2.resize(crop,(96,128),interpolation=cv2.INTER_AREA)
    aff=inv @ np.array([[2,0,-31.5],[0,2,.5],[0,0,1]])
    joints=[dict(x=x,y=y,state="pseudo",confidence=float(np.clip(s,0,1))) for x,y,s in pred]
    comparison=[[float(v) if np.isfinite(v) else None for v in j] for j in other]
    return arr,dict(source_from_input=aff.tolist(),joints=joints,mediapipe_pseudo=comparison,
                    box=list(map(float,box)),source_size=[bgr.shape[1],bgr.shape[0]],label_source="rtmpose_pseudo")


def extract_extra(video,doc,teacher,mp_pose,out):
    if digest(video)!=doc["source_sha256"]:
        raise ValueError("Unexpected development recording")
    train=[r for r in doc["records"] if r["split"]=="train" and r["group"]!="wave_2"]
    segments=read(PROJECT/"research_foundation/motion_labels_v3/segments.csv")
    # Densely annotated short bursts often contain no novel frame. Include the
    # intervals between annotations only within one known training group.
    # These supply pose supervision; never invent an action for the gaps.
    known_groups={r["group"] for r in train}
    original=sorted(segments,key=lambda r:int(r["start_frame"]))
    for a,b in zip(original,original[1:]):
        start,stop=int(a["stop_frame_exclusive"]),int(b["start_frame"])
        if a["choreography_group"]==b["choreography_group"] in known_groups and stop-start>=5:
            segments.append(dict(choreography_group=a["choreography_group"],
                                 segment_id="gap_"+a["segment_id"],study_label="unlabeled",
                                 start_frame=start,stop_frame_exclusive=stop))
    cap=cv2.VideoCapture(str(video))
    records=[]
    for seg in segments:
        hist=[r for r in train if r["segment"]==seg["segment_id"]]
        if not hist:
            hist=[r for r in train if r["group"]==seg["choreography_group"]]
            if not hist: continue
        ids=np.array([r["frame"] for r in hist])
        proposals=[]
        stride=4 if seg["segment_id"].startswith("gap_") else 2
        for f in range(int(seg["start_frame"]),int(seg["stop_frame_exclusive"]),stride):
            nearest=np.abs(ids-f).argmin()
            if abs(ids[nearest]-f)<2:
                continue
            im,item=capture(cap,f,hist[nearest]["box"],teacher,mp_pose)
            pts=np.array([[j["x"],j["y"]] for j in item["joints"]])
            width=max(10,np.linalg.norm(pts[0]-pts[1]))
            emb=np.r_[((pts-pts[:2].mean(0))/width).ravel(),
                      [j["confidence"] for j in item["joints"]],cv2.resize(im,(3,3)).ravel()/510]
            proposals.append((f,im,item,emb))
        # Per-segment farthest-first relative to existing pose/visibility/RGB exemplars.
        anchors=[]
        for r in hist:
            pts=np.array([[j["x"],j["y"]] for j in r["joints"]])
            width=max(10,np.linalg.norm(pts[0]-pts[1]))
            old=np.asarray(Image.open(STUDY/"data"/r["image"]))
            anchors.append(np.r_[((pts-pts[:2].mean(0))/width).ravel(),
                                 [j["confidence"] for j in r["joints"]],cv2.resize(old,(3,3)).ravel()/510])
        for _ in range(min(8,len(proposals))):
            if not proposals: break
            diversity=[min(np.linalg.norm(p[3]-a) for a in anchors) for p in proposals]
            i=int(np.argmax(diversity))
            if diversity[i]<.12: break
            f,im,item,emb=proposals[i]
            name=f"extra_{f:05d}.png"
            Image.fromarray(im).save(out/name)
            action=seg["study_label"] if seg.get("evaluation_status")=="evaluate" else "unlabeled"
            records.append(dict(**item,frame=f,action=action,recording="clip_001",
                        group=seg["choreography_group"],segment=seg["segment_id"],split="train",image=name,
                        novelty=float(diversity[i])))
            anchors.append(emb)
            proposals=[p for p in proposals if abs(p[0]-f)>=3]
    cap.release()
    return records


def external_records(entries,teacher,mp_pose,out,dev_hash):
    # An original source ID is required even for recuts/re-encodes. Hash catches
    # byte-identical files under different IDs. The development source is reserved.
    roles={"4zww0h9cHu0":"development",dev_hash:"development"}
    seen=set()
    records=[]
    for entry in entries:
        video=Path(entry["video"])
        if not video.is_absolute(): video=PROJECT/video
        sha=digest(video)
        role=entry["split"]
        if role not in ("train","validation","test"): raise ValueError(role)
        for ident in (sha,entry["source_id"],entry["recording"]):
            if roles.setdefault(ident,role)!=role: raise ValueError(f"Source crosses splits: {ident}")
        cap=cv2.VideoCapture(str(video))
        reviewed={}
        if "annotations_csv" in entry:
            for ann in read(PROJECT/entry["annotations_csv"]):
                key=(int(ann["frame"]),ann["joint"])
                if key in reviewed or ann["joint"] not in JOINTS or key[0] not in entry["frames"]:
                    raise ValueError(f"Invalid reviewed reference {key}")
                if ann["source"]!="human_corrected" or ann["state"] not in ("visible","occluded","uncertain"):
                    raise ValueError("Expected explicitly human-reviewed annotation and visibility")
                xy=[float(ann[k]) for k in ("x","y")] if ann["state"]=="visible" else None
                if xy is not None and not np.isfinite(xy).all(): raise ValueError(key)
                reviewed[key]=dict(state=ann["state"],xy=xy,source="human_corrected")
        for f in entry["frames"]:
            if (sha,f) in seen: raise ValueError("Duplicate source frame")
            seen.add((sha,f))
            im,item=capture(cap,f,entry["box"],teacher,mp_pose)
            if reviewed:
                item["human_annotations"]={j:reviewed[f,j] for j in JOINTS if (f,j) in reviewed}
            name=f"external_{len(records):05d}.png"
            Image.fromarray(im).save(out/name)
            records.append(dict(**item,image=name,frame=f,recording=entry["recording"],
                                source_id=entry["source_id"],video_sha256=sha,split=role))
        cap.release()
    return records


def run(out,registry):
    out.mkdir(parents=True,exist_ok=False)
    doc=json.loads((STUDY/"data/manifest.json").read_text())
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=3
    weights=BASE/"models/rtmpose-m.onnx"
    if digest(weights)!=doc["teacher_sha256"]: raise ValueError("Wrong teacher")
    teacher=ort.InferenceSession(str(weights),opt,providers=["CPUExecutionProvider"])
    video=STUDY.parent/"ACCESS_DANCE/results/sit_down_aj/seated_choreo.mp4"
    with mp.solutions.pose.Pose(static_image_mode=True,model_complexity=2,min_detection_confidence=.5) as mp_pose:
        extra=extract_extra(video,doc,teacher,mp_pose,out)
        ext=external_records(json.loads(registry.read_text()),teacher,mp_pose,out,doc["source_sha256"])
    assert set((r["recording"],r["frame"]) for r in extra).isdisjoint((r["recording"],r["frame"]) for r in doc["records"])
    (out/"manifest.json").write_text(json.dumps(dict(extra=extra,external=ext,joint_order=list(JOINTS),
                                              teacher_sha256=doc["teacher_sha256"]),allow_nan=False))
    print("Additional development frames",len(extra),"external",len(ext))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--registry",type=Path,default=ROOT/"recordings.json")
    a=p.parse_args()
    run(a.out,a.registry)
