"""Render actual out-of-fold predictions for every annotated held-out stop segment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import cv2


def render(directory):
    project=Path(__file__).resolve().parents[2]
    video=project/"research_foundation/inmeoreo2/ACCESS_DANCE/results/sit_down_aj/seated_choreo.mp4"
    expect=json.loads((project/"access_dance_final/report/hpm_pose_pilot/metrics.json").read_text())["video_sha256"]
    assert hashlib.sha256(video.read_bytes()).hexdigest()==expect
    with (directory/"predictions.csv").open() as f:
        rows=sorted((r for r in csv.DictReader(f) if r["method"]=="two_positive"),key=lambda r:int(r["start"]))
    dest=directory/"predicted_actions.mp4"
    if dest.exists():raise FileExistsError(dest)
    cap=cv2.VideoCapture(str(video))
    fps=cap.get(cv2.CAP_PROP_FPS)
    writer=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*"mp4v"),fps,(800,450))
    assert writer.isOpened() and cap.isOpened()
    count=0
    try:
        for r in rows:
            cap.set(cv2.CAP_PROP_POS_FRAMES,int(r["start"]))
            for frame in range(int(r["start"]),int(r["stop"])):
                ok,bgr=cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES))!=frame+1:raise IOError(frame)
                im=cv2.resize(bgr,(800,450),interpolation=cv2.INTER_AREA)
                cv2.rectangle(im,(0,0),(800,72),(23,25,29),-1)
                cv2.putText(im,"Prediction   "+r["prediction"],(14,29),cv2.FONT_HERSHEY_SIMPLEX,.8,(120,241,255),2,cv2.LINE_AA)
                cv2.putText(im,f"Annotation   {r['truth']}     |     {r['held']}   frame {frame}",(14,58),cv2.FONT_HERSHEY_SIMPLEX,.62,(235,235,235),1,cv2.LINE_AA)
                writer.write(im);count+=1
    finally:
        cap.release();writer.release()
    check=cv2.VideoCapture(str(dest));decoded=0
    while check.grab():decoded+=1
    check.release()
    assert decoded==count==sum(int(r["stop"])-int(r["start"]) for r in rows)
    print(decoded,"frames decoded;",len(rows),"segments;",fps,"fps")


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);render(p.parse_args().directory)
