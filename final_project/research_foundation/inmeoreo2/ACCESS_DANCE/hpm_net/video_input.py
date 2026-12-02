"""Prepare aligned real video RGB samples and draw an inference overlay (OpenCV environment)."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


JOINTS = [11,12,13,14,15,16,23,24]
EDGES = [(0,1),(0,2),(1,3),(2,4),(3,5),(0,6),(1,7),(6,7)]
WINDOWS = [(155,173), (205,223), (375,393), (545,563)]


def paint_joints(image, marks):
    h,w = image.shape[:2]
    pts = np.rint(marks[:,:2]*[w,h]).astype(int)
    for a,b in EDGES:
        if min(marks[a,2],marks[b,2]) >= .5:
            cv2.line(image,tuple(pts[a]),tuple(pts[b]),(235,221,38),3,cv2.LINE_AA)
    for (x,y),vis in zip(pts,marks[:,2]):
        if vis >= .5:
            cv2.circle(image,(x,y),4,(76,236,251),-1,cv2.LINE_AA)


def prepare(video_path, data_path, out):
    out.mkdir(parents=True, exist_ok=True)
    with np.load(data_path/"comparison.npz") as s:
        records = {int(f):i for i,f in enumerate(s["frame"])}
        pose, a, b = (s[k][:,JOINTS] for k in ("D","A","B"))
        fps, scale = float(s["fps"]), float(s["shoulder_scale_m"])
    with np.load(data_path/"image_landmarks.npz") as d:
        landmarks = dict(zip(d["frame"],d["landmarks"][:,JOINTS]))
    xx,yy = np.meshgrid(np.linspace(-1.9,1.9,17,dtype=np.float32),np.linspace(-1.45,.45,12,dtype=np.float32))
    pixels = np.stack((xx.ravel(),yy.ravel()),-1)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened() or abs(fps - cap.get(cv2.CAP_PROP_FPS)) > .1:
        raise ValueError("Use the same video and FPS as the saved landmark extraction.")
    r = {k:[] for k in ("pose","uv","confidence","pixels","rgb","frame","overlay","video","height_raw","height_corrected")}
    try:
        for start,end in WINDOWS:
            frame_ids = np.rint(np.linspace(start,end-1,12)).astype(int)
            rows = {k:[] for k in r}
            for f in frame_ids:
                cap.set(cv2.CAP_PROP_POS_FRAMES,int(f))
                ok,img = cap.read()
                if not ok:
                    raise ValueError(f"Cannot decode source frame {f}")
                idx = records[f]
                marks = landmarks[f]
                h,w = img.shape[:2]
                uv_px = marks[:,:2]*[w,h]
                origin = uv_px[:2].mean(0)
                shoulder_px = max(np.linalg.norm(uv_px[0]-uv_px[1]),1.)
                uv = (uv_px-origin)*[1,-1] / shoulder_px
                source = (pixels*shoulder_px*[1,-1]+origin).astype(np.float32)
                small_rgb = cv2.remap(img,source[:,0][None],source[:,1][None],cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_REFLECT_101)[0, :, ::-1] / 255
                annotated = img.copy()
                paint_joints(annotated,marks)
                for key,value in dict(pose=pose[idx],uv=uv,confidence=marks[:,2],pixels=pixels,rgb=small_rgb,
                                      frame=f,overlay=cv2.resize(annotated,(280,422)),
                                      video=cv2.resize(img,(280,422)),height_raw=a[idx],height_corrected=b[idx]).items():
                    rows[key].append(value)
            for k,v in rows.items():
                r[k].append(v)
    finally:
        cap.release()
    np.savez_compressed(out/"wheelchair_windows.npz", **{k:np.asarray(v) for k,v in r.items()},
                        fps=fps, scale_m=scale)
    print(f"Prepared {len(WINDOWS)} windows at {fps:g} fps with frames {WINDOWS}")


def render(video_path, predictions, out):
    rows = json.loads(predictions.read_text(encoding="utf-8"))["windows"]
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or abs(fps - 25) > .1:
        raise ValueError("Expected the aligned 25 fps video.")
    writer = cv2.VideoWriter(str(out),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*"H264"),fps,(960,600))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(out),cv2.VideoWriter_fourcc(*"mp4v"),fps,(960,600))
    if not writer.isOpened():
        raise RuntimeError("MP4 encoding failed")
    def text(board, value, col, row, scale=.65, color=(232,238,247)):
        cv2.putText(board,value,(col,row),cv2.FONT_HERSHEY_SIMPLEX,scale,color,2,cv2.LINE_AA)
    try:
        for row in rows:
            cap.set(cv2.CAP_PROP_POS_FRAMES, row["start"])
            for f in range(row["start"],row["end"]):
                ok,img = cap.read()
                if not ok:
                    raise ValueError(f"Could not read {f}")
                frame = cv2.resize(img,(354,534))
                board = np.full((600,960,3),(38,27,20),np.uint8)
                board[28:562,26:380] = frame
                cv2.rectangle(board,(26,514),(379,561),(38,27,20),-1)
                text(board,"PRED  "+row["predicted"],40,545,.64,(163,232,39))
                text(board,"HPM-Net   /   wheelchair video",411,68,.80,(163,232,39))
                text(board,f"Source f{f:03}   |   {f/fps:.2f}s",413,116,.60)
                text(board,"Predicted: "+row["predicted"],414,189,.85)
                text(board,"Video reference: "+row["reference"],414,237,.64)
                text(board,"Trained on simulated motions",414,290,.62,(176,183,193))
                for n,(name,p) in enumerate(row["probability"].items()):
                    yy = 340 + n*32
                    text(board,name,414,yy,.48)
                    cv2.rectangle(board,(580,yy-12),(837,yy),(83,80,76),-1)
                    cv2.rectangle(board,(580,yy-12),(580+round(p*257),yy),(164,220,50),-1)
                    text(board,f"{p:.2f}",855,yy,.47)
                text(board,f"Window f{row['start']:03} - f{row['end']-1:03}   |   offline",414,559,.56)
                writer.write(board)
    finally:
        cap.release()
        writer.release()
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("prepare","overlay"))
    parser.add_argument("--video",type=Path,required=True)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.video,args.source,args.out)
    else:
        render(args.video,args.source,args.out)
