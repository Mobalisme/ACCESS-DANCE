"""Export an automatically proposed action overlay with actual recording timestamps."""
import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from prepare import CACHE

ROOT=Path(__file__).resolve().parent
VIDEOS=ROOT.parent/"hpm_field_v3/recorded_clips"


def render(review,clip,out):
    if out.exists():raise FileExistsError(out)
    segments=json.loads(review.read_text(encoding="utf8"))[clip]["segments"]
    with np.load(CACHE/(clip+".npz"),allow_pickle=False) as z:
        frames,seconds=z["frame"],z["pts_seconds"]
    if (not len(frames) or len(frames)!=len(seconds) or not np.isfinite(seconds).all()
            or (np.diff(frames)<=0).any() or (np.diff(seconds)<=0).any()):
        raise ValueError(f"Invalid PTS anchors for {clip}")
    anchors=dict(zip(map(int,frames),map(float,seconds)))
    cap=cv2.VideoCapture(str(VIDEOS/(clip+".webm")))
    if not cap.isOpened():
        cap.release()
        raise OSError(clip)
    # This is the output sampling rate. Input time comes from decoder PTS.
    output_fps=12.
    writer=None
    n=0
    decoded=0
    checked=0
    last_time=-1.
    previous=None
    temp=out.with_name(out.stem+".partial"+out.suffix)
    if temp.exists():
        cap.release()
        raise FileExistsError(temp)

    def write(frame,time):
        labels=[row["label"] for row in segments if row["start"]<=time<row["end"]]
        canvas=frame.copy()
        lines=["Unreviewed motion candidates",*labels] if labels else ["Unresolved"]
        for i,line in enumerate(lines):
            cv2.putText(canvas,line,(16,32*(i+1)),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,0,0),4)
            cv2.putText(canvas,line,(16,32*(i+1)),cv2.FONT_HERSHEY_SIMPLEX,.8,(90,255,240),1)
        writer.write(canvas)

    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            t=cap.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not math.isfinite(t) or t<last_time:
                raise ValueError(f"Invalid decoder PTS at frame {decoded}: {t}")
            if decoded in anchors:
                expected=anchors[decoded]
                if abs(t-expected)>.1:
                    raise ValueError(f"Decoder PTS mismatch for {clip} frame {decoded}: {t:.3f} vs {expected:.3f}")
                checked+=1
            last_time=t
            if writer is None:
                h,w=frame.shape[:2]
                writer=cv2.VideoWriter(str(temp),cv2.VideoWriter_fourcc(*"mp4v"),output_fps,(w,h))
                if not writer.isOpened():raise OSError(temp)
            while n/output_fps<t:
                write(previous if previous is not None else frame,n/output_fps)
                n+=1
            previous=frame
            decoded+=1
        if checked!=len(anchors) or n<2:
            raise ValueError(f"Decoded {decoded} frames and verified {checked}/{len(anchors)} saved PTS anchors")
        if n/output_fps==last_time:
            write(previous,n/output_fps)
            n+=1
    finally:
        cap.release()
        if writer:writer.release()
    temp.rename(out)
    return n


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("review",type=Path);p.add_argument("clip",choices=("ballet_0911","ballet_1607","chelsie_0256_take2"))
    p.add_argument("out",type=Path)
    args=p.parse_args()
    print("Output frames",render(args.review,args.clip,args.out))
