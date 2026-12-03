"""Load rate-matched pose and RGB data without deriving time from nominal FPS."""
import json
from pathlib import Path

import cv2
import numpy as np


CLIPS={"ballet_0911":"Ballet","ballet_1607":"Ballet","chelsie_0256_take2":"Chelsie"}
RATES=(2,5,10,15)
ROOT=Path(__file__).resolve().parent
V3=ROOT.parent/"hpm_field_v3"
V4=ROOT.parent/"hpm_field_v4"


def load_sources(followup):
    sources={}
    for clip in CLIPS:
        variants={}
        for rate in RATES:
            path=followup/"sampling"/f"{clip}_{rate}hz.npz"
            with np.load(path,allow_pickle=False) as data:
                ids,t,xy,vis=(data[key] for key in ("frame","pts_seconds","xy_crop","visibility"))
                if (len(t)<2 or ids.shape!=t.shape or xy.shape!=(len(t),8,2)
                        or vis.shape!=(len(t),8) or not np.isfinite(t).all()
                        or (np.diff(t)<=0).any() or (np.diff(ids)<=0).any()):
                    raise ValueError(f"Invalid timeline in {path}")
                variants[rate]=(ids,t,xy,vis)
        sources[clip]=variants
    return sources


def clip_crops(clip,variants):
    """Read verified source frame indices once and warp to the V3 image plane."""
    requested={}
    for ids,t,_,_ in variants.values():
        for frame,time in zip(ids,t):
            if int(frame) in requested and abs(requested[int(frame)]-time)>1e-5:
                raise ValueError(f"Conflicting timestamps at {clip} frame {frame}")
            requested[int(frame)]=float(time)
    with np.load(V3/"runs/recorded_clean"/f"{clip}.npz",allow_pickle=False) as z:
        affine=None
        for key in ("source_from_input","affine","aff","affines","affine_to_source"):
            if key in z:
                affine=z[key][:,:2,:3]
                break
        if affine is None:
            raise ValueError(f"No valid crop transform for {clip}")
        anchor=z["pts_seconds"]
    frames={}
    capture=cv2.VideoCapture(str(V3/"recorded_clips"/f"{clip}.webm"))
    try:
        for i in range(max(requested)+1):
            if not capture.grab():
                raise ValueError(f"Decode ended at {clip} frame {i}")
            if i not in requested:
                continue
            ok,bgr=capture.retrieve()
            pts=capture.get(cv2.CAP_PROP_POS_MSEC)/1000
            if not ok or not np.isfinite(pts) or abs(pts-requested[i])>.035:
                raise ValueError(f"PTS/crop source mismatch at {clip} frame {i}: {pts}")
            nearest=int(np.argmin(np.abs(anchor-pts)))
            crop=cv2.warpAffine(bgr,affine[nearest],(128,128),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            frames[i]=cv2.cvtColor(crop,cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    return frames


def write_json(path,value):
    def encode(item):
        if isinstance(item,np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=encode)+"\n",encoding="utf8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))
