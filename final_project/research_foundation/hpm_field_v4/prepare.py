"""Build auditable V4 pseudo-targets from V3's recorded RGB crops.

Coordinates in the audit are 128x128 crop pixels unless marked as source.
Never read human review exports or independent-test labels in this command.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from evidence import select_joint

ROOT = Path(__file__).resolve().parent
V3 = ROOT.parent / "hpm_field_v3"
CACHE = V3 / "runs/recorded_clean"
STUDY = ROOT.parent / "inmeoreo2/HPM-Pose-Study/data"
JOINTS = ("left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip")
PARENT = (1, 0, 0, 1, 2, 3, 0, 1)


def field(z, names, shape):
    for name in names:
        if name in z and shape(z[name]):
            return z[name]
    raise ValueError(f"Missing {names}; available arrays: {[(k, z[k].shape) for k in z]}")


def to_crop(points, affine):
    linear = affine[:, :2, :2]
    return np.linalg.solve(linear, (points-affine[:, None, :2, 2]).transpose(0, 2, 1)).transpose(0, 2, 1)


def cache_clip(path):
    with np.load(path, allow_pickle=False) as z:
        rgb = field(z, ("rgb", "images", "image", "crops", "input_rgb"), lambda a: a.ndim == 4 and a.shape[1:] == (128,128,3))
        aff = field(z, ("source_from_input","affine","aff","affines","affine_to_source"), lambda a: a.ndim == 3 and a.shape[-1]==3)
        if rgb.dtype != np.uint8 or len(aff)!=len(rgb):
            raise ValueError("Expected aligned uint8 RGB and per-frame source-from-input affine")
        def teacher(names):
            keys=[k for k in z if any(k.lower().startswith(n+"_") for n in names)]
            candidates=list(dict.fromkeys([*names,*keys]))
            combined=[k for k in candidates if k in z and z[k].shape==(len(rgb),8,3)]
            if len(combined)==1:
                arr=z[combined[0]]
                xy,score=arr[:,:,:2],arr[:,:,2]
            elif not combined:
                xy=field(z,candidates,lambda a:a.shape==(len(rgb),8,2))
                score=field(z,candidates,lambda a:a.shape==(len(rgb),8))
            else:
                raise ValueError(f"Ambiguous 8-joint arrays: {combined}")
            return to_crop(xy, aff), score, xy
        rt = teacher(("rtmpose","rtm","rtm_source","rtmpose_source","rtm_xyc"))
        mp = teacher(("mediapipe","mp","mp_source","mediapipe_source","mp_xyc"))
        return rgb, aff, rt, mp, z["frame"], z["pts_seconds"]


def patch_track(prev, curr, point, weights=None):
    """Accept a patch displacement only if its reverse match returns nearby."""
    if not np.isfinite(point).all():
        return None
    def match(a, b, p):
        x, y = np.rint(p).astype(int)
        margin = 5 if weights is not None else 3
        if not (margin<=x<a.shape[1]-margin and margin<=y<a.shape[0]-margin):
            return None
        patch = a[y-3:y+4,x-3:x+4]
        if patch.std()<5:
            return None
        scores = []
        for v in range(max(margin,y-8),min(b.shape[0]-margin,y+9),2):
            for u in range(max(margin,x-8),min(b.shape[1]-margin,x+9),2):
                candidate = b[v-3:v+4,u-3:u+4]
                cost = np.abs((patch-patch.mean())-(candidate-candidate.mean())).mean()
                rank = cost
                if weights is not None:
                    features = []
                    for radius in (1,3,5):
                        source=a[y-radius:y+radius+1,x-radius:x+radius+1]
                        dest=b[v-radius:v+radius+1,u-radius:u+radius+1]
                        diff=source-dest
                        features.extend([np.abs(diff).mean()/32, np.abs(diff-diff.mean()).mean()/32])
                    rank=float(np.dot(weights,features))
                scores.append((rank,u,v,cost))
        scores.sort()
        if len(scores)<2 or scores[0][3]>22 or scores[1][0]-scores[0][0]<(0.02 if weights is not None else 1):
            return None
        return np.array(scores[0][1:3], dtype=float)
    forward = match(prev,curr,point)
    if forward is None:
        return None
    reverse = match(curr,prev,forward)
    return forward if reverse is not None and np.linalg.norm(reverse-point)<=3 else None


def build_clip(path, out, student=None, patch_weights=None):
    rgb, aff, rt, mp, frames, times = cache_clip(path)
    r, rs, raw_r = rt
    m, ms, raw_m = mp
    if student is not None and student.shape!=r.shape:
        raise ValueError("Student crop coordinates must align to the same frames and joints")
    target = np.full_like(r, np.nan, dtype=np.float32)
    gray = rgb.mean(axis=-1, dtype=np.float32)
    count = {}
    with (out/(path.stem+"_joints.csv")).open("x",newline="",encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("frame","seconds","joint","rt_x_source","rt_y_source","rt_score","mp_x_source",
                         "mp_y_source","mp_visibility","hpm_x_crop","hpm_y_crop","teacher_gap_spans",
                         "tracked_x","tracked_y","direction_disagreement_deg","rt_segment_deg","mp_segment_deg",
                         "rt_elbow_deg","mp_elbow_deg","rgb_edge","candidate_costs",
                         "choice","status","occlusion","pseudo_x_crop","pseudo_y_crop"))
        for i in range(len(rgb)):
            dy, dx = np.gradient(gray[i])
            magnitude = np.hypot(dx,dy)
            edge = np.clip(magnitude/max(1,np.percentile(magnitude,95)),0,1)
            scale = np.linalg.norm(r[i,0]-r[i,1])
            for j, parent in enumerate(PARENT):
                track = None
                if i and 0<times[i]-times[i-1]<=0.8:
                    track = patch_track(gray[i-1],gray[i],r[i-1,j],patch_weights)
                hpm = None if student is None else student[i,j]
                dec = select_joint(r[i,j],m[i,j],hpm,track,edge,scale)
                first, second = r[i,j]-r[i,parent], m[i,j]-m[i,parent]
                norm = np.linalg.norm(first)*np.linalg.norm(second)
                angle = np.degrees(np.arccos(np.clip(first@second/norm,-1,1))) if norm>1 else np.nan
                def elbow_angle(points):
                    if j not in (2,3): return ""
                    u,v=points[i,j-2]-points[i,j],points[i,j+2]-points[i,j]
                    d=np.linalg.norm(u)*np.linalg.norm(v)
                    return float(np.degrees(np.arccos(np.clip(u@v/d,-1,1)))) if d>1 else ""
                state = dec.state
                if not (ms[i,j]>=.5 and rs[i,j]>=.25):
                    state = "hold_low_visibility_or_score"
                elif np.isfinite(angle) and j>=2 and angle>60:
                    state = "hold_limb_direction"
                if state=="auto_pseudo":
                    target[i,j] = dec.xy
                count[state] = count.get(state,0)+1
                xy = target[i,j]
                at = edge[tuple(np.rint(xy[::-1]).astype(int))] if np.isfinite(xy).all() else ""
                writer.writerow((frames[i],times[i],JOINTS[j],*raw_r[i,j],rs[i,j],*raw_m[i,j],ms[i,j],
                                 *(hpm if hpm is not None else ("","")),dec.teacher_gap,
                                 *(track if track is not None else ("","")),angle,
                                 np.degrees(np.arctan2(first[1],first[0])),np.degrees(np.arctan2(second[1],second[0])),
                                 elbow_angle(r),elbow_angle(m),at,json.dumps(dec.costs),
                                 dec.candidate,state,"unknown",*(xy if np.isfinite(xy).all() else ("",""))))
    np.savez_compressed(out/(path.stem+".npz"),rgb=rgb,xy=target,source_from_input=aff,frame=frames,seconds=times)
    return count


def build_all(out, patch_weights=None):
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((CACHE/"manifest.json").read_text(encoding="utf8"))
    frame_counts={"ballet_0911":160,"ballet_1607":158,"chelsie_0256_take2":356}
    if len(manifest)!=len(frame_counts) or {item["clip"] for item in manifest}!=frame_counts.keys():
        raise ValueError("V4 requires the three frozen V3 recordings")
    report = {}
    for item in manifest:
        clip = item["clip"]
        if item["role"] not in ("train","validation"):
            raise ValueError("Unexpected source role; refusing to load it")
        report[clip] = build_clip(CACHE/(clip+".npz"),out,patch_weights=patch_weights)
        if sum(report[clip].values())!=frame_counts[clip]*len(JOINTS):
            raise ValueError(f"Unexpected processed frame count for {clip}: {report[clip]}")
    (out/"counts.json").write_text(json.dumps(report,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--learned-tracker",action="store_true",help="Use the frozen three-seed real-patch ensemble")
    args=parser.parse_args()
    weights=None
    if args.learned_tracker:
        fitted=json.loads((ROOT/"runs/real_patch/metrics.json").read_text())
        weights=np.mean([r["models"]["both"]["weights"] for r in fitted],axis=0)
    build_all(args.out,weights)
