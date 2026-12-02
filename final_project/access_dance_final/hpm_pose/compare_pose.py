"""Compare archived MediaPipe and RTMPose in a uniform original-pixel joint format."""
import argparse
from pathlib import Path
import sys
from time import perf_counter

import cv2
import mediapipe as mp
import numpy as np
import onnxruntime as ort
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

DEFAULT_PROJECT = Path(__file__).resolve().parents[2]
# Anatomical sides. Values are the MediaPipe Pose and COCO-17 indices.
JOINTS = {"left_shoulder":(11,5),"right_shoulder":(12,6),"left_elbow":(13,7),"right_elbow":(14,8),
          "left_wrist":(15,9),"right_wrist":(16,10),"left_hip":(23,11),"right_hip":(24,12)}
MP_IDS, RTM_IDS = (list(x) for x in zip(*JOINTS.values()))
INPUT_SIZE = (192, 256)
FIGURE_FRAMES = (1244, 1253, 3531, 3543, 2328, 558)


def subject_crop(image, box):
    center = (box[:2] + box[2:]) / 2
    extent = (box[2:] - box[:2])*1.25
    scale = min(np.asarray(INPUT_SIZE)/extent)
    offset = np.asarray(INPUT_SIZE)/2 - scale*center
    transform = np.column_stack((np.eye(2)*scale,offset))
    crop = cv2.warpAffine(image,transform,INPUT_SIZE,flags=cv2.INTER_LINEAR)
    return crop,cv2.invertAffineTransform(transform)


def to_source(xy, inverse):
    return xy @ inverse[:,:2].T + inverse[:,2]


def infer_rtm(session, crop, inverse):
    mean = np.array([123.675,116.28,103.53],dtype=np.float32)
    std = np.array([58.395,57.12,57.375],dtype=np.float32)
    inputs = np.ascontiguousarray(((crop-mean)/std).transpose(2,0,1)[None])
    x, y = session.run(["simcc_x","simcc_y"],{"input":inputs})
    if x.shape!=(1,17,384) or y.shape!=(1,17,512):
        raise ValueError(f"Unexpected SimCC shapes: {x.shape}, {y.shape}")
    x,y = x[0,RTM_IDS],y[0,RTM_IDS]
    keypoints = np.column_stack((x.argmax(1),y.argmax(1)))/2
    score = np.minimum(x.max(1),y.max(1))
    return np.column_stack((to_source(keypoints,inverse),score))


def mediapipe_on_crop(model, crop, inverse):
    result = model.process(crop).pose_landmarks
    if result is None:
        return np.full((len(JOINTS),3),np.nan)
    raw = np.array([[result.landmark[i].x,result.landmark[i].y,result.landmark[i].visibility] for i in MP_IDS])
    return np.column_stack((to_source(raw[:,:2]*INPUT_SIZE,inverse),raw[:,2]))


def reference_rows(read_csv, path, ids):
    ref = {}
    for row in read_csv(path):
        f, name = int(row["frame"]), row["joint"]
        if f not in ids or name not in JOINTS or (f,name) in ref:
            raise ValueError(f"Invalid reference row: {row}")
        visible = row["state"]=="visible"
        xy = np.array([float(row["x_px"]),float(row["y_px"])]) if visible else None
        ref[f,name] = (row["state"],xy)
    # Normalization is defined by the visible reference shoulders of that frame.
    sw = {f:float(np.linalg.norm(ref[f,"left_shoulder"][1]-ref[f,"right_shoulder"][1]))
          for f in {k[0] for k in ref}}
    return ref,sw


def angle(points):
    shoulder,elbow,wrist = points
    a,b = shoulder-elbow,wrist-elbow
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.degrees(np.arccos(np.clip(np.dot(a,b)/denom,-1,1)))) if denom>0 else None


def table_rows(data, ids, segments, actions, references, shoulder_width):
    rows, angle_rows = [], []
    for model,poses in data.items():
        for f, seg, action, pose in zip(ids,segments,actions,poses):
            f = int(f)
            for name, (x,y,native) in zip(JOINTS,pose):
                state,ref = references.get((f,name),("unreviewed",None))
                available = bool(np.isfinite((x,y,native)).all())
                error = float(np.linalg.norm([x,y]-ref)) if available and ref is not None else None
                rows.append(dict(frame=f,segment=seg,action=action,joint=name,model=model,
                                 x_px=float(x) if available else None,y_px=float(y) if available else None,
                                 native_score=float(native) if available else None,reference_state=state,
                                 reference_x_px=ref[0] if ref is not None else None,
                                 reference_y_px=ref[1] if ref is not None else None,
                                 error_px=error,error_by_shoulder_width=error/shoulder_width[f] if error is not None else None))
            for side,idx in (("left",[0,2,4]),("right",[1,3,5])):
                actual = [references.get((f,list(JOINTS)[i]),("unreviewed",None))[1] for i in idx]
                angle_rows.append(dict(frame=f,segment=seg,action=action,side=side,model=model,
                                       angle_2d_deg=angle(pose[idx,:2]),
                                       reference_angle_2d_deg=angle(np.array(actual)) if all(x is not None for x in actual) else None))
    return rows,angle_rows


def scores(rows, models):
    results = {}
    for model in models:
        visible = [r for r in rows if r["model"]==model and r["reference_state"]=="visible"]
        for group in ("all","shoulder","elbow","wrist"):
            items = [r for r in visible if group=="all" or r["joint"].endswith(group)]
            measured = [r for r in items if r["error_by_shoulder_width"] is not None]
            errors = [r["error_by_shoulder_width"] for r in measured]
            hits = sum(e<=.2 for e in errors)
            results.setdefault(model,{})[group] = dict(labeled=len(items),finite=len(errors),pck_020_hits=hits,
                                                     pck_020=hits/len(items) if items else None,
                                                     mean_normalized_error=float(np.mean(errors)) if measured else None,
                                                     mean_px=float(np.mean([r["error_px"] for r in measured])) if measured else None)
    return results


def overlay(out, images, ids, actions, boxes, data, ref):
    fig,axes=plt.subplots(len(FIGURE_FRAMES),3,figsize=(10,14),layout="constrained")
    fig.suptitle("ACCESS DANCE | Same-frame 2D pose comparison",fontsize=17)
    titles = ("Original / visual reference", "Archived MediaPipe", "RTMPose-m / RGB person box")
    for ax,title in zip(axes[0],titles):
        ax.set_title(title,fontsize=11)
    for f,row in zip(FIGURE_FRAMES,axes):
        i=int(np.flatnonzero(ids==f)[0])
        for ax in row:
            ax.imshow(images[i])
            ax.set(xlim=(95,525),ylim=(385,80),xticks=[],yticks=[])
        row[0].set_ylabel(f"{actions[i]}\nf{f}",fontsize=10)
        for n in JOINTS:
            _, xy=ref.get((f,n),(None,None))
            if xy is not None:
                row[0].scatter(*xy,marker="+",color="#f5db54",s=68,linewidths=1.5)
        for ax,name in zip(row[1:],("mediapipe_archive","rtmpose")):
            pose=data[name][i]
            for slots,color in (([0,2,4],"#38dfdc"),([1,3,5],"#ff9d52")):
                points=pose[slots,:2]
                ax.plot(*points.T,color=color,linewidth=1.8)
                ax.scatter(*points.T,s=42,c=color,edgecolor="#162421",linewidth=.7,zorder=4)
                if name=="mediapipe_archive":
                    low=pose[slots,2]<.5
                    ax.scatter(*points[low].T,s=70,facecolor="none",edgecolor="white",linewidths=1.4,zorder=5)
        bbox=boxes[i]
        row[2].add_patch(Rectangle(bbox[:2],*(bbox[2:]-bbox[:2]),fill=False,color="white",linewidth=.9,linestyle="--"))
    fig.supxlabel("Cyan = performer left · Orange = right · White ring = MediaPipe visibility < 0.5",fontsize=10)
    fig.savefig(out,dpi=160,facecolor="white")
    plt.close(fig)


def run(project, frame_file, box_file, model_file, labels, out):
    sys.path.insert(0,str(project/"access_dance_final/rgb_hpm"))
    from frozen_data import digest,read_csv,save_csv,save_json
    if out.exists():
        raise FileExistsError(out)
    archive = project/"research_foundation/motion_labels_v3/reextracted_pose.npz"
    with (np.load(frame_file,allow_pickle=False) as frame, np.load(box_file,allow_pickle=False) as boxes,
          np.load(archive,allow_pickle=False) as past):
        ids,images,segments,actions=(frame[k] for k in ("ids","frames","segments","actions"))
        np.testing.assert_array_equal(ids,boxes["ids"])
        bbox=boxes["boxes"]
        native_boxes = [dict(frame=int(f),segment=s,x0=float(b[0]),y0=float(b[1]),x1=float(b[2]),y1=float(b[3]),
                             detector_score=float(d),eligible_people=int(n)) for f,s,b,d,n in
                        zip(ids,segments,bbox,boxes["detector_scores"],boxes["candidate_counts"])]
        idx={f:i for i,f in enumerate(past["frames"])}
        stored=past["plane"][[idx[f] for f in ids]][:,MP_IDS][:,:,[0,1,3]]
        stored[:,:,1] *= -1
        video_hash=str(frame["video_sha256"])
    references,sw=reference_rows(read_csv,labels,ids)
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    session=ort.InferenceSession(str(model_file),opts,providers=["CPUExecutionProvider"])
    rtm, matched, durations=[],[],[]
    with mp.solutions.pose.Pose(static_image_mode=True,model_complexity=2,min_detection_confidence=.5) as mp_pose:
        for image,box in zip(images,bbox):
            crop,inverse=subject_crop(image,box)
            started=perf_counter()
            rtm.append(infer_rtm(session,crop,inverse))
            durations.append(1000*(perf_counter()-started))
            matched.append(mediapipe_on_crop(mp_pose,crop,inverse))
    data=dict(mediapipe_archive=stored,rtmpose=np.stack(rtm),mediapipe_same_crop=np.stack(matched))
    rows, angles=table_rows(data,ids,segments,actions,references,sw)
    results=scores(rows,data)
    out.mkdir(parents=True,exist_ok=False)
    save_csv(out/"joint_mapping.csv",[dict(joint=n,mediapipe_pose_id=m,rtmpose_coco17_id=r) for n,(m,r) in JOINTS.items()])
    save_csv(out/"joints_2d.csv",rows)
    save_csv(out/"elbow_angles_2d.csv",angles)
    save_csv(out/"target_boxes.csv",native_boxes)
    save_json(out/"metrics.json",dict(frames=len(ids),distinct_segments=len(set(segments)), reference_frames=len(sw),
        coordinates="Original RGB pixels, X right and Y down; anatomical left/right.",
        score_convention="Native scores are retained; numerical thresholds are not compared between models.",
        model_sha256=digest(model_file),video_sha256=video_hash,archive_sha256=digest(archive),reference_sha256=digest(labels),
        onnxruntime=ort.__version__,mediapipe=mp.__version__,provider=session.get_providers(),
        inference_only_median_ms=float(np.median(durations[1:])),
        pck_threshold_shoulder_width=.2, results=results))
    overlay(out/"same_frame_overlay.png",images,ids,actions,bbox,data,references)
    for model,group in results.items():
        print(model,group["all"],"wrist",group["wrist"],flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    p.add_argument("--frames",type=Path,required=True)
    p.add_argument("--boxes",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--reference",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.project,a.frames,a.boxes,a.model,a.reference,a.out)
