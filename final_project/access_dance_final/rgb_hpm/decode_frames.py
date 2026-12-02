"""Decode the exact sampled video frames and derive performer-aligned crops."""
import argparse
from pathlib import Path

import cv2
import numpy as np

from frozen_data import DEFAULT_PROJECT, digest, frozen, save_json

WIDTH, HEIGHT = 624, 540
FULL_WIDTH, FULL_HEIGHT = 224, 194
CROP_SIZE = 112


def roi(plane):
    shoulder = plane[:, [11,12], :2]
    conf = plane[:, [11,12], 3]
    reliable = np.isfinite(shoulder).all((1,2)) & (conf >= .5).all(1)
    if not reliable.any():
        raise ValueError("No trusted shoulder pair in the segment; check the track.")
    pixel = shoulder * [1,-1]
    scale = np.linalg.norm(pixel[:,0] - pixel[:,1], axis=1)
    center = pixel.mean(1)
    center[~reliable] = np.median(center[reliable],axis=0)
    center = np.stack([np.median(center[max(i-2,0):i+3],axis=0) for i in range(len(center))])
    minimum = np.clip(np.median(scale[reliable])*3.15, 202, 420)
    center += [0, minimum*.08]
    arms = plane[:, [13,14,15,16]]
    usable = np.isfinite(arms).all(-1) & (arms[..., 3] >= .5)
    distant = np.abs(arms[..., :2]*[1,-1] - center[:,None]).max(-1)
    extent = np.quantile(distant[usable], .97) if usable.any() else 0
    side = int(np.clip(max(minimum, 2*(extent+14)), 202, 470))
    left_top = np.clip(np.rint(center - side/2), 0, [WIDTH-side, HEIGHT-side]).astype(int)
    return np.concatenate((left_top, left_top+side), axis=-1)


def run(project, video, out):
    rows, _, clocks, fps, _ = frozen(project)
    if out.exists():
        raise FileExistsError(out)
    with np.load(project/"research_foundation/motion_labels_v3/reextracted_pose.npz", allow_pickle=False) as stored:
        frames, points, pose = stored["frames"], stored["plane"], stored["world"]
    index = {int(f):i for i,f in enumerate(frames)}
    boxes, selected_plane, selected_pose = [], [], []
    for row, clock in zip(rows,clocks):
        start, stop = int(row["start_frame"]), int(row["stop_frame_exclusive"])
        ids = [index[f] for f in range(start,stop)]
        all_boxes = roi(points[ids])
        boxes.append(all_boxes[clock-start])
        selected_plane.append(points[[index[f] for f in clock]])
        selected_pose.append(pose[[index[f] for f in clock]])
    boxes, selected_plane, selected_pose = map(np.stack, (boxes, selected_plane, selected_pose))
    requested = np.unique(clocks)
    full, crops = {}, []
    cap = cv2.VideoCapture(str(video))
    try:
        values = [round(cap.get(x)) for x in (cv2.CAP_PROP_FRAME_WIDTH,cv2.CAP_PROP_FRAME_HEIGHT,cv2.CAP_PROP_FRAME_COUNT)]
        if values != [WIDTH,HEIGHT,5048] or abs(cap.get(cv2.CAP_PROP_FPS)-fps) > .005:
            raise ValueError("Input must be the original development clip (624x540, 5,048 frames, 29.692 FPS).")
        seek_to = iter(requested)
        desired = next(seek_to)
        for f in range(requested[-1]+1):
            if not cap.grab():
                raise ValueError(f"Cannot advance to frame {f}")
            if f != desired:
                continue
            ok, image = cap.retrieve()
            if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != f+1:
                raise ValueError(f"Cannot decode exact frame {f}")
            full[int(f)] = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            desired = next(seek_to,None)
    finally:
        cap.release()
    for sequence, roi_boxes in zip(clocks,boxes):
        crops.append([cv2.resize(full[int(f)][y0:y1,x0:x1],(CROP_SIZE,CROP_SIZE),interpolation=cv2.INTER_AREA)
                      for f,(x0,y0,x1,y1) in zip(sequence,roi_boxes)])
    originals=np.stack([cv2.resize(full[int(f)],(FULL_WIDTH,FULL_HEIGHT),interpolation=cv2.INTER_AREA) for f in requested])
    wrists=selected_plane[:, :, [15,16], :2] * [1,-1]
    left_top,right_bottom=boxes[:,:,None,:2],boxes[:,:,None,2:]
    wrist_visible=selected_plane[:,:,[15,16],3]>=.5
    contained=((wrists>=left_top)&(wrists<right_bottom)).all(-1) & wrist_visible
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out/"aligned_rgb.npz", rgb=np.asarray(crops), full_rgb=originals,
                        clocks=clocks, full_frames=requested, boxes=boxes, plane=selected_plane,
                        visual_world=selected_pose, segment_ids=np.array([r["segment_id"] for r in rows]))
    save_json(out/"rgb_manifest.json", dict(video_sha256=digest(video), width=WIDTH, height=HEIGHT,
              fps=fps, segments=len(rows), unique_sampled_frames=len(requested), cropped_visible_wrists=int(contained.sum()),
              visible_wrists=int(wrist_visible.sum()), source_video="clip_001", mirror_pilot_used=False,
              crop="Five-frame shoulder-center crop within each segment; extent includes reliable elbows/wrists; shared for RGB and depth."))
    print(f"{len(requested)} decoded original frames · {contained.sum()}/{wrist_visible.sum()} visible sampled wrists inside crop")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",type=Path,default=DEFAULT_PROJECT)
    p.add_argument("--video",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.project,a.video,a.out)
