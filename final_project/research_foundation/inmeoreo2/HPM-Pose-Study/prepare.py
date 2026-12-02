"""Collect exact RGB frames, then make teacher-train and visual-pilot manifests."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from schema import JOINTS, SIZE, read_csv


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def collect(project, video, out):
    pilot = project/'access_dance_final/report/hpm_pose_pilot'
    known = json.loads((pilot/'metrics.json').read_text())
    if digest(video) != known['video_sha256']:
        raise ValueError('Unexpected video hash')
    segments = read_csv(project/'research_foundation/motion_labels_v3/segments.csv')
    refs = read_csv(pilot/'reference_2d.csv')
    eval_ids = {int(r['frame']) for r in refs}
    def span(row):
        return range(int(row['start_frame']), int(row['stop_frame_exclusive']))
    reserved = {r['choreography_group'] for r in segments if any(f in span(r) for f in eval_ids)}
    selections = {}
    for row in segments:
        if row['evaluation_status'] != 'evaluate':
            continue
        group = row['choreography_group']
        frames = span(row)
        selected = sorted(eval_ids.intersection(frames)) if group in reserved else np.linspace(frames.start, frames.stop-1, min(8,len(frames)),dtype=int)
        for frame in selected:
            f = int(frame)
            if f in selections:
                raise ValueError(f'Duplicate frame {f}')
            selections[f] = dict(frame=f,group=group,segment=row['segment_id'],action=row['study_label'],
                                 split='pilot' if group in reserved else 'train',recording='clip_001')
    if {f for f,r in selections.items() if r['split']=='pilot'} != eval_ids:
        raise ValueError('Missing pilot frame')
    out.mkdir(parents=True, exist_ok=False)
    cap = cv2.VideoCapture(str(video))
    images = []
    ids = sorted(selections)
    try:
        for f in range(ids[-1]+1):
            if not cap.grab():
                raise IOError(f'Decode failed at {f}')
            if f in selections:
                ok, bgr = cap.retrieve()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != f+1:
                    raise IOError(f'Frame mismatch at {f}')
                images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    np.savez(out/'frames.npz', ids=ids,frames=np.stack(images))
    (out/'frames.json').write_text(json.dumps([selections[f] for f in ids],indent=2))
    print('Frame counts',len(ids)-len(eval_ids),len(eval_ids),'held-out groups',sorted(reserved))


def label(project, out, model):
    import onnxruntime as ort
    sys.path.insert(0,str(project/'access_dance_final/hpm_pose'))
    from compare_pose import subject_crop, infer_rtm
    pilot = project/'access_dance_final/report/hpm_pose_pilot'
    refs = {(int(r['frame']),r['joint']):r for r in read_csv(pilot/'reference_2d.csv')}
    baseline = json.loads((pilot/'metrics.json').read_text())
    if digest(model)!=baseline['model_sha256'] or digest(pilot/'reference_2d.csv')!=baseline['reference_sha256']:
        raise ValueError('Teacher or reference mismatch')
    locked = {int(r['frame']):np.array([float(r[k]) for k in ('x0','y0','x1','y1')]) for r in read_csv(pilot/'target_boxes.csv')}
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(model),options,providers=['CPUExecutionProvider'])
    with np.load(out/'frames.npz') as frames, np.load(out/'boxes.npz') as boxes:
        np.testing.assert_array_equal(frames['ids'],boxes['ids'])
        images, boxes_xy = frames['frames'], boxes['boxes']
    records = json.loads((out/'frames.json').read_text())
    (out/'rgb').mkdir(exist_ok=False)
    for record,image,box in zip(records,images,boxes_xy):
        f = record['frame']
        train = record['split']=='train'
        if not train:
            box = locked[f]
        crop,inverse = subject_crop(image,box)
        # Exact archived 192x256 FOV. Half-size pixel-center resize plus 16px padding.
        arr = np.zeros((SIZE,SIZE,3),np.uint8)
        arr[:,16:112] = cv2.resize(crop,(96,128),interpolation=cv2.INTER_AREA)
        src_from_net = inverse @ np.array([[2,0,-31.5],[0,2,.5],[0,0,1]])
        name = f'rgb/{f:05d}.png'
        Image.fromarray(arr).save(out/name)
        pred = infer_rtm(session,crop,inverse) if train else None
        labels = []
        for j,joint in enumerate(JOINTS):
            if train:
                x,y,score = map(float,pred[j])
                labels.append(dict(x=x,y=y,state='pseudo',confidence=float(np.clip(score,0,1)),native_score=score))
            else:
                row = refs.get((f,joint),{})
                xy = [float(row[k]) for k in ('x_px','y_px')] if row.get('state')=='visible' else [None,None]
                labels.append(dict(x=xy[0],y=xy[1],state=row.get('state','unreviewed'),confidence=float(xy[0] is not None)))
        record.update(image=name,source_size=[image.shape[1],image.shape[0]],box=box.tolist(),
                      source_from_input=src_from_net.tolist(),joints=labels,
                      label_source='rtmpose_pseudo' if train else 'visual_pilot')
    (out/'manifest.json').write_text(json.dumps(dict(joint_order=JOINTS,records=records,
        source_sha256=baseline['video_sha256'],teacher_sha256=baseline['model_sha256']),indent=2))
    print('Saved',len(records),'RGB crops')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['collect','label'])
    parser.add_argument('project',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('asset',type=Path,help='video for collect, official teacher ONNX for label')
    a=parser.parse_args()
    if a.stage=='collect':
        collect(a.project,a.asset,a.out)
    else:
        label(a.project,a.out,a.asset)
