"""Apply the legacy action MLP to matched six-frame 2D inputs on one held-out group set."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from schema import JOINTS,read_csv


def collect(project,video,out):
    import cv2
    from frozen_data import frozen,digest
    rows,groups,clocks,fps,_=frozen(project)
    expected=json.loads((project/'access_dance_final/report/hpm_pose_pilot/metrics.json').read_text())['video_sha256']
    if digest(video)!=expected:
        raise ValueError('Unknown source video')
    ids=np.unique(clocks)
    wanted=set(ids)
    images=[]
    cap=cv2.VideoCapture(str(video))
    try:
        for f in range(ids[-1]+1):
            if not cap.grab(): raise IOError(f)
            if f in wanted:
                ok,im=cap.retrieve()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES))!=f+1: raise IOError(f)
                images.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    out.mkdir(parents=True,exist_ok=False)
    np.savez(out/'frames.npz',ids=ids,frames=np.stack(images))


def prepare_inputs(project,out,onnx):
    import cv2
    import onnxruntime as ort
    from compare_pose import MP_IDS,infer_rtm,subject_crop
    from frozen_data import digest
    if digest(onnx)!=json.loads((project/'access_dance_final/report/hpm_pose_pilot/metrics.json').read_text())['model_sha256']:
        raise ValueError('Unexpected teacher weights')
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=4
    session=ort.InferenceSession(str(onnx),opts,providers=['CPUExecutionProvider'])
    with np.load(out/'frames.npz') as src,np.load(out/'boxes.npz') as det:
        ids,images=src['ids'],src['frames']
        np.testing.assert_array_equal(ids,det['ids'])
        boxes=det['boxes']
    with np.load(project/'research_foundation/motion_labels_v3/reextracted_pose.npz') as src:
        lu={f:i for i,f in enumerate(src['frames'])}
        mp=src['plane'][[lu[f] for f in ids]][:,MP_IDS,:2]*[1,-1]
    crops,rtm,affines=[],[],[]
    for image,box in zip(images,boxes):
        crop,inv=subject_crop(image,box)
        arr=np.zeros((128,128,3),np.uint8)
        arr[:,16:112]=cv2.resize(crop,(96,128),interpolation=cv2.INTER_AREA)
        crops.append(arr)
        affines.append(inv@np.array([[2,0,-31.5],[0,2,.5],[0,0,1]]))
        rtm.append(infer_rtm(session,crop,inv)[:,:2])
    np.savez_compressed(out/'inputs.npz',ids=ids,rgb=crops,affines=affines,mp=mp,rtm=rtm)


def feature(points,with_geometry):
    root=points[:,:,6:8].mean(2,keepdims=True)
    width=np.linalg.norm(points[:,:,0]-points[:,:,1],axis=-1).mean(1).clip(5)
    p=(points-root)/width[:,None,None,None]
    delta=np.diff(p,axis=1,prepend=p[:,:1])
    parts=[p.reshape(*p.shape[:2],-1),delta.reshape(*p.shape[:2],-1)]
    if with_geometry:
        arm=p[:,:,2:4]-p[:,:,:2]
        fore=p[:,:,4:6]-p[:,:,2:4]
        def unit(x): return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1e-6)
        parts.extend([unit(arm).reshape(*p.shape[:2],-1),unit(fore).reshape(*p.shape[:2],-1),
                      (-unit(arm)*unit(fore)).sum(-1),np.linalg.norm(p[:,:,4:6]-p[:,:,:2],axis=-1)])
    return np.concatenate(parts,axis=-1)


def classify(project,out,runs,manifest):
    import torch
    from frozen_data import frozen,save_csv
    from infer import load
    from pose import decode
    from experiment import suppression
    from run_joint_ablation import fit,scale_block
    torch.set_num_threads(4)
    rows,groups,clocks,fps,reference=frozen(project)
    data=json.loads(manifest.read_text())['records']
    train_groups={r['group'] for r in data if r['split']=='train'}
    test_groups={r['group'] for r in data if r['split']=='pilot'}
    if train_groups & test_groups or train_groups|test_groups!=set(groups):
        raise ValueError('Pose/action group mismatch')
    train=np.flatnonzero(np.isin(groups,list(train_groups)))
    test=np.flatnonzero(np.isin(groups,list(test_groups)))
    labels=torch.tensor([int(r['study_id']) for r in rows])
    with np.load(out/'inputs.npz') as a:
        rgb=torch.from_numpy(a['rgb']).permute(0,3,1,2).float()/255
        poses={'mediapipe_archive':a['mp'],'rtmpose':a['rtm']}
        m=a['affines']
        idx=np.searchsorted(a['ids'],clocks)
        np.testing.assert_array_equal(a['ids'][idx],clocks)
    for kind in ('square','hex','transfer'):
        with torch.inference_mode():
            model=load(sorted((runs/kind).glob('epoch_*.pt'))[-1])
            xy=torch.cat([decode(model(b)) for b in rgb.split(12)]).numpy()
        poses[kind]=xy@m[:,:,:2].transpose(0,2,1)+m[:,None,:,2]
    np.savez_compressed(out/'poses_2d.npz',clocks=clocks,joint_names=JOINTS,**{k:v[idx] for k,v in poses.items()})
    pred_rows,metrics,per_class=[],[],[]
    for model,points in poses.items():
        p=points[idx]
        reflected=p[:,:,[1,0,3,2,5,4,7,6]]*[-1,1]
        for geometry in (False,True):
            path='position_motion_geometry' if geometry else 'position_motion'
            x,xm=scale_block(feature(p,geometry),feature(reflected,geometry),train)
            for seed in (42,7,19):
                pred=fit(torch.tensor(x,dtype=torch.float32),torch.tensor(xm,dtype=torch.float32),labels,train,test,60,seed,suppression)
                true=labels[test].numpy()
                f1s=[]
                for k in sorted(set(labels.tolist())):
                    tp=int(((true==k)&(pred==k)).sum())
                    actual=int((true==k).sum())
                    predicted=int((pred==k).sum())
                    f1=2*tp/(actual+predicted) if actual+predicted else 0.
                    if actual: f1s.append(f1)
                    per_class.append(dict(model=model,path=path,seed=seed,label=next(r['study_label'] for r in rows if int(r['study_id'])==k),
                        support=actual,predicted=predicted,precision=tp/predicted if predicted else 0,recall=tp/actual if actual else None,f1=f1))
                metrics.append(dict(model=model,path=path,seed=seed,train=len(train),test=len(test),correct=int((pred==true).sum()),
                    accuracy=float((pred==true).mean()),macro_f1_present=float(np.mean(f1s))))
                for i,y in zip(test,pred):
                    pred_rows.append(dict(model=model,path=path,seed=seed,segment=rows[i]['segment_id'],group=groups[i],truth=int(labels[i]),prediction=int(y)))
    save_csv(out/'action_metrics.csv',metrics)
    save_csv(out/'per_class.csv',per_class)
    save_csv(out/'action_predictions.csv',pred_rows)
    save_csv(out/'split.csv',[dict(segment=r['segment_id'],group=g,split='train' if g in train_groups else 'test',action=r['study_label']) for r,g in zip(rows,groups)])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['collect','prepare','classify'])
    parser.add_argument('project',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('asset',type=Path)
    parser.add_argument('--manifest',type=Path)
    a=parser.parse_args()
    for sub in ('access_dance_final/tools','access_dance_final/rgb_hpm','access_dance_final/hpm_pose','research_foundation/hpm_v4'):
        sys.path.insert(0,str(a.project/sub))
    if a.stage=='collect': collect(a.project,a.asset,a.out)
    elif a.stage=='prepare': prepare_inputs(a.project,a.out,a.asset)
    else: classify(a.project,a.out,a.asset,a.manifest)
