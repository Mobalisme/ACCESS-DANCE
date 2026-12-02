"""Reuse ACCESS DANCE's VisualEncoder and action GRU with detector crops and 2D coordinates."""
import argparse
from pathlib import Path
import sys
import numpy as np
import torch
from action_bridge import feature
from schema import read_csv


def run(project,action,weights):
    for sub in ('research_foundation/hpm_v4','access_dance_final/tools','access_dance_final/rgb_hpm'):
        sys.path.insert(0,str(project/sub))
    from encode_video import frozen_rgb
    from frozen_data import frozen,save_csv
    from train_visual import fit,sampled_video
    from run_joint_ablation import scale_block
    torch.set_num_threads(3)
    rows,groups,clocks,_,_=frozen(project)
    split=read_csv(action/'split.csv')
    assert [r['segment'] for r in split]==[r['segment_id'] for r in rows]
    train=np.array([i for i,r in enumerate(split) if r['split']=='train'])
    test=np.array([i for i,r in enumerate(split) if r['split']=='test'])
    y=torch.tensor([int(r['study_id']) for r in rows])
    with np.load(action/'inputs.npz') as a:
        ix=np.searchsorted(a['ids'],clocks)
        np.testing.assert_array_equal(a['ids'][ix],clocks)
        maps=torch.from_numpy(frozen_rgb(a['rgb'],weights))[:,ix]
    # Original RGB-only path expects a depth channel and explicitly zeros it.
    visuals={'hex':sampled_video(maps,torch.zeros((*clocks.shape,16,16)),'hex')}
    with np.load(action/'poses_2d.npz') as p:
        np.testing.assert_array_equal(p['clocks'],clocks)
        poses={n:p[n] for n in ('mediapipe_archive','rtmpose','square','hex','transfer')}
    metrics=[]
    predictions=[]
    class_rows=[]
    for seed in (42,7,19):
        visual,_,_=fit('rgb_hex7',None,None,visuals,y,train,test,seed,60,{})
        for name,points in poses.items():
            flip=points[:,:,[1,0,3,2,5,4,7,6]]*[-1,1]
            original=feature(points,True)
            reflected=feature(flip,True)
            cut=feature(points,False).shape[-1]
            def scaled(sl):
                return torch.from_numpy(np.stack(scale_block(original[...,sl],reflected[...,sl],train))).float()
            s,g=scaled(slice(0,cut)),scaled(slice(cut,None))
            sk,_,_=fit('skeleton',s,g,visuals,y,train,test,seed,60,{})
            geo,_,_=fit('geometry',s,g,visuals,y,train,test,seed,60,{})
            for path,logits in [('P1',sk),('P2',visual),('P3',geo),('P1+P3',(sk+geo)/2),('P1+P2+P3',(sk+visual+geo)/3)]:
                if path=='P2' and name!='mediapipe_archive': continue
                model='shared_rgb' if path=='P2' else name
                pred=logits.argmax(1)
                true=y[test].numpy()
                f1=[]
                for k in sorted(set(true)):
                    tp=int(((pred==k)&(true==k)).sum())
                    n=int((true==k).sum())
                    called=int((pred==k).sum())
                    score=2*tp/(n+called)
                    f1.append(score)
                    class_rows.append(dict(model=model,path=path,seed=seed,label=next(r['study_label'] for r in rows if int(r['study_id'])==k),
                        support=n,precision=tp/called if called else 0.,recall=tp/n,f1=score))
                metrics.append(dict(model=model,path=path,seed=seed,test=len(test),accuracy=float((pred==true).mean()),macro_f1=float(np.mean(f1))))
                for i,guess in zip(test,pred):
                    predictions.append(dict(model=model,path=path,seed=seed,segment=rows[i]['segment_id'],truth=int(y[i]),prediction=int(guess)))
    save_csv(action/'fusion_metrics.csv',metrics)
    save_csv(action/'fusion_predictions.csv',predictions)
    save_csv(action/'fusion_per_class.csv',class_rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['project','action','resnet18']: p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.project,a.action,a.resnet18)
