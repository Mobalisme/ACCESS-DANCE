"""Candidate coverage upper bound, quantization floor and synthetic held-out metrics."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from dataset import PoseDataset
from evaluate import save_csv
from infer import load
from pose import decode,HexConv,HexSampling
from schema import HEAT,SIZE,JOINTS,read_csv


def run(root):
    torch.set_num_threads(4)
    out=root/'diagnostics'
    out.mkdir(exist_ok=False)
    rows=[]
    for seed,folder in [(416,'evaluated'),(417,'evaluated_417'),(418,'evaluated_418')]:
        for file in sorted((root/folder/'heatmaps').glob('*.npz')):
            f,model=file.stem.split('_')
            with np.load(file) as z:
                m=z['source_from_input']
                h=torch.from_numpy(z['probability'])
            local=F.max_pool2d(h[None],5,stride=1,padding=2)[0]==h
            for r in read_csv(root/folder/'coordinates.csv'):
                if r['frame']!=f or r['model']!=model or r['reference_state']!='visible':
                    continue
                j=JOINTS.index(r['joint'])
                cand=torch.nonzero(local[j])
                order=h[j,cand[:,0],cand[:,1]].argsort(descending=True)
                cand=cand[order[:3]].flip(1).numpy()*(SIZE-1)/(HEAT-1)
                source=cand@m[:,:2].T+m[:,2]
                gt=np.array([float(r['reference_x']),float(r['reference_y'])])
                dist=np.linalg.norm(source-gt,axis=-1)
                gt_input=np.linalg.solve(m[:,:2],gt-m[:,2])
                nearest=np.clip(np.rint(gt_input*(HEAT-1)/(SIZE-1)),0,HEAT-1)*(SIZE-1)/(HEAT-1)
                rows.append(dict(seed=seed,frame=f,model=model,joint=r['joint'],num_candidates=len(dist),
                    candidates_source_px=json.dumps(source.tolist()),top1_error=float(dist[0]),oracle3_error=float(dist.min()),
                    top1_hit=int(dist[0]<=.2*float(r['shoulder_width'])),oracle3_hit=int(dist.min()<=.2*float(r['shoulder_width'])),
                    grid_floor_px=float(np.linalg.norm(nearest@m[:,:2].T+m[:,2]-gt))))
    save_csv(out/'candidates.csv',rows)
    synth=PoseDataset(root/'synthetic/manifest.json','synthetic_test')
    train_rows=PoseDataset(root/'synthetic/manifest.json','train').rows
    for key in ['actor','choreography']:
        assert {r[key] for r in synth.rows}.isdisjoint(r[key] for r in train_rows)
    scores=[]
    model=load(root/'synthetic_run/epoch_008.pt')
    with torch.inference_mode():
        for r,(x,_,mask) in zip(synth.rows,synth):
            xy=decode(model(x[None]))[0].numpy()
            gt=np.array([[j['x'],j['y']] for j in r['joints']])
            cam=r['camera']
            np.testing.assert_allclose(np.array(r['joints_camera_m'])[:,:2]*cam['pixels_per_metre']+[cam['cx'],cam['cy']],gt)
            for idx in np.flatnonzero(mask):
                e=np.linalg.norm(xy[idx]-gt[idx])
                scores.append(dict(frame=r['frame'],joint=JOINTS[idx],error_px=e,hit=int(e<=.2*np.linalg.norm(gt[0]-gt[1]))))
    save_csv(out/'synthetic_test.csv',scores)
    conv=HexConv(1,1)
    with torch.no_grad(): conv.weight.fill_(1)
    grid=HexSampling().rgb_grid*(SIZE-1)/2
    for row in [10,11]:
        impulse=torch.zeros(1,1,*grid.shape[:2])
        impulse[0,0,row,8]=1
        touched=torch.nonzero(conv(impulse)[0,0])
        d=(grid[touched[:,0],touched[:,1]]-grid[row,8]).norm(dim=-1)
        assert len(d)==7 and torch.allclose(d[d>0],torch.full((6,),(SIZE-1)/HEAT),atol=2e-5)
    print('Hex 6-neighbor parity test passed; synthetic heldout',len(scores),np.mean([r['error_px'] for r in scores]))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
