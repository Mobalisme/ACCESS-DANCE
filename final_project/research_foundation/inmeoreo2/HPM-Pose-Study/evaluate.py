import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image,ImageDraw,ImageFont
from dataset import PoseDataset
from infer import load
from pose import decode
from schema import JOINTS,HEAT,SIZE,read_csv


def save_csv(path,data):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


def transform(points,matrix):
    return points@matrix[:,:2].T+matrix[:,2]


def paint(source,xy,ref):
    tile=source.resize((208,208),Image.Resampling.BILINEAR)
    draw=ImageDraw.Draw(tile)
    def scaled(p): return tuple((p+.5)*208/SIZE-.5)
    if xy is not None:
        for ids,color in [([0,2,4],'#37e4df'),([1,3,5],'#ffad69')]:
            pts=[scaled(xy[i]) for i in ids]
            if np.isfinite(pts).all():
                draw.line(pts,fill=color,width=3)
        for p in xy:
            if np.isfinite(p).all():
                x,y=scaled(p)
                draw.ellipse((x-2,y-2,x+2,y+2),fill='white')
    for p in ref:
        if np.isfinite(p).all():
            x,y=scaled(p)
            draw.line((x-4,y,x+4,y),fill='#ffff38',width=2)
            draw.line((x,y-4,x,y+4),fill='#ffff38',width=2)
    return tile


def run(data,runs,baselines,out):
    out.mkdir(parents=True,exist_ok=False)
    (out/'heatmaps').mkdir()
    torch.set_num_threads(4)
    pilot=PoseDataset(data,'pilot')
    training=PoseDataset(data,'train')
    assert {r['group'] for r in pilot.rows}.isdisjoint(r['group'] for r in training.rows)
    raw=read_csv(baselines/'joints_2d.csv')
    archive={(int(r['frame']),r['model'],r['joint']):r for r in raw}
    names=['mediapipe_archive','mediapipe_same_crop','rtmpose','mean_pose','square','roundtrip','hex','transfer']
    models={k:load(sorted((runs/k).glob('epoch_*.pt'))[-1]) for k in names[4:]}
    # Training-only mean pose in standardized crop coordinates, ignoring RGB.
    totals=np.zeros((8,2))
    denom=np.zeros((8,1))
    for r,(_,_,weights) in zip(training.rows,training):
        m=np.array(r['source_from_input'])
        coords=np.array([[j['x'],j['y']] for j in r['joints']])
        points=(coords-m[:,2])@np.linalg.inv(m[:,:2]).T
        w=weights.numpy()[:,None]
        totals+=np.nan_to_num(points)*w
        denom+=w
    mean=totals/denom
    panels=['reference','mediapipe_same_crop','rtmpose','square','hex','transfer']
    canvas=Image.new('RGB',(208*len(panels),44+232*len(pilot)),(18,26,37))
    draw=ImageDraw.Draw(canvas)
    for col,title in enumerate(['Visual reference','MediaPipe crop','RTMPose-m','Square-Pose','Hex-Pose','Transfer-Pose']):
        draw.text((col*208+7,14),title,fill='white')
    predictions=[]
    with torch.inference_mode():
        for i,(record,(rgb,_,_)) in enumerate(zip(pilot.rows,pilot)):
            frame=record['frame']
            matrix=np.array(record['source_from_input'])
            truth=np.array([[j['x'],j['y']] for j in record['joints']],dtype=float)
            shoulder_width=np.linalg.norm(truth[0]-truth[1])
            def crop_xy(p): return (p-matrix[:,2])@np.linalg.inv(matrix[:,:2]).T
            results={}
            for name in names[:3]:
                rows=[archive[frame,name,j] for j in JOINTS]
                results[name]=np.array([[float(r[k]) if r[k] else np.nan for k in ('x_px','y_px')] for r in rows])
            results['mean_pose']=transform(mean,matrix)
            for name,model in models.items():
                logits=model(rgb[None])
                results[name]=transform(decode(logits)[0].numpy(),matrix)
                prob=logits.flatten(2).softmax(-1).reshape(8,HEAT,HEAT).numpy()
                np.savez_compressed(out/'heatmaps'/f'{frame}_{name}.npz',probability=prob,joints=JOINTS,source_from_input=matrix)
                if frame==2328:
                    sheet=Image.new('RGB',(128*4,150*2))
                    for j in range(8):
                        h=Image.fromarray(np.uint8(255*prob[j]/prob[j].max())).resize((128,128),Image.Resampling.BILINEAR)
                        base=Image.fromarray((rgb.permute(1,2,0).numpy()*120).astype('uint8')).convert('RGB')
                        tint=Image.new('RGB',(128,128),'#ff513a')
                        base.paste(tint,mask=h)
                        x,y=j%4*128,j//4*150
                        sheet.paste(base,(x,y))
                        ImageDraw.Draw(sheet).text((x+4,y+130),JOINTS[j],fill='white')
                    sheet.save(out/f'heatmap_2328_{name}.png')
            for name,points in results.items():
                for j,p in enumerate(points):
                    gt=truth[j]
                    visible=np.isfinite(gt).all()
                    finite=np.isfinite(p).all()
                    err=float(np.linalg.norm(p-gt)) if visible and finite else None
                    predictions.append(dict(frame=frame,action=record['action'],model=name,joint=JOINTS[j],
                        x_px=float(p[0]) if finite else None,y_px=float(p[1]) if finite else None,
                        reference_state=record['joints'][j]['state'],reference_x=gt[0] if visible else None,
                        reference_y=gt[1] if visible else None,shoulder_width=shoulder_width,error_px=err,
                        normalized=err/shoulder_width if err is not None else None,
                        hit=int(err is not None and err<=.2*shoulder_width) if visible else None))
            with Image.open(data.parent/record['image']) as src:
                for col,name in enumerate(panels):
                    xy=None if name=='reference' else crop_xy(results[name])
                    canvas.paste(paint(src,xy,crop_xy(truth)),(208*col,44+232*i))
                draw.text((7,44+232*i+210),f"f{frame}   {record['action']}    |    yellow + = visible reference",fill='white')
    canvas.save(out/'same_frame_comparison.png')
    save_csv(out/'coordinates.csv',predictions)
    stats=[]
    for name in names:
        for group in ['all','shoulder','elbow','wrist','hip']:
            rows=[r for r in predictions if r['model']==name and r['reference_state']=='visible' and (group=='all' or r['joint'].endswith(group))]
            finite=[r for r in rows if r['error_px'] is not None]
            stats.append(dict(model=name,joint=group,labeled=len(rows),finite=len(finite),hits=sum(r['hit'] for r in rows),
                mean_px=np.mean([r['error_px'] for r in finite]) if finite else None,
                normalized=np.mean([r['normalized'] for r in finite]) if finite else None))
    save_csv(out/'metrics.csv',stats)
    old=json.loads((baselines/'metrics.json').read_text())
    for s in stats:
        if s['model'] in names[:3] and s['joint']!='hip':
            entry=old['results'][s['model']][s['joint']]
            assert s['hits']==entry['pck_020_hits'] and np.isclose(s['mean_px'],entry['mean_px'])
    print([s for s in stats if s['joint']=='all'])


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['manifest','runs','baselines','out']: p.add_argument(name,type=Path)
    a=p.parse_args()
    run(a.manifest,a.runs,a.baselines,a.out)
