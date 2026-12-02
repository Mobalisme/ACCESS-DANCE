"""Fixed, post-hoc 3x3 probability centroid around the argmax, without retraining."""
from pathlib import Path
import argparse
import numpy as np
from schema import HEAT,SIZE,JOINTS,read_csv
from evaluate import save_csv


def run(root):
    rows=[]
    for seed,folder in [(416,'evaluated'),(417,'evaluated_417'),(418,'evaluated_418')]:
        records=read_csv(root/folder/'coordinates.csv')
        for path in sorted((root/folder/'heatmaps').glob('*.npz')):
            frame,kind=path.stem.split('_')
            with np.load(path) as z:
                heat,affine=z['probability'],z['source_from_input']
            for r in records:
                if r['model']!=kind or frame!=r['frame'] or r['reference_state']!='visible': continue
                h=heat[JOINTS.index(r['joint'])]
                y,x=np.unravel_index(np.argmax(h),h.shape)
                ys,xs=np.mgrid[max(y-1,0):min(y+2,HEAT),max(x-1,0):min(x+2,HEAT)]
                w=h[ys,xs].astype(float)
                xy=np.array([(xs*w).sum(),(ys*w).sum()])/w.sum()*(SIZE-1)/(HEAT-1)
                source=xy@affine[:,:2].T+affine[:,2]
                err=float(np.linalg.norm(source-[float(r['reference_x']),float(r['reference_y'])]))
                rows.append(dict(seed=seed,frame=frame,model=kind,joint=r['joint'],x=source[0],y=source[1],
                    original_px=float(r['error_px']),refined_px=err,original_hit=int(r['hit']),refined_hit=int(err<=.2*float(r['shoulder_width']))))
    save_csv(root/'diagnostics/subpixel.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    run(p.parse_args().root)
