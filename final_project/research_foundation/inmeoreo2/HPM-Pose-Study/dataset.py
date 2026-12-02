import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from schema import SIZE,HEAT,JOINTS


class PoseDataset(Dataset):
    def __init__(self,manifest,split):
        path=Path(manifest)
        doc=json.loads(path.read_text(encoding='utf8'))
        if doc['joint_order']!=JOINTS:
            raise ValueError('Unexpected joint order')
        self.rows=[r for r in doc['records'] if r['split']==split]
        if not self.rows:
            raise ValueError(f'Empty split: {split}')
        self.items=[]
        grid_y,grid_x=torch.meshgrid(torch.arange(HEAT),torch.arange(HEAT),indexing='ij')
        for row in self.rows:
            with Image.open(path.parent/row['image']) as im:
                if im.size!=(SIZE,SIZE):
                    raise ValueError(row['image'])
                rgb=torch.from_numpy(np.array(im.convert('RGB'))).permute(2,0,1).float()/255
            affine=np.array(row['source_from_input'])
            xy=np.array([[j['x'],j['y']] for j in row['joints']],dtype=float)
            net=(xy-affine[:,2])@np.linalg.inv(affine[:,:2]).T
            inside=(np.isfinite(net).all(1)&(net>=0).all(1)&(net<=SIZE-1).all(1))
            weight=torch.tensor([j['confidence'] if j['state'] in ('visible','pseudo') else 0 for j in row['joints']],dtype=torch.float32)
            weight*=torch.from_numpy(inside)
            centers=torch.from_numpy(np.nan_to_num(net)).float()*(HEAT-1)/(SIZE-1)
            dist=(grid_x-centers[:,0,None,None]).square()+(grid_y-centers[:,1,None,None]).square()
            target=torch.exp(-dist/(2*1.4**2))
            self.items.append((rgb,target,weight))

    def __len__(self):
        return len(self.items)

    def __getitem__(self,index):
        return self.items[index]


def objective(logits,target,weight):
    # Normalize each finite Gaussian as a spatial probability distribution.
    target=target.flatten(2)
    density=target/target.sum(-1,keepdim=True).clamp_min(1e-12)
    nll=-(density*logits.flatten(2).log_softmax(-1)).sum(-1)
    return (nll*weight).sum()/weight.sum().clamp_min(1e-12)
