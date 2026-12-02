"""Run on one RGB input crop using only Pillow, NumPy and PyTorch."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from pose import decode,make_model
from schema import JOINTS,SIZE


def load(path):
    checkpoint=torch.load(path,weights_only=True,map_location='cpu')
    model=make_model(checkpoint['kind'])
    model.load_state_dict(checkpoint['state'])
    return model.eval()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('checkpoint',type=Path)
    p.add_argument('crop',type=Path,help='Square RGB person crop, with the same letterbox convention as training')
    p.add_argument('out',type=Path)
    a=p.parse_args()
    torch.set_num_threads(4)
    with Image.open(a.crop) as img:
        width,height=img.size
        if width!=height:
            raise ValueError('Supply a square letterboxed crop')
        x=torch.from_numpy(np.array(img.convert('RGB').resize((SIZE,SIZE),Image.Resampling.BILINEAR))).permute(2,0,1)/255
    with torch.inference_mode():
        logits=load(a.checkpoint)(x[None])
        xy=(decode(logits)[0].numpy()+.5)*width/SIZE-.5
    a.out.mkdir(parents=True,exist_ok=False)
    np.save(a.out/'heatmap_logits.npy',logits[0].numpy())
    (a.out/'xy.json').write_text(json.dumps(dict(coordinate_space='input crop pixels',joints=dict(zip(JOINTS,xy.tolist()))),indent=2))
