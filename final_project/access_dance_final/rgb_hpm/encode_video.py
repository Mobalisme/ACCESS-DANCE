"""Cache frozen RGB features and monocular depth, on the same decoded frames."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from frozen_data import digest, save_json


def images(values):
    x=torch.from_numpy(np.ascontiguousarray(values)).permute(0,3,1,2).float()/255
    mean=x.new_tensor([.485,.456,.406])[None,:,None,None]
    std=x.new_tensor([.229,.224,.225])[None,:,None,None]
    return (x-mean)/std


@torch.inference_mode()
def frozen_rgb(rgb, weights):
    network=resnet18(weights=None)
    network.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    early=nn.Sequential(network.conv1,network.bn1,network.relu,network.maxpool,
                        network.layer1,network.layer2).eval()
    vectors=[]
    for x in (rgb,rgb[:,:,::-1,:]):
        vectors.append(torch.cat([early(b) for b in images(x).split(24)]).numpy())
    return np.stack(vectors)


@torch.inference_mode()
def frozen_depth(originals, implementation, weights, cv_path):
    if cv_path:
        sys.path.append(str(cv_path))
    sys.path.insert(0,str(implementation))
    from depth_anything_v2.dpt import DepthAnythingV2
    model=DepthAnythingV2(encoder="vits",features=64,out_channels=[48,96,192,384])
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    model.eval()
    maps=[]
    for i, batch in enumerate(images(originals).split(8)):
        score=model(F.interpolate(batch,(196,224),mode="bicubic",align_corners=False))
        maps.append(F.interpolate(score[:,None],originals.shape[1:3],mode="bilinear",align_corners=False)[:,0].numpy())
        if i%10==0:
            print(f"Relative depth {min((i+1)*8,len(originals))}/{len(originals)}",flush=True)
    return np.concatenate(maps)


def crop_depth(full, index, boxes):
    grid=(torch.arange(112)+.5)/112
    yy,xx=torch.meshgrid(grid,grid,indexing="ij")
    starts=torch.from_numpy(boxes[:,:2]).float()[:,None,None]
    extents=torch.from_numpy(boxes[:,2:]-boxes[:,:2]).float()[:,None,None]
    coords=(starts+torch.stack((xx,yy),-1)*extents)/torch.tensor([624,540])
    raw=F.grid_sample(torch.from_numpy(full[index,None]),coords*2-1,mode="bilinear",
                      align_corners=False,padding_mode="border")[:,0].numpy()
    low,high=np.quantile(raw,(.05,.95),axis=(1,2))
    normalized=np.clip((raw-low[:,None,None])/np.maximum((high-low)[:,None,None],1e-8),0,1)
    return normalized.astype(np.float32),low,high


def run(rgbfile, out, resnet, depth_module, depth_weights, cv_path):
    if out.exists():
        raise FileExistsError(out)
    torch.set_num_threads(4)
    with np.load(rgbfile,allow_pickle=False) as blob:
        clips, full, clocks, frames, boxes, ids=(blob[k] for k in ("rgb","full_rgb","clocks","full_frames","boxes","segment_ids"))
    x=clips.reshape(-1,*clips.shape[2:])
    enc=frozen_rgb(x,resnet).reshape(2,*clocks.shape,128,14,14)
    print(f"Frozen RGB {enc.shape}",flush=True)
    depth=frozen_depth(full,depth_module,depth_weights,cv_path)
    if not np.isfinite(depth).all():
        raise ValueError("Invalid relative depth.")
    index=np.searchsorted(frames,clocks.ravel())
    if not np.array_equal(frames[index],clocks.ravel()):
        raise ValueError("Frame mismatch in RGB/depth.")
    norm, low, high=crop_depth(depth,index,boxes.reshape(-1,4))
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/"video_features.npz", features=enc.astype(np.float16), relative_depth=depth,
                        depth_crop=norm.reshape(*clocks.shape,112,112), frames=frames, clocks=clocks, segment_ids=ids,
                        depth_low=low.reshape(clocks.shape),depth_high=high.reshape(clocks.shape))
    save_json(out/"encode_manifest.json",dict(resnet_weights_sha256=digest(resnet),depth_weights_sha256=digest(depth_weights),
              rgb_input_sha256=digest(rgbfile),depth="Depth Anything V2 Small relative score, 196x224 inference, not metric",
              stem="Frozen ImageNet ResNet-18 through layer2, true pixels per frame, 128x14x14",
              crop_depth_normalization="Per-crop 5th-95th percentile; raw maps preserved",
              relative_range_ratio_p95=float(np.quantile((high-low)/max(float(np.median(high-low)),1e-8),.95))))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rgb",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--resnet",type=Path,required=True)
    p.add_argument("--depth-module",type=Path,required=True)
    p.add_argument("--depth-weights",type=Path,required=True)
    p.add_argument("--opencv-site",type=Path)
    a=p.parse_args()
    run(a.rgb,a.out,a.resnet,a.depth_module,a.depth_weights,a.opencv_site)
