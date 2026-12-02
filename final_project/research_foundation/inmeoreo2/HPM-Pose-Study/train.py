import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

if os.name=='nt' and (Path(sys.base_prefix)/'Library/bin').is_dir():
    os.environ['PATH']=str(Path(sys.base_prefix)/'Library/bin')+os.pathsep+os.environ['PATH']

import numpy as np
import torch
from torch.utils.data import DataLoader
from dataset import PoseDataset,objective
from pose import make_model


def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    if args.kind=='transfer' and args.weights is None:
        raise ValueError('Specify the public Mask R-CNN checkpoint for transfer training')
    data=PoseDataset(args.manifest,'train')
    loader=DataLoader(data,batch_size=args.batch,shuffle=True,generator=torch.Generator().manual_seed(args.seed))
    device=torch.device(args.device)
    model=make_model(args.kind,args.weights).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    args.out.mkdir(parents=True,exist_ok=False)
    details=dict(kind=args.kind,seed=args.seed,batch=args.batch,epochs=args.epochs,torch=torch.__version__,
                 device=str(device),manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                 parameters=sum(p.numel() for p in model.parameters()),torch_threads=torch.get_num_threads(),
                 parameter_shapes={k:list(v.shape) for k,v in model.named_parameters()},
                 transfer_source_sha256=hashlib.sha256(args.weights.read_bytes()).hexdigest() if args.weights else None,
                 initialization='COCO Mask R-CNN ResNet50 partial backbone' if args.kind=='transfer' else 'random',
                 optimizer='AdamW lr=.001 weight_decay=.01',loss='Gaussian spatial cross-entropy, weighted by valid joints')
    if device.type=='cuda':
        torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    cpu_start=time.process_time()
    hist=[]
    for epoch in range(1,args.epochs+1):
        model.train()
        losses=[]
        for rgb,target,mask in loader:
            optimizer.zero_grad(set_to_none=True)
            logits=model(rgb.to(device))
            loss=objective(logits,target.to(device),mask.to(device))
            if not loss.isfinite():
                raise FloatingPointError('Non-finite training loss')
            loss.backward()
            if not hist and not losses:
                details['first_gradient_l2']=float(torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None])))
                if not np.isfinite(details['first_gradient_l2']) or details['first_gradient_l2']<=0:
                    raise FloatingPointError('Invalid first gradient')
            optimizer.step()
            losses.append((float(loss.detach()),float(mask.sum())))
        epoch_loss=float(np.average([x for x,_ in losses],weights=[w for _,w in losses]))
        hist.append(dict(epoch=epoch,train_loss=epoch_loss))
        if epoch in (1,args.epochs):
            print(args.kind,epoch,epoch_loss,flush=True)
            torch.save(dict(kind=args.kind,state=model.state_dict(),epoch=epoch),args.out/f'epoch_{epoch:03d}.pt')
    details['wall_seconds']=time.perf_counter()-start
    details['cpu_process_seconds']=time.process_time()-cpu_start
    details['peak_cuda_bytes']=torch.cuda.max_memory_allocated() if device.type=='cuda' else None
    details['checkpoint_bytes']=(args.out/f'epoch_{args.epochs:03d}.pt').stat().st_size
    with (args.out/'history.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['epoch','train_loss'])
        writer.writeheader()
        writer.writerows(hist)
    details['training_loss_first_last']=[hist[0]['train_loss'],hist[-1]['train_loss']]
    model.eval()
    x=data[0][0][None].to(device)
    with torch.inference_mode():
        latencies=[]
        for step in range(45):
            if device.type=='cuda':
                torch.cuda.synchronize()
            begin=time.perf_counter()
            model(x)
            if device.type=='cuda':
                torch.cuda.synchronize()
            if step>=5:
                latencies.append(1000*(time.perf_counter()-begin))
    details['batch1_forward_median_ms']=float(np.median(latencies))
    (args.out/'run.json').write_text(json.dumps(details,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('kind',choices=['square','hex','roundtrip','transfer'])
    p.add_argument('manifest',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--weights',type=Path)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs',type=int,default=14)
    p.add_argument('--batch',type=int,default=12)
    p.add_argument('--seed',type=int,default=416)
    run(p.parse_args())
