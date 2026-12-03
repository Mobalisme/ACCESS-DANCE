"""Fixed-budget particle division/fusion and part-conditioned residual competition."""
import math

import torch
from torch import nn
from torch.nn import functional as F
from paths import V2
from auxiliary import AuxiliaryPose


def sample(field, positions):
    return F.grid_sample(field,positions[:,None],align_corners=True,padding_mode="border").squeeze(2)


class Competition(nn.Module):
    def __init__(self, backbone_seed):
        super().__init__()
        self.base=AuxiliaryPose(True)
        self.base.load_state_dict(torch.load(V2/"runs/auxiliary"/f"aux_gate_{backbone_seed}.pt",weights_only=True))
        self.base.requires_grad_(False)
        self.score=nn.Sequential(nn.Linear(24+8+2+1,24),nn.SiLU(),nn.Linear(24,8))
        self.unknown=nn.Linear(24,8)
        nn.init.zeros_(self.score[-1].weight)
        nn.init.zeros_(self.score[-1].bias)
        y,x=torch.meshgrid(torch.arange(8),torch.arange(8),indexing="ij")
        self.register_buffer("centers",torch.stack((x,y),-1).flatten(0,1)/4-7/8)
        pattern=torch.zeros(3,7,2)
        pattern[1,:4]=torch.tensor([[-1,-1],[1,-1],[-1,1],[1,1]])/16
        angle=torch.arange(6)*math.pi/3
        pattern[2,1:]=torch.stack((angle.cos(),angle.sin()),-1)*.084
        self.register_buffer("pattern",pattern)
        self.register_buffer("random_order",torch.randperm(64,generator=torch.Generator().manual_seed(105)))

    @torch.no_grad()
    def encode(self,rgb):
        f=self.base.encoder(F.avg_pool2d(rgb,2))
        logits=self.base.local(f)+F.interpolate(self.base.context(f).reshape(len(f),8,8,8),
                          size=(16,16),mode="bilinear",align_corners=True)
        return f,logits,self.base.parts(f).softmax(1)

    def layout(self,sem,logits,mode,pairs):
        b=len(sem)
        if mode=="random":
            priority=self.random_order.expand(b,-1)
        elif mode in ("parts","evidence"):
            # Assign extra sites near regions with within-cell semantic disagreement or high joint density.
            if mode=="parts":
                variability=F.avg_pool2d(sem.square(),2)-F.avg_pool2d(sem,2).square()
                priority=variability.sum(1).flatten(1)
            else:
                density=logits.flatten(2).softmax(-1).reshape_as(logits)
                priority=F.max_pool2d(density.amax(1,keepdim=True),2).flatten(1)
        elif mode=="uniform":
            priority=sem.new_zeros(b,64)
        else:
            raise ValueError(mode)
        types=torch.ones(b,64,dtype=torch.long)
        if mode!="uniform" and pairs:
            order=priority.argsort(stable=True)
            types.scatter_(1,order[:,:pairs],0)
            types.scatter_(1,order[:,-pairs:],2)
        count=1+3*types
        mask=torch.arange(7)<count[...,None]
        pos=self.centers[None,:,None]+self.pattern[types]
        # Each coarse cell represents equal area regardless of how many sites it receives.
        area=(1/count.float())[...,None].expand(-1,-1,7)
        return pos[mask].reshape(b,256,2),area[mask].reshape(b,256),count

    def forward(self,encoded,mode="uniform",pairs=8,area_correct=True):
        f,logits,sem=encoded
        pos,area,count=self.layout(sem,logits,mode,pairs)
        visual=sample(f,pos)
        # V2 semantic tensor indexed the 16x16 cell centers directly.
        parts=sample(sem,pos/(15/16)).transpose(1,2)
        support=(parts@self.base.attachment.T).clamp_min(1e-7)
        prior=sample(logits,pos)+self.base.gain.tanh()[None,:,None]*support.log().transpose(1,2)
        feat=torch.cat((visual.transpose(1,2),parts,pos,area[...,None]),-1)
        logit=prior+self.score(feat).transpose(1,2)
        if area_correct:logit=logit+area.log()[:,None]
        p=logit.softmax(-1)
        u=self.unknown(f.mean((2,3))).sigmoid()
        return dict(xy=p@pos,prob=p,pos=pos,area=area,count=count,unknown=u,parts=parts,prior=prior,
                    joint_mass=(1-u[...,None])*p)
