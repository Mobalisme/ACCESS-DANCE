"""Shared image particles, signed local bonds, body-part moments and joint readout."""
import torch
from torch import nn
import torch.nn.functional as F

MODES=("part_direct","distance","signed","assembly","tracked","temporal")
# other, torso, LU, RU, LF, RF, LH, RH. Each named joint reads its allowed adjacent parts.
ATTACH=((1,2),(1,3),(2,4),(3,5),(4,6),(5,7),(1,),(1,))
ADJ=((2,3,4,5),(2,3),(1,4),(1,5),(2,6),(3,7),(4,),(5,))


class BodyParticles(nn.Module):
    def __init__(self,mode):
        super().__init__()
        if mode not in MODES: raise ValueError(mode)
        self.mode=mode
        self.encoder=nn.Sequential(nn.Conv2d(3,20,5,stride=2,padding=2),nn.GroupNorm(4,20),nn.SiLU(),
            nn.Conv2d(20,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv2d(24,24,3,stride=2,padding=1),nn.GroupNorm(4,24),nn.SiLU())
        self.part=nn.Sequential(nn.Linear(29,40),nn.SiLU(),nn.Linear(40,8))
        self.edge=nn.Sequential(nn.Linear(4,12),nn.SiLU(),nn.Linear(12,1))
        self.direct=nn.Linear(37,8)
        self.endpoint=nn.Sequential(nn.Linear(6+29,40),nn.SiLU(),nn.Linear(40,8))
        self.temporal_gate=nn.Linear(3,1)
        self.depth=nn.Linear(29,13)
        self.register_buffer("z_bins",torch.linspace(1.4,2.8,13))
        y,x=torch.meshgrid(torch.arange(16),torch.arange(16),indexing="ij")
        grid=torch.stack((x,y),-1).reshape(-1,2)
        self.register_buffer("pos",((grid*8+3.5)/63.5-1))
        ids=y*16+x
        self.register_buffer("src",torch.cat((ids[:,:-1].flatten(),ids[:-1].flatten())))
        self.register_buffer("dst",torch.cat((ids[:,1:].flatten(),ids[1:].flatten())))
        offsets=torch.cartesian_prod(torch.arange(-1,2),torch.arange(-1,2))
        near=grid[:,None]+offsets
        self.register_buffer("valid",((near>=0)&(near<16)).all(-1))
        near=near.clamp(0,15)
        self.register_buffer("near",near[...,1]*16+near[...,0])
        attach=torch.zeros(8,8);adj=torch.zeros(8,8)
        for j,parts in enumerate(ATTACH): attach[j,list(parts)]=1
        for j,parts in enumerate(ADJ): adj[j,list(parts)]=1/len(parts)
        self.register_buffer("attach",attach)
        self.register_buffer("adj",adj)

    def encode(self,rgb):
        learned=self.encoder(rgb).flatten(2).transpose(1,2)
        color=F.avg_pool2d(rgb,8).flatten(2).transpose(1,2)
        pos=self.pos.expand(len(rgb),-1,-1)
        tokens=torch.cat((learned,color,pos),-1)
        return tokens,color,self.part(tokens).softmax(-1)

    def correspond(self,token,prev):
        # Current tokens query a 3x3 patch in the preceding frame.
        dist=(token[:,:,None,:24]-prev[:,self.near,:24]).square().mean(-1)
        rgb=(token[:,:,None,24:27]-prev[:,self.near,24:27]).square().mean(-1)
        displacement=self.pos[:,None]-self.pos[self.near]
        cost=3*dist+12*rgb+8*displacement.square().sum(-1)
        prob=(-4*cost).masked_fill(~self.valid,-torch.inf).softmax(-1)
        return prob,(prob[...,None]*displacement).sum(-2)

    def forward(self,rgb,previous=None):
        token,color,init=self.encode(rgb)
        part=init
        velocity=torch.zeros_like(token[...,:2])
        temporal_strength=torch.zeros_like(init[...,:1])
        if self.mode in ("tracked","temporal"):
            prev,_,pp=self.encode(rgb if previous is None else previous)
            prob,velocity=self.correspond(token,prev)
            warped=(prob[...,None]*pp[:,self.near]).sum(-2)
            cues=torch.stack(((warped*init).sum(-1),prob.max(-1).values,velocity.norm(dim=-1)),-1)
            temporal_strength=(self.temporal_gate(cues).sigmoid() if self.mode=="temporal"
                               else torch.full_like(cues[...,:1],.35))
            part=torch.lerp(init,warped,temporal_strength)
        before_bond=part
        a,b=self.src,self.dst
        agreement=F.cosine_similarity(part[:,a],part[:,b],dim=-1)
        cues=torch.stack((agreement,(color[:,a]-color[:,b]).abs().mean(-1),
                          (token[:,a,:24]-token[:,b,:24]).abs().mean(-1),
                          (velocity[:,a]-velocity[:,b]).norm(dim=-1)),-1)
        related=torch.tanh(self.edge(cues).squeeze(-1)+2*(agreement-.65))
        if self.mode=="part_direct": related=torch.zeros_like(related)
        if self.mode=="distance": related=torch.full_like(related,.5)
        source=a[None,:,None].expand(len(rgb),-1,8)
        dest=b[None,:,None].expand_as(source)
        # An undirected edge exchanges at most 1/8 of endpoint membership.
        # Degree <= 4: nonnegative result, conservation per part and per site.
        flow=.125*related.relu()[...,None]*(part[:,b]-part[:,a])
        part=part.scatter_add(1,source,flow).scatter_add(1,dest,-flow)
        base=self.pos.expand(len(rgb),-1,-1)
        shift=.09*related[...,None]*(self.pos[b]-self.pos[a])
        moved=base.scatter_add(1,source[...,:2],shift).scatter_add(1,dest[...,:2],-shift)
        norm=part/part.sum(1,keepdim=True).clamp_min(1e-8)
        centroids=norm.transpose(1,2)@moved
        neighbor=self.adj@centroids
        if self.mode in ("part_direct","distance","signed"):
            score=self.direct(torch.cat((token,part),-1)).transpose(1,2)
        else:
            # Context of anatomical part and attached neighboring parts. Endpoint
            # evidence is restricted by the incident named parts of each joint.
            owner_center=part@centroids
            neighbor_center=part@neighbor
            state=torch.cat((token,moved,moved-owner_center,moved-neighbor_center),-1)
            support=part@self.attach.T
            score=(self.endpoint(state)+2*support.clamp_min(1e-8).log()).transpose(1,2)
        density=score.softmax(-1)
        xy=density@moved
        var=(density.unsqueeze(-1)*(moved[:,None]-xy[:,:,None]).square()).sum(-2)
        return dict(xy=xy,variance_xy=var,mass=density,tokens=token,initial=init,prebond=before_bond,
                    part=part,position=moved,centroids=centroids,relation=related,velocity=velocity,
                    temporal_strength=temporal_strength,depth=self.depth(token).softmax(-1))
