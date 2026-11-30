"""Continuous axial hex splatting and interpolation with a bounded logit residual."""
import torch
from torch import nn
from torch.nn import functional as F

from depth_rank import Ranker, select
from experiment import STEPS, WIDTH, motion, relationship
from hpm_model import J, JOINTS, SpatialGrid
from model_v2 import EDGE_NAMES, STREAM_WIDTH, CandidateBank, HPMV2, SpatialStream


def xy_weights(xy, centers, pitch):
    # All cells have a Gaussian weight. Avoid moving top-k neighborhoods.
    d2 = (xy[..., None, :] - centers).square().sum(-1)
    return (-d2 / (2*(.55*pitch)**2)).softmax(-1)


def z_weights(z, centers):
    dz = (centers[1]-centers[0]).abs()
    at = z.clamp(centers[0], centers[-1])
    return (1 - (at[...,None]-centers).abs()/dz).clamp_min(0)


class ContinuousHex(nn.Module):
    """Reuse V2's seven learned taps and depth mixing on one or two exact axial grids."""
    def __init__(self, base, mode, pitches):
        super().__init__()
        self.base, self.mode, self.pitches = base, mode, tuple(pitches)
        self.grids = nn.ModuleList([
            SpatialGrid("hex", radius=round(2.10/pitch), pitch=pitch) for pitch in pitches
        ]) if mode != "hard" else nn.ModuleList()

    def volume(self, xyz, vel, conf, grid, pitch):
        b,t,j,_ = xyz.shape
        z = self.base.z_centers
        nearest_cell = grid.cell(xyz[..., :2])
        nearest_depth = (xyz[...,2,None]-z).abs().argmin(-1)
        real = conf > 0
        xw = xy_weights(xyz[..., :2],grid.centers,pitch)
        zw = (z_weights(xyz[...,2],z) if self.mode=="continuous"
              else F.one_hot(nearest_depth,len(z)).to(xyz.dtype))
        scatter = zw[...,None] * xw[...,None,:]
        density = torch.einsum("btjdc,btj->btdc",scatter,real.float())
        marks = torch.cat([xyz,vel,conf[...,None],real[...,None]],-1) * real[...,None]
        volume = torch.einsum("btjdc,btjf->btdcf",scatter,marks)
        volume = volume / (density[...,None]+.05)
        support = density/(density+.05)
        feat = self.base.conv
        neighbors = grid.neighbors
        # V2's cross-correlation with identical slots, weights and axial adjacency.
        gathered = volume[...,neighbors,:] * grid.neighbor_mask[...,None]
        encoded = F.gelu(torch.einsum("...cki,kio->...co",gathered,feat.weight)+feat.bias)
        c,d = len(grid.centers),len(z)
        tracks = encoded.permute(0,1,3,4,2).reshape(b*t*c,WIDTH,d)
        encoded = F.gelu(self.base.mix(tracks)).reshape(b,t,c,WIDTH,d).permute(0,1,4,2,3)
        encoded = encoded * support[...,None]
        if self.mode=="continuous":
            context = torch.einsum("btjdc,btdcf->btjf",scatter,encoded)
            center_xy = xw @ grid.centers
            center_z = (zw @ z)[...,None]
        else:
            indices = nearest_depth*c + nearest_cell
            context = encoded.flatten(2,3).gather(2,indices[...,None].expand(b,t,j,WIDTH))
            center_xy = grid.centers[nearest_cell]
            center_z = z[nearest_depth][...,None]
        used_center = torch.cat([center_xy,center_z],-1)
        residual = xyz-used_center
        trace = dict(encoded=encoded, centers=grid.centers, density=density,
                     cell=nearest_cell, depth=nearest_depth, xy_weights=xw, z_weights=zw,
                     residual=residual, used_center=used_center, query_context=context, pitch=pitch)
        return (context*real[...,None], residual*real[...,None], trace)

    def forward(self, xyz, vel, conf):
        if self.mode=="hard":
            ctx,_,cell,enc,occ = self.base(xyz,vel,conf)
            grid,z = self.base.grid,self.base.z_centers
            depth = (xyz[...,2,None]-z).abs().argmin(-1)
            used_center = torch.cat([grid.centers[cell], z[depth][...,None]],-1)
            residual = xyz-used_center
            trace = dict(encoded=enc, centers=grid.centers, density=occ.float(), cell=cell,
                         depth=depth, xy_weights=F.one_hot(cell,len(grid.centers)).float(),
                         z_weights=F.one_hot(depth,len(z)).float(), residual=residual,used_center=used_center,
                         query_context=ctx, pitch=1.05)
            return ctx,residual,[trace]
        data = [self.volume(xyz,vel,conf,g,p) for g,p in zip(self.grids,self.pitches)]
        context,residual = (torch.stack([item[i] for item in data]).mean(0) for i in (0,1))
        return context,residual,[item[2] for item in data]


def crossing(pose, conf):
    # Four arm-segment pairs. Intersection is geometric evidence, not the label.
    a0,a1 = pose[:,:, [0,0,2,2]],pose[:,:, [2,2,4,4]]
    b0,b1 = pose[:,:, [1,3,1,3]],pose[:,:, [3,5,3,5]]
    u,v,d = a1-a0,b1-b0,b0-a0
    def cross(x,y):
        return x[...,0]*y[...,1]-x[...,1]*y[...,0]
    det = cross(u,v)
    divisor = torch.where(det.abs()>1e-6,det,1.)
    a,b = cross(d,v)/divisor,cross(d,u)/divisor
    vis = ((conf[:,:, [0,0,2,2]]>0) & (conf[:,:, [2,2,4,4]]>0)
           & (conf[:,:, [1,3,1,3]]>0) & (conf[:,:, [3,5,3,5]]>0))
    hit = vis & (det.abs()>1e-6) & (a>=0) & (a<=1) & (b>=0) & (b<=1)
    depth = a0[...,2]+a*u[...,2]-b0[...,2]-b*v[...,2]
    return torch.cat([hit.float(),(depth*hit).sum(-1,keepdim=True)/hit.sum(-1,keepdim=True).clamp_min(1)],-1)


class StreamV3(SpatialStream):
    def __init__(self, mode="hard", pitches=(1.05,), offset=True, ranked=False, cue=False, assets=None):
        super().__init__("directional" if not ranked else None, EDGE_NAMES)
        self.hex = ContinuousHex(self.grid,mode,pitches)
        # Avoid dual registration of the same module parameters.
        del self.grid
        self.use_offset,self.ranked = offset,ranked
        if ranked:
            self.bank = CandidateBank("multiple")
            self.bank.load_state_dict(assets["bank"])
            self.ranker = Ranker()
            self.ranker.load_state_dict(assets["ranker"])
            self.bank.requires_grad_(False)
            self.ranker.requires_grad_(False)
        self.cue = nn.Linear(23,STREAM_WIDTH,bias=False) if cue else None

    def forward(self, xyz, velocity, conf, inspect=False):
        context,residual,scales = self.hex(xyz,velocity,conf)
        original = torch.cat([xyz,velocity,conf[...,None]],-1)
        mask = (conf>0)[...,None]
        bank = self.bank(xyz,conf,context,scales[0]["cell"])
        order = bank["logits"].argsort(dim=-1,descending=True)
        refined = bank["refined"]
        if self.ranked is True:
            score,_,_ = self.ranker(xyz,conf,bank["xyz"],temporal=True)
            refined,order,w = select(bank["xyz"],score,bank["valid"],"topk")
            bank.update(ranked_score=score, selected_weights=w)
        identity = self.identity.expand(*xyz.shape[:2],-1,-1)
        if not self.use_offset:
            residual = torch.zeros_like(residual)
        node = F.gelu(self.project(torch.cat([context,original,residual,refined-xyz,identity],-1)))
        if self.cue is not None:
            cue = torch.cat([relationship(xyz,conf),crossing(xyz,conf)],-1)
            node = node + .2*self.cue(cue).unsqueeze(-2)
        node = node*mask
        message, edges, edge_mix = self.edge(node,refined,conf)
        result = self.aggregate(message.flatten(-2))
        return result,refined,(dict(scales=scales, bank=bank, order=order, refined=refined,
                                    edge_weight=edges, edge_mix=edge_mix, node_before=node,
                                    node_after=message) if inspect else {})


class OrderedV3(HPMV2):
    def __init__(self, options, assets):
        super().__init__(ordered=True)
        previous = self.b
        self.b = StreamV3(**options,assets=assets)
        self.b.hex.base.load_state_dict(previous.grid.state_dict())
        self.b.edge.load_state_dict(previous.edge.state_dict())
        self.b.project.load_state_dict(previous.project.state_dict())
        self.b.aggregate.load_state_dict(previous.aggregate.state_dict())
        if not self.b.ranked:
            self.b.bank.load_state_dict(previous.bank.state_dict())


class ResidualV3(nn.Module):
    alpha = .25

    def __init__(self, main, options, assets, joint=False):
        super().__init__()
        self.main = main
        self.main.requires_grad_(joint)
        self.branch = StreamV3(**options,assets=assets)
        self.readout = nn.Linear(STEPS*STREAM_WIDTH,12)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self, x, p30, inspect=False):
        logits = self.main(x,p30)[0]
        pos,conf = x[:,:,JOINTS,:3],x[:,:,JOINTS,3]
        branch, _, detail = self.branch(pos,motion(pos,conf),conf,inspect)
        branch = branch*(conf>0).any(-1)[...,None]
        change = self.readout(branch.flatten(1)).tanh()*2
        if inspect:
            detail.update(main_logits=logits,residual_logits=change,final_logits=logits+self.alpha*change,
                          input_xyz=pos,confidence=conf,branch=branch)
        return logits+self.alpha*change,detail
