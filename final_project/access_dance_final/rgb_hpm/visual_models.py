"""Shared RGB head with square or true axial hexagonal spatial aggregation."""
import torch
from torch import nn
from torch.nn import functional as F


VISUAL = {
    "rgb_square9": ("square",9,"rgb",True),
    "rgb_square7": ("square",7,"rgb",True),
    "rgb_hex7": ("hex",7,"rgb",True),
    "rgb_square1": ("square",1,"rgb",True),
    "rgb_hex1": ("hex",1,"rgb",True),
    "rgb_hex7_mean": ("hex",7,"rgb",False),
    "rgbd_square7": ("square",7,"rgbd",True),
    "rgbd_hex7": ("hex",7,"rgbd",True),
    "sliced_square7": ("square",7,"sliced",True),
    "sliced_hex7": ("hex",7,"sliced",True),
}


def grid_for(kind, slots):
    from hpm_model import SpatialGrid
    grid=SpatialGrid(kind,radius=6,pitch=.156)
    if kind=="square":
        keep= [4,5,7,8,3,1,0] if slots==7 else [4] if slots==1 else list(range(9))
    else:
        keep=list(range(slots))
    grid.neighbors=grid.neighbors[:,keep]
    grid.neighbor_mask=grid.neighbor_mask[:,keep]
    return grid


@torch.no_grad()
def sampled_video(features, depth, key):
    """Same bilinear image-coordinate sampling for both equal-area pitch tilings."""
    grid=grid_for(key,7)
    dims=features.shape[:3]
    coords=grid.centers[None,None].expand(dims[0]*dims[1]*dims[2],-1,-1,-1)

    def sample(x):
        out=F.grid_sample(x,coords,padding_mode="zeros",align_corners=False,mode="bilinear")
        return out[:,:,0].transpose(1,2).reshape(*dims,len(grid.centers),x.shape[1])

    z=torch.stack((depth,depth.flip(-1))).reshape(-1,1,*depth.shape[-2:])
    n=features.reshape(-1,*features.shape[-3:]).float()
    return torch.cat((sample(n),sample(z)),dim=-1).contiguous()


class VisualEncoder(nn.Module):
    def __init__(self, kind, slots, mode):
        super().__init__()
        from hpm_model import CellConvolution
        grid=grid_for(kind,slots)
        self.mode=mode
        self.compress=nn.Linear(128,12)
        self.conv=CellConvolution(grid,16,12)
        x,y=grid.centers.T
        valid=torch.linalg.vector_norm(grid.centers,dim=-1)<=.88
        weights=torch.stack([(x>=0)==right for right in (False,True)])
        buckets=torch.stack([v & ((y>=0)==bottom) & valid for v in weights for bottom in (False,True)])
        self.register_buffer("valid_cells",valid)
        self.register_buffer("pool_weights",buckets.float()/buckets.sum(-1,keepdim=True))
        self.output_width=48

    def forward(self,pixels,inspect=False):
        rgb,depth=pixels[...,:128],pixels[...,128:]
        depth_value=torch.zeros_like(depth) if self.mode=="rgb" else depth
        centers=depth.new_tensor([0.,.5,1.])
        occupancy=(1-2*(depth-centers).abs()).clamp_min(0) if self.mode=="sliced" else torch.zeros_like(depth.expand(*depth.shape[:-1],3))
        inp=torch.cat((self.compress(rgb),depth_value,occupancy),-1)
        values=self.conv(inp,self.valid_cells.expand(*inp.shape[:-2],-1))
        pooled=torch.einsum("...co,kc->...ko",values,self.pool_weights).flatten(-2)
        return pooled, {"cells":values,"valid":self.valid_cells,
                        "centers":self.conv.grid.centers,"relative_score":depth[...,0],
                        "slice_membership":occupancy} if inspect else {}


class ActionNet(nn.Module):
    def __init__(self, skeleton_width=0, geometry_width=0, visual=None, ordered=True):
        super().__init__()
        self.skeleton=nn.Linear(skeleton_width,48) if skeleton_width else None
        self.geometry=nn.Linear(geometry_width,48) if geometry_width else None
        self.visual=VisualEncoder(*visual[:3]) if visual else None
        width=48*sum(a is not None for a in (self.skeleton,self.geometry,self.visual))
        if not width:
            raise ValueError("At least one stream is required.")
        self.temporal=nn.GRU(width,32,batch_first=True) if ordered else nn.Linear(width,32)
        self.ordered=ordered
        self.head=nn.Linear(32,12)

    def forward(self,s,g,v,inspect=False):
        inp, trace=[], {}
        if self.skeleton is not None:
            inp.append(F.gelu(self.skeleton(s)))
        if self.geometry is not None:
            inp.append(F.gelu(self.geometry(g)))
        if self.visual is not None:
            enc,trace=self.visual(v,inspect)
            inp.append(enc)
        frames=torch.cat(inp,-1)
        embed=self.temporal(frames)[1][-1] if self.ordered else F.gelu(self.temporal(frames.mean(dim=1)))
        return self.head(embed),trace


def validate_grid():
    import math
    sq, hx = grid_for("square",7), grid_for("hex",7)
    i=int(torch.where((hx.qr==0).all(-1))[0][0])
    expected=(.156*math.sqrt(2/math.sqrt(3)))
    torch.testing.assert_close(torch.linalg.vector_norm(hx.centers[hx.neighbors[i,1:]]-hx.centers[i],dim=-1),
                               torch.full((6,),expected),atol=1e-7,rtol=1e-6)
    assert len(torch.unique(hx.neighbors[i]))==7
    g=VisualEncoder("hex",7,"rgb")
    y,_=g(torch.randn(2,2,len(hx.centers),129))
    y.sum().backward()
    assert (g.conv.weight.grad.abs().sum((1,2))>0).all()
    return dict(physical_cell_area=.156**2, hex_center_spacing=expected, max_equal_neighbor_error=1e-7,
                square_centers=int((sq.centers.norm(dim=-1)<=.88).sum()),hex_centers=int(g.valid_cells.sum()),
                all_seven_taps_receive_gradient=True)
