"""Image-only pose estimators. Input RGB [0,1]. Output eight Cartesian heatmap logits."""
import math
import torch
from torch import nn
import torch.nn.functional as F

from schema import SIZE, HEAT, JOINTS


class HexSampling(nn.Module):
    """Odd-row offset triangular lattice of centers of edge-sharing regular hexagons."""
    def __init__(self):
        super().__init__()
        pitch = (SIZE-1)/HEAT
        row_pitch = pitch*math.sqrt(3)/2
        rows = math.ceil((SIZE-1)/row_pitch)+1
        cols = HEAT+2
        row,col = torch.meshgrid(torch.arange(rows),torch.arange(cols),indexing='ij')
        x = pitch*(col-1+.5*(row%2))
        y = row_pitch*row
        self.register_buffer('rgb_grid',torch.stack([x,y],-1)*2/(SIZE-1)-1)
        y,x = torch.meshgrid(torch.linspace(0,SIZE-1,HEAT),torch.linspace(0,SIZE-1,HEAT),indexing='ij')
        fractional = y/row_pitch
        row0 = fractional.floor()
        self.register_buffer('blend',fractional-row0)
        for name,rr in [('lower',row0),('upper',row0+1)]:
            cc = x/pitch+1-.5*(rr%2)
            self.register_buffer(name,torch.stack([cc*2/(cols-1)-1,rr*2/(rows-1)-1],-1))

    @staticmethod
    def sample(image,grid):
        return F.grid_sample(image,grid.expand(len(image),-1,-1,-1),align_corners=True,padding_mode='border')

    def cartesian(self,values):
        return torch.lerp(self.sample(values,self.lower),self.sample(values,self.upper),self.blend)


class HexConv(nn.Module):
    """One weight per input/output channel and direction. Parity changes indices only."""
    def __init__(self,cin,cout):
        super().__init__()
        self.weight=nn.Parameter(torch.empty(cout,cin,7))
        nn.init.kaiming_uniform_(self.weight,a=math.sqrt(5))
        # C, W, E, NW, NE, SW, SE. The eighth index is fixed zero.
        self.register_buffer('even',torch.tensor([3,4,7,1,0,2,5,6,7]))
        self.register_buffer('odd',torch.tensor([7,3,4,1,0,2,7,5,6]))

    def forward(self,x):
        padded=F.pad(self.weight,(0,1))
        def parity_kernel(ids):
            return padded.index_select(2,ids).reshape(*self.weight.shape[:2],3,3)
        a=F.conv2d(x,parity_kernel(self.even),padding=1)
        b=F.conv2d(x,parity_kernel(self.odd),padding=1)
        return torch.where((torch.arange(x.shape[2],device=x.device)%2==0)[None,None,:,None],a,b)


class SmallPose(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.sampler=HexSampling() if kind!='square' else None
        width=27 if kind=='hex' else 24
        def block(cin):
            layer=HexConv(cin,width) if kind=='hex' else nn.Conv2d(cin,width,3,padding=1,bias=False)
            return nn.Sequential(layer,nn.GroupNorm(3,width),nn.SiLU())
        self.stem=block(3)
        self.layers=nn.ModuleList([block(width) for _ in range(4)])
        # A coarse full-crop context path helps distinguish anatomical sides.
        self.context=nn.Sequential(nn.AdaptiveAvgPool2d(4),nn.Flatten(),
                                   nn.Linear(width*16,96),nn.SiLU(),nn.Linear(96,12*8*8))
        self.head=nn.Conv2d(width+12,len(JOINTS),1)

    def forward(self,rgb):
        if self.sampler is None:
            x=F.interpolate(rgb,size=(HEAT,HEAT),mode='bilinear',align_corners=True)
        else:
            x=self.sampler.sample(rgb,self.sampler.rgb_grid)
            if self.kind=='roundtrip':
                x=self.sampler.cartesian(x)
        x=self.stem(x)
        for layer in self.layers:
            x=x+layer(x)
        if self.kind=='hex':
            x=self.sampler.cartesian(x)
        context=self.context(x).reshape(len(x),12,8,8)
        context=F.interpolate(context,size=(HEAT,HEAT),mode='bilinear',align_corners=True)
        return self.head(torch.cat([x,context],1))


class TransferPose(nn.Module):
    """COCO detector ResNet50 through layer2, with a new 2D keypoint head."""
    def __init__(self,weights=None):
        super().__init__()
        from torchvision.models import resnet50
        from torchvision.ops import FrozenBatchNorm2d
        base=resnet50(weights=None,norm_layer=FrozenBatchNorm2d)
        if weights is not None:
            ckpt=torch.load(weights,map_location='cpu',weights_only=True)
            body={k.removeprefix('backbone.body.'):v for k,v in ckpt.items() if k.startswith('backbone.body.')}
            missing,unexpected=base.load_state_dict(body,strict=False)
            if set(missing)!={'fc.weight','fc.bias'} or unexpected:
                raise ValueError('Unexpected backbone state')
        self.body=nn.Sequential(base.conv1,base.bn1,base.relu,base.maxpool,base.layer1,base.layer2)
        self.head=nn.Sequential(nn.Conv2d(512,64,1),nn.SiLU(),nn.Conv2d(64,len(JOINTS),1))
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def forward(self,x):
        x=self.body((x-self.mean)/self.std)
        return F.interpolate(self.head(x),size=(HEAT,HEAT),mode='bilinear',align_corners=True)


def make_model(kind,weights=None):
    if kind=='transfer':
        return TransferPose(weights)
    if kind not in ('square','hex','roundtrip'):
        raise ValueError(kind)
    return SmallPose(kind)


def decode(logits):
    top=logits.flatten(2).argmax(-1)
    return torch.stack([top%HEAT,top//HEAT],-1).float()*(SIZE-1)/(HEAT-1)
