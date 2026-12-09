"""HPM Evidence: does the image along a proposed connection support or contradict it?  (E-V9)

For a proposed connection p -> q (e.g. elbow candidate -> wrist candidate) we sample a feature map at
n points ON the segment ("inside") and at the same points shifted sideways by +-w ("flanks"):
    E  (support)       = mean_m cos(u_m, u_{m+1})                 inside points look like each other
    R  (contradiction) = mean_m [cos(u_m, o+_m) + cos(u_m, o-_m)]/2 inside looks like its surroundings,
                                                                   i.e. no limb-shaped structure separates
                                                                   the path from what is beside it
    D  = E - R  is the user's  sim(f_i, f_j) - sim(f_i, f_k)  with j = the next point on the same
                 structure and k = a point beside it.
Works on any feature map: raw RGB, or a network's features.  No extra network is trained for it;
only the weights that turn (E, R) into a pair score are learned by the selector.
Relation to prior work: OpenPose's Part Affinity Fields (Cao et al.) also integrate evidence along the
segment between two candidates, but from a SUPERVISED vector field trained to point along limbs.
Here the evidence is the self-similarity of existing features along the path versus beside it, so it
needs no limb-direction labels; whether that is enough is exactly what E-V9 measures.
"""
import torch
from torch.nn import functional as F


def sample(feat, px, to_grid):
    """feat (B,C,H,W); px (B,N,2) crop pixels -> (B,N,C) via bilinear sampling."""
    g = to_grid(px)[:, :, None, :]                                # (B,N,1,2)
    return F.grid_sample(feat, g, align_corners=to_grid.align, padding_mode="border")[..., 0].transpose(1, 2)


class Grid:
    """Map crop pixels to grid_sample coordinates for a map that covers the 128 px crop."""
    def __init__(self, kind):
        self.kind = kind
        self.align = kind == "features"

    def __call__(self, px):
        if self.kind == "rgb":                                     # 128x128 image, pixel i spans [i, i+1)
            return px / 64.0 - 1.0
        return (px - 1.5) / 4.0 / 31.0 * 2 - 1                     # 32x32 feature sites at 4i + 1.5


def path_evidence(feat, p, q, to_grid, n=8, width=0.15, min_w=3.0):
    """feat (B,C,H,W); p, q (B,P,2) crop px for P pairs per image -> E, R (B,P)."""
    B, P, _ = p.shape
    t = (torch.arange(n, device=p.device, dtype=p.dtype) + 0.5) / n
    d = q - p
    length = d.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    normal = torch.stack((-d[..., 1], d[..., 0]), -1) / length
    w = (width * length).clamp_min(min_w)
    inside = p[:, :, None] + t[None, None, :, None] * d[:, :, None]          # (B,P,n,2)
    left = inside + (w * normal)[:, :, None]
    right = inside - (w * normal)[:, :, None]
    pts = torch.cat([inside, left, right], 2).reshape(B, -1, 2)
    f = F.normalize(sample(feat, pts, to_grid), dim=-1).reshape(B, P, 3, n, -1)
    u, l, r = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    E = (u[:, :, :-1] * u[:, :, 1:]).sum(-1).mean(-1)
    R = 0.5 * ((u * l).sum(-1) + (u * r).sum(-1)).mean(-1)
    return E, R
