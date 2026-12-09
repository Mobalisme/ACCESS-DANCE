"""HPM-Rel: learned, gated geometric relations between body joints (Track B, ours; E-B2..B4).

Input  x: (B, T, J, 3) joints in a body-centred frame (any skeleton; ACCESS DANCE uses 13 upper-body
          MediaPipe joints in the shoulder frame).  An all-zero "body origin" anchor is appended.
Every joint pair (i, j) gives r_ij = [p_j - p_i, |p_j - p_i|, d|p_j - p_i|/dt]; a shared MLP phi maps
it to k features, a per-pair gate (static strength a_ij, optional input-conditioned term) scales it,
then a temporal convolution and mean/max pooling give class scores.
Best setting found (E-B4): dynamic=False, rate="smooth"; train with mirrored copies (E-B3).
Prior work: Relation Networks (Santoro et al. 2017) apply a shared MLP to all object pairs; the HPM
parts are the geometric pair primitives with approach rate, the body-origin anchor and the pair gate.
E-B5 found the learned gates nearly uniform: the gain comes from the pair relations, not (yet) from
the gates.
"""
import torch
from torch import nn
from torch.nn import functional as F


class HPMRel(nn.Module):
    """HPM-Rel: learned, gated geometric pair relations (see module docstring)."""
    def __init__(self, n, J=13, k=8, hid=64, dynamic=True, rate="raw"):
        super().__init__()
        J1 = J + 1                                         # + body-origin anchor
        iu = torch.triu_indices(J1, J1, 1)
        self.register_buffer("i", iu[0]); self.register_buffer("j", iu[1])
        P = iu.shape[1]
        self.phi = nn.Sequential(nn.Linear(5, 16), nn.GELU(), nn.Linear(16, k))
        self.a = nn.Parameter(torch.zeros(P))              # static connection strength per pair
        self.dyn = nn.Linear(k, P) if dynamic else None    # input-conditioned (action-dependent) part
        self.tconv = nn.Conv1d(P * k, hid, 5, padding=2)
        self.head = nn.Linear(2 * hid, n)
        self.P, self.k, self.last_gate, self.rate = P, k, None, rate

    def forward(self, x):
        B, Tt, J, _ = x.shape
        x = torch.cat([x, torch.zeros(B, Tt, 1, 3, device=x.device)], 2)
        d = x[:, :, self.j] - x[:, :, self.i]                       # (B,T,P,3)
        dist = d.norm(dim=-1, keepdim=True)
        if self.rate == "smooth":                                    # E-B4: rate from a 5-step moving average
            sm = F.avg_pool1d(dist.squeeze(-1).permute(0, 2, 1).reshape(-1, 1, Tt), 5, 1, 2, count_include_pad=False)
            sm = sm.reshape(B, -1, Tt).permute(0, 2, 1).unsqueeze(-1)
            rate = (torch.roll(sm, -2, 1) - torch.roll(sm, 2, 1)) * Tt / 4
            rate[:, :2] = rate[:, 2:3]; rate[:, -2:] = rate[:, -3:-2]
        else:
            rate = torch.diff(dist, dim=1, prepend=dist[:, :1]) * Tt     # approach (<0) / separation (>0)
        if self.rate == "none":
            rate = torch.zeros_like(rate)
        r = self.phi(torch.cat([d, dist, rate], -1))                 # (B,T,P,k)
        logit = self.a.expand(B, -1)
        if self.dyn is not None:
            logit = logit + self.dyn(r.mean((1, 2)))
        g = torch.sigmoid(logit)
        self.last_gate = g
        z = (r * g[:, None, :, None]).reshape(B, Tt, -1).transpose(1, 2)
        h = F.relu(self.tconv(z))
        return self.head(torch.cat([h.mean(-1), h.amax(-1)], 1))


