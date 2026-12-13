"""HPM local operators on a (B, C, H, W) feature map.

ORIGIN of each operator (keep this honest when reporting):
  TapConv(SQ9)            ordinary 3x3 convolution written as explicit taps          existing
  TapConv(SQ7)            3x3 conv with two opposite corners masked                   existing (HexaConv axial storage)
  TapConv(HEX7, hex=True) 7-tap conv on an offset-row hexagonal lattice               existing idea (HexaConv, Hoogeboom 2018)
  DiffOp                  centre term + neighbour differences with a per-channel gate
                          sigma(a*|f_k - f_i| + b)                                    ours (gated difference)
  SampledOp(mode="free")  taps at learned per-site offsets, bilinear sampling          existing (Deformable Conv v1, Dai 2017)
  SampledOp(mode="fixed") same sampling code, offsets fixed at 0                       control (= conv on the base taps)
  SampledOp(mode="affine")base taps moved by a per-site 2x2 matrix A(p) = I + dA(p)    ours: "Dynamic Hexagonal" keeps the
                          (taps stay a rotated / stretched / sheared copy of the base   tap STRUCTURE and only lets it rotate,
                          pattern, 4 numbers per site instead of 2K free offsets)      stretch or shear; close relatives
                                                                                       (affine/rotation-constrained deformable
                                                                                       kernels) may exist - check literature
  SampledOp(diff=True)    sampled neighbours enter through gated differences           ours (adaptive difference, "FD")
  SampledOp(mode="rot"|"scale"|"rotscale")  structured deformation ablations (DH-02/03)  ours (ablations)
  SampledOp(gate="none"|"magdir")           difference ablations (FD-01/02)              ours (ablations)
  SampledOp(mode="free", max_off=r)         deformable taps limited to +-r cells per axis    control (E-V17: learned vs fixed
                                                                                       sampling at the same search window)
  Bases: SQ9_F, SQ7_F, HEX_UNIT7, CIRCLE9 (8 on a unit circle + centre), TRI4 (3 + centre)
"""
import math
import torch
from torch import nn
from torch.nn import functional as F

SQ9 = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
SQ7 = [t for t in SQ9 if t not in ((-1, 1), (1, -1))]
# offset-row hex lattice, (even-row offset, odd-row offset)
HEX7 = [((-1, -1), (-1, 0)), ((-1, 0), (-1, 1)), ((0, -1), (0, -1)), ((0, 0), (0, 0)), ((0, 1), (0, 1)),
        ((1, -1), (1, 0)), ((1, 0), (1, 1))]
SQ9_F = [(float(dx), float(dy)) for dy, dx in SQ9]            # (x, y) float taps for SampledOp
SQ7_F = [(float(dx), float(dy)) for dy, dx in SQ7]
HEX_UNIT7 = [(0.0, 0.0)] + [(math.cos(k * math.pi / 3), math.sin(k * math.pi / 3)) for k in range(6)]


def neighbours(f, taps, hex_lattice):
    """(B, K, C, H, W) stack of neighbour maps for integer taps; zero outside."""
    B, C, h, w = f.shape
    p = F.pad(f, (1, 1, 1, 1))
    odd = (torch.arange(h, device=f.device) % 2 == 1)[None, None, :, None]
    out = []
    for t in taps:
        if hex_lattice:
            (ey, ex), (oy, ox) = t
            out.append(torch.where(odd, p[:, :, 1 + oy:1 + oy + h, 1 + ox:1 + ox + w],
                                   p[:, :, 1 + ey:1 + ey + h, 1 + ex:1 + ex + w]))
        else:
            dy, dx = t
            out.append(p[:, :, 1 + dy:1 + dy + h, 1 + dx:1 + dx + w])
    return torch.stack(out, 1)


class TapConv(nn.Module):
    def __init__(self, c, taps, hex_lattice=False):
        super().__init__()
        self.taps, self.hex = taps, hex_lattice
        self.w = nn.Parameter(torch.randn(len(taps), c, c) / math.sqrt(c * len(taps)))
        self.b = nn.Parameter(torch.zeros(c))

    def forward(self, f):
        return torch.einsum("bkchw,koc->bohw", neighbours(f, self.taps, self.hex), self.w) + self.b[None, :, None, None]


class _GatedDiff(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.centre = nn.Conv2d(c, c, 1)
        self.a = nn.Parameter(torch.ones(c))
        self.g = nn.Parameter(torch.zeros(c))

    def combine(self, f, n, w):
        d = n - f[:, None]
        gate = torch.sigmoid(self.a[None, None, :, None, None] * d.abs() + self.g[None, None, :, None, None])
        self.last_energy = d.abs().mean((1, 2)).detach()
        return self.centre(f) + torch.einsum("bkchw,koc->bohw", d * gate, w)


class DiffOp(_GatedDiff):
    def __init__(self, c, taps, hex_lattice=False):
        super().__init__(c)
        self.taps, self.hex = taps, hex_lattice
        self.w = nn.Parameter(torch.randn(len(taps), c, c) / math.sqrt(c * len(taps)))
        self.last_energy = None

    def forward(self, f):
        return self.combine(f, neighbours(f, self.taps, self.hex), self.w)


CIRCLE9 = [(0.0, 0.0)] + [(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4)) for k in range(8)]
TRI4 = [(0.0, 0.0)] + [(math.cos(math.pi / 2 + k * 2 * math.pi / 3), math.sin(math.pi / 2 + k * 2 * math.pi / 3)) for k in range(3)]

# per-site deformation of the base tap pattern; number of channels the offset predictor outputs
_MODE_CH = {"fixed": 0, "rot": 1, "scale": 1, "rotscale": 2, "affine": 4}


class SampledOp(nn.Module):
    """Bilinear sampling at base taps (x, y in feature cells) moved per site, then a linear or
    difference-based combination.

    mode   "free"     2K learned offsets per site                         (Deformable Conv v1 - existing)
           "fixed"    no movement (= ordinary conv on the base taps)       (control)
           "affine"   taps -> (I + dA(p)) @ tap, 4 numbers per site         (ours: Dynamic Hexagonal, DH)
           "rot"      taps rotated by theta(p) only                         (DH-02 ablation)
           "scale"    taps scaled by exp(s(p)) only                         (DH-03 ablation)
           "rotscale" rotation + isotropic scale (similarity)               (DH ablation)
    diff   False      y = sum_k W_k f(p + t_k) + b
           True       y = W_c f(p) + sum_k W_k g(d_k),  d_k = f(p + t_k) - f(p)          (ours: FD / DHD)
    gate   "sigmoid"  g(d) = d * sigmoid(a|d| + b)          per-channel, input-dependent (default, E-V2..V9)
           "none"     g(d) = d                               FD-01: linear, equivalent to a conv on samples
           "magdir"   W_k+ relu(d) + W_k- relu(-d)           FD-02: increases and decreases weighted apart
    Sampling: all K taps are sampled with ONE grid_sample call on a (B, K*H, W) grid, so the feature map
    is never copied K times (E-V10; the E-V2..V9 code used repeat_interleave, kept as _sample_legacy).
    """
    def __init__(self, c, taps=SQ9_F, mode="free", diff=False, gate="sigmoid", max_off=None, feat_branch=False):
        super().__init__()
        self.mode, self.diff, self.gate = mode, diff, gate
        self.max_off = max_off        # "free" only: learned offsets squashed to (-max_off, max_off) per axis (E-V17)
        self.register_buffer("base", torch.tensor(taps, dtype=torch.float32))          # (K, 2)
        K = len(taps)
        ch = 2 * K if mode == "free" else _MODE_CH[mode]
        if ch:
            self.off = nn.Conv2d(c, ch, 3, padding=1)
            nn.init.zeros_(self.off.weight); nn.init.zeros_(self.off.bias)
        self.w = nn.Parameter(torch.randn(K, c, c) / math.sqrt(K * c))
        self.b = nn.Parameter(torch.zeros(c))
        if diff:
            self.gd = _GatedDiff(c)
            if gate == "magdir":
                self.w_neg = nn.Parameter(torch.randn(K, c, c) / math.sqrt(K * c))
        # E-V18s parameter control for FIXED sampling: a learnable feature branch that costs (almost) the same
        # number of parameters as the 3x3 offset predictor of "free" mode, but adds features instead of moving
        # taps: 3x3 conv c->h, 1x1 conv h->c (zero-initialised, so training starts from the plain fixed op).
        self.fb = None
        if feat_branch:
            target = c * 2 * K * 9 + 2 * K                                    # params of the free-mode offset conv
            h = min(range(1, 4 * K), key=lambda h: abs(c * h * 9 + h + h * c + c - target))
            self.fb = nn.Sequential(nn.Conv2d(c, h, 3, padding=1), nn.SiLU(), nn.Conv2d(h, c, 1))
            nn.init.zeros_(self.fb[2].weight); nn.init.zeros_(self.fb[2].bias)
        self.last_pos = None          # (B, K, 2, H, W) sampled positions in feature cells (for diagnostics)
        self.legacy = False           # True -> old repeat_interleave sampling (equivalence tests only)

    def positions(self, f):
        B, _, h, w = f.shape
        y, x = torch.meshgrid(torch.arange(h, device=f.device, dtype=f.dtype),
                              torch.arange(w, device=f.device, dtype=f.dtype), indexing="ij")
        site = torch.stack((x, y))[None, None]                                         # (1,1,2,H,W)
        base = self.base[None, :, :, None, None]                                       # (1,K,2,1,1)
        if self.mode == "fixed":
            return site + base.expand(B, -1, -1, h, w)
        if self.mode == "free":
            o = self.off(f).reshape(B, -1, 2, h, w)
            if self.max_off:
                o = self.max_off * torch.tanh(o / self.max_off)
            return site + base + o
        o = self.off(f)
        if self.mode == "affine":
            A = torch.eye(2, device=f.device, dtype=f.dtype)[None, :, :, None, None] + o.reshape(B, 2, 2, h, w)
        else:
            th = o[:, 0] if self.mode in ("rot", "rotscale") else torch.zeros_like(o[:, 0])
            sc = torch.exp(o[:, -1]) if self.mode in ("scale", "rotscale") else torch.ones_like(o[:, 0])
            c_, s_ = torch.cos(th) * sc, torch.sin(th) * sc
            A = torch.stack([torch.stack([c_, -s_], 1), torch.stack([s_, c_], 1)], 1)    # (B,2,2,H,W)
        return site + torch.einsum("bijhw,kj->bkihw", A, self.base)

    def _sample(self, f, grid):
        """grid (B,K,H,W,2) -> (B,K,C,H,W) with one grid_sample, no feature copy."""
        B, K, h, w, _ = grid.shape
        n = F.grid_sample(f, grid.reshape(B, K * h, w, 2), align_corners=True, padding_mode="zeros")
        return n.reshape(B, f.shape[1], K, h, w).transpose(1, 2)

    def _sample_legacy(self, f, grid):
        B, K, h, w, _ = grid.shape
        n = F.grid_sample(f.repeat_interleave(K, 0), grid.reshape(B * K, h, w, 2), align_corners=True,
                          padding_mode="zeros")
        return n.reshape(B, K, f.shape[1], h, w)

    def forward(self, f):
        y = self._forward(f)
        return y if self.fb is None else y + self.fb(f)

    def _forward(self, f):
        B, C, h, w = f.shape
        pos = self.positions(f)
        self.last_pos = pos.detach()
        gx = pos[:, :, 0] / (w - 1) * 2 - 1
        gy = pos[:, :, 1] / (h - 1) * 2 - 1
        grid = torch.stack((gx, gy), -1)                                                # (B,K,H,W,2)
        n = (self._sample_legacy if self.legacy else self._sample)(f, grid)
        if not self.diff:
            return torch.einsum("bkchw,koc->bohw", n, self.w) + self.b[None, :, None, None]
        if self.gate == "sigmoid":
            return self.gd.combine(f, n, self.w)
        d = n - f[:, None]
        self.gd.last_energy = d.abs().mean((1, 2)).detach()
        if self.gate == "none":
            return self.gd.centre(f) + torch.einsum("bkchw,koc->bohw", d, self.w)
        return (self.gd.centre(f) + torch.einsum("bkchw,koc->bohw", F.relu(d), self.w)
                + torch.einsum("bkchw,koc->bohw", F.relu(-d), self.w_neg))
