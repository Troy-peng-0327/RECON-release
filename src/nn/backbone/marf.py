"""MARF: Modality-Aware Residual Fusion.  [paper Sec. 4.2; Eq. (5) grafted form, Eq. (6) aggregation]

The *convert* half of RECON. One MARF module sits at each pyramid level, on top of the plain
concat->1x1 merge the two-stream baseline already uses, and turns the recovered evidence into
accuracy across the whole size range:

    F = phi([F_v ; F_t]) + gamma * A(F_v, F_t)                                  # Eq. (5)

``phi`` is the baseline merge conv (``base``, concat 2C -> 1x1 -> C), kept untouched, and
``gamma`` is a per-channel gate that is ZERO-initialised: at init the module reproduces the
baseline fusion bit-for-bit, then learns how much of the residual branch to admit per channel.

The residual branch ``A`` runs at a reduced working dim D = min(256, C) (the neck reduces every
level to 256 anyway) and projects back to the native C:

    x_m       = Conv1x1_m(F_m)                            # project to the encoder width D
    x_c       = cat(x_v, x_t)                             # 2D x H x W
    x_ch      = x_c * sigmoid(MLP(GMP(x_c) + GAP(x_c)))   # joint channel recalibration (Sec. 4.2)
    W_v, W_t  = split(sigmoid(Conv1x1(DW3x3(Conv1x1(x_ch)))))   # local reliability-aware gates
    s         = lambda_v * (W_v * x_v) + lambda_t * (W_t * x_t)  # Eq. (6); lambda_m init 0.5
    A         = Conv1x1_out(Refine(Conv1x1(s)))           # Refine = lightweight CSP conv block

The channel gate sees BOTH modalities at once (it is computed on the concatenation), so every
per-channel weight is conditioned on the modality pair; the spatial maps are per-modality and
local. Together they cover the two ways modality usefulness varies: long-run channel-wise bias
(``lambda``) and local, per-pixel reliability (``W``).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ConvNormLayer
from src.zoo.rtdetr.hybrid_encoder import CSPRepLayer   # the RT-DETR "RepC3" block

__all__ = ("MARF",)


def _conv1x1(c1, c2, act="silu"):
    """conv1x1(no bias) + BN + act. ``act=None`` -> conv+BN only, which is what the released
    model uses on the feature path (keeps full-range signed features)."""
    return ConvNormLayer(c1, c2, 1, 1, act=act)


class _ChannelAttn(nn.Module):
    """Joint channel recalibration (Sec. 4.2): computed from global average and max statistics
    over the concatenation, so each channel weight is conditioned on both modalities.
    W_c = sigmoid(MLP(GMP(x_c) + GAP(x_c))), then x_c * W_c."""

    def __init__(self, c, reduction=16):
        super().__init__()
        hidden = max(c // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Conv2d(c, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, c, 1, bias=True),
        )

    def forward(self, xc):
        g = F.adaptive_max_pool2d(xc, 1) + F.adaptive_avg_pool2d(xc, 1)
        return xc * torch.sigmoid(self.mlp(g))


class _SpatialReliability(nn.Module):
    """Local reliability-aware modality gates (Sec. 4.2): a stack of pointwise, depthwise and
    pointwise convolutions followed by a sigmoid. W = sigmoid(Conv1x1(DWConv3x3(Conv1x1(x_ch))))."""

    def __init__(self, c):
        super().__init__()
        self.pw1 = nn.Conv2d(c, c, 1, bias=False)
        self.dw = nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False)
        self.pw2 = nn.Conv2d(c, c, 1, bias=False)

    def forward(self, x_ch):
        return torch.sigmoid(self.pw2(self.dw(self.pw1(x_ch))))


class MARF(nn.Module):
    """Modality-Aware Residual Fusion. forward(a, b) -> C channels (a = visible, b = thermal)."""

    def __init__(self, channels, n=3, dim=256, reduction=16, act=None):
        super().__init__()
        self.C = channels
        D = min(dim, channels)
        self.D = D
        # act drives the feature-path conv+bn(+act) blocks (proj / fuse / out_proj / base).
        # act=None -> conv+bn only (the released setting). Refine keeps its internal activations:
        # it is a composite nonlinear block, dropping them would collapse it to a linear stack.
        self.proj_v = _conv1x1(channels, D, act)               # unify dims
        self.proj_t = _conv1x1(channels, D, act)
        self.channel_attn = _ChannelAttn(2 * D, reduction)     # fused channel attention
        self.spatial_rel = _SpatialReliability(2 * D)          # spatial modality reliability
        self.lam = nn.Parameter(torch.full((2, D, 1, 1), 0.5))  # lambda_m, per channel, init 1/N
        self.fuse = _conv1x1(D, D, act)                        # Conv1x1 after the selection sum
        self.refine = CSPRepLayer(D, D, num_blocks=n, act="silu")  # lightweight conv refine
        self.out_proj = _conv1x1(D, channels, act)             # restore native C
        self.base = _conv1x1(channels * 2, channels, act)      # concat->1x1 baseline merge (phi)
        self.gamma = nn.Parameter(torch.zeros(channels, 1, 1))  # zero-init -> identity at init

    def _residual(self, f_v, f_t):
        """The A(F_v, F_t) branch: modality-aware alignment + selection, in the D-dim working space."""
        x1, x2 = self.proj_v(f_v), self.proj_t(f_t)            # each (N, D, H, W)
        xc = torch.cat([x1, x2], dim=1)                        # (N, 2D, H, W)
        x_ch = self.channel_attn(xc)
        w = self.spatial_rel(x_ch)
        w1, w2 = torch.split(w, self.D, dim=1)
        x1a, x2a = x1 * w1, x2 * w2
        s = self.lam[0] * x1a + self.lam[1] * x2a              # Eq. (6): per-channel modality selection
        return self.out_proj(self.refine(self.fuse(s)))

    def forward(self, a, b):                                   # a = visible/RGB, b = thermal/IR
        """Eq. (5): baseline concat merge phi + zero-init (gamma) modality-aware residual A."""
        return self.base(torch.cat([a, b], dim=1)) + self.gamma * self._residual(a, b)
