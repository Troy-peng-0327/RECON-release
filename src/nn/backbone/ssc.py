"""SSC: Spatial Selection Cell — the spatial branch of CoSFE.
[paper Eq. (3), Sec. 4.1 'Spatial Selection Cell']

Single-input feature refinement (C,H,W -> C,H,W). Three depthwise receptive-field branches
run over the SAME input and are softly selected per channel by a globally-derived gate:

    X --+-- square  DWConv (k x k,    groups=C) --> A   (fine local detail)
        +-- H-strip DWConv (1 x k_st, groups=C) --> H   (horizontal long-range context)
        +-- V-strip DWConv (k_st x 1, groups=C) --> V   (vertical   long-range context)
        +-- GAP -> 1x1 Conv (C -> 3C) -> softmax over the 3 branches -> alpha (B,3,C,1,1)

    out = alpha[:,0]*A + alpha[:,1]*H + alpha[:,2]*V                    (B, C, H, W)

Paper mapping: this is one SSC instance; CoSFE uses two per cell, with square kernels
k_j in {3, 5} (``square_kernel``) and strip kernel 7 (``strip_kernel``). The selection
weight alpha is per-CHANNEL and broadcast over space.

Rationale (tuned for tiny objects): the square branch keeps a SMALL kernel so a fine-detail
path always exists, while the two strip branches gather cheap axial context; the network then
picks, per channel, which receptive field to trust. Branches are BN-only (no activation by
default) so weak tiny-object responses are not zeroed before the selection. The gate is
zero-initialized -> the softmax starts uniform (1/3 each), i.e. the cell begins as the mean of
the three branches and learns its preference on top.
"""
import torch
import torch.nn as nn

from .common import get_activation

__all__ = ["SSC"]


class SSC(nn.Module):
    """Spatial Selection Cell (square / H-strip / V-strip depthwise, gated select)."""

    def __init__(self, channels, square_kernel=3, strip_kernel=7, act=None):
        super().__init__()
        c, sk, tk = channels, square_kernel, strip_kernel

        # --- three depthwise receptive-field branches: DWConv + BN (no activation by default) ---
        self.square = nn.Sequential(
            nn.Conv2d(c, c, sk, 1, sk // 2, groups=c, bias=False),
            nn.BatchNorm2d(c),
        )
        self.h_strip = nn.Sequential(  # horizontal strip: wide in W
            nn.Conv2d(c, c, (1, tk), 1, (0, tk // 2), groups=c, bias=False),
            nn.BatchNorm2d(c),
        )
        self.v_strip = nn.Sequential(  # vertical strip: tall in H
            nn.Conv2d(c, c, (tk, 1), 1, (tk // 2, 0), groups=c, bias=False),
            nn.BatchNorm2d(c),
        )
        self.act = nn.Identity() if act is None else get_activation(act)

        # --- global-context gate: GAP -> 1x1 Conv (C -> 3C) -> softmax over the 3 branches ---
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Conv2d(c, 3 * c, 1, bias=True)
        nn.init.zeros_(self.gate.weight)  # zero-init -> uniform 1/3 selection at start
        nn.init.zeros_(self.gate.bias)

        self.channels = c

    def forward(self, x):
        """Eq. (3): s_j = sum_b alpha_{j,b} (K_{j,b} * c) — run the three receptive-field
        candidates b in {kxk, 1x7, 7x1} and softly select among them per channel; the gate
        alpha = softmax_b(W GAP(c)) is zero-init (uniform at start), no activation precedes
        the selection."""
        b, c, h, w = x.shape
        branches = torch.stack(
            [self.act(self.square(x)), self.act(self.h_strip(x)), self.act(self.v_strip(x))],
            dim=1,
        )  # (B, 3, C, H, W)
        weight = self.gate(self.pool(x)).view(b, 3, c, 1, 1).softmax(dim=1)  # (B, 3, C, 1, 1)
        return (branches * weight).sum(dim=1)  # (B, C, H, W)
