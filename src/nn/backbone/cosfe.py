"""CoSFE: Cross-modal Spatial-Frequency Enhancement.  [paper Sec. 4.1]

The *recover* half of RECON. A zero-init residual enhancement grafted after every backbone
stage, in BOTH modality streams, that restores tiny-object evidence along three axes at once:
depth (it runs at every stage, including the stride-4 one), frequency (a spatial cell and a
frequency cell in parallel), and cross-modality (the cell input is guided by both modalities).

Paper mapping: ``CoSFE`` implements the stage-level graft of Eq. (1); the guidance conv in
``CoSFEBlock`` implements Eq. (2); the SSC branch (ssc.py) implements Eq. (3); the FSC branch
(fsc.py) implements Eq. (4); ``SFCell`` implements the recombination described at the end of
Sec. 4.1 (concat -> channel attention -> project -> ConvFFN, MetaFormer-style).

Three levels, outermost first:

``CoSFE``      stage-level graft. Down-project both modalities to a reduced working width d_i,
               run N_i ``CoSFEBlock``s, up-project each back to the native channel count with a
               ZERO-init bare 1x1 conv, and residual-add:

                   r_v, r_t = blocks( D_v x_v , D_t x_t )
                   out_m    = x_m + U_m r_m           (U_m zero-init -> exact identity at init)

``CoSFEBlock`` the cross-modal block B_i. Each modality keeps its own CSP skip + cell + FFN
               residual path; only the *cell input* becomes cross-modally informed:

                   skip_v, z_v = split(x_v);  skip_t, z_t = split(x_t)     # C -> C/2, C/2
                   c           = guide([z_v ; z_t])                        # 1x1, 2*C/2 -> C/2
                   z_m         = z_m + SFCell_m(z_m + c);  z_m += FFN_m(z_m)
                   out_m       = Proj_m([skip_m ; z_m])

               The guidance carries evidence from both streams, while the correction written back
               stays stream-specific: each modality has its own cell, FFN and output projection.

``SFCell``     the spatial+frequency unit: an SSC pair (square kernels 3 and 5) on one half of an
               expanded feature, an FSC residual on the other half, recombined by SE channel
               attention. See ``ssc.py`` / ``fsc.py``.

Every exit is zero-init, so a fresh model is byte-identical to the plain two-stream baseline and
the pretrained R50 weights are preserved; the enhancement is learned on top.
"""
import torch
import torch.nn as nn

from .common import ConvNormLayer
from .ssc import SSC
from .fsc import FSC

__all__ = ["CoSFE", "CoSFEBlock", "SFCell", "ChannelAttention", "ConvFFN"]


class ChannelAttention(nn.Module):
    """SE-style channel attention: GAP -> 1x1(C->C/r->C) -> sigmoid -> per-channel scale."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, 1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, 1, bias=True),
        )

    def forward(self, x):
        return x * torch.sigmoid(self.mlp(self.pool(x)))


class ConvFFN(nn.Module):
    """Conv feed-forward (transformer FFN, 1x1 form): expand -> ReLU -> project.

    BN on both 1x1 convs; the exit conv has NO activation because it is consumed by a residual
    add (don't force the residual branch non-negative)."""

    def __init__(self, channels, ratio=4):
        super().__init__()
        hidden = int(channels * ratio)
        self.fc1 = ConvNormLayer(channels, hidden, 1, 1, act="relu")
        self.fc2 = ConvNormLayer(hidden, channels, 1, 1, act=None)

    def forward(self, x):
        return self.fc2(self.fc1(x))


class SFCell(nn.Module):
    """Spatial-Frequency cell: SSC(3)/SSC(5) spatial branch + FSC frequency branch, CA-fused.
    [paper Sec. 4.1, last paragraph: concat -> channel attention -> project; ConvFFN follows]

        x (C,H,W)
          | Conv1x1: C -> 2C, then split -> [left (C), right (C)]
          |
          +-- SPATIAL  (left, C):  split -> [C/2, C/2]
          |       -> SSC(square=3) on one half, SSC(square=5) on the other
          |       -> concat (C) -> Conv1x1 (C->C)                            = s
          |
          +-- FREQUENCY (right, C): residual  right + FSC(right)
          |       -> Conv1x1 (C->C)                                          = f
          |
        concat[s, f] (2C) -> ChannelAttention -> Conv1x1 (2C -> C)     -> out (C,H,W)

    All 1x1 projections are ConvNormLayer (conv+BN+act); ``act=None`` keeps them conv+BN only,
    which is what the released model uses (see ``cosfe_noact`` in the backbone), so weak signed
    tiny-object responses are not clipped on the feature path.

    ``branches`` runs the single-branch ablations of Table 5 ('Design'): 'spatial' keeps only
    the SSC pair, 'freq' keeps only the FSC (the expand then produces one C-wide side instead
    of two). Width compensation for the parameter-matched comparison is done in the config via
    ``cosfe_work_ch``. Default 'both' is the released model (state-dict compatible).
    """

    def __init__(self, channels, ssc_kernels=(3, 5), strip_kernel=7, fsc_groups=4,
                 ca_reduction=16, act="relu", branches="both"):
        super().__init__()
        c = channels
        assert c % 2 == 0, "channels must be even (the spatial branch splits into two halves)"
        assert branches in ("both", "spatial", "freq"), branches
        ch = c // 2
        self.branches = branches
        n_sides = 2 if branches == "both" else 1

        self.expand = ConvNormLayer(c, n_sides * c, 1, 1, act=act)  # C -> nC -> n sides of [C]

        if branches in ("both", "spatial"):
            # --- spatial branch: split C -> [C/2, C/2] -> SSC(3), SSC(5) -> concat -> 1x1 ---
            self.ssc_a = SSC(ch, square_kernel=ssc_kernels[0], strip_kernel=strip_kernel)
            self.ssc_b = SSC(ch, square_kernel=ssc_kernels[1], strip_kernel=strip_kernel)
            self.spatial_fuse = ConvNormLayer(c, c, 1, 1, act=act)

        if branches in ("both", "freq"):
            # --- frequency branch: FSC with residual -> 1x1 ---
            self.fsc = FSC(c, groups=fsc_groups)
            self.spectral_fuse = ConvNormLayer(c, c, 1, 1, act=act)

        # --- recombine: concat nC -> channel attention -> project back to C ---
        self.ca = ChannelAttention(n_sides * c, reduction=ca_reduction)
        self.project = ConvNormLayer(n_sides * c, c, 1, 1, act=act)

    def forward(self, x):
        if self.branches == "both":
            left, right = self.expand(x).chunk(2, dim=1)         # each (B, C, H, W)
        elif self.branches == "spatial":
            left = self.expand(x)
        else:
            right = self.expand(x)

        outs = []
        if self.branches in ("both", "spatial"):
            a, b = left.chunk(2, dim=1)                          # each (B, C/2, H, W)
            s = torch.cat([self.ssc_a(a), self.ssc_b(b)], dim=1)  # (B, C, H, W)
            outs.append(self.spatial_fuse(s))
        if self.branches in ("both", "freq"):
            f = right + self.fsc(right)                          # residual (B, C, H, W)
            outs.append(self.spectral_fuse(f))

        y = torch.cat(outs, dim=1) if len(outs) > 1 else outs[0]  # (B, nC, H, W)
        y = self.ca(y)
        return self.project(y)                                   # (B, C, H, W)


class CoSFEBlock(nn.Module):
    """Cross-modal (RGBT) block: a joint CSP block over visible (v) and thermal (t).
    [paper Sec. 4.1, 'Cross-Modal Dual-Domain Selection'; the guidance conv is Eq. (2)]

        skip_v, z_v = split(v);  skip_t, z_t = split(t)          # each C -> C/2, C/2
        c           = guide(cat[z_v, z_t])                       # cross-modal guidance, Eq. (2)
        z_v = z_v + SFCell_v(z_v + c);  z_v = z_v + FFN_v(z_v)
        z_t = z_t + SFCell_t(z_t + c);  z_t = z_t + FFN_t(z_t)
        out_v = Proj_v(cat[skip_v, z_v]);  out_t = Proj_t(cat[skip_t, z_t])   # -> C, C

    Transform selection in either stream uses joint bimodal evidence (Eq. (2)) while the
    correction written back stays stream-specific: each modality has its own cell, FFN and
    projection ("share the cell architecture but not its parameters", Sec. 4.1). The residual
    base of each stream stays its OWN split (the guidance only enters the cell input), so a
    modality is never overwritten by the other. forward(v, t) -> (out_v, out_t).
    Requires C % 4 == 0 (split -> C/2, and SFCell needs an even channel count).

    ``guidance='self'`` runs the 'w/o cross-modal' ablation of Table 5: the bimodal guidance
    is replaced by each stream's own feature (Sec. 5.3), at a matched parameter count.
    """

    def __init__(self, channels, ffn_ratio=4, act="relu", guidance="cross", **cell_kwargs):
        super().__init__()
        assert channels % 4 == 0, "channels must be divisible by 4 (split -> C/2; SFCell needs even)"
        assert guidance in ("cross", "self"), guidance
        c = channels
        ch = c // 2
        self.guidance = guidance
        if guidance == "cross":
            self.guide = ConvNormLayer(c, ch, 1, 1, act=act)  # bimodal guidance: cat[z_v, z_t] -> C/2
        else:
            self.guide_v = ConvNormLayer(ch, ch, 1, 1, act=act)  # ablation: own-stream guidance
            self.guide_t = ConvNormLayer(ch, ch, 1, 1, act=act)
        self.sf_v = SFCell(ch, act=act, **cell_kwargs)
        self.sf_t = SFCell(ch, act=act, **cell_kwargs)
        self.ffn_v = ConvFFN(ch, ratio=ffn_ratio)
        self.ffn_t = ConvFFN(ch, ratio=ffn_ratio)
        self.proj_v = ConvNormLayer(c, c, 1, 1, act=act)
        self.proj_t = ConvNormLayer(c, c, 1, 1, act=act)

    def forward(self, v, t):
        skip_v, zv = v.chunk(2, dim=1)                              # each (B, C/2, H, W)
        skip_t, zt = t.chunk(2, dim=1)
        if self.guidance == "cross":
            cv = ct = self.guide(torch.cat([zv, zt], dim=1))        # bimodal guidance, Eq. (2)
        else:
            cv, ct = self.guide_v(zv), self.guide_t(zt)             # 'w/o cross-modal' (Sec. 5.3)
        zv = zv + self.sf_v(zv + cv)
        zv = zv + self.ffn_v(zv)
        zt = zt + self.sf_t(zt + ct)
        zt = zt + self.ffn_t(zt)
        out_v = self.proj_v(torch.cat([skip_v, zv], dim=1))         # (B, C, H, W)
        out_t = self.proj_t(torch.cat([skip_t, zt], dim=1))
        return out_v, out_t


class CoSFE(nn.Module):
    """Stage-level cross-modal enhancement graft (identity at init).
    [paper Eq. (1), Sec. 4.1 'Stage-Level Grafting': F_m <- F_m + U_m r_m, U_m zero-init]

    Down-project BOTH modalities to the working width, run N x ``CoSFEBlock``, then up-project
    each back (ZERO-init bare 1x1 conv) and residual-add. Both up-projections are zero-init, so
    each stream is preserved bit-for-bit at start (pretrained backbones intact) and the enhancement
    is learned on top. ``forward(v, t) -> (v_out, t_out)``; channel count is unchanged, so the
    RT-DETR encoder/decoder configuration is untouched."""

    def __init__(self, channels, work_ch, n_blocks=1, act="relu", **cell_kwargs):
        super().__init__()
        self.down_v = ConvNormLayer(channels, work_ch, 1, 1, act=act)
        self.down_t = ConvNormLayer(channels, work_ch, 1, 1, act=act)
        self.blocks = nn.ModuleList(
            [CoSFEBlock(work_ch, act=act, **cell_kwargs) for _ in range(n_blocks)])
        self.up_v = nn.Conv2d(work_ch, channels, 1)              # bare conv -> zero-init = true identity
        self.up_t = nn.Conv2d(work_ch, channels, 1)
        for up in (self.up_v, self.up_t):
            nn.init.zeros_(up.weight)
            nn.init.zeros_(up.bias)

    def forward(self, v, t):
        rv, rt = self.down_v(v), self.down_t(t)
        for blk in self.blocks:
            rv, rt = blk(rv, rt)
        return v + self.up_v(rv), t + self.up_t(rt)


if __name__ == "__main__":  # self-test:  python -m src.nn.backbone.cosfe
    # CoSFE must be an EXACT identity at init (zero-init up-projection residual), both streams.
    for C, work, nb in ((256, 128, 1), (2048, 384, 3)):
        v = torch.randn(2, C, 16, 16)
        t = torch.randn(2, C, 16, 16)
        m = CoSFE(C, work, nb).eval()
        with torch.no_grad():
            ov, ot = m(v, t)
            assert torch.allclose(ov, v, atol=1e-6) and torch.allclose(ot, t, atol=1e-6), \
                f"CoSFE(C={C}) must be identity at init"
        print(f"CoSFE C={C} work={work} n_blocks={nb}: identity-at-init verified (both streams)")

    # shape / finiteness / gradient flow, on even and odd spatial sizes (exercises the FSC iFFT)
    for C in (32, 64):
        for H, W in ((32, 32), (31, 33)):
            x = torch.randn(2, C, H, W, requires_grad=True)
            y = SFCell(C)(x)
            assert y.shape == x.shape and torch.isfinite(y).all(), (C, H, W, y.shape)
            y.sum().backward()
            assert x.grad is not None and torch.isfinite(x.grad).all()
            print(f"SFCell   C={C} HxW={H}x{W}: {tuple(x.shape)} -> {tuple(y.shape)}  OK")

    for C in (32, 64):
        for H, W in ((32, 32), (31, 33)):
            v = torch.randn(2, C, H, W, requires_grad=True)
            t = torch.randn(2, C, H, W, requires_grad=True)
            ov, ot = CoSFEBlock(C)(v, t)
            assert ov.shape == v.shape and ot.shape == t.shape
            assert torch.isfinite(ov).all() and torch.isfinite(ot).all()
            (ov.sum() + ot.sum()).backward()
            assert torch.isfinite(v.grad).all() and torch.isfinite(t.grad).all()
        print(f"CoSFEBlock C={C}: (v,t)->(v,t) shapes / grads OK")

    # ablation switches (Table 4 / Table 5): single-branch cells and self-guidance must keep
    # shapes, gradient flow, and the identity-at-init property of the surrounding CoSFE graft
    for branches in ("spatial", "freq"):
        y = SFCell(32, branches=branches)(torch.randn(2, 32, 16, 16))
        assert y.shape == (2, 32, 16, 16) and torch.isfinite(y).all(), branches
        print(f"SFCell   branches={branches}: shape OK")
    for kw in (dict(branches="spatial"), dict(branches="freq"), dict(guidance="self")):
        v = torch.randn(2, 256, 16, 16)
        t = torch.randn(2, 256, 16, 16)
        m = CoSFE(256, 128, 1, **kw).eval()
        with torch.no_grad():
            ov, ot = m(v, t)
            assert torch.allclose(ov, v, atol=1e-6) and torch.allclose(ot, t, atol=1e-6), kw
        print(f"CoSFE {kw}: identity-at-init verified")
    print("SFCell / CoSFEBlock / CoSFE self-test PASSED")
