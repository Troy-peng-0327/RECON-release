"""Dual-branch PResNet for RGBT (RT-DETR v1) — the RECON backbone.

Two PResNet r50vd streams — RGB (input channels 0:3) and IR (input channels 3:6) — with a
per-level cross-modal fusion. Output channels are the native PResNet ones, so the stock
HybridEncoder + RTDETRTransformer are UNCHANGED. Init: rtdetr_r50vd_6x_coco_dual.pth (the COCO
backbone copied into both streams); the fusion and the enhancement train from scratch.

Three backbones:

``PResNetDual``          the two-stream baseline. ``fusion='cat'`` is the plain concat->1x1
                         merge; ``fusion='marf'`` swaps in MARF (zero-init residual on top of
                         that same merge, so it starts identical to 'cat').
``PResNetDualCoSFE``     the paper model (RECON): both streams advance in lockstep and a joint
                         ``CoSFE`` graft cross-refines (rgb, ir) after EVERY stage, including the
                         stride-4 one. Zero-init exits -> identical to the baseline at init.
``PResNetDualCoSFEFuse`` placement ablation: the same CoSFE graft, but applied ONCE PER OUTPUT
                         LEVEL at the fusion point instead of per backbone stage.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from src.core import register
from .presnet import PResNet
from .cosfe import CoSFE

__all__ = ['PResNetDual', 'PResNetDualCoSFE', 'PResNetDualCoSFEFuse']

# fusion names accepted by every backbone here. Experimental fusions explored during
# development (cmme / hiermofe / dyfclt / dasr / xattn / ...) are not part of this release.
_FUSIONS = ('cat', 'marf')


class FuseConcatConv(nn.Module):
    """Baseline per-level fusion: concat 2C -> 1x1 conv -> C, BN, ReLU."""

    def __init__(self, ch):
        super().__init__()
        self.conv = nn.Conv2d(ch * 2, ch, kernel_size=1, bias=False)
        self.norm = nn.BatchNorm2d(ch)
        self.act = nn.ReLU(inplace=True)

    def forward(self, a, b):
        return self.act(self.norm(self.conv(torch.cat([a, b], dim=1))))


def _build_fusion(fusion, channels):
    """Per-level fusion modules for the given output channels."""
    if fusion not in _FUSIONS:
        raise NotImplementedError(
            f"fusion={fusion!r} is not part of this release; use 'cat' (concat baseline) or "
            f"'marf' (Modality-Aware Residual Fusion, the paper model).")
    if fusion == 'marf':
        # Lazy import: marf -> hybrid_encoder, imported at build time to avoid a circular
        # import while the backbone package is still being loaded.
        from .marf import MARF
        return nn.ModuleList([MARF(c, act=None) for c in channels])
    return nn.ModuleList([FuseConcatConv(c) for c in channels])


@register
class PResNetDual(nn.Module):
    """Two-stream RGB+IR PResNet with a per-level cross-modal fusion.
    [paper Sec. 3 / Sec. 5.1: with fusion='cat' this is the concatenation baseline all
    controlled comparisons are measured against; fusion='marf' is the Table 4 'MARF only' row]"""

    # explicit named args (lyuwenyu create() fills only signature args, not **kwargs)
    def __init__(self, depth, variant='d', num_stages=4, return_idx=[1, 2, 3],
                 act='relu', freeze_at=-1, freeze_norm=True, pretrained=False, fusion='cat'):
        super().__init__()
        kw = dict(depth=depth, variant=variant, num_stages=num_stages, return_idx=return_idx,
                  act=act, freeze_at=freeze_at, freeze_norm=freeze_norm, pretrained=pretrained)
        self.rgb = PResNet(**kw)
        self.ir = PResNet(**kw)
        self.fuse = _build_fusion(fusion, self.rgb.out_channels)   # [C3, C4, C5]

    def forward(self, x):
        fr = self.rgb(x[:, 0:3])
        fi = self.ir(x[:, 3:6])
        return [f(a, b) for f, a, b in zip(self.fuse, fr, fi)]


class _IdentityXM(nn.Module):
    """Zero-param, zero-FLOP passthrough for a disabled per-stage CoSFE (forward(v, t) -> (v, t))."""

    def forward(self, v, t):
        return v, t


@register
class PResNetDualCoSFE(PResNetDual):
    """RECON backbone: PResNetDual + a joint cross-modal ``CoSFE`` graft after every stage.
    [paper Fig. 3(a) / Sec. 4.1: recovery inside the backbone, at stages S1-S4]

    The two streams run stage-by-stage IN LOCKSTEP so that a single joint ``CoSFE`` per stage can
    cross-talk between the RGB and IR features. Every CoSFE exit is zero-init, so a fresh model
    starts EXACTLY as the concat baseline and the pretrained R50 weights are preserved; output
    channels are unchanged ([512, 1024, 2048]) -> the encoder/decoder config is untouched.

    ``cosfe_work_ch`` / ``cosfe_blocks`` are the per-stage working width d_i and block count N_i
    (paper defaults [128, 256, 384, 384] and [1, 1, 1, 3]). ``cosfe_noact`` drops the activation on
    the feature path inside the CoSFE projections (the released setting). ``cosfe_stages`` selects
    which stages actually get a CoSFE — stages left out get a zero-param passthrough, which is how
    the per-stage placement ablation (e.g. [1, 2, 3] = drop the stride-4 graft) is run.

    Ablation switches (Table 4 'SSC/FSC' rows and Table 5 'Design' rows):
    ``cosfe_branches`` = 'both' (released) | 'spatial' (w/o frequency branch) | 'freq'
    (w/o spatial branch); ``cosfe_guidance`` = 'cross' (released) | 'self' (w/o cross-modal).
    """

    def __init__(self, depth, variant='d', num_stages=4, return_idx=[1, 2, 3], act='relu',
                 freeze_at=-1, freeze_norm=True, pretrained=False, fusion='cat',
                 cosfe_work_ch=[128, 256, 384, 384], cosfe_blocks=[1, 1, 1, 3],
                 cosfe_noact=False, cosfe_stages=None, ckpt_enh=True,
                 cosfe_branches='both', cosfe_guidance='cross'):
        super().__init__(depth=depth, variant=variant, num_stages=num_stages, return_idx=return_idx,
                         act=act, freeze_at=freeze_at, freeze_norm=freeze_norm, pretrained=pretrained,
                         fusion=fusion)
        # Gradient-checkpoint each CoSFE in training: the FSC grouped conv expands to 2C*G channels,
        # so its activations at the high-res stages are memory-heavy at batch 16 -> trade ~30%
        # compute for memory. Turn off if VRAM allows.
        self.ckpt_enh = ckpt_enh
        exp = 4 if depth >= 50 else 1
        stage_ch = [exp * v for v in (64, 128, 256, 512)][:num_stages]  # native per-stage channels
        assert len(cosfe_work_ch) >= num_stages and len(cosfe_blocks) >= num_stages, \
            'cosfe_work_ch / cosfe_blocks must cover all stages'
        cosfe_act = None if cosfe_noact else 'relu'
        enabled = set(range(num_stages)) if cosfe_stages is None else set(cosfe_stages)
        self.cosfe = nn.ModuleList(
            [CoSFE(stage_ch[i], cosfe_work_ch[i], cosfe_blocks[i], act=cosfe_act,
                   branches=cosfe_branches, guidance=cosfe_guidance)
             if i in enabled else _IdentityXM()
             for i in range(num_stages)])

    def forward(self, x):
        xv = F.max_pool2d(self.rgb.conv1(x[:, 0:3]), kernel_size=3, stride=2, padding=1)
        xt = F.max_pool2d(self.ir.conv1(x[:, 3:6]), kernel_size=3, stride=2, padding=1)
        do_ckpt = self.ckpt_enh and self.training
        outs_v, outs_t = [], []
        for idx in range(len(self.rgb.res_layers)):
            xv = self.rgb.res_layers[idx](xv)          # both streams advance in lockstep
            xt = self.ir.res_layers[idx](xt)
            # joint cross-modal residual enhancement (identity at init); optionally checkpointed
            if do_ckpt:
                xv, xt = checkpoint(self.cosfe[idx], xv, xt, use_reentrant=False)
            else:
                xv, xt = self.cosfe[idx](xv, xt)
            if idx in self.rgb.return_idx:
                outs_v.append(xv)
                outs_t.append(xt)
        return [f(a, b) for f, a, b in zip(self.fuse, outs_v, outs_t)]


@register
class PResNetDualCoSFEFuse(PResNetDual):
    """Placement ablation: CoSFE applied ONCE PER OUTPUT LEVEL at the fusion point.
    [paper Sec. 5.3 'Placement' / Fig. 1: the 'Fusion points' row of Table 5]

    Both R50 streams run PLAIN (no per-stage graft); then, at each return_idx level, a single
    zero-init ``CoSFE`` cross-refines the (rgb_l, ir_l) pair and the per-level fusion (e.g. MARF)
    merges the enhanced pair. Identity at init exactly as in ``PResNetDualCoSFE``.

    ``cosfe_work_ch`` / ``cosfe_blocks`` are indexed by OUTPUT LEVEL (len == len(return_idx)), not
    by stage; the defaults mirror the return_idx tail of the per-stage config.
    """

    def __init__(self, depth, variant='d', num_stages=4, return_idx=[1, 2, 3], act='relu',
                 freeze_at=-1, freeze_norm=True, pretrained=False, fusion='cat',
                 cosfe_work_ch=[256, 384, 384], cosfe_blocks=[1, 1, 3],
                 cosfe_noact=False, ckpt_enh=True):
        super().__init__(depth=depth, variant=variant, num_stages=num_stages, return_idx=return_idx,
                         act=act, freeze_at=freeze_at, freeze_norm=freeze_norm, pretrained=pretrained,
                         fusion=fusion)
        self.ckpt_enh = ckpt_enh
        out_ch = self.rgb.out_channels                       # per-level channels at return_idx
        assert len(cosfe_work_ch) >= len(out_ch) and len(cosfe_blocks) >= len(out_ch), \
            'cosfe_work_ch / cosfe_blocks must cover all output levels'
        cosfe_act = None if cosfe_noact else 'relu'
        self.cosfe = nn.ModuleList(
            [CoSFE(out_ch[i], cosfe_work_ch[i], cosfe_blocks[i], act=cosfe_act)
             for i in range(len(out_ch))])

    def forward(self, x):
        fr = self.rgb(x[:, 0:3])                             # plain streams -> [C3, C4, C5]
        fi = self.ir(x[:, 3:6])
        do_ckpt = self.ckpt_enh and self.training
        enh = []
        for i, m in enumerate(self.cosfe):                   # joint cross-modal refine at the fusion point
            if do_ckpt:
                a, b = checkpoint(m, fr[i], fi[i], use_reentrant=False)
            else:
                a, b = m(fr[i], fi[i])
            enh.append((a, b))
        return [f(a, b) for f, (a, b) in zip(self.fuse, enh)]
