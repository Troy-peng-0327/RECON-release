"""RT-DETR detector (RGB+IR dual-stream): backbone -> hybrid encoder -> transformer decoder.
Adapted from lyuwenyu's RT-DETR. Experimental add-ons (CMSG / CFL / SSR) explored during
development are not part of the released model and have been removed from this wiring.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

import numpy as np

from src.core import register


__all__ = ['RTDETR', ]


@register
class RTDETR(nn.Module):
    __inject__ = ['backbone', 'encoder', 'decoder', ]

    def __init__(self, backbone: nn.Module, encoder, decoder, multi_scale=None):
        super().__init__()
        self.backbone = backbone      # dual-stream RGB+IR backbone with CoSFE enhancement + fusion
        self.encoder = encoder        # HybridEncoder neck (AIFI + CCFM)
        self.decoder = decoder        # RTDETRTransformer decoder + query selection
        self.multi_scale = multi_scale  # list of train-time input sizes (random per iteration)

    def forward(self, x, targets=None):
        # random multi-scale resize during training (RT-DETR recipe)
        if self.multi_scale and self.training:
            sz = np.random.choice(self.multi_scale)
            x = F.interpolate(x, size=[sz, sz])
        input_hw = tuple(x.shape[-2:])
        x = self.backbone(x)              # 6-channel RGBT in -> 3 fused pyramid levels
        x = self.encoder(x)               # neck -> [P3, P4, P5] @ 256ch
        x = self.decoder(x, targets)      # queries -> {pred_logits, pred_boxes, aux_outputs}
        if self.training:
            # All query groups use the same post-multiscale image coordinates.
            for branch in [x, *x.get('aux_outputs', []), *x.get('dn_aux_outputs', [])]:
                branch['safit_hw'] = input_hw
        return x

    def deploy(self, ):
        # fold BN / switch submodules to inference form for export
        self.eval()
        for m in self.modules():
            if hasattr(m, 'convert_to_deploy'):
                m.convert_to_deploy()
        return self
