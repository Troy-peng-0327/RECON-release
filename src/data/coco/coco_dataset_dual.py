"""Paired RGBT CocoDetection: visible (img_folder) + infrared (path: visible->
infrared) stacked into a 6-channel image [RGB(0:3), IR(3:6)]. GT = thermal anns.
Geometric transforms apply jointly to the 6-ch image + boxes.
"""
import os
import torch
import torchvision
torchvision.disable_beta_transforms_warning()
from torchvision import tv_tensors
import torchvision.transforms.v2.functional as F
from PIL import Image

from src.core import register
from .coco_dataset import CocoDetection

__all__ = ['CocoDetectionDual']


@register
class CocoDetectionDual(CocoDetection):
    __inject__ = ['transforms']
    __share__ = ['remap_mscoco_category']

    def __getitem__(self, idx):
        # visible image + raw annotations (torchvision base)
        img, target = torchvision.datasets.CocoDetection.__getitem__(self, idx)
        image_id = self.ids[idx]
        target = {'image_id': image_id, 'annotations': target}
        img, target = self.prepare(img, target)  # img: PIL (visible)

        # paired infrared image
        fname = self.coco.loadImgs(image_id)[0]['file_name']
        ir_root = self.img_folder.replace('visible', 'infrared')
        ir = Image.open(os.path.join(ir_root, fname)).convert('RGB')

        v = F.pil_to_tensor(img)   # [3,H,W] uint8
        t = F.pil_to_tensor(ir)    # [3,H,W] uint8
        if t.shape[-2:] != v.shape[-2:]:
            t = F.resize(t, list(v.shape[-2:]))
        six = tv_tensors.Image(torch.cat([v, t], dim=0))  # [6,H,W]

        if 'boxes' in target:
            target['boxes'] = tv_tensors.BoundingBoxes(
                target['boxes'], format=tv_tensors.BoundingBoxFormat.XYXY,
                canvas_size=img.size[::-1])  # h w
        if 'masks' in target:
            target['masks'] = tv_tensors.Mask(target['masks'])

        if self._transforms is not None:
            six, target = self._transforms(six, target)
        return six, target
