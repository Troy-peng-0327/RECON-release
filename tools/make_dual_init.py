"""Build the dual-stream initialisation checkpoint from a public RT-DETR-R50vd checkpoint.

Training starts from a COCO-pretrained RT-DETR-R50vd detection checkpoint whose backbone is
copied into BOTH modality streams; the encoder/decoder weights are kept as they are, and the
fusion / enhancement modules (and the re-sized classification head) are initialised fresh at
load time. This script performs exactly that conversion, so the initialisation is reproducible
from a public checkpoint with no other hidden ingredient:

    backbone.<x>   ->  backbone.rgb.<x>   and   backbone.ir.<x>     (same tensor, cloned)
    encoder.<x>    ->  encoder.<x>                                  (unchanged)
    decoder.<x>    ->  decoder.<x>                                  (unchanged)

Usage:
    python tools/make_dual_init.py --src rtdetr_r50vd_coco.pth --out rtdetr_r50vd_dual.pth
    python tools/train.py -c configs/rgbt/rgbt_tiny_recon.yml -t rtdetr_r50vd_dual.pth --seed 0

The output is written as {'ema': {'module': ...}}, which is what `-t` (tuning) expects. Keys that
the RGBT model does not have (e.g. the 80-class head) are dropped by the tuning loader, and keys
it has but the checkpoint lacks keep their constructor initialization. CoSFE exit
projections and the MARF residual gate are zero-initialized.
"""
import argparse

import torch


def to_dual(sd):
    """Duplicate every backbone tensor into the rgb and ir streams."""
    out, n = {}, 0
    for k, v in sd.items():
        if k.startswith('backbone.'):
            rest = k[len('backbone.'):]
            out['backbone.rgb.' + rest] = v.clone()
            out['backbone.ir.' + rest] = v.clone()
            n += 1
        else:
            out[k] = v
    return out, n


def load_flat_state(path):
    """Accept the usual checkpoint layouts and return a flat parameter dict."""
    d = torch.load(path, map_location='cpu')
    if isinstance(d, dict):
        if 'ema' in d and isinstance(d['ema'], dict) and 'module' in d['ema']:
            return d['ema']['module']
        for key in ('model', 'module', 'state_dict'):
            if key in d and isinstance(d[key], dict):
                return d[key]
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True,
                    help='public RT-DETR-R50vd detection checkpoint (single-stream)')
    ap.add_argument('--out', required=True, help='where to write the dual-stream initialisation')
    a = ap.parse_args()

    sd = load_flat_state(a.src)
    dual, n_bb = to_dual(sd)
    torch.save({'ema': {'module': dual}}, a.out)
    print(f'[make_dual_init] {len(sd)} keys -> {len(dual)} keys '
          f'({n_bb} backbone tensors duplicated into rgb/ir)')
    print(f'[make_dual_init] wrote {a.out}')


if __name__ == '__main__':
    main()
