"""Dump COCO-format predictions for a lyuwenyu RT-DETR checkpoint on its val set.
Mirrors src/solver/det_engine.evaluate(): model(samples) -> postprocessor(out, orig_sizes)
-> {boxes(xyxy abs), scores, labels}. Writes [{image_id, category_id, bbox(xywh), score}].
image_id is the GT image_id (val ann_file), so the dump is directly SAFit-scorable.
"""
import os, sys, json, argparse, torch
sys.path.insert(0, os.getcwd())
from src.core import YAMLConfig
import src.zoo, src.data  # noqa: register

ap = argparse.ArgumentParser()
ap.add_argument('--config', required=True)
ap.add_argument('--ckpt', required=True)
ap.add_argument('--out', required=True)
ap.add_argument('--use', default='ema', choices=['ema', 'model'])
a = ap.parse_args()

cfg = YAMLConfig(a.config)
model = cfg.model
ck = torch.load(a.ckpt, map_location='cpu')
state = ck['ema']['module'] if (a.use == 'ema' and 'ema' in ck) else ck['model']
miss, unexp = model.load_state_dict(state, strict=False)
print(f'[infer] loaded {a.use} from {a.ckpt}  missing={len(miss)} unexpected={len(unexp)}')
model = model.eval().cuda()
post = cfg.postprocessor.eval().cuda()
dl = cfg.val_dataloader

results = []
with torch.no_grad():
    for i, (samples, targets) in enumerate(dl):
        samples = samples.cuda()
        orig = torch.stack([t['orig_size'] for t in targets], 0).cuda()
        out = model(samples)
        res = post(out, orig)  # list of {boxes(xyxy), scores, labels}
        for t, r in zip(targets, res):
            iid = int(t['image_id'])
            b = r['boxes'].cpu().tolist(); s = r['scores'].cpu().tolist(); l = r['labels'].cpu().tolist()
            for (x1, y1, x2, y2), sc, lb in zip(b, s, l):
                results.append({'image_id': iid, 'category_id': int(lb),
                                'bbox': [x1, y1, x2 - x1, y2 - y1], 'score': float(sc)})
        if i % 100 == 0:
            print(f'[infer] batch {i}/{len(dl)}  dets so far {len(results)}', flush=True)
json.dump(results, open(a.out, 'w'))
print(f'[infer] DONE wrote {len(results)} dets -> {a.out}')
