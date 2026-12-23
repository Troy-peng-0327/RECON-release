"""SAFit-g per Ying et al. §3.3 and §4.1. Input is normalized cxcywh."""
import torch


def safit_g(pred, gt, hw, *, pairwise=False):
    """Return similarity [..., N] or [..., N, M], weighting on the GT axis."""
    h, w = hw
    if h <= 0 or w <= 0 or pred.size(-1) != 4 or gt.size(-1) != 4:
        raise ValueError("Invalid image or box dimensions")
    if not pairwise and pred.shape != gt.shape:
        raise ValueError("One target per prediction required for aligned mode")
    if pred.dtype in (torch.float16, torch.bfloat16):
        pred = pred.float()
    gt = gt.to(dtype=pred.dtype)
    def split(boxes):
        x, y, bw, bh = boxes.unbind(-1)
        return (torch.stack((x*w, y*h), -1),
                torch.stack((bw*w, bh*h), -1).clamp_min(0))
    p, ps = split(pred)
    t, ts = split(gt)
    gt_area = ts.prod(-1)
    # The target scale is fixed supervision. Avoid sqrt'(0) on empty boxes.
    root = torch.where(gt_area > 0, gt_area.clamp_min(torch.finfo(gt_area.dtype).tiny).sqrt(), gt_area)
    a = torch.sigmoid(root / 32.0 - 1.0)
    if pairwise:
        p, ps, t, ts = p.unsqueeze(-2), ps.unsqueeze(-2), t.unsqueeze(-3), ts.unsqueeze(-3)
        a, gt_area = a.unsqueeze(-2), gt_area.unsqueeze(-2)
    dc = p - t
    dr = (ps - ts) * 0.5
    distance = torch.linalg.vector_norm(torch.cat((dc, dr), dim=-1), dim=-1)
    nwd = torch.exp(-distance / 32.0)
    half_sum = (ps + ts) * 0.5
    intersection = torch.minimum(torch.minimum(ps, ts), half_sum - dc.abs()).clamp_min(0).prod(-1)
    union = ps.prod(-1) + gt_area - intersection
    enclosure = torch.maximum(torch.maximum(ps, ts), half_sum + dc.abs()).prod(-1)
    tiny = 1e-12
    # Finite extension for boxes with zero union or zero enclosing area.
    giou = intersection / union.clamp_min(tiny) - (enclosure - union) / enclosure.clamp_min(tiny)
    return a * giou + (1 - a) * nwd
