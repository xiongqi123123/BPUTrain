"""The loss: CIoU for the boxes, binary cross entropy for whether there is an object and for its class."""

import math

import torch
from torch import nn

BOX, OBJECT, CLASS = 0.05, 1.0, 0.5 / 80  # the weights of YOLOv5
MAPS = 4.0, 1.0, 0.4  # of the objects in each map
EPS = 1e-3


def ciou(a, b):
    """IoU of the boxes x, y, w, h, and the same less the penalties for the distance of the centers and for the shape."""
    ax, ay, aw, ah = a.unbind(-1)
    bx, by, bw, bh = b.unbind(-1)
    left, right = torch.minimum(ax - aw / 2, bx - bw / 2), torch.maximum(ax + aw / 2, bx + bw / 2)
    top, bottom = torch.minimum(ay - ah / 2, by - bh / 2), torch.maximum(ay + ah / 2, by + bh / 2)
    w, h = right - left, bottom - top  # of the box around both
    both = (aw + bw - w).clamp(min=0) * (ah + bh - h).clamp(min=0)
    iou = both / (aw * ah + bw * bh - both + EPS)
    apart = ((ax - bx) ** 2 + (ay - by) ** 2) / (w * w + h * h + EPS)
    # atan(bw / bh) - atan(aw / ah), without the ratio of a flat box, whose square f16 cannot hold
    angle = torch.atan((bw * ah - aw * bh) / (bw * aw + bh * ah + EPS))
    shape = 4 / math.pi**2 * angle**2
    return iou, iou - apart - shape * (shape / (1 - iou + shape + EPS)).detach()


class Loss(nn.Module):
    """at: boxes.places(size). The labels are those of data.labels. The sum over the images of the batch."""

    def __init__(self, at, classes):
        super().__init__()
        cells = torch.tensor([(at[:, 5] == i).sum() for i in range(3)])
        kind = torch.tensor(at[:, 5]).long()
        self.register_buffer("anchor", torch.tensor(at[:, 2:4]))
        self.register_buffer("each", (torch.tensor(MAPS) / cells)[kind])
        self.classes = classes

    def forward(self, out, y):
        bce = nn.functional.binary_cross_entropy_with_logits
        xy, wh, seen, kinds = out.split((2, 2, 1, self.classes), -1)
        box, kind, weight = y.split((4, 1, 1), -1)
        weight = weight[..., 0]
        iou, close = ciou(torch.cat([xy.sigmoid() * 2 - 0.5, (wh.sigmoid() * 2) ** 2 * self.anchor], -1), box)
        there = bce(seen[..., 0], iou.detach() * (weight > 0), reduction="none") * self.each
        which = bce(kinds, (kind == torch.arange(self.classes, device=kind.device)).float(), reduction="none").sum(-1) * weight
        return BOX * ((1 - close) * weight).sum() + OBJECT * there.sum() + CLASS * which.sum()
