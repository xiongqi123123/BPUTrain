"""Boxes in numpy: which places of the network learn which box, and how good predicted boxes are. A box is x, y, w, h: its
center and its size, in pixels.

A place is one of 3 anchors in a cell of a map; the maps have cells of 8, 16 and 32 pixels. The places are in one row: map
after map, line after line, cell after cell."""

import numpy as np

STRIDES = 8, 16, 32
# width and height of the anchors of each map for images of 640 pixels, from the paper of YOLOv3
ANCHORS = ((10, 13), (16, 30), (33, 23)), ((30, 61), (62, 45), (59, 119)), ((116, 90), (156, 198), (373, 326))


def places(size):
    """For images of size x size pixels, one row for each place: x, y of the corner of its cell and width, height of its
    anchor, both in cells, the stride, and the number of its map."""
    rows = []
    for i, (stride, anchors) in enumerate(zip(STRIDES, ANCHORS)):
        n = size // stride
        y, x, a = (v.ravel() for v in np.meshgrid(range(n), range(n), range(3), indexing="ij"))
        anchor = np.array(anchors)[a] * size / 640 / stride
        rows.append(np.column_stack([x, y, anchor, np.full(len(x), stride), np.full(len(x), i)]))
    return np.concatenate(rows).astype(np.float32)


def assign(boxes, kinds, at):
    """What the places learn, one row for each: x, y from the corner of the cell and w, h, in cells, the class, and 1 for a
    place that learns a box, else 0. As in YOLOv5, these are the anchors that a box is less than 4 times as wide, high,
    narrow or low as, in the cell of its center and in the nearest cell beside and above or below it."""
    out = np.tile(np.float32([0.5, 0.5, 1, 1, 0, 0]), (len(at), 1))
    first = np.flatnonzero((at[:, :2] == 0).all(1))  # the places in the first cell of each map
    cells = np.sqrt(np.diff(first[::3], append=len(at)) / 3).repeat(3)[:, None]  # in a line of the map
    order = np.argsort(-boxes[:, 2] * boxes[:, 3])  # the smallest box last: it wins if several fit
    box = boxes[order, None] / at[first, 4:5]
    ratio = box[..., 2:] / at[first, 2:4]
    corner = np.floor(box[..., :2])
    beside = np.where(box[..., :2] - corner < 0.5, -1, 1)[:, :, None] * np.array([(0, 0), (1, 0), (0, 1)])
    cell = corner[:, :, None] + beside  # (boxes, places in first, 3 cells, x and y)
    fits = (np.maximum(ratio, 1 / ratio).max(-1) < 4)[..., None] & ((cell >= 0) & (cell < cells[:, None])).all(-1)
    which, place, _ = np.nonzero(fits)
    cell = cell[fits]
    box = box[which, place]
    place = first[place] + 3 * (cell[:, 1] * cells[place, 0] + cell[:, 0]).astype(int)
    out[place] = np.column_stack([box[:, :2] - cell, box[:, 2:], kinds[order][which], np.ones(len(which))])
    return out


def decode(out, at):
    """Boxes in pixels and the score of each class from what the network predicts for a batch: (images, places, 5 + classes)
    numbers from 0 to 1."""
    xy = (out[..., :2] * 2 - 0.5 + at[:, :2]) * at[:, 4:5]
    wh = (out[..., 2:4] * 2) ** 2 * at[:, 2:4] * at[:, 4:5]
    return np.concatenate([xy, wh], -1), out[..., 4:5] * out[..., 5:]


def iou(a, b):
    """Of each box in a with each in b."""
    (a0, a1), (b0, b1) = ((v[..., :2] - v[..., 2:] / 2, v[..., :2] + v[..., 2:] / 2) for v in (a[:, None], b[None]))
    both = (np.minimum(a1, b1) - np.maximum(a0, b0)).clip(0).prod(-1)
    return both / (a[:, None, 2:].prod(-1) + b[None, :, 2:].prod(-1) - both + 1e-9)


def suppress(boxes, scores, low=0.001, overlap=0.6, most=300):
    """Non-maximum suppression within each class. Returns boxes, scores and classes, the best first."""
    place, kind = np.nonzero(scores > low)
    order = np.argsort(-scores[place, kind], kind="stable")[:5000]
    place, kind = place[order], kind[order]
    box, score, keep = boxes[place], scores[place, kind], []
    apart = box + np.float32([1e4, 0, 0, 0]) * kind[:, None]  # boxes of different classes do not overlap
    left = np.arange(len(box))
    while len(left) and len(keep) < most:
        keep.append(left[0])
        left = left[1:][iou(apart[left[:1]], apart[left[1:]])[0] <= overlap]
    return box[keep], score[keep], kind[keep]


def average_precision(found, truth, classes, overlap=0.5):
    """mAP at this IoU, as VOC computes it since 2010. found: (boxes, scores, classes) of each image, truth: (boxes,
    classes, difficult) of each; difficult boxes count neither for nor against."""
    aps = []
    for c in range(classes):
        total, hits = 0, []  # score, 1 if right and 0 if wrong
        for (box, score, kind), (true, true_kind, difficult) in zip(found, truth):
            box, score, true, difficult = box[kind == c], score[kind == c], true[true_kind == c], difficult[true_kind == c]
            total += int((~difficult).sum())
            taken, table = np.zeros(len(true), bool), iou(box, true)
            for s, row in zip(score, table):  # the best first
                best = row.argmax() if len(row) else None
                if best is None or row[best] < overlap:
                    hits.append((s, 0))
                elif not difficult[best]:
                    hits.append((s, int(not taken[best])))
                    taken[best] = True
        if total:
            hits = np.array(sorted(hits, key=lambda h: -h[0])).reshape(-1, 2)[:, 1]
            right = hits.cumsum()
            recall, precision = right / total, right / np.arange(1, len(hits) + 1)
            precision = np.maximum.accumulate(precision[::-1])[::-1]
            aps.append((np.diff(recall, prepend=0) * precision).sum())
    return float(np.mean(aps))


if __name__ == "__main__":  # a check: a network that predicts just what it should learn finds every box
    rng, at = np.random.default_rng(0), places(320)
    out, truth = [], []
    for _ in range(20):
        wh = np.exp(rng.uniform(np.log(12), np.log(250), (4, 2)))
        box = np.concatenate([wh / 2 + rng.random((4, 2)) * (320 - wh), wh], 1).astype(np.float32)
        kind = rng.integers(20, size=4)
        y = assign(box, kind, at)
        assert ((y[:, :2] > -0.5) & (y[:, :2] < 1.5) & (y[:, 2:4] < 4 * at[:, 2:4]) | (y[:, 5:] == 0)).all()
        learned = np.concatenate([(y[:, :2] + 0.5) / 2, np.sqrt(y[:, 2:4] / at[:, 2:4]) / 2, y[:, 5:]], 1)
        out.append(np.concatenate([learned, np.eye(20)[y[:, 4].astype(int)]], 1))
        truth.append((box, kind, np.zeros(4, bool)))
    boxes, scores = decode(np.float32(out), at)
    found = [suppress(b, s) for b, s in zip(boxes, scores)]
    print("places:", len(at), " places that learn a box, for each box:", np.mean([o[:, 4].sum() for o in out]) / 4)
    print("mAP50 of perfect predictions:", average_precision(found, truth, 20))
    wrong = [(b + np.float32([200, 0, 0, 0]), s, k) for b, s, k in found]
    print("of boxes elsewhere:", average_precision(wrong, truth, 20))
