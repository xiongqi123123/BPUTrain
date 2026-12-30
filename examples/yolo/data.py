"""Images and boxes of PASCAL VOC, read straight from its tar files, and batches of them."""

import io
import mmap
import multiprocessing
import os
import tarfile
import xml.etree.ElementTree as ET
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from boxes import assign, places
from PIL import Image, ImageOps

CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant "
           "sheep sofa train tvmonitor").split()
GREY = 114


class VOC:
    """names: what to read, e.g. ["VOC2007/trainval", "VOC2012/trainval"]. Item i is the JPEG file, the boxes x, y, w, h in
    pixels, their classes, and which of them are difficult."""

    def __init__(self, tars, names):
        self.items, lists, notes, images = [], {}, {}, {}
        for path in tars:
            with open(path, "rb") as f, tarfile.open(path) as tar:
                data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
                for m in tar:
                    year, kind, *rest = m.name.split("/")[1:] + ["", ""]
                    part = data, m.offset_data, m.size
                    if kind == "JPEGImages" and m.isfile():
                        images[year, rest[0][:-4]] = part
                    elif kind == "Annotations" and m.isfile():
                        notes[year, rest[0][:-4]] = part
                    elif kind == "ImageSets" and rest[0] == "Main":
                        lists[f"{year}/{rest[1][:-4]}"] = part
        for name in names:
            for i in self._bytes(lists[name]).decode().split():
                key = name.split("/")[0], i
                self.items.append((images[key], *self._boxes(self._bytes(notes[key]))))

    @staticmethod
    def _bytes(part):
        data, start, size = part
        return data[start:start + size]

    @staticmethod
    def _boxes(xml):
        rows = []
        for o in ET.fromstring(xml).iter("object"):
            x0, y0, x1, y1 = (float(o.find("bndbox/" + k).text) for k in ("xmin", "ymin", "xmax", "ymax"))
            rows.append(((x0 + x1) / 2 - 1, (y0 + y1) / 2 - 1, x1 - x0, y1 - y0, CLASSES.index(o.find("name").text),
                         o.findtext("difficult") == "1"))
        rows = np.array(rows, np.float32).reshape(-1, 6)
        return rows[:, :4], rows[:, 4].astype(int), rows[:, 5] > 0

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image, *rest = self.items[i]
        return self._bytes(image), *rest


def paste(square, part, sample, side, point, at_end=(0, 0), rng=None):
    """Draws an image, its longer side this long, into the part (left, top, right, bottom) of the square, its left upper
    corner at the point, or its right and lower side if at_end is 1. With rng: half of the images mirrored. Returns its boxes
    and classes, and which are difficult."""
    jpeg, box, kind, difficult = sample
    image = Image.open(io.BytesIO(jpeg))
    size = [max(1, round(v * side / max(image.size))) for v in image.size]
    left, top = (int(p - e * s) for p, e, s in zip(point, at_end, size))
    x0, y0, x1, y1 = max(part[0], left), max(part[1], top), min(part[2], left + size[0]), min(part[3], top + size[1])
    if x1 <= x0 or y1 <= y0:
        return box[:0], kind[:0], difficult[:0]
    box = box * np.float32([size[0] / image.width, size[1] / image.height] * 2)
    image.draft("RGB", size)  # decodes only what this size needs
    x, y, right, bottom = x0 - left, y0 - top, x1 - left, y1 - top  # only this part of it is seen
    mirror = rng is not None and rng.random() < 0.5
    if mirror:
        x, right, box = size[0] - right, size[0] - x, box * np.float32([-1, 1, 1, 1]) + np.float32([size[0], 0, 0, 0])
    along, down = image.width / size[0], image.height / size[1]
    image = image.convert("RGB").resize((x1 - x0, y1 - y0), Image.BILINEAR, (x * along, y * down, right * along, bottom * down))
    square.paste(ImageOps.mirror(image) if mirror else image, (x0, y0))
    low = np.maximum(box[:, :2] - box[:, 2:] / 2 + np.float32([left, top]), np.float32([x0, y0]))
    high = np.minimum(box[:, :2] + box[:, 2:] / 2 + np.float32([left, top]), np.float32([x1, y1]))
    seen = (high - low).clip(0)
    keep = (seen.min(1) > 2) & (seen.prod(1) > 0.1 * box[:, 2:].prod(1))  # what is left of a box that was cut
    return np.concatenate([(low + high) / 2, seen], 1)[keep], kind[keep], difficult[keep]


def whole(sample, size):
    """The image in the middle of a grey square, and its boxes there."""
    square = Image.new("RGB", (size, size), (GREY,) * 3)
    rest = paste(square, (0, 0, size, size), sample, size, (size / 2, size / 2), (0.5, 0.5))
    return np.asarray(square), *rest


def moved(sample, size, rng):
    """The image, half to one and a half times as large as the square, at a random place in it, or a random part of it."""
    square, at = Image.new("RGB", (size, size), (GREY,) * 3), rng.random(2)
    rest = paste(square, (0, 0, size, size), sample, rng.uniform(0.5, 1.5) * size, at * size, at, rng)
    return np.asarray(square), *rest


def labels(boxes, kinds, at):
    """What the places learn from the images of a batch, see boxes.assign. There the last number becomes a weight, which
    makes a mean over the places of each map that learn a box, times the images."""
    y = np.stack([assign(b, k, at) for b, k in zip(boxes, kinds)])
    for i in range(3):
        here = at[:, 5] == i
        y[:, here, 5] *= len(y) / max(y[:, here, 5].sum(), 1)
    return y


class Batches:
    """Prepares batches in other processes, one in each and two in advance, in memory that they share with this one."""

    def __init__(self, data, size, batch, workers=None):
        workers = workers or min(max(os.cpu_count() - 2, 1), 16)
        self.data, self.size, self.batch, self.at, self.ahead = data, size, batch, places(size), workers + 2
        shapes = (batch, 3, size, size), (batch, len(self.at), 6)
        self.memory = [[np.frombuffer(multiprocessing.RawArray("f", int(np.prod(s))), np.float32).reshape(s) for s in shapes]
                       for _ in range(self.ahead + 2)]
        self.pool = ProcessPoolExecutor(workers, multiprocessing.get_context("fork"), _start, (self,))

    def __call__(self, order, seed=None):
        """order: rows of the numbers of the images of each batch. Yields x and y, valid until the ones after the next. With
        a seed: random sizes and places, see moved."""
        waiting = deque()
        for i, row in enumerate(order):
            waiting.append(self.pool.submit(_prepare, i % len(self.memory), row, None if seed is None else (seed, i)))
            if len(waiting) == self.ahead:
                yield self.memory[waiting.popleft().result()]
        while waiting:
            yield self.memory[waiting.popleft().result()]


def _start(batches):  # the process is a copy of the first one and has all of this already
    global me
    me = batches


def _prepare(slot, row, seed):
    x, y = me.memory[slot]
    if seed is None:
        done = [whole(me.data[i], me.size) for i in row]
    else:
        rng = np.random.default_rng(seed)
        done = [moved(me.data[i], me.size, rng) for i in row]
    images, boxes, kinds, difficult = zip(*done)
    np.multiply(np.stack(images).transpose(0, 3, 1, 2), np.float32(1 / 255), out=x)
    y[:] = labels([b[~d] for b, d in zip(boxes, difficult)], [k[~d] for k, d in zip(kinds, difficult)], me.at)
    return slot
