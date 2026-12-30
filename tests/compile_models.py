"""x86 side of the step-2 check: compile models of different depth and width, and store what PyTorch float32 computes.

  PYTHONPATH=. python3 tests/compile_models.py <out dir> <model>|reject [threads]
  then on the board: PYTHONPATH=. python3 tests/check_models.py <out dir>/*
ref.npz: 8 batches, and from plain autograd + torch.optim: gradients and running statistics of the first step, then
losses and final weights of STEPS steps. Like the cores of the BPU, PyTorch normalizes every share of a batch on its own.
"""

import json
import os
import sys
import tempfile
from unittest import mock

import numpy as np
import torch
from torch import nn
from torch.utils._pytree import tree_leaves
from hbdk4.compiler import leap
from torch.utils._python_dispatch import TorchDispatchMode

import bputrain as bt
from bputrain.compiler.dropout import mask, words
from check_noise import draw

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../examples/resnet"))
from model import build as resnet

STEPS = 40
LR = {"SGD": 0.05, "Adam": 1e-3, "AdamW": 1e-3, "RMSprop": 1e-4}  # RMSprop starts with larger steps


def mlp(*sizes, bias=True):
    m = [l for a, b in zip(sizes, sizes[1:]) for l in (nn.Linear(a, b, bias=bias), nn.ReLU())]
    return nn.Sequential(*m[:-1])


def parts(m):  # groups of the parameters: the first does not change, vectors have no weight decay
    first, *rest = m.parameters()
    return [dict(params=[first], lr_scale=0), dict(params=[p for p in rest if p.dim() == 1], weight_decay=0, lr_scale=0.5),
            dict(params=[p for p in rest if p.dim() > 1])]


class Residual(nn.Module):  # not a plain chain: a skip connection, functional relu, flattened input
    def __init__(self):
        super().__init__()
        self.inp, self.mid, self.out = nn.Linear(100, 300), nn.Linear(300, 300), nn.Linear(300, 7)

    def forward(self, x):
        h = nn.functional.relu(self.inp(x.flatten(1)))
        return self.out(h + nn.functional.relu(self.mid(h)))


class Scalar(nn.Module):  # arithmetic with plain numbers
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(100, 200), nn.Linear(200, 5)

    def forward(self, x):
        return self.b(nn.functional.relu(self.a(x * 0.5 - 0.1)) * 1.5 + 0.25)


def cnn(channels, size, classes):
    m = [l for a, b in zip(channels, channels[1:]) for l in (nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))]
    return nn.Sequential(*m, nn.Flatten(), nn.Linear(channels[-1] * (size >> len(channels) - 1) ** 2, classes))


def pools():
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.AvgPool2d(3, 2, 1, count_include_pad=False),
        nn.ZeroPad2d((1, 2, 2, 1)), nn.Conv2d(16, 32, 3), nn.ReLU(), nn.AvgPool2d(3, 1), nn.ZeroPad2d(-1), nn.AvgPool2d(2),
        nn.Flatten(), nn.Linear(128, 10))


def maps():  # what layers.py says in other words
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1, padding_mode="reflect"), nn.PReLU(16), nn.MaxPool2d(2),
        nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(16, 32, 3, 2, 1, padding_mode="replicate"), nn.GLU(1),
        nn.Upsample(scale_factor=(1, 3), mode="bilinear"), nn.AdaptiveAvgPool2d((4, 6)), nn.AdaptiveMaxPool2d(2),
        nn.Flatten(), nn.Linear(64, 10))


def signal():  # the same for one dimension
    return nn.Sequential(
        nn.Conv1d(4, 16, 5, padding="same", padding_mode="circular"), nn.BatchNorm1d(16), nn.PReLU(), nn.AvgPool1d(2),
        nn.Conv1d(16, 32, 4, 2, 1, groups=2), nn.InstanceNorm1d(32, affine=True), nn.GLU(1), nn.MaxPool1d(3, 1, 1),
        nn.Upsample(scale_factor=2, mode="linear"), nn.AdaptiveAvgPool1d(4), nn.Flatten(), nn.Linear(64, 5))


class Kernels(nn.Module):  # other kernel sizes and paddings, no bias, a skip connection between images, a 4-D constant
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Conv2d(2, 8, 5, padding=2), nn.Conv2d(8, 8, 1, bias=False), nn.Conv2d(8, 6, (3, 2))
        self.pool, self.out = nn.MaxPool2d((2, 3)), nn.Linear(6 * 5 * 5, 5)

    def forward(self, x):
        h = nn.functional.relu(self.a(x - torch.tensor([0.1, 0.2]).reshape(1, 2, 1, 1)))
        return self.out(self.pool(nn.functional.relu(self.c(h + self.b(h)))).flatten(1))


def windows():  # what ResNet and MobileNet use: strides, overlapping pooling, dilation, groups, depthwise
    return nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
                         nn.Conv2d(16, 16, 3, padding=2, dilation=2, groups=4), nn.ReLU(),
                         nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.ReLU(), nn.Conv2d(16, 32, 1, stride=2), nn.ReLU(),
                         nn.Flatten(), nn.Linear(32 * 4 * 4, 10))


def norm():  # without scale and offset, too
    return nn.Sequential(nn.Linear(784, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 64, bias=False),
                         nn.BatchNorm1d(64, affine=False), nn.ReLU(), nn.Linear(64, 10))


class Csp(nn.Module):  # what YOLO uses: SiLU, split and concatenated channels, pooling without a stride, upsampling
    def __init__(self):
        super().__init__()
        layer = lambda a, b, stride=1: nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())
        self.a, self.b, self.c, self.d = layer(3, 16, 2), layer(8, 8), layer(24, 32, 2), layer(48, 32)
        self.pool, self.up = nn.MaxPool2d(5, 1, 2), nn.Upsample(scale_factor=2)
        self.out = nn.Linear(32, 10)

    def forward(self, x):
        p, q = self.a(x).chunk(2, 1)
        a = torch.cat([p, self.b(q) + q, q], 1)
        b, c = self.c(a).split([8, 24], 1)
        b = torch.cat([b, self.pool(b), c[:, :8]], 1)
        return self.out(self.d(torch.cat([self.up(b), a], 1)).mean((2, 3)))


class Functions(nn.Module):  # elementwise functions and conditions, as in the losses of detectors
    def __init__(self):
        super().__init__()
        self.inp, self.out = nn.Linear(100, 200), nn.Linear(500, 5, bias=False)  # it would go back and forth, not far

    def forward(self, x):
        a, b, c, d = self.inp(x).split(50, -1)
        return self.out(torch.cat([
            torch.exp(-(a**2)), a.sigmoid() * b, torch.atan(b * 2), a / (c * c + 1), torch.sqrt(c * c + 0.1), torch.minimum(c, d),
            torch.maximum(a, d).clamp(-0.5, 2), torch.where((b > 0) & (d < 0.5), d, b * 0.5), 1 / (d**2 + 1),
            (c >= a).float() * nn.functional.silu(d)], -1))


class Activations(nn.Module):  # each for some of the features
    ALL = (nn.Tanh(), nn.GELU(), nn.GELU("tanh"), nn.ELU(), nn.SELU(), nn.Mish(), nn.LeakyReLU(), nn.ReLU6(), nn.Hardtanh(),
           nn.Hardswish(), nn.Hardsigmoid(), torch.erf, torch.asinh, lambda x: x * x.sigmoid(),
           lambda x: torch.log(x * x + 0.1), lambda x: (x * x + 0.1) ** 0.7)

    def __init__(self):
        super().__init__()
        self.inp, self.out = nn.Linear(100, 512), nn.Linear(512, 5, bias=False)

    def forward(self, x):
        return self.out(torch.cat([f(v) for f, v in zip(self.ALL, self.inp(x).split(32, -1))], -1))


class Transformer(nn.Module):  # of a sequence of 12 vectors; the first layer normalizes before and the second after
    def __init__(self, dropout=0.0):
        super().__init__()
        self.inp, self.pos = nn.Linear(16, 32), nn.Parameter(torch.randn(1, 12, 32) * 0.02)
        self.layers = nn.Sequential(*(nn.TransformerEncoderLayer(32, 4, 64, dropout, f, batch_first=True, norm_first=first)
                                      for f, first in (("gelu", True), ("relu", False))))
        self.norm, self.out = nn.GroupNorm(4, 12), nn.Linear(32, 5)

    def forward(self, x):
        return self.out(self.norm(self.layers(self.inp(x) + self.pos)).mean(1))


def dropout():
    return nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ReLU(), nn.Dropout2d(0.2), nn.Flatten(), nn.Dropout(0.1),
                         nn.Linear(1024, 100), nn.ReLU(), nn.Dropout(), nn.Linear(100, 10))


class Words(nn.Module):  # sequences of ids, 0 where they have ended
    words = 3000

    def __init__(self):
        super().__init__()
        self.inp, self.pos = nn.Embedding(3000, 32, padding_idx=0), nn.Embedding(12, 32)
        self.layer, self.out = nn.TransformerEncoderLayer(32, 4, 64, 0.0, batch_first=True), nn.Linear(32, 5)

    def forward(self, x):
        y = self.layer(self.inp(x) + self.pos(torch.arange(12)), src_key_padding_mask=x == 0)
        return self.out(y.masked_fill((x == 0)[..., None], 0).sum(1) / 12)


class Shapes(nn.Module):  # what moves elements around, also in 5 dimensions
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Conv2d(3, 12, 3, padding=1), nn.Conv2d(48, 24, 1)
        self.out = nn.Linear(8, 10)

    def forward(self, x):
        h = nn.functional.relu(self.a(x))
        h = torch.cat([h[..., i::2, j::2] for i in (0, 1) for j in (0, 1)], 1)
        h = self.b(h)  # (N, 24, 8, 8)
        p = h.view(-1, 3, 8, 8, 8).permute(0, 1, 3, 4, 2).reshape(-1, 192, 8)
        q = h.flatten(2).transpose(1, 2).reshape(-1, 192, 8)
        a, b = torch.stack([p, q], 1).unbind(1)
        return self.out(nn.functional.relu(a + 0.5 * b.sigmoid() * h[:, 1:2, 3, :]).mean(1))


class Boxes(nn.Module):  # 16 boxes for a sample: center, size, whether there is an object, and which of 3 kinds
    def __init__(self):
        super().__init__()
        self.net = mlp(100, 256, 16 * 8)

    def forward(self, x):
        return self.net(x).view(-1, 16, 8)

    @staticmethod
    def labels(x):  # box, kind and weight of the objects, 0 where there is none
        a = (x @ torch.randn(100, 16 * 6)).view(*x.shape[:2], 16, 6) / 4
        weight = (a[..., 5] > 0.5) / (a[..., 5] > 0.5).sum((1, 2), keepdim=True)
        box = torch.cat([a[..., :2].sigmoid(), a[..., 2:4].sigmoid() + 0.2], -1)
        return [box, (a[..., 4] * 2).round().clamp(-1, 1) + 1, weight]

    @staticmethod
    def loss(out, y):
        box, kind, weight = y
        center, size = out[..., :2].sigmoid(), 2 * out[..., 2:4].sigmoid()
        low = torch.maximum(center - size / 2, box[..., :2] - box[..., 2:] / 2)
        high = torch.minimum(center + size / 2, box[..., :2] + box[..., 2:] / 2)
        w, h = (high - low).clamp(min=0).unbind(-1)
        both = w * h
        iou = both / (size[..., 0] * size[..., 1] + box[..., 2] * box[..., 3] - both + 1e-3)
        bce = nn.functional.binary_cross_entropy_with_logits
        there = bce(out[..., 4], iou.detach() * (weight > 0), reduction="sum") / (64 * 16)
        kinds = bce(out[..., 5:], (kind[..., None] == torch.arange(3)).float(), reduction="none").sum(-1)
        return ((1 - iou) * weight).sum() + there + 0.5 * (kinds * weight).sum()


class Scales(nn.Module):  # maps of two sizes in training; in evaluation their numbers in one list, means, and part of a map
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Conv2d(3, 16, 3, 2, 1), nn.Conv2d(16, 32, 3, 2, 1)
        self.small, self.large = nn.Conv2d(16, 4, 1), nn.Conv2d(32, 4, 1)

    def forward(self, x):
        a = nn.functional.silu(self.a(x))
        maps = [self.small(a), self.large(nn.functional.silu(self.b(a)))]
        if self.training:
            return maps
        rows = torch.cat([m.flatten(2).transpose(1, 2) for m in maps], 1)
        return rows.sigmoid() * 2, rows.mean(1), maps[0][:, :, :6]  # the last one with 4 channels, 6 lines and 8 columns

    @staticmethod
    def labels(x):
        return nn.functional.avg_pool2d(x.flatten(0, 1), 2)[:, [0, 1, 2, 0]].view(*x.shape[:2], 4, 8, 8)

    @staticmethod
    def loss(out, y):
        small, large = out
        mse = nn.MSELoss(reduction="sum")
        return mse(small, y) / (64 * 64) + mse(large, y[..., ::2, ::2]) / (64 * 16)


def late():  # late in training: sure of class 0, and check makes that the right answer, so all gradients are tiny
    m = mlp(784, 256, 10)
    m[-1].bias.data[0] = 7
    return m


MODELS = {  # model, input shape, batch, classes, momentum of SGD or an optimizer and its arguments (lr: instead of LR)
    "mnist": (lambda: mlp(784, 1024, 1024, 10), (784,), 512, 10, 0.9),
    "small": (lambda: mlp(784, 256, 10), (784,), 128, 10, 0.9),
    "deep": (lambda: mlp(784, 512, 512, 512, 512, 10), (784,), 256, 10, 0.9),
    "nobias": (lambda: mlp(784, 512, 10, bias=False), (784,), 512, 10, 0.0),
    "residual": (Residual, (10, 10), 50, 7, 0.9),  # a batch for two cores
    "scalar": (Scalar, (100,), 63, 5, 0.9),  # for one core
    "adam": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("Adam", {})),
    "adaml2": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("Adam", dict(weight_decay=0.01))),
    "adamw": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("AdamW", dict(weight_decay=10.0))),
    "weights": (lambda: mlp(784, 256, 10), (784,), 128, 10, 0.9,  # a mean over what counts
                nn.CrossEntropyLoss(torch.linspace(0.5, 2, 10), ignore_index=-1, label_smoothing=0.1)),
    "smoothing": (lambda: mlp(784, 256, 10), (784,), 32, 10, 0.9,  # a sum, with weights as small as those of a mean
                  nn.CrossEntropyLoss(torch.linspace(2, 0.5, 10) / 32, label_smoothing=0.2, reduction="sum")),
    "groups": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("SGD", dict(momentum=0.9, weight_decay=5e-3, params=parts))),
    "scaled": (lambda: mlp(784, 256, 10), (784,), 128, 10,  # one lr_scale for all
               ("RMSprop", dict(weight_decay=1e-3, params=lambda m: [dict(params=list(m.parameters()), lr_scale=0.25)]))),
    "clipped": (lambda: resnet((16, 32), 1), (3, 16, 16), 64, 10,  # batch normalization and groups too
                ("SGD", dict(momentum=0.9, weight_decay=5e-3, params=parts, clip=0.3))),
    "unclipped": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("AdamW", dict(weight_decay=0.05, clip=1e4, plain=True))),
    "groupsw": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("AdamW", dict(weight_decay=0.05, params=parts))),
    "nesterov": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("SGD", dict(momentum=0.9, nesterov=True, weight_decay=5e-3))),
    "rmsprop": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("RMSprop", {})),
    "rmsmom": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("RMSprop", dict(alpha=0.9, momentum=0.9, weight_decay=0.01))),
    "late": (late, (784,), 128, 10, 0.9),
    "conv": (lambda: cnn((1, 8, 16), 16, 10), (1, 16, 16), 32, 10, 0.9),
    "kernels": (Kernels, (2, 12, 16), 32, 5, 0.9),
    "windows": (windows, (3, 32, 32), 32, 10, 0.9),
    "pools": (pools, (3, 16, 16), 32, 10, 0.9),
    "maps": (maps, (3, 16, 16), 32, 10, 0.9),
    "signal": (signal, (4, 64), 64, 5, 0.9),
    "cnn": (lambda: cnn((3, 32, 64, 128), 32, 10), (3, 32, 32), 64, 10, 0.9),
    "large": (lambda: cnn((1, 8, 16), 136, 10), (1, 136, 136), 8, 10, ("SGD", dict(momentum=0.9, lr=0.003))),  # > 128 * 128 pixels
    "norm": (norm, (784,), 128, 10, 0.9),
    "resnet": (lambda: resnet((16, 32), 1), (3, 16, 16), 64, 10,
               ("SGD", dict(momentum=0.9, weight_decay=5e-3))),
    # at LR the smallest change grows until step 40: 0.1% of noise on the first weights moves the loss of PyTorch by 0.08
    "csp": (Csp, (3, 16, 16), 64, 10, ("SGD", dict(momentum=0.9, lr=0.01))),
    "functions": (Functions, (100,), 64, 5, 0.9),
    "activations": (Activations, (100,), 64, 5, 0.9),
    "transformer": (Transformer, (12, 16), 64, 5, ("SGD", dict(momentum=0.9))),
    "bert": (lambda: Transformer(0.1), (12, 16), 36, 5, ("AdamW", {})),
    "dropout": (dropout, (3, 16, 16), 30, 10, 0.9),  # for two cores
    "words": (Words, (12,), 64, 5, ("SGD", dict(momentum=0.9))),
    "shapes": (Shapes, (3, 16, 16), 32, 10, 0.9),
    "boxes": (Boxes, (100,), 64, None, 0.9),  # None: labels and loss of its own, the labels a list of 3
    "scales": (Scales, (3, 16, 16), 64, None, 0.9),
    "tiny": (lambda: resnet((16,), 1), (3, 16, 16), 64, 10, 0.9),  # as many channels as samples per core: broke hbdk4 once
}


class Masks(TorchDispatchMode):  # PyTorch gets the random masks of the board for Trainer(seed=0)
    def __init__(self, step, core):
        super().__init__()
        self.at, self.part = (0, step, core), 0

    def __torch_dispatch__(self, f, types, args=(), kwargs=None):
        if f is not torch.ops.aten.bernoulli_.float:
            return f(*args, **(kwargs or {}))
        x, keep = (*args, 0.5)[:2]  # PyTorch leaves out what is the default
        noise = torch.from_numpy(draw(*self.at, self.part, words(x.shape), keep))
        self.part += 1
        return x.copy_(mask(noise[None, None], 0, x.shape))


def step(model, loss, x, y, cores, count):
    """Loss and gradients of a batch; running statistics get the average of what the shares of the cores make them."""
    old, new, total = [b.clone() for b in model.buffers()], [], 0
    for core, part in enumerate(torch.arange(len(x)).chunk(cores)):
        for buffer, v in zip(model.buffers(), old):
            buffer.copy_(v)
        with Masks(count, core):
            value = loss(model(x[part]), [v[part] for v in y] if isinstance(y, list) else y[part])
        value.backward()
        new.append([b.clone() for b in model.buffers()])
        total += value.item()
    for buffer, *v in zip(model.buffers(), *new):
        buffer.copy_(torch.stack(v).double().mean(0))
    return total


def check(name, out, jobs):
    make, shape, batch, classes, opt, *ce = MODELS[name]
    kind, args = ("SGD", dict(momentum=opt)) if isinstance(opt, float) else (opt[0], dict(opt[1]))
    lr, split = args.pop("lr", LR[kind]), args.pop("params", None)
    clip, plain = args.pop("clip", None), args.pop("plain", False)  # plain: also a package without clipping, in d/plain
    torch.manual_seed(0)
    model, d = make(), os.path.join(out, name)
    x = (torch.rand(8, batch, *shape) * (torch.rand(8, batch, *shape) < 0.2)).half().float()
    if hasattr(model, "words"):  # often the same ones, as in a language
        x = (model.words ** torch.rand(8, batch, *shape)).long() * (torch.arange(shape[0]) < torch.randint(2, 13, (8, batch, 1)))
    y = (x.flatten(2).float() @ torch.randn(int(np.prod(shape)), classes or 1)).argmax(-1)  # learnable labels
    if name == "late":
        y[:] = 0
    loss, more, total = nn.CrossEntropyLoss(), {}, lambda out, y: nn.functional.cross_entropy(out, y, reduction="sum") / batch
    if classes is None:
        y, loss, more, total = model.labels(x), model.loss, dict(loss_scale=64), model.loss
    totals = [total] * 8
    if ce:  # PyTorch's loss of each batch, as a sum over the shares of the cores
        (loss,), w = ce, ce[0].weight if ce[0].weight is not None else torch.ones(classes)
        if loss.ignore_index != -100:
            y[:, ::5] = loss.ignore_index
        part = lambda out, y: nn.functional.cross_entropy(out, y, loss.weight, ignore_index=loss.ignore_index,
                                                          label_smoothing=loss.label_smoothing, reduction="sum")
        counted = (w[y.clamp(0, classes - 1)] * (y != loss.ignore_index)).sum(1) if loss.reduction == "mean" else [1] * 8
        more = {} if loss.reduction == "mean" else dict(loss_scale=batch)  # for gradients as large as those of a sum
        totals = [lambda out, y, n=n: part(out, y) / n for n in counted]
    pick = lambda i: [v[i] for v in y] if isinstance(y, list) else y[i]
    groups = split(model) if split else None
    bt.compile(model, loss=loss, optimizer=getattr(bt, kind)(groups, **args), example=(x[0], pick(0)), out=d, jobs=jobs,
               clip_grad_norm=clip, **more)
    if plain:
        bt.compile(model, loss, getattr(bt, kind)(groups, **args), (x[0], pick(0)), os.path.join(d, "plain"), jobs, **more)

    decays = {id(p): g.get("weight_decay", args.get("weight_decay", 0.0)) for g in groups or () for p in g["params"]}
    wd = [0.0 if kind == "AdamW" else decays.get(id(p), args.get("weight_decay", 0.0)) for p in model.parameters()]
    still = {id(p) for g in groups or () if g.get("lr_scale") == 0 for p in g["params"]}
    ref = dict(x=x.numpy().astype(np.float16) if x.is_floating_point() else x.numpy(), lr=lr, wd=wd)
    ref |= {"frozen": [j for j, p in enumerate(model.parameters()) if id(p) in still]} if still else {}
    ref |= {f"y{i}": v.numpy() for i, v in enumerate(y if isinstance(y, list) else [y])}
    ref |= {f"out{i}": v.detach().numpy() for i, v in enumerate(tree_leaves(model.eval()(x[0])))}
    model.train()
    with open(os.path.join(d, "meta.json")) as f:
        cores = json.load(f)["cores"]
    tensors = [dict(g, lr=lr * g.pop("lr_scale", 1)) for g in map(dict, groups)] if groups else model.parameters()
    losses, norms, opt = [], [], getattr(torch.optim, kind)(tensors, lr, **args)
    for i in range(STEPS):
        opt.zero_grad()
        losses.append(step(model, totals[i % 8], x[i % 8], pick(i % 8), cores, i + 1))
        if i == 0:
            ref |= {f"g{j}": p.grad.numpy().copy() for j, p in enumerate(model.parameters())}
            ref |= {k: b.numpy().copy() for k, b in model.named_buffers()}
        if clip:
            norms.append(nn.utils.clip_grad_norm_(model.parameters(), clip).item())
        opt.step()
    if clip:
        ref["norms"] = norms
        print(f"   {name}: gradients clipped in {sum(n > clip for n in norms)} of {STEPS} steps")
    ref |= {f"w{j}": p.detach().numpy() for j, p in enumerate(model.parameters())}
    np.savez_compressed(os.path.join(d, "ref.npz"), losses=losses, **ref)
    print(f"OK {name}: torch loss {losses[0]:.4f} -> {losses[-1]:.4f}")


class Idle(nn.Linear):  # does not use its bias
    def forward(self, x):
        return x @ self.weight.t()


class Next(nn.Module):  # other ids than x
    def forward(self, x):
        return x + 1


def mean_of_some(out, y):  # looks like a sum for labels of 0
    return ((out - y) ** 2 * (y > 0)).sum() / (y > 0).sum().clamp(min=1)


class Power(nn.Linear):
    def forward(self, x):
        return super().forward(x) ** 12


class Noise(nn.Linear):
    def forward(self, x):
        return super().forward(x + torch.randn_like(x))


class Average(nn.Linear):  # subtracts a running mean of its own
    def __init__(self, a, b, inplace, buffer=True):
        super().__init__(a, b)
        self.mean = nn.Buffer(torch.zeros(a)) if buffer else torch.zeros(a)
        self.inplace = inplace

    def forward(self, x):
        if self.training and self.inplace:
            self.mean.mul_(0.9).add_(x.detach().mean(0) * 0.1)
        elif self.training:
            self.mean = self.mean * 0.9 + x.detach().mean(0) * 0.1
        return super().forward(x - self.mean)


def reject():
    """What the BPU cannot train must fail before the long compile, and name the reason."""
    x, y = torch.rand(8, 16), torch.randint(0, 4, (8,))
    frozen = mlp(16, 16, 4)
    frozen[0].weight.requires_grad_(False)
    ce, numbers = nn.CrossEntropyLoss(), torch.rand(8, 4)
    own = nn.BCEWithLogitsLoss(reduction="sum")
    own.weight = nn.Parameter(torch.ones(4))
    m = mlp(16, 16, 4)
    for want, make in (("nesterov needs", lambda: bt.SGD(nesterov=True)),
                       ("give the parameters", lambda: bt.SGD(0.9)),
                       ("give lr_scale", lambda: bt.SGD([dict(params=m[0].parameters(), lr=0.1)])),
                       ("momentum in a group", lambda: bt.SGD([dict(params=m.parameters(), momentum=0.5)])),
                       ("parameters in no group", lambda: bt.compile(m, ce, bt.SGD(m[0].parameters()), (x, y), "/tmp/r")),
                       ("above 0", lambda: bt.compile(m, ce, bt.SGD(), (x, y), "/tmp/r", clip_grad_norm=0)),
                       ("in two groups", lambda: bt.compile(m, ce, bt.SGD([dict(params=m.parameters()),
                                                                           dict(params=m[0].weight)]), (x, y), "/tmp/r"))):
        try:
            make()
        except (TypeError, ValueError, RuntimeError) as e:
            assert want in str(e), e
            print(f"OK rejected: {e}")
        else:
            raise AssertionError(f"{want} was accepted")

    def update(**opt):  # the update graph that compile makes
        seen = {}

        def build_all(tasks, *_):
            for graph, inputs, *_ in tasks:
                seen[graph.__name__] = str(leap.leap_export(
                    graph, *(leap.TensorType(s, leap.float16) for s in inputs.values()), name="m").module.module)

        with mock.patch("bputrain.compiler.build_all", build_all):
            bt.compile(m, ce, bt.SGD(**opt), (x, y), "/tmp/r")
        return seen["update"]

    split = lambda w: [dict(params=[m[0].weight], weight_decay=w), dict(params=[m[0].bias, *m[2].parameters()])]
    for number in np.float32(5e-4), torch.tensor(5e-4):  # not a float, but still a number
        assert update(weight_decay=number) == update(weight_decay=5e-4), number
        assert update(params=split(number)) == update(params=split(5e-4)), number
    print("OK weight_decay of numpy and torch: the same update graphs as with a float")
    for want, model, loss, x, *other in (
        ("2 or 4 dimensions", nn.Sequential(nn.Unflatten(1, (2, 2, 2, 2)), nn.BatchNorm3d(2), nn.Flatten(),
                                            nn.Linear(16, 4)), ce, x),
        ("convolution", nn.Sequential(nn.Unflatten(1, (1, 2, 2, 4)), nn.Conv3d(1, 1, 1), nn.Flatten(), nn.Linear(16, 4)), ce,
         x),
        ("from [4, 4] to [3, 3]", nn.Sequential(nn.AdaptiveAvgPool2d(3), nn.Flatten(), nn.Linear(9, 4)), ce,
         x.reshape(8, 1, 4, 4)),
        ("align_corners=True", nn.Sequential(nn.UpsamplingBilinear2d(scale_factor=2), nn.Flatten(), nn.Linear(64, 4)), ce,
         x.reshape(8, 1, 4, 4)),
        ("scale factors [2.05", nn.Sequential(nn.Upsample(scale_factor=2.05, mode="bilinear"), nn.Flatten(),
                                              nn.Linear(64, 4)), ce, x.reshape(8, 1, 4, 4)),  # 4 to 8, sampled at 1 / 2.05
        ("transposed", nn.Sequential(nn.ConvTranspose2d(1, 1, 1), nn.Flatten(), nn.Linear(16, 4)), ce,
         x.reshape(8, 1, 4, 4)),
        ("ceil_mode", nn.Sequential(nn.MaxPool2d(3, 1, ceil_mode=True), nn.Flatten(), nn.Linear(4, 4)), ce,
         x.reshape(8, 1, 4, 4)),
        ("x ** 12", Power(16, 4), ce, x),
        ("elu.default with (1000000.0", nn.Sequential(nn.Linear(16, 4), nn.ELU(1e6)), ce, x),
        ("same dtype", Idle(16, 4), ce, x.long()),
        ("aten.add.Tensor of integers", nn.Sequential(Next(), nn.Embedding(9, 4), nn.Flatten(), nn.Linear(64, 4)), ce, x.long()),
        ("scale_grad_by_freq", nn.Sequential(nn.Embedding(9, 4, scale_grad_by_freq=True), nn.Flatten(), nn.Linear(64, 4)), ce,
         x.long()),
        ("randn_like", Noise(16, 4), ce, x),
        ("mean: the model changes this tensor", Average(16, 4, False), ce, x),
        ("mean: the model changes this tensor", Average(16, 4, False, buffer=False), ce, x),
        ("mutate a captured Tensor", Average(16, 4, True), ce, x),
        ("does not depend on: ['bias']", Idle(16, 4), ce, x),
        ("0.weight", frozen, ce, x),
        ("native::MaxPool", nn.Sequential(nn.MaxPool2d(2, 1, dilation=2), nn.Flatten(), nn.Linear(4, 4)), ce,  # on the CPU
         x.reshape(8, 1, 4, 4)),
        ("sum over the samples", mlp(16, 16, 4), nn.MSELoss(), x, numbers),
        ("sum over the samples", mlp(16, 16, 4), mean_of_some, x, numbers * 0),
        ("one number", mlp(16, 16, 4), nn.MSELoss(reduction="none"), x, numbers),
        ("parameters of its own", mlp(16, 16, 4), own, x, numbers),
        ("dimension of each being the batch", nn.Sequential(mlp(16, 16, 4), nn.Flatten(0)), nn.MSELoss(reduction="sum"), x,
         numbers),
        ("reduction='none'", mlp(16, 16, 4), nn.CrossEntropyLoss(reduction="none"), x),
        ("16384 times", mlp(16, 16, 4), nn.CrossEntropyLoss(torch.tensor([1, 1e-5, 0, 1])), x),
    ):
        try:
            bt.compile(model, loss=loss, optimizer=bt.SGD(), example=(x, *(other or [y])), out="/tmp/reject")
        except (RuntimeError, ValueError) as e:  # NotImplementedError is a RuntimeError
            assert want in str(e), e
            print(f"OK rejected: {e}")
        else:
            raise AssertionError(f"{want} was accepted")

    with tempfile.TemporaryDirectory() as d:
        products(os.path.join(d, "good.hbm"), 1, 64)
        try:
            products(os.path.join(d, "bad.hbm"), 2, 16385)
        except RuntimeError as e:
            assert os.listdir(d) == ["good.hbm"], "there is an HBM in spite of the error"
            print(f"OK rejected: what hbdk4 cannot convert, after another graph that it can: {e}")
        else:
            raise AssertionError("an error of hbdk4 was lost")


def products(path, count, length):
    """Compiles this many matrix products at once. If there are several, hbdk4 takes rows of up to 16384 numbers."""
    from bputrain import compiler
    from bputrain.compiler.build import build
    from bputrain.compiler.ops.mac import product, quantize
    from bputrain.targets import TARGETS

    build(lambda a, b: (product(quantize(a), quantize(b)),), dict.fromkeys("ab", [count, 16, length]), ["out"], path,
          TARGETS[compiler.TARGET], 4)


if __name__ == "__main__":
    reject() if sys.argv[2] == "reject" else check(sys.argv[2], sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
