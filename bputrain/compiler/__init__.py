"""x86 side: turns a PyTorch model into a training package (see targets.py) whose steps run entirely on the BPU.

PyTorch traces forward + backward of the model, ops/ translates the trace for the BPU, optim/ provides the weight update
and build.py compiles both. The arguments have been checked by api.py.
"""

import functools
import json
import math
import os

import numpy as np
import torch
from hbdk4.compiler.ops import hbir
from torch import nn
from torch.func import functional_call, grad_and_value
from torch.fx.experimental.proxy_tensor import make_fx

from ..targets import FORMAT, TARGETS
from .build import build
from .ops import lift, lower
from .optim import Optimizer, apply

__all__ = ["Optimizer", "write_package"]

TARGET = "rdk-s600"  # the only board so far; the second one makes it an argument of bt.compile
ALIGN, WIDTH = 128, 2048  # f16 numbers: parameters start at multiples of ALIGN; the update sees rows of WIDTH


def write_package(model, reduction, optimizer, x, y, classes, out, jobs):
    """Compile training steps and prediction for model on batches shaped like x, y into directory out."""
    names, params = zip(*((n, p.detach()) for n, p in model.named_parameters()))
    target, batch = TARGETS[TARGET], list(x.shape)
    cores = math.gcd(len(x), target.cores)
    x, y = x[:len(x) // cores], nn.functional.one_hot(y[:len(y) // cores].long(), classes).float()

    def forward(ps, x):
        return functional_call(model, dict(zip(names, ps)), (x,))

    def backward(ps, x, y):  # gradient of the batch sum: a mean would push f16 into its subnormal range
        g, l = grad_and_value(lambda ps: nn.functional.cross_entropy(forward(ps, x), y, reduction="sum"))(ps)
        return [l, *g]

    fwd, bwd = make_fx(forward)(list(params), x), make_fx(backward)(list(params), x, y)
    scale = 1 / batch[0] if reduction == "mean" else 1.0
    sizes = [-(-p.numel() // ALIGN) * ALIGN for p in params]
    piece = [1, -(-(sum(sizes) + cores * ALIGN) // (cores * WIDTH)), WIDTH]  # one core's share of all parameters
    offsets, end = [], 0
    for size in sizes:
        # no parameter may start where the piece of a core does: the BPU library knows a mapped tensor by its address and
        # would take the mapping of that core for all of them, see Trainer in runtime.cc
        end += ALIGN if end and end % (piece[1] * WIDTH) == 0 else 0
        offsets.append(end)
        end += size

    def grad(x, y, *p):
        return tuple(lower(bwd, [*p, x, y]))

    def update(lr, *state):
        g, (p, r, *slots) = functools.reduce(hbir.add, state[:cores]), state[cores:]
        d, slots = optimizer.direction(g, slots)
        return (*apply(p, r, d, lr, scale if optimizer.scaled else 1.0), *slots, hbir.abs(lr))

    def predict(x, *p):
        return tuple(lower(fwd, [*p, x]))

    def hold(*arrays):
        return (hbir.concat([hbir.slice(a, begin=[0, 0, 0], end=[1, 1, ALIGN], step=[1, 1, 1]) for a in arrays], 1),)

    os.makedirs(out, exist_ok=True)
    data, weights = {"x": lift(x.shape)}, {f"p{i}": lift(p.shape) for i, p in enumerate(params)}
    kinds, each = ("p", "r", *optimizer.slots), range(cores)
    arrays = [k + i for k in kinds for i in "01"] + [f"g{c}" for c in each]
    for graph, inputs, outputs in (
        (grad, {**data, "y": lift(y.shape), **weights}, ["loss"] + [f"g{i}" for i in range(len(params))]),
        (update, {"lr": [1, 1, 1], **{f"core{c}": piece for c in each}, **{k: piece for k in kinds}},
         [k + "_n" for k in kinds] + ["done"]),
        (predict, {**data, **weights}, ["out"]),
        (hold, {k: [1, cores * piece[1], WIDTH] for k in arrays}, ["held"]),
    ):
        build(graph, inputs, outputs, os.path.join(out, graph.__name__ + ".hbm"), target, jobs)

    init = {}
    for i, p in enumerate(params):
        w = p.numpy().reshape(lift(p.shape))
        init[f"p{i}"] = w.astype(np.float16)
        init[f"r{i}"] = (w - init[f"p{i}"]).astype(np.float16)
    np.savez(os.path.join(out, "init.npz"), **init)
    meta = dict(format=FORMAT, target=TARGET, cores=cores, params=[[n, list(p.shape)] for n, p in zip(names, params)],
                offsets=offsets, slots=list(optimizer.slots), betas=optimizer.betas, x=batch, classes=classes,
                loss_scale=scale)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
