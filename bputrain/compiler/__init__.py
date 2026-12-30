"""x86 side: turns a PyTorch model into a training package (see targets.py) whose steps run entirely on the BPU.

trace.py records forward + backward of the model, ops/ translates the record for the BPU, optim/ provides the weight update
and build.py compiles both. The arguments have been checked by api.py.
"""

import functools
import json
import math
import os

import numpy as np
from hbdk4.compiler.ops import hbir

from ..targets import FORMAT, TARGETS
from .build import build
from .ops import lift, lower, nchw, nhwc, stored
from .ops.base import const
from .ops.math import f32
from .ops.norm import variance
from .optim import Optimizer, apply, carry
from .trace import cross_entropy, norms, trace

__all__ = ["Optimizer", "cross_entropy", "write_package"]

TARGET = "rdk-s600"  # the only board so far; the second one makes it an argument of bt.compile
ALIGN, WIDTH = 128, 2048  # f16 numbers: parameters start at multiples of ALIGN; the update sees rows of WIDTH


def layout(shapes, cores):
    """Tensors in one row, for all cores to work on: where each starts, and the shape of the piece of one core."""
    sizes = [-(-math.prod(s) // ALIGN) * ALIGN for s in shapes]
    piece = [1, -(-(sum(sizes) + cores * ALIGN) // (cores * WIDTH)), WIDTH]
    offsets, end = [], 0
    for size in sizes:
        # no tensor may start where the piece of a core does: the BPU library knows a mapped tensor by its address and
        # would take the mapping of that core for all of them, see Trainer in runtime.cc
        end += ALIGN if end and end % (piece[1] * WIDTH) == 0 else 0
        offsets.append(end)
        end += size
    return offsets, piece


def write_package(model, loss, scale, optimizer, x, ys, out, jobs, outs, **extra):
    """Compile training steps and prediction for model on batches shaped like x and the labels ys into directory out.
    loss(output, ys) is a sum over the batch, scale * loss what the user wants to minimize; outs: shapes that the model
    returns in evaluation; extra: only for meta.json."""
    target, batch = TARGETS[TARGET], list(x.shape)
    cores = math.gcd(len(x), target.cores)
    labels = [list(y.shape) for y in ys]
    x, *ys = (v[:batch[0] // cores] for v in (x, *ys))
    params, keep = {n: p.detach() for n, p in model.named_parameters()}, norms(model)
    stats = {f"{n}.{k}": model.get_buffer(f"{n}.{k}").clone() for n in keep for k in ("running_mean", "running_var")}
    counters = {f"{n}.num_batches_tracked": int(m.num_batches_tracked) for n, m in keep.items()}
    bwd, fwd, counts = trace(model, loss, x, ys)
    offsets, piece = layout([p.shape for p in params.values()], cores)
    more, small = layout([s.shape for s in stats.values()], cores)
    weights = {f"p{i}": stored(p.shape) for i, p in enumerate(params.values())}
    running = {f"b{i}": lift(s.shape) for i, s in enumerate(stats.values(), len(params))}
    kinds, each = {k: piece for k in ("p", "r", *optimizer.slots)}, range(cores)
    if stats:
        kinds |= {"b": small, "e": small}
    momentum = next((m.momentum for m in keep.values()), None)

    def grad(x, *rest):
        loss, *rest = lower(bwd, [*rest[len(ys):], *map(nhwc, (x, *rest[:len(ys)]))])
        if idle := [n for n, g in zip(params, rest) if isinstance(g, np.ndarray)]:
            raise NotImplementedError(f"parameters that the loss does not depend on: {idle}")
        batch = rest[len(params):]
        for i, name in enumerate(keep):  # mean, 1 / sqrt(variance + eps)
            batch[2 * i + 1] = variance(batch[2 * i + 1], keep[name].eps, counts[name])
        return f32(loss), *rest[:len(params)], *batch

    def update(lr, *state):
        def total():
            return functools.reduce(hbir.add, [state.pop(0) for _ in each])

        state = list(state)
        g, t = total(), total() if stats else None
        p, r, *slots = [state.pop(0) for _ in range(2 + len(optimizer.slots))]
        d, slots = optimizer.direction(g, slots, p, scale)
        new = [*apply(p, r, d, lr, optimizer.factor(scale)), *slots]
        if stats:
            b, e = state
            step = hbir.mul(hbir.sub(hbir.mul(t, const(1 / cores)), b), const(momentum))
            new += carry(b, hbir.add(e, step))
        return *new, hbir.abs(lr)

    def predict(x, *state):
        return tuple(map(nchw, lower(fwd, [*state, nhwc(x)])))

    def hold(*arrays):
        return (hbir.concat([hbir.slice(a, begin=[0, 0, 0], end=[1, 1, ALIGN], step=[1, 1, 1]) for a in arrays], 1),)

    os.makedirs(out, exist_ok=True)
    data = {"x": lift(x.shape)}
    sums = {"g": piece, "t": small} if stats else {"g": piece}
    whole = {**{k + i: s for k, s in kinds.items() for i in "01"}, **{f"{k}{c}": s for k, s in sums.items() for c in each}}
    for graph, inputs, outputs in (
        (grad, {**data, **{f"y{i}": lift(y.shape) for i, y in enumerate(ys)}, **weights},
         ["loss", *(f"g{n[1:]}" for n in weights), *(f"t{n[1:]}" for n in running)]),
        (update, {"lr": [1, 1, 1], **{f"{k}core{c}": s for k, s in sums.items() for c in each}, **kinds},
         [k + "_n" for k in kinds] + ["done"]),
        (predict, {**data, **weights, **running}, [f"out{i}" for i in range(len(outs))]),
        (hold, {k: [1, cores * rows, width] for k, (_, rows, width) in whole.items()}, ["held"]),
    ):
        build(graph, inputs, outputs, os.path.join(out, graph.__name__ + ".hbm"), target, jobs)

    init = {}
    for (kind, rest), tensors, first in ((("p", "r"), params, 0), (("b", "e"), stats, len(params))):
        for i, v in enumerate(tensors.values(), first):
            v = v.numpy().reshape(lift(v.shape))
            init[f"{kind}{i}"] = v.astype(np.float16)
            init[f"{rest}{i}"] = (v - init[f"{kind}{i}"]).astype(np.float16)
    np.savez(os.path.join(out, "init.npz"), **init)
    meta = dict(format=FORMAT, target=TARGET, cores=cores, params=[[n, list(p.shape)] for n, p in params.items()],
                stats=[[n, list(s.shape)] for n, s in stats.items()], counters=counters, offsets=offsets + more,
                slots=list(optimizer.slots), betas=optimizer.betas, x=batch, y=labels, outs=outs, scale=scale, **extra)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
