"""x86 side: turns a PyTorch model into a training package (see targets.py) whose steps run entirely on the BPU.

trace.py records forward + backward of the model, ops/ translates the record for the BPU, optim/ provides the weight update
and build.py compiles both. The arguments have been checked by api.py.
"""

import dataclasses
import functools
import json
import math
import os

import numpy as np
from hbdk4.compiler.ops import hbir

from ..targets import TARGETS
from .build import build
from .dropout import draws
from .ops import lift, lower, nchw, nhwc, stored
from .ops.base import const
from .ops.math import f32
from .ops.norm import variance
from .optim import Optimizer, apply, carry
from .trace import cross_entropy, norms, trace, words

__all__ = ["Optimizer", "cross_entropy", "write_package"]

TARGET = "rdk-s600"  # the only board so far; the second one makes it an argument of bt.compile
ALIGN, WIDTH = 128, 2048  # f16 numbers: parameters start at multiples of ALIGN; the update sees rows of WIDTH


def layout(shapes, cores):
    """Tensors in one row, for all cores to work on: where each starts, and the shape of the piece of one core. The vectors
    come first and without gaps, see together."""
    vectors = [i for i, s in enumerate(shapes) if len(s) < 2]
    groups = [vectors] * bool(vectors) + [[i] for i in range(len(shapes)) if i not in vectors]
    sizes = [-(-sum(math.prod(shapes[i]) for i in g) // ALIGN) * ALIGN for g in groups]
    piece = [1, -(-(sum(sizes) + cores * ALIGN) // (cores * WIDTH)), WIDTH]
    offsets, end = {}, 0
    for group, size in zip(groups, sizes):
        # no tensor may start where the piece of a core does: the BPU library knows a mapped tensor by its address and
        # would take the mapping of that core for all of them, see Trainer in runtime.cc
        end += ALIGN if end and end % (piece[1] * WIDTH) == 0 else 0
        for i in group:
            offsets[i] = end + sum(math.prod(shapes[j]) for j in group if j < i)
        end += size
    return [offsets[i] for i in range(len(shapes))], piece


def together(shapes):
    """For the BPU, the vectors among these tensors are a single one: to start a task takes time for each of its tensors.
    Returns the shapes that it sees, by number of the (first) tensor, and functions from its tensors to all, and back."""
    vectors = [i for i, s in enumerate(shapes) if len(s) < 2]
    ends = np.cumsum([math.prod(shapes[i]) for i in vectors]).tolist()
    seen = {i: [1, 1, ends[-1]] if i in vectors else stored(s) for i, s in enumerate(shapes) if i not in vectors[1:]}

    def split(tensors):
        tensors = dict(zip(seen, tensors))
        row = tensors[vectors[0]] if vectors else None
        for i, start, end in zip(vectors, [0, *ends], ends):
            tensors[i] = hbir.slice(row, begin=[0, 0, start], end=[1, 1, end], step=[1, 1, 1])
        return [tensors[i] for i in range(len(shapes))]

    def join(tensors):
        return [hbir.concat([tensors[j] for j in vectors], 2) if i in vectors else tensors[i] for i in seen]

    return seen, split, join


def write_package(model, loss, scale, optimizer, x, ys, out, jobs, outs, groups=None, clip=None, **extra):
    """Compile training steps and prediction for model on batches like x, which holds floats or the ids of an nn.Embedding,
    and the labels ys into directory out.
    loss(output, ys) is a sum over the batch, scale * loss what the user wants to minimize; outs: shapes that the model
    returns in evaluation; groups: weight_decay and lr_scale by name of the parameter; clip: the largest norm of the
    gradients, as torch.nn.utils.clip_grad_norm_; extra: only for meta.json."""
    target, batch = TARGETS[TARGET], list(x.shape)
    cores = math.gcd(len(x), target.cores)
    labels = [list(y.shape) for y in ys]
    x, *ys = (v[:batch[0] // cores] for v in (x, *ys))
    params, keep = {n: p.detach() for n, p in model.named_parameters()}, norms(model)
    stats = {f"{n}.{k}": model.get_buffer(f"{n}.{k}").clone() for n in keep for k in ("running_mean", "running_var")}
    counters = {f"{n}.num_batches_tracked": int(m.num_batches_tracked) for n, m in keep.items()}
    bwd, fwd, counts = trace(model, loss, x, ys)
    noise = draws(bwd)
    if x.is_floating_point():
        given = dict(x=batch)
    elif count := words((bwd, fwd)):
        given = dict(ids=batch, words=count)
    else:
        raise NotImplementedError("example x holds integers, but the model has no nn.Embedding that takes them")
    offsets, piece = layout([p.shape for p in params.values()], cores)
    more, small = layout([s.shape for s in stats.values()], cores)
    seen, split, join = together([p.shape for p in params.values()])
    weights = {f"p{i}": s for i, s in seen.items()}
    seen, split_stats, join_stats = together([s.shape for s in stats.values()])
    running = {f"b{i + len(params)}": s for i, s in seen.items()}
    kinds, each = {k: piece for k in ("p", "r", *optimizer.slots)}, range(cores)
    if stats:
        kinds |= {"b": small, "e": small}
    momentum = next((m.momentum for m in keep.values()), None)
    fixed, times = {}, 1.0  # W, M: weight decay and lr_scale of every number where groups differ; times: else lr_scale
    if groups:
        decays, scales = zip(*(groups[n] for n in params))
        if len(set(decays)) > 1:
            fixed["W"] = [w * (1 if optimizer.decoupled else 1 / scale) for w in decays]  # as decay in optim/ takes it
        optimizer = dataclasses.replace(optimizer, params=None, weight_decay=decays[0])
        if len(set(scales)) > 1:
            fixed["M"] = scales
        else:  # not into the factor of apply: that might fall below the normal range of f16
            times = scales[0]

    def grad(x, *rest):
        n = len(ys) + len(weights)
        loss, *rest = lower(bwd, [*split(rest[len(ys):n]), *map(nhwc, (x, *rest[:len(ys)])), *rest[n:]])
        if idle := [n for n, g in zip(params, rest) if isinstance(g, np.ndarray)]:
            raise NotImplementedError(f"parameters that the loss does not depend on: {idle}")
        batch = rest[len(params):]
        for i, name in enumerate(keep):  # mean, 1 / sqrt(variance + eps)
            batch[2 * i + 1] = variance(batch[2 * i + 1], keep[name].eps, counts[name])
        return f32(loss), *join(rest[:len(params)]), *join_stats(batch)

    def update(lr, *state):
        def total(part=lambda v: v):
            return functools.reduce(hbir.add, [part(state.pop(0)) for _ in each])

        state, given = list(state[:len(state) - len(fixed)]), dict(zip(fixed, state[len(state) - len(fixed):]))
        lr, *undo = [lr] if optimizer.numbers == 1 else [
            hbir.slice(lr, begin=[0, 0, i], end=[1, 1, i + 1], step=[1, 1, 1]) for i in range(optimizer.numbers)]
        if clip:  # by what the runtime found from norm, before weight decay as in PyTorch
            cut, g = state.pop(0), state.pop(0)
            g = hbir.mul(g, cut)
        else:
            g = total()
        t = total(lambda v: hbir.mul(v, const(1 / cores))) if stats else None  # the sum may not fit in f16
        p, r, *slots = [state.pop(0) for _ in range(2 + len(optimizer.slots))]
        some = dataclasses.replace(optimizer, weight_decay=given["W"]) if "W" in given else optimizer
        d, slots = some.direction(g, slots, p, scale, *undo)
        if "M" in given or times != 1:
            d = hbir.mul(d, given.get("M", const(times)))
        new = [*apply(p, r, d, lr, optimizer.factor(scale)), *slots]
        if stats:
            b, e = state
            step = hbir.mul(hbir.sub(t, b), const(momentum))
            new += carry(b, hbir.add(e, step))
        return *new, hbir.abs(lr)

    def norm(*gs):
        """The gradient of a core's piece, summed over all cores, and in f32 the sum of its squares: first in rows of ALIGN,
        which on the BPU is several times faster for large pieces than all at once."""
        g = functools.reduce(hbir.add, gs)
        w = f32(hbir.reshape(g, [1, -1, ALIGN]))
        return hbir.reduce_sum(hbir.reduce_sum(hbir.mul(w, w), [2], keepDim=True), [1]), g

    def predict(x, *state):
        p, b = state[:len(weights)], state[len(weights):]
        return tuple(map(nchw, lower(fwd, [*split(p), *split_stats(b), nhwc(x)])))

    def hold(*arrays):
        return (hbir.concat([hbir.slice(a, begin=[0, 0, 0], end=[1, 1, ALIGN], step=[1, 1, 1]) for a in arrays], 1),)

    os.makedirs(out, exist_ok=True)
    data = {"x": lift(x.shape)}
    sums = {"g": piece, "t": small} if stats else {"g": piece}
    parts = {f"{k}core{c}": s for k, s in sums.items() for c in each}
    whole = {**{k + i: s for k, s in kinds.items() for i in "01"}, **{f"{k}{c}": s for k, s in sums.items() for c in each},
             **{k + "0": piece for k in fixed}}  # these do not change: one buffer, see runtime.cc
    for graph, inputs, outputs in (
        (grad, {**data, **{f"y{i}": lift(y.shape) for i, y in enumerate(ys)}, **weights,
                **({"noise": [1, 1, sum(n for n, _ in noise)]} if noise else {})},
         ["loss", *(f"g{n[1:]}" for n in weights), *(f"t{n[1:]}" for n in running)]),
        *([(norm, {k: s for k, s in parts.items() if k[0] == "g"}, ["sq", "gsum"])] if clip else []),
        (update, {"lr": [1, 1, optimizer.numbers], **({"cut": [1, 1, 1], "gsum": piece} if clip else {}),
                  **{k: s for k, s in parts.items() if not clip or k[0] != "g"}, **kinds, **{k: piece for k in fixed}},
         [k + "_n" for k in kinds] + ["done"]),
        (predict, {**data, **weights, **running}, [f"out{i}" for i in range(len(outs))]),
        (hold, {k: [1, cores * rows, width] for k, (_, rows, width) in whole.items()}, ["held"]),
    ):
        build(graph, inputs, outputs, os.path.join(out, graph.__name__ + ".hbm"), target, jobs,
              () if "x" in given else ("x",))

    init = {}
    for (kind, rest), tensors, first in ((("p", "r"), params, 0), (("b", "e"), stats, len(params))):
        for i, v in enumerate(tensors.values(), first):
            v = v.numpy().reshape(lift(v.shape))
            init[f"{kind}{i}"] = v.astype(np.float16)
            init[f"{rest}{i}"] = (v - init[f"{kind}{i}"]).astype(np.float16)
    for kind, values in fixed.items():
        for i, (v, w) in enumerate(zip(params.values(), values)):
            init[f"{kind}{i}"] = np.full(lift(v.shape), w, np.float16)
    np.savez(os.path.join(out, "init.npz"), **init)
    if fixed:
        extra["fixed"] = list(fixed)
    if clip:
        extra["clip"] = clip
    if noise:
        extra["noise"] = noise
    form = (12 if clip else 11 if fixed else 10 if "cross_entropy" in extra else 9 if noise else 8 if optimizer.numbers > 1
            else 7)
    meta = dict(format=form, target=TARGET, cores=cores,
                params=[[n, list(p.shape)] for n, p in params.items()],
                stats=[[n, list(s.shape)] for n, s in stats.items()], counters=counters, offsets=offsets + more,
                slots=list(optimizer.slots), betas=optimizer.betas, **given, y=labels, outs=outs, scale=scale, **extra)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
