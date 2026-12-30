"""Operators that only rearrange elements."""

import math
from functools import reduce

import numpy as np
import torch
from hbdk4.compiler.ops import hbir

from .base import axis, const, lift, nchw, nhwc, op, transpose
from .window import shifted


def _shape(n):
    return list(n.meta["val"].shape)


def _stored(shape):
    """What a PyTorch shape is here."""
    return [shape[i] for i in (0, 2, 3, 1)] if len(shape) == 4 else lift(shape)


def _reshape(x, old, new):
    """From one PyTorch shape to another."""
    if lift(old) == lift(new):
        return x
    if len(old) == 4 and new == [*old[:2], old[2] * old[3]]:  # images to rows of pixels and back: no detour over N,C,H,W
        return transpose(hbir.reshape(x, [new[0], new[2], new[1]]))
    if len(new) == 4 and old == [*new[:2], new[2] * new[3]]:
        return hbir.reshape(transpose(x), _stored(new))
    return nhwc(hbir.reshape(nchw(x), lift(new)))


@op("aten.view.default", node=True)
@op("aten._unsafe_view.default", node=True)
@op("aten.reshape.default", node=True)
@op("aten.squeeze.dim", node=True)
@op("aten.squeeze.dims", node=True)
@op("aten.unsqueeze.default", node=True)
def view(n, x, *_):
    return _reshape(x, _shape(n.args[0]), _shape(n))


@op("aten.expand.default", node=True)
@op("aten.repeat.default", node=True)
def expand(n, x, _):
    old, new = _shape(n.args[0]), _shape(n)
    x = _reshape(x, old, [1] * (len(new) - len(old)) + old)
    return hbir.tile(x, [a // b for a, b in zip(_stored(new), x.type.shape)])


@op("aten.permute.default", node=True)
def permute(n, x, dims):
    rank = len(dims)
    order = {axis(i, rank): axis(d % rank, rank) for i, d in enumerate(dims)}
    return hbir.transpose(x, [order.get(i, i) for i in range(len(x.type.shape))])


@op("aten.t.default")
def t(x):
    return transpose(x)


@op("aten.transpose.int", node=True)
def swap(n, x, a, b):
    dims = list(range(len(_shape(n))))
    dims[a], dims[b] = dims[b], dims[a]
    return permute(n, x, dims)


def _whole(a, shape):
    """Node a in this shape. A constant of equal numbers, which const keeps as one, gets its size back."""
    v = a.meta["bpu"]
    if isinstance(v, torch.Tensor):
        return np.ascontiguousarray(np.broadcast_to(const(v.reshape(shape)), _stored(shape)))
    return _reshape(v, _shape(a), shape)


@op("aten.cat.default", node=True)
def cat(n, _, dim=0):
    return hbir.concat([_whole(a, _shape(a)) for a in n.args[0]], axis(dim, len(_shape(n))))


@op("aten.stack.default", node=True)
def stack(n, _, dim=0):
    new = _shape(n)
    new[dim] = 1
    return hbir.concat([_whole(a, new) for a in n.args[0]], axis(dim, len(new)))


def _cut(x, at, begin, end, step=1):
    size = x.type.shape
    pick = lambda v, others: [v if i == at else o for i, o in enumerate(others)]
    return hbir.slice(x, begin=pick(begin, [0] * len(size)), end=pick(end, size), step=pick(step, [1] * len(size)))


@op("aten.slice.Tensor", node=True)
def cut(n, x, dim=0, start=None, end=None, step=1):
    shape = _shape(n.args[0])
    start, end, step = slice(start, end, step).indices(shape[dim])
    return _cut(x, axis(dim, len(shape)), start, end, step)


@op("aten.select.int", node=True)
def select(n, x, dim, i):
    shape = _shape(n.args[0])
    i, shape[dim] = i % shape[dim], 1
    return _reshape(_cut(x, axis(dim, len(shape)), i, i + 1), shape, _shape(n))


@op("aten.unbind.int", node=True)
def unbind(n, x, dim=0):
    shape = _shape(n.args[0])
    size, shape[dim] = shape[dim], 1
    new = shape[:dim % len(shape)] + shape[dim % len(shape) + 1:]
    return [_reshape(_cut(x, axis(dim, len(shape)), i, i + 1), shape, new) for i in range(size)]


@op("aten.split_with_sizes.default", node=True)
@op("aten.split.Tensor", node=True)
def split(n, x, size, dim=0):
    at = axis(dim, len(_shape(n.args[0])))
    full = x.type.shape[at]
    ends = [sum(size[:i + 1]) for i in range(len(size))] if isinstance(size, list) else [
        min(i + size, full) for i in range(0, full, size)]
    return [_cut(x, at, a, b) for a, b in zip([0, *ends], ends)]


def _place(d, at, size, start, step=1):
    """Zeros of this size in dimension at, except for d from start on in steps."""
    shape = list(d.type.shape)
    if step > 1:
        rows = hbir.reshape(d, [math.prod(shape[:at]), shape[at], 1, math.prod(shape[at + 1:])])
        shape[at] *= step
        d = hbir.reshape(hbir.pad(rows, begin=[0] * 4, end=[0, 0, step - 1, 0], padValue=0.0), shape)
        if start + shape[at] > size:
            d = _cut(d, at, 0, size - start)
    before, after = [0] * len(shape), [0] * len(shape)
    before[at], after[at] = start, size - start - d.type.shape[at]
    return hbir.pad(d, begin=before, end=after, padValue=0.0) if before[at] or after[at] else d


@op("aten.constant_pad_nd.default", node=True)
def pad(n, x, by, fill=0.0):
    """by: how much before and after the last dimension, then the one before it... Less than 0 cuts, as the gradient does."""
    rank, sides = len(_shape(n)), [[0] * len(x.type.shape) for _ in range(2)]
    for i, k in enumerate(by):
        sides[i % 2][axis(rank - 1 - i // 2, rank)] = k
    if min(by) < 0:
        x = hbir.slice(x, begin=[max(0, -k) for k in sides[0]], end=[s + min(0, k) for s, k in zip(x.type.shape, sides[1])],
                       step=[1] * len(sides[0]))
    return hbir.pad(x, *([max(0, k) for k in s] for s in sides), padValue=float(fill)) if max(by) > 0 else x


@op("aten.slice_backward.default", node=True)
def cut_backward(n, d, sizes, dim, start, end, step):
    return _place(d, axis(dim, len(sizes)), sizes[dim], slice(start, end, step).indices(sizes[dim])[0], step)


@op("aten.select_backward.default", node=True)
def select_backward(n, d, sizes, dim, i):
    one = list(sizes)
    one[dim] = 1
    return _place(_reshape(d, _shape(n.args[0]), one), axis(dim, len(sizes)), sizes[dim], i % sizes[dim])


@op("aten.index.Tensor", node=True)
@op("aten._unsafe_index.Tensor", node=True)
def index(n, x, _):
    """Every element of some dimensions several times in a row. nn.Upsample(mode="nearest") arrives like this."""
    old, new, rows = _shape(n.args[0]), _shape(n), n.args[1]
    for d in (d for d, a in enumerate(rows) if a is not None):
        times, r = new[d] // old[d] if len(new) == len(old) else 0, rows[d].meta["bpu"]
        want = torch.arange(old[d]).repeat_interleave(times).reshape([-1] + [1] * (len(rows) - 1 - d))
        if not isinstance(r, torch.Tensor) or not torch.equal(r, want):
            raise NotImplementedError(f"{n.target}: only to repeat every element, as nn.Upsample with a whole scale_factor")
        at, shape = axis(d, len(old)), list(x.type.shape)
        x = hbir.reshape(x, [math.prod(shape[:at]), shape[at], 1, math.prod(shape[at + 1:])])
        shape[at] *= times
        x = hbir.reshape(hbir.tile(x, [1, 1, times, 1]), shape)
    return x


@op("aten.upsample_nearest2d_backward.default", node=True)
def upsample_backward(n, d, size, old, *_):
    step = [a // b for a, b in zip(size, old[2:])]
    if [a * b for a, b in zip(step, old[2:])] != list(size):
        raise NotImplementedError(f"{n.target}: from {old[2:]} to {size}, only whole scale factors are supported")
    return reduce(hbir.add, shifted(d, [(i, j) for i in range(step[0]) for j in range(step[1])], old[2:], step))


@op("<built-in function getitem>")
def getitem(outputs, i):  # of an operator with several outputs
    return outputs[i]
