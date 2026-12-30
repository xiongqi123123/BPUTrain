"""Batch normalization, over all dimensions but the channels, on (N,H,W,C) or (1,N,C), and layer normalization."""

import math
import operator

import numpy as np
from hbdk4.compiler import ir
from hbdk4.compiler.ops import hbir

from .base import axis, const, lift, op
from .lut import FAR
from .mac import after
from .shape import _reshape, _whole


def _over(reduce, x, *_):
    """reduce over all but the channels; the images last, for sums that fit in f16."""
    return reduce(reduce(x, [1, 2]), [0]) if len(x.type.shape) == 4 else reduce(x, [1])


def _args(n, x, *channels):
    """The number of values per channel, and vectors with one number per channel in a shape that broadcasts to x."""
    if len(n.args[0].meta["val"].shape) not in (2, 4):
        raise NotImplementedError(f"{n.target}: only inputs of 2 or 4 dimensions are supported")
    shape = [1] * (len(x.type.shape) - 1) + [x.type.shape[-1]]
    return math.prod(x.type.shape[:-1]), *(v if v is None else hbir.reshape(v, shape) for v in channels)


def _affine(x, w, b):
    y = x if w is None else hbir.mul(x, w)
    return y if b is None else hbir.add(y, b)


def again(n, x, d):
    """x, which backward gets from the fx node n, computed again if n is batch normalization with a weight: from the y that
    its backward keeps anyway, so that x itself need not be kept. Not before d is there, or hbdk4 takes the x it has."""
    if n.target is not operator.getitem or n.args[1] or "affine" not in n.args[0].meta:
        return x
    y, w, b = n.args[0].meta["affine"]
    return x if w is None else _affine(y, after(w, d), b)


def _flat(*vs):
    return [hbir.reshape(v, lift([v.type.shape[-1]])) for v in vs]


@op("aten._native_batch_norm_legit.no_stats", node=True)
def batch_norm(n, x, w, b, training, _, eps):
    """Also returns the mean and 1 / sqrt(variance + eps) of this batch, for backward and the running statistics."""
    _, w, b = _args(n, x, w, b)
    mean = _over(hbir.reduce_mean, x)
    x = hbir.sub(x, mean)
    # f16 holds squares up to 65504: those of x / 16 fit up to 4095. The mean in f32 loses nothing of small ones.
    # Squares in f32, as in layer_norm, would need no 16, but a small CNN takes 15% longer with them
    z = hbir.mul(x, const(1 / 16))
    var = _over(lambda v, dims: hbir.reduce_mean(v, dims, output_type=ir.F32Type.get()), hbir.mul(z, z))
    inv = _inverse(hbir.mul(var, np.full([1] * len(x.type.shape), 256, np.float32)), eps)
    y = n.meta["normal"] = hbir.mul(x, inv)
    n.meta["affine"] = y, w, b
    return _affine(y, w, b), *_flat(mean, inv)


@op("aten.native_batch_norm_backward.default", node=True)
def batch_norm_backward(n, d, x, w, mean, var, _, inv, training, eps, mask):
    y = n.args[5].args[0].meta["normal"]
    count, w, inv = _args(n, d, w, inv)
    # sums, not means: those of small gradients would have few digits left in f16
    db, dw = _over(hbir.reduce_sum, d), _over(hbir.reduce_sum, hbir.mul(d, y))
    # dx = scale * (d - mean(d) - y * mean(d * y))
    scale, part = inv if w is None else hbir.mul(inv, w), const(1 / count)
    along = hbir.mul(y, hbir.mul(hbir.mul(dw, part), scale))
    dx = hbir.sub(hbir.sub(hbir.mul(d, scale), along), hbir.mul(hbir.mul(db, part), scale))
    return dx, *_flat(dw, db)


@op("aten._native_batch_norm_legit_no_training.default", node=True)
def batch_norm_predict(n, x, w, b, mean, var, _, eps):
    _, w, b, mean, var = _args(n, x, w, b, mean, var)
    x, inv = hbir.sub(x, mean), hbir.reciprocal(hbir.sqrt(hbir.add(var, const(eps))))
    return _affine(x, inv if w is None else hbir.mul(inv, w), b), None, None


def _inverse(var, eps):
    """1 / sqrt(var + eps) of a variance in f32."""
    inv = hbir.reciprocal(hbir.sqrt(hbir.add(var, np.full([1] * len(var.type.shape), eps, np.float32))))
    return hbir.cast_type(inv, output_type=ir.F16Type.get())


def _layers(n, x, size, w):
    """The dimensions to normalize over and the others; w, of this size, in a shape that broadcasts to x."""
    rank = len(n.args[0].meta["val"].shape)
    over = [axis(d, rank) for d in range(rank - len(size), rank)]
    return over, [i for i in range(len(x.type.shape)) if i not in over], w and _whole(w, [1] * (rank - len(size)) + size)


@op("aten.native_layer_norm.default", node=True)
def layer_norm(n, x, size, w, b, eps):
    over, _, w = _layers(n, x, size, n.args[2])
    mean = hbir.reduce_mean(x, over)
    x = hbir.sub(x, mean)
    # squares in f32: the sum of many residual connections may be beyond what the 1 / 16 of batch_norm is enough for
    inv = _inverse(hbir.reduce_mean(hbir.mul(x, x, output_type=ir.F32Type.get()), over), eps)
    y = n.meta["normal"] = hbir.mul(x, inv)
    return _affine(y, w, _layers(n, x, size, n.args[3])[2]), mean, inv


@op("aten.native_layer_norm_backward.default", node=True)
def layer_norm_backward(n, d, x, size, mean, inv, w, b, mask):
    over, others, w = _layers(n, x, size, n.args[5])
    y = n.args[3].args[0].meta["normal"]
    dw, db = (_reshape(hbir.reduce_sum(v, others), [1] * (len(n.args[0].meta["val"].shape) - len(size)) + size, size)
              for v in (hbir.mul(d, y), d))
    d = d if w is None else hbir.mul(d, w)
    along = hbir.mul(y, hbir.reduce_mean(hbir.mul(d, y), over))
    return hbir.mul(hbir.sub(hbir.sub(d, hbir.reduce_mean(d, over)), along), inv), dw, db


def variance(inv, eps, count):
    """The unbiased variance, which PyTorch keeps a running mean of, from what batch_norm returns.
    At most 65504, the limit of f16: predict scales inputs with a standard deviation above 255 down too little."""
    std = hbir.reciprocal(inv)
    var = hbir.mul(hbir.sub(hbir.mul(std, std), const(eps)), const(count / (count - 1)))
    return hbir.min(hbir.max(var, const(0)), const(FAR))
