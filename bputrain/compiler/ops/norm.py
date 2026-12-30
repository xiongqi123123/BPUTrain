"""Batch normalization: over all dimensions but the channels, on (N,H,W,C) or (1,N,C)."""

import math

from hbdk4.compiler.ops import hbir

from .base import const, lift, op


def _over(reduce, x, *_):
    """reduce over all but the channels; the images last, for sums that fit in f16."""
    return reduce(reduce(x, [1, 2]), [0]) if len(x.type.shape) == 4 else reduce(x, [1])


def _args(n, x, *channels):
    """The number of values per channel, and vectors with one number per channel in a shape that broadcasts to x."""
    if len(n.args[0].meta["val"].shape) not in (2, 4):
        raise NotImplementedError(f"{n.target}: only inputs of 2 or 4 dimensions are supported")
    shape = [1] * (len(x.type.shape) - 1) + [x.type.shape[-1]]
    return math.prod(x.type.shape[:-1]), *(v if v is None else hbir.reshape(v, shape) for v in channels)


def _affine(x, scale, w, b):
    y = hbir.mul(x, scale if w is None else hbir.mul(scale, w))
    return y if b is None else hbir.add(y, b)


def _flat(*vs):
    return [hbir.reshape(v, lift([v.type.shape[-1]])) for v in vs]


@op("aten._native_batch_norm_legit.no_stats", node=True)
def batch_norm(n, x, w, b, training, _, eps):
    """Also returns the mean and 1 / sqrt(variance + eps) of this batch, for backward and the running statistics."""
    _, w, b = _args(n, x, w, b)
    mean = _over(hbir.reduce_mean, x)
    x = n.meta["centered"] = hbir.sub(x, mean)
    inv = hbir.reciprocal(hbir.sqrt(hbir.add(_over(hbir.reduce_mean, hbir.mul(x, x)), const(eps))))
    return _affine(x, inv, w, b), *_flat(mean, inv)


@op("aten.native_batch_norm_backward.default", node=True)
def batch_norm_backward(n, d, x, w, mean, var, _, inv, training, eps, mask):
    x = n.args[5].args[0].meta["centered"]
    count, w, inv = _args(n, d, w, inv)
    # sums, not means: those of small gradients would have few digits left in f16
    db, dw = _over(hbir.reduce_sum, d), hbir.mul(_over(hbir.reduce_sum, hbir.mul(d, x)), inv)
    # dx = scale * (d - mean(d) - x * mean(d * x) / (variance + eps))
    scale, part = inv if w is None else hbir.mul(inv, w), const(1 / count)
    along = hbir.mul(x, hbir.mul(hbir.mul(hbir.mul(dw, part), inv), scale))
    dx = hbir.sub(hbir.sub(hbir.mul(d, scale), along), hbir.mul(hbir.mul(db, part), scale))
    return dx, *_flat(dw, db)


@op("aten._native_batch_norm_legit_no_training.default", node=True)
def batch_norm_predict(n, x, w, b, mean, var, _, eps):
    _, w, b, mean, var = _args(n, x, w, b, mean, var)
    return _affine(hbir.sub(x, mean), hbir.reciprocal(hbir.sqrt(hbir.add(var, const(eps)))), w, b), None, None


def variance(inv, eps, count):
    """The unbiased variance, which PyTorch keeps a running mean of, from what batch_norm returns."""
    std = hbir.reciprocal(inv)
    return hbir.max(hbir.mul(hbir.sub(hbir.mul(std, std), const(eps)), const(count / (count - 1))), const(0))
