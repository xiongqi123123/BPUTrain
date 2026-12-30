"""Elementwise arithmetic, comparisons and sums."""

import functools

import numpy as np
import torch
from hbdk4.compiler import ir
from hbdk4.compiler.ops import hbir

from .base import axis, const, lift, nchw, nhwc, op


def _aligned(n, a):
    """The input a of node n, a node or a number, with as many dimensions as the result: so they line up in N,H,W,C, too."""
    if not isinstance(a, torch.fx.Node):
        return const(a)
    v, shape, rank = a.meta["bpu"], a.meta["val"].shape, len(n.meta["val"].shape)
    full = [1] * (rank - len(shape)) + list(shape)
    if isinstance(v, torch.Tensor):
        return const(v.reshape(full))
    return v if rank < 4 or rank == len(shape) or shape.numel() == 1 else nhwc(hbir.reshape(nchw(v), full))


def _number(n, a):
    v = _aligned(n, a)
    if isinstance(v, np.ndarray) or a.meta["val"].dtype != torch.bool:
        return v
    return hbir.where(v, const(1), const(0))


def _condition(n, a):
    if not isinstance(a, torch.fx.Node) or a.meta["val"].dtype != torch.bool:
        raise NotImplementedError(f"{n.target}: only conditions are supported, not numbers")
    v = _aligned(n, a)
    return v != 0 if isinstance(v, np.ndarray) else v


def _divide(a, b):
    return hbir.mul(a, const(1 / b)) if isinstance(b, np.ndarray) else hbir.div(a, b)


def _elementwise(f, names, get=_number):
    for name in names:
        op(f"aten.{name}", node=True)(lambda n, *_: f(*(get(n, a) for a in n.args)))


for _name, _f in dict(add=hbir.add, sub=hbir.sub, mul=hbir.mul, div=_divide, eq=hbir.equal, ne=hbir.not_equal, gt=hbir.greater,
                      ge=hbir.greater_equal, lt=hbir.less, le=hbir.less_equal).items():
    _elementwise(_f, [f"{_name}.Tensor", f"{_name}.Scalar"])
for _name, _f in dict(maximum=hbir.max, minimum=hbir.min, clamp_min=hbir.max, clamp_max=hbir.min, neg=hbir.neg, exp=hbir.exp,
                      sqrt=hbir.sqrt, reciprocal=hbir.reciprocal, atan=hbir.atan).items():
    _elementwise(_f, [f"{_name}.default"])
for _name in ("and", "or", "xor", "not"):  # of conditions
    _elementwise(getattr(hbir, f"logical_{_name}"), [f"logical_{_name}.default", f"bitwise_{_name}.Tensor",
                                                     f"bitwise_{_name}.default"], _condition)


@op("aten.rsub.Scalar")
def rsub(x, number):
    return hbir.sub(const(number), x)


@op("aten.pow.Tensor_Scalar")
def power(x, e):
    whole, half = divmod(abs(e), 1)
    if half not in (0, 0.5) or not 0 < abs(e) <= 8:
        raise NotImplementedError(f"x ** {e}: only multiples of 0.5 up to 8 are supported as exponents")
    y = functools.reduce(hbir.mul, [x] * int(whole) + [hbir.sqrt(x)] * (half > 0))
    return y if e > 0 else hbir.reciprocal(y)


@op("aten.clamp.default")
def clamp(x, low=None, high=None):
    x = x if low is None else hbir.max(x, const(low))
    return x if high is None else hbir.min(x, const(high))


@op("aten.where.self", node=True)
def where(n, *_):
    c, a, b = n.args
    return hbir.where(_condition(n, c), _number(n, a), _number(n, b))


@op("aten.masked_fill.Scalar", node=True)
def masked_fill(n, *_):
    x, c, number = n.args
    return hbir.where(_condition(n, c), const(number), _aligned(n, x))


@op("aten._to_copy.default", node=True)
def to(n, x):  # a condition to numbers
    if not n.meta["val"].is_floating_point():
        raise NotImplementedError(f"{n.target} to {n.meta['val'].dtype}: only to floating point is supported")
    return _number(n, n.args[0])


@op("aten.sum.default")
def sum_all(x):  # over the batch in f32: f16 has steps of 1 above 1024
    rows = hbir.cast_type(hbir.reduce_sum(x, [-1]), output_type=ir.F32Type.get())
    total = hbir.reduce_sum(rows, list(range(len(x.type.shape) - 1)))
    return total if len(x.type.shape) == 3 else hbir.reshape(total, [1, 1, 1])


def _reduce(f, n, x, dims, keep):
    s = f(x, [axis(d, len(n.args[0].meta["val"].shape)) for d in dims])
    return s if keep else hbir.reshape(nchw(s), lift(n.meta["val"].shape))


@op("aten.sum.dim_IntList", node=True)
def sum_dims(n, x, dims, keep=False):
    return _reduce(hbir.reduce_sum, n, x, dims, keep)


@op("aten.mean.dim", node=True)
def mean_dims(n, x, dims, keep=False):  # nn.AdaptiveAvgPool2d(1) as well
    return _reduce(hbir.reduce_mean, n, x, dims, keep)
