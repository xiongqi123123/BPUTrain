"""Elementwise arithmetic, comparisons and sums."""

import functools

import numpy as np
import torch
from hbdk4.compiler import ir
from hbdk4.compiler.ops import hbir

from .base import axis, const, integers, lift, nchw, nhwc, op, value
from .lut import FAR, lut


def _aligned(n, a):
    """The input a of node n, a node or a number, with as many dimensions as the result: so they line up in N,H,W,C, too."""
    dtype = np.int32 if any(integers(b.meta["bpu"]) for b in n.all_input_nodes) else np.float16
    if dtype is np.int32 and (a.meta["val"].is_floating_point() if isinstance(a, torch.fx.Node) else isinstance(a, float)):
        raise NotImplementedError(f"{n.target}: integers can only be compared with integers")
    if not isinstance(a, torch.fx.Node):
        return const(a, dtype)
    v, shape, rank = a.meta["bpu"], a.meta["val"].shape, len(n.meta["val"].shape)
    full = [1] * (rank - len(shape)) + list(shape)
    if isinstance(v, torch.Tensor):
        return const(v.reshape(full), dtype)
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
    return hbir.mul(a, 1 / b) if isinstance(b, np.ndarray) else hbir.div(a, b)


def f32(v, wide=True):
    """v in f32, or in f16 if not wide."""
    if isinstance(v, np.ndarray):
        return v.astype(np.float32 if wide else np.float16)
    t = ir.F32Type.get() if wide else ir.F16Type.get()
    return v if v.type.element_type == t else hbir.cast_type(v, output_type=t)


def _alike(n, *values):
    """sum_all returns f32. A number computed from its results is f32 as well, a tensor f16."""
    if all(isinstance(v, np.ndarray) or v.type.element_type != ir.F32Type.get() for v in values):
        return values
    return [f32(v, n.meta["val"].numel() == 1) for v in values]


def _elementwise(f, names, get=_number):
    for name in names:
        op(f"aten.{name}", node=True)(lambda n, *_: f(*_alike(n, *(get(n, a) for a in n.args))))


for _name, _f in dict(add=hbir.add, sub=hbir.sub, div=_divide, eq=hbir.equal, ne=hbir.not_equal, gt=hbir.greater,
                      ge=hbir.greater_equal, lt=hbir.less, le=hbir.less_equal).items():
    _elementwise(_f, [f"{_name}.Tensor", f"{_name}.Scalar"])
# hbir.sin and hbir.cos are for |x| up to 10: there they are off by 0.009, at 100 by 0.08
for _name, _f in dict(maximum=hbir.max, minimum=hbir.min, clamp_min=hbir.max, clamp_max=hbir.min, neg=hbir.neg, exp=hbir.exp,
                      sqrt=hbir.sqrt, rsqrt=hbir.rsqrt, reciprocal=hbir.reciprocal, atan=hbir.atan, abs=hbir.abs,
                      sgn=hbir.sign, sign=hbir.sign, floor=hbir.floor, ceil=hbir.ceil, round=hbir.round, sin=hbir.sin,
                      cos=hbir.cos).items():
    _elementwise(_f, [f"{_name}.default"])
for _name in ("and", "or", "xor", "not"):  # of conditions
    _elementwise(getattr(hbir, f"logical_{_name}"), [f"logical_{_name}.default", f"bitwise_{_name}.Tensor",
                                                     f"bitwise_{_name}.default"], _condition)
_elementwise(hbir.mul, ["mul.Scalar"])


@op("aten.mul.Tensor", node=True)
def multiply(n, *_):
    for x, y in (n.args, n.args[::-1]):  # hbdk4 would turn x * sigmoid(x) into a swish on the CPU
        if isinstance(y, torch.fx.Node) and str(y.target) == "aten.sigmoid.default" and y.args[0] is x:
            return lut(torch.nn.functional.silu, value(x))
    return hbir.mul(*_alike(n, *(_number(n, a) for a in n.args)))


@op("aten.rsub.Scalar")
def rsub(x, number):
    return hbir.sub(const(number), x)


@op("aten.pow.Tensor_Scalar")
def power(x, e):
    rest = abs(e)
    if not 0 < rest <= 8:
        raise NotImplementedError(f"x ** {e}: only exponents up to 8 are supported, and not 0")
    while rest < 1:
        x, rest = hbir.sqrt(x), rest * 2
    part = rest % 0.5  # a table for an exponent from 1 to 1.5: others are too steep, below 1 at 0, above at large x
    factors = [lut(torch.pow, x, 1 + part, count=12)] if part else []
    halves = round((rest - part) * 2) - 2 * len(factors)
    y = functools.reduce(hbir.mul, [x] * (halves // 2) + [hbir.sqrt(x)] * (halves % 2) + factors)
    return y if e > 0 else hbir.reciprocal(y)


def _log(x):
    return torch.log(x.clamp(min=2.0**-14))  # the smallest normal f16 number: below, also for x <= 0, it is -9.7


def _asinh(x):
    return lut(torch.asinh, x, count=12)


def _slope(x):  # x / sqrt(1 - x^2): asin(x) is its atan, atanh(x) its asinh. 1 - x is exact near 1
    return hbir.mul(x, hbir.rsqrt(hbir.mul(hbir.sub(const(1), x), hbir.add(const(1), x))))


def _log1p(x):  # exact near 0, where 1 + x would drop most of x; exp(x) may be infinite
    x = hbir.min(x, const(FAR))
    return hbir.mul(_asinh(hbir.mul(hbir.mul(x, const(0.5)), hbir.rsqrt(hbir.add(x, const(1))))), const(2))


def _cosh(x):
    return hbir.mul(hbir.add(hbir.exp(x), hbir.exp(hbir.neg(x))), const(0.5))


for _name, _f in dict(
        erf=lambda x: lut(torch.erf, x), log=lambda x: lut(_log, x, count=12), log1p=_log1p, cosh=_cosh, asinh=_asinh,
        sinh=lambda x: hbir.mul(lut(torch.tanh, x), _cosh(x)), asin=lambda x: hbir.atan(_slope(x)),
        acos=lambda x: hbir.sub(const(np.pi / 2), hbir.atan(_slope(x))), atanh=lambda x: _asinh(_slope(x)),
        acosh=lambda x: hbir.mul(_asinh(hbir.sqrt(hbir.mul(hbir.sub(x, const(1)), const(0.5)))), const(2))).items():
    op(f"aten.{_name}.default")(_f)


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
    total = hbir.reduce_sum(f32(hbir.reduce_sum(x, [-1])), list(range(len(x.type.shape) - 1)))
    return total if len(x.type.shape) == 3 else hbir.reshape(total, [1, 1, 1])


def _reduce(f, n, x, dims, keep):
    s = f(x, [axis(d, len(n.args[0].meta["val"].shape)) for d in dims])
    return s if keep else nhwc(hbir.reshape(nchw(s), lift(n.meta["val"].shape)))


@op("aten.sum.dim_IntList", node=True)
def sum_dims(n, x, dims, keep=False):
    if n.args[0].meta["val"].dtype == torch.bool:  # how many: how backward of amax shares between equal numbers
        x = hbir.where(x, const(1), const(0))
    return _reduce(hbir.reduce_sum, n, x, dims, keep)


@op("aten.mean.dim", node=True)
def mean_dims(n, x, dims, keep=False):  # nn.AdaptiveAvgPool2d(1) as well
    return _reduce(hbir.reduce_mean, n, x, dims, keep)


@op("aten.amax.default", node=True)
def amax(n, x, dims, keep=False):
    return _reduce(hbir.reduce_max, n, x, dims, keep)
