"""Elementwise arithmetic and sums."""

from hbdk4.compiler import ir
from hbdk4.compiler.ops import hbir

from .base import const, lift, op


def _scalar(v):  # x * 0.5 arrives with a plain number
    return const(v) if isinstance(v, (int, float)) else v


@op("aten.add.Tensor")
def add(a, b):
    return hbir.add(a, _scalar(b))


@op("aten.sub.Tensor")
def sub(a, b):
    return hbir.sub(a, _scalar(b))


@op("aten.mul.Tensor")
def mul(a, b):
    return hbir.mul(a, _scalar(b))


@op("aten.neg.default")
def neg(x):
    return hbir.neg(x)


@op("aten.sum.default")
def sum_all(x):  # over the batch in f32: f16 has steps of 1 above 1024
    rows = hbir.cast_type(hbir.reduce_sum(x, [-1]), output_type=ir.F32Type.get())
    return hbir.reduce_sum(rows, [0, 1])


@op("aten.sum.dim_IntList", node=True)
def sum_dims(n, x, dims, keep=False):
    rank = len(n.args[0].meta["val"].shape)
    s = hbir.reduce_sum(x, [d % rank + 3 - rank for d in dims])
    return s if keep else hbir.reshape(s, lift(n.meta["val"].shape))
