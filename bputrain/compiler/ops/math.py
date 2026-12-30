"""Elementwise arithmetic and sums."""

from hbdk4.compiler import ir
from hbdk4.compiler.ops import hbir

from .base import const, lift, nchw, op


def _second(n, b):
    ranks = {len(i.meta["val"].shape) for i in n.all_input_nodes if i.meta["val"].numel() > 1}
    if 4 in ranks and len(ranks) > 1:  # their dimensions do not line up in N,H,W,C
        raise NotImplementedError(f"{n.target} of a 4-D tensor and one with fewer dimensions: give both 4 dimensions")
    return const(b) if isinstance(b, (int, float)) else b  # x * 0.5 arrives with a plain number


@op("aten.add.Tensor", node=True)
def add(n, a, b):
    return hbir.add(a, _second(n, b))


@op("aten.sub.Tensor", node=True)
def sub(n, a, b):
    return hbir.sub(a, _second(n, b))


@op("aten.mul.Tensor", node=True)
def mul(n, a, b):
    return hbir.mul(a, _second(n, b))


@op("aten.div.Scalar")
def div(x, number):
    return hbir.mul(x, const(1 / number))


@op("aten.neg.default")
def neg(x):
    return hbir.neg(x)


@op("aten.sum.default")
def sum_all(x):  # over the batch in f32: f16 has steps of 1 above 1024
    rows = hbir.cast_type(hbir.reduce_sum(x, [-1]), output_type=ir.F32Type.get())
    return hbir.reduce_sum(rows, [0, 1])


def _reduce(f, n, x, dims, keep):
    rank = len(n.args[0].meta["val"].shape)
    s = f(x, [(0, 3, 1, 2)[d] if rank == 4 else d % rank + 3 - rank for d in dims])
    return s if keep else hbir.reshape(nchw(s), lift(n.meta["val"].shape))


@op("aten.sum.dim_IntList", node=True)
def sum_dims(n, x, dims, keep=False):
    return _reduce(hbir.reduce_sum, n, x, dims, keep)


@op("aten.mean.dim", node=True)
def mean_dims(n, x, dims, keep=False):  # nn.AdaptiveAvgPool2d(1) as well
    return _reduce(hbir.reduce_mean, n, x, dims, keep)
