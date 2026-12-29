"""Operators that only rearrange elements."""

from hbdk4.compiler.ops import hbir

from .base import lift, op, transpose


@op("aten.t.default")
def t(x):
    return transpose(x)


@op("aten.view.default", node=True)
@op("aten._unsafe_view.default", node=True)
def view(n, x, _):
    old, new = lift(n.args[0].meta["val"].shape), lift(n.meta["val"].shape)
    return x if old == new else hbir.reshape(x, new)
