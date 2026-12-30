"""Operators that only rearrange elements."""

from hbdk4.compiler.ops import hbir

from .base import lift, nchw, nhwc, op, transpose


@op("aten.t.default")
def t(x):
    return transpose(x)


@op("aten.view.default", node=True)
@op("aten._unsafe_view.default", node=True)
def view(n, x, _):
    old, new = lift(n.args[0].meta["val"].shape), lift(n.meta["val"].shape)
    return x if old == new else nhwc(hbir.reshape(nchw(x), new))


@op("aten.expand.default", node=True)
def expand(n, x, _):
    new = lift(n.meta["val"].shape)
    if len(new) != len(x.type.shape):
        raise NotImplementedError(f"{n.target} from fewer than 4 dimensions to 4: give both 4 dimensions")
    new = [new[i] for i in (0, 2, 3, 1)] if len(new) == 4 else new
    return hbir.tile(x, [a // b for a, b in zip(new, x.type.shape)])


@op("<built-in function getitem>")
def getitem(outputs, i):  # of an operator with several outputs
    return outputs[i]
