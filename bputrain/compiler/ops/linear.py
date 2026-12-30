"""Matrix multiplication."""

from hbdk4.compiler.ops import hbir

from .base import op, transpose, value
from .mac import matmul


def _transposed(n):  # Linear multiplies by t(weight): take the weight instead of transposing it twice
    return value(n.args[0]) if str(n.target) == "aten.t.default" else transpose(value(n))


@op("aten.mm.default", node=True)
def mm(n, a, b):
    return matmul(a, _transposed(n.args[1]))


@op("aten.addmm.default", node=True)
def addmm(n, bias, a, b):
    return hbir.add(matmul(a, _transposed(n.args[2])), bias)
