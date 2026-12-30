"""Matrix multiplication."""

from hbdk4.compiler.ops import hbir

from .base import op, transpose, value
from .mac import product, quantize, quantized, relative, times


@op("aten.mm.default", node=True)
def mm(n, a, b):
    a, b = n.args[-2:]
    if str(b.target) == "aten.t.default":  # Linear multiplies by t(weight)
        return product(quantized(a), quantized(b.args[0]))
    b, top = quantized(b)
    part, most = relative(top)
    a, top = quantize(hbir.mul(value(a), hbir.reshape(part, [1, 1, b.type.shape[1]])))
    return product((a, hbir.reshape(times(top, most), top.type.shape)), (transpose(b), None))


@op("aten.bmm.default", node=True)
def bmm(n, a, b):
    return product(quantized(n.args[0]), quantize(transpose(b)))


@op("aten.addmm.default", node=True)
def addmm(n, bias, a, b):
    return hbir.add(mm(n, a, b), bias)
