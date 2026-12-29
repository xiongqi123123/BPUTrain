"""Matrix multiplication with both operands computed at run time, which is what lets the weights change every step."""

from hbdk4.compiler import ir
from hbdk4.compiler.ops import hbir, qnt

from .base import op, transpose, value


def matmul(a, bt):
    """a (1,M,K) @ bt (1,N,K)^T in f16, both quantized to int8 on the fly with one scale per row."""

    def q(x):
        return qnt.dynamic_quantize(x, blockSize=x.type.shape[-1], output_type=ir.IntegerType.get_signed(8),
                                    scales_type=ir.F16Type.get())

    (aq, sa), (bq, sb) = q(a), q(bt)
    return hbir.block_quantized_matmul(aq, bq, sa, sb, mmaAlpha=1024.0)


def _transposed(n):  # Linear multiplies by t(weight): take the weight instead of transposing it twice
    return value(n.args[0]) if str(n.target) == "aten.t.default" else transpose(value(n))


@op("aten.mm.default", node=True)
def mm(n, a, b):
    return matmul(a, _transposed(n.args[1]))


@op("aten.addmm.default", node=True)
def addmm(n, bias, a, b):
    return hbir.add(matmul(a, _transposed(n.args[2])), bias)
