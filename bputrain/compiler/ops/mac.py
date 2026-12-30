"""Multiply and accumulate: int8 times int8, where both sides change at every step. Everything with weights ends here.

hbir only has a convolution for constant weights. The instruction below it, b30.conv2d, also takes changing ones if the
kernel is one row of at most WIDEST pixels, so it is used directly; hbir's own matrix product becomes the same.
"""

import numpy as np
from hbdk4.compiler import ir
from hbdk4.compiler.dialects import b30
from hbdk4.compiler.ops import hbir, qnt
from hbdk4.compiler.ops.common import create_array_attr as array
from hbdk4.compiler.ops.common import create_attr, get_loc_or_create_from_frames, get_value_or_create_const

from .base import const, transpose, value

WIDEST = 5


def quantize(x):
    """f16 (B,M,K) -> int8, and for every row the largest |value|, which became 127."""
    top = floor(hbir.reduce_max(hbir.abs(x), [-1]))
    return int8(x, hbir.reciprocal(top)), top


def quantized(n):
    """quantize of an fx node, one scale for each of its rows or, if it is 4-D, images. Forward and backward share it:
    where backward needs the columns instead, the scales go into the other side of the product, see relative."""
    if "int8" not in n.meta:
        x = value(n)
        shape = x.type.shape
        q, top = quantize(hbir.reshape(x, [1, shape[0], int(np.prod(shape[1:]))]) if len(shape) == 4 else x)
        n.meta["int8"] = hbir.reshape(q, shape) if len(shape) == 4 else q, top
    return n.meta["int8"]


def relative(top):
    """Scales (1,M,1) as a part <= 1, to multiply the other side with, and one number for the result."""
    most = hbir.reduce_max(top, [1])
    return times(top, hbir.reciprocal(most)), most


def times(top, number):
    """Scales * one number. In 3 dimensions, or along another than the last, hbdk4 may crash: "invalid layout blocks"."""
    shape = top.type.shape
    flat = hbir.reshape(top, [1, 1, 1, int(np.prod(shape))])
    return hbir.reshape(hbir.mul(flat, hbir.reshape(number, [1, 1, 1, 1])), shape)


def floor(top):
    return hbir.max(top, const(2.0**-14))


def int8(x, factor):
    """x * factor, from -1 to 1 -> -127 to 127"""
    return qnt.quantize(hbir.mul(x, factor), np.float32([1 / 127]), np.int64([0]),
                        output_type=ir.IntegerType.get_signed(8))


def after(x, d):
    """x, int8 as d, but not before d is there: max(x, -128), the -128 made from d. hbdk4 works ahead: what it can already
    spread out of x, it does, and writes it to memory until d comes."""
    end = [d.type.shape[0] if d.type.shape[0] == x.type.shape[0] else 1, 1, 1, 1]
    return hbir.max(x, hbir.min(hbir.slice(d, begin=[0] * 4, end=end, step=[1] * 4), np.full([1] * 4, -128, np.int8)))


def mac(x, w, stride=1, dilation=1, groups=1):
    """x (N,H,W,C) * w (O,1,kw,C/groups), int8 -> (N,H,W',O) in f16, as if the 127 of quantize were 1."""
    (n, h, width, _), (o, _, kw, c) = x.type.shape, w.type.shape
    y = ir.RankedTensorType.get([n, h, (width - dilation * (kw - 1) - 1) // stride + 1, o], ir.F16Type.get())
    scale = get_value_or_create_const(np.tile(np.float32([[0, 1 / 127**2, 0]]), (o, 1)))  # bias, scale, unused
    split = dict(groupSize=array([c, o // groups])) if groups > 1 else {}
    return b30.Conv2dOp(y, x, w, scale, array([1, kw]), stride=array([1, stride]), dilation=array([1, dilation]),
                        pad=array([0] * 4), padValue=create_attr(0), relu=create_attr(False), instanceId=create_attr(-1),
                        loc=get_loc_or_create_from_frames(None), **split).results[0]


def product(a, bt):
    """a (B,M,K) @ bt (B,N,K)^T in f16, both from quantize, or bt without scales."""
    (a, ta), (b, tb) = a, bt
    (g, m, k), n = a.type.shape, b.type.shape[1]
    if g > 1:
        a = transpose(a, [1, 0, 2])
    y = mac(hbir.reshape(a, [1, 1, m, g * k]), hbir.reshape(b, [g * n, 1, 1, k]), groups=g)
    y = hbir.mul(transpose(hbir.reshape(y, [m, g, n]), [1, 0, 2]) if g > 1 else hbir.reshape(y, [1, m, n]), ta)
    return y if tb is None else hbir.mul(y, transpose(tb))
