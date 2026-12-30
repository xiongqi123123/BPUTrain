"""Random masks, see compiler/dropout.py."""

import math

import numpy as np
from hbdk4.compiler.ops import hbir

from ..dropout import mask, words
from .base import const, op
from .shape import _stored

BITS = (1 << np.arange(16)).astype(np.uint16).view(np.int16).reshape(1, 1, 16)


@op(str(mask))
def bits(noise, start, shape):
    count, n = math.prod(shape), words(shape)
    x = hbir.slice(noise, begin=[0, 0, start], end=[1, 1, start + n], step=[1, 1, 1])
    x = hbir.reshape(hbir.bitwise_and(hbir.reshape(x, [1, n, 1]), BITS), [1, 1, n * 16])
    if count < n * 16:
        x = hbir.slice(x, begin=[0, 0, 0], end=[1, 1, count], step=[1, 1, 1])
    x = hbir.not_equal(hbir.reshape(x, _stored(shape)), np.zeros((1, 1, 1), np.int16))
    return hbir.where(x, const(1), const(0))
