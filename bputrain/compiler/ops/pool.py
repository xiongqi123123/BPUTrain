"""Pooling, on (N,H,W,C)."""

from functools import reduce

import numpy as np
from hbdk4.compiler.ops import hbir

from .base import const, op
from .window import backward, forward, pair, shifted


def _window(n, x, kernel, stride=(), padding=(0,), dilation=(1,), ceil=False):
    if len(x.type.shape) != 4 or ceil:
        raise NotImplementedError(f"{n.target}: only 2-D pooling without ceil_mode is supported")
    kernel = pair(kernel)
    return kernel, pair(stride, kernel), pair(padding), pair(dilation)


def _max(x, kernel, stride, padding, dilation):
    return hbir.max_pool(x, tuple(kernel), tuple(stride), (*padding, *padding), tuple(dilation))


@op("aten.max_pool2d_with_indices.default", node=True)
def max_pool(n, x, *args):
    return _max(x, *_window(n, x, *args)), None  # no indices: backward finds the maxima again


def _backward(d, x, *window):
    top, zero, parts, size = _max(x, *window), const(0), [], x.type.shape[1:3]
    for v in shifted(x, *forward(size, *window), window[1], fill=-65504.0):
        hit = hbir.greater_equal(v, top)
        parts.append(hbir.where(hit, d, zero))
        d = hbir.where(hit, zero, d)

    def image(positions, at, size):
        return reduce(hbir.add, [shifted(parts[i], [o], size)[0] for i, o in zip(positions, at)])

    return backward(size, *window, image)


@op("aten.max_pool2d_with_indices_backward.default", node=True)
def max_pool_backward(n, d, x, kernel, stride, padding, dilation, ceil, _):
    """d goes to the first maximum of every window, as in PyTorch."""
    window = (kh, kw), (sh, sw), (ph, pw), (dh, dw) = _window(n, x, kernel, stride, padding, dilation, ceil)
    # Two passes take kh + kw comparisons and one more pooling, a single one kh * kw comparisons: use what is less.
    if kh * kw <= kh + kw + 1:
        return _backward(d, x, *window)
    # the first maximum of a window is in the first row whose own maximum is the largest: find the row, then the place in it
    row = (1, kw), (1, sw), (0, pw), (1, dw)
    return _backward(_backward(d, _max(x, *row), (kh, 1), (sh, 1), (ph, 0), (dh, 1)), x, *row)


def _passes(kernel, stride, padding, _):
    """A sum over windows as one over their rows, then one over the columns of those: kh + kw numbers each, not kh * kw."""
    (kh, kw), (sh, sw), (ph, pw) = kernel, stride, padding
    return ((kh, 1), (sh, 1), (ph, 0), (1, 1)), ((1, kw), (1, sw), (0, pw), (1, 1))


def _weight(x, window, include, divisor):
    """What the sum over a window is multiplied with. Without include, the windows at the edges have fewer pixels."""
    size, (kernel, stride, padding, _) = x.type.shape[1:3], window
    if divisor or include:
        return const(1 / (divisor or kernel[0] * kernel[1]))
    count = [[min(h, s * i - p + k) - max(0, s * i - p) for i in range(m)]
             for h, k, s, p, m in zip(size, kernel, stride, padding, forward(size, *window)[1])]
    return const(1 / np.outer(*count)[None, None])


@op("aten.avg_pool2d.default", node=True)
def avg_pool(n, x, kernel, stride=(), padding=(0,), ceil=False, include=True, divisor=None):
    window = _window(n, x, kernel, stride, padding, ceil=ceil)
    y = x
    for one in _passes(*window):
        y = reduce(hbir.add, shifted(y, *forward(y.type.shape[1:3], *one), one[1]))
    return hbir.mul(y, _weight(x, window, include, divisor))  # avg_pool of f16 would run on the CPU


@op("aten.avg_pool2d_backward.default", node=True)
def avg_pool_backward(n, d, x, kernel, stride, padding, ceil, include, divisor):
    window = _window(n, x, kernel, stride, padding, ceil=ceil)
    d = hbir.mul(d, _weight(x, window, include, divisor))
    rows, columns = _passes(*window)
    size = x.type.shape[1:3]
    for one, size in (columns, (d.type.shape[1], size[1])), (rows, size):
        d = backward(size, *one, lambda _, at, part: reduce(hbir.add, shifted(d, at, part)))
    return d
