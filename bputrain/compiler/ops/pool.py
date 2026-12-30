"""Pooling, on (N,H,W,C)."""

from functools import reduce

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
