"""Pooling, on (N,H,W,C)."""

from functools import reduce

from hbdk4.compiler.ops import hbir

from .base import const, op
from .window import backward, forward, pair, shifted


def _args(n, x, kernel, stride=(), padding=(0,), dilation=(1,), ceil=False):
    if len(x.type.shape) != 4 or ceil:
        raise NotImplementedError(f"{n.target}: only 2-D pooling without ceil_mode is supported")
    kernel = pair(kernel)
    window = x.type.shape[1:3], kernel, pair(stride, kernel), pair(padding), pair(dilation)
    _, _, stride, (ph, pw), dilation = window
    return window, hbir.max_pool(x, tuple(kernel), tuple(stride), (ph, pw, ph, pw), tuple(dilation))


@op("aten.max_pool2d_with_indices.default", node=True)
def max_pool(n, x, *args):
    return _args(n, x, *args)[1], None  # no indices: backward finds the maxima again


@op("aten.max_pool2d_with_indices_backward.default", node=True)
def max_pool_backward(n, d, x, kernel, stride, padding, dilation, ceil, _):
    """d goes to the first maximum of every window, as in PyTorch."""
    (window, top), zero, parts = _args(n, x, kernel, stride, padding, dilation, ceil), const(0), []
    for v in shifted(x, *forward(*window), window[2], fill=-65504.0):
        hit = hbir.greater_equal(v, top)
        parts.append(hbir.where(hit, d, zero))
        d = hbir.where(hit, zero, d)

    def image(positions, at, size):
        return reduce(hbir.add, [shifted(parts[i], [o], size)[0] for i, o in zip(positions, at)])

    return backward(*window, image)
