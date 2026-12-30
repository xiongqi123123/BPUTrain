"""2-D convolution. x is (N,H,W,C), w (O,kh,kw,C/groups), d = dL/dy."""

import numpy as np
from hbdk4.compiler.ops import hbir

from .base import lift, op, transpose
from .mac import WIDEST, mac, product, quantize
from .window import forward, pair, shifted, weave

ROW = 1024  # dL/dw: pixels per product. Shorter: more partial sums in memory; longer: hbdk4 takes too long or fails


def _int8(x, images=1):
    """quantize with one scale for every row of w, or for so many images, whose shifted copies then share it."""
    n, h, w, c = x.type.shape
    q, top = quantize(hbir.reshape(x, [1, n // images, images * h * w * c]))
    return hbir.reshape(q, [n, h, w, c]), top


def _conv(x, w, first, size, stride, dilation, groups):
    """y[r, s] = the sum over (i, j) of x[first + stride * (r, s) + dilation * (i, j)] * w[i, j], x being 0 outside."""
    (x, tx), (w, tw) = x, w
    n, (o, kh, kw, c) = x.type.shape[0], w.type.shape
    # the rows of the kernel become channels, and its columns too if there are too many for mac
    wide = kw > WIDEST
    at = [(first[0] + i * dilation[0], first[1] + j * dilation[1]) for i in range(kh) for j in range(kw if wide else 1)]
    width = size[1] if wide else stride[1] * (size[1] - 1) + dilation[1] * (kw - 1) + 1
    x = hbir.concat(shifted(x, at, (size[0], width), (stride[0], stride[1] if wide else 1)), 3)
    if groups > 1:
        x = transpose(hbir.reshape(x, [n * size[0] * width, len(at), groups, c]), [0, 2, 1, 3])
        x = hbir.reshape(x, [n, size[0], width, len(at) * groups * c])
    w = hbir.reshape(w if wide else transpose(w, [0, 2, 1, 3]), [o, 1, 1 if wide else kw, len(at) * c])
    y = mac(x, w, *((1, 1) if wide else (stride[1], dilation[1])), groups)
    return hbir.mul(hbir.mul(y, hbir.reshape(tx, [n, 1, 1, 1])), hbir.reshape(tw, [1, 1, 1, o]))


def _window(n, x, w, stride, padding, dilation, transposed):
    if len(x.type.shape) != 4 or transposed:
        raise NotImplementedError(f"{n.target}: only 2-D convolutions, not transposed, are supported")
    return x.type.shape[1:3], w.type.shape[1:3], pair(stride), pair(padding), pair(dilation)


@op("aten.convolution.default", node=True)
def convolution(n, x, w, bias, stride, padding, dilation, transposed, _, groups):
    window = _, _, stride, padding, dilation = _window(n, x, w, stride, padding, dilation, transposed)
    y = _conv(_int8(x), _int8(w), [-p for p in padding], forward(*window)[1], stride, dilation, groups)
    return y if bias is None else hbir.add(y, hbir.reshape(bias, [1, 1, 1, w.type.shape[0]]))


@op("aten.convolution_backward.default", node=True)
def convolution_backward(n, d, x, w, bias, stride, padding, dilation, transposed, _, groups, mask):
    window = image, _, stride, padding, dilation = _window(n, x, w, stride, padding, dilation, transposed)
    (b, *size, o), (_, *kernel, c) = d.type.shape, w.type.shape
    k, pixels, dx = kernel[0] * kernel[1], size[0] * size[1], None
    if mask[0]:  # a convolution of d, with zeros between its pixels if the stride is not 1, and the kernel turned around
        out = o // groups
        wt = transpose(hbir.reshape(w, [groups, out, k, c]), [0, 3, 2, 1])
        wt = hbir.concat([hbir.slice(wt, begin=[0, 0, i, 0], end=[groups, c, i + 1, out], step=[1] * 4)
                          for i in reversed(range(k))], 2)  # hbir.flip would run on the CPU
        wt = hbir.reshape(wt, [groups * c, *kernel, out])
        q, top = _int8(d)
        for dim in (2, 1):
            q = weave([q] + [None] * (stride[dim - 1] - 1), dim, np.int8)
        first = [p - e * (s - 1) for p, e, s in zip(padding, dilation, kernel)]
        dx = _conv((q, top), _int8(wt), first, image, (1, 1), dilation, groups)

    # every pixel of the window against every output channel, a few images at a time, then the sum over these parts
    images = max(i for i in range(1, b + 1) if b % i == 0 and (i == 1 or i * pixels <= ROW))
    parts, row = b // images, images * pixels
    q, top = _int8(x, images)
    q = hbir.concat(shifted(q, *forward(*window), stride), 3)
    if groups > 1:
        q = transpose(hbir.reshape(q, [b * pixels, k, groups, c]), [0, 2, 1, 3])
    q = hbir.reshape(transpose(hbir.reshape(q, [parts, row, groups * k * c])), [parts * groups, k * c, row])
    top = hbir.reshape(hbir.tile(hbir.reshape(top, [parts, 1, 1]), [1, groups, 1]), [parts * groups, 1, 1])
    dt = hbir.reshape(transpose(hbir.reshape(d, [parts, row, o])), [parts * groups, o // groups, row])
    g = hbir.reshape(product(quantize(dt), (q, top)), [parts, o, k * c])
    dw = hbir.reshape(hbir.reduce_sum(g, [0]), w.type.shape)
    db = hbir.reshape(hbir.reduce_sum(hbir.reduce_sum(d, [1, 2]), [0]), lift([o])) if mask[2] else None
    return dx, dw, db
