"""2-D convolution. x is (N,H,W,C), w (O,kh,kw,C/groups), d = dL/dy."""

import functools

import numpy as np
from hbdk4.compiler.ops import hbir

from ...targets import TARGETS
from .base import lift, op, transpose
from .mac import WIDEST, floor, int8, mac, product, quantized, relative, times
from .window import forward, pair, shifted, weave

ROW = 4096  # dL/dw: pixels per product. Shorter: more partial sums in memory, and hbdk4 fails on some shapes
FIT = min(t.l2m for t in TARGETS.values()) * 2**20  # dL/dw: bytes to work on at once, more would leave L2 and come back


def _conv(x, w, first, size, stride, dilation, groups):
    """y[r, s] = the sum over (i, j) of x[first + stride * (r, s) + dilation * (i, j)] * w[i, j], x being 0 outside.
    x and w are from quantized, or w without scales."""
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
    scale = hbir.reshape(tx, [n, 1, 1, 1])
    return hbir.mul(y, scale if tw is None else hbir.mul(scale, hbir.reshape(tw, [1, 1, 1, o])))


def _window(n, x, w, stride, padding, dilation, transposed):
    if len(x.type.shape) != 4 or transposed:
        raise NotImplementedError(f"{n.target}: only 2-D convolutions, not transposed, are supported")
    return x.type.shape[1:3], w.type.shape[1:3], pair(stride), pair(padding), pair(dilation)


@op("aten.convolution.default", node=True)
def convolution(n, x, w, bias, stride, padding, dilation, transposed, _, groups):
    window = _, _, stride, padding, dilation = _window(n, x, w, stride, padding, dilation, transposed)
    y = _conv(quantized(n.args[0]), quantized(n.args[1]), [-p for p in padding], forward(*window)[1], stride, dilation, groups)
    return y if bias is None else hbir.add(y, hbir.reshape(bias, [1, 1, 1, w.type.shape[0]]))


@op("aten.convolution_backward.default", node=True)
def convolution_backward(n, d, x, w, bias, stride, padding, dilation, transposed, _, groups, mask):
    window = image, _, stride, padding, dilation = _window(n, x, w, stride, padding, dilation, transposed)
    (b, *size, o), (_, *kernel, c) = d.type.shape, w.type.shape
    k, pixels, dx = kernel[0] * kernel[1], size[0] * size[1], None
    (qx, tx), (qw, tw) = quantized(n.args[1]), quantized(n.args[2])
    peak = hbir.reduce_max(hbir.abs(d), [1, 2])  # of every image and channel; both products scale d with it
    if mask[0]:  # a convolution of d, with zeros between its pixels if the stride is not 1, and the kernel turned around
        part, most = relative(tw)
        part = hbir.reshape(part, [1, 1, 1, o])
        top = floor(hbir.reduce_max(hbir.mul(peak, part), [3]))
        q, out = int8(d, hbir.mul(part, hbir.reciprocal(top))), o // groups
        for dim in (2, 1):
            q = weave([q] + [None] * (stride[dim - 1] - 1), dim, np.int8)
        wt = transpose(hbir.reshape(qw, [groups, out, k, c]), [0, 3, 2, 1])
        wt = hbir.concat([hbir.slice(wt, begin=[0, 0, i, 0], end=[groups, c, i + 1, out], step=[1] * 4)
                          for i in reversed(range(k))], 2)  # hbir.flip would run on the CPU
        first = [p - e * (s - 1) for p, e, s in zip(padding, dilation, kernel)]
        wt = hbir.reshape(wt, [groups * c, *kernel, out])
        dx = _conv((q, times(top, most)), (wt, None), first, image, (1, 1), dilation, groups)

    # every pixel of the window against every output channel, a few images per product, then the sum over these parts;
    # the parts take turns if the windows of all images are too large
    images = max(i for i in range(1, b + 1) if b % i == 0 and (i == 1 or i * pixels <= ROW))
    parts, row = b // images, images * pixels
    part, most = relative(tx)
    part = hbir.reshape(part, [parts, images, 1, 1])
    top = floor(hbir.reduce_max(hbir.mul(hbir.reshape(peak, [parts, images, 1, o]), part), [1]))
    dt = int8(d, hbir.reshape(hbir.mul(part, hbir.reciprocal(top)), [b, 1, 1, o]))
    top = times(hbir.reshape(top, [parts, o, 1]), most)
    turns = min(t for t in range(1, parts + 1) if parts % t == 0 and (t == parts or b // t * pixels * k * groups * c <= FIT))
    parts //= turns

    def share(turn):
        def cut(v):
            n, *rest = v.type.shape
            n //= turns
            return hbir.slice(v, begin=[turn * n] + [0] * len(rest), end=[turn * n + n, *rest], step=[1] * (len(rest) + 1))

        dn, tn, xn = (cut(v) if turns > 1 else v for v in (dt, top, qx))
        dn = hbir.reshape(transpose(hbir.reshape(dn, [parts, row, o])), [parts * groups, o // groups, row])
        q = hbir.concat(shifted(xn, *forward(*window), stride), 3)
        if groups > 1:
            q = transpose(hbir.reshape(q, [parts * row, k, groups, c]), [0, 2, 1, 3])
        q = hbir.reshape(transpose(hbir.reshape(q, [parts, row, groups * k * c])), [parts * groups, k * c, row])
        g = product((dn, hbir.reshape(tn, [parts * groups, o // groups, 1])), (q, None))
        return hbir.reduce_sum(hbir.reshape(g, [parts, o, k * c]), [0])

    dw = hbir.reshape(functools.reduce(hbir.add, map(share, range(turns))), w.type.shape)
    db = hbir.reshape(hbir.reduce_sum(hbir.reduce_sum(d, [1, 2]), [0]), lift([o])) if mask[2] else None
    return dx, dw, db
