"""2-D convolution. x is (N,H,W,C), w (O,kh,kw,C/groups), d = dL/dy."""

import functools

import numpy as np
from hbdk4.compiler.ops import hbir

from ...targets import TARGETS
from .base import const, lift, op, transpose
from .mac import WIDEST, after, floor, halves, int8, mac, product, quantized, relative, times
from .window import forward, pair, weave, windows

# mac takes time per image and weight on top of that per pixel. 16 images of 4 x 4 pixels, 512 channels in and out, 3 x 3:
# 100 us, as one image of 64 x 4 pixels 72 us, and with all 9 pixels of the window as channels 45 us. 8 x 8 gains nothing
TINY = 16
ROW = 4096  # dL/dw: pixels per product. Shorter: more partial sums in memory, and hbdk4 fails on some shapes
MOST = 16384  # ... of a single image. b30.conv2d takes no more channels in each of several groups
# dL/dw: the windows, kh * kw times as large as x, could be ready long before d. If they do not fit into L2 until then, next
# to the result in f16, they go to DDR and back, 25 ns per KB each way, so they wait for d. Small ones fill the gaps of other
# work and should not: with a quarter of L2 as the limit, a small detector takes 3% less time than with half of it, and 1.6%
# less than if all of them wait
L2 = min(t.l2m for t in TARGETS.values()) * 2**20


def _conv(x, w, first, size, stride, dilation, groups, turned=False):
    """y[r, s] = the sum over (i, j) of x[first + stride * (r, s) + dilation * (i, j)] * w[i, j], x being 0 outside.
    x and w are from quantized, or w without scales. turned: with the kernel turned around, w[kh - 1 - i, kw - 1 - j]."""
    (x, tx), (w, tw) = x, w
    n, (o, kh, kw, c) = x.type.shape[0], w.type.shape
    # the rows of the kernel become channels, and its columns too if there are too many for mac or if the images are tiny
    tiny = size[0] * size[1] <= TINY
    # and hbdk4 crashes on groups with both stride and dilation in b30.conv2d
    wide = kw > WIDEST or tiny or groups > 1 and min(stride[1], dilation[1]) > 1
    rows, columns = ([f + i * d for i in range(k)] for f, d, k in zip(first, dilation, (kh, kw if wide else 1)))
    if turned:  # what becomes channels only needs another order of x
        rows.reverse(), columns.reverse()
        if not wide and kw > 1:  # hbir.flip would run on the CPU
            w = hbir.concat([hbir.slice(w, begin=[0, 0, j, 0], end=[o, kh, j + 1, c], step=[1] * 4) for j in reversed(range(kw))], 2)
    k = len(rows) * len(columns)
    width = size[1] if wide else stride[1] * (size[1] - 1) + dilation[1] * (kw - 1) + 1
    x = windows(x, rows, columns, (size[0], width), (stride[0], stride[1] if wide else 1))
    if groups > 1:
        x = transpose(hbir.reshape(x, [n * size[0] * width, k, groups, c]), [0, 2, 1, 3])
        x = hbir.reshape(x, [n, size[0], width, k * groups * c])
    w = hbir.reshape(w if wide else transpose(w, [0, 2, 1, 3]), [o, 1, 1 if wide else kw, k * c])
    if tiny:  # all images as one
        x = hbir.reshape(x, [1, n * size[0], width, k * groups * c])
    y = mac(x, w, *((1, 1) if wide else (stride[1], dilation[1])), groups)
    if tiny:
        y = hbir.reshape(y, [n, *size, o])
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


def _both(x):
    """The first half of x plus the second. The same as reduce_sum, which takes longer."""
    n, *rest = x.type.shape
    return hbir.add(*(hbir.slice(x, [i, *[0] * len(rest)], [i + n // 2, *rest], [1] * (1 + len(rest))) for i in (0, n // 2)))


def averaged(n):
    """Whether every way from the convolution of this convolution_backward to the loss goes through a mean over all pixels, so
    that dL/dy is about as large at each of them. Weights of the pixels in front of the mean may still make it uneven."""
    def reach(nodes, step):
        seen = set()
        while nodes:
            if (m := nodes.pop()) not in seen:
                seen.add(m)
                nodes += step(m)
        return seen

    def mean(m):
        return str(m.target) == "aten.mean.dim" and m.args[0].meta["val"].dim() == 4 and {d % 4 for d in m.args[1] or ()} >= {2, 3}

    loss = [*n.graph.nodes][-1].args[0][0]
    forward = reach([loss], lambda m: m.all_input_nodes)
    same = [m for m in n.args[1].users if m in forward and m.args[:2] == n.args[1:3]]
    return bool(same) and loss not in reach(same, lambda m: [u for u in m.users if u in forward and not mean(u)])


@op("aten.convolution_backward.default", node=True)
def convolution_backward(n, d, x, w, bias, stride, padding, dilation, transposed, _, groups, mask):
    window = image, _, stride, padding, dilation = _window(n, x, w, stride, padding, dilation, transposed)
    (b, *size, o), (_, *kernel, c) = d.type.shape, w.type.shape
    k, pixels, dx = kernel[0] * kernel[1], size[0] * size[1], None
    (qx, tx), (qw, tw) = quantized(n.args[1]), quantized(n.args[2])
    peak = hbir.reduce_max(hbir.abs(d), [1, 2])  # of every image and channel; both products scale d with it
    # Most of d may be far smaller than its peak, and of one sign: the background, for a detector. One int8 makes 0 of that,
    # but it adds up, in w and in the bias of the layer before, until the variance of some channels runs away. In tiny images
    # there is little to add up
    fine = 1 + (pixels > TINY)  # times int8
    # dL/dx takes more time than dL/dw, and one int8 is enough if d comes from a mean. Its sum over the pixels was off by up
    # to 11% of that of |dL/dx| in the last layers of a detector, by 0.1% there with a mean before the loss, and by 0.2% in
    # ResNet-18
    twice = fine > 1 and not averaged(n)
    if mask[0]:  # a convolution of d, with zeros between its pixels if the stride is not 1, and the kernel turned around
        part, most = relative(tw)
        top = floor(hbir.reduce_max(hbir.mul(peak, part), [3]))
        factor, top, out = hbir.mul(part, hbir.reciprocal(top)), times(top, most), o // groups
        q = halves(d, factor, 0) if twice else int8(d, factor)
        if twice:
            top = hbir.concat([top, hbir.mul(top, const(1 / 254))], 3)
        for dim in (2, 1):
            q = weave([q] + [None] * (stride[dim - 1] - 1), dim, np.int8)
        wt = hbir.reshape(transpose(hbir.reshape(qw, [groups, out, k, c]), [0, 3, 2, 1]), [groups * c, *kernel, out])
        first = [p - e * (s - 1) for p, e, s in zip(padding, dilation, kernel)]
        dx = _conv((q, top), (wt, None), first, image, (1, 1), dilation, groups, turned=True)
        if twice:
            dx = _both(dx)

    # every pixel of the window against every output channel, a few images per product, then the sum over these parts;
    # the parts take turns if the windows of all images are too large
    images = max(i for i in range(1, b + 1) if b % i == 0 and (i == 1 or i * pixels <= ROW))
    parts = b // images
    part, most = relative(tx)
    part = hbir.reshape(part, [parts, images, 1, 1])
    top = floor(hbir.reduce_max(hbir.mul(hbir.reshape(peak, [parts, images, 1, o]), part), [1]))
    factor = hbir.reshape(hbir.mul(part, hbir.reciprocal(top)), [b, 1, 1, o])
    dt = halves(d, factor, 3) if fine > 1 else int8(d, factor)
    top = hbir.reshape(times(top, most), [parts, 1, 1, o])
    spread = b * pixels * k * groups * c
    turns = min(t for t in range(1, parts + 1) if parts % t == 0 and (t == parts or spread // t <= L2))
    cut = min(i for i in range(1, images * pixels + 1) if images * pixels % i == 0 and images * pixels // i <= MOST)
    parts, row = parts // turns, images * pixels // cut
    many = parts * cut  # products per turn

    def share(turn):
        def take(v):
            n, *rest = v.type.shape
            n //= turns
            return hbir.slice(v, begin=[turn * n, *[0] * len(rest)], end=[turn * n + n, *rest], step=[1] * (1 + len(rest)))

        dn, tn, xn = (take(v) if turns > 1 else v for v in (dt, top, qx))
        if spread + 2 * o * k * c > L2 // 4:
            xn = after(xn, dn)
        q = windows(xn, *([e * i - p for i in range(s)] for e, p, s in zip(dilation, padding, kernel)), size, stride)
        if groups > 1:
            q = transpose(hbir.reshape(q, [many * row, k, groups, c]), [0, 2, 1, 3])
        q = hbir.reshape(transpose(hbir.reshape(q, [many, row, groups * k * c])), [many * groups, k * c, row])
        dn = transpose(hbir.reshape(dn, [many, row, fine * o]))
        if groups > 1 and fine > 1:
            dn = transpose(hbir.reshape(dn, [many, fine, groups, o // groups * row]), [0, 2, 1, 3])
        dn = hbir.reshape(dn, [many * groups, fine * o // groups, row])
        if cut > 1:
            tn = hbir.concat([hbir.reshape(tn, [parts, 1, o])] * cut, 1)
        tn = hbir.reshape(tn, [many * groups, o // groups, 1])
        if fine > 1:
            tn = hbir.concat([tn, hbir.mul(tn, const(1 / 254))], 1)
        g = product((dn, tn), (q, None))
        if groups > 1 and fine > 1:
            g = transpose(hbir.reshape(g, [many, groups, fine, o // groups * k * c]), [0, 2, 1, 3])
        g = hbir.reshape(g, [many * fine, o, k * c])
        return _both(g) if many * fine == 2 else hbir.reduce_sum(g, [0])

    dw = hbir.reshape(functools.reduce(hbir.add, map(share, range(turns))), w.type.shape)
    db = hbir.reshape(hbir.reduce_sum(hbir.reduce_sum(d, [1, 2]), [0]), lift([o])) if mask[2] else None
    return dx, dw, db
