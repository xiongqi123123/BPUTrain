"""Bilinear upsampling by whole factors, rows and then columns, on (N,H,W,C)."""

from functools import reduce

from hbdk4.compiler.ops import hbir

from .base import const, op
from .shape import _cut, _place, _shape
from .window import weave


def _phases(n, old, new, align, scales):
    """For rows and columns: how far after input pixel m, in pixels, the output pixels times * m + 0, 1, ... are. scales:
    one list or two numbers, None where not given; PyTorch takes them, not the sizes, for where it samples."""
    times = [b // a for a, b in zip(old, new)]
    scales = [s for v in scales for s in (v if isinstance(v, (list, tuple)) else [v])]
    if align or [a * t for a, t in zip(old, times)] != list(new) or any(s not in (None, t) for s, t in zip(scales, times)):
        raise NotImplementedError(f"{n.target}: from {old} to {new}, align_corners={align}, scale factors {scales}: only "
                                  "whole scale factors with align_corners=False are supported")
    return [[(i + 0.5) / t - 0.5 for i in range(t)] for t in times]


@op("aten.upsample_bilinear2d.default", node=True)
@op("aten.upsample_bilinear2d.vec", node=True)
def upsample(n, x, _, align, *scales):
    for at, phases in enumerate(_phases(n, _shape(n.args[0])[2:], _shape(n)[2:], align, scales), 1):
        size, before, after = x.type.shape[at], x, x
        if size > 1:  # the pixels at the edges are their own neighbors
            before = hbir.concat([_cut(x, at, 0, 1), _cut(x, at, 0, size - 1)], at)
            after = hbir.concat([_cut(x, at, 1, size), _cut(x, at, size - 1, size)], at)
        x = weave([hbir.add(hbir.mul(x, const(1 - abs(t))), hbir.mul(before if t < 0 else after, const(abs(t)))) if t else x
                   for t in phases], at)
    return x


@op("aten.upsample_bilinear2d_backward.default", node=True)
@op("aten.upsample_bilinear2d_backward.vec", node=True)
def upsample_backward(n, d, _, old, align, *scales):
    phases = _phases(n, old[2:], _shape(n.args[0])[2:], align, scales)
    for at in (2, 1):
        size, full = old[at + 1], d.type.shape[at]
        parts = [(t, _cut(d, at, i, full, len(phases[at - 1]))) for i, t in enumerate(phases[at - 1])]
        total = lambda some: reduce(hbir.add, [hbir.mul(p, const(w)) if w < 1 else p for w, p in some])
        d = total([(1 - abs(t), p) for t, p in parts])
        for some, edge, inner, to in (([(-t, p) for t, p in parts if t < 0], 0, 1, 0),
                                      ([(t, p) for t, p in parts if t > 0], size - 1, 0, 1)):
            if some and size > 1:  # what a pixel gave to the one after it, or before it, and to itself at the edge
                v = total(some)
                d = hbir.add(d, _place(_cut(v, at, inner, inner + size - 1), at, size, to))
                d = hbir.add(d, _place(_cut(v, at, edge, edge + 1), at, size, edge))
            elif some:
                d = hbir.add(d, total(some))
    return d
