"""Functions of one number as tables: hbir.tanh, log, erf and others would run on the CPU.

One instruction cuts x into neighboring ranges of any size and each of them into 32 equal pieces, with a line for each.
Left and right of them are two more lines. The tables are for all f16 numbers and made from the PyTorch function itself.
"""

import functools

import numpy as np
import torch
from hbdk4.compiler import ir
from hbdk4.compiler.ops import hbir

PIECES = 32
FAR = 65504.0  # largest f16 number


def f16(v):
    return np.clip(np.nan_to_num(v), -FAR, FAR).astype(np.float16).astype(float)


def _fit(f, a, b):
    """The ranges a..b: t = along * x + start goes from 2 to 4, and piece i, from t = 2 + i / 16 on, is slope * t + offset.
    What follows a rounded number makes up for it, so that f16 is enough for all of them."""
    along = f16(2 / (b - a))
    start = f16(2 - along * a)
    t = 2 + np.arange(2 * PIECES + 1) / PIECES  # ends and middles of the pieces
    inside = 1e-7 * (b - a)  # f may jump at a or b
    y = f(np.clip((t - start[:, None]) / along[:, None], (a + inside)[:, None], (b - inside)[:, None]))
    left, middle, right = y[:, :-1:2], y[:, 1::2], y[:, 2::2]
    slope = f16((right - left) * PIECES / 2)
    return along, start, slope, f16((left + right) / 4 + middle / 2 - slope * t[1::2])


def _line(f, a, b):
    """The lines through a and b: slope, offset."""
    slope = np.divide(f(b) - f(a), b - a, out=np.zeros_like(a), where=a != b)
    return f16(slope), f16(f(b) - slope * b)


def table(f, count, floor):
    """The arguments of hbir.nash_flt_f16 for f with this many ranges, and the largest error relative to |f| + floor. The
    limits of the ranges are those among many candidates that make it the smallest. Where f is not defined, anything goes."""
    def error(want, slope, t, offset, valid):
        y = slope * t
        y = np.clip(np.where(np.abs(y) > FAR, np.copysign(np.inf, y), y) + offset, -FAR, FAR)  # slope * t may overflow
        want = np.clip(want, -FAR, FAR)
        return np.where(valid & ~np.isnan(want), np.abs(y - want) / (np.abs(want) + floor), 0).max(1)

    c = np.unique(f16(np.concatenate([np.geomspace(2.0**-14, FAR, 61), np.geomspace(2.0**-6, 32, 60)])))
    mirror = next((m for m, s in (("YSYM", 1), ("CSYM", -1)) if np.allclose(f(-c), s * f(c), 1e-9, 1e-12)), "ASYM")
    c = np.concatenate([[0], c] if mirror != "ASYM" else [-c[::-1], [0], c])
    n, near = len(c), np.sort(np.concatenate([c, (c[1:] + c[:-1]) / 2]))  # f may bend in a small part of a range
    everywhere = np.broadcast_to(near, (n, near.size))
    bends = f(everywhere[:1]).repeat(n, 0)
    cost = np.full((n, n), np.inf)
    for i in range(n - 1):
        a, b, m = c[i], c[i + 1:, None], n - 1 - i
        along, start, slope, offset = _fit(f, a, c[i + 1:])
        x = f16(a + (b - a) * (np.arange(5 * PIECES) + 0.5) / (5 * PIECES))
        want, valid = np.concatenate([f(x), bends[:m]], 1), np.concatenate([x >= a, (near >= a) & (near <= b)], 1)
        t = f16(along[:, None] * np.concatenate([x, everywhere[:m]], 1) + start[:, None])
        k = np.clip((t - 2) * PIECES / 2, 0, PIECES - 1).astype(int)
        cost[i, i + 1:] = error(want, np.take_along_axis(slope, k, 1), t, np.take_along_axis(offset, k, 1), valid)
    far = np.full((n, 1), FAR)
    kl, ol = _line(f, *((c[:, None], 0 * far) if c[0] == 0 else (-far / 2, -far)))
    kr, or_ = _line(f, far / 2, far)  # exact where f comes close to a line
    first, last = error(bends, kl, near, ol, near < c[:, None]), error(bends, kr, near, or_, near > c[:, None])
    best, steps = first, []  # best[j]: the error up to c[j] with the ranges so far
    for _ in range(count):
        total = np.maximum(best[:, None], cost)
        steps.append(total.argmin(0))
        best = total.min(0)
    best = np.maximum(best, last)
    limits = [best.argmin()]
    for s in reversed(steps):
        limits.append(s[limits[-1]])
    limits.reverse()
    along, start, slope, offset = _fit(f, c[limits[:-1]], c[limits[1:]])
    at = limits[0], 0
    ranges = np.stack([[ol[at], *start, or_[at]], [kl[at], *along, kr[at]], [*c[limits], FAR]], 1).astype(np.float32)
    return ranges, np.stack([slope, offset], -1).reshape(count, -1).astype(np.float16), mirror, best.min()


def numbers(f, args=(), derivative=False):
    """f(x, *args) or its derivative as a function of f64 arrays."""
    def g(x):
        x = torch.from_numpy(np.array(x, np.float64)).requires_grad_(derivative)
        y = f(x, *args)
        return np.clip((torch.autograd.grad(y.sum(), x)[0] if derivative else y).numpy(), -1e9, 1e9)  # finite

    return g


@functools.lru_cache(None)
def _made(f, args, derivative, count, floor):
    *made, error = table(numbers(f, args, derivative), count, floor)
    if error > 0.02:
        name = f.__name__.strip("_") + (" backward" if derivative else "")
        raise NotImplementedError(f"{name} with {args}: a table of {count} ranges would be off by {error:.0%}")
    return made


def lut(f, x, *args, derivative=False, count=6, floor=0.005):
    """f(x, *args) for a PyTorch function f, or its derivative. The error relative to |result| + floor is about the same
    everywhere. 6 ranges take one instruction, 12 three."""
    ranges, entry, mirror = _made(f, args, derivative, count, floor)
    return hbir.nash_flt_f16(x, ranges, entry, symmetricMode=mirror, output_type=ir.F16Type.get())
