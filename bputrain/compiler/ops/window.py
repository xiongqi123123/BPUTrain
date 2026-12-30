"""What convolution and pooling share: an output pixel looks at a window of input pixels, and backward the other way
round. Kernel size, stride, padding and dilation only decide which pixels these are. Images are (N,H,W,C).
"""

import math

import numpy as np
from hbdk4.compiler.ops import hbir


def pair(v, default=None):
    v = list(v) or default
    return v * 2 if len(v) == 1 else v


def shifted(x, at, size, step=(1, 1), fill=0.0):
    """For every offset (i, j) in at the image x[:, i + step * r, j + step * c] for r, c < size, with fill around x."""
    n, *hw, c = x.type.shape
    first, last = [min(o) for o in zip(*at)], [max(o) for o in zip(*at)]
    low = [max(0, -o) for o in first]
    high = [max(0, o + s * (m - 1) + 1 - h) for o, s, m, h in zip(last, step, size, hw)]
    if any(low + high):
        x = hbir.pad(x, begin=[0, *low, 0], end=[0, *high, 0], padValue=fill)
    begin = [[o + l for o, l in zip(ij, low)] for ij in at]
    return [hbir.slice(x, begin=[0, *b, 0], end=[n, *(o + s * (m - 1) + 1 for o, s, m in zip(b, step, size)), c],
                       step=[1, *step, 1]) for b in begin]


def windows(x, rows, columns, size, step=(1, 1)):
    """The images shifted(x, (i, j), size, step) for i in rows for j in columns as the channels of one."""
    def across(x):
        return hbir.concat(shifted(x, [(0, j) for j in columns], (x.type.shape[1], size[1]), (1, step[1])), 3)

    def down(x):
        return hbir.concat(shifted(x, [(i, 0) for i in rows], (size[0], x.type.shape[2]), (step[0], 1)), 3)

    # all columns, then all rows of them, takes fewer slices than every pixel for itself. A single column comes last: hbdk4
    # writes an image with zeros on all four sides to memory, up to 32 times as large as it is
    return down(across(x)) if len(columns) > 1 else across(down(x))


def forward(size, kernel, stride, pad, dilation):
    """The offsets of the window's pixels, for shifted(x, offsets, size of the output, stride)."""
    at = [(i * dilation[0] - pad[0], j * dilation[1] - pad[1]) for i in range(kernel[0]) for j in range(kernel[1])]
    return at, [(h + 2 * p - d * (k - 1) - 1) // s + 1 for h, k, s, p, d in zip(size, kernel, stride, pad, dilation)]


def backward(size, kernel, stride, pad, dilation, image):
    """Put together an image of this size from what image(positions, offsets, size) returns for each of its parts.

    The pixels a + stride * m, m = 0, 1, ... are one part: they are in the windows m + offset, at these positions.
    """
    part = [math.ceil(h / s) for h, s in zip(size, stride)]
    at = [[[(i, (a + p - i * d) // s) for i in range(k) if (a + p - i * d) % s == 0] for a in range(s)]
          for k, s, p, d in zip(kernel, stride, pad, dilation)]
    rows = []
    for ys in at[0]:
        row = [image([i * kernel[1] + j for i, _ in ys for j, _ in xs], [(y, x) for _, y in ys for _, x in xs], part)
               if ys and xs else None for xs in at[1]]
        rows.append(weave(row, 2))
    x = weave(rows, 1)
    n, *full, c = x.type.shape
    return x if full == list(size) else hbir.slice(x, begin=[0, 0, 0, 0], end=[n, *size, c], step=[1, 1, 1, 1])


def weave(parts, dim, dtype=np.float16):
    """Images to one that takes a row (dim 1) or column (dim 2) from each in turn; None is an image of zeros."""
    if len(parts) == 1 or not any(parts):
        return parts[0]
    shape = next(p for p in parts if p).type.shape
    x = hbir.concat([p or np.zeros(shape, dtype) for p in parts], dim + 1)
    return hbir.reshape(x, [s * len(parts) if i == dim else s for i, s in enumerate(shape)])
