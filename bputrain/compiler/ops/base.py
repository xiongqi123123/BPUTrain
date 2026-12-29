"""What every operator file uses."""

import numpy as np
import torch
from hbdk4.compiler.ops import hbir

OPS = {}  # aten name -> (function, whether it takes the fx node first)


def op(name, node=False):
    def register(f):
        OPS[name] = f, node
        return f

    return register


def value(n):
    """The HBIR value of an fx node that has been lowered already; constants become f16 arrays."""
    v = n.meta["bpu"]
    return const(v) if isinstance(v, torch.Tensor) else v


def lift(shape):
    if len(shape) > 3:
        raise NotImplementedError(f"{len(shape)}-D tensor {tuple(shape)}: at most 3 dimensions are supported")
    return [1] * (3 - len(shape)) + list(shape)


def const(v):
    v = np.asarray(v, np.float16)
    v = v.reshape(lift(v.shape))
    return v[:1, :1, :1] if (v == v.flat[0]).all() else v


def transpose(x):
    return hbir.transpose(x, [0, 2, 1])
