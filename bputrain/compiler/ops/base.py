"""What every operator file uses."""

import numpy as np
import torch
from hbdk4.compiler.ops import hbir

OPS = {}  # aten name -> (function, whether it takes the fx node first)


def op(name, node=False):
    def register(f):
        if name in OPS:
            raise ValueError(f"{name} is registered twice")
        OPS[name] = f, node
        return f

    return register


def value(n):
    """The HBIR value of an fx node that has been lowered already; constants become f16 arrays."""
    v = n.meta["bpu"]
    return const(v) if isinstance(v, torch.Tensor) else v


def lift(shape):
    return [1] * (3 - len(shape)) + list(shape)


def stored(shape):
    """The shape of a parameter on the BPU, where 4-D ones are kept in the order of the operators: a kernel is (O,h,w,C)."""
    return [shape[i] for i in (0, 2, 3, 1)] if len(shape) == 4 else lift(shape)


def axis(dim, rank):
    """Where the operators here have dimension dim of a PyTorch tensor with this many dimensions."""
    return (0, 3, 1, 2)[dim] if rank == 4 else dim % rank + max(3 - rank, 0)


def integers(v):
    """Whether this is x of a model that takes integers, or a part of it."""
    return str(getattr(getattr(v, "type", None), "element_type", None)) == "si32"


def const(v, dtype=np.float16):
    v = np.asarray(v, dtype)
    if (v == v.flat[0]).all():
        return v.reshape(-1)[:1].reshape(1, 1, 1)
    return np.ascontiguousarray(v.transpose(0, 2, 3, 1)) if v.ndim == 4 else v.reshape(lift(v.shape))


def nhwc(x):
    """PyTorch's order of a 4-D tensor -> the order used by the operators here; others stay as they are."""
    return hbir.transpose(x, [0, 2, 3, 1]) if len(x.type.shape) == 4 else x


def nchw(x):
    return hbir.transpose(x, [0, 3, 1, 2]) if len(x.type.shape) == 4 else x


def transpose(x, dims=(0, 2, 1)):
    return hbir.transpose(x, list(dims))
