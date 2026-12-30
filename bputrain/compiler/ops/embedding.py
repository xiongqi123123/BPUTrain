"""nn.Embedding. Its ids are x of the model, which then holds integers, or constants such as positions."""

import numpy as np
import torch
from hbdk4.compiler.ops import hbir

from .base import lift, op
from .shape import _reshape, _shape, _whole


def _rows(n):
    """The ids of node n below each other."""
    v, count = n.meta["bpu"], n.meta["val"].numel()
    if isinstance(v, torch.Tensor):
        return v.numpy().astype(np.int32).reshape(count, 1)
    return hbir.reshape(_reshape(v, _shape(n), [count]), [count, 1])


@op("aten.embedding.default", node=True)
def embedding(n, *_):
    rows, table = _rows(n.args[1]), _shape(n.args[0])
    count, size = n.args[1].meta["val"].numel(), table[1]
    w = hbir.reshape(_whole(n.args[0], table), table)
    if isinstance(rows, np.ndarray) and (np.diff(rows[:, 0]) == 1).all():  # as positions; hbdk4 fails to gather a single one
        y = hbir.slice(w, begin=[int(rows[0, 0]), 0], end=[int(rows[-1, 0]) + 1, size], step=[1, 1])
    else:
        y = hbir.gather_nd(w, rows, 0)
    return _reshape(hbir.reshape(y, lift([count, size])), [count, size], _shape(n))


@op("aten.embedding_dense_backward.default", node=True)
def embedding_backward(n, d, _, count, padding, scale_grad_by_freq):
    if scale_grad_by_freq:
        raise NotImplementedError(f"{n.target}: scale_grad_by_freq is not supported")
    rows, size = _rows(n.args[1]), _shape(n)[1]
    flat = [n.args[1].meta["val"].numel(), size]
    d = hbir.reshape(_reshape(d, _shape(n.args[0]), flat), flat)
    if padding >= 0:
        d = hbir.where(hbir.equal(rows, np.full((1, 1), padding, np.int32)), np.zeros((1, 1), np.float16), d)
    return hbir.reshape(hbir.scatter_nd(np.zeros((count, size), np.float16), rows, d, "add"), lift([count, size]))
