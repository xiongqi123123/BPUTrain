"""PyTorch (aten) operators on the BPU, one file per family, forward and backward of an operator side by side.

To add one, register a function in the file it belongs to, or in a new file here; every file is picked up:

    @op("aten.relu.default")
    def relu(x):
        return hbir.relu(x)

It gets HBIR values (constants as numpy arrays) in f16: 4-D tensors in the order N,H,W,C, others extended to 3-D. With
@op(name, node=True) the fx node comes first, for the original shape (node.meta["val"].shape) or an input's input
(value(node.args[0].args[0])).
An operator that is not registered is an error, never a silent CPU fallback; so is one that hbdk4 puts on the CPU.
"""

import copy
import importlib
import pkgutil

import torch
from torch.fx.node import map_arg

from .base import OPS, lift, nchw, nhwc, value

__all__ = ["lift", "lower"]

for _file in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_file.name}")

ONES, EXPAND, T, *SAME = (f"aten.{n}.default" for n in ("ones_like", "expand", "t", "detach", "lift_fresh_copy"))


def lower(gm, values):
    """Replay a make_fx graph on HBIR values, one per placeholder; returns its outputs as a list."""
    g, values = copy.deepcopy(gm.graph), iter(values)
    for n in list(g.nodes):  # drop what changes nothing, also t(t(x))
        if str(n.target) in SAME:
            n.replace_all_uses_with(n.args[0])
        elif str(n.target) == T == str(n.args[0].target):
            n.replace_all_uses_with(n.args[0].args[0])
    g.eliminate_dead_code()

    calls = {str(n.target) for n in g.nodes if n.op not in ("placeholder", "get_attr", "output")}
    if bad := sorted(calls - OPS.keys() - {ONES, EXPAND}):
        raise NotImplementedError(f"no BPU lowering for: {', '.join(bad)}")
    for n in g.nodes:
        name = str(n.target)
        if n.op == "output":
            r = n.args[0]
            return [nchw(value(a)) for a in (r if isinstance(r, (list, tuple)) else [r])]
        if n.op == "placeholder":
            v = nhwc(next(values))
        elif n.op == "get_attr":  # a constant or a buffer of the model
            v = n.meta["val"] = getattr(gm, n.target)
        elif name == ONES:
            v = torch.ones(n.meta["val"].shape)
        elif all(isinstance(a.meta["bpu"], torch.Tensor) for a in n.all_input_nodes):  # constants only
            v = n.target(*map_arg(n.args, lambda a: a.meta["bpu"]), **n.kwargs)
        elif name not in OPS or n.kwargs:
            raise NotImplementedError(f"no BPU lowering for: {n.format_node()}")
        else:
            f, node = OPS[name]
            args = map_arg(n.args, value)
            v = f(n, *args) if node else f(*args)
        n.meta["bpu"] = v
