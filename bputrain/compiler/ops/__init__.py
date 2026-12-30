"""PyTorch (aten) operators on the BPU, one file per family, forward and backward of an operator side by side.

To add one, register a function in the file it belongs to, or in a new file here; every file is picked up:

    @op("aten.relu.default")
    def relu(x):
        return hbir.relu(x)

It gets HBIR values (constants as numpy arrays) in f16, conditions as booleans: 4-D tensors in the order N,H,W,C, those of
less than 3 dimensions extended to 3-D. With @op(name, node=True) the fx node comes first, for the original shape
(node.meta["val"].shape) or an input's input (value(node.args[0].args[0])).
An operator that is not registered is an error, never a silent CPU fallback; so is one that hbdk4 puts on the CPU.
"""

import copy
import importlib
import inspect
import pkgutil

import torch
from torch.fx.node import map_arg

from .base import OPS, integers, lift, nchw, nhwc, stored, value

__all__ = ["lift", "lower", "nchw", "nhwc", "stored"]

for _file in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_file.name}")

T, *SAME = (f"aten.{n}.default" for n in ("t", "detach", "lift_fresh_copy", "clone", "alias"))
FILLED = {"aten.ones_like.default": torch.ones, "aten.zeros_like.default": torch.zeros, "aten.empty_like.default": torch.zeros}
# what x may go into if it holds integers
WITH_INTEGERS = {"embedding", "embedding_dense_backward", "view", "_unsafe_view", "reshape", "squeeze", "unsqueeze", "expand",
                 "repeat", "permute", "transpose", "t", "slice", "select", "split", "unbind", "eq", "ne", "gt", "ge", "lt", "le"}
IGNORED = {"dtype", "layout", "device", "pin_memory", "memory_format"}  # all numbers are f16


def lower(gm, values):
    """Replay a make_fx graph on HBIR values, one per placeholder; returns its outputs as a list, constants as arrays. 4-D:
    N,H,W,C."""
    g, values = copy.deepcopy(gm.graph), iter(values)
    for n in list(g.nodes):  # drop what changes nothing, also t(t(x))
        if str(n.target) in SAME:
            n.replace_all_uses_with(n.args[0])
        elif str(n.target) == T == str(n.args[0].target):
            n.replace_all_uses_with(n.args[0].args[0])
    g.eliminate_dead_code()

    fixed, calls = set(), set()  # nodes that are constants, and the operators of the others
    for n in g.nodes:
        random = torch.Tag.nondeterministic_seeded in getattr(n.target, "tags", ())  # as a constant, the same in every step
        if n.op == "get_attr" or n.op == "call_function" and not random and (
                str(n.target) in FILLED or fixed.issuperset(n.all_input_nodes)):
            fixed.add(n)
        elif n.op == "call_function":
            calls.add(str(n.target))
    if bad := sorted(calls - OPS.keys()):
        raise NotImplementedError(f"no BPU lowering for: {', '.join(bad)}")
    for n in g.nodes:
        name = str(n.target)
        if n.op == "output":
            r = n.args[0]
            return [value(a) for a in (r if isinstance(r, (list, tuple)) else [r])]
        if n.op == "placeholder":
            v = next(values)
        elif n.op == "get_attr":  # a constant or a buffer of the model
            v = n.meta["val"] = getattr(gm, n.target)
        elif name in FILLED:
            v = FILLED[name](n.meta["val"].shape)
        elif n in fixed:
            v = n.target(*map_arg(n.args, lambda a: a.meta["bpu"]), **n.kwargs)
        else:
            if any(integers(a.meta["bpu"]) for a in n.all_input_nodes) and name.split(".")[1] not in WITH_INTEGERS:
                raise NotImplementedError(f"{name} of integers: they can only be compared or go into nn.Embedding")
            f, node = OPS[name]
            args, kwargs = map_arg(n.args, value), {k: v for k, v in n.kwargs.items() if k not in IGNORED}
            if kwargs.keys() - inspect.signature(f).parameters.keys():
                raise NotImplementedError(f"no BPU lowering for: {n.format_node()}")
            v = f(n, *args, **kwargs) if node else f(*args, **kwargs)
        n.meta["bpu"] = v
