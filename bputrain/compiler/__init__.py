"""x86 side: turns a PyTorch model into a training package (see targets.py) whose steps run entirely on the BPU.

PyTorch traces forward + backward of the model, ops/ translates the trace for the BPU, optim/ appends the weight update
and build.py compiles the result. The arguments have been checked by api.py.
"""

import json
import os

import numpy as np
import torch
from torch import nn
from torch.func import functional_call, grad_and_value
from torch.fx.experimental.proxy_tensor import make_fx

from ..targets import FORMAT, TARGETS
from .build import build
from .ops import lift, lower
from .optim import Optimizer, apply

__all__ = ["Optimizer", "write_package"]

TARGET = "rdk-s600"  # the only board so far; the second one makes it an argument of bt.compile


def write_package(model, reduction, optimizer, x, y, classes, out, jobs):
    """Compile training steps and prediction for model on batches shaped like x, y into directory out."""
    names, params = zip(*((n, p.detach()) for n, p in model.named_parameters()))
    onehot = nn.functional.one_hot(y.long(), classes).float()

    def forward(ps, x):
        return functional_call(model, dict(zip(names, ps)), (x,))

    def backward(ps, x, y):  # gradient of the batch sum: a mean would push f16 into its subnormal range
        g, l = grad_and_value(lambda ps: nn.functional.cross_entropy(forward(ps, x), y, reduction="sum"))(ps)
        return [l, *g]

    fwd, bwd = make_fx(forward)(list(params), x), make_fx(backward)(list(params), x, onehot)
    scale = 1 / len(x) if reduction == "mean" else 1.0
    kinds = ("p", "r", *optimizer.slots)

    def step(x, y, lr, *state):
        state = [state[i:i + len(kinds)] for i in range(0, len(state), len(kinds))]
        l, *grads = lower(bwd, [*(s[0] for s in state), x, y])
        new = []
        for (p, r, *slots), g in zip(state, grads):
            d, slots = optimizer.direction(g, slots)
            new += [*apply(p, r, d, lr, scale), *slots]
        return (l, *new)

    def predict(x, *p):
        return tuple(lower(fwd, [*p, x]))

    os.makedirs(out, exist_ok=True)
    data = {"x": lift(x.shape), "y": lift(onehot.shape), "lr": [1, 1, 1]}
    state = {f"{k}{i}": lift(p.shape) for i, p in enumerate(params) for k in kinds}
    weights = {k: s for k, s in state.items() if k.startswith("p")}
    target = TARGETS[TARGET]
    build(step, {**data, **state}, ["loss"] + [k + "_n" for k in state], os.path.join(out, "step.hbm"), target, jobs)
    build(predict, {"x": data["x"], **weights}, ["out"], os.path.join(out, "predict.hbm"), target, jobs)

    init = {}
    for i, p in enumerate(params):
        w = p.numpy().reshape(lift(p.shape))
        init[f"p{i}"] = w.astype(np.float16)
        init[f"r{i}"] = (w - init[f"p{i}"]).astype(np.float16)
    np.savez(os.path.join(out, "init.npz"), **init)
    meta = dict(format=FORMAT, target=TARGET, params=[[n, list(p.shape)] for n, p in zip(names, params)],
                slots=list(optimizer.slots), x=list(x.shape), classes=classes, loss_scale=scale)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
