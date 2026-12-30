"""Runs the model once in PyTorch and records what it computes, as fx graphs for ops/."""

import torch
from torch import nn
from torch.func import functional_call, functionalize, grad_and_value, vjp
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.subgraph_rewriter import replace_pattern_with_filters
from torch.nn.modules.batchnorm import _BatchNorm


# whose gradients make_fx records as several operators; record makes one of them again
WHOLE = {torch.ops.aten.silu_backward.default: nn.functional.silu, torch.ops.aten.mish_backward.default: nn.functional.mish}


def _expand(f, *args):
    gm = make_fx(functionalize(f, remove="mutations"))(*args)  # no operator that writes into its input
    gm.graph.eliminate_dead_code()
    return gm


def record(f, *args):
    gm = _expand(f, *args)
    for whole, forward in WHOLE.items():
        one = torch.fx.Graph()
        one.output(one.call_function(whole, (one.placeholder("grad"), one.placeholder("x"))))
        parts = _expand(lambda grad, x: vjp(forward, x)[1](grad)[0], torch.ones(1), torch.ones(1))
        for match in replace_pattern_with_filters(gm, parts, one):
            for n in match.replacements:
                n.meta = dict(n.args[0].meta)
    return gm


def norms(model):
    """The batch normalizations that keep running statistics, by name."""
    found = {n: m for n, m in model.named_modules() if isinstance(m, _BatchNorm) and m.track_running_stats}
    momenta = {m.momentum for m in found.values()}
    if len(momenta) > 1 or None in momenta:
        raise NotImplementedError("batch normalization: the momentum must be a number, and the same everywhere")
    return found


def trace(model, x, y):
    """Two graphs. backward(params, x, y) returns the loss and its gradients, summed over the batch, and for each of norms
    the mean and 1 / sqrt(variance + eps) of the batch. predict(params, statistics, x) uses their running statistics.
    Also returns how many values each of norms averages."""
    names, params = zip(*((n, p.detach()) for n, p in model.named_parameters()))
    keep = norms(model)
    kept = [f"{n}.{k}" for n in keep for k in ("running_mean", "running_var")]
    stats = [model.get_buffer(k).detach() for k in kept]
    seen, counts = {}, {}

    def batch_only(name, m):  # what m computes in training, without changing its running statistics
        def forward(x):
            if name in seen:
                raise NotImplementedError(f"{name}: a batch normalization can only be used once in a model")
            counts[name] = x.numel() // x.shape[1]
            if counts[name] < 2:
                raise ValueError(f"{name}: batch normalization needs a larger batch, each BPU core gets {len(x)} samples")
            out, *seen[name] = torch.native_batch_norm(x, m.weight, m.bias, None, None, True, 0.0, m.eps)
            return out
        return forward

    def loss(ps, x, y):  # a mean over the batch would push the gradients into the subnormal range of f16
        seen.clear()
        out = functional_call(model, dict(zip(names, ps)), (x,))
        return nn.functional.cross_entropy(out, y, reduction="sum"), [s for n in keep for s in seen[n]]

    def backward(ps, x, y):
        grads, (value, batch) = grad_and_value(loss, has_aux=True)(ps, x, y)
        return [value, *grads, *batch]

    def predict(ps, stats, x):
        return functional_call(model, dict(zip([*names, *kept], [*ps, *stats])), (x,))

    model.eval()
    forward = record(predict, list(params), stats, x)
    model.train()
    for name, m in keep.items():
        m.forward = batch_only(name, m)
    return record(backward, list(params), x, y), forward, counts
