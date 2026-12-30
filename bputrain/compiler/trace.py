"""Runs the model once in PyTorch and records what it computes, as fx graphs for ops/."""

import torch
from torch import nn
from torch._decomp import get_decompositions
from torch.func import functional_call, functionalize, grad_and_value, vjp
from torch.fx.experimental.proxy_tensor import make_fx
from torch.fx.subgraph_rewriter import replace_pattern_with_filters
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.modules.batchnorm import _BatchNorm

from .layers import Instead

F = nn.functional
SIMPLER = get_decompositions([torch.ops.aten.mse_loss, torch.ops.aten.mse_loss_backward])

# whose gradients make_fx records as several operators; record makes one of them again
WHOLE = {torch.ops.aten.silu_backward.default: nn.functional.silu, torch.ops.aten.mish_backward.default: nn.functional.mish}


def _expand(f, *args):
    with Instead(), sdpa_kernel(SDPBackend.MATH):  # attention as separate operators
        gm = make_fx(functionalize(f, remove="mutations"), SIMPLER)(*args)  # no operator that writes into its input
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


def cross_entropy(classes, weight=None, smoothing=0.0, each=False):
    """nn.CrossEntropyLoss for labels that arrive as f16 numbers. A mean would push the gradients into the subnormal range.
    each: y is a pair, the labels and what the loss of each sample is multiplied with, see Trainer._labels."""
    def loss(out, y):
        y, times = y if each else (y, None)
        target = (y[..., None] == torch.arange(classes)).float()
        if times is None:
            return F.cross_entropy(out, target, weight, reduction="sum", label_smoothing=smoothing)
        return (F.cross_entropy(out, target, weight, reduction="none", label_smoothing=smoothing) * times).sum()
    return loss


def norms(model):
    """The batch normalizations that keep running statistics, by name."""
    found = {n: m for n, m in model.named_modules() if isinstance(m, _BatchNorm) and m.track_running_stats}
    momenta = {m.momentum for m in found.values()}
    if len(momenta) > 1 or None in momenta:
        raise NotImplementedError("batch normalization: the momentum must be a number, and the same everywhere")
    return found


def words(graphs):
    """How many ids the smallest nn.Embedding has that x of the model goes into; None if there is none."""
    def given(n):
        return n.op == "placeholder" or any(map(given, n.all_input_nodes))

    return min((n.args[0].meta["val"].shape[0] for g in graphs for n in g.graph.nodes
                if str(n.target) == "aten.embedding.default" and given(n.args[1])), default=None)


def _held(model):
    """The buffers of a model and the tensors that are plain attributes of its modules, by name."""
    return {f"{n}.{k}".lstrip("."): v for n, m in model.named_modules() for k, v in {**vars(m), **m._buffers}.items()
            if isinstance(v, torch.Tensor)}


def trace(model, loss, x, ys):
    """Two graphs. backward(params, x, ys) returns loss(output of the model, ys) and its gradients, and for each of norms the
    mean and 1 / sqrt(variance + eps) of the batch. predict(params, statistics, x) uses their running statistics.
    Also returns how many values each of norms averages."""
    names, params = zip(*((n, p.detach()) for n, p in model.named_parameters()))
    keep = norms(model)
    kept = [f"{n}.{k}" for n in keep for k in ("running_mean", "running_var")]
    stats = [model.get_buffer(k).detach() for k in kept]
    seen, counts = {}, {}

    def batch_only(name, m):  # what m computes in training, without changing its running statistics
        def forward(x):
            if x.dim() == 3:
                return forward(x.unsqueeze(-2)).squeeze(-2)
            if name in seen:
                raise NotImplementedError(f"{name}: a batch normalization can only be used once in a model")
            counts[name] = x.numel() // x.shape[1]
            if counts[name] < 2:
                raise ValueError(f"{name}: batch normalization needs a larger batch, each BPU core gets {len(x)} samples")
            out, *seen[name] = torch.native_batch_norm(x, m.weight, m.bias, None, None, True, 0.0, m.eps)
            return out
        return forward

    def total(ps, x, ys):
        seen.clear()
        out = functional_call(model, dict(zip(names, ps)), (x,))
        return loss(out, ys), [s for n in keep for s in seen[n]]

    def backward(ps, x, ys):
        grads, (value, batch) = grad_and_value(total, has_aux=True)(ps, x, ys)
        return [value, *grads, *batch]

    def predict(ps, stats, x):
        return functional_call(model, dict(zip([*names, *kept], [*ps, *stats])), (x,))

    model.eval()
    forward = record(predict, list(params), stats, x)
    model.train()
    for name, m in keep.items():
        m.forward = batch_only(name, m)
    old = _held(model)
    back = record(backward, list(params), x, ys)
    read = [getattr(g, n.target) for g in (back, forward) for n in g.graph.nodes if n.op == "get_attr"]
    buffers, new = dict(model.named_buffers()), _held(model)
    if lost := [k for k in {**old, **new} if new.get(k) is not old.get(k) and (
            k in buffers or any(old.get(k) is r for r in read))]:
        raise NotImplementedError(f"{', '.join(lost)}: the model changes this tensor in training, only BatchNorm can")
    return back, forward, counts
