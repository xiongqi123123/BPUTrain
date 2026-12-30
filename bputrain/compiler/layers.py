"""Functions of torch.nn.functional in other words: from operators that ops/ has, or where PyTorch's own way fails in f16."""

import torch
from torch import nn
from torch.nn.modules.utils import _single
from torch.overrides import TorchFunctionMode

F = nn.functional


def bce_with_logits(x, t, weight=None, size_average=None, reduce=None, reduction="mean", pos_weight=None):
    """PyTorch computes log(exp(a) + exp(b)), whose small gradients f16 loses. That of softplus(x) - t * x is sigmoid(x) - t."""
    if size_average is not None or reduce is not None:
        reduction = nn._reduction.legacy_get_string(size_average, reduce)
    if pos_weight is None:
        each = F.softplus(x) - t * x
    else:
        each = (1 + (pos_weight - 1) * t) * F.softplus(x) - pos_weight * t * x
    each = each if weight is None else each * weight
    return each if reduction == "none" else each.sum() if reduction == "sum" else each.mean()


def group_norm(x, groups, weight=None, bias=None, eps=1e-5):
    """From layer_norm: the gradient that PyTorch records for group_norm has 1 / std^3 in it, too large for f16."""
    y = F.layer_norm(x.reshape(len(x), groups, -1), [x[0].numel() // groups], eps=eps).reshape(x.shape)
    each = [-1] + [1] * (x.dim() - 2)
    y = y if weight is None else y * weight.view(each)
    return y if bias is None else y + bias.view(each)


def rms_norm(x, shape, weight=None, eps=None):
    """Divided by the largest number first: the square of 256 is too large for f16."""
    over = list(range(-len(shape), 0))
    part = 1 / x.detach().abs().amax(over, True).clamp(min=1)
    y = x * part
    y = y / ((y * y).mean(over, True) + (torch.finfo(x.dtype).eps if eps is None else eps) * part * part).sqrt()
    return y if weight is None else y * weight


def image(f):
    """f for signals (N,C,L) as well, which become images of one row."""
    def forward(x, *args, **kwargs):
        return f(x.unsqueeze(-2), *args, **kwargs).squeeze(-2) if x.dim() == 3 else f(x, *args, **kwargs)
    return forward


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    padding = padding if isinstance(padding, str) else (0, *_single(padding))
    stride, dilation = ((1, *_single(v)) for v in (stride, dilation))
    return F.conv2d(input.unsqueeze(-2), weight.unsqueeze(-2), bias, stride, padding, dilation, groups).squeeze(-2)


def adaptive(pool, whole=None):
    """As pooling with windows next to each other. whole is for an output of a single pixel."""
    def forward(input, output_size, return_indices=False):
        old = list(input.shape[2:])
        new = [output_size] * len(old) if isinstance(output_size, int) else output_size
        new = [a if b is None else b for a, b in zip(old, new)]
        if return_indices or any(a % b for a, b in zip(old, new)):
            raise NotImplementedError(f"adaptive pooling from {old} to {new}: only to a size that divides the old one")
        return whole(input, output_size) if whole and set(new) == {1} else pool(input, [a // b for a, b in zip(old, new)])
    return forward


def pad(x, by, mode="constant", value=None):
    if mode == "constant":
        return F.pad(x, by, mode, value)
    if min(by) < 0:
        raise NotImplementedError(f"padding with mode {mode!r} by {tuple(by)}: it cannot be negative")
    for i in range(0, len(by), 2):
        dim, a, b = -1 - i // 2, by[i], by[i + 1]
        n = x.shape[dim]
        if mode != "replicate" and max(a, b) > n - (mode == "reflect"):  # range would go on at the other side
            raise NotImplementedError(f"padding with mode {mode!r} by {tuple(by)}: too much for the {n} numbers there are")
        before, after = {"reflect": (range(a, 0, -1), range(n - 2, n - 2 - b, -1)), "replicate": ([0] * a, [n - 1] * b),
                         "circular": (range(n - a, n), range(b))}[mode]
        x = torch.cat([*(x.narrow(dim, k, 1) for k in before), x, *(x.narrow(dim, k, 1) for k in after)], dim)
    return x


def interpolate(x, size=None, scale_factor=None, mode="nearest", *args, **kwargs):
    if x.dim() != 3:
        return F.interpolate(x, size, scale_factor, mode, *args, **kwargs)
    size, scale_factor = (None if v is None else (1, *_single(v)) for v in (size, scale_factor))
    mode = "bilinear" if mode == "linear" else mode
    return F.interpolate(x.unsqueeze(-2), size, scale_factor, mode, *args, **kwargs).squeeze(-2)


def prelu(input, weight):
    each = weight.view([-1] + [1] * (input.dim() - 2)) if weight.numel() > 1 else weight
    return torch.where(input > 0, input, input * each)


def glu(x, dim=-1):
    a, b = x.chunk(2, dim)
    return a * b.sigmoid()


class Instead(TorchFunctionMode):
    INSTEAD = {
        F.binary_cross_entropy_with_logits: bce_with_logits, F.group_norm: group_norm, F.rms_norm: rms_norm,
        F.batch_norm: image(F.batch_norm), F.instance_norm: image(F.instance_norm), F.conv1d: conv1d,
        F.adaptive_avg_pool1d: adaptive(F.avg_pool1d, F.adaptive_avg_pool1d), F.adaptive_max_pool1d: adaptive(F.max_pool1d),
        F.adaptive_avg_pool2d: adaptive(F.avg_pool2d, F.adaptive_avg_pool2d), F.adaptive_max_pool2d: adaptive(F.max_pool2d),
        F.pad: pad, F.interpolate: interpolate, F.prelu: prelu, F.glu: glu}

    def __torch_function__(self, f, types, args=(), kwargs=None):
        return self.INSTEAD.get(f, f)(*args, **(kwargs or {}))
