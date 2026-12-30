"""x86 side: every operator, forward and backward, against PyTorch. hbdk4 runs the converted graphs itself, so nothing is
compiled and all of it takes less than a minute; how fast they are and how a training goes is up to compile_models.py.

  PYTHONPATH=. python3 tests/check_ops.py [case]...
Fails if a gradient has cos < 0.9999 to autograd, or if hbdk4 would put an operator on the CPU. A new operator needs a case.
Small gradients count as much as large ones in the cases called "background": there every element must be within 1%.
"""

import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn

F = nn.functional
few = torch.arange(5)
channel = torch.arange(1.0, 7)[:, None, None] / 4  # another number for each of 6 channels
# images as wide as they have channels: numbers that end up in the wrong dimension are no error there, but change the result
square = lambda f: lambda x, y, u, v: f(x[..., :6], y[..., :6], channel)
batch_norm = lambda size: lambda x, y, u, v: F.batch_norm(x * size, None, None, v[0, :6, 0], v[1, :6, 0], True)
picture = torch.arange(384.0).view(1, 6, 8, 8) / 384
# x with a large mean, and dL/dy with a sum of exactly 0 for each image and channel
uneven = lambda f: lambda x, y, u, v: (lambda a, b, c, _: 2 * a - b - c)(*f(1 + (x > 0) * 0.5, v.tanh()).chunk(4, 3))
faint = torch.zeros(16, 36, 40)
faint[:, 9, 7] = 1
faint -= torch.arange(16.0)[:, None, None] / 5000
after = lambda f: lambda x, y, u, v: f(
    F.conv2d(x + 0.5 * y, v.flatten()[:108].view(2, 6, 3, 3) * 0.1, padding=1).tanh(), u.flatten()[:384].view(3, 128))
compare = (torch.gt, torch.ge, torch.lt, torch.le, torch.eq, torch.ne)
# functions of x and y (4,6,8,8), both with many equal numbers, u and v (4,24,5), and maybe ids (4,7), integers below 3072
CASES = {
    "sigmoid": lambda x, y, u, v: x.sigmoid() + y,
    "silu": lambda x, y, u, v: F.silu(x),
    "softplus": lambda x, y, u, v: F.softplus(u * 3) ** 2 + F.softplus(v, 2),
    "swish": lambda x, y, u, v: x * x.sigmoid() + y.sigmoid() * y * 2 + x * y.sigmoid(),
    "silu 3-D": lambda x, y, u, v: F.silu(u),
    "arithmetic": lambda x, y, u, v: (x * 2 - y / 3 + 1) * (0.5 - y) - x.neg(),
    "divide": lambda x, y, u, v: u / (v * v + 1) + 1 / (u * u + 1) + (v * v + 1).reciprocal(),
    "divide by channel": lambda x, y, u, v: x / torch.arange(1, 7)[:, None, None] + y / torch.arange(1.0, 9),
    "divide by channel, square": lambda x, y, u, v: x[..., :6] / torch.arange(1, 7)[:, None, None],
    "channels: add": square(lambda x, y, c: (x + c) ** 2 + (c + y) ** 3),
    "channels: sub": square(lambda x, y, c: (x - c) ** 2 + (c - y) ** 3),
    "channels: mul": square(lambda x, y, c: x * c + c * y),
    "channels: div": square(lambda x, y, c: x / c + c / (y * y + 1)),
    "channels: compare": square(lambda x, y, c: sum(
        i * (f(x, c).float() * y + f(c, y).float() * x) for i, f in enumerate(compare, 1))),
    "channels: where": square(lambda x, y, c: torch.where(x > 0, c, y) * x + torch.where(y > 0, x, c) * y),
    "channels: condition": square(lambda x, y, c: torch.where(c > 0.6, x, y) * y + torch.where(c < x, x, y * 2)),
    "channels: masked_fill": square(lambda x, y, c: x.masked_fill(c > 0.6, 0.5) * y + y.masked_fill(c > y, 2) * x),
    "power": lambda x, y, u, v: u**2 + v**3 * 0.1 + (u * u + 0.1) ** 0.5 + (v * v + 1) ** -1.5,
    "sqrt": lambda x, y, u, v: torch.sqrt(u * u + 0.1),
    "exp": lambda x, y, u, v: torch.exp(u),
    "atan": lambda x, y, u, v: torch.atan(u * 3),
    "tanh": lambda x, y, u, v: torch.tanh(u * 2) + torch.tanh(v) ** 2,
    "gelu": lambda x, y, u, v: F.gelu(u * 2) + F.gelu(v, approximate="tanh") * 0.5,
    "gelu 4-D": lambda x, y, u, v: F.gelu(x) * y,
    "elu": lambda x, y, u, v: F.elu(u) + F.elu(v, 0.5) * 2,
    "inplace": lambda x, y, u, v: F.elu(x * 2, inplace=True) + F.silu(y * 2, inplace=True) * F.celu(
        y * 3, 0.5, inplace=True) + F.leaky_relu(y * 2, inplace=True) + F.hardtanh(x * 3, inplace=True),
    "selu": lambda x, y, u, v: F.selu(u) + F.celu(v, 2.0),
    "sigmoid of a view": lambda x, y, u, v: u.sigmoid().transpose(1, 2).reshape(4, 5, 24).transpose(1, 2) * v,
    "mish": lambda x, y, u, v: F.mish(u * 3),
    "leaky_relu": lambda x, y, u, v: F.leaky_relu(x) + F.leaky_relu(y, 0.2),
    "relu6": lambda x, y, u, v: F.relu6(x * 4) + F.hardtanh(y) + F.hardtanh(x, -0.5, 2),
    "hardswish": lambda x, y, u, v: F.hardswish(x * 2) + F.hardsigmoid(y * 2),
    "log": lambda x, y, u, v: torch.log(u * u + 0.01) + torch.log1p(v.abs()) + torch.log1p(v * v * 0.01) * 50,
    "erf": lambda x, y, u, v: torch.erf(u) * v,
    "abs": lambda x, y, u, v: x.abs() * y + torch.rsqrt(y * y + 0.5) + x.sign() * y,
    "round": lambda x, y, u, v: (u * 3).round() * v + v.floor() * u + (v * 2).ceil(),
    "sin": lambda x, y, u, v: torch.sin(u * 2) + torch.cos(v),
    "sinh": lambda x, y, u, v: torch.sinh(u) + torch.cosh(v * 0.5) + torch.asinh(u * v),
    "asin": lambda x, y, u, v: torch.asin(u * 0.2) - torch.acos(v * 0.2) + torch.atanh(v * 0.2) + torch.acosh(u * u + 1.1),
    "any power": lambda x, y, u, v: (u * u + 0.1) ** 1.7 + (v * v + 0.1) ** -0.3 + (v * v + 0.1) ** 0.1,
    "high power": lambda x, y, u, v: (u * u * 0.3 + 0.5) ** 5.7 * 0.01 + (v * v * 0.1 + 0.5) ** -5.3 * 0.1 + (
        u * u * 0.1 + 0.5) ** 7.9,
    "5-D sum": lambda x, y, u, v: (x.view(4, 2, 3, 8, 8) * y[:2, :3]).sum(1) + x.view(4, 2, 3, 8, 8).mean(1) * y[:, 3:],
    "5-D sum of a cube": lambda x, y, u, v: x.view(4, 6, 4, 4, 4).sum(1).flatten(1) * y[:, :4, :4, :4].flatten(1),
    **{f"batch_norm of {size}": batch_norm(size) for size in (0.01, 80, 500)},
    "batch_norm, silu": lambda x, y, u, v: F.silu(batch_norm(3)(x, y, u, v)) * y + F.silu(F.batch_norm(y, None, None, None, None, True)),
    "batch_norm, silu 2-D": lambda x, y, u, v: F.silu(F.batch_norm(u[0], None, None, v[0, 0], v[0, 1], True)) * v[1],
    "batch_norm, gelu and others": lambda x, y, u, v: F.gelu(batch_norm(1)(x, y, u, v), approximate="tanh") * F.hardswish(
        batch_norm(2)(y, x, v, u)) + F.elu(batch_norm(1)(y, y, u, v), 0.5) * F.leaky_relu(batch_norm(1)(x, x, v, u), 0.2),
    "softmax": lambda x, y, u, v: x.softmax(1) * y + y.softmax(-1) * x + (x * y).softmax(2) * 3,
    "softmax 3-D": lambda x, y, u, v: u.softmax(-1) * v + (v * 2).softmax(1) * u + (u + v).softmax(0),
    "layer_norm": lambda x, y, u, v: F.layer_norm(u, [5], v[0, 0], v[1, 1]) + F.layer_norm(v, [24, 5]) * u,
    "layer_norm 4-D": lambda x, y, u, v: F.layer_norm(x, [6, 8, 8]) * y + F.layer_norm(y, [8], x[0, 0, 0], x[0, 0, 1]),
    "layer_norm large": lambda x, y, u, v: F.layer_norm(u * 700, [5]) * v + F.layer_norm(v * 0.01, [5]) * u,
    "layer_norm planes": lambda x, y, u, v: F.layer_norm(x * 3 + 7, [6, 8, 8], y[0], y[1]),
    "group_norm": lambda x, y, u, v: F.group_norm(x, 3, u[0, :6, 0], u[1, :6, 1]) + F.group_norm(y * 0.01, 1) * x,
    "group_norm 3-D": lambda x, y, u, v: F.group_norm(u, 4, v[0, :, 0], v[1, :, 1]),
    "rms_norm": lambda x, y, u, v: F.rms_norm(u, [5], v[0, 0]) * v + F.rms_norm(v * 700, [24, 5]) * u,
    "instance_norm": lambda x, y, u, v: F.instance_norm(x * 300, weight=u[0, :6, 0], bias=v[0, :6, 0]) * y,
    "amax": lambda x, y, u, v: x.amax((2, 3)) * y[:, :, 0, 0] + ((u * v).amax(1, True) * u).sum(),
    "embedding": lambda x, y, u, v, ids: F.embedding(ids, torch.cat([x, y]).view(3072, 1), 2049) * u[:, :7] + F.embedding(
        ids[:1, :1], y.view(1536, 1).repeat(2, 1)),
    "embedding 4-D": lambda x, y, u, v, ids: F.embedding(ids.view(4, 1, 7)[..., 1:], torch.cat([x, y]).view(1536, 2).repeat(
        2, 1)) * x[:, :2, :6, :2],
    "embedding of constants": lambda x, y, u, v: F.embedding(torch.arange(24) % 7, u[0], 3) * v + F.embedding(few[:1], v[0]) + (
        F.embedding(few[2:, None], v[1]).sum(0)),
    "embedding of a frequent id": lambda x, y, u, v: F.embedding(torch.zeros(16384, dtype=torch.long), v[0]).sum(0) * u / 99,
    "ids": lambda x, y, u, v, ids: u[:, :7].masked_fill(ids[..., None] == 2049, 2) * (ids.t()[:4, :1, None] > 2048) + (
        v[:, :7] * (ids != ids[:, :1])[..., None]),
    "bmm": lambda x, y, u, v: u @ v.transpose(1, 2),
    "matmul 4-D": lambda x, y, u, v: x @ y + (x @ x.transpose(-2, -1)) * 0.1,
    "attention": lambda x, y, u, v: F.scaled_dot_product_attention(x, y, x * y),
    "attention causal": lambda x, y, u, v: F.scaled_dot_product_attention(u, v, u * v, is_causal=True),
    "attention masked": lambda x, y, u, v: F.scaled_dot_product_attention(x, y, x * y, torch.ones(8, 8).tril(2) > 0),
    "repeat": lambda x, y, u, v: x.repeat(1, 2, 1, 1)[:, 3:9] * y + u.repeat(1, 2, 3)[:, 20:28, 3:11].unsqueeze(1),
    "minimum": lambda x, y, u, v: torch.minimum(u, v) * 2 + torch.max(u, v * 0.5),
    "clamp": lambda x, y, u, v: u.clamp(min=0) + v.clamp(-1, 0.5) + u.clamp(max=0.3) * 2,
    "where": lambda x, y, u, v: torch.where((u > 0) & (v < 0.5) | (u < -1), u * v, v) + (u >= v) * u,
    "masked_fill": lambda x, y, u, v: u.masked_fill(v > 1, 0.5) * v,
    "conditions": lambda x, y, u, v: ((u != v) ^ (u <= 0)).float() * v + torch.where(~(u > 0), v, u * 2),
    "where 4-D": lambda x, y, u, v: (x > y).float() * x + torch.where(~(x > 0), y, x * 2),
    "constant condition": lambda x, y, u, v: (few > 2) * u + torch.where((u > 0) & (few != 3), u, 0.0),
    "constant branch": lambda x, y, u, v: torch.where(few < 1, v, u * v),
    "one-hot": lambda x, y, u, v: ((u[..., :1] > 0).float() == few).float() * v,
    "cat": lambda x, y, u, v: torch.cat([x, y * 2, x], 1) * torch.cat([y, x, x], 1),
    "cat images": lambda x, y, u, v: torch.cat([torch.cat([x, y], 2), torch.cat([y, y], 2)], 3) ** 2,
    "cat constants": lambda x, y, u, v: torch.cat([x, torch.zeros(4, 2, 8, 8)], 1) ** 2 + torch.stack(
        [y[:, :2], torch.ones(4, 2, 8, 8), y[:, 2:4], y[:, 4:]], 2).flatten(1, 2),
    "chunk": lambda x, y, u, v: x.chunk(2, 1)[0] * x.chunk(2, 1)[1],
    "split": lambda x, y, u, v: (lambda p, q, r: p * q.sum(-1, keepdim=True) + r)(*u.split([2, 1, 2], -1)),
    "slice": lambda x, y, u, v: x[:, 1:5:2, ::2, 1::3] ** 2,
    "slice 3-D": lambda x, y, u, v: u[1:, 3:9] * v[:-1, -6:],
    "select": lambda x, y, u, v: x[:, 2] * y[..., 1:2, :].squeeze(1)[:, 0:1] + x[..., -1].sum(1)[:, None, None],
    "unbind": lambda x, y, u, v: (lambda a, b, c, d, e: torch.stack([a * b, c * d, e], -1))(*u.unbind(-1)),
    "stack": lambda x, y, u, v: torch.stack([u, v * 2], 1) ** 2,
    "upsample": lambda x, y, u, v: F.interpolate(x, scale_factor=2, mode="nearest") ** 2,
    "upsample rows": lambda x, y, u, v: nn.Upsample(scale_factor=(3, 1))(x) ** 2,
    "upsample bilinear": lambda x, y, u, v: F.interpolate(x, scale_factor=2, mode="bilinear") ** 2 + F.interpolate(
        y[..., :4, :2], (16, 16), mode="bilinear"),
    "upsample bilinear 3x1": lambda x, y, u, v: nn.Upsample(scale_factor=(3, 1), mode="bilinear")(x) ** 2 + F.interpolate(
        y[..., :1, :], scale_factor=(24, 1), mode="bilinear"),
    "upsample 1-D": lambda x, y, u, v: F.interpolate(u, scale_factor=4, mode="linear") * F.interpolate(v, 20),
    "flatten": lambda x, y, u, v: x.flatten(2).transpose(1, 2).reshape(4, 128, 3) ** 2,
    "5-D": lambda x, y, u, v: x.view(4, 2, 3, 8, 8).permute(0, 1, 3, 4, 2).reshape(4, 128, 3) ** 2,
    "broadcast": lambda x, y, u, v: x * u[0, 0, :1] + y * u[0, :8, :1] + u[:, :6, :1, None] * x,
    "focus": lambda x, y, u, v: torch.cat([x[..., i::2, j::2] for i in (0, 1) for j in (0, 1)], 1) ** 2,
    "max pool": lambda x, y, u, v: F.max_pool2d(x, 2) ** 2,
    "max pool 3": lambda x, y, u, v: F.max_pool2d(x, 3, 2, 1) * y[..., ::2, ::2],
    "max pool 5": lambda x, y, u, v: F.max_pool2d(x, 5, 1, 2) * y,
    "max pool 5x3": lambda x, y, u, v: F.max_pool2d(x, (5, 3), (1, 2), (2, 1)) * y[..., :4],
    "dropout": lambda x, y, u, v: F.dropout(x, 0.1) * y + F.dropout2d(y, 0.4) * F.dropout(x, 0.5),
    "dropout 3-D": lambda x, y, u, v: F.dropout(u, 0.3) * v + F.dropout1d(v) + (F.dropout(u[:, :3, :3], 0.8) ** 2).sum(),
    "drop path": lambda x, y, u, v: x * x.new_empty(4, 1, 1, 1).bernoulli_(0.8) / 0.8 + y,
    "attention with dropout": lambda x, y, u, v: F.scaled_dot_product_attention(x, y, x * y, dropout_p=0.2),
    "avg pool": lambda x, y, u, v: F.avg_pool2d(x, 2) ** 2 + F.avg_pool2d(y, 1, 2) * F.avg_pool2d(y, 2, divisor_override=3),
    "avg pool 3": lambda x, y, u, v: F.avg_pool2d(x, 3, 2, 1) * F.avg_pool2d(y, 3, 2, 1, count_include_pad=False),
    "avg pool 5x3": lambda x, y, u, v: F.avg_pool2d(x, (5, 3), (1, 2), (2, 1), count_include_pad=False) * F.avg_pool2d(
        y[..., :7], (5, 3), (1, 2), (2, 1)),
    "avg pool 1-D": lambda x, y, u, v: F.avg_pool1d(u, 3, 2, 1) * F.adaptive_avg_pool1d(v, 1),
    "pad": lambda x, y, u, v: F.pad(x, (1, 2, 0, 3), value=0.5) ** 2 * F.pad(y, (3, 0, 4, -1)),
    "pad channels": lambda x, y, u, v: F.pad(x, (0, 0, 0, 0, 2, 1)) ** 2 + F.pad(y, (0, 0, 0, 0, -1, 4, 0, 0)) * 2,
    "pad 3-D": lambda x, y, u, v: F.pad(u, (2, -1), value=-1.0) ** 2 + F.pad(v, (1, 0, -3, 3)) * F.pad(
        u, (0, 1, 3, -3, 1, -1)),
    "pad reflect": lambda x, y, u, v: F.pad(x, (1, 2, 3, 0), "reflect") ** 2 + F.pad(y, (3, 0, 1, 2), "circular"),
    "pad replicate": lambda x, y, u, v: F.pad(x, (1, 2, 3, 0), "replicate") ** 2 + F.pad(y, (0, 3, 2, 1), "replicate"),
    "pad 1-D": lambda x, y, u, v: F.pad(u, (2, 1), "reflect") * F.pad(v, (1, 2), "circular") + F.pad(u, (3, 0), "replicate"),
    "adaptive pool": lambda x, y, u, v: F.adaptive_avg_pool2d(x, (4, None)) * F.adaptive_max_pool2d(y, (4, 8)) + (
        F.adaptive_max_pool2d(x, 1) * F.adaptive_avg_pool2d(y, (1, 1))),
    "adaptive pool 1-D": lambda x, y, u, v: F.adaptive_avg_pool1d(x[:, 0], 2) * F.adaptive_max_pool1d(y[:, 0], output_size=2),
    "prelu": lambda x, y, u, v: F.prelu(x, u[0, 0, :1]) * y + F.prelu(y, weight=u[0, :6, 1]),
    "prelu 3-D": lambda x, y, u, v: F.prelu(u, v[0, :, 1]) + F.prelu(v[:, :, 0], u[0, :, 1])[..., None],
    "glu": lambda x, y, u, v: F.glu(x, 1) * F.glu(y, 1) + F.glu(x, 1),
    "batch_norm 3-D": lambda x, y, u, v: F.batch_norm(u, None, None, v[0, :, 0], v[1, :, 1], True) + F.instance_norm(v) * u,
    "convolution 1-D": lambda x, y, u, v: F.conv1d(u, v[:, :12].tanh(), v[0, :4, 0], 2, 2, groups=2)[..., :3] + F.conv1d(
        v, weight=u[:, :, 1:4].tanh(), dilation=2, padding="same")[..., 1:4],
    "convolution, padding left and right": lambda x, y, u, v: F.conv2d(x, y[:, :, :3, :3].tanh(), padding=(0, 1)),
    "convolution, padding left": lambda x, y, u, v: F.conv2d(x, y[:, :, :3, :3].tanh(), stride=(1, 2), padding=(0, 1)),
    "convolution, stride and dilation": lambda x, y, u, v: F.conv2d(
        x[..., :7], v.flatten()[:216].view(8, 3, 3, 3).tanh(), None, (3, 2), 1, 2, 2),
    "convolution of large images": lambda x, y, u, v: F.conv2d(F.interpolate(x, scale_factor=17), v.tanh().view(16, 6, 5, 1)),
    "convolution, stride and dilation of columns, groups": lambda x, y, u, v: F.conv2d(
        F.interpolate(x, scale_factor=5), v.flatten()[:216].view(8, 3, 3, 3).tanh(), None, (1, 2), 1, (1, 2), 2),
    "convolution, x > 0": uneven(lambda x, v: F.conv2d(x, v.view(16, 6, 5, 1))),
    "convolution, x > 0, groups": uneven(lambda x, v: F.conv2d(x, v.view(30, 2, 2, 4), None, (2, 1), 3, (1, 2), 3)),
    "convolution, x > 0, large": uneven(lambda x, v: F.conv2d(
        F.interpolate(x, scale_factor=17), v.flatten()[:450].view(3, 6, 5, 5), padding=2)),
    # dL/dy is 1 at one place, and at all others less than int8 can tell from 0, of another size for each channel. The sum of
    # dL/dx is what the bias of a layer before gets
    "convolution, faint dL/dy": lambda x, y, u, v: F.conv2d(
        F.interpolate(1 + (x > 0) * 0.1, scale_factor=5) + u[0, :6, :1, None], v.view(16, 6, 5, 1)) * faint,
    "convolution, faint dL/dy, stride": lambda x, y, u, v: F.conv2d(
        F.interpolate(1 + (x > 0) * 0.1, scale_factor=10) + u[0, :6, :1, None], v.flatten()[:432].view(16, 3, 3, 3), None,
        (2, 2), 0, 1, 2)[..., :36, :36] * faint[..., :36],
    # one int8 for dL/dx after a mean, see averaged in ops/conv.py, and two after all others
    "mean of a convolution": after(lambda y, w: y.mean((2, 3))),
    "mean of a convolution, as pooling": after(lambda y, w: F.adaptive_avg_pool2d(y, 1)),
    "convolution, linear": after(lambda y, w: F.linear(y.flatten(1), w)),
    "convolution, squeeze and excitation": after(lambda y, w: y * y.mean((2, 3), keepdim=True).sigmoid()),
    "convolution, largest pixel": after(lambda y, w: F.adaptive_max_pool2d(y, 1)),
    "constant of 4 dimensions": lambda x, y, u, v: x * picture + y,
    "mean": lambda x, y, u, v: x.mean((2, 3)) * y.sum((2, 3)) + F.adaptive_avg_pool2d(y, 1).flatten(1),
    "sum": lambda x, y, u, v: x**2 + x * ((y**2).sum() * 0.01 - x.sum() / 8 + 1),
    "mse_loss": lambda x, y, u, v: F.mse_loss(u, v, reduction="sum"),
    "bce_with_logits": lambda x, y, u, v: F.binary_cross_entropy_with_logits(u * 4, v.clamp(0, 1), reduction="sum"),
    "bce_with_logits, weights": lambda x, y, u, v: F.binary_cross_entropy_with_logits(
        u, v.clamp(0, 1), v**2, reduction="none", pos_weight=few + 1.0),
    # a detector: nearly all places are background with a probability of 0.001
    "background": lambda x, y, u, v: F.binary_cross_entropy_with_logits(u - 7, (v > 2).float(), reduction="sum"),
    "background, pos_weight": lambda x, y, u, v: F.binary_cross_entropy_with_logits(
        u - 7, (v > 2).float(), reduction="sum", pos_weight=torch.tensor(3.0)),
    "log_softmax": lambda x, y, u, v: F.log_softmax(u * 2, -1),
}


def check(name):
    """Runs the case with weights w on its outputs, so that every output counts."""
    import numpy as np
    from torch.func import grad_and_value

    from bputrain import compiler
    from bputrain.compiler.ops import lift, lower
    from bputrain.compiler.dropout import draws
    from bputrain.compiler.ops.base import nchw, nhwc
    from bputrain.compiler.ops.conv import averaged
    from bputrain.compiler.trace import record
    from bputrain.targets import TARGETS

    f, build = CASES[name], sys.modules["bputrain.compiler.build"]
    torch.set_num_threads(1)  # many of these run at once
    torch.manual_seed(0)
    xs = [torch.randn(4, 6, 8, 8).mul(4).round() / 4 for _ in "xy"] + [torch.randn(4, 24, 5).half().float() for _ in "uv"]
    ids = [torch.randint(2040, 2060, (4, 7))] if f.__code__.co_argcount == 5 else []
    w = torch.randn(f(*xs, *ids).shape).half().float()

    def backward(xs, w, *ids):
        grads, value = grad_and_value(lambda xs: (f(*xs, *ids) * w).sum())(xs)
        return [value, *grads]

    used = [i for i, r in enumerate(backward(xs, w, *ids)) if r.abs().max() > 0]  # the others would be constants
    graph = record(lambda *v: (lambda all: [all[i] for i in used])(backward(*v)), xs, w, *ids)
    if {averaged(n) for n in graph.graph.nodes if "convolution_backward" in str(n.target)} - {name.startswith("mean of")}:
        raise AssertionError("int8 numbers for dL/dx")
    inputs, converted, parts = {f"i{i}": x for i, x in enumerate([*xs, w, *ids])}, [], draws(graph)
    if parts:
        inputs["noise"] = torch.randint(-2**15, 2**15, (1, 1, sum(n for n, _ in parts)), dtype=torch.int16)
    want = graph(*inputs.values())

    class Converted(Exception):
        pass

    def stop(m, **_):
        converted.append(m[0])
        raise Converted

    build.compile = stop
    try:
        build.build(lambda *v: tuple(map(nchw, lower(graph, map(nhwc, v)))), {k: lift(x.shape) for k, x in inputs.items()},
                    [f"o{i}" for i in used], "", TARGETS[compiler.TARGET], 1, ("i5",))
    except Converted:
        pass
    names = [i.name for i in converted[0].inputs]
    types = {torch.float32: np.float16, torch.int64: np.int32, torch.int16: np.int16}
    out = converted[0].feed({k: x.numpy().astype(types[x.dtype]).reshape(lift(x.shape))
                             for k, x in inputs.items() if k in names})
    cos, off = [], 0
    for i, r in zip(used[1:], want[1:]):  # the loss may happen to be near 0
        a, b = np.asarray(out[f"o{i}"], np.float64).ravel(), r.double().numpy().ravel()
        cos.append(a @ b / np.linalg.norm(a) / np.linalg.norm(b))
        if name.startswith("background"):
            off = max(off, np.max(np.abs(a - b) / np.abs(b)))
    print("PASS" if min(cos) > 0.9999 and off < 0.01 else "FAIL", f"{name}: gradient cos", *(f"{c:.6f}" for c in cos),
          *([f"elements within {off:.2%}"] if off else []))


def run(name):  # in a process of its own: hbdk4 may crash
    r = subprocess.run([sys.executable, __file__, "-", name], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    lines = r.stdout.splitlines()
    return next((l for l in lines if l.startswith(("PASS", "FAIL"))), f"FAIL {name}: {' '.join(lines[-1:])}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["-"]:
        check(sys.argv[2])
    else:
        ok = True
        with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
            for line in pool.map(run, sys.argv[1:] or CASES):
                print(line, flush=True)
                ok = ok and line.startswith("PASS")
        sys.exit(not ok)
