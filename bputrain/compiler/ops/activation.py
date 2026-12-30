"""Activation functions."""

import functools

import torch
from hbdk4.compiler.ops import hbir

from .base import axis, const, op, value
from .lut import lut
from .math import clamp
from .norm import again


def backward(name):
    """Registers f(grad, x, ...) for a backward node. Behind batch normalization x is computed again, not kept: a small
    network takes 2% to 11% less time."""
    def register(f):
        op(name, node=True)(functools.wraps(f)(lambda n, d, x, *args, **kw: f(d, again(n.args[1], x, d), *args, **kw)))
        return f

    return register


@op("aten.relu.default")
def relu(x):
    return hbir.relu(x)


@op("aten.threshold_backward.default")
def threshold_backward(grad, x, threshold):
    return hbir.where(hbir.greater(x, const(threshold)), grad, const(0))


@op("aten.sigmoid.default")
def sigmoid(x):
    return hbir.sigmoid(x)


def _input(n, y, *others):
    """The x of y = f(x), which is argument y of a backward node n. None if y does not come from f or one of the others."""
    y, f = n.args[y], str(n.target).replace("_backward", "")
    return value(y.args[0]) if str(y.target) in (f, *others) else None


@op("aten.sigmoid_backward.default", node=True)
def sigmoid_backward(n, grad, y):  # from x: where y is close to 1, too little is left of 1 - y
    x = _input(n, 1)
    return hbir.mul(grad, hbir.mul(y, hbir.sub(const(1), y)) if x is None else lut(torch.sigmoid, x, derivative=True))


@op("aten.softplus.default")
def softplus(x, beta=1, threshold=20):
    return lut(torch.nn.functional.softplus, x, beta, threshold)


@backward("aten.softplus_backward.default")
def softplus_backward(grad, x, beta, _):
    return hbir.mul(grad, hbir.sigmoid(x if beta == 1 else hbir.mul(x, const(beta))))


@op("aten.silu.default")
def silu(x):  # hbir.swish is off by up to 12% where the result is small
    return lut(torch.nn.functional.silu, x)


@backward("aten.silu_backward.default")
def silu_backward(grad, x):
    return hbir.mul(grad, lut(torch.nn.functional.silu, x, derivative=True))


@op("aten.tanh.default")
def tanh(x):
    return lut(torch.tanh, x)


@op("aten.tanh_backward.default", node=True)
def tanh_backward(n, grad, y):  # as sigmoid_backward
    x = _input(n, 1)
    return hbir.mul(grad, hbir.sub(const(1), hbir.mul(y, y)) if x is None else lut(torch.tanh, x, derivative=True))


def _gelu(x, approximate):
    return torch.nn.functional.gelu(x, approximate=approximate)


@op("aten.gelu.default")
def gelu(x, approximate="none"):  # hbir.gelu is off by up to 40% where the result is small
    return lut(_gelu, x, approximate)


@backward("aten.gelu_backward.default")
def gelu_backward(grad, x, approximate="none"):
    return hbir.mul(grad, lut(_gelu, x, approximate, derivative=True))


@op("aten.mish.default")
def mish(x):
    return lut(torch.nn.functional.mish, x)


@backward("aten.mish_backward.default")
def mish_backward(grad, x):
    return hbir.mul(grad, lut(torch.nn.functional.mish, x, derivative=True))


_elu = torch.ops.aten.elu.default


@op("aten.elu.default")  # nn.SELU as well
def elu(x, alpha=1, scale=1, input_scale=1):
    return lut(_elu, x, alpha, scale, input_scale)


@op("aten.celu.default")
def celu(x, alpha=1):
    return lut(torch.celu, x, alpha)


@op("aten.elu_backward.default", node=True)
def elu_backward(n, grad, alpha, scale, input_scale, is_result, x):
    x = _input(n, 5, "aten.celu.default") if is_result else again(n.args[5], x, grad)  # with inplace=True it gets the result
    if x is None:
        raise NotImplementedError(f"{n.target}: not of the result of an elu")
    return hbir.mul(grad, lut(_elu, x, alpha, scale, input_scale, derivative=True))


@op("aten.leaky_relu.default")
def leaky_relu(x, slope=0.01):
    return hbir.leaky_relu(x, slope)


@backward("aten.leaky_relu_backward.default")
def leaky_relu_backward(grad, x, slope, _):
    return hbir.where(hbir.greater(x, const(0)), grad, hbir.mul(grad, const(slope)))


def _dim(n, dim):
    return axis(dim, len(n.meta["val"].shape))


@op("aten._softmax.default", node=True)
@op("aten._safe_softmax.default", node=True)  # of scaled_dot_product_attention
def softmax(n, x, dim, *_):
    return hbir.softmax(x, _dim(n, dim))


@op("aten._softmax_backward_data.default", node=True)
def softmax_backward(n, grad, y, dim, _):
    return hbir.mul(y, hbir.sub(grad, hbir.reduce_sum(hbir.mul(grad, y), [_dim(n, dim)])))


@op("aten.hardtanh.default")  # nn.ReLU6 as well
def hardtanh(x, low=-1, high=1):
    return clamp(x, low, high)


@backward("aten.hardtanh_backward.default")
def hardtanh_backward(grad, x, low, high):
    return hbir.where(hbir.logical_and(hbir.greater(x, const(low)), hbir.less(x, const(high))), grad, const(0))


@op("aten.hardsigmoid.default")
def hardsigmoid(x):
    return hbir.mul(clamp(hbir.add(x, const(3)), 0, 6), const(1 / 6))


@backward("aten.hardsigmoid_backward.default")
def hardsigmoid_backward(grad, x):
    return hbir.mul(hardtanh_backward(grad, x, -3, 3), const(1 / 6))


@op("aten.hardswish.default")
def hardswish(x):
    return hbir.mul(x, hardsigmoid(x))


@backward("aten.hardswish_backward.default")
def hardswish_backward(grad, x):  # between -3 and 3 it is x / 3 + 1 / 2
    slope = hbir.where(hbir.greater(x, const(-3)), hbir.mul(hbir.add(x, const(1.5)), const(1 / 3)), const(0))
    return hbir.mul(grad, hbir.where(hbir.less(x, const(3)), slope, const(1)))
