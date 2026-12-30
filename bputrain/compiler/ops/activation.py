"""Activation functions."""

from hbdk4.compiler.ops import hbir

from .base import const, op


@op("aten.relu.default")
def relu(x):
    return hbir.relu(x)


@op("aten.threshold_backward.default")
def threshold_backward(grad, x, threshold):
    return hbir.where(hbir.greater(x, const(threshold)), grad, const(0))


@op("aten.sigmoid.default")
def sigmoid(x):
    return hbir.sigmoid(x)


@op("aten.sigmoid_backward.default")
def sigmoid_backward(grad, y):
    return hbir.mul(grad, hbir.mul(y, hbir.sub(const(1), y)))


@op("aten.silu.default")
def silu(x):  # backward arrives as sigmoid and arithmetic
    return hbir.swish(x)
