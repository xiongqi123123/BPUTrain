"""Activation functions."""

from hbdk4.compiler.ops import hbir

from .base import const, op


@op("aten.relu.default")
def relu(x):
    return hbir.relu(x)


@op("aten.threshold_backward.default")
def threshold_backward(grad, x, threshold):
    return hbir.where(hbir.greater(x, const(threshold)), grad, const(0))
