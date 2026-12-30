"""Loss functions."""

from hbdk4.compiler.ops import hbir

from .base import const, op, value


def log(s):
    """log(s) for s in [1, 100]. hbir.log runs on the CPU, so solve exp(y) = s (Halley, error e -> e^3 / 12)."""
    y = hbir.mul(hbir.mul(hbir.sub(s, const(1)), const(2)), hbir.reciprocal(hbir.add(s, const(1))))
    for _ in range(3):
        e = hbir.exp(y)
        y = hbir.add(y, hbir.mul(hbir.mul(hbir.sub(s, e), const(2)), hbir.reciprocal(hbir.add(s, e))))
    return y


def _last(n, dim):
    rank = len(n.meta["val"].shape)
    if dim % rank != rank - 1 or rank == 4:
        raise NotImplementedError(f"{n.target} over dimension {dim}: only the last one is supported, of at most 3")


@op("aten._log_softmax.default", node=True)
def log_softmax(n, x, dim, _):
    _last(n, dim)
    z = hbir.sub(x, hbir.reduce_max(x, [-1]))
    return hbir.sub(z, log(hbir.reduce_sum(hbir.exp(z), [-1])))


@op("aten._log_softmax_backward_data.default", node=True)
def log_softmax_backward(n, grad, logp, dim, _):
    _last(n, dim)
    p = hbir.softmax(value(n.args[1].args[0]), -1)  # from the logits, more accurate than exp(logp)
    return hbir.sub(grad, hbir.mul(p, hbir.reduce_sum(grad, [-1])))
