"""What an optimizer provides, and how every optimizer changes the weights."""

from hbdk4.compiler.ops import hbir

from ..ops.base import const


class Optimizer:
    slots = ()  # one letter per f16 tensor kept for each parameter besides p and r; they start at zero

    def direction(self, g, slots):
        """g: gradient of the batch sum. Returns d, for w -= lr * d, and the new slots."""
        raise NotImplementedError


def apply(p, r, d, lr, scale):
    """p - lr * scale * d in f16, where r carries what rounding drops into the next step (Kahan). Returns new p and r."""
    # two factors, because lr / batch as one f16 number loses its digits below 6e-5
    u = hbir.sub(r, hbir.mul(hbir.mul(d, lr), const(scale)))
    new = hbir.add(p, u)
    return new, hbir.sub(u, hbir.sub(new, p))
