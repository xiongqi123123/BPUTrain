"""What an optimizer provides, what several of them share, and how every optimizer changes the weights."""

from hbdk4.compiler.ops import hbir

from ..ops.base import const

EPS = 2.0**-14  # smallest normal f16 number, for gradients summed over the batch


class Optimizer:
    slots = ()  # one letter per f16 tensor kept for each parameter besides p and r; they start at zero
    betas = None  # for bias correction, which Trainer applies to lr
    numbers = 1  # 2: direction also gets what undoes the bias correction of lr

    def direction(self, g, slots, p, scale, *undo):
        """g: gradient of the batch sum, which is 1 / scale times that of the loss. Returns d, for
        w -= lr * factor(scale) * d, and the new slots."""
        raise NotImplementedError

    def factor(self, scale):
        return scale  # for a d that grows with the gradient


def decay(g, p, weight):
    """The gradient with weight decay."""
    return hbir.add(g, hbir.mul(p, const(weight))) if weight else g


def rms(s, q, g, beta):
    """The running root mean square of the gradient: s = sqrt(v / (1 - beta)) for v = beta * v + (1 - beta) * g^2, as v
    itself underflows in f16. q is what rounding drops from s, which a step may change by only one unit of f16."""
    # s'^2 = beta s^2 + g^2, so s' - s = (g^2 - (1 - beta) s^2) / (s' + s), on g and s divided by the larger one
    a = hbir.abs(g)
    top = hbir.max(hbir.max(s, a), const(EPS))
    k = hbir.reciprocal(top)
    x = hbir.mul(s, k)
    xx, yy = hbir.mul(x, x), hbir.mul(hbir.mul(a, k), hbir.mul(a, k))
    root = hbir.sqrt(hbir.add(hbir.add(hbir.mul(xx, const(beta)), yy), const(1e-6)))  # never 0
    u = hbir.mul(hbir.sub(yy, hbir.mul(xx, const(1 - beta))), hbir.reciprocal(hbir.add(root, x)))
    return carry(s, hbir.add(q, hbir.mul(u, top)))


def ratio(x, s):
    return hbir.mul(x, hbir.reciprocal(hbir.add(s, const(EPS))))


def apply(p, r, d, lr, scale):
    """p - lr * scale * d in f16, where r carries what rounding drops into the next step (Kahan). Returns new p and r."""
    # two factors, because lr / batch as one f16 number loses its digits below 6e-5
    return carry(p, hbir.sub(r, hbir.mul(hbir.mul(d, lr), const(scale))))


def carry(p, u):
    """p + u in f16 and what rounding dropped from it. Where u is larger than p, the new p may be a neighbor of the f16
    number nearest to the sum of both. That sum is right, but load rounds it anew, so predictions may change a tiny bit."""
    new = hbir.add(p, u)
    return new, hbir.sub(u, hbir.sub(new, p))
