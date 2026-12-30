from dataclasses import dataclass

from hbdk4.compiler.ops import hbir

from ..ops.base import const
from .base import Optimizer, carry

EPS = 2.0**-14  # smallest normal f16 number, for gradients summed over the batch


@dataclass
class Adam(Optimizer):
    """torch.optim.Adam without weight decay; eps is fixed, see EPS.

    m is the running mean of the gradient. Instead of v, the running mean of its square, which underflows in f16,
    s = sqrt(v / (1 - b2)) is kept, with q for what rounding drops from it: a step changes s by about one unit of f16.
    """

    betas: tuple = (0.9, 0.999)

    slots = ("m", "s", "q")
    scaled = False  # m / s does not depend on the scale of the gradient

    def direction(self, g, slots, p, scale):
        (m, s, q), (b1, b2) = slots, self.betas
        m = hbir.add(hbir.mul(m, const(b1)), hbir.mul(g, const(1 - b1)))
        # s'^2 = b2 s^2 + g^2, so s' - s = (g^2 - (1 - b2) s^2) / (s' + s), on g and s divided by the larger one
        a = hbir.abs(g)
        top = hbir.max(hbir.max(s, a), const(EPS))
        k = hbir.reciprocal(top)
        x = hbir.mul(s, k)
        xx, yy = hbir.mul(x, x), hbir.mul(hbir.mul(a, k), hbir.mul(a, k))
        root = hbir.sqrt(hbir.add(hbir.add(hbir.mul(xx, const(b2)), yy), const(1e-6)))  # never 0
        u = hbir.mul(hbir.sub(yy, hbir.mul(xx, const(1 - b2))), hbir.reciprocal(hbir.add(root, x)))
        s, q = carry(s, hbir.add(q, hbir.mul(u, top)))
        return hbir.mul(m, hbir.reciprocal(hbir.add(s, const(EPS)))), [m, s, q]
