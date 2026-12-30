from dataclasses import dataclass

from hbdk4.compiler.ops import hbir

from ..ops.base import const
from .base import Optimizer, decay, ratio, rms


@dataclass
class Adam(Optimizer):
    """torch.optim.Adam; eps is fixed, see EPS. m is the running mean of the gradient, s and q are those of rms."""

    betas: tuple = (0.9, 0.999)
    weight_decay: float = 0.0

    slots = ("m", "s", "q")

    def direction(self, g, slots, p, scale):
        (m, s, q), (b1, b2) = slots, self.betas
        g = decay(g, p, self.weight_decay / scale)
        m = hbir.add(hbir.mul(m, const(b1)), hbir.mul(g, const(1 - b1)))
        s, q = rms(s, q, g, b2)
        return ratio(m, s), [m, s, q]

    def factor(self, scale):
        return 1.0  # m / s does not depend on the scale of the gradient
