from dataclasses import dataclass

from hbdk4.compiler import ir
from hbdk4.compiler.ops import hbir

from ..ops.base import const
from .base import Optimizer, decay, params, ratio, rms


@dataclass
class Adam(Optimizer):
    """torch.optim.Adam; eps is fixed, see EPS. m is the running mean of the gradient, s and q are those of rms."""

    params: object = params()
    betas: tuple = (0.9, 0.999)
    weight_decay: float = 0.0

    slots = ("m", "s", "q")

    def direction(self, g, slots, p, scale):
        (m, s, q), (b1, b2) = slots, self.betas
        g = decay(g, p, self.weight_decay, scale)
        m = hbir.add(hbir.mul(m, const(b1)), hbir.mul(g, const(1 - b1)))
        s, q = rms(s, q, g, b2)
        return ratio(m, s), [m, s, q]

    def factor(self, scale):
        return 1.0  # m / s does not depend on the scale of the gradient


@dataclass
class AdamW(Adam):
    """torch.optim.AdamW: w -= lr * weight_decay * w next to the step of Adam, not a part of the gradient."""

    weight_decay: float = 0.01

    numbers = 2
    decoupled = True

    def direction(self, g, slots, p, scale, undo):
        d, slots = Adam(betas=self.betas).direction(g, slots, p, scale)
        w = self.weight_decay if isinstance(self.weight_decay, ir.Value) else const(self.weight_decay)  # see decay
        # in one sum with d, which changes from step to step: alone, so small a number would be lost in every one
        return hbir.add(d, hbir.mul(p, hbir.mul(undo, w))), slots
