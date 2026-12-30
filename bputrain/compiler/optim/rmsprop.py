from dataclasses import dataclass

from hbdk4.compiler.ops import hbir

from ..ops.base import const
from .base import Optimizer, decay, params, ratio, rms


@dataclass
class RMSprop(Optimizer):
    """torch.optim.RMSprop, not centered; eps is fixed, see EPS. s and q are those of rms, v is the momentum."""

    params: object = params()
    alpha: float = 0.99
    weight_decay: float = 0.0
    momentum: float = 0.0

    @property
    def slots(self):
        return ("s", "q", "v") if self.momentum else ("s", "q")

    def direction(self, g, slots, p, scale):
        s, q, *v = slots
        g = decay(g, p, self.weight_decay, scale)
        s, q = rms(s, q, g, self.alpha)
        d = ratio(g, s)
        if not v:
            return d, [s, q]
        d = hbir.add(hbir.mul(v[0], const(self.momentum)), d)
        return d, [s, q, d]

    def factor(self, scale):
        return (1 - self.alpha) ** -0.5  # s is that much larger than the root mean square
