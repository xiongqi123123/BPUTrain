from dataclasses import dataclass

from hbdk4.compiler.ops import hbir

from ..ops.base import const
from .base import Optimizer


@dataclass
class SGD(Optimizer):
    """v = momentum * v + grad + weight_decay * w; w -= lr * v, as torch.optim.SGD. lr is an input of every step."""

    momentum: float = 0.0
    weight_decay: float = 0.0

    @property
    def slots(self):
        return ("v",) if self.momentum else ()

    def direction(self, g, slots, p, scale):
        if self.weight_decay:
            g = hbir.add(g, hbir.mul(p, const(self.weight_decay / scale)))
        if not self.momentum:
            return g, []
        v = hbir.add(hbir.mul(slots[0], const(self.momentum)), g)
        return v, [v]
