from dataclasses import dataclass

from hbdk4.compiler.ops import hbir

from ..ops.base import const
from .base import Optimizer, decay, params


@dataclass
class SGD(Optimizer):
    """v = momentum * v + grad + weight_decay * w; w -= lr * v, as torch.optim.SGD. lr is an input of every step."""

    params: object = params()
    momentum: float = 0.0
    weight_decay: float = 0.0
    nesterov: bool = False

    def __post_init__(self):
        if self.nesterov and not self.momentum:
            raise ValueError("nesterov needs a momentum")
        super().__post_init__()

    @property
    def slots(self):
        return ("v",) if self.momentum else ()

    def direction(self, g, slots, p, scale):
        g = decay(g, p, self.weight_decay, scale)
        if not self.momentum:
            return g, []
        v = hbir.add(hbir.mul(slots[0], const(self.momentum)), g)
        return hbir.add(g, hbir.mul(v, const(self.momentum))) if self.nesterov else v, [v]
