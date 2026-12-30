"""What an optimizer provides, what several of them share, and how every optimizer changes the weights."""

from dataclasses import field

from hbdk4.compiler import ir
from hbdk4.compiler.ops import hbir

from ..ops.base import const

EPS = 2.0**-14  # smallest normal f16 number, for gradients summed over the batch


GROUP = "weight_decay", "lr_scale"  # what may differ between groups of parameters


def params():
    """The first field of every optimizer: the parameters of the model, or groups of them, see Optimizer.__post_init__."""
    return field(default=None, repr=False, compare=False)


class Optimizer:
    slots = ()  # one letter per f16 tensor kept for each parameter besides p and r; they start at zero
    betas = None  # for bias correction, which Trainer applies to lr
    numbers = 1  # 2: direction also gets what undoes the bias correction of lr
    decoupled = False  # weight_decay does not go into the gradient, but straight into the weights

    def __post_init__(self):
        """params as in torch.optim, None for all parameters alike, else a list of dicts: params, and GROUP if not as for
        the optimizer. The lr of step times lr_scale is that of a group."""
        if self.params is None:
            return
        try:
            given = list(self.params)
        except TypeError:
            given = None
        if not given or not all(isinstance(v, dict) or hasattr(v, "requires_grad") for v in given):
            raise TypeError(f"params {self.params!r}: give the parameters, or groups of them as dicts, and all else by "
                            f"name, as in {type(self).__name__}(model.parameters(), weight_decay=0.01)")
        groups = []
        for group in given if isinstance(given[0], dict) else [{"params": given}]:
            if not isinstance(group, dict):
                raise TypeError("params: either parameters or dicts, not both")
            if "lr" in group:
                raise ValueError("lr in a group of parameters: give lr_scale, the lr of step is multiplied with it")
            if other := set(group) - {"params", *GROUP}:
                raise NotImplementedError(f"{', '.join(sorted(other))} in a group of parameters: only {' and '.join(GROUP)} "
                                          "may differ")
            tensors = group["params"]
            tensors = [tensors] if hasattr(tensors, "requires_grad") else list(tensors)
            groups.append(dict(params=tensors, weight_decay=float(group.get("weight_decay", self.weight_decay)),
                               lr_scale=float(group.get("lr_scale", 1.0))))
        self.params = groups

    def direction(self, g, slots, p, scale, *undo):
        """g: gradient of the batch sum, which is 1 / scale times that of the loss. Returns d, for
        w -= lr * factor(scale) * d, and the new slots."""
        raise NotImplementedError

    def factor(self, scale):
        return scale  # for a d that grows with the gradient


def decay(g, p, weight, scale):
    """The gradient with weight decay. For groups of parameters weight is a tensor, one number for each, already / scale."""
    if isinstance(weight, ir.Value):  # anything else is a number, also one of numpy or torch
        return hbir.add(g, hbir.mul(p, weight))
    return hbir.add(g, hbir.mul(p, const(weight / scale))) if weight else g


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
