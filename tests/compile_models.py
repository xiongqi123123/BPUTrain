"""x86 side of the step-2 check: compile models of different depth and width, and store what PyTorch float32 computes.

  PYTHONPATH=. python3 tests/compile_models.py <out dir> <model>|reject
  then on the board: PYTHONPATH=. python3 tests/check_models.py <out dir>/*
ref.npz: 8 batches, and from plain autograd + torch.optim.SGD: the first gradients, then losses and final weights of
STEPS steps.
"""

import os
import sys

import numpy as np
import torch
from torch import nn

import bputrain as bt

STEPS, LR = 40, 0.05


def mlp(*sizes, bias=True):
    m = [l for a, b in zip(sizes, sizes[1:]) for l in (nn.Linear(a, b, bias=bias), nn.ReLU())]
    return nn.Sequential(*m[:-1])


class Residual(nn.Module):  # not a plain chain: a skip connection, functional relu, flattened input
    def __init__(self):
        super().__init__()
        self.inp, self.mid, self.out = nn.Linear(100, 300), nn.Linear(300, 300), nn.Linear(300, 7)

    def forward(self, x):
        h = nn.functional.relu(self.inp(x.flatten(1)))
        return self.out(h + nn.functional.relu(self.mid(h)))


class Scalar(nn.Module):  # arithmetic with plain numbers
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Linear(100, 200), nn.Linear(200, 5)

    def forward(self, x):
        return self.b(nn.functional.relu(self.a(x * 0.5 - 0.1)) * 1.5 + 0.25)


MODELS = {  # model, input shape, batch, classes, momentum
    "mnist": (lambda: mlp(784, 1024, 1024, 10), (784,), 512, 10, 0.9),
    "small": (lambda: mlp(784, 256, 10), (784,), 128, 10, 0.9),
    "deep": (lambda: mlp(784, 512, 512, 512, 512, 10), (784,), 256, 10, 0.9),
    "nobias": (lambda: mlp(784, 512, 10, bias=False), (784,), 512, 10, 0.0),
    "residual": (Residual, (10, 10), 100, 7, 0.9),
    "scalar": (Scalar, (100,), 64, 5, 0.9),
}


def check(name, out):
    make, shape, batch, classes, mom = MODELS[name]
    torch.manual_seed(0)
    model, d = make(), os.path.join(out, name)
    x = (torch.rand(8, batch, *shape) * (torch.rand(8, batch, *shape) < 0.2)).half().float()
    y = (x.flatten(2) @ torch.randn(int(np.prod(shape)), classes)).argmax(-1)  # learnable labels
    bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=mom), example=(x[0], y[0]), out=d)

    ref = dict(x=x.numpy().astype(np.float16), y=y.numpy(), lr=LR, logits=model(x[0]).detach().numpy())
    opt, losses = torch.optim.SGD(model.parameters(), lr=LR, momentum=mom), []
    for i in range(STEPS):
        opt.zero_grad()
        l = nn.functional.cross_entropy(model(x[i % 8]), y[i % 8])
        l.backward()
        if i == 0:
            ref |= {f"g{j}": p.grad.numpy() * batch for j, p in enumerate(model.parameters())}
        opt.step()
        losses.append(l.item())
    ref |= {f"w{j}": p.detach().numpy() for j, p in enumerate(model.parameters())}
    np.savez_compressed(os.path.join(d, "ref.npz"), losses=losses, **ref)
    print(f"OK {name}: torch loss {losses[0]:.4f} -> {losses[-1]:.4f}")


def reject():
    """What the BPU cannot train must fail before the long compile, and name the reason."""
    x, y = torch.rand(8, 16), torch.randint(0, 4, (8,))
    frozen = mlp(16, 16, 4)
    frozen[0].weight.requires_grad_(False)
    ce = nn.CrossEntropyLoss()
    for want, model, loss, x in (
        ("gelu", nn.Sequential(nn.Linear(16, 16), nn.GELU(), nn.Linear(16, 4)), ce, x),
        ("convolution", nn.Sequential(nn.Conv1d(2, 4, 3), nn.Flatten(), nn.Linear(24, 4)), ce, x.reshape(8, 2, 8)),
        ("0.weight", frozen, ce, x),
        ("MSELoss", mlp(16, 16, 4), nn.MSELoss(), x),
    ):
        try:
            bt.compile(model, loss=loss, optimizer=bt.SGD(), example=(x, y), out="/tmp/reject")
        except NotImplementedError as e:
            assert want in str(e), e
            print(f"OK rejected: {e}")
        else:
            raise AssertionError(f"{want} was accepted")


if __name__ == "__main__":
    reject() if sys.argv[2] == "reject" else check(sys.argv[2], sys.argv[1])
