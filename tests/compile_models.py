"""x86 side of the step-2 check: compile models of different depth and width, and store what PyTorch float32 computes.

  PYTHONPATH=. python3 tests/compile_models.py <out dir> <model>|reject [threads]
  then on the board: PYTHONPATH=. python3 tests/check_models.py <out dir>/*
ref.npz: 8 batches, and from plain autograd + torch.optim: gradients and running statistics of the first step, then
losses and final weights of STEPS steps. Like the cores of the BPU, PyTorch normalizes every share of a batch on its own.
"""

import json
import os
import sys
import tempfile

import numpy as np
import torch
from torch import nn

import bputrain as bt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../examples/resnet"))
from model import build as resnet

STEPS = 40
LR = {"SGD": 0.05, "Adam": 1e-3, "RMSprop": 1e-4}  # the first step of RMSprop is 1 / sqrt(1 - alpha) times that of Adam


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


def cnn(channels, size, classes):
    m = [l for a, b in zip(channels, channels[1:]) for l in (nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))]
    return nn.Sequential(*m, nn.Flatten(), nn.Linear(channels[-1] * (size >> len(channels) - 1) ** 2, classes))


class Kernels(nn.Module):  # other kernel sizes and paddings, no bias, a skip connection between images, a 4-D constant
    def __init__(self):
        super().__init__()
        self.a, self.b, self.c = nn.Conv2d(2, 8, 5, padding=2), nn.Conv2d(8, 8, 1, bias=False), nn.Conv2d(8, 6, (3, 2))
        self.pool, self.out = nn.MaxPool2d((2, 3)), nn.Linear(6 * 5 * 5, 5)

    def forward(self, x):
        h = nn.functional.relu(self.a(x - torch.tensor([0.1, 0.2]).reshape(1, 2, 1, 1)))
        return self.out(self.pool(nn.functional.relu(self.c(h + self.b(h)))).flatten(1))


def windows():  # what ResNet and MobileNet use: strides, overlapping pooling, dilation, groups, depthwise
    return nn.Sequential(nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.ReLU(), nn.MaxPool2d(3, 2, 1),
                         nn.Conv2d(16, 16, 3, padding=2, dilation=2, groups=4), nn.ReLU(),
                         nn.Conv2d(16, 16, 3, padding=1, groups=16), nn.ReLU(), nn.Conv2d(16, 32, 1, stride=2), nn.ReLU(),
                         nn.Flatten(), nn.Linear(32 * 4 * 4, 10))


def norm():  # without scale and offset, too
    return nn.Sequential(nn.Linear(784, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Linear(256, 64, bias=False),
                         nn.BatchNorm1d(64, affine=False), nn.ReLU(), nn.Linear(64, 10))


class Csp(nn.Module):  # what YOLO uses: SiLU, split and concatenated channels, pooling without a stride, upsampling
    def __init__(self):
        super().__init__()
        layer = lambda a, b, stride=1: nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.SiLU())
        self.a, self.b, self.c, self.d = layer(3, 16, 2), layer(8, 8), layer(24, 32, 2), layer(48, 32)
        self.pool, self.up = nn.MaxPool2d(5, 1, 2), nn.Upsample(scale_factor=2)
        self.out = nn.Linear(32, 10)

    def forward(self, x):
        p, q = self.a(x).chunk(2, 1)
        a = torch.cat([p, self.b(q) + q, q], 1)
        b, c = self.c(a).split([8, 24], 1)
        b = torch.cat([b, self.pool(b), c[:, :8]], 1)
        return self.out(self.d(torch.cat([self.up(b), a], 1)).mean((2, 3)))


class Functions(nn.Module):  # elementwise functions and conditions, as in the losses of detectors
    def __init__(self):
        super().__init__()
        self.inp, self.out = nn.Linear(100, 200), nn.Linear(500, 5, bias=False)  # it would go back and forth, not far

    def forward(self, x):
        a, b, c, d = self.inp(x).split(50, -1)
        return self.out(torch.cat([
            torch.exp(-(a**2)), a.sigmoid() * b, torch.atan(b * 2), a / (c * c + 1), torch.sqrt(c * c + 0.1), torch.minimum(c, d),
            torch.maximum(a, d).clamp(-0.5, 2), torch.where((b > 0) & (d < 0.5), d, b * 0.5), 1 / (d**2 + 1),
            (c >= a).float() * nn.functional.silu(d)], -1))


class Activations(nn.Module):  # each for some of the features
    ALL = (nn.Tanh(), nn.GELU(), nn.GELU("tanh"), nn.ELU(), nn.SELU(), nn.Mish(), nn.LeakyReLU(), nn.ReLU6(), nn.Hardtanh(),
           nn.Hardswish(), nn.Hardsigmoid(), torch.erf, torch.asinh, lambda x: x * x.sigmoid(),
           lambda x: torch.log(x * x + 0.1), lambda x: (x * x + 0.1) ** 0.7)

    def __init__(self):
        super().__init__()
        self.inp, self.out = nn.Linear(100, 512), nn.Linear(512, 5, bias=False)

    def forward(self, x):
        return self.out(torch.cat([f(v) for f, v in zip(self.ALL, self.inp(x).split(32, -1))], -1))


class Shapes(nn.Module):  # what moves elements around, also in 5 dimensions
    def __init__(self):
        super().__init__()
        self.a, self.b = nn.Conv2d(3, 12, 3, padding=1), nn.Conv2d(48, 24, 1)
        self.out = nn.Linear(8, 10)

    def forward(self, x):
        h = nn.functional.relu(self.a(x))
        h = torch.cat([h[..., i::2, j::2] for i in (0, 1) for j in (0, 1)], 1)
        h = self.b(h)  # (N, 24, 8, 8)
        p = h.view(-1, 3, 8, 8, 8).permute(0, 1, 3, 4, 2).reshape(-1, 192, 8)
        q = h.flatten(2).transpose(1, 2).reshape(-1, 192, 8)
        a, b = torch.stack([p, q], 1).unbind(1)
        return self.out(nn.functional.relu(a + 0.5 * b.sigmoid() * h[:, 1:2, 3, :]).mean(1))


def late():  # late in training: sure of class 0, and check makes that the right answer, so all gradients are tiny
    m = mlp(784, 256, 10)
    m[-1].bias.data[0] = 7
    return m


MODELS = {  # model, input shape, batch, classes, momentum of SGD or an optimizer and its arguments (lr: instead of LR)
    "mnist": (lambda: mlp(784, 1024, 1024, 10), (784,), 512, 10, 0.9),
    "small": (lambda: mlp(784, 256, 10), (784,), 128, 10, 0.9),
    "deep": (lambda: mlp(784, 512, 512, 512, 512, 10), (784,), 256, 10, 0.9),
    "nobias": (lambda: mlp(784, 512, 10, bias=False), (784,), 512, 10, 0.0),
    "residual": (Residual, (10, 10), 50, 7, 0.9),  # a batch for two cores
    "scalar": (Scalar, (100,), 63, 5, 0.9),  # for one core
    "adam": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("Adam", {})),
    "adaml2": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("Adam", dict(weight_decay=0.01))),
    "nesterov": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("SGD", dict(momentum=0.9, nesterov=True, weight_decay=5e-3))),
    "rmsprop": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("RMSprop", {})),
    "rmsmom": (lambda: mlp(784, 256, 10), (784,), 128, 10, ("RMSprop", dict(alpha=0.9, momentum=0.9, weight_decay=0.01))),
    "late": (late, (784,), 128, 10, 0.9),
    "conv": (lambda: cnn((1, 8, 16), 16, 10), (1, 16, 16), 32, 10, 0.9),
    "kernels": (Kernels, (2, 12, 16), 32, 5, 0.9),
    "windows": (windows, (3, 32, 32), 32, 10, 0.9),
    "cnn": (lambda: cnn((3, 32, 64, 128), 32, 10), (3, 32, 32), 64, 10, 0.9),
    "large": (lambda: cnn((1, 8, 16), 136, 10), (1, 136, 136), 8, 10, ("SGD", dict(momentum=0.9, lr=0.003))),  # > 128 * 128 pixels
    "norm": (norm, (784,), 128, 10, 0.9),
    "resnet": (lambda: resnet((16, 32), 1), (3, 16, 16), 64, 10,
               ("SGD", dict(momentum=0.9, weight_decay=5e-3))),
    # at LR the smallest change grows until step 40: 0.1% of noise on the first weights moves the loss of PyTorch by 0.08
    "csp": (Csp, (3, 16, 16), 64, 10, ("SGD", dict(momentum=0.9, lr=0.01))),
    "functions": (Functions, (100,), 64, 5, 0.9),
    "activations": (Activations, (100,), 64, 5, 0.9),
    "shapes": (Shapes, (3, 16, 16), 32, 10, 0.9),
    "tiny": (lambda: resnet((16,), 1), (3, 16, 16), 64, 10, 0.9),  # as many channels as samples per core: broke hbdk4 once
}


def step(model, x, y, cores):
    """Loss and gradients of a batch; running statistics get the average of what the shares of the cores make them."""
    old, new, total = [b.clone() for b in model.buffers()], [], 0
    for a, b in zip(x.chunk(cores), y.chunk(cores)):
        for buffer, v in zip(model.buffers(), old):
            buffer.copy_(v)
        loss = nn.functional.cross_entropy(model(a), b, reduction="sum") / len(x)
        loss.backward()
        new.append([b.clone() for b in model.buffers()])
        total += loss.item()
    for buffer, *v in zip(model.buffers(), *new):
        buffer.copy_(torch.stack(v).double().mean(0))
    return total


def check(name, out, jobs):
    make, shape, batch, classes, opt = MODELS[name]
    kind, args = ("SGD", dict(momentum=opt)) if isinstance(opt, float) else (opt[0], dict(opt[1]))
    lr = args.pop("lr", LR[kind])
    torch.manual_seed(0)
    model, d = make(), os.path.join(out, name)
    x = (torch.rand(8, batch, *shape) * (torch.rand(8, batch, *shape) < 0.2)).half().float()
    y = (x.flatten(2) @ torch.randn(int(np.prod(shape)), classes)).argmax(-1)  # learnable labels
    if name == "late":
        y[:] = 0
    bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=getattr(bt, kind)(**args), example=(x[0], y[0]),
               out=d, jobs=jobs)

    ref = dict(x=x.numpy().astype(np.float16), y=y.numpy(), lr=lr, wd=args.get("weight_decay", 0.0),
               logits=model.eval()(x[0]).detach().numpy())
    model.train()
    with open(os.path.join(d, "meta.json")) as f:
        cores = json.load(f)["cores"]
    losses, opt = [], getattr(torch.optim, kind)(model.parameters(), lr, **args)
    for i in range(STEPS):
        opt.zero_grad()
        losses.append(step(model, x[i % 8], y[i % 8], cores))
        if i == 0:
            ref |= {f"g{j}": p.grad.numpy() * batch for j, p in enumerate(model.parameters())}
            ref |= {k: b.numpy().copy() for k, b in model.named_buffers()}
        opt.step()
    ref |= {f"w{j}": p.detach().numpy() for j, p in enumerate(model.parameters())}
    np.savez_compressed(os.path.join(d, "ref.npz"), losses=losses, **ref)
    print(f"OK {name}: torch loss {losses[0]:.4f} -> {losses[-1]:.4f}")


class Power(nn.Linear):
    def forward(self, x):
        return super().forward(x) ** 12


class Noise(nn.Linear):
    def forward(self, x):
        return super().forward(x + torch.randn_like(x))


def reject():
    """What the BPU cannot train must fail before the long compile, and name the reason."""
    x, y = torch.rand(8, 16), torch.randint(0, 4, (8,))
    frozen = mlp(16, 16, 4)
    frozen[0].weight.requires_grad_(False)
    ce = nn.CrossEntropyLoss()
    try:
        bt.SGD(nesterov=True)
    except ValueError as e:
        print(f"OK rejected: {e}")
    else:
        raise AssertionError("nesterov without momentum was accepted")
    for want, model, loss, x in (
        ("prelu", nn.Sequential(nn.Linear(16, 16), nn.PReLU(), nn.Linear(16, 4)), ce, x),
        ("2 or 4 dimensions", nn.Sequential(nn.Unflatten(1, (2, 2, 2, 2)), nn.BatchNorm3d(2), nn.Flatten(),
                                            nn.Linear(16, 4)), ce, x),
        ("convolution", nn.Sequential(nn.Conv1d(2, 4, 3), nn.Flatten(), nn.Linear(24, 4)), ce, x.reshape(8, 2, 8)),
        ("transposed", nn.Sequential(nn.ConvTranspose2d(1, 1, 1), nn.Flatten(), nn.Linear(16, 4)), ce,
         x.reshape(8, 1, 4, 4)),
        ("ceil_mode", nn.Sequential(nn.MaxPool2d(3, 1, ceil_mode=True), nn.Flatten(), nn.Linear(4, 4)), ce,
         x.reshape(8, 1, 4, 4)),
        ("x ** 12", Power(16, 4), ce, x),
        ("elu.default with (1000000.0", nn.Sequential(nn.Linear(16, 4), nn.ELU(1e6)), ce, x),
        ("bernoulli", nn.Sequential(nn.Linear(16, 16), nn.Dropout(0.5), nn.Linear(16, 4)), ce, x),
        ("randn_like", Noise(16, 4), ce, x),
        ("0.weight", frozen, ce, x),
        ("native::MaxPool", nn.Sequential(nn.MaxPool2d(2, 1, dilation=2), nn.Flatten(), nn.Linear(4, 4)), ce,  # on the CPU
         x.reshape(8, 1, 4, 4)),
        ("MSELoss", mlp(16, 16, 4), nn.MSELoss(), x),
    ):
        try:
            bt.compile(model, loss=loss, optimizer=bt.SGD(), example=(x, y), out="/tmp/reject")
        except RuntimeError as e:  # NotImplementedError is one
            assert want in str(e), e
            print(f"OK rejected: {e}")
        else:
            raise AssertionError(f"{want} was accepted")

    with tempfile.TemporaryDirectory() as d:
        products(os.path.join(d, "good.hbm"), 1, 64)
        try:
            products(os.path.join(d, "bad.hbm"), 2, 16385)
        except RuntimeError as e:
            assert os.listdir(d) == ["good.hbm"], "there is an HBM in spite of the error"
            print(f"OK rejected: what hbdk4 cannot convert, after another graph that it can: {e}")
        else:
            raise AssertionError("an error of hbdk4 was lost")


def products(path, count, length):
    """Compiles this many matrix products at once. If there are several, hbdk4 takes rows of up to 16384 numbers."""
    from bputrain import compiler
    from bputrain.compiler.build import build
    from bputrain.compiler.ops.mac import product, quantize
    from bputrain.targets import TARGETS

    build(lambda a, b: (product(quantize(a), quantize(b)),), dict.fromkeys("ab", [count, 16, length]), ["out"], path,
          TARGETS[compiler.TARGET], 4)


if __name__ == "__main__":
    reject() if sys.argv[2] == "reject" else check(sys.argv[2], sys.argv[1], int(sys.argv[3]) if len(sys.argv) > 3 else 16)
