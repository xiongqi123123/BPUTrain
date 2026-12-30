"""The public interface, all that examples may use: compile() on an x86 host, Trainer on the board.

    import bputrain as bt
    bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=0.9), example=(x, y), out="mnist_train")

    t = bt.Trainer("mnist_train")
    loss = t.step(x, y, lr=0.1)     # x: (batch, ...) floats, y: (batch,) class indices; batch is fixed by bt.compile
    for x, y in bt.prefetch(batches):       # prepares the next batch while the BPU works
        loss = t.step(x, y, lr=0.1)
    logits = t.predict(x)           # any number of samples
    t.save("mnist.npz")             # float32, keyed and shaped like model.state_dict()
    t.load("mnist.npz")             # the optimizer restarts from zero, e.g. momentum

Arguments are checked here; compiler/ and runtime/ below trust what they get. Those two never import each other: all they
share is the training package, described in targets.py.
"""

import copy
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .runtime import Session
from .targets import FORMAT, TARGETS


def compile(model, loss, optimizer, example, out, jobs=16):
    """Turn a PyTorch model into a training package in directory out. Needs torch and hbdk4.

    Training starts from the current weights of model. example is one batch (x, y), used for its shapes only. The cores of
    the BPU share each batch equally, so its size should be a multiple of their number, 4 on the RDK S600. Each core
    normalizes its own share, so batch normalization works as in PyTorch with one process per GPU.
    """
    from torch import nn

    from . import compiler

    if type(loss) is not nn.CrossEntropyLoss or loss.weight is not None or loss.label_smoothing:
        raise NotImplementedError(f"loss {loss}: only a plain nn.CrossEntropyLoss() is supported")
    if not isinstance(optimizer, compiler.Optimizer):
        raise NotImplementedError(f"optimizer {optimizer}: use one of bputrain, such as bt.SGD or bt.Adam")
    if frozen := [n for n, p in model.named_parameters() if not p.requires_grad]:
        raise NotImplementedError(f"frozen parameters are not supported: {frozen}")
    x, y = example[0].detach().float().cpu(), example[1].cpu()
    if y.shape != x.shape[:1] or y.is_floating_point():
        raise ValueError(f"example y must hold one class index per sample, got {y.dtype} {tuple(y.shape)}")
    model = copy.deepcopy(model).float().cpu()
    classes = model.eval()(x).shape[-1]
    if not 2 <= classes <= 100:
        raise NotImplementedError(f"{classes} classes: 2 to 100 are supported")  # range of log in compiler/ops/loss.py
    compiler.write_package(model, loss.reduction, optimizer, x, y, classes, out, jobs)


def prefetch(batches):
    """Yields what the iterable batches yields, while a thread already prepares the next one: the BPU need not wait."""
    batches, end = iter(batches), object()
    with ThreadPoolExecutor(1) as thread:
        later = thread.submit(next, batches, end)
        while (now := later.result()) is not end:
            later = thread.submit(next, batches, end)
            yield now


class Trainer:
    """Trains a package written by compile(). Needs numpy, g++ and the board's hobot libraries."""

    _session = None

    def __init__(self, path):
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        if self.meta.get("format", 1) != FORMAT:
            raise RuntimeError(f"{path} has format {self.meta.get('format', 1)}, this bputrain reads {FORMAT}: "
                               "compile it again")
        self._session = Session(path, TARGETS[self.meta["target"]], self.meta["offsets"], self.meta["cores"])
        with np.load(os.path.join(path, "init.npz")) as init:
            for k in init.files:
                self._session.write(k, init[k])
        self._steps = 0  # since the optimizer started from zero
        self._counters = dict(self.meta["counters"])

    def step(self, x, y, lr):
        """One training step; returns the loss before it, reduced as the nn.CrossEntropyLoss given to compile()."""
        x, y = np.ascontiguousarray(x, np.float32), np.asarray(y)
        if list(x.shape) != self.meta["x"] or y.shape != x.shape[:1] or y.dtype.kind not in "iu":
            raise ValueError(f"expected x {self.meta['x']} and one integer label per sample, got x {list(x.shape)}, "
                             f"y {list(y.shape)} {y.dtype}")
        self._steps += 1
        self._counters = {k: n + 1 for k, n in self._counters.items()}
        if self.meta.get("betas"):  # Adam: bias correction, and s in optim/adam.py is sqrt(v / (1 - b2))
            b1, b2 = self.meta["betas"]
            lr *= math.sqrt((1 - b2**self._steps) / (1 - b2)) / (1 - b1**self._steps)
        return self._session.step(x, np.ascontiguousarray(y, np.int64), lr) * self.meta["loss_scale"]

    def predict(self, x):
        """Logits (samples, classes) for any number of samples."""
        x, (batch, *shape) = np.ascontiguousarray(x, np.float32), self.meta["x"]
        if list(x.shape[1:]) != shape:
            raise ValueError(f"expected x [any, {', '.join(map(str, shape))}], got {list(x.shape)}")
        out = np.empty((len(x), self.meta["classes"]), np.float32)
        for i in range(0, len(x), batch):
            part = x[i:i + batch]
            n = len(part)
            if n < batch:
                part = np.concatenate([part, np.zeros([batch - n, *shape], np.float32)])
            out[i:i + n] = self._session.predict(part, self.meta["classes"])[:n]
        return out

    def state_dict(self):
        """float32 weights and running statistics as numpy arrays, keyed and shaped like model.state_dict()."""
        state = {name: self._session.read(f"{kind}{i}", shape).astype(np.float32) + self._session.read(f"{rest}{i}", shape)
                 for i, (name, shape, kind, rest) in enumerate(self._tensors())}
        return state | {k: np.int64(n) for k, n in self._counters.items()}

    def _tensors(self):
        """Name, shape and the two letters in targets.py of all that is trained or tracked."""
        return [(*t, "p", "r") for t in self.meta["params"]] + [(*t, "b", "e") for t in self.meta["stats"]]

    def save(self, path):
        np.savez(path, **self.state_dict())

    def load(self, path):
        with np.load(path) as f:
            new = {k: f[k].astype(np.float32) for k in f.files}
        want = {name: tuple(shape) for name, shape, *_ in self._tensors()} | {k: () for k in self._counters}
        if {k: v.shape for k, v in new.items()} != want:
            raise ValueError(f"{path} does not match this model: expected {want}")
        for i, (name, _, kind, rest) in enumerate(self._tensors()):
            p = new[name].astype(np.float16)
            self._session.write(f"{kind}{i}", p)
            self._session.write(f"{rest}{i}", new[name] - p)
            for slot in self.meta["slots"] if kind == "p" else ():
                self._session.write(f"{slot}{i}", np.zeros_like(p))
        self._steps, self._counters = 0, {k: int(new[k]) for k in self._counters}

    def close(self):
        """Free the BPU memory; also happens when the object is garbage collected."""
        if self._session:
            self._session.close()
