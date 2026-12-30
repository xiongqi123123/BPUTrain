"""The public interface, all that examples may use: compile() on an x86 host, Trainer on the board.

    import bputrain as bt
    bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=0.9), example=(x, y), out="mnist_train")

    t = bt.Trainer("mnist_train")
    loss = t.step(x, y, lr=0.1)     # x: (batch, ...) floats or ids, y: as in example; bt.compile has fixed the shapes
    for x, y in bt.prefetch(batches, t):    # prepares the next batch while the BPU works
        loss = t.step(x, y, lr=0.1)
    logits = t.predict(x)           # what the model returns, for any number of samples
    t.save("mnist.npz")             # float32, keyed and shaped like model.state_dict()
    t.load("mnist.npz")             # the optimizer restarts from zero, e.g. momentum

Arguments are checked here; compiler/ and runtime/ below trust what they get. Those two never import each other: all they
share is the training package, described in targets.py.
"""

import copy
import json
import math
import operator
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .runtime import Session
from .targets import FORMATS, TARGETS

SAME = "format", "params", "stats", "slots", "betas", "scale"  # of meta.json, for training to go on with a saved state


def compile(model, loss, optimizer, example, out, jobs=16, loss_scale=1, clip_grad_norm=None):
    """Turn a PyTorch model into a training package in directory out. Needs torch and hbdk4.

    Training starts from the current weights of model. example is one batch (x, y), used for its shapes only. If x is a tensor
    of int32 or int64, x are ids for nn.Embedding layers of the model; otherwise it becomes floats. The cores of the BPU
    share each batch equally, so its size should be a multiple of their number, 4 on the RDK S600. Each core
    normalizes its own share, so batch normalization works as in PyTorch with one process per GPU.

    loss is nn.CrossEntropyLoss, also with weight, ignore_index and label_smoothing, or any loss(output, y): output is what
    the model returns in training, y one tensor or a list of tensors, as in example, and the first dimension of all is the
    batch. Labels arrive as f16 numbers, which hold integers up to 2048. Every core computes the loss of its own share, so
    it must be a sum over the samples, not a mean.
    Divide by what depends on the whole batch, such as the number of objects, when you prepare y.
    The BPU computes loss_scale * loss, for gradients that f16 cannot hold otherwise (below 6e-5); the training is the same.
    clip_grad_norm: as torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm) before every update.
    jobs: threads of the compiler. Two of its processes run at the same time, and each uses this many.
    """
    import torch
    from torch import nn
    from torch.utils._pytree import tree_leaves

    from . import compiler

    if not isinstance(optimizer, compiler.Optimizer):
        raise NotImplementedError(f"optimizer {optimizer}: use one of bputrain, such as bt.SGD or bt.Adam")
    if frozen := [n for n, p in model.named_parameters() if not p.requires_grad]:
        raise NotImplementedError(f"frozen parameters are not supported: {frozen}; keep requires_grad and put them in a "
                                  "group with lr_scale=0, see the optimizer")
    if clip_grad_norm is not None and not clip_grad_norm > 0:
        raise ValueError(f"clip_grad_norm {clip_grad_norm}: give a number above 0, or None")
    groups = None  # weight_decay and lr_scale by name of the parameter
    if optimizer.params is not None:
        named, groups = {id(p): n for n, p in model.named_parameters()}, {}
        for group in optimizer.params:
            for p in group["params"]:
                if id(p) not in named:
                    raise ValueError("params of the optimizer: a tensor that is not a parameter of the model")
                if named[id(p)] in groups:
                    raise ValueError(f"{named[id(p)]} is in two groups of parameters")
                groups[named[id(p)]] = group["weight_decay"], group["lr_scale"]
        if left := [n for n in named.values() if n not in groups]:
            raise ValueError(f"parameters in no group: {left}; with lr_scale 0 they stay as they are")
    model, x, y = copy.deepcopy(model).float().cpu(), example[0].detach().cpu(), example[1]
    x = x.long() if x.dtype in (torch.int32, torch.int64) else x.float()
    with torch.no_grad():
        output, outs = copy.deepcopy(model).train()(x), model.eval()(x)
    single = {"y": isinstance(y, torch.Tensor), "outs": isinstance(outs, torch.Tensor)}
    ys, outs = [y] if single["y"] else y, [outs] if single["outs"] else outs
    for name, tensors in ("example y", ys), ("what the model returns", [*tree_leaves(output), *outs]):
        if not all(isinstance(v, torch.Tensor) and v.shape[:1] == x.shape[:1] for v in tensors):
            raise ValueError(f"{name} must be a tensor or a list of tensors, the first dimension of each being the batch")

    classes, scale, each = None, 1 / loss_scale, None
    if type(loss) is nn.CrossEntropyLoss:
        if loss.reduction == "none":
            raise NotImplementedError(f"loss {loss}: reduction='none' is not supported, the loss must be one number")
        if not isinstance(output, torch.Tensor) or not single["y"] or y.shape != x.shape[:1] or y.is_floating_point():
            raise ValueError(f"{loss} needs a model with one output, and one class index per sample as example y")
        classes = output.shape[-1]
        if not 2 <= classes <= 100:
            raise NotImplementedError(f"{classes} classes: 2 to 100 are supported")  # range of log in compiler/ops/loss.py
        mean, weight = loss.reduction == "mean", loss.weight
        if weight is not None:  # the largest as 1, for f16: a mean stays the same, and a sum gets it back from scale
            weight = weight.detach().float().cpu()
            used = weight[weight != 0].abs()
            if not len(used) or used.min() < used.max() * 2**-14:
                raise NotImplementedError(f"loss {loss}: weights that are not 0 can differ up to 16384 times, for f16")
            weight, scale = weight / used.max(), scale * (1 if mean else used.max().item())
        # With these, how much a sample counts depends on the others: Trainer tells grad.hbm in one more y. Labels of the
        # default ignore_index -100 stay out of range, which step rejects.
        if loss.ignore_index != -100 or mean and weight is not None:
            each = dict(weight=None if weight is None else weight.tolist(), ignore=loss.ignore_index, mean=mean)
            ys.append(torch.ones(len(x)))
        if mean:
            scale /= len(x)
        loss = compiler.cross_entropy(classes, weight, loss.label_smoothing, bool(each))
    elif isinstance(loss, nn.Module) and any(True for _ in loss.parameters()):
        raise NotImplementedError(f"loss {loss}: a loss with parameters of its own is not supported")
    if loss_scale != 1 and (loss_scale < 1 or scale < 2**-14):
        raise ValueError(f"loss_scale {loss_scale}: f16 needs 1 to 16384, divided by the batch size for a mean")

    def total(output, ys):
        value = loss(output, ys[0] if single["y"] and not each else ys)
        if not isinstance(value, torch.Tensor) or value.ndim:
            raise ValueError("the loss must return one number, a tensor without dimensions")
        return value if loss_scale == 1 else value * loss_scale

    ys = [v.detach().float().cpu() for v in ys]
    if len(x) > 1:
        _check_sum(total, output, ys, len(x) // 2)
        _check_sum(total, output, [torch.rand_like(v) for v in ys], len(x) // 2)  # zeros may hide a division by their sum
    compiler.write_package(model, total, scale, optimizer, x, ys, out, jobs, [list(v.shape) for v in outs], groups,
                           clip_grad_norm and float(clip_grad_norm), single=single, classes=classes,
                           **({"cross_entropy": each} if each else {}))


def _check_sum(loss, output, ys, half):
    """The loss of a batch must be the sum of those of its halves. Random numbers stand for the output of the model."""
    import torch
    from torch.utils._pytree import tree_map

    output = tree_map(torch.rand_like, output)
    whole, first, second = (loss(*tree_map(lambda v: v[part], (output, ys)))
                            for part in (slice(None), slice(half), slice(half, None)))
    if not torch.isclose(whole, first + second, rtol=1e-3, equal_nan=True):
        raise ValueError(f"the loss must be a sum over the samples, as with reduction='sum': for a batch it is {whole:.6g}, "
                         f"for its halves {first:.6g} and {second:.6g}")


def prefetch(batches, trainer=None):
    """Yields what the iterable batches yields, while a thread already prepares the next one: the BPU need not wait.

    With the Trainer whose step(x, y, lr) takes them, batches must yield pairs x, y. The thread then also copies them to BPU
    memory, which step would do first. They come as numpy arrays that cannot be changed in place: step would not notice.
    """
    batches, end = iter(batches), object()

    def prepare():
        batch = next(batches, end)
        return batch if trainer is None or batch is end else trainer._ahead(batch)

    with ThreadPoolExecutor(1) as thread:
        later = thread.submit(prepare)
        while (now := later.result()) is not end:
            later = thread.submit(prepare)
            yield now


class Trainer:
    """Trains a package written by compile(). Needs numpy, g++ and the board's hobot libraries."""

    _session = None

    def __init__(self, path, seed=0):
        """seed: of the random numbers for Dropout, which are the same in every training with the same seed."""
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        if (found := self.meta.get("format", 1)) not in FORMATS:
            raise RuntimeError(f"{path} has format {found}, this bputrain reads {FORMATS}: "
                               f"{'compile it again' if found < FORMATS[0] else 'it needs a newer one'}")
        self._session = Session(path, TARGETS[self.meta["target"]], self.meta["offsets"], self.meta["cores"],
                                self.meta["classes"] or 0, self.meta.get("noise", ()), self.meta.get("clip", 0.0),
                                self.meta["scale"])
        self.grad_norm = None  # of the gradients in the last step before clipping, with clip_grad_norm in compile()
        self._seed = int(seed)
        with np.load(os.path.join(path, "init.npz")) as init:
            for k in init.files:
                self._session.write(k, init[k])
        # The two input buffers: the arrays that prefetch put there for a step to come, the one it filled last, and the one
        # that a running step reads. Under _lock, but filling is not, so that step need not wait for it.
        self._ready, self._last, self._running, self._lock = [(), ()], 1, None, threading.Lock()
        self._filling = threading.Lock()  # held by the thread that does
        self._steps = 0  # since the optimizer started from zero
        self._counters = dict(self.meta["counters"])

    def step(self, x, y, lr):
        """One training step; returns the loss before it. y: one array or a list of them, as in the example for compile()."""
        steps, lr = self._steps + 1, [lr]
        if self.meta.get("betas"):  # Adam: bias correction, and s in optim/adam.py is sqrt(v / (1 - b2))
            b1, b2 = self.meta["betas"]
            fix = math.sqrt((1 - b2**steps) / (1 - b2)) / (1 - b1**steps)
            lr = [lr[0] * fix, 1 / fix]  # update.hbm takes the second one for AdamW only
        data = [x, *([y] if self.meta["single"]["y"] else y)]
        with self._lock:
            ready = [i for i, v in enumerate(self._ready) if len(v) == len(data) and all(map(operator.is_, v, data))]
            slot = ready[0] if ready else 1 - self._last  # never the one being filled
            self._ready[slot], self._running = (), slot
        try:
            loss = self._session.step(slot, lr, *(() if ready else self._inputs(data)), seed=self._seed, step=steps)
        finally:
            self._running = None
        self._steps, self._counters = steps, {k: n + 1 for k, n in self._counters.items()}
        self.grad_norm = self._session.norm if "clip" in self.meta else None
        return loss * self.meta["scale"]

    def _ahead(self, batch):
        """For prefetch: x and y as arrays that cannot be changed, already in the input buffer that no step needs."""
        x, y = batch
        single = self.meta["single"]["y"]
        data = [np.asarray(v).view() for v in (x, *([y] if single else y))]
        for v in data:
            v.flags.writeable = False
        with self._filling:
            with self._lock:
                slot = 1 - (self._last if self._running is None else self._running)
                self._ready[slot], self._last = (), slot
            try:
                self._session.fill(slot, *self._inputs(data))
                self._ready[slot] = data
            except Exception:
                pass  # the same happens again in step, which is where it belongs
        return data[0], data[1] if single else data[1:]

    def _inputs(self, data):
        """x and what y holds, checked, as the arrays that Session takes."""
        x, ys, each = self._input(data[0]), [np.asarray(v) for v in data[1:]], self.meta.get("cross_entropy")
        want = [self.meta.get("ids") or self.meta["x"], *self.meta["y"][:-1 if each else None]]  # Trainer makes that one
        got = [list(v.shape) for v in (x, *ys)]
        if got != want:
            raise ValueError(f"expected x {want[0]} and y {want[1:]}, got x {got[0]} and y {got[1:]}")
        for v in ys:
            if self.meta["classes"]:  # their range is checked in runtime.cc: here it would take 2% of a step of a small model
                if v.dtype.kind not in "iu":
                    raise ValueError(f"y must hold integer class labels, got {v.dtype}")
            elif v.dtype.kind in "iu" and (v.min() < -2048 or v.max() > 2048):
                raise ValueError("y has integers beyond 2048, which f16 cannot hold")
        ys = [np.ascontiguousarray(v, np.float32) for v in ys]
        return x, self._labels(ys[0], **each) if each else ys

    @staticmethod
    def _labels(y, weight, ignore, mean):
        """For nn.CrossEntropyLoss with ignore_index, or weight and a mean: the labels, 0 where ignored, and what the loss of
        each sample is multiplied with: 0 there, else 1, for a mean the batch size over the weights of all others summed."""
        times = (y != ignore).astype(np.float32)
        if mean:
            total = (times * (1 if weight is None else np.take(weight, y.astype(np.int64), mode="clip"))).sum()
            if not abs(total) * 65504 >= len(y):  # 0, or else times would be beyond f16
                raise ValueError(f"the labels of the batch that count (not ignore_index {ignore}) have weights {total:g} in "
                                 "all, too little for a mean")
            times *= len(y) / total
        return [np.where(y == ignore, 0, y), times]

    def predict(self, x):
        """What the model returns in evaluation, e.g. logits, for any number of samples."""
        x, (batch, *shape) = self._input(x), self.meta.get("ids") or self.meta["x"]
        if list(x.shape[1:]) != shape:
            raise ValueError(f"expected x [any, {', '.join(map(str, shape))}], got {list(x.shape)}")
        outs = [np.empty((len(x), *s[1:]), np.float32) for s in self.meta["outs"]]
        for i in range(0, len(x), batch):
            part = x[i:i + batch]
            n = len(part)
            if n < batch:
                part = np.concatenate([part, np.zeros([batch - n, *shape], x.dtype)])
            for out, new in zip(outs, self._session.predict(part, self.meta["outs"])):
                out[i:i + n] = new[:n]
        return outs[0] if self.meta["single"]["outs"] else outs

    def _input(self, x):
        """x as an array of the numbers that the BPU takes."""
        if "ids" not in self.meta:
            return np.ascontiguousarray(x, np.float32)
        x, end = np.asarray(x), self.meta["words"]
        if x.dtype.kind not in "iu" or x.min() < 0 or x.max() >= end:
            raise ValueError(f"x must hold integers from 0 to {end - 1}, got {x.dtype} from {x.min()} to {x.max()}")
        return np.ascontiguousarray(x, np.int32)

    def state_dict(self):
        """float32 weights and running statistics as numpy arrays, keyed and shaped like model.state_dict()."""
        state = {name: self._session.read(f"{kind}{i}", shape).astype(np.float32) + self._session.read(f"{rest}{i}", shape)
                 for i, (name, shape, kind, rest) in enumerate(self._tensors())}
        return state | {k: np.int64(n) for k, n in self._counters.items()}

    def _tensors(self):
        """Name, shape and the two letters in targets.py of all that is trained or tracked."""
        return [(*t, "p", "r") for t in self.meta["params"]] + [(*t, "b", "e") for t in self.meta["stats"]]

    def save(self, path, resume=False):
        """The weights, as state_dict(), or with resume all that load() needs for this package to go on exactly from here."""
        if not resume:
            return np.savez(path, **self.state_dict())
        about = {k: self.meta[k] for k in SAME} | {"steps": self._steps, "seed": self._seed, "counters": self._counters}
        np.savez(path, resume=json.dumps(about), **{k: self._session.read(k, s) for k, s in self._arrays().items()})

    def _arrays(self):
        """Name, see targets.py, and shape of all tensors of the training state."""
        return {f"{k}{i}": shape for i, (_, shape, *kinds) in enumerate(self._tensors())
                for k in (*kinds, *(self.meta["slots"] if kinds[0] == "p" else ()))}

    def load(self, path):
        """What save() wrote. After weights the optimizer starts from zero."""
        with np.load(path) as f:
            new = {k: f[k] for k in f.files}
        if "resume" in new and new["resume"].dtype.kind == "U":
            about = json.loads(str(new["resume"]))
            if other := [k for k in SAME if about[k] != self.meta[k]]:
                raise ValueError(f"{path} is from the training of another package: {', '.join(other)} differ")
            for k in self._arrays():
                self._session.write(k, new[k])
            self._steps, self._seed, self._counters = about["steps"], about["seed"], about["counters"]
            return
        new = {k: v.astype(np.float32) for k, v in new.items()}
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
        with self._filling:
            self._session.close()
