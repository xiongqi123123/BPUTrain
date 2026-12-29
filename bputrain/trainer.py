"""bt.Trainer: train on an RDK board with what bt.compile wrote. Needs numpy, g++ and the board's hobot libraries.

    t = bt.Trainer("mnist_train")
    loss = t.step(x, y, lr=0.1)     # x: (batch, ...) floats, y: (batch,) class indices; batch is fixed by bt.compile
    logits = t.predict(x)           # any number of samples
    t.save("mnist.npz")             # float32, keyed and shaped like model.state_dict()
    t.load("mnist.npz")             # momentum restarts from zero
"""

import ctypes
import json
import os
import subprocess

import numpy as np

from .compiler import FORMAT

HERE = os.path.dirname(os.path.abspath(__file__))
F16 = np.float16


def _library():
    src, so = os.path.join(HERE, "runtime.cc"), os.path.join(HERE, "libbputrain.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-shared", "-fPIC", src, "-o", so,
                        "-L/usr/hobot/lib", "-Wl,-rpath,/usr/hobot/lib", "-ldnn", "-lhbucp"], check=True)
    os.environ.setdefault("HB_DNN_USER_DEFINED_L2M_SIZES", "6:6:6:6")  # must match L2M in compiler.py
    lib = ctypes.CDLL(so)
    f32 = np.ctypeslib.ndpointer(np.float32, flags="C")
    lib.bt_error.restype = ctypes.c_char_p
    lib.bt_open.restype, lib.bt_open.argtypes = ctypes.c_void_p, [ctypes.c_char_p] * 2
    lib.bt_close.restype, lib.bt_close.argtypes = None, [ctypes.c_void_p]
    lib.bt_step.argtypes = [ctypes.c_void_p, f32, np.ctypeslib.ndpointer(np.int64, flags="C"), ctypes.c_float,
                            ctypes.POINTER(ctypes.c_float)]
    lib.bt_predict.argtypes = [ctypes.c_void_p, f32, f32]
    lib.bt_state.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
    return lib


class Trainer:
    _h = None

    def __init__(self, path):
        with open(os.path.join(path, "meta.json")) as f:
            self.meta = json.load(f)
        if self.meta.get("format", 1) != FORMAT:
            raise RuntimeError(f"{path} has format {self.meta['format']}, this bputrain reads {FORMAT}: compile it again")
        self._lib = _library()
        self._h = self._lib.bt_open(*(os.path.join(path, f).encode() for f in ("step.hbm", "predict.hbm")))
        if not self._h:
            raise RuntimeError(self._lib.bt_error().decode())
        with np.load(os.path.join(path, "init.npz")) as init:
            for k in init.files:
                self._state(k, init[k])

    def step(self, x, y, lr):
        """One SGD step; returns the loss before it, reduced as the nn.CrossEntropyLoss given to bt.compile."""
        x, y = np.ascontiguousarray(x, np.float32), np.asarray(y)
        if list(x.shape) != self.meta["x"] or y.shape != x.shape[:1] or y.dtype.kind not in "iu":
            raise ValueError(f"expected x {self.meta['x']} and one integer label per sample, got x {list(x.shape)}, "
                             f"y {list(y.shape)} {y.dtype}")
        loss = ctypes.c_float()
        self._check(self._lib.bt_step(self._h, x, np.ascontiguousarray(y, np.int64), lr, loss))
        return loss.value * self.meta["loss_scale"]

    def predict(self, x):
        x, shape = np.ascontiguousarray(x, np.float32), self.meta["x"]
        if list(x.shape[1:]) != shape[1:]:
            raise ValueError(f"expected x [any, {', '.join(map(str, shape[1:]))}], got {list(x.shape)}")
        out = np.empty((len(x), self.meta["classes"]), np.float32)
        for i in range(0, len(x), shape[0]):
            part, o = x[i:i + shape[0]], np.empty((shape[0], self.meta["classes"]), np.float32)
            n = len(part)
            if n < shape[0]:
                part = np.concatenate([part, np.zeros([shape[0] - n, *shape[1:]], np.float32)])
            self._check(self._lib.bt_predict(self._h, part, o))
            out[i:i + n] = o[:n]
        return out

    def state_dict(self):
        return {name: (self._state(f"p{i}").astype(np.float32) + self._state(f"r{i}")).reshape(shape)
                for i, (name, shape) in enumerate(self.meta["params"])}

    def save(self, path):
        np.savez(path, **self.state_dict())

    def load(self, path):
        with np.load(path) as f:
            new = {k: f[k].astype(np.float32) for k in f.files}
        want = {name: tuple(shape) for name, shape in self.meta["params"]}
        if {k: v.shape for k, v in new.items()} != want:
            raise ValueError(f"{path} does not match this model: expected {want}")
        for i, name in enumerate(want):
            p = new[name].astype(F16)
            self._state(f"p{i}", p)
            self._state(f"r{i}", (new[name] - p).astype(F16))
            if self.meta["momentum"]:
                self._state(f"v{i}", np.zeros_like(p))

    def close(self):
        if self._h:
            self._lib.bt_close(self._h)
            self._h = None

    __del__ = close

    def _state(self, key, value=None):
        """Read (or write) one f16 state tensor: p<i> weight, r<i> rounding residual, v<i> momentum."""
        a = np.empty(self.meta["params"][int(key[1:])][1], F16) if value is None else np.ascontiguousarray(value, F16)
        self._check(self._lib.bt_state(self._h, key.encode(), a.ctypes.data, a.nbytes, value is not None))
        return a

    def _check(self, code):
        if code:
            raise RuntimeError(self._lib.bt_error().decode())
