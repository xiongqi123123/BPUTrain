"""Python binding of runtime.cc, which is compiled on first use. Shapes are not checked here, see api.py."""

import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F16 = np.float16


def _library(target):
    src, so = os.path.join(HERE, "runtime.cc"), os.path.join(HERE, "libbputrain.so")
    newest = max(os.path.getmtime(os.path.join(HERE, f)) for f in ("runtime.cc", "noise.h"))
    if not os.path.exists(so) or os.path.getmtime(so) < newest:
        subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-shared", "-fPIC", src, "-o", so,
                        "-L/usr/hobot/lib", "-Wl,-rpath,/usr/hobot/lib", "-ldnn", "-lhbucp"], check=True)
    os.environ.setdefault("HB_DNN_USER_DEFINED_L2M_SIZES", ":".join([str(target.l2m)] * target.cores))
    # tasks of this process that are not released, 32 if not set: runtime.cc keeps up to 24 of each Trainer
    os.environ.setdefault("HB_UCP_MAX_TASK_NUM", "1024")
    lib = ctypes.CDLL(so)
    lib.bt_error.restype = ctypes.c_char_p
    lib.bt_open.restype = ctypes.c_void_p
    lib.bt_open.argtypes = [ctypes.c_char_p] * 5 + [ctypes.POINTER(ctypes.c_int64)] + [ctypes.c_int] * 3 + [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int] + [ctypes.c_double] * 2
    lib.bt_close.restype, lib.bt_close.argtypes = None, [ctypes.c_void_p]
    many, one = ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_float)
    lib.bt_fill.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, many]
    lib.bt_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, many, one, one] + [ctypes.c_uint64] * 2 + [one]
    lib.bt_predict.argtypes = [ctypes.c_void_p, ctypes.c_void_p, many]
    lib.bt_state.argtypes = [ctypes.c_void_p, ctypes.c_char, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
    return lib


def _pointers(arrays):
    return (ctypes.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))


class Session:
    """The HBMs of a package loaded on the BPU, with the state (p0, r0, ...: see targets.py) in BPU memory."""

    _h = None
    norm = None  # of the gradients in the last step, before clipping

    def __init__(self, path, target, offsets, cores, classes, noise=(), clip=0.0, scale=1.0):
        """classes: how many there are if the labels are class indices, otherwise 0. noise: see masks in noise.h. clip: the
        largest norm of the gradients, 0 for none; scale: from the loss of the BPU to that of the user."""
        self._lib = _library(target)
        files = [os.path.join(path, f + ".hbm").encode() for f in ("grad", "update", "predict", "hold", "norm")]
        self._h = self._lib.bt_open(*files, (ctypes.c_int64 * len(offsets))(*offsets), len(offsets), cores, classes,
                                    (ctypes.c_double * (2 * len(noise)))(*(v for part in noise for v in part)), len(noise),
                                    clip, scale)
        if not self._h:
            raise RuntimeError(self._lib.bt_error().decode())

    def fill(self, slot, x, ys):
        """Put a batch into input buffer 0 or 1. x: float32 or, for ids, int32, the labels ys: float32 arrays."""
        self._call(self._lib.bt_fill, slot, x.ctypes.data, _pointers(ys))

    def step(self, slot, lr, x=None, ys=(), seed=0, step=0):
        """Train on this input buffer, or put x and ys there first: two calls would let another Python thread in between.
        lr: a list of the numbers that update.hbm takes; seed and the number of the step decide what is random. Returns the
        loss summed over the batch."""
        loss, norm, at = ctypes.c_float(), ctypes.c_float(), None if x is None else x.ctypes.data
        self._call(self._lib.bt_step, slot, at, _pointers(ys), (ctypes.c_float * len(lr))(*lr), loss, seed, step, norm)
        self.norm = norm.value
        return loss.value

    def predict(self, x, shapes):
        """x: exactly one batch. Returns arrays of these shapes."""
        outs = [np.empty(s, np.float32) for s in shapes]
        self._call(self._lib.bt_predict, x.ctypes.data, _pointers(outs))
        return outs

    def read(self, name, shape):
        a = np.empty([shape[i] for i in (0, 2, 3, 1)] if len(shape) == 4 else shape, F16)
        self._call(self._lib.bt_state, name[0].encode(), int(name[1:]), a.ctypes.data, a.nbytes, 0)
        return a.transpose(0, 3, 1, 2) if a.ndim == 4 else a

    def write(self, name, value):
        a = np.ascontiguousarray(value.transpose(0, 2, 3, 1) if value.ndim == 4 else value, F16)
        self._call(self._lib.bt_state, name[0].encode(), int(name[1:]), a.ctypes.data, a.nbytes, 1)

    def close(self):
        if self._h:
            self._lib.bt_close(self._h)
            self._h = None

    __del__ = close

    def _call(self, f, *args):
        if not self._h:
            raise RuntimeError("this Trainer is closed")
        if f(self._h, *args):
            raise RuntimeError(self._lib.bt_error().decode())
