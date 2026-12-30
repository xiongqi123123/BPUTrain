"""Python binding of runtime.cc, which is compiled on first use. Shapes are not checked here, see api.py."""

import ctypes
import os
import subprocess

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
F16 = np.float16


def _library(target):
    src, so = os.path.join(HERE, "runtime.cc"), os.path.join(HERE, "libbputrain.so")
    if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
        subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-shared", "-fPIC", src, "-o", so,
                        "-L/usr/hobot/lib", "-Wl,-rpath,/usr/hobot/lib", "-ldnn", "-lhbucp"], check=True)
    os.environ.setdefault("HB_DNN_USER_DEFINED_L2M_SIZES", ":".join([str(target.l2m)] * target.cores))
    lib = ctypes.CDLL(so)
    f32 = np.ctypeslib.ndpointer(np.float32, flags="C")
    lib.bt_error.restype = ctypes.c_char_p
    lib.bt_open.restype = ctypes.c_void_p
    lib.bt_open.argtypes = [ctypes.c_char_p] * 4 + [ctypes.POINTER(ctypes.c_int64), ctypes.c_int, ctypes.c_int]
    lib.bt_close.restype, lib.bt_close.argtypes = None, [ctypes.c_void_p]
    lib.bt_step.argtypes = [ctypes.c_void_p, f32, np.ctypeslib.ndpointer(np.int64, flags="C"), ctypes.c_float,
                            ctypes.POINTER(ctypes.c_float)]
    lib.bt_predict.argtypes = [ctypes.c_void_p, f32, f32]
    lib.bt_state.argtypes = [ctypes.c_void_p, ctypes.c_char, ctypes.c_int, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int]
    return lib


class Session:
    """The HBMs of a package loaded on the BPU, with the state (p0, r0, ...: see targets.py) in BPU memory."""

    _h = None

    def __init__(self, path, target, offsets, cores):
        self._lib = _library(target)
        files = [os.path.join(path, f + ".hbm").encode() for f in ("grad", "update", "predict", "hold")]
        self._h = self._lib.bt_open(*files, (ctypes.c_int64 * len(offsets))(*offsets), len(offsets), cores)
        if not self._h:
            raise RuntimeError(self._lib.bt_error().decode())

    def step(self, x, y, lr):
        """Returns the loss summed over the batch."""
        loss = ctypes.c_float()
        self._check(self._lib.bt_step(self._h, x, y, lr, loss))
        return loss.value

    def predict(self, x, classes):
        """x: exactly one batch."""
        out = np.empty((len(x), classes), np.float32)
        self._check(self._lib.bt_predict(self._h, x, out))
        return out

    def read(self, name, shape):
        a = np.empty([shape[i] for i in (0, 2, 3, 1)] if len(shape) == 4 else shape, F16)
        self._check(self._lib.bt_state(self._h, name[0].encode(), int(name[1:]), a.ctypes.data, a.nbytes, 0))
        return a.transpose(0, 3, 1, 2) if a.ndim == 4 else a

    def write(self, name, value):
        a = np.ascontiguousarray(value.transpose(0, 2, 3, 1) if value.ndim == 4 else value, F16)
        self._check(self._lib.bt_state(self._h, name[0].encode(), int(name[1:]), a.ctypes.data, a.nbytes, 1))

    def close(self):
        if self._h:
            self._lib.bt_close(self._h)
            self._h = None

    __del__ = close

    def _check(self, code):
        if code:
            raise RuntimeError(self._lib.bt_error().decode())
