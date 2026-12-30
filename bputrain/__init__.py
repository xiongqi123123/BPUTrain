"""Train PyTorch models on the BPU of RDK boards. The public interface is api.py."""

from .api import Trainer, compile, prefetch

__all__ = ["Adam", "AdamW", "RMSprop", "SGD", "Trainer", "compile", "prefetch"]


def __getattr__(name):  # optimizers load on first use: they need hbdk4, which a board does not have
    if name in __all__:
        from .compiler import optim

        return getattr(optim, name)
    raise AttributeError(f"module 'bputrain' has no attribute {name!r}")
