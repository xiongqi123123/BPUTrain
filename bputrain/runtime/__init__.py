"""Board side: runs a training package on the BPU. runtime.cc does the work, session.py calls it."""

from .session import Session

__all__ = ["Session"]
