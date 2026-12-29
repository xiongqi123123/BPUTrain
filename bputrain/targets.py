"""What the compiler and the runtime must agree on: the boards, and the format of a training package.

A training package is the directory written by bt.compile and read by bt.Trainer:
  step.hbm      x, y (one-hot), lr, state  ->  loss (batch sum), state (names with _n appended)
  predict.hbm   x, p*                      ->  out
  init.npz      p*, r* before the first step
  meta.json     format, target, params (name and shape), slots, x (shape), classes, loss_scale
State of parameter i, all f16: p<i> weight, r<i> what rounding has dropped from it so far, and one tensor per slot of the
optimizer, e.g. v<i> for momentum. Tensors are 3-D on the BPU: (512, 10) is (1, 512, 10) and a bias (10,) is (1, 1, 10).
"""

from dataclasses import dataclass

FORMAT = 2  # raise it when an older Trainer could not run a new package


@dataclass(frozen=True)
class Target:
    march: str  # what hbdk4 calls the BPU
    cores: int
    l2m: int  # MiB of L2 memory per core: the compiler plans with it and the runtime reserves it


TARGETS = {
    "rdk-s600": Target(march="nash-p", cores=4, l2m=6),
}
