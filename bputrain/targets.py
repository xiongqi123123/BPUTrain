"""What the compiler and the runtime must agree on: the boards, and the format of a training package.

A training package is the directory written by bt.compile and read by bt.Trainer. In a step, every core first runs grad on
its share of the batch, then update on its share of the parameters:
  grad.hbm      x, y (one-hot), p*                        ->  loss, g* (both summed over the share)
  update.hbm    lr, core* (gradients of core *), state    ->  state (names with _n appended), done (unused)
  predict.hbm   x, p*                                     ->  out
  hold.hbm      every state and gradient array            ->  held (unused): run once, see Trainer in runtime.cc
  init.npz      p*, r* before the first step
  meta.json     format, target, cores, params (name and shape), offsets, slots, betas (Adam), x (shape), classes, loss_scale
State, all f16: p weights, r what rounding has dropped from them so far, and one letter per slot of the optimizer, e.g. v for
momentum. Each is one array with all parameters in a row, parameter i from offsets[i] on, and so are the gradients of a core:
update.hbm works on a piece of these arrays and does not know the model. p<i> and g<i> are single parameters.
Tensors have 3 or 4 dimensions on the BPU: (512, 10) is (1, 512, 10) and a bias (10,) is (1, 1, 10).
"""

from dataclasses import dataclass

FORMAT = 4  # raise it when an older Trainer could not run a new package, or the other way round


@dataclass(frozen=True)
class Target:
    march: str  # what hbdk4 calls the BPU
    cores: int
    l2m: int  # MiB of L2 memory per core: the compiler plans with it and the runtime reserves it


TARGETS = {
    "rdk-s600": Target(march="nash-p", cores=4, l2m=6),
}
