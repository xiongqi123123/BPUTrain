"""What the compiler and the runtime must agree on: the boards, and the format of a training package.

A training package is the directory written by bt.compile and read by bt.Trainer. In a step, every core first runs grad on
its share of the batch, then update on its share of the parameters, for clip_grad_norm after norm:
  grad.hbm      x, y* (labels), p*, noise (Dropout)       ->  loss, g* (both summed over the share), t*
  norm.hbm      gcore* (of core *)                        ->  sq (f32, sum of the squares of gsum), gsum (their sum)
  update.hbm    lr, gcore* or cut, gsum, tcore*, state, W, M  ->  state (names with _n appended), done (unused)
  predict.hbm   x, p*, b*                                 ->  out*
  hold.hbm      every state and gradient array            ->  held (unused): run once, see Trainer in runtime.cc
  init.npz      p*, r*, b*, e* before the first step
  meta.json     format, target, cores, params and stats (name and shape), counters (steps so far), offsets, slots,
                betas (Adam), x (shape; ids instead if x holds integers below words, for nn.Embedding), y and outs (shapes),
                single (is y, are outs one array instead of a list), classes (for class indices as y, otherwise null),
                scale (times loss: what step returns), noise (length and probability of a 1 of each part, for Dropout),
                cross_entropy (for nn.CrossEntropyLoss with ignore_index, or weight and a mean: the last y is not given to
                step but made from the labels, see Trainer._labels), fixed (W and M if there), clip (clip_grad_norm)
x (int32 for ids), y*, lr and out* are f16 as well, loss is f32. lr may hold several numbers; cut (f16 too) is what gsum is
multiplied with.
noise is int16, 16 random bits in each number: one part after the other, see runtime/noise.h.
State, all f16: p weights, r what rounding has dropped from them so far, one letter per slot of the optimizer, e.g. v for
momentum, and for models with batch normalization b its running means and variances and e what rounding has dropped from b.
For groups of parameters, W and M are weight decay and lr_scale of every number where they differ, laid out as p; they do
not change, and are in init.npz.
Each is one array with all tensors in a row, tensor i from offsets[i] on, and so are g, the gradients of a core, and t, the
means and variances of its share of the batch: update.hbm works on a piece of these arrays and does not know the model.
p<i>, g<i>, b<i>, t<i> are single tensors; those of stats are numbered on after params. All 1-D ones come first in an array
and are one tensor for grad and predict, named after the first of them.
Tensors have 3 or 4 dimensions on the BPU: (512, 10) is (1, 512, 10) and a bias (10,) is (1, 1, 10). State and gradients of
a 4-D parameter (O,C,h,w) are kept as (O,h,w,C), which is what the BPU works on; init.npz has PyTorch's order.
"""

from dataclasses import dataclass

# What Trainer reads. A package that an older Trainer could not run gets a new number, all others keep theirs.
# 8: lr holds two numbers, for AdamW. 9: grad.hbm takes noise, for Dropout, and lr may hold two numbers. 10: meta.json may
# have cross_entropy, all else as 9. 11: update.hbm may take W and M, for groups of parameters. 12: may have norm.hbm, and
# update.hbm cut and gsum
FORMATS = 7, 8, 9, 10, 11, 12


@dataclass(frozen=True)
class Target:
    march: str  # what hbdk4 calls the BPU
    cores: int
    l2m: int  # MiB of L2 memory per core: the compiler plans with it and the runtime reserves it


TARGETS = {
    "rdk-s600": Target(march="nash-p", cores=4, l2m=6),
}
