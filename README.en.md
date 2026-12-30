<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="BPUTrain" width="320">
  </picture>
</p>

<p align="center"><a href="README.md">中文</a> · <b>English</b></p>

<p align="center">
  <b>Train neural networks on the RDK's BPU: write the model in PyTorch, run forward, backward and weight updates on the BPU</b>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License"></a>
  <a href="https://github.com/xiongqi123123/BPUTrain/releases"><img src="https://img.shields.io/badge/version-0.3.3-c8794e" alt="Version"></a>
  <img src="https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/C++-17-00599C?logo=cplusplus&logoColor=white" alt="C++">
  <img src="https://img.shields.io/badge/D--Robotics-RDK-ecaa78" alt="RDK">
</p>

<p align="center">
  <a href="#examples">Examples</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#api">API</a> ·
  <a href="#support">Support</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#contributing">Contributing</a>
</p>

The BPU is the strongest compute unit on an RDK, but the official toolchain only targets inference. BPUTrain lets it train as well: a PyTorch model is compiled into a **training package** on an x86 host and executed over and over on the board. The weights are updated in BPU memory, nothing is recompiled, and no operator falls back to the CPU.

```python
import bputrain as bt

# x86 host: compile
bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=0.9),
           example=(x, y), out="mnist_train")

# RDK: train
t = bt.Trainer("mnist_train")
loss = t.step(x, y, lr=0.1)
```

The idea comes from Apple's [MLX](https://github.com/ml-explore/mlx) and from [maderix/ANE](https://github.com/maderix/ANE), which trains on the Apple Neural Engine.

## Examples

| Example | Model | Status |
| --- | --- | --- |
| [MNIST handwritten digits](examples/mnist/README.en.md) | 3-layer fully connected network | ✅ |
| [CIFAR-10 image classification](examples/cnn/README.en.md) | small CNN with 3 convolutions | ✅ |
| [ResNet-18 on CIFAR-10](examples/resnet/README.en.md) | ResNet-18, 11.17 million parameters | ✅ |
| [Object detection on VOC](examples/yolo/README.en.md) | A detector of the size of YOLOv5n, 1.79 million parameters | ✅ |
| [ViT on CIFAR-10](examples/vit/README.en.md) | A 4-layer Vision Transformer, 1.80 million parameters | ✅ |

## Quick start

**1. Install**, on both the x86 host and the board:

```bash
git clone https://github.com/xiongqi123123/BPUTrain.git
cd BPUTrain && pip install -e .
```

The x86 host needs Linux, PyTorch and the D-Robotics toolchain `hbdk4-compiler`. The board needs `g++`, but not PyTorch.

**2. Compile**, on the x86 host, about 2 minutes:

```bash
python3 examples/mnist/compile.py mnist_train
```

No `hbdk4-compiler`? Download the compiled `mnist_train-rdk-s600.tar.gz` from the [releases page](https://github.com/xiongqi123123/BPUTrain/releases), unpack it on the board and go straight to step 3.

**3. Train**, after copying `mnist_train/` to the board:

```bash
mkdir -p data && for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
  curl -fo data/$f-ubyte.gz https://dataset.bj.bcebos.com/mnist/$f-ubyte.gz
done
python3 examples/mnist/train.py mnist_train data
```

The trained weights are saved as `mnist.npz` and load back into PyTorch:

```python
model.load_state_dict({k: torch.from_numpy(v) for k, v in np.load("mnist.npz").items()})
```

## API

**`bt.compile(model, loss, optimizer, example, out, jobs=16, loss_scale=1, clip_grad_norm=None)`**, on the x86 host

- `model`: an ordinary `nn.Module`; training starts from its current weights. Load pretrained weights before compiling to fine-tune.
- `loss`: `nn.CrossEntropyLoss`, also with `weight`, `ignore_index` and `label_smoothing`, or [one of your own](#custom-losses). The default `ignore_index=-100` has no effect, a label -100 is an error: give the labels to ignore another number, such as -1, and write `ignore_index=-1`.
- `optimizer`: see [Support](#support). Parameters can be in groups as in PyTorch, e.g. no weight decay for biases and normalization layers: `bt.SGD([{"params": decay}, {"params": rest, "weight_decay": 0}], momentum=0.9, weight_decay=5e-4)`. A group may set its own `weight_decay` and `lr_scale`; its learning rate is the `lr` of `step` times `lr_scale`. Parameters with `lr_scale=0` stay as they are, to freeze some of them in fine-tuning, but that does not make training faster.
- `example`: one batch of inputs and labels, used only for its shapes. The labels are a tensor or a list of tensors. **The batch size is fixed at compile time**; make it a multiple of the number of BPU cores to use them all. `BatchNorm` normalizes the share of each core on its own, like multi-GPU training in PyTorch by default.
- `out`: output directory of the training package.
- `jobs`: number of compiler threads. Two compiler processes run at the same time, and each uses this many.
- `loss_scale`: the BPU computes `loss_scale × loss` and divides again when it updates the weights and returns the loss, so the training is the same. f16 is inaccurate for gradients below 6e-5; a value like 1024 helps.
- `clip_grad_norm`: clips the gradients by their total norm before every update, like `torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)` at every step.

**`bt.Trainer(path, seed=0)`**, on the board

| Method | What it does |
| --- | --- |
| `step(x, y, lr)` | Runs one training step and returns the loss before the update. `y` is an array or a list of arrays, as in `example`; `lr` may change at every step |
| `predict(x)` | Returns what the model returns in `eval()` mode, an array or a list of arrays, for any number of samples |
| `save(path)` / `load(path)` | Saves or loads weights, named and shaped like `model.state_dict()`. The optimizer starts afresh after loading, e.g. momentum is 0 |
| `save(path, resume=True)` | Also saves momentum, the number of steps and the seed of random numbers: after `load(path)`, training goes on bit for bit as if it had not stopped. Only for the same training package, not for PyTorch |
| `state_dict()` | Returns the weights and the running statistics of `BatchNorm` as numpy arrays |
| `grad_norm` | With `clip_grad_norm` in compile, the total norm of the gradients of the last step before clipping, what `clip_grad_norm_` returns |
| `close()` | Frees the BPU memory; this also happens when the object is garbage collected |

**`bt.prefetch(batches, trainer=None)`** yields what is in `batches` while the next item is prepared in the background, so the BPU does not wait for the CPU. With a `Trainer`, `batches` must yield pairs `(x, y)`, which are also copied to BPU memory in the background; this makes the steps of models with large inputs faster. What it yields are then read-only numpy arrays, which cannot be changed in place.

```python
for x, y in bt.prefetch(batches, t):
    loss = t.step(x, y, lr=0.1)
```

### Custom losses

`loss` can be any function or module `loss(output, y)`. `output` is what the model returns in training mode, which may be several tensors, and `y` the labels as in `example`.

```python
def loss(output, y):                    # weighted regression
    target, weight = y
    return ((output - target) ** 2 * weight).sum()

bt.compile(model, loss, bt.SGD(momentum=0.9), example=(x, [target, weight]), out="my_train")
...
t.step(x, [target, weight], lr=0.01)
```

- **Return a sum, not a mean**: each core computes the loss of its own samples, then they are added up. To divide by the number of samples or objects, divide the weights when you prepare the labels. A mean is reported before compilation starts.
- Labels are f16 on the BPU, which holds integers exactly up to 2048. For one-hot labels from class indices, write `(y[..., None] == torch.arange(n)).float()`.
- The first dimension of every label and output is the batch.

## Support

| | Supported | Planned |
| --- | --- | --- |
| Hardware | RDK S600 | other RDKs |
| Layers | `Linear`, `Conv1d/2d` (any kernel size, stride, padding, dilation and groups), `BatchNorm1d/2d`, `LayerNorm`, `GroupNorm`, `InstanceNorm`, `RMSNorm`, `MaxPool` and `AvgPool` (1-D and 2-D, without `ceil_mode`), `AdaptiveAvgPool` and `AdaptiveMaxPool` (1-D and 2-D, input size a multiple of the output size), `ZeroPad`, `ReflectionPad`, `ReplicationPad` and `CircularPad` (1-D and 2-D), nearest, linear and bilinear `Upsample` (whole factors, `align_corners=False`), `Embedding`, `Dropout`, `Dropout1d/2d`, `Flatten`, concatenation, splitting and slicing | |
| Attention | `MultiheadAttention`, `TransformerEncoderLayer` and `TransformerDecoderLayer`, `scaled_dot_product_attention`, or your own from `softmax` and matrix products | |
| Activations | `ReLU`, `LeakyReLU`, `PReLU`, `ReLU6`, `GELU`, `SiLU`, `Mish`, `ELU`, `SELU`, `Tanh`, `Sigmoid`, `Hardswish`, `Hardsigmoid`, `Softplus`, `GLU` and others | |
| Elementwise | arithmetic (e.g. residual connections), `exp`, `log`, `sqrt`, any power up to 8, `sin` and `cos` (of inputs within ±10), `erf`, `min`/`max`, `where` and others | |
| Loss | `CrossEntropyLoss` (2–100 classes, also with `weight`, `ignore_index` and `label_smoothing`, `reduction` `mean` or `sum`); your own, made of supported operators, also with `MSELoss` and `BCEWithLogitsLoss` (`reduction="sum"`) | |
| Optimizer | SGD (with or without momentum, Nesterov momentum and weight decay), Adam, AdamW and RMSprop (with or without weight decay); groups of parameters, each with its own `weight_decay` and `lr_scale`; clipping gradients by their total norm | |
| Parallelism | all cores of one BPU | |

An unsupported operator is reported by name before compilation starts.

- Of what a model changes by itself in training, only the statistics of BatchNorm are kept.
- What `Dropout` drops depends on the seed in `Trainer(path, seed=0)` and the number of steps since the weights were loaded, so every training with the same seed gives the same result. For another one, or to go on from weights alone, change `seed`.
- If `x` in `example` is `int32` or `int64`, it holds ids for `Embedding`, and `step` and `predict` take integers as well. Apart from looking them up, ids can only be compared with integers, as in a padding mask `x == 0`.

The inputs of `BatchNorm` and `InstanceNorm` must stay within 4095 of their mean, or the results are wrong. Ordinary training does not get there.

## How it works

1. PyTorch traces the forward and backward pass of the model. BPUTrain translates every operator into BPU operators and compiles them into a graph that computes the gradients. The weight update is a second graph, which does not depend on the model.
2. In every step, each BPU core first computes the gradients of its share of the batch, then updates its share of the weights.
3. Both operands of a matrix multiplication or convolution are quantized inside the graph, so the weights can change at every step without recompiling.
4. Weights are stored in f16. What a step rounds away is kept and added back in the next one, so small learning rates work too.

## Contributing

```
bputrain/
├── api.py          public interface
├── compiler/       PyTorch model -> training package
│   ├── ops/        operators, one file per family
│   └── optim/      optimizers, one file each
├── runtime/        runs a training package on the board
└── targets.py      the boards and the format of a training package
examples/           one directory per example
tests/              checks against PyTorch
```

To add an operator:

1. In `bputrain/compiler/ops/`, open the file of its family and register one function each for forward and backward:

   ```python
   @op("aten.relu.default")
   def relu(x):
       return hbir.relu(x)
   ```

2. Add a small model that uses it to `MODELS` in `tests/compile_models.py`, compile it, and check its gradients and weights against PyTorch on the board:

   ```bash
   python3 tests/compile_models.py out <model>    # x86 host
   python3 tests/check_models.py out/<model>      # board
   ```

## License

[Apache-2.0](LICENSE). BPUTrain is a personal open-source project, not an official D-Robotics product.
