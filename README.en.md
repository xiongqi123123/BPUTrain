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
  <a href="https://github.com/xiongqi123123/BPUTrain/releases"><img src="https://img.shields.io/badge/version-0.1.0-c8794e" alt="Version"></a>
  <img src="https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/C++-17-00599C?logo=cplusplus&logoColor=white" alt="C++">
  <img src="https://img.shields.io/badge/D--Robotics-RDK-ecaa78" alt="RDK">
</p>

<p align="center">
  <a href="#why">Why</a> ·
  <a href="#how-fast">How fast</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#api">API</a> ·
  <a href="#support">Support</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#adding-an-operator">Adding an operator</a>
</p>

BPUTrain has two halves. The **compiler** turns a PyTorch model into a graph that performs one training step; the **runtime** executes it over and over on the RDK. The weights stay in BPU memory and really change at every step, nothing is recompiled, and no operator in the graph falls back to the CPU.

```python
# x86 host
bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=0.9),
           example=(x, y), out="mnist_train")

# RDK
t = bt.Trainer("mnist_train")
loss = t.step(x, y, lr=0.1)
```

## Why

The BPU is the strongest compute unit on an RDK, but the official toolchain is built for inference: train a model elsewhere, quantize it, compile it, run it on the board. Training or fine-tuning on the board itself is left to the CPU, which is slow and leaves no CPU for anything else.

BPUTrain tries another way: if the BPU can multiply matrices, it can compute gradients too. The idea comes from Apple's [MLX](https://github.com/ml-explore/mlx) and from [maderix/ANE](https://github.com/maderix/ANE), which trains on the Apple Neural Engine.

## How fast

MNIST, a 784-1024-1024-10 fully connected network, batch 512, SGD with momentum. All three start from the same 5 sets of random weights and see the same batches; the numbers are averages:

| | Time to 97% | 5 epochs (585 steps) | Accuracy after 5 epochs | CPU used |
| --- | --- | --- | --- | --- |
| CPU: RDK S600, 18 cores, fastest thread setting | 7.98 s | 11.72 s | 97.74% | 15.9 cores |
| **BPU: RDK S600, one BPU core** | **0.78 s** | **1.21 s** | 97.76% | 0.5 cores |
| GPU: one NVIDIA A800 80GB | 0.31 s | 0.45 s | 97.75% | 1.0 core |

The CPU and GPU run PyTorch in f32. Times include batch preparation but not the test after each epoch; the GPU has its data in GPU memory beforehand. [`tests/bench_mnist.py`](tests/bench_mnist.py) reproduces them.

## Quick start

### 1. Install

On both the x86 host and the board:

```bash
git clone https://github.com/xiongqi123123/BPUTrain.git
cd BPUTrain && pip install -e .
```

| | Needs |
| --- | --- |
| x86 host | x86-64 Linux, PyTorch (tested with 2.8), the D-Robotics toolchain `hbdk4-compiler` (tested with 4.14.1a2) |
| Board | a [supported RDK](#support), `g++`, and the hobot libraries that come with the system; no PyTorch |

### 2. Compile

```bash
python3 examples/mnist_compile.py mnist_train
```

This takes about 3 minutes. Copy the resulting `mnist_train/` to the board.

### 3. Train on the board

```bash
mkdir -p data && for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
  curl -fo data/$f-ubyte.gz https://dataset.bj.bcebos.com/mnist/$f-ubyte.gz
done
python3 examples/mnist_train.py mnist_train data
```

```
epoch 1: 0.24 s, last loss 0.1695, test accuracy 94.28%
...
epoch 5: 0.24 s, last loss 0.0521, test accuracy 97.67%
```

The first run spends a few seconds compiling `runtime.cc`. The trained weights are saved as `mnist.npz` and load straight back into PyTorch:

```python
model.load_state_dict({k: torch.from_numpy(v) for k, v in np.load("mnist.npz").items()})
```

## API

This is the whole public interface; anything starting with an underscore is internal.

**`bt.compile(model, loss, optimizer, example, out, jobs=16)`**, on the x86 host

- `model`: an ordinary `nn.Module`. Training starts from its current weights, so loading pretrained weights before compiling gives you fine-tuning.
- `loss`, `optimizer`: currently `nn.CrossEntropyLoss()` and `bt.SGD(momentum=...)`.
- `example`: one batch of inputs and class labels, used only for its shapes. **The batch size is fixed at compile time.**
- `out`: output directory with `step.hbm`, `predict.hbm`, `init.npz` and `meta.json`.
- `jobs`: number of compiler threads.

**`bt.Trainer(path)`**, on the board

| Method | What it does |
| --- | --- |
| `step(x, y, lr)` | Runs one training step and returns the loss before the update. `y` holds integer class labels; `lr` may change at every step and means the same as in `torch.optim.SGD` |
| `predict(x)` | Returns logits for any number of samples |
| `save(path)` / `load(path)` | Saves or loads f32 weights, named and shaped like `model.state_dict()`. Momentum is not included and restarts from 0 after loading |
| `state_dict()` | Returns the same weights as numpy arrays |
| `close()` | Frees the BPU memory; this also happens when the object is garbage collected |

## Support

| Hardware | Status |
| --- | --- |
| RDK S600 | ✅ single core |
| Other RDKs | planned |

| | Supported | Planned |
| --- | --- | --- |
| Layers | `Linear`, `ReLU`, `Flatten`, tensor add, subtract and multiply (e.g. residual connections) | convolution, operators for Transformers |
| Loss | `CrossEntropyLoss`, 2–100 classes | |
| Optimizer | SGD, with or without momentum | Adam |
| Parallelism | single core | multiple cores |

| Example | Model | Code |
| --- | --- | --- |
| MNIST handwritten digits | 3-layer fully connected network | [compile](examples/mnist_compile.py) · [train](examples/mnist_train.py) |

An unsupported operator is reported by name before compilation starts; it is never moved to the CPU silently.

## How it works

- **Training graph**: PyTorch traces forward and backward, [`compiler.py`](bputrain/compiler.py) translates each operator into BPU operators and appends the weight update. If any operator would run on the CPU, compilation stops with an error.
- **Matrix multiplication**: both operands are quantized to int8 inside the graph, with one scale per row, and the result is f16. That is why the weights can change at every step without recompiling.
- **Weight update**: weights are f16, plus an f16 residual that keeps what each step rounded away and adds it back in the next one (Kahan summation). With f16 alone, training barely moves at small learning rates; with the residual it matches f32.
- **Loss**: the toolchain runs `log` on the CPU, so it is solved iteratively with `exp` and reciprocals.
- **Runtime**: every weight has two buffers in BPU memory that swap roles at each step, so nothing is copied ([`runtime.cc`](bputrain/runtime.cc)). A finished task is released only after the next one has run, which avoids mapping the memory again for every step.

## Adding an operator

1. Write a small model that uses it and add it to `MODELS` in `tests/compile_models.py`.
2. Compile it. The error lists the missing operators, including those used by the backward pass.
3. Add a BPU implementation to the `ops` table in `_lower` in `compiler.py`.
4. Compile again and check on the board: first every layer's gradient against PyTorch, then the weights after 40 training steps.

```bash
python3 tests/compile_models.py out reject   # x86 host: unsupported models must be refused
python3 tests/compile_models.py out small    # x86 host: compile a test model
python3 tests/check_models.py out/small      # board: check it
```

## License

[Apache-2.0](LICENSE). BPUTrain is a personal open-source project, not an official D-Robotics product.
