[中文](README.md) · **English**

# MNIST handwritten digits

A 784-1024-1024-10 fully connected network, batch 512, SGD with momentum, learning rate 0.1. Five epochs from random weights reach about 97.7% test accuracy. The network is defined in [`model.py`](model.py).

```bash
python3 compile.py mnist_train       # x86 host: compile, about 2 minutes
python3 train.py mnist_train data    # board: train, weights are saved as mnist.npz
```

`data` is the directory with the four MNIST `.gz` files; see [Quick start](../../README.en.md#quick-start) for the download.

## Comparing speed

Averages over 5 sets of random initial weights:

| | Time to 97% | 5 epochs (585 steps) | Accuracy after 5 epochs | CPU used |
| --- | --- | --- | --- | --- |
| CPU: RDK S600, 18 cores | 7.96 s | 11.71 s | 97.74% | 15.9 cores |
| **BPU: RDK S600, 4 BPU cores** | **0.75 s** | **1.17 s** | 97.74% | 1.3 cores |
| GPU: one NVIDIA A800 80GB | 0.31 s | 0.45 s | 97.75% | 1.0 core |

The CPU and GPU run PyTorch in f32. Times include batch preparation but not the test after each epoch; the GPU has its data in GPU memory beforehand.

`bench.py` measures the time to 97% from the same random weights and with the same batches. It needs PyTorch; the last argument is the number of random starts, 5 by default.

```bash
python3 bench.py bpu data mnist_train 5
OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=1 python3 bench.py cpu data - 5    # fastest thread setting on the RDK S600
python3 bench.py cuda data - 5                                             # any machine with an NVIDIA GPU
```
