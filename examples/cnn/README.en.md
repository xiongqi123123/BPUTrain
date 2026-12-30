[中文](README.md) · **English**

# CIFAR-10 image classification

Three 3×3 convolutions (32, 64 and 128 channels, each followed by ReLU and 2×2 max pooling) and two fully connected layers, 620,000 parameters in all. Batch 64, Adam, learning rate falling linearly from 0.001, images mirrored at random. Fifteen epochs from random weights reach about 80% test accuracy. The network is defined in [`model.py`](model.py).

```bash
python3 compile.py cnn_train                              # x86 host: compile, 4 to 7 minutes
curl -fO https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz
python3 train.py cnn_train cifar-10-python.tar.gz         # board: train, weights are saved as cnn.npz
```

Without `hbdk4-compiler`, download the compiled `cnn_train-rdk-s600.tar.gz` from the [releases page](https://github.com/xiongqi123123/BPUTrain/releases).

## Comparing speed

| | 15 epochs (11715 steps) | Per step | Accuracy after 15 epochs | CPU used |
| --- | --- | --- | --- | --- |
| CPU: RDK S600, 18 cores | 447.3 s | 38.2 ms | 80.08% | 11.4 cores |
| **BPU: RDK S600, 4 BPU cores** | **23.4 s** | **2.0 ms** | 79.92% | 1.5 cores |
| GPU: one NVIDIA A800 80GB | 20.8 s | 1.8 ms | 79.97% | 1.1 cores |

One run each, with the same initial weights and the same batches. The CPU and GPU run PyTorch in f32. Times include batch preparation and mirroring, but not the test after each epoch.

`bench.py` needs PyTorch. Its last two arguments are the number of epochs, 15 by default, and a number of seconds; with the latter, only the time per step is measured.

```bash
python3 bench.py bpu cifar-10-python.tar.gz cnn_train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 python3 bench.py cpu cifar-10-python.tar.gz - 1 30    # fastest thread setting on the RDK S600
python3 bench.py cuda cifar-10-python.tar.gz -                                                  # any machine with an NVIDIA GPU
```
