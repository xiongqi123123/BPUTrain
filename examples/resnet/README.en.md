[中文](README.md) · **English**

# ResNet-18 on CIFAR-10

A standard ResNet-18 with 11.17 million parameters. As usual on CIFAR, its first layer is a 3×3 convolution without pooling. Batch 64, SGD (momentum 0.9, weight decay 0.0005), a learning rate that rises to 0.1 and falls to 0, and randomly shifted and mirrored images. Fifteen epochs from random weights reach about 92% test accuracy. The network is defined in [`model.py`](model.py).

```bash
python3 compile.py resnet_train $(nproc)                  # x86 host: compile, about 30 minutes with 64 threads
curl -fO https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz
python3 train.py resnet_train cifar-10-python.tar.gz      # board: train, weights are saved as resnet.npz
```

Without `hbdk4-compiler`, download the compiled `resnet_train-rdk-s600.tar.gz` from the [releases page](https://github.com/xiongqi123123/BPUTrain/releases).

## Comparing speed

| | 15 epochs (11715 steps) | Per step | Accuracy after 15 epochs | CPU used |
| --- | --- | --- | --- | --- |
| CPU: RDK S600, 18 cores | about 3.2 hours (estimated) | 995 ms | – | 14.5 cores |
| **BPU: RDK S600, 4 BPU cores** | **155 s** | **13.2 ms** | 92.33% | 0.4 cores |
| GPU: one NVIDIA A800 80GB | 101.7 s | 8.7 ms | 92.24% | 1.1 cores |

One run each, with the same initial weights and the same batches; for the CPU only the time per step was measured, its total is an estimate. The CPU and GPU run PyTorch in f32. Times include batch preparation, but not the test after each epoch.

`bench.py` needs PyTorch. Its last two arguments are the number of epochs (default 15) and a number of seconds; with seconds, it only measures the time per step.

```bash
python3 bench.py bpu cifar-10-python.tar.gz resnet_train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 python3 bench.py cpu cifar-10-python.tar.gz - 1 40    # the same thread settings as for the CNN
python3 bench.py cuda cifar-10-python.tar.gz -                                                  # any machine with an NVIDIA GPU
```
