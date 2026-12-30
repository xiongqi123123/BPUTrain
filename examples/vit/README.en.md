[中文](README.md) · **English**

# ViT on CIFAR-10

A small Vision Transformer: a 32×32 image is cut into 64 patches of 4×4, which pass 4 layers of `nn.TransformerEncoderLayer` (width 192, 3 heads, 768 wide feed-forward, GELU, layer normalization first); at the end all tokens are averaged and classified. 1.80 million parameters. Batch 64, AdamW (weight decay 0.05, none for biases and the weights of layer normalization), a learning rate that rises to 0.001 and falls to 0, and randomly shifted and mirrored images. Forty epochs from random weights reach about 84% test accuracy. The network is defined in [`model.py`](model.py).

```bash
python3 compile.py vit_train $(nproc)                     # x86 host: compile, about 16 minutes with 32 threads
curl -fO https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz
python3 train.py vit_train cifar-10-python.tar.gz         # board: train, weights are saved as vit.npz
```

Without `hbdk4-compiler`, download the compiled `vit_train-rdk-s600.tar.gz` from the [releases page](https://github.com/xiongqi123123/BPUTrain/releases).

## Comparing speed

| | 40 epochs (31240 steps) | Per step | Accuracy after 40 epochs | CPU used |
| --- | --- | --- | --- | --- |
| CPU: RDK S600, 18 cores | about 2.9 hours (estimated) | 336 ms | 84.12% | 14.5 cores |
| **BPU: RDK S600, 4 BPU cores** | **192 s** | **6.15 ms** | 84.18% | 0.7 cores |

Accuracies are the mean of 5 seeds, which set the initial weights and the order of the data, the same for the BPU and the CPU. The CPU runs PyTorch in f32 with 12 OpenBLAS and 6 OpenMP threads, the fastest of the settings tried on the board; for it only the time per step was measured, its total is an estimate, and its accuracy comes from training on another machine. Times include batch preparation, but not the test after each epoch.

`bench.py` needs PyTorch. Its last three arguments are the number of epochs (default 40), a number of seconds, and a seed (default 0); with seconds, it only measures the time per step.

```bash
python3 bench.py bpu cifar-10-python.tar.gz vit_train
OPENBLAS_NUM_THREADS=12 OMP_NUM_THREADS=6 python3 bench.py cpu cifar-10-python.tar.gz - 1 40    # the fastest thread settings on the board
python3 bench.py cuda cifar-10-python.tar.gz -                                                  # any machine with an NVIDIA GPU
```
