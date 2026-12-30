**中文** · [English](README.en.md)

# MNIST 手写数字

784-1024-1024-10 全连接网络，batch 512，SGD 带动量，学习率 0.1，从随机权重开始训练 5 轮，测试准确率约 97.7%。网络定义在 [`model.py`](model.py)。

```bash
python3 compile.py mnist_train       # x86 主机：编译，约 2 分钟
python3 train.py mnist_train data    # 板子：训练，权重存为 mnist.npz
```

`data` 是放四个 MNIST `.gz` 文件的目录，下载方法见[快速开始](../../README.md#快速开始)。

## 对比速度

5 组随机初始权重的平均值：

| | 训到 97% | 5 轮（585 步） | 5 轮后准确率 | 占用 CPU |
| --- | --- | --- | --- | --- |
| CPU：RDK S600，18 核 | 7.96 秒 | 11.71 秒 | 97.74% | 15.9 核 |
| **BPU：RDK S600，4 核** | **0.64 秒** | **0.94 秒** | 97.74% | 1.6 核 |
| GPU：一张 NVIDIA A800 80GB | 0.31 秒 | 0.45 秒 | 97.75% | 1.0 核 |

CPU 和 GPU 用 PyTorch f32。时间包含取 batch，不含每轮后的测试；GPU 的数据事先放进了显存。

`bench.py` 用同样的随机初始权重和数据顺序，测训到 97% 要多久。需要 PyTorch；最后一个参数是用几组随机权重，默认 5。

```bash
python3 bench.py bpu data mnist_train 5
OPENBLAS_NUM_THREADS=16 OMP_NUM_THREADS=1 python3 bench.py cpu data - 5    # RDK S600 上最快的线程设置
python3 bench.py cuda data - 5                                             # 任意一台有 NVIDIA GPU 的机器
```
