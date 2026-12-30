**中文** · [English](README.en.md)

# CIFAR-10 图像分类

3 层 3×3 卷积（32、64、128 通道，各接 ReLU 和 2×2 最大池化）加 2 层全连接，共 62 万个参数。batch 64，Adam，学习率从 0.001 线性降低，图片随机左右翻转，从随机权重开始训练 15 轮，测试准确率约 80%。网络定义在 [`model.py`](model.py)。

```bash
python3 compile.py cnn_train                              # x86 主机：编译，4–7 分钟
curl -fO https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz
python3 train.py cnn_train cifar-10-python.tar.gz         # 板子：训练，权重存为 cnn.npz
```

没有 `hbdk4-compiler` 时，从[发布页](https://github.com/xiongqi123123/BPUTrain/releases)下载编译好的 `cnn_train-rdk-s600.tar.gz`。

## 对比速度

| | 15 轮（11715 步） | 每步 | 15 轮后准确率 | 占用 CPU |
| --- | --- | --- | --- | --- |
| CPU：RDK S600，18 核 | 447.3 秒 | 38.2 毫秒 | 80.08% | 11.4 核 |
| **BPU：RDK S600，4 核** | **21.8 秒** | **1.9 毫秒** | 79.92% | 1.6 核 |
| GPU：一张 NVIDIA A800 80GB | 20.8 秒 | 1.8 毫秒 | 79.97% | 1.1 核 |

初始权重和数据顺序相同，各训练一次。CPU 和 GPU 用 PyTorch f32。时间包含取 batch 和翻转图片，不含每轮后的测试。

`bench.py` 需要 PyTorch。最后两个参数是轮数（默认 15）和秒数，给了秒数就只测每步用时。

```bash
python3 bench.py bpu cifar-10-python.tar.gz cnn_train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 python3 bench.py cpu cifar-10-python.tar.gz - 1 30    # RDK S600 上最快的线程设置
python3 bench.py cuda cifar-10-python.tar.gz -                                                  # 任意一台有 NVIDIA GPU 的机器
```
