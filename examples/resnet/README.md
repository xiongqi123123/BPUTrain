**中文** · [English](README.en.md)

# CIFAR-10 上的 ResNet-18

标准的 ResNet-18，第一层按 CIFAR 的惯例改成不带池化的 3×3 卷积，共 1117 万个参数。batch 64，SGD（动量 0.9，权重衰减 0.0005），学习率先升到 0.1 再降到 0，图片随机平移和左右翻转。从随机权重开始训练 15 轮，测试准确率约 92%。网络定义在 [`model.py`](model.py)。

```bash
python3 compile.py resnet_train $(nproc)                  # x86 主机：编译，64 线程约 30 分钟
curl -fO https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz
python3 train.py resnet_train cifar-10-python.tar.gz      # 板子：训练，权重存为 resnet.npz
```

没有 `hbdk4-compiler` 时，从[发布页](https://github.com/xiongqi123123/BPUTrain/releases)下载编译好的 `resnet_train-rdk-s600.tar.gz`。

## 对比速度

| | 15 轮（11715 步） | 每步 | 15 轮后准确率 | 占用 CPU |
| --- | --- | --- | --- | --- |
| CPU：RDK S600，18 核 | 约 3.2 小时（预估） | 995 毫秒 | – | 14.5 核 |
| **BPU：RDK S600，4 核** | **172 秒** | **14.7 毫秒** | 92.14% | 0.5 核 |
| GPU：一张 NVIDIA A800 80GB | 101.7 秒 | 8.7 毫秒 | 92.24% | 1.1 核 |

初始权重和数据顺序相同，各训练一次；CPU 只测了每步用时，总时间是预估的。CPU 和 GPU 用 PyTorch f32。时间包含取 batch 和处理图片，不含每轮后的测试。

`bench.py` 需要 PyTorch。最后两个参数是轮数（默认 15）和秒数，给了秒数就只测每步用时。

```bash
python3 bench.py bpu cifar-10-python.tar.gz resnet_train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 python3 bench.py cpu cifar-10-python.tar.gz - 1 40    # 线程设置和 CNN 案例相同
python3 bench.py cuda cifar-10-python.tar.gz -                                                  # 任意一台有 NVIDIA GPU 的机器
```
