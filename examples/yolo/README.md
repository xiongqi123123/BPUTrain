**中文** · [English](README.en.md)

# VOC 上的目标检测

一个 YOLOv5n 大小的检测网络，共 179 万个参数：CSP 主干、SPP 池化、自顶向下再自底向上的特征融合（FPN、PANet），三个尺度各 3 个 anchor。输入 320×320，batch 16，SGD（动量 0.937，权重衰减 0.0005），学习率在前 3 轮升到 0.01，再线性降到它的 1%，图片随机缩放、平移和左右翻转。在 VOC2007 和 VOC2012 的 trainval 上从随机权重训练 100 轮，VOC2007 test 的 mAP50 约 50%。网络定义在 [`model.py`](model.py)。

```bash
pip install pillow                           # x86 主机和板子都要：读图片
python3 compile.py yolo_train $(nproc)       # x86 主机：编译，48 线程约 1 小时 45 分钟
python3 train.py yolo_train voc              # 板子：训练，权重存为 yolo.npz
```

`voc` 是放 VOC 三个 tar 文件的目录，不用解压：`VOCtrainval_06-Nov-2007.tar`、`VOCtest_06-Nov-2007.tar` 和 `VOCtrainval_11-May-2012.tar`，从 [VOC 官网](http://host.robots.ox.ac.uk/pascal/VOC/)下载。没有 `hbdk4-compiler` 时，从[发布页](https://github.com/xiongqi123123/BPUTrain/releases)下载编译好的 `yolo_train-rdk-s600.tar.gz`。

## 损失怎么上 BPU

前向、损失、反向和更新都在 BPU 上，CPU 只准备数据。

- [`boxes.py`](boxes.py)：哪些位置学哪个框，由 CPU 在准备数据时定好，变成形状固定的标签。
- [`loss.py`](loss.py)：框用 CIoU，有没有物体和类别用二元交叉熵。“有没有物体”的目标是当前预测框的 IoU，每一步在 BPU 上现算。
- [`data.py`](data.py)：读 VOC、增强、生成标签，在多个进程里提前做。

## 对比速度

| | 100 轮（103400 步） | 每步 | 100 轮后 mAP50 | 占用 CPU |
| --- | --- | --- | --- | --- |
| CPU：RDK S600，18 核 | 约 14.5 小时（预估） | 505 毫秒 | – | 14.2 核 |
| **BPU：RDK S600，4 核** | **38 分钟（按每步用时算）** | **22.0 毫秒** | 49.7% | 4.3 核 |
| GPU：一张 NVIDIA A800 80GB | 41 分钟（按每步用时算） | 23.9 毫秒 | 55.0% | 3.8 核 |

初始权重和数据顺序相同，各训练一次；CPU 只测了每步用时，总时间是预估的。CPU 和 GPU 用 PyTorch f32。时间包含取 batch 和处理图片，不含每 10 轮一次的测试。这个网络和 batch 都很小，A800 约有一半时间空闲，所以这个对比不能推广到大网络或大 batch。

**BPU 的 mAP50 比 GPU 低，差在 BatchNorm。** 一个 batch 的 16 张图分给 4 个 BPU 核，每个核只用自己的 4 张算均值和方差，GPU 用全部 16 张。把 PyTorch 也改成每 4 张算一次，训练两次得到 50.5% 和 50.3%，和 BPU 差不到 1 个百分点。

`bench.py` 需要 PyTorch。最后两个参数是轮数（默认 100）和秒数，给了秒数就只测每步用时。

```bash
python3 bench.py bpu voc yolo_train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 python3 bench.py cpu voc - 1 40    # 线程设置和 CNN 案例相同
python3 bench.py cuda voc -                                                  # 任意一台有 NVIDIA GPU 的机器
```
