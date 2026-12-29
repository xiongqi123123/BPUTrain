<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" alt="BPUTrain" width="320">
  </picture>
</p>

<p align="center"><b>中文</b> · <a href="README.en.md">English</a></p>

<p align="center">
  <b>在 RDK 的 BPU 上训练神经网络：用 PyTorch 写模型，前向、反向和权重更新都在 BPU 上算</b>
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
  <a href="#为什么做这个">为什么做这个</a> ·
  <a href="#有多快">有多快</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#接口">接口</a> ·
  <a href="#支持范围">支持范围</a> ·
  <a href="#原理">原理</a> ·
  <a href="#添加算子">添加算子</a>
</p>

BPUTrain 分两部分：**编译端**把一个 PyTorch 模型变成一张“训练一步”的计算图，**板端**在 RDK 上反复执行它。权重一直留在 BPU 内存里，每一步都真的在变，不需要重新编译，图里也没有落到 CPU 的算子。

```python
# 编译端，x86 主机
bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=0.9),
           example=(x, y), out="mnist_train")

# 板端，RDK
t = bt.Trainer("mnist_train")
loss = t.step(x, y, lr=0.1)
```

## 为什么做这个

RDK 上算力最强的是 BPU，但官方工具链面向推理：模型在别处训好，量化、编译，再放到板子上跑。想在板子上训练或微调，只能用 CPU，又慢又把 CPU 占满。

BPUTrain 想试试另一条路：BPU 既然能算矩阵乘，就应该也能算梯度。思路来自 Apple 的 [MLX](https://github.com/ml-explore/mlx)，以及在苹果神经网络引擎上做训练的 [maderix/ANE](https://github.com/maderix/ANE)。

## 有多快

MNIST，784-1024-1024-10 全连接网络，batch 512，SGD 带动量。三种硬件用同样的 5 组随机初始权重和同样的数据顺序，取平均：

| | 训到 97% | 5 轮（585 步） | 5 轮后准确率 | 占用 CPU |
| --- | --- | --- | --- | --- |
| CPU：RDK S600，18 核，最快的线程设置 | 7.98 秒 | 11.72 秒 | 97.74% | 15.9 核 |
| **BPU：RDK S600，单核** | **0.78 秒** | **1.21 秒** | 97.76% | 0.5 核 |
| GPU：一张 NVIDIA A800 80GB | 0.31 秒 | 0.45 秒 | 97.75% | 1.0 核 |

CPU 和 GPU 用 PyTorch f32。时间包含取 batch，不含每轮后的测试；GPU 的数据事先放进了显存。用 [`tests/bench_mnist.py`](tests/bench_mnist.py) 可以复现。

## 快速开始

### 1. 安装

编译端和板端都执行：

```bash
git clone https://github.com/xiongqi123123/BPUTrain.git
cd BPUTrain && pip install -e .
```

| | 需要 |
| --- | --- |
| 编译端 | x86-64 Linux，PyTorch（在 2.8 上测试），地瓜工具链 `hbdk4-compiler`（在 4.14.1a2 上测试） |
| 板端 | [支持的 RDK](#支持范围)，`g++`，系统自带的 hobot 库；不需要 PyTorch |

### 2. 编译

```bash
python3 examples/mnist_compile.py mnist_train
```

约 3 分钟，得到 `mnist_train/`，把它拷到板子上。

### 3. 在板子上训练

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

第一次运行会先花几秒编译 `runtime.cc`。训好的权重存为 `mnist.npz`，可以直接加载回 PyTorch：

```python
model.load_state_dict({k: torch.from_numpy(v) for k, v in np.load("mnist.npz").items()})
```

## 接口

公开接口只有下面这些，下划线开头的都是内部实现。

**`bt.compile(model, loss, optimizer, example, out, jobs=16)`**，编译端

- `model`：普通的 `nn.Module`。它当前的权重就是训练起点，所以加载预训练权重后再编译，就是微调。
- `loss`、`optimizer`：目前是 `nn.CrossEntropyLoss()` 和 `bt.SGD(momentum=...)`。
- `example`：一个 batch 的输入和类别标签，只用来确定形状。**batch 大小在编译时固定。**
- `out`：输出目录，包含 `step.hbm`、`predict.hbm`、`init.npz`、`meta.json`。
- `jobs`：编译线程数。

**`bt.Trainer(path)`**，板端

| 方法 | 作用 |
| --- | --- |
| `step(x, y, lr)` | 训练一步，返回更新前的 loss。`y` 是整数类别标签；`lr` 每步都可以改，含义和 `torch.optim.SGD` 相同 |
| `predict(x)` | 返回 logits，样本数不限 |
| `save(path)` / `load(path)` | 保存、加载 f32 权重，名字和形状与 `model.state_dict()` 一致。不含动量，加载后动量从 0 开始 |
| `state_dict()` | 以 numpy 数组返回同样的权重 |
| `close()` | 释放 BPU 内存；对象被回收时也会自动释放 |

## 支持范围

| 硬件 | 状态 |
| --- | --- |
| RDK S600 | ✅ 单核 |
| 其他 RDK | 计划中 |

| | 已支持 | 计划中 |
| --- | --- | --- |
| 层 | `Linear`、`ReLU`、`Flatten`、张量加减乘（如残差连接） | 卷积、Transformer 需要的算子 |
| 损失 | `CrossEntropyLoss`，2–100 类 | |
| 优化器 | SGD，可带动量 | Adam |
| 并行 | 单核 | 多核 |

| 案例 | 模型 | 代码 |
| --- | --- | --- |
| MNIST 手写数字 | 3 层全连接网络 | [编译](examples/mnist_compile.py) · [训练](examples/mnist_train.py) |

不支持的算子会在编译前报错并点名，不会悄悄放到 CPU 上算。

## 原理

- **训练图**：PyTorch 自动展开前向和反向，[`compiler.py`](bputrain/compiler.py) 把每个算子翻译成 BPU 算子，再接上权重更新。编译前会检查，只要有算子会落到 CPU 就报错。
- **矩阵乘**：两个输入都在图里动态量化成 int8，每行一个缩放系数，结果是 f16。所以权重可以每步变化，不用重新编译。
- **权重更新**：权重存成 f16，另存一份 f16 残差，记下每步被舍掉的部分，下一步再加回去（Kahan 求和）。只用 f16 时，小学习率下几乎学不动；加上残差后和 f32 一致。
- **loss**：工具链的 `log` 会落到 CPU，这里用 `exp` 和倒数迭代求解。
- **板端**：每个权重有新旧两块 BPU 内存，每步交换，不拷贝（[`runtime.cc`](bputrain/runtime.cc)）。上一步的任务等下一步跑完才释放，避免每步重新映射内存。

## 添加算子

1. 用新算子写一个小模型，加到 `tests/compile_models.py` 的 `MODELS`。
2. 编译它，报错会列出缺少的算子，包括反向用到的。
3. 在 `compiler.py` 的 `_lower` 里，给 `ops` 表加上对应的 BPU 实现。
4. 编译后在板子上核对：先逐层和 PyTorch 对比梯度，再对比训练 40 步后的权重。

```bash
python3 tests/compile_models.py out reject   # 编译端：不支持的模型必须报错
python3 tests/compile_models.py out small    # 编译端：编译一个测试模型
python3 tests/check_models.py out/small      # 板端：核对
```

## 许可证

[Apache-2.0](LICENSE)。BPUTrain 是个人开源项目，不是 D-Robotics 官方产品。
