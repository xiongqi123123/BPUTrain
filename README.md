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
  <a href="https://github.com/xiongqi123123/BPUTrain/releases"><img src="https://img.shields.io/badge/version-0.4.2-c8794e" alt="Version"></a>
  <img src="https://img.shields.io/badge/python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/C++-17-00599C?logo=cplusplus&logoColor=white" alt="C++">
  <img src="https://img.shields.io/badge/D--Robotics-RDK-ecaa78" alt="RDK">
</p>

<p align="center">
  <a href="#案例">案例</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#接口">接口</a> ·
  <a href="#支持范围">支持范围</a> ·
  <a href="#工作原理">工作原理</a> ·
  <a href="#参与开发">参与开发</a>
</p>

RDK 上算力最强的是 BPU，但官方工具链只面向推理。BPUTrain 让它也能训练：在 x86 主机上把 PyTorch 模型编译成**训练包**，在板子上反复执行。权重一直在 BPU 内存里更新，不用重新编译，也没有算子落到 CPU。

```python
import bputrain as bt

# x86 主机：编译
bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=0.9),
           example=(x, y), out="mnist_train")

# RDK：训练
t = bt.Trainer("mnist_train")
loss = t.step(x, y, lr=0.1)
```

思路来自 Apple 的 [MLX](https://github.com/ml-explore/mlx) 和在苹果神经网络引擎上做训练的 [maderix/ANE](https://github.com/maderix/ANE)。

## 案例

| 案例 | 模型 | 状态 |
| --- | --- | --- |
| [MNIST 手写数字](examples/mnist) | 3 层全连接网络 | ✅ |
| [CIFAR-10 图像分类](examples/cnn) | 3 层卷积的小型 CNN | ✅ |
| [CIFAR-10 上的 ResNet-18](examples/resnet) | ResNet-18，1117 万参数 | ✅ |
| [VOC 上的目标检测](examples/yolo) | YOLOv5n 大小的检测网络，179 万参数 | ✅ |
| [CIFAR-10 上的 ViT](examples/vit) | 4 层 Vision Transformer，180 万参数 | ✅ |

## 快速开始

**1. 安装**，x86 主机和板子上都执行：

```bash
git clone https://github.com/xiongqi123123/BPUTrain.git
cd BPUTrain && pip install -e .
```

x86 主机需要 Linux、PyTorch 和地瓜工具链 `hbdk4-compiler`；板子上需要 `g++`，不需要 PyTorch。

**2. 编译**，在 x86 主机上，约 2 分钟：

```bash
python3 examples/mnist/compile.py mnist_train
```

没有 `hbdk4-compiler` 也能试：从[发布页](https://github.com/xiongqi123123/BPUTrain/releases)下载编译好的 `mnist_train-rdk-s600.tar.gz`，在板子上解压后直接做第 3 步。

**3. 训练**，把 `mnist_train/` 拷到板子上：

```bash
mkdir -p data && for f in train-images-idx3 train-labels-idx1 t10k-images-idx3 t10k-labels-idx1; do
  curl -fo data/$f-ubyte.gz https://dataset.bj.bcebos.com/mnist/$f-ubyte.gz
done
python3 examples/mnist/train.py mnist_train data
```

训好的权重存为 `mnist.npz`，可以加载回 PyTorch：

```python
model.load_state_dict({k: torch.from_numpy(v) for k, v in np.load("mnist.npz").items()})
```

## 接口

**`bt.compile(model, loss, optimizer, example, out, jobs=16, loss_scale=1, clip_grad_norm=None)`**，在 x86 主机上

- `model`：普通的 `nn.Module`，从它当前的权重开始训练。先加载预训练权重再编译，就是微调。
- `loss`：`nn.CrossEntropyLoss`，可以带 `weight`、`ignore_index`、`label_smoothing`，或者[自己写的损失](#自定义损失)。默认的 `ignore_index=-100` 不起作用，标签里出现 -100 会报错：要忽略的标签请换成别的编号，例如 -1，并写明 `ignore_index=-1`。
- `optimizer`：见[支持范围](#支持范围)。可以像 PyTorch 那样分组，例如偏置和归一化层不做权重衰减：`bt.SGD([{"params": decay}, {"params": rest, "weight_decay": 0}], momentum=0.9, weight_decay=5e-4)`。每组可以另设 `weight_decay` 和 `lr_scale`，这一组的学习率是 `step` 的 `lr` 乘 `lr_scale`；`lr_scale=0` 的参数保持不变，可以在微调时冻结一部分，但训练不会因此变快。
- `example`：一个 batch 的输入和标签，只用来确定形状。标签是一个张量或一组张量。**batch 大小在编译时固定**，取 BPU 核数的倍数才能用满所有核。`BatchNorm` 在每个核自己那份数据上统计，和 PyTorch 多卡训练的默认做法相同。
- `out`：训练包的输出目录。
- `jobs`：编译线程数。编译时有两个进程同时运行，各用这么多线程。
- `loss_scale`：BPU 上算的是 `loss_scale × loss`，返回 loss 和更新权重时再除掉，训练结果不变。梯度小于 6e-5 时 f16 存不准，可以设成 1024 之类的数。
- `clip_grad_norm`：每步更新前按总范数裁剪梯度，和每步调用 `torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)` 相同。

**`bt.Trainer(path, seed=0)`**，在板子上

| 方法 | 作用 |
| --- | --- |
| `step(x, y, lr)` | 训练一步，返回更新前的 loss。`y` 和 `example` 里的一样，是一个数组或一组数组，`lr` 每步都可以改 |
| `predict(x)` | 返回模型在 `eval()` 模式下的输出，一个数组或一组数组，样本数不限 |
| `save(path)` / `load(path)` | 保存、加载权重，名字和形状与 `model.state_dict()` 一致。加载后优化器从头开始，如动量归零 |
| `save(path, resume=True)` | 连同动量、步数和随机数种子一起保存，`load(path)` 后接着训练，结果和没有中断逐位相同。只能用于同一个训练包，不能给 PyTorch 用 |
| `state_dict()` | 以 numpy 数组返回权重和 `BatchNorm` 的滑动统计量 |
| `grad_norm` | 编译时给了 `clip_grad_norm` 时，上一步裁剪前梯度的总范数，和 `clip_grad_norm_` 的返回值相同 |
| `close()` | 释放 BPU 内存，对象被回收时也会自动释放 |

**`bt.prefetch(batches, trainer=None)`**：逐个返回 `batches` 里的数据，同时在后台准备下一个，BPU 不用等 CPU。传入 `Trainer` 时，`batches` 要逐个给出 `(x, y)`，后台还会提前把它们写进 BPU 内存，输入大的模型每步更快；这时返回的是只读的 numpy 数组，不能原地修改。

```python
for x, y in bt.prefetch(batches, t):
    loss = t.step(x, y, lr=0.1)
```

### 自定义损失

`loss` 可以是任意函数或模块 `loss(output, y)`：`output` 是模型在训练模式下的返回值，可以是一组张量；`y` 是 `example` 里的标签。

```python
def loss(output, y):                    # 带权重的回归
    target, weight = y
    return ((output - target) ** 2 * weight).sum()

bt.compile(model, loss, bt.SGD(momentum=0.9), example=(x, [target, weight]), out="my_train")
...
t.step(x, [target, weight], lr=0.01)
```

- **返回总和，不能是平均**：每个核只算自己那份样本，再相加。要除以样本数或正样本数，就在准备标签时先除进权重里。写成平均会在编译前报错。
- 标签在 BPU 上是 f16，整数到 2048 为止是准确的。类别编号转成 one-hot：`(y[..., None] == torch.arange(n)).float()`。
- 每个标签和输出的第一维都是 batch。

## 支持范围

| | 已支持 | 计划中 |
| --- | --- | --- |
| 硬件 | RDK S600 | 其他 RDK |
| 层 | `Linear`、`Conv1d/2d`（任意核大小、步长、填充、空洞、分组）、`BatchNorm1d/2d`、`LayerNorm`、`GroupNorm`、`InstanceNorm`、`RMSNorm`、`MaxPool` 和 `AvgPool`（1、2 维，不含 `ceil_mode`）、`AdaptiveAvgPool` 和 `AdaptiveMaxPool`（1、2 维，输入尺寸是输出的整数倍）、`ZeroPad`、`ReflectionPad`、`ReplicationPad`、`CircularPad`（1、2 维）、最近邻、线性和双线性 `Upsample`（整数倍，`align_corners=False`）、`Embedding`、`Dropout`、`Dropout1d/2d`、`Flatten`、拼接、切分和切片 | |
| 注意力 | `MultiheadAttention`、`TransformerEncoderLayer`、`TransformerDecoderLayer`、`scaled_dot_product_attention`，或用 `softmax` 和矩阵乘自己写 | |
| 激活函数 | `ReLU`、`LeakyReLU`、`PReLU`、`ReLU6`、`GELU`、`SiLU`、`Mish`、`ELU`、`SELU`、`Tanh`、`Sigmoid`、`Hardswish`、`Hardsigmoid`、`Softplus`、`GLU` 等 | |
| 逐元素运算 | 四则运算（如残差连接）、`exp`、`log`、`sqrt`、8 次以内的任意次方、`sin`、`cos`（输入在 ±10 以内）、`erf`、`min`/`max`、`where` 等 | |
| 损失 | `CrossEntropyLoss`（2–100 类，可以带 `weight`、`ignore_index`、`label_smoothing`，`reduction` 为 `mean` 或 `sum`）；用已支持的运算自己写的损失，可以用 `MSELoss`、`BCEWithLogitsLoss`（`reduction="sum"`）组合 | |
| 优化器 | SGD（可带动量、Nesterov 动量、权重衰减）、Adam、AdamW 和 RMSprop（可带权重衰减）；参数分组，每组可以另设 `weight_decay` 和 `lr_scale`；按总范数裁剪梯度 | |
| 并行 | 一块 BPU 的所有核 | |

用到不支持的算子时，编译前就会报错并指出是哪个。

- 模型在训练中自己改的状态，只有 BatchNorm 的统计量会保留。
- `Dropout` 的随机数由 `Trainer(path, seed=0)` 的种子和加载权重后的第几步决定，同一种子每次训练结果相同。要每次不同，或者只加载权重接着训练，就换一个 `seed`。
- `example` 的 `x` 是 `int32` 或 `int64` 时，`x` 就是 `Embedding` 的编号，`step` 和 `predict` 也传整数。编号除了查表，只能和整数比较，例如填充掩码 `x == 0`。

`BatchNorm` 和 `InstanceNorm` 的输入减去均值后，绝对值不能超过 4095，否则结果会算错。正常训练到不了这么大。

## 工作原理

1. PyTorch 展开模型的前向和反向，BPUTrain 把每个算子翻译成 BPU 算子，编译成“算梯度”的计算图；权重更新是另一张图，和模型结构无关。
2. 每一步，BPU 的各个核先各算一份 batch 的梯度，再各更新一段权重。
3. 矩阵乘和卷积的两个输入都在图里动态量化，所以权重可以每步变化，不用重新编译。
4. 权重存成 f16，每步舍掉的部分另外记下，下一步补回，小学习率也能正常训练。

## 参与开发

```
bputrain/
├── api.py          公开接口
├── compiler/       编译：PyTorch 模型 → 训练包
│   ├── ops/        算子，按类别分文件
│   └── optim/      优化器，一个一个文件
├── runtime/        运行时：在板子上执行训练包
└── targets.py      各种板子的参数、训练包的格式
examples/           案例，一个一个目录
tests/              和 PyTorch 逐项核对
```

添加一个算子：

1. 在 `bputrain/compiler/ops/` 对应类别的文件里写函数并登记，前向和反向各一个：

   ```python
   @op("aten.relu.default")
   def relu(x):
       return hbir.relu(x)
   ```

2. 在 `tests/compile_models.py` 的 `MODELS` 里加一个用到它的小模型，编译后在板子上和 PyTorch 核对梯度和权重：

   ```bash
   python3 tests/compile_models.py out <模型名>    # x86 主机
   python3 tests/check_models.py out/<模型名>      # 板子
   ```

## 许可证

[Apache-2.0](LICENSE)。BPUTrain 是个人开源项目，不是 D-Robotics 官方产品。
