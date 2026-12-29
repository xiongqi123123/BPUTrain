# BPUTrain

在 RDK S600 的 BPU 上训练神经网络。官方工具链只支持推理；BPUTrain 把 PyTorch 模型的前向、反向和权重更新编译成一张完全在 BPU 上执行的图，每调用一次就训练一步。

第一个案例是 MNIST，784-1024-1024-10 全连接网络，batch 512，在同一块 S600 上从随机权重开始训练，5 组随机权重取平均：

| | 训到 97% | 5 轮（585 步） | 5 轮后测试准确率 | 占用 CPU |
| --- | --- | --- | --- | --- |
| CPU，PyTorch f32，最快的线程设置 | 7.98 s | 11.72 s | 97.74% | 15.9 核 |
| **BPU，单核** | **0.78 s** | **1.21 s** | 97.76% | 0.5 核 |

时间包含取 batch，不含每轮后的测试。复现方法见 `tests/bench_mnist.py`。

## 工作流程

1. 在 x86 主机上用 `bt.compile` 把 PyTorch 模型编译成训练包（MNIST 约 3 分钟）。
2. 把训练包拷到 S600，用 `bt.Trainer` 训练、预测、保存权重。
3. 保存的权重可以直接加载回 PyTorch。

## 安装

两边都在仓库目录里执行 `pip install -e .`，建议装在单独的 conda 或 venv 环境里。

| | 需要 |
| --- | --- |
| 编译端 | x86-64 Linux，PyTorch（在 2.8 上测试），地瓜工具链 `hbdk4-compiler`（在 4.14.1a2 上测试） |
| 板端 | RDK S600，`g++`，系统自带的 hobot 库（在 UCP 3.13.6 上测试）；不需要 PyTorch |

板端第一次创建 `Trainer` 时会自动编译 `runtime.cc`。

## 快速开始：MNIST

编译端：

```bash
python3 examples/mnist_compile.py mnist_train
```

把 `mnist_train/` 拷到板子，然后在板端：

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

## 接口

公开接口只有下面这些，下划线开头的都是内部实现。

### 编译端

```python
import bputrain as bt

bt.compile(model, loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=0.9), example=(x, y), out="mnist_train")
```

- `model`：普通的 `nn.Module`。它当前的权重就是训练起点，所以加载预训练权重后再编译，就是微调。
- `example`：一个 batch 的输入和类别标签，只用来确定形状。**batch 大小在编译时固定。**
- `out`：输出目录，包含 `step.hbm`、`predict.hbm`、`init.npz`、`meta.json`。
- `jobs`：编译线程数，默认 16。

### 板端

```python
t = bt.Trainer("mnist_train")
loss = t.step(x, y, lr=0.1)
logits = t.predict(x)
t.save("weights.npz")
t.load("weights.npz")
```

- `step(x, y, lr)`：训练一步，返回这一步更新前的 loss。`y` 是整数类别标签；`lr` 每步都可以改，含义和 `torch.optim.SGD` 相同。
- `predict(x)`：返回 logits，样本数不限。
- `save(path)` / `load(path)`：f32 权重，名字和形状与 `model.state_dict()` 一致。不保存动量，加载后动量从 0 开始。
- `state_dict()`：同样的内容，以 numpy 数组返回。
- `close()`：释放 BPU 内存；对象被回收时也会自动释放。

加载回 PyTorch：

```python
model.load_state_dict({k: torch.from_numpy(v) for k, v in np.load("weights.npz").items()})
```

## 支持范围

| | 已支持 |
| --- | --- |
| 层 | `Linear`（可不带偏置）、`ReLU`、`Flatten`、张量加减乘（如残差连接） |
| 损失 | `CrossEntropyLoss`，2–100 类 |
| 优化器 | SGD，可带动量 |
| 硬件 | RDK S600（nash-p），单核 |

不支持的算子会在编译前报错并点名，不会悄悄放到 CPU 上算。计划中：卷积、Adam、Transformer 需要的算子、多核。

## 原理

- **训练图**：PyTorch 自动展开前向和反向，`compiler.py` 把每个算子翻译成 BPU 算子，再接上权重更新。编译后会检查，图里只要有落到 CPU 的算子就报错。
- **矩阵乘**：两个输入都在图里动态量化成 int8，每行一个缩放系数，结果是 f16。权重因此可以每步变化，不用重新编译。
- **权重更新**：权重存成 f16，另存一份 f16 残差，记下每步被舍掉的部分，下一步再加回去（Kahan 求和）。只用 f16 时，小学习率下几乎学不动；加上残差后和 f32 一致。
- **loss**：工具链的 `log` 会落到 CPU，这里用 `exp` 和倒数迭代求解。
- **板端**：每个权重有新旧两块 BPU 内存，每步交换，不拷贝。上一步的任务等下一步跑完才释放，避免每步重新映射内存。

## 添加算子

1. 用新算子写一个小模型，加到 `tests/compile_models.py` 的 `MODELS`。
2. 编译它，报错会列出缺少的 aten 算子（反向的也会列出来）。
3. 在 `compiler.py` 的 `_lower` 里，给 `ops` 表加上对应的 BPU 实现。
4. 编译后在板上跑 `tests/check_models.py`，逐层和 PyTorch 对比梯度，再对比训练 40 步后的权重。

```bash
PYTHONPATH=. python3 tests/compile_models.py out reject   # 编译端：不支持的模型必须报错
PYTHONPATH=. python3 tests/compile_models.py out small    # 编译端：编译一个测试模型
PYTHONPATH=. python3 tests/check_models.py out/small      # 板端：核对
```

## 许可证

[Apache-2.0](LICENSE)
