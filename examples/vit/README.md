**中文** · [English](README.en.md)

# CIFAR-10 上的 ViT

一个小型 Vision Transformer：32×32 的图片切成 64 个 4×4 的块，经过 4 层 `nn.TransformerEncoderLayer`（宽 192，3 个头，前馈 768，GELU，先做层归一化），最后对所有 token 取平均再分类，共 180 万个参数。batch 64，AdamW（权重衰减 0.05，偏置和层归一化的权重不衰减），学习率先升到 0.001 再降到 0，图片随机平移和左右翻转。从随机权重开始训练 40 轮，测试准确率约 84%。网络定义在 [`model.py`](model.py)。

```bash
python3 compile.py vit_train $(nproc)                     # x86 主机：编译，32 线程约 16 分钟
curl -fO https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz
python3 train.py vit_train cifar-10-python.tar.gz         # 板子：训练，权重存为 vit.npz
```

没有 `hbdk4-compiler` 时，从[发布页](https://github.com/xiongqi123123/BPUTrain/releases)下载编译好的 `vit_train-rdk-s600.tar.gz`。

## 对比速度

| | 40 轮（31240 步） | 每步 | 40 轮后准确率 | 占用 CPU |
| --- | --- | --- | --- | --- |
| CPU：RDK S600，18 核 | 约 2.9 小时（预估） | 336 毫秒 | 84.12% | 14.5 核 |
| **BPU：RDK S600，4 核** | **192 秒** | **6.15 毫秒** | 84.18% | 0.7 核 |

准确率是 5 个种子的平均，种子决定初始权重和数据顺序，BPU 和 CPU 用的相同。CPU 用 PyTorch f32，OpenBLAS 12 线程、OpenMP 6 线程，是在板上试过的设置里最快的；它只测了每步用时，总时间是预估的，准确率是在另一台机器上训练得到的。时间包含取 batch 和处理图片，不含每轮后的测试。

`bench.py` 需要 PyTorch。最后三个参数是轮数（默认 40）、秒数和种子（默认 0），给了秒数就只测每步用时。

```bash
python3 bench.py bpu cifar-10-python.tar.gz vit_train
OPENBLAS_NUM_THREADS=12 OMP_NUM_THREADS=6 python3 bench.py cpu cifar-10-python.tar.gz - 1 40    # 板子上最快的线程设置
python3 bench.py cuda cifar-10-python.tar.gz -                                                  # 任意一台有 NVIDIA GPU 的机器
```
