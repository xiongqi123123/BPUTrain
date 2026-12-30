[中文](README.md) · **English**

# Object detection on VOC

A detector of the size of YOLOv5n with 1.79 million parameters: a CSP backbone, SPP pooling, features passed down and up again between three scales (FPN, PANet), and 3 anchors for each scale. Images of 320×320, batch 16, SGD (momentum 0.937, weight decay 0.0005), a learning rate that rises to 0.01 during 3 epochs and then falls along a line to 1% of that, and images scaled, moved and mirrored at random. 100 epochs from random weights on the trainval sets of VOC2007 and VOC2012 reach about 50% mAP50 on the VOC2007 test set. The network is in [`model.py`](model.py).

```bash
pip install pillow                           # x86 host and board: to read the images
python3 compile.py yolo_train $(nproc)       # x86 host: compile, about 1 hour 45 minutes with 48 threads
python3 train.py yolo_train voc              # board: train, weights are saved as yolo.npz
```

`voc` is a directory with the three tar files of VOC as they are: `VOCtrainval_06-Nov-2007.tar`, `VOCtest_06-Nov-2007.tar` and `VOCtrainval_11-May-2012.tar` from the [VOC website](http://host.robots.ox.ac.uk/pascal/VOC/). Without `hbdk4-compiler`, download the compiled `yolo_train-rdk-s600.tar.gz` from the [releases page](https://github.com/xiongqi123123/BPUTrain/releases).

## How the loss gets onto the BPU

The forward pass, the loss, the backward pass and the update all run on the BPU; the CPU only prepares the data.

- [`boxes.py`](boxes.py): which place of the network learns which box is decided by the CPU while it prepares the data, and becomes labels of a fixed shape.
- [`loss.py`](loss.py): CIoU for the boxes, binary cross entropy for whether there is an object and for its class. The target for whether there is an object is the IoU of the box predicted now, computed on the BPU in every step.
- [`data.py`](data.py): reads VOC, augments it and makes the labels, in several processes ahead of the training.

## Speed

| | 100 epochs (103400 steps) | Per step | mAP50 after 100 epochs | CPU used |
| --- | --- | --- | --- | --- |
| CPU: RDK S600, 18 cores | about 14.5 hours (estimated) | 505 ms | – | 14.2 cores |
| **BPU: RDK S600, 4 cores** | **38 min (from the time per step)** | **22.0 ms** | 49.7% | 4.3 cores |
| GPU: one NVIDIA A800 80GB | 41 min (from the time per step) | 23.9 ms | 55.0% | 3.8 cores |

Same initial weights and order of the data, one training each; on the CPU only the time per step was measured, the total is an estimate. CPU and GPU use PyTorch in f32. Times cover batch preparation, not the test after every 10 epochs. The network and the batch are small and the A800 is idle about half of the time, so this comparison says nothing about large networks or batches.

**The mAP50 of the BPU is lower than that of the GPU because of batch normalization.** The 16 images of a batch are shared among 4 BPU cores, and each core takes the mean and variance of its own 4, the GPU those of all 16. PyTorch with statistics of 4 images at a time reached 50.5% and 50.3% in two trainings, less than 1 point from the BPU.

`bench.py` needs PyTorch. Its last two arguments are the number of epochs (100 by default) and seconds; with seconds, only the time per step is measured.

```bash
python3 bench.py bpu voc yolo_train
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=16 python3 bench.py cpu voc - 1 40    # threads as in the CNN example
python3 bench.py cuda voc -                                                  # any machine with an NVIDIA GPU
```
