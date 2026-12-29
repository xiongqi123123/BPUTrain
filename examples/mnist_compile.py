"""Step 1, on an x86 host with torch and hbdk4: python3 mnist_compile.py <out dir>"""

import sys

import torch
from torch import nn

import bputrain as bt


def build():
    return nn.Sequential(nn.Linear(784, 1024), nn.ReLU(), nn.Linear(1024, 1024), nn.ReLU(), nn.Linear(1024, 10))


if __name__ == "__main__":
    batch = (torch.zeros(512, 784), torch.zeros(512, dtype=torch.long))
    bt.compile(build(), loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=0.9), example=batch, out=sys.argv[1])
