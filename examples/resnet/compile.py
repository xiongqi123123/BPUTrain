"""Step 1, on an x86 host with torch and hbdk4: python3 compile.py <out dir> [threads]"""

import sys

import torch
from model import build
from torch import nn

import bputrain as bt

BATCH = 64

if __name__ == "__main__":
    batch = (torch.zeros(BATCH, 3, 32, 32), torch.zeros(BATCH, dtype=torch.long))
    sgd = bt.SGD(momentum=0.9, weight_decay=5e-4)
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    bt.compile(build(), loss=nn.CrossEntropyLoss(), optimizer=sgd, example=batch, out=sys.argv[1], jobs=jobs)
