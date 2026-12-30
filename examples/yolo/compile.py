"""Step 1, on an x86 host with torch and hbdk4: python3 compile.py <out dir> [threads]"""

import sys

import torch
from boxes import places
from data import CLASSES
from loss import Loss
from model import Detector

import bputrain as bt

BATCH, SIZE = 16, 320

if __name__ == "__main__":
    torch.manual_seed(0)  # the weights that bench.py starts from
    at = places(SIZE)
    batch = torch.zeros(BATCH, 3, SIZE, SIZE), torch.zeros(BATCH, len(at), 6)
    sgd = bt.SGD(momentum=0.937, weight_decay=5e-4)
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 16
    bt.compile(Detector(len(CLASSES)), loss=Loss(at, len(CLASSES)), optimizer=sgd, example=batch, out=sys.argv[1], jobs=jobs,
               loss_scale=256)
