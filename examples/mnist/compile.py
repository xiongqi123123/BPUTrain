"""Step 1, on an x86 host with torch and hbdk4: python3 compile.py <out dir>"""

import sys

import torch
from model import build
from torch import nn

import bputrain as bt

if __name__ == "__main__":
    batch = (torch.zeros(512, 784), torch.zeros(512, dtype=torch.long))
    bt.compile(build(), loss=nn.CrossEntropyLoss(), optimizer=bt.SGD(momentum=0.9), example=batch, out=sys.argv[1])
