"""Step 1, on an x86 host with torch and hbdk4: python3 compile.py <out dir>"""

import sys

import torch
from model import build
from torch import nn

import bputrain as bt

BATCH = 64

if __name__ == "__main__":
    batch = (torch.zeros(BATCH, 3, 32, 32), torch.zeros(BATCH, dtype=torch.long))
    bt.compile(build(), loss=nn.CrossEntropyLoss(), optimizer=bt.Adam(), example=batch, out=sys.argv[1])
