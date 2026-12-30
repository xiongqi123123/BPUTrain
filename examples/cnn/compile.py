"""Step 1, on an x86 host with torch and hbdk4: python3 compile.py <out dir>"""

import sys

import torch
from torch import nn

import bputrain as bt

BATCH = 64


def build():
    def block(a, b):
        return nn.Conv2d(a, b, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)

    return nn.Sequential(*block(3, 32), *block(32, 64), *block(64, 128), nn.Flatten(),
                         nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Linear(256, 10))


if __name__ == "__main__":
    batch = (torch.zeros(BATCH, 3, 32, 32), torch.zeros(BATCH, dtype=torch.long))
    bt.compile(build(), loss=nn.CrossEntropyLoss(), optimizer=bt.Adam(), example=batch, out=sys.argv[1])
